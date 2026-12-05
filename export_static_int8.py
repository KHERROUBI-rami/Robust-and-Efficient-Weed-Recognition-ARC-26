"""Export to ONNX, apply Static INT8 Quantization (zero-leakage calibration),
benchmark CPU efficiency, and generate Track B predictions.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
import tracemalloc
from typing import Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from PIL import Image
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
from torchvision import transforms

from dataset import (
    CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    DeepWeedsDataset,
    apply_field_distortions,
)
from model import load_checkpoint


# --------------------------------------------------------------------------- #
# 1. ONNX Export Wrapper (Includes Softmax for direct probability outputs)
# --------------------------------------------------------------------------- #
class ExportWrapper(nn.Module):
    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base = base_model
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.softmax(self.base(x))


def export_fp32_onnx(weights_path: str, onnx_fp32_path: str, img_size: int = 256) -> None:
    base_model = load_checkpoint(weights_path, device="cpu", num_classes=len(CLASS_NAMES))
    wrapped = ExportWrapper(base_model).eval()

    dummy_input = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    torch.onnx.export(
        wrapped,
        dummy_input,
        onnx_fp32_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["probs"],
        dynamic_axes={"input": {0: "batch_size"}, "probs": {0: "batch_size"}},
    )
    onnx.checker.check_model(onnx.load(onnx_fp32_path))
    print(f"[1/4] Exported FP32 ONNX -> {onnx_fp32_path}")


# --------------------------------------------------------------------------- #
# 2. Zero-Leakage Static Calibration Data Reader (Train split ONLY)
# --------------------------------------------------------------------------- #
class TrainOnlyCalibrationReader(CalibrationDataReader):
    """Feeds a balanced mix of clean and field-distorted images strictly from
    train_subset{k}.csv so validation/test statistics never leak into INT8 scales.
    """

    def __init__(
        self,
        images_dir: str,
        train_csv: str,
        input_name: str = "input",
        num_samples: int = 400,
        img_size: int = 256,
        seed: int = 42,
    ) -> None:
        self.input_name = input_name
        self.images_dir = images_dir
        self.resize = transforms.Resize((img_size, img_size))
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

        with open(train_csv, "r", newline="") as f:
            rows = list(csv.DictReader(f))

        rng = np.random.default_rng(seed)
        chosen_idx = rng.choice(len(rows), size=min(num_samples, len(rows)), replace=False)
        self.filenames = [rows[i]["Filename"].strip() for i in chosen_idx]
        self._iter = iter(enumerate(self.filenames))

    def get_next(self) -> Dict[str, np.ndarray] | None:
        item = next(self._iter, None)
        if item is None:
            return None
        idx, fname = item
        path = os.path.join(self.images_dir, fname)
        with Image.open(path) as im:
            img = self.resize(im.convert("RGB"))

        # 50% clean, 50% distorted so activation ranges cover both domains
        if idx % 2 == 1:
            img = apply_field_distortions(img, severity="random")

        tensor = self.to_tensor(img).unsqueeze(0).numpy().astype(np.float32)
        return {self.input_name: tensor}

    def rewind(self) -> None:
        self._iter = iter(enumerate(self.filenames))


def quantize_to_static_int8(
    onnx_fp32_path: str,
    onnx_int8_path: str,
    images_dir: str,
    train_csv: str,
    calib_samples: int = 400,
    img_size: int = 256,
) -> None:
    reader = TrainOnlyCalibrationReader(
        images_dir=images_dir,
        train_csv=train_csv,
        input_name="input",
        num_samples=calib_samples,
        img_size=img_size,
    )
    quantize_static(
        model_input=onnx_fp32_path,
        model_output=onnx_int8_path,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    print(f"[2/4] Quantized Static INT8 ONNX -> {onnx_int8_path}")


# --------------------------------------------------------------------------- #
# 3. CPU Inference Session, Accuracy Validation & Benchmark
# --------------------------------------------------------------------------- #
def create_cpu_session(onnx_path: str, num_threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])


def evaluate_onnx(
    session: ort.InferenceSession,
    images_dir: str,
    csv_path: str,
    mode: str,
    img_size: int = 256,
) -> Tuple[float, List[Tuple[str, int, np.ndarray]]]:
    ds = DeepWeedsDataset(images_dir=images_dir, csv_path=csv_path, mode=mode, img_size=img_size)
    y_true: List[int] = []
    y_pred: List[int] = []
    records: List[Tuple[str, int, np.ndarray]] = []

    for idx in range(len(ds)):
        tensor, label = ds[idx]
        fname = os.path.basename(ds.samples[idx][0])
        inp = tensor.unsqueeze(0).numpy().astype(np.float32)
        probs = session.run(["probs"], {"input": inp})[0][0]
        pred = int(np.argmax(probs))
        y_true.append(label)
        y_pred.append(pred)
        records.append((fname, pred, probs))

    macro_f1 = 100.0 * float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return macro_f1, records


def benchmark_cpu(
    onnx_path: str,
    img_size: int = 256,
    warmup_runs: int = 50,
    timed_runs: int = 500,
    num_threads: int = 4,
) -> Dict[str, float]:
    tracemalloc.start()
    session = create_cpu_session(onnx_path, num_threads=num_threads)
    dummy = np.random.randn(1, 3, img_size, img_size).astype(np.float32)

    for _ in range(warmup_runs):
        session.run(["probs"], {"input": dummy})

    latencies_ms: List[float] = []
    for _ in range(timed_runs):
        t0 = time.perf_counter()
        session.run(["probs"], {"input": dummy})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    size_mb = os.path.getsize(onnx_path) / (1024.0 * 1024.0)
    return {
        "model_size_mb": round(size_mb, 3),
        "median_latency_ms": round(float(np.median(latencies_ms)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 3),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 3),
        "peak_python_ram_mb": round(peak_bytes / (1024.0 * 1024.0), 3),
    }


def save_predictions_csv(records: List[Tuple[str, int, np.ndarray]], out_csv: str) -> None:
    header = ["Filename", "Predicted_Label", "Predicted_Class"] + [f"Prob_{c}" for c in CLASS_NAMES]
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for fname, pred, probs in records:
            writer.writerow([fname, pred, CLASS_NAMES[pred]] + [f"{p:.6f}" for p in probs])


# --------------------------------------------------------------------------- #
# 4. CLI Entrypoint
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export, Static-INT8 Quantize & Benchmark Track B Model.")
    p.add_argument("--weights", default="runs/track_b_v1/best_model.pth")
    p.add_argument("--images-dir", default="../DeepWeeds/images")
    p.add_argument("--labels-dir", default="../DeepWeeds/labels")
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--output-dir", default="runs/track_b_v1")
    p.add_argument("--calib-samples", type=int, default=400)
    p.add_argument("--num-threads", type=int, default=4)
    p.add_argument("--skip-export", action="store_true",
                   help="Use existing model_int8_static.onnx to run local CPU benchmark only.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    fp32_path = os.path.join(args.output_dir, "model_fp32.onnx")
    int8_path = os.path.join(args.output_dir, "model_int8_static.onnx")
    train_csv = os.path.join(args.labels_dir, f"train_subset{args.subset}.csv")
    test_csv = os.path.join(args.labels_dir, f"test_subset{args.subset}.csv")

    if not args.skip_export:
        export_fp32_onnx(args.weights, fp32_path)
        quantize_to_static_int8(fp32_path, int8_path, args.images_dir, train_csv, args.calib_samples)

    print("[3/4] Evaluating Static INT8 ONNX on held-out test split...")
    sess = create_cpu_session(int8_path, num_threads=args.num_threads)
    clean_f1, clean_records = evaluate_onnx(sess, args.images_dir, test_csv, mode="clean")
    corr_f1, _ = evaluate_onnx(sess, args.images_dir, test_csv, mode="corrupted")
    robust_f1 = 0.5 * (clean_f1 + corr_f1)

    pred_csv = os.path.join(args.output_dir, "predictions_track_b.csv")
    save_predictions_csv(clean_records, pred_csv)

    print("[4/4] Running CPU efficiency benchmark (Batch=1)...")
    bench = benchmark_cpu(int8_path, num_threads=args.num_threads)

    report = {
        "onnx_model": int8_path,
        "test_clean_macro_f1": round(clean_f1, 3),
        "test_corrupted_macro_f1": round(corr_f1, 3),
        "test_robust_macro_f1": round(robust_f1, 3),
        "efficiency": bench,
    }
    report_path = os.path.join(args.output_dir, "efficiency_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== TRACK B FINAL REPORT ===")
    print(json.dumps(report, indent=2))
    print(f"Saved predictions -> {pred_csv}")


if __name__ == "__main__":
    main()
