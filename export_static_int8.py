"""Export FP32 MobileNetV3-Large to ONNX and quantize to Static INT8 (QDQ, Per-Channel) for CPU."""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import os
import time
import tracemalloc
from typing import Dict, Iterator, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from PIL import Image
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import (
    CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    DeepWeedsDataset,
    apply_field_distortions,
)
import model as model_lib


class ExportWrapper(nn.Module):
    """Wraps classifier logits with Softmax probabilities for deployment."""

    def __init__(self, net: nn.Module) -> None:
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(x), dim=1)


def export_fp32_onnx(weights_path: str, onnx_fp32_path: str, img_size: int = 256) -> None:
    net = model_lib.load_checkpoint(weights_path, device="cpu", num_classes=len(CLASS_NAMES))
    wrapper = ExportWrapper(net).eval()
    dummy_input = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)

    export_kwargs = {
        "export_params": True,
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["probs"],
        "dynamic_axes": {"input": {0: "batch"}, "probs": {0: "batch"}},
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapper, dummy_input, onnx_fp32_path, **export_kwargs)
    onnx_model = onnx.load(onnx_fp32_path)
    onnx.checker.check_model(onnx_model)
    print(f"[1/4] Exported FP32 ONNX -> {onnx_fp32_path}")


class TrainOnlyCalibrationReader(CalibrationDataReader):
    """Strict zero-leakage calibration reader drawing exclusively from training split."""

    def __init__(
        self,
        images_dir: str,
        train_csv: str,
        calib_samples: int = 120,
        img_size: int = 256,
        seed: int = 42,
    ) -> None:
        samples: List[str] = []
        with open(train_csv, "r", newline="") as f:
            for row in csv.DictReader(f):
                samples.append(os.path.join(images_dir, row["Filename"].strip()))

        rng = np.random.default_rng(seed)
        chosen_idx = rng.choice(len(samples), size=min(calib_samples, len(samples)), replace=False)
        self.chosen_paths = [samples[int(i)] for i in chosen_idx]
        self.rng = np.random.default_rng(seed + 1)

        self.resize = transforms.Resize((img_size, img_size))
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        self._iter: Iterator[Dict[str, np.ndarray]] | None = None

    def _generate(self) -> Iterator[Dict[str, np.ndarray]]:
        total = len(self.chosen_paths)
        for idx, path in enumerate(self.chosen_paths, 1):
            with Image.open(path) as im:
                img = self.resize(im.convert("RGB"))
            if self.rng.random() < 0.5:
                img = apply_field_distortions(img, severity="random")
            arr = self.to_tensor(img).unsqueeze(0).numpy().astype(np.float32)
            if idx % 20 == 0 or idx == total:
                print(f"  [Calibration] {idx}/{total} samples processed...", flush=True)
            yield {"input": arr}

    def get_next(self) -> Dict[str, np.ndarray] | None:
        if self._iter is None:
            self._iter = self._generate()
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = self._generate()


def get_sensitive_nodes_to_exclude(onnx_path: str) -> List[str]:
    """Exclude Squeeze-and-Excitation (fc1/fc2) and final classification head (classifier.3)."""
    model_proto = onnx.load(onnx_path)
    exclude: List[str] = []
    for node in model_proto.graph.node:
        identifiers = [node.name.lower()] + [inp.lower() for inp in node.input]
        if any(("fc1" in item or "fc2" in item or "classifier.3" in item) for item in identifiers):
            if node.name:
                exclude.append(node.name)
    return sorted(set(exclude))


def quantize_to_static_int8(
    onnx_fp32_path: str,
    onnx_int8_path: str,
    images_dir: str,
    train_csv: str,
    calib_samples: int = 120,
    img_size: int = 256,
    percentile: float = 99.99,
) -> None:
    exclude_nodes = get_sensitive_nodes_to_exclude(onnx_fp32_path)
    reader = TrainOnlyCalibrationReader(
        images_dir=images_dir,
        train_csv=train_csv,
        calib_samples=calib_samples,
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
        calibrate_method=CalibrationMethod.Percentile,
        op_types_to_quantize=["Conv", "Gemm"],
        nodes_to_exclude=exclude_nodes,
        extra_options={"Percentile": percentile},
    )
    onnx_model = onnx.load(onnx_int8_path)
    onnx.checker.check_model(onnx_model)
    print(f"[2/4] Quantized Static INT8 ONNX -> {onnx_int8_path} (excluded {len(exclude_nodes)} sensitive nodes)")


def create_cpu_session(onnx_path: str, num_threads: int = 2) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])


def evaluate_onnx(
    sess: ort.InferenceSession,
    images_dir: str,
    csv_path: str,
    mode: str = "clean",
    img_size: int = 256,
) -> Tuple[float, List[Dict[str, object]]]:
    ds = DeepWeedsDataset(images_dir, csv_path, mode=mode, img_size=img_size)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
    input_name = sess.get_inputs()[0].name

    y_true: List[np.ndarray] = []
    y_pred: List[np.ndarray] = []
    records: List[Dict[str, object]] = []
    idx_offset = 0

    for images, targets in loader:
        probs = sess.run(None, {input_name: images.numpy().astype(np.float32)})[0]
        preds = np.argmax(probs, axis=1)
        confs = np.max(probs, axis=1)
        t_np = targets.numpy()

        y_true.append(t_np)
        y_pred.append(preds)

        for i in range(len(t_np)):
            fname = os.path.basename(ds.samples[idx_offset + i][0])
            p_idx = int(preds[i])
            t_idx = int(t_np[i])
            records.append({
                "filename": fname,
                "true_label": t_idx,
                "true_class": CLASS_NAMES[t_idx],
                "pred_label": p_idx,
                "pred_class": CLASS_NAMES[p_idx],
                "confidence": round(float(confs[i]), 5),
            })
        idx_offset += len(t_np)

    macro_f1 = 100.0 * float(
        f1_score(np.concatenate(y_true), np.concatenate(y_pred), average="macro", zero_division=0)
    )
    return macro_f1, records


def save_predictions_csv(records: List[Dict[str, object]], out_csv: str) -> None:
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["filename", "true_label", "true_class", "pred_label", "pred_class", "confidence"],
        )
        writer.writeheader()
        writer.writerows(records)


def benchmark_cpu(
    onnx_path: str,
    num_threads: int = 2,
    img_size: int = 256,
    warmup: int = 20,
    runs: int = 100,
) -> Dict[str, float]:
    import resource
    import sys

    size_mb = round(os.path.getsize(onnx_path) / (1024.0 * 1024.0), 3)
    sess = create_cpu_session(onnx_path, num_threads=num_threads)
    input_name = sess.get_inputs()[0].name
    x = np.random.randn(1, 3, img_size, img_size).astype(np.float32)

    for _ in range(warmup):
        sess.run(None, {input_name: x})

    latencies_ms: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {input_name: x})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_rss_mb = round(float(max_rss) / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0), 3)

    arr = np.array(latencies_ms, dtype=np.float64)
    med_ms = float(np.median(arr))
    mean_ms = float(np.mean(arr))
    return {
        "num_threads": num_threads,
        "model_size_mb": size_mb,
        "median_latency_ms": round(med_ms, 3),
        "median_fps": round(1000.0 / med_ms, 2),
        "mean_latency_ms": round(mean_ms, 3),
        "mean_fps": round(1000.0 / mean_ms, 2),
        "min_latency_ms": round(float(np.min(arr)), 3),
        "max_latency_ms": round(float(np.max(arr)), 3),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_latency_ms": round(float(np.percentile(arr, 99)), 3),
        "peak_rss_mb": peak_rss_mb,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Static INT8 ONNX export and CPU evaluation for Track B.")
    p.add_argument("--weights", required=True)
    p.add_argument("--images-dir", default="../DeepWeeds/images")
    p.add_argument("--labels-dir", default="../DeepWeeds/labels")
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--output-dir", default="runs/exp3_distillation")
    p.add_argument("--calib-samples", type=int, default=120)
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--num-threads", type=int, default=2)
    p.add_argument("--percentile", type=float, default=99.99)
    p.add_argument("--verify-fp32", action="store_true", help="Evaluate FP32 ONNX before quantization.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    train_csv = os.path.join(args.labels_dir, f"train_subset{args.subset}.csv")
    test_csv = os.path.join(args.labels_dir, f"test_subset{args.subset}.csv")

    fp32_path = os.path.join(args.output_dir, "model_fp32.onnx")
    int8_path = os.path.join(args.output_dir, "model_int8_static.onnx")

    export_fp32_onnx(args.weights, fp32_path, img_size=args.img_size)

    if args.verify_fp32:
        fp32_sess = create_cpu_session(fp32_path, num_threads=args.num_threads)
        fp32_clean, _ = evaluate_onnx(fp32_sess, args.images_dir, test_csv, mode="clean", img_size=args.img_size)
        fp32_corr, _ = evaluate_onnx(fp32_sess, args.images_dir, test_csv, mode="corrupted", img_size=args.img_size)
        fp32_rob = 0.5 * (fp32_clean + fp32_corr)
        print(
            f"[Check FP32 ONNX] Clean F1: {fp32_clean:.2f}% | "
            f"Corrupted F1: {fp32_corr:.2f}% | Robust F1: {fp32_rob:.2f}%"
        )

    quantize_to_static_int8(
        onnx_fp32_path=fp32_path,
        onnx_int8_path=int8_path,
        images_dir=args.images_dir,
        train_csv=train_csv,
        calib_samples=args.calib_samples,
        img_size=args.img_size,
        percentile=args.percentile,
    )

    print("[3/4] Evaluating Static INT8 ONNX on held-out test split...")
    sess = create_cpu_session(int8_path, num_threads=args.num_threads)
    clean_f1, clean_records = evaluate_onnx(sess, args.images_dir, test_csv, mode="clean", img_size=args.img_size)
    corr_f1, _ = evaluate_onnx(sess, args.images_dir, test_csv, mode="corrupted", img_size=args.img_size)
    robust_f1 = 0.5 * (clean_f1 + corr_f1)

    preds_path = os.path.join(args.output_dir, "predictions_track_b.csv")
    save_predictions_csv(clean_records, preds_path)

    print("[4/4] Running CPU efficiency benchmark (Batch=1)...")
    bench = benchmark_cpu(int8_path, num_threads=args.num_threads, img_size=args.img_size)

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
    print(f"Saved predictions -> {preds_path}")


if __name__ == "__main__":
    main()
