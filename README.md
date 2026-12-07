# AI Tree Competition — Track B Solution (Edge CPU Deployment)

Lightweight, corruption-robust weed classification pipeline built on **MobileNetV3-Large** (distilled from a **ConvNeXt** teacher) and quantized to **Selective Static INT8 (ONNX QDQ)** for real-time CPU-only inference on the **DeepWeeds** dataset (9 classes, `256x256`).

---

## 1. Benchmark & Accuracy Summary (`Test Subset 0`)

| Model Variant | Format & Precision | Clean Macro F1 | Corrupted Macro F1 | Robust Macro F1 | Model Size | Median Latency (P50) | Throughput |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Distilled Student (`exp3_distillation`)** | PyTorch / ONNX `FP32` | `96.030%` | `88.770%` | **`92.400%`** | `16.10 MB` | — | — |
| **Quantized Student (`exp3_distillation`)** | ONNX `Static INT8` (`QDQ`) | `95.205%` | `88.458%` | **`91.832%`** | **`8.730 MB`** | **`6.996 ms`** | **`142.94 FPS`** |

### Local PC CPU Efficiency Details (`AMD Ryzen 7 PRO 5850U`, `Static INT8`, `Batch=1`, `256x256`, `2 CPU Threads`)
* **Evaluation Environment:** Local PC (`AMD Ryzen 7 PRO 5850U`, Linux CPU-only execution via ONNX Runtime)
* **Median Latency (P50):** `6.996 ms` (`142.94 FPS`)
* **Mean Latency:** `7.072 ms` (`141.40 FPS`)
* **P95 / P99 Latency:** `7.564 ms` / `7.804 ms`
* **Peak Process Memory (RSS):** `100.059 MB` (`OS ru_maxrss`: Python + ONNX Runtime C++ + model weights)

---

## 2. Methodology & Quantization Architecture

1. **Knowledge Distillation (`train_kd.py`):**
   * Trained a `MobileNetV3-Large` student (`4.21M` parameters) using logit distillation from a high-accuracy `ConvNeXt` teacher combined with field-distortion augmentations (`Gaussian noise`, `blur`, `brightness/contrast shifts`, `JPEG compression`).
2. **Zero-Leakage Selective Static INT8 (`export_static_int8.py`):**
   * **Graph Export:** Legacy TorchScript ONNX export (`opset_version=17`) preserving fused `Conv+BN` blocks (`0.00%` FP32 export drop).
   * **Calibration:** Strict zero-leakage `TrainOnlyCalibrationReader` drawing exclusively from `train_subset0.csv` using `CalibrationMethod.Percentile` (`99.99%`) to prevent activation outliers under noise/HardSwish from stretching quantization scales.
   * **Selective Precision (`34` Sensitive Nodes Excluded):** Quantizes `Conv` and `Gemm` layers (`QUInt8` activations, `QInt8` per-channel weights) while keeping Squeeze-and-Excitation (`SE` `fc1`/`fc2`) attention gates and the final classification head (`classifier.3`) in `FP32`, limiting Robust Macro F1 drop to **`-0.568%`** (`-0.312%` on corrupted test data).

---

## 3. Repository & Artifacts Structure

```text
track_b_solution/
├── AI_Tree_Track_B_Technical_Report.pdf # Full Track B technical description report
├── dataset.py                           # DeepWeeds loader & deterministic corruption benchmark
├── model.py                             # MobileNetV3-Large student & checkpoint utilities
├── train.py                             # Baseline & teacher training script
├── train_kd.py                          # Knowledge distillation training script
├── export_static_int8.py                # FP32 ONNX export, Percentile Static INT8 quantization & CPU benchmark
├── generate_submission_and_pdf.py       # Standalone ONNX Runtime inference & efficiency PDF generator
├── requirements.txt                     # Python dependencies
└── runs/exp3_distillation/
    ├── best_model.pth                   # Distilled FP32 student weights (Robust F1: 92.400%)
    ├── model_int8_static.onnx           # Final Track B Static INT8 ONNX model (Robust F1: 91.832%)
    ├── submission_track_b.csv           # Official Track B submission CSV (3,507 rows)
    ├── predictions_track_b.csv          # Held-out test predictions & confidence scores
    ├── efficiency_report.json           # Accuracy, size, latency & Peak RSS memory report
    ├── efficiency_report.pdf            # Standalone Track B efficiency report PDF
    ├── metrics.json                     # Training & validation history
    ├── cm_clean_fp32.png                # FP32 confusion matrix (clean)
    ├── cm_corrupted_fp32.png           # FP32 confusion matrix (corrupted)
    ├── cm_clean_int8.png               # Static INT8 confusion matrix (clean)
    ├── cm_corrupted_int8.png           # Static INT8 confusion matrix (corrupted)
    ├── classification_report_fp32.txt   # Per-class precision/recall/F1 (FP32)
    └── classification_report_int8.txt   # Per-class precision/recall/F1 (Static INT8)
```

---

## 4. Reproduce Export, Quantization & Evaluation

```bash
python export_static_int8.py \
  --weights runs/exp3_distillation/best_model.pth \
  --images-dir ../DeepWeeds/images \
  --labels-dir ../DeepWeeds/labels \
  --subset 0 \
  --output-dir runs/exp3_distillation \
  --calib-samples 120 \
  --num-threads 2
```

## Track B Submission & Efficiency Report Generation

To generate the official Track B submission CSV (`runs/exp3_distillation/submission_track_b.csv`) and standalone efficiency report (`runs/exp3_distillation/efficiency_report.pdf`) from `model_int8_static.onnx`:

```bash
python3 generate_submission_and_pdf.py
```