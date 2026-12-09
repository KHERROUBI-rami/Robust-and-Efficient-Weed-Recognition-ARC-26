# AI Tree Competition: Track B Solution (Edge CPU Deployment)

A lightweight, corruption-robust weed classification pipeline. The student model is **MobileNetV3-Large**, distilled from a **ConvNeXt** teacher, and quantized to **Selective Static INT8 (ONNX QDQ)** for CPU-only inference on the **DeepWeeds** dataset (9 classes, `256x256` input).

---

## 1. Results Summary (`Test Subset 0`, `n = 3,507`)

### Local Workstation Evaluation (`AMD Ryzen 7 PRO 5850U`)
| Model | Format & Precision | Clean Macro F1 | Corrupted Macro F1 | Robust Macro F1 | Model Size | Median Latency (P50) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Distilled student (`exp3_distillation`) | PyTorch / ONNX FP32 | 96.030% | 88.770% | 92.400% | 16.10 MB | n/a |
| Quantized student (`model_int8_static.onnx`) | ONNX Static INT8 (QDQ) | 95.205% | 88.458% | **91.832%** | **8.730 MB** | **6.996 ms** |

**Metric definitions (please read before comparing with other models):**
* **Clean Macro F1:** Macro F1 on the unmodified test images.
* **Corrupted Macro F1:** Macro F1 on the all-at-once stacked corruption set (4 corruptions applied together to each image). It is **not** an average over single corruptions.
* **Robust Macro F1:** `0.5 × (Clean + Corrupted)`, as defined for this report.

### Local CPU Efficiency (`AMD Ryzen 7 PRO 5850U`, Linux, ONNX Runtime, Static INT8)
* **Setup:** `Batch = 1`, `256x256` input, `2 CPU threads`, 100 timed runs after warmup.
* **Median latency (P50):** 6.996 ms (142.94 FPS)
* **Mean latency:** 7.072 ms (141.40 FPS)
* **P95 / P99 latency:** 7.564 ms / 7.804 ms
* **Peak process memory (RSS):** 100.059 MB (Python + ONNX Runtime + model weights)

---

## 2. Raspberry Pi 4 Target Hardware Benchmark (`model_int8_static.onnx`)

Full evaluation of our primary Static INT8 model (`model_int8_static.onnx`, A8W8, 8.730 MB) on target edge hardware (**Raspberry Pi 4**, Cortex-A72, ARM64) across the complete official test set (`n = 3,507`, all 9 classes, all 8 evaluation conditions).

### Aggregate Performance Summary
| Metric | Measured Value |
| :--- | :---: |
| **Primary Six-Condition Aggregate Macro F1** | **95.197%** |
| **Primary Six-Condition Aggregate Accuracy** | **96.208%** |
| **Worst-Case Individual Condition Macro F1** | **94.23%** (`blur`) |
| **Mean Inference Latency (across all 8 conditions)** | **151.810 ms** |

### Per-Condition Breakdown (`n = 3,507` per condition)
| Evaluation Condition | Accuracy | Macro F1 |
| :--- | :---: | :---: |
| `clean` | 96.86% | 96.11% |
| `brightness_contrast` | 95.78% | 94.67% |
| `blur` | 95.35% | 94.23% |
| `jpeg` | 96.24% | 95.08% |
| `noise` | 96.46% | 95.42% |
| `scale_crop` | 96.55% | 95.68% |
| `compound` (primary 4-way stacked corruptions) | 90.39% | 88.11% |
| `v2_compound` (extended stacked corruptions) | 87.45% | 85.07% |

---

## 3. Methodology

1. **Knowledge distillation (`train_kd.py`):**
   * A `MobileNetV3-Large` student (4.21M parameters) is trained with logit distillation from a `ConvNeXt` teacher.
   * Field-style augmentations are applied during training: Gaussian noise, blur, brightness/contrast shifts, and JPEG compression.

2. **Selective Static INT8 quantization (`export_static_int8.py`):**
   * **Export:** TorchScript-based ONNX export (`opset_version=17`) that keeps fused `Conv+BN` blocks. FP32 export drop: 0.00%.
   * **Calibration:** `TrainOnlyCalibrationReader` draws only from `train_subset0.csv`, so no test data is used. Uses `CalibrationMethod.Percentile` (99.99%) to limit the effect of activation outliers.
   * **Selective precision:** `Conv` and `Gemm` layers are quantized (`QUInt8` activations, `QInt8` per-channel weights). 34 sensitive nodes stay in FP32: the Squeeze-and-Excitation gates (`fc1`/`fc2`) and the final classifier head (`classifier.3`).
   * **Accuracy cost:** Robust Macro F1 drops by 0.568% from FP32 to INT8.

---

## 4. Repository Structure

```text
track_b_solution/
├── AI_Tree_Track_B_Technical_Report.pdf  # Full Track B technical report
├── dataset.py                            # DeepWeeds loader & deterministic corruption benchmark
├── model.py                              # MobileNetV3-Large student & checkpoint utilities
├── train.py                              # Baseline & teacher training
├── train_kd.py                           # Knowledge distillation training
├── export_static_int8.py                 # FP32 ONNX export, Static INT8 quantization, CPU benchmark
├── generate_submission_and_pdf.py        # Standalone ONNX Runtime inference & efficiency PDF
├── requirements.txt                      # Python dependencies
└── runs/exp3_distillation/
    ├── best_model.pth                    # Distilled FP32 student weights
    ├── model_int8_static.onnx            # Final Track B Static INT8 model
    ├── submission_track_b.csv            # Official Track B submission (3,507 rows)
    ├── predictions_track_b.csv           # Test predictions & confidence scores
    ├── efficiency_report.json            # Accuracy, size, latency & peak RSS
    ├── efficiency_report.pdf             # Efficiency report
    ├── metrics.json                      # Training & validation history
    ├── cm_clean_fp32.png                 # FP32 confusion matrix (clean)
    ├── cm_corrupted_fp32.png             # FP32 confusion matrix (corrupted)
    ├── cm_clean_int8.png                 # INT8 confusion matrix (clean)
    ├── cm_corrupted_int8.png             # INT8 confusion matrix (corrupted)
    ├── classification_report_fp32.txt    # Per-class precision/recall/F1 (FP32)
    └── classification_report_int8.txt    # Per-class precision/recall/F1 (INT8)
```

---

## 5. Reproduce Export & Quantization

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

## 6. Generate Submission & Efficiency Report

Creates `submission_track_b.csv` and `efficiency_report.pdf` from `model_int8_static.onnx`:

```bash
python3 generate_submission_and_pdf.py
```

To regenerate the full technical report from `efficiency_report.json`:

```bash
python3 generate_technical_report.py
```

---

## 7. Notes on Comparability

* Latency numbers reflect each specific hardware target: **6.996 ms** median on the `AMD Ryzen 7 PRO 5850U` workstation and **151.810 ms** mean on the `Raspberry Pi 4` edge target.
* Benchmarks on other devices should use the same test subset (`n = 3,507`), the same `Batch = 1` protocol, and report the file hashes of the model and test images.