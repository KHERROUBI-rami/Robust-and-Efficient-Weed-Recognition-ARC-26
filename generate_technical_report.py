import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
)


ROOT = Path(__file__).resolve().parent
EFFICIENCY_PATH = ROOT / "runs" / "exp3_distillation" / "efficiency_report.json"
OUTPUT_PATH = ROOT / "AI_Tree_Track_B_Technical_Report.pdf"


def page_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawRightString(
        A4[0] - 16 * mm,
        10 * mm,
        f"AI Tree Competition - Track B Technical Report | Page {doc.page}",
    )
    canvas.restoreState()


def main():
    with EFFICIENCY_PATH.open() as f:
        report = json.load(f)

    eff = report["efficiency"]
    pi = report["raspberry_pi_4"]
    clean_f1 = report["test_clean_macro_f1"]
    corrupted_f1 = report["test_corrupted_macro_f1"]
    robust_f1 = report["test_robust_macro_f1"]

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#0f172a"),
        fontSize=20,
        leading=24,
        spaceAfter=8,
    )
    heading_style = ParagraphStyle(
        "HeadingCustom",
        parent=styles["Heading1"],
        textColor=colors.HexColor("#0f766e"),
        fontSize=15,
        leading=18,
        spaceBefore=8,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#1e293b"),
    )
    small_style = ParagraphStyle(
        "SmallCustom",
        parent=body_style,
        fontSize=8.2,
        leading=11,
    )

    doc = SimpleDocTemplate(
        str(OUTPUT_PATH),
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=16 * mm,
        title="AI Tree Competition - Track B Technical Report",
        author="KHERROUBI-rami",
    )

    story = []
    story.append(Paragraph(
        "AI TREE COMPETITION - TRACK B<br/>"
        "(EDGE CPU DEPLOYMENT)",
        title_style,
    ))
    story.append(Paragraph(
        "Corruption-Robust Weed Classification via Knowledge Distillation "
        "&amp; Selective Static INT8 Quantization",
        ParagraphStyle(
            "Subtitle",
            parent=body_style,
            alignment=TA_CENTER,
            fontSize=12,
            leading=16,
        ),
    ))
    story.append(Spacer(1, 5 * mm))
    story.append(Paragraph(
        "<b>Dataset:</b> DeepWeeds, 9 classes, 256 x 256 RGB, Subset 0<br/>"
        "<b>Student:</b> MobileNetV3-Large (4.21M parameters)<br/>"
        "<b>Teacher:</b> ConvNeXt<br/>"
        "<b>Target runtime:</b> ONNX Runtime CPU (INT8 QDQ)",
        body_style,
    ))
    story.append(Spacer(1, 6 * mm))
    story.append(Paragraph("1. Executive Summary", heading_style))
    story.append(Paragraph(
        "Track B requires accurate classification of invasive weed species on clean "
        "and visually degraded field images under compact edge-computing constraints. "
        "The final deployed model uses a distilled MobileNetV3-Large student and "
        "selective static INT8 quantization with sensitive Squeeze-and-Excitation "
        "(SE) and classifier nodes preserved in FP32.",
        body_style,
    ))
    story.append(Spacer(1, 3 * mm))
    metric_table = [
        ["Metric", "Value"],
        ["Clean Macro F1", f"{clean_f1:.3f}%"],
        ["Corrupted Macro F1", f"{corrupted_f1:.3f}%"],
        ["Robust Macro F1", f"{robust_f1:.3f}%"],
        ["Model size", f"{eff['model_size_mb']:.3f} MB"],
        ["Median latency", f"{eff['median_latency_ms']:.3f} ms"],
        ["Median throughput", f"{eff['median_fps']:.2f} FPS"],
        ["Peak process RSS", f"{eff['peak_rss_mb']:.3f} MB"],
    ]
    table = Table(metric_table, colWidths=[75 * mm, 55 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(table)

    story.append(Paragraph("2. Evaluation Protocol", heading_style))
    story.append(Paragraph(
        "<b>Clean mode:</b> held-out test images resized to 256 x 256 and normalized "
        "with ImageNet channel statistics.<br/>"
        "<b>Corrupted mode:</b> identical test images subjected to deterministic Gaussian "
        "noise, Gaussian defocus blur, brightness/contrast shifts, and JPEG artifacts.<br/>"
        "<b>Robust Macro F1:</b> 0.5 x (Clean Macro F1 + Corrupted Macro F1).",
        body_style,
    ))

    story.append(PageBreak())
    story.append(Paragraph("3. Iterative Experimental Progression", heading_style))
    experiment_table = [
        ["Stage", "Training or optimization", "Clean F1", "Corrupted F1", "Robust F1"],
        ["Exp 1 baseline", "Clean supervised training", "High", "Low", "Baseline"],
        ["Exp 2 robust augmentation", "Field distortions during training", "~94.8%", "~86.5%", "~90.65%"],
        ["Exp 3 distillation FP32", "ConvNeXt-to-MobileNetV3 logit distillation", "96.030%", "88.770%", "92.400%"],
        ["Exp 3 naive INT8", "Full-graph static INT8 / MinMax", "92.236%", "83.756%", "87.996%"],
        ["Exp 3 final INT8", "Percentile + selective SE/head preservation", f"{clean_f1:.3f}%", f"{corrupted_f1:.3f}%", f"{robust_f1:.3f}%"],
    ]
    table = Table(experiment_table, colWidths=[34 * mm, 57 * mm, 22 * mm, 28 * mm, 22 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("FONTSIZE", (0, 0), (-1, -1), 7.5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(table)
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(
        "Experiment 1 showed that clean-only training overfit fragile clean-image "
        "textures. Experiment 2 added stochastic field distortions during training. "
        "Experiment 3 added ConvNeXt teacher logit distillation and recovered most of "
        "the accuracy lost by the naive full-graph INT8 conversion.",
        body_style,
    ))
    story.append(Paragraph("4. Knowledge Distillation", heading_style))
    story.append(Paragraph(
        "The student minimized a composite objective combining ground-truth "
        "cross-entropy with temperature-scaled KL divergence against the ConvNeXt "
        "teacher logits:",
        body_style,
    ))
    story.append(Spacer(1, 2 * mm))
    story.append(Paragraph(
        "<b>L<sub>KD</sub> = (1 - alpha) L<sub>CE</sub>(y, sigma(z<sub>s</sub>)) "
        "+ alpha T<sup>2</sup> D<sub>KL</sub>(sigma(z<sub>t</sub>/T) || "
        "sigma(z<sub>s</sub>/T))</b>",
        body_style,
    ))

    story.append(PageBreak())
    story.append(Paragraph("5. Zero-Leakage Static INT8 Engineering", heading_style))
    bottlenecks = [
        ["Bottleneck", "Root cause", "Solution"],
        ["ONNX graph decomposition", "Torch dynamo export fragmented HardSwish and SE blocks.", "Legacy TorchScript export, opset 17, constant folding."],
        ["Activation outliers", "MinMax stretched ranges around corrupted-image extremes.", "Percentile calibration at 99.99% on 120 train-only samples."],
        ["SE and head sensitivity", "Integer attention masks and final logits lost signal.", "Quantize Conv/Gemm while excluding sensitive SE and classifier nodes."],
    ]
    table = Table(bottlenecks, colWidths=[42 * mm, 60 * mm, 61 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(table)
    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(
        "<b>Strict calibration guarantee:</b> calibration data was drawn exclusively "
        "from train_subset0.csv. No validation or test images were used. Half of the "
        "120 calibration images received deterministic field distortions.",
        body_style,
    ))

    story.append(Paragraph("6. CPU Deployment Benchmarks", heading_style))
    story.append(Paragraph(
        "<b>Host platform:</b> PC with an AMD Ryzen 7 PRO 5850U running x86_64 Linux. "
        "The benchmark used ONNX Runtime CPUExecutionProvider, "
        "graph optimization enabled, two intra-operation threads, batch size 1, and "
        "256 x 256 input. Values below come directly from "
        "runs/exp3_distillation/efficiency_report.json. The Raspberry Pi 4 results "
        "below are measurements of the same model on ARM64 hardware; latency is "
        "hardware-dependent and should not be compared as if measured on the same platform.",
        body_style,
    ))
    benchmark = [
        ["Efficiency metric", "Measured value"],
        ["Model artifact size", f"{eff['model_size_mb']:.3f} MB"],
        ["Median latency (P50)", f"{eff['median_latency_ms']:.3f} ms"],
        ["Median throughput", f"{eff['median_fps']:.2f} FPS"],
        ["Mean latency / throughput", f"{eff['mean_latency_ms']:.3f} ms / {eff['mean_fps']:.2f} FPS"],
        ["P95 / P99 latency", f"{eff['p95_latency_ms']:.3f} / {eff['p99_latency_ms']:.3f} ms"],
        ["Peak process RSS", f"{eff['peak_rss_mb']:.3f} MB"],
        ["Benchmark conditions", f"{eff['num_threads']} threads; 20 warmups; 100 timed runs"],
    ]
    table = Table(benchmark, colWidths=[75 * mm, 75 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(table)

    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(
        f"<b>Raspberry Pi 4:</b> {pi['device']} ({pi['cpu']}, {pi['architecture']}), "
        f"same model ({pi['model_precision']}), {pi['test_images']:,} test images "
        f"across {pi['class_count']} classes. The reported mean inference latency "
        f"across eight conditions is "
        f"{pi['mean_inference_latency_ms_across_8_conditions']:.3f} ms. "
        f"The six-condition mean is {pi['six_condition_aggregate_status']}; "
        f"the captured run notes: {pi['evaluation_order_note']}. "
        "Per-run timing percentiles and thread-count details were not included in "
        "the available Pi benchmark output.",
        body_style,
    ))
    pi_conditions = pi["conditions"]
    pi_benchmark = [
        ["Condition", "Accuracy", "Macro F1"],
        ["Clean", f"{pi_conditions['clean']['accuracy']:.2f}%", f"{pi_conditions['clean']['macro_f1']:.2f}%"],
        ["Brightness/contrast", f"{pi_conditions['brightness_contrast']['accuracy']:.2f}%", f"{pi_conditions['brightness_contrast']['macro_f1']:.2f}%"],
        ["Blur", f"{pi_conditions['blur']['accuracy']:.2f}%", f"{pi_conditions['blur']['macro_f1']:.2f}%"],
        ["JPEG", f"{pi_conditions['jpeg']['accuracy']:.2f}%", f"{pi_conditions['jpeg']['macro_f1']:.2f}%"],
        ["Noise", f"{pi_conditions['noise']['accuracy']:.2f}%", f"{pi_conditions['noise']['macro_f1']:.2f}%"],
        ["Scale/crop", f"{pi_conditions['scale_crop']['accuracy']:.2f}%", f"{pi_conditions['scale_crop']['macro_f1']:.2f}%"],
        ["Compound (our settings)", f"{pi_conditions['compound_4way_our_settings']['accuracy']:.2f}%", f"{pi_conditions['compound_4way_our_settings']['macro_f1']:.2f}%"],
        ["Compound (V2 settings)", f"{pi_conditions['compound_4way_v2_settings']['accuracy']:.2f}%", f"{pi_conditions['compound_4way_v2_settings']['macro_f1']:.2f}%"],
        ["Provisional mean, six individual conditions", f"{pi['six_condition_mean_accuracy']:.3f}%", f"{pi['six_condition_mean_macro_f1']:.3f}%"],
        ["Worst case, six individual conditions", "N/A", f"{pi['six_condition_worst_macro_f1']:.2f}% (blur)"],
    ]
    table = Table(pi_benchmark, colWidths=[75 * mm, 37.5 * mm, 37.5 * mm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f766e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(table)

    story.append(PageBreak())
    story.append(Paragraph("7. Repository Deliverables", heading_style))
    deliverables = [
        "runs/exp3_distillation/best_model.pth - distilled FP32 student checkpoint",
        "runs/exp3_distillation/model_int8_static.onnx - final selective static INT8 model",
        "runs/exp3_distillation/predictions_track_b.csv - held-out test predictions",
        "runs/exp3_distillation/efficiency_report.json - machine-readable accuracy and benchmark values",
        "runs/exp3_distillation/classification_report_fp32.txt - FP32 per-class metrics",
        "runs/exp3_distillation/classification_report_int8.txt - INT8 per-class metrics",
        "runs/exp3_distillation/submission_track_b.csv - competition submission probabilities",
    ]
    for item in deliverables:
        story.append(Paragraph("&bull; " + item, small_style))

    story.append(Spacer(1, 4 * mm))
    story.append(Paragraph(
        "<b>Benchmark scope:</b> latency and throughput are hardware-, runtime-, and "
        "thread-configuration-dependent. The repository records 20 warmup runs and "
        "100 timed runs for the benchmark represented in efficiency_report.json.",
        body_style,
    ))

    doc.build(story, onFirstPage=page_footer, onLaterPages=page_footer)
    print(f"[OK] Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
