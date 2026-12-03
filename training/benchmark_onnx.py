"""
Emotix AI - ONNX Export & Latency Benchmark (PyTorch vs. ONNX Runtime)
Measures real inference latency before and after exporting ResNet-18 to ONNX.
Never fabricates latency numbers — outputs exact measured timings.

Usage:
    python training/benchmark_onnx.py
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import onnxruntime as ort
import torch

from config.settings import settings
from src.model.architecture import build_emotion_model
from src.model.utils import generate_starter_weights_if_missing


def export_and_benchmark_onnx(
    weights_path: Path = settings.MODEL_WEIGHTS_PATH,
    onnx_path: Path = settings.ONNX_MODEL_PATH,
    runs: int = 30,
) -> dict:
    weights_path = generate_starter_weights_if_missing(weights_path, num_classes=settings.NUM_CLASSES)
    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    model = build_emotion_model(
        num_classes=settings.NUM_CLASSES,
        pretrained=False,
        device="cpu",
        weights_path=str(weights_path),
        model_type="resnet18",
    )
    model.eval()

    dummy_input = torch.randn(1, 3, settings.IMAGE_SIZE, settings.IMAGE_SIZE)

    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False,
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    # Verify numerical parity
    with torch.no_grad():
        torch_out = model(dummy_input).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(["logits"], {"input": dummy_input.numpy()})[0]
    max_diff = float(np.max(np.abs(torch_out - ort_out)))

    # Warmup both runtimes
    np_input = dummy_input.numpy()
    for _ in range(5):
        with torch.no_grad():
            _ = model(dummy_input)
        _ = session.run(["logits"], {"input": np_input})

    # Benchmark PyTorch CPU
    pt_latencies = []
    with torch.no_grad():
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(dummy_input)
            pt_latencies.append((time.perf_counter() - t0) * 1000.0)

    # Benchmark ONNX Runtime CPU
    ort_latencies = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = session.run(["logits"], {"input": np_input})
        ort_latencies.append((time.perf_counter() - t0) * 1000.0)

    pt_mean = float(np.mean(pt_latencies))
    ort_mean = float(np.mean(ort_latencies))
    speedup = pt_mean / ort_mean if ort_mean > 0 else 0.0

    results = {
        "onnx_path": str(onnx_path),
        "max_numerical_diff": round(max_diff, 7),
        "runs": runs,
        "pytorch_cpu": {
            "mean_ms": round(pt_mean, 2),
            "p95_ms": round(float(np.percentile(pt_latencies, 95)), 2),
            "theoretical_fps": round(1000.0 / pt_mean, 1) if pt_mean > 0 else 0.0,
        },
        "onnxruntime_cpu": {
            "mean_ms": round(ort_mean, 2),
            "p95_ms": round(float(np.percentile(ort_latencies, 95)), 2),
            "theoretical_fps": round(1000.0 / ort_mean, 1) if ort_mean > 0 else 0.0,
        },
        "speedup_ratio": round(speedup, 2),
    }

    out_json = Path("outputs/metrics/onnx_benchmark.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== ONNX Runtime Optimization Benchmark ===")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export ResNet-18 to ONNX and benchmark latency")
    parser.add_argument("--weights_path", type=str, default=str(settings.MODEL_WEIGHTS_PATH))
    parser.add_argument("--onnx_path", type=str, default=str(settings.ONNX_MODEL_PATH))
    parser.add_argument("--runs", type=int, default=30)
    args = parser.parse_args()
    export_and_benchmark_onnx(Path(args.weights_path), Path(args.onnx_path), runs=args.runs)
