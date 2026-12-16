"""Local CPU ONNX latency benchmark for trained YOLO11-Pose models (verifying main.tex 1-2 s/page CPU target)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from .oks_nms import FlowchartDetectorONNX


def benchmark_onnx_cpu(onnx_path: Path, images_dir: Path, imgsz: int, num_warmup: int = 3, max_images: int = 20) -> Dict[str, object]:
    det = FlowchartDetectorONNX(str(onnx_path), imgsz=imgsz)
    img_files = sorted(images_dir.rglob("*.png"))[:max_images]
    imgs = [cv2.imread(str(p)) for p in img_files]
    imgs = [im for im in imgs if im is not None]

    for im in imgs[:num_warmup]:
        det.predict(im)

    times_ms: List[float] = []
    det_counts: List[int] = []
    for im in imgs:
        t0 = time.perf_counter()
        res = det.predict(im)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        det_counts.append(len(res))

    mean_ms = float(np.mean(times_ms))
    return {
        "onnx_file": onnx_path.name,
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "imgsz": imgsz,
        "num_pages": len(imgs),
        "mean_ms": round(mean_ms, 1),
        "median_ms": round(float(np.median(times_ms)), 1),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 1),
        "fps": round(1000.0 / max(1e-6, mean_ms), 2),
        "avg_detections": round(float(np.mean(det_counts)), 1),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark ONNX YOLO11-Pose inference latency on local CPU")
    p.add_argument("--onnx", type=str, required=True)
    p.add_argument("--images-dir", type=str, required=True)
    p.add_argument("--imgsz", type=int, default=1280)
    args = p.parse_args()
    rep = benchmark_onnx_cpu(Path(args.onnx), Path(args.images_dir), args.imgsz)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
