"""
One-command runner for Google Colab GPU (G4 / H100 / A100 / L4 / T4) with Google Drive persistence.
Unpacks /content/drive/MyDrive/diplom/gost_dataset_3000.tar, trains all 4 YOLO11-Pose models
(nano & small x 1024 & 1280), runs val / test_clean / test_corrupted eval + OKS-NMS ablation,
exports ONNX, and backs up every model to /content/drive/MyDrive/diplom/models/ immediately.
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from .train_yolo import (
    _extract_val_metrics,
    _write_split_yaml,
    evaluate_arrow_oks_nms_ablation,
)


def _auto_batch(vram_gb: float, model_name: str, imgsz: int) -> int:
    """Chooses safe, fast batch size based on detected GPU VRAM."""
    is_small = "11s" in model_name
    if vram_gb >= 70:  # G4 (96GB) / H100 (80GB) / A100-80GB
        return 24 if (is_small and imgsz >= 1280) else 32
    if vram_gb >= 35:  # A100-40GB
        return 16 if (is_small and imgsz >= 1280) else 24
    if vram_gb >= 20:  # L4 (24GB)
        return 12 if imgsz >= 1280 else 16
    # T4 (16GB)
    return 6 if (is_small and imgsz >= 1280) else 8


def main() -> None:
    from ultralytics import YOLO

    parser = argparse.ArgumentParser()
    parser.add_argument("--drive-root", type=str, default="/content/drive/MyDrive/diplom")
    parser.add_argument("--work-root", type=str, default="/content")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    drive_root = Path(args.drive_root)
    work_root = Path(args.work_root)
    tar_path = drive_root / "gost_dataset_3000.tar"
    dataset_dir = work_root / "full_dataset"
    runs_dir = work_root / "runs_gost"
    drive_models_dir = drive_root / "models"
    drive_models_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Print GPU info
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
    print(f"=== HARDWARE: {gpu_name} ({vram_gb:.1f} GB VRAM) ===", flush=True)

    # 2. Extract dataset if not already present on fast local SSD
    if not (dataset_dir / "images" / "train").exists():
        assert tar_path.exists(), f"Archive not found at {tar_path}! Did you mount Google Drive?"
        t0 = time.time()
        print(f"[*] Extracting {tar_path} ({tar_path.stat().st_size/(1024**3):.2f} GB) to {work_root}...", flush=True)
        subprocess.run(["tar", "-xf", str(tar_path), "-C", str(work_root)], check=True)
        print(f"[OK] Extracted in {time.time() - t0:.1f}s!", flush=True)
    else:
        print(f"[*] Dataset already extracted at {dataset_dir}", flush=True)

    yaml_val = _write_split_yaml(dataset_dir, "images/val", runs_dir / "data_val.yaml")
    yaml_clean = _write_split_yaml(dataset_dir, "images/test_clean", runs_dir / "data_test_clean.yaml")
    yaml_corr = _write_split_yaml(dataset_dir, "images/test_corrupted", runs_dir / "data_test_corrupted.yaml")

    experiments = [
        ("yolo11n-pose.pt", 1024),
        ("yolo11n-pose.pt", 1280),
        ("yolo11s-pose.pt", 1024),
        ("yolo11s-pose.pt", 1280),
    ]

    all_reports: List[Dict[str, Any]] = []
    cache_mode = "ram" if vram_gb >= 35 else "disk"

    for model_name, imgsz in experiments:
        run_name = f"{model_name.replace('.pt', '')}_img{imgsz}"
        drive_run_dir = drive_models_dir / run_name
        drive_metrics = drive_run_dir / "metrics.json"

        # Auto-resume if this run was already completed & saved to Drive
        if drive_metrics.exists() and (drive_run_dir / "best.onnx").exists():
            print(f"[SKIP] {run_name} already completed on Drive ({drive_run_dir})", flush=True)
            all_reports.append(json.loads(drive_metrics.read_text(encoding="utf-8")))
            continue

        batch = _auto_batch(vram_gb, model_name, imgsz)
        print(f"\n{'='*72}\n[*] TRAINING {run_name} | epochs={args.epochs} | batch={batch} | cache={cache_mode}\n{'='*72}", flush=True)
        t0 = time.time()

        model = YOLO(model_name)
        model.train(
            data=str(yaml_val),
            epochs=args.epochs,
            imgsz=imgsz,
            batch=batch,
            device=0,
            workers=8,
            project=str(runs_dir),
            name=run_name,
            exist_ok=True,
            patience=args.patience,
            cos_lr=True,
            amp=True,
            cache=cache_mode,
            mosaic=0.0,
            mixup=0.0,
            copy_paste=0.0,
            fliplr=0.0,
            flipud=0.0,
            degrees=0.0,
            perspective=0.0,
            shear=0.0,
            erasing=0.0,
            scale=0.15,
            translate=0.05,
            hsv_h=0.01,
            hsv_s=0.10,
            hsv_v=0.12,
            seed=args.seed,
            plots=True,
        )
        train_sec = round(time.time() - t0, 1)

        run_out = runs_dir / run_name
        best_pt = run_out / "weights" / "best.pt"
        best_model = YOLO(str(best_pt))

        print(f"[*] Evaluating {run_name} on val / test_clean / test_corrupted...", flush=True)
        val_m = _extract_val_metrics(best_model.val(data=str(yaml_val), imgsz=imgsz, batch=batch, device=0, plots=False))
        clean_m = _extract_val_metrics(best_model.val(data=str(yaml_clean), imgsz=imgsz, batch=batch, device=0, plots=False))
        corr_m = _extract_val_metrics(best_model.val(data=str(yaml_corr), imgsz=imgsz, batch=batch, device=0, plots=False))

        print(f"[*] Exporting {run_name} to ONNX (imgsz={imgsz})...", flush=True)
        onnx_path = Path(best_model.export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False))
        pt_mb = round(best_pt.stat().st_size / (1024 * 1024), 2)
        onnx_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)

        print(f"[*] Running OKS-NMS vs IoU-NMS arrow ablation on test_clean & test_corrupted...", flush=True)
        abl_clean = evaluate_arrow_oks_nms_ablation(onnx_path, dataset_dir, "test_clean", imgsz, max_images=323)
        abl_corr = evaluate_arrow_oks_nms_ablation(onnx_path, dataset_dir, "test_corrupted", imgsz, max_images=324)

        entry = {
            "run_name": run_name,
            "gpu": gpu_name,
            "model": model_name,
            "imgsz": imgsz,
            "epochs": args.epochs,
            "batch": batch,
            "train_seconds": train_sec,
            "pt_size_mb": pt_mb,
            "onnx_size_mb": onnx_mb,
            "val": val_m,
            "test_clean": clean_m,
            "test_corrupted": corr_m,
            "arrow_ablation_test_clean": abl_clean,
            "arrow_ablation_test_corrupted": abl_corr,
        }
        all_reports.append(entry)

        # Immediately back up weights, plots, and metrics to Google Drive!
        drive_run_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, drive_run_dir / "best.pt")
        shutil.copy2(onnx_path, drive_run_dir / "best.onnx")
        for fname in ("results.png", "results.csv", "confusion_matrix_normalized.png", "BoxPR_curve.png", "PosePR_curve.png"):
            src_f = run_out / fname
            if src_f.exists():
                shutil.copy2(src_f, drive_run_dir / fname)
        drive_metrics.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
        (drive_models_dir / "comparison_report.json").write_text(
            json.dumps(all_reports, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[SAVED TO DRIVE] {drive_run_dir} (ONNX={onnx_mb} MB, time={train_sec}s)", flush=True)

        del model, best_model
        gc.collect()
        torch.cuda.empty_cache()

    # Final summary table
    print("\n" + "=" * 110)
    print(f"{'Run':22s} | {'Clean mAP50':11s} | {'Clean 50-95':11s} | {'Clean Pose50':12s} | {'Corr mAP50':10s} | {'Corr 50-95':10s} | {'Arrow F1 (OKS)':14s} | {'ONNX MB':7s} | {'Time':6s}")
    print("-" * 110)
    for r in all_reports:
        cm, km = r["test_clean"], r["test_corrupted"]
        af1_c = r["arrow_ablation_test_corrupted"]["oks_nms"]["arrow_f1"]
        print(
            f"{r['run_name']:22s} | {cm['box_mAP50']:11.4f} | {cm['box_mAP50_95']:11.4f} | {cm['pose_mAP50']:12.4f} | "
            f"{km['box_mAP50']:10.4f} | {km['box_mAP50_95']:10.4f} | {af1_c:14.4f} | {r['onnx_size_mb']:7.2f} | {r['train_seconds']:5.0f}s"
        )
    print("=" * 110)
    print(f"[ALL DONE] Full report saved at: {drive_models_dir / 'comparison_report.json'}", flush=True)


if __name__ == "__main__":
    main()
