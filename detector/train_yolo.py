"""
Training, multi-slice evaluation (val / test_clean / test_corrupted), OKS-NMS ablation,
and ONNX export for YOLO11-Pose (nano & small at 1024 & 1280) on GOST 19.701-90 flowcharts.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import yaml

from .oks_nms import (
    ARROW_CLASS_ID,
    CLASS_NAMES,
    KEYPOINT_CLASS_IDS,
    Detection,
    _bbox_iou_matrix,
    compute_arrow_oks,
    hybrid_oks_nms,
)


def _write_split_yaml(dataset_root: Path, val_subdir: str, out_yaml: Path) -> Path:
    cfg = {
        "path": str(dataset_root.resolve()),
        "train": "images/train",
        "val": val_subdir,
        "kpt_shape": [2, 3],
        "flip_idx": [0, 1],
        "names": {int(k): v for k, v in CLASS_NAMES.items()},
    }
    out_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out_yaml


def _load_gt_labels(label_path: Path, w: int, h: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loads YOLO11-Pose ground-truth labels in pixel coordinates: (boxes_xyxy, class_ids, kpts_xyv)."""
    boxes, cids, kpts = [], [], []
    if not label_path.exists():
        return np.zeros((0, 4)), np.zeros((0,), dtype=int), np.zeros((0, 2, 3))
    for ln in label_path.read_text(encoding="utf-8").splitlines():
        toks = ln.strip().split()
        if len(toks) != 11:
            continue
        cid = int(toks[0])
        xc, yc, bw, bh = (float(toks[i]) for i in range(1, 5))
        xt, yt, vt = float(toks[5]) * w, float(toks[6]) * h, float(toks[7])
        xh, yh, vh = float(toks[8]) * w, float(toks[9]) * h, float(toks[10])
        boxes.append([(xc - bw * 0.5) * w, (yc - bh * 0.5) * h, (xc + bw * 0.5) * w, (yc + bh * 0.5) * h])
        cids.append(cid)
        kpts.append([[xt, yt, vt], [xh, yh, vh]])
    if not boxes:
        return np.zeros((0, 4)), np.zeros((0,), dtype=int), np.zeros((0, 2, 3))
    return np.array(boxes, dtype=np.float32), np.array(cids, dtype=int), np.array(kpts, dtype=np.float32)


def _standard_classwise_iou_nms(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    kpts_xyv: np.ndarray,
    conf_thr: float = 0.25,
    iou_thr: float = 0.55,
) -> List[Detection]:
    """Standard class-wise IoU-NMS across ALL classes (baseline for OKS-NMS ablation)."""
    mask = scores >= conf_thr
    boxes_xyxy, scores, class_ids, kpts_xyv = boxes_xyxy[mask], scores[mask], class_ids[mask].astype(int), kpts_xyv[mask]
    out: List[Detection] = []
    for cid in np.unique(class_ids):
        idx = np.where(class_ids == cid)[0]
        order = idx[np.argsort(-scores[idx])]
        while len(order) > 0:
            best = int(order[0])
            b = boxes_xyxy[best]
            if cid in KEYPOINT_CLASS_IDS:
                kp = kpts_xyv[best]
                out.append(Detection(cid, CLASS_NAMES[cid], float(scores[best]), tuple(map(float, b)),
                                     tail=(float(kp[0, 0]), float(kp[0, 1])), head=(float(kp[1, 0]), float(kp[1, 1])),
                                     tail_conf=float(kp[0, 2]), head_conf=float(kp[1, 2])))
            else:
                out.append(Detection(cid, CLASS_NAMES[cid], float(scores[best]), tuple(map(float, b))))
            if len(order) == 1:
                break
            rest = order[1:]
            ious = _bbox_iou_matrix(boxes_xyxy[best], boxes_xyxy[rest])
            order = rest[ious < iou_thr]
    return out


def evaluate_arrow_oks_nms_ablation(
    onnx_path: Path,
    dataset_root: Path,
    split_name: str,
    imgsz: int,
    max_images: int = 120,
    conf_thr: float = 0.30,
) -> Dict[str, Any]:
    """
    Runs ONNX inference comparing standard IoU-NMS vs Hybrid OKS-NMS specifically on arrows
    (class 7) and blocks (classes 0..6, 8) over `split_name` (test_clean / test_corrupted).
    Computes Arrow Precision/Recall/F1, strict OKS@50/75, and mean tail/head pixel & normalized error!
    """
    import onnxruntime as ort
    from .oks_nms import letterbox_image

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    in_name = sess.get_inputs()[0].name

    img_dir = dataset_root / "images" / split_name
    lbl_dir = dataset_root / "labels" / split_name
    img_files = sorted(img_dir.glob("*.png"))[:max_images]

    stats = {
        "iou_nms": {"tp": 0, "fp": 0, "fn": 0, "tail_err_px": [], "head_err_px": [], "tail_err_norm": [], "head_err_norm": [], "oks_vals": []},
        "oks_nms": {"tp": 0, "fp": 0, "fn": 0, "tail_err_px": [], "head_err_px": [], "tail_err_norm": [], "head_err_norm": [], "oks_vals": []},
    }

    for img_p in img_files:
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        oh, ow = img.shape[:2]
        gt_boxes, gt_cids, gt_kpts = _load_gt_labels(lbl_dir / f"{img_p.stem}.txt", ow, oh)
        gt_arr_mask = gt_cids == ARROW_CLASS_ID
        gt_arr_boxes = gt_boxes[gt_arr_mask]
        gt_arr_kpts = gt_kpts[gt_arr_mask, :2, :2]  # (M, 2, 2)

        padded, ratio, (dw, dh) = letterbox_image(img, imgsz)
        blob = np.transpose(cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        raw = sess.run(None, {in_name: blob})[0][0].T
        nc = len(CLASS_NAMES)

        cls_scores = raw[:, 4 : 4 + nc]
        cids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(raw)), cids]
        m = scores >= conf_thr
        if np.any(m):
            cx, cy, bw, bh = raw[m, 0], raw[m, 1], raw[m, 2], raw[m, 3]
            boxes = np.stack([
                np.clip((cx - bw * 0.5 - dw) / ratio, 0, ow),
                np.clip((cy - bh * 0.5 - dh) / ratio, 0, oh),
                np.clip((cx + bw * 0.5 - dw) / ratio, 0, ow),
                np.clip((cy + bh * 0.5 - dh) / ratio, 0, oh),
            ], axis=1)
            kpts = raw[m, 4 + nc : 4 + nc + 6].reshape(-1, 2, 3).copy()
            kpts[:, :, 0] = np.clip((kpts[:, :, 0] - dw) / ratio, 0, ow)
            kpts[:, :, 1] = np.clip((kpts[:, :, 1] - dh) / ratio, 0, oh)
            dets_iou = _standard_classwise_iou_nms(boxes, scores[m], cids[m], kpts, conf_thr=conf_thr, iou_thr=0.55)
            dets_oks = hybrid_oks_nms(boxes, scores[m], cids[m], kpts, conf_thr=conf_thr, iou_thr_blocks=0.55, oks_thr_arrows=0.65)
        else:
            dets_iou, dets_oks = [], []

        for mode_key, dets in (("iou_nms", dets_iou), ("oks_nms", dets_oks)):
            pred_arr = [d for d in dets if d.class_id == ARROW_CLASS_ID and d.tail and d.head]
            matched_gt = set()
            st = stats[mode_key]
            for d in pred_arr:
                if len(gt_arr_boxes) == 0:
                    st["fp"] += 1
                    continue
                pk = np.array([[d.tail[0], d.tail[1]], [d.head[0], d.head[1]]], dtype=np.float32)
                pb = np.array(d.bbox_xyxy, dtype=np.float32)
                oks_vec = compute_arrow_oks(pk, pb, gt_arr_kpts, gt_arr_boxes, sigma=0.08)
                best_j = int(np.argmax(oks_vec))
                if oks_vec[best_j] >= 0.50 and best_j not in matched_gt:
                    matched_gt.add(best_j)
                    st["tp"] += 1
                    st["oks_vals"].append(float(oks_vec[best_j]))
                    dt_px = float(math.hypot(pk[0, 0] - gt_arr_kpts[best_j, 0, 0], pk[0, 1] - gt_arr_kpts[best_j, 0, 1]))
                    dh_px = float(math.hypot(pk[1, 0] - gt_arr_kpts[best_j, 1, 0], pk[1, 1] - gt_arr_kpts[best_j, 1, 1]))
                    diag_img = math.hypot(ow, oh)
                    st["tail_err_px"].append(dt_px)
                    st["head_err_px"].append(dh_px)
                    st["tail_err_norm"].append(dt_px / diag_img)
                    st["head_err_norm"].append(dh_px / diag_img)
                else:
                    st["fp"] += 1
            st["fn"] += len(gt_arr_boxes) - len(matched_gt)

    summary = {}
    for mode_key, st in stats.items():
        tp, fp, fn = st["tp"], st["fp"], st["fn"]
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        summary[mode_key] = {
            "arrow_precision": round(prec, 4),
            "arrow_recall": round(rec, 4),
            "arrow_f1": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn,
            "mean_oks_sigma008": round(float(np.mean(st["oks_vals"])) if st["oks_vals"] else 0.0, 4),
            "mean_tail_err_px": round(float(np.mean(st["tail_err_px"])) if st["tail_err_px"] else 0.0, 2),
            "mean_head_err_px": round(float(np.mean(st["head_err_px"])) if st["head_err_px"] else 0.0, 2),
            "mean_tail_err_norm": round(float(np.mean(st["tail_err_norm"])) if st["tail_err_norm"] else 0.0, 5),
            "mean_head_err_norm": round(float(np.mean(st["head_err_norm"])) if st["head_err_norm"] else 0.0, 5),
        }
    return summary


def _extract_val_metrics(val_res: Any) -> Dict[str, Any]:
    """Extracts Box mAP, Pose mAP (OKS), and per-class Box AP@50 from Ultralytics PoseMetrics."""
    rd = val_res.results_dict if hasattr(val_res, "results_dict") else {}
    out: Dict[str, Any] = {
        "box_precision": round(float(rd.get("metrics/precision(B)", 0.0)), 4),
        "box_recall": round(float(rd.get("metrics/recall(B)", 0.0)), 4),
        "box_mAP50": round(float(rd.get("metrics/mAP50(B)", 0.0)), 4),
        "box_mAP50_95": round(float(rd.get("metrics/mAP50-95(B)", 0.0)), 4),
        "pose_precision": round(float(rd.get("metrics/precision(P)", 0.0)), 4),
        "pose_recall": round(float(rd.get("metrics/recall(P)", 0.0)), 4),
        "pose_mAP50": round(float(rd.get("metrics/mAP50(P)", 0.0)), 4),
        "pose_mAP50_95": round(float(rd.get("metrics/mAP50-95(P)", 0.0)), 4),
    }
    try:
        ap50_per_class = val_res.box.ap50
        ap_per_class = val_res.box.ap
        nc = len(CLASS_NAMES)
        out["per_class_box_ap50"] = {
            CLASS_NAMES[i]: round(float(ap50_per_class[i]), 4) for i in range(min(len(ap50_per_class), nc))
        }
        out["per_class_box_ap50_95"] = {
            CLASS_NAMES[i]: round(float(ap_per_class[i]), 4) for i in range(min(len(ap_per_class), nc))
        }
    except Exception:
        pass
    return out


def run_experiments(args: argparse.Namespace) -> None:
    from ultralytics import YOLO

    dataset_root = Path(args.dataset_dir).resolve()
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    yaml_val = _write_split_yaml(dataset_root, "images/val", out_root / "data_val.yaml")
    yaml_clean = _write_split_yaml(dataset_root, "images/test_clean", out_root / "data_test_clean.yaml")
    yaml_corr = _write_split_yaml(dataset_root, "images/test_corrupted", out_root / "data_test_corrupted.yaml")

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    sizes = [int(s.strip()) for s in args.imgsz.split(",") if s.strip()]

    all_reports: List[Dict[str, Any]] = []
    report_path = out_root / "comparison_report.json"

    for model_name in models:
        for imgsz in sizes:
            run_name = f"{model_name.replace('.pt', '')}_img{imgsz}"
            print(f"\n{'='*70}\n[*] Starting experiment: {run_name} (epochs={args.epochs}, batch={args.batch})\n{'='*70}", flush=True)
            t0 = time.time()

            model = YOLO(model_name)
            # Flowchart-safe hyperparameters aligned with main.tex:
            # - mosaic=0.0 (never slice pages/arrows in half!)
            # - fliplr=0.0, flipud=0.0 (preserve Russian text, parallelogram slant, GOST flow direction)
            # - degrees=0.0, perspective=0.0 (realistic Augraphy+Albumentations already baked into train set!)
            model.train(
                data=str(yaml_val),
                epochs=args.epochs,
                imgsz=imgsz,
                batch=args.batch,
                device=args.device,
                workers=args.workers,
                project=str(out_root),
                name=run_name,
                exist_ok=True,
                patience=args.patience,
                cos_lr=True,
                amp=True,
                cache=args.cache,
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

            best_pt = out_root / run_name / "weights" / "best.pt"
            best_model = YOLO(str(best_pt))

            print(f"[*] Evaluating {run_name} on val, test_clean, and test_corrupted...", flush=True)
            val_metrics = _extract_val_metrics(best_model.val(data=str(yaml_val), imgsz=imgsz, batch=args.batch, device=args.device, plots=False))
            clean_metrics = _extract_val_metrics(best_model.val(data=str(yaml_clean), imgsz=imgsz, batch=args.batch, device=args.device, plots=False))
            corr_metrics = _extract_val_metrics(best_model.val(data=str(yaml_corr), imgsz=imgsz, batch=args.batch, device=args.device, plots=False))

            print(f"[*] Exporting {run_name} to ONNX (imgsz={imgsz})...", flush=True)
            onnx_exported = Path(best_model.export(format="onnx", imgsz=imgsz, opset=17, simplify=True, dynamic=False))
            pt_mb = round(best_pt.stat().st_size / (1024 * 1024), 2)
            onnx_mb = round(onnx_exported.stat().st_size / (1024 * 1024), 2)

            print(f"[*] Running OKS-NMS vs IoU-NMS arrow ablation on test_clean & test_corrupted...", flush=True)
            ablation_clean = evaluate_arrow_oks_nms_ablation(onnx_exported, dataset_root, "test_clean", imgsz, max_images=150)
            ablation_corr = evaluate_arrow_oks_nms_ablation(onnx_exported, dataset_root, "test_corrupted", imgsz, max_images=150)

            entry = {
                "run_name": run_name,
                "model": model_name,
                "imgsz": imgsz,
                "epochs": args.epochs,
                "train_seconds": train_sec,
                "pt_size_mb": pt_mb,
                "onnx_size_mb": onnx_mb,
                "best_pt": str(best_pt),
                "best_onnx": str(onnx_exported),
                "val": val_metrics,
                "test_clean": clean_metrics,
                "test_corrupted": corr_metrics,
                "arrow_ablation_test_clean": ablation_clean,
                "arrow_ablation_test_corrupted": ablation_corr,
            }
            all_reports.append(entry)
            report_path.write_text(json.dumps(all_reports, ensure_ascii=False, indent=2), encoding="utf-8")
            print(
                f"[DONE] {run_name} in {train_sec}s | "
                f"clean mAP50={clean_metrics['box_mAP50']} mAP50-95={clean_metrics['box_mAP50_95']} pose50={clean_metrics['pose_mAP50']} | "
                f"corr mAP50={corr_metrics['box_mAP50']} mAP50-95={corr_metrics['box_mAP50_95']} pose50={corr_metrics['pose_mAP50']} | "
                f"ONNX={onnx_mb}MB",
                flush=True,
            )


def main() -> None:
    p = argparse.ArgumentParser(description="Train & compare YOLO11-Pose models on GOST 19.701-90 dataset")
    p.add_argument("--dataset-dir", type=str, required=True, help="Path to full_dataset directory")
    p.add_argument("--output-dir", type=str, default="runs_gost", help="Directory for runs, ONNX models, and comparison_report.json")
    p.add_argument("--models", type=str, default="yolo11n-pose.pt,yolo11s-pose.pt", help="Comma-separated YOLO11-Pose checkpoints")
    p.add_argument("--imgsz", type=str, default="1024,1280", help="Comma-separated input resolutions")
    p.add_argument("--epochs", type=int, default=60, help="Training epochs per run")
    p.add_argument("--batch", type=int, default=16, help="Batch size (-1 for auto)")
    p.add_argument("--patience", type=int, default=15, help="Early stopping patience")
    p.add_argument("--workers", type=int, default=8, help="DataLoader workers")
    p.add_argument("--device", type=str, default="0", help="CUDA device id")
    p.add_argument("--cache", type=str, default="ram", help="Dataset cache mode: ram, disk, or False")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if str(args.cache).lower() == "false":
        args.cache = False
    run_experiments(args)


if __name__ == "__main__":
    main()
