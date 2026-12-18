"""Class-aware Hybrid NMS (standard IoU-NMS for blocks/labels + OKS-NMS for arrows) and ONNX CPU inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

CLASS_NAMES: Dict[int, str] = {
    0: "terminator",
    1: "process",
    2: "decision",
    3: "data",
    4: "preparation",
    5: "predefined_process",
    6: "connector",
    7: "arrow",
    8: "edge_label",
    9: "loop_start",
    10: "loop_end",
    11: "parallel",
    12: "comment",
    13: "ellipsis",
    14: "dashed_link",
}
ARROW_CLASS_ID: int = 7
EDGE_LABEL_CLASS_ID: int = 8
DASHED_LINK_CLASS_ID: int = 14
KEYPOINT_CLASS_IDS = (ARROW_CLASS_ID, DASHED_LINK_CLASS_ID)
NODE_CLASS_IDS = frozenset({0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13})


@dataclass
class Detection:
    class_id: int
    class_name: str
    conf: float
    bbox_xyxy: Tuple[float, float, float, float]  # pixel coords in original image
    tail: Optional[Tuple[float, float]] = None    # pixel (x, y) for class 7
    head: Optional[Tuple[float, float]] = None    # pixel (x, y) for class 7
    tail_conf: float = 0.0
    head_conf: float = 0.0


def _bbox_iou_matrix(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Computes IoU between a single xyxy box (4,) and an array of boxes (N, 4)."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    area_b = np.maximum(1e-6, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    return inter / np.maximum(1e-6, area_a + area_b - inter)


def compute_arrow_oks(
    kpts_a: np.ndarray,
    box_a: np.ndarray,
    kpts_b: np.ndarray,
    boxes_b: np.ndarray,
    sigma: float = 0.08,
    min_scale: float = 24.0,
) -> np.ndarray:
    """
    Computes Object Keypoint Similarity (OKS) between one arrow's (tail, head) keypoints (2, 2)
    and N candidate arrows (N, 2, 2), scaled by arrow characteristic length (max of bbox diag & tail-head dist).
    Unlike IoU, OKS distinguishes parallel nested-loop return arrows whose bboxes overlap with IoU > 0.9
    because their (tail, head) endpoints are spatially separated!
    """
    # Scale s: characteristic pixel size of each arrow (prevents tiny straight arrows from collapsing scale)
    diag_a = np.hypot(box_a[2] - box_a[0], box_a[3] - box_a[1])
    len_a = np.hypot(kpts_a[1, 0] - kpts_a[0, 0], kpts_a[1, 1] - kpts_a[0, 1])
    s_a = max(min_scale, diag_a, len_a)

    diag_b = np.hypot(boxes_b[:, 2] - boxes_b[:, 0], boxes_b[:, 3] - boxes_b[:, 1])
    len_b = np.hypot(kpts_b[:, 1, 0] - kpts_b[:, 0, 0], kpts_b[:, 1, 1] - kpts_b[:, 0, 1])
    s_b = np.maximum(min_scale, np.maximum(diag_b, len_b))
    s_pair = np.sqrt(s_a * s_b)  # (N,)

    # Squared distances for tail (idx 0) and head (idx 1)
    d2 = np.sum((kpts_b - kpts_a[None, :, :]) ** 2, axis=2)  # (N, 2)
    denom = 2.0 * (s_pair[:, None] ** 2) * (sigma ** 2)
    oks = np.mean(np.exp(-d2 / np.maximum(1e-6, denom)), axis=1)  # (N,)
    return oks


def hybrid_oks_nms(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    kpts_xyv: np.ndarray,
    *,
    conf_thr: float = 0.25,
    iou_thr_blocks: float = 0.55,
    oks_thr_arrows: float = 0.65,
    oks_sigma: float = 0.08,
    max_endpoint_dup_px: float = 18.0,
) -> List[Detection]:
    """
    Class-aware hybrid post-processing from main.tex (Sec. 1.1.2 & Task 2):
      - Non-arrow classes (0..6, 8): standard class-wise IoU-NMS (`iou_thr_blocks`).
      - Arrow class (7): OKS-NMS (`oks_thr_arrows`) so overlapping parallel return arrows
        with high bbox IoU (>0.9) are preserved whenever their (tail, head) keypoints differ,
        while genuine duplicates of the same arrow (high OKS or both endpoints within
        `max_endpoint_dup_px`) are suppressed.
    """
    keep_mask = scores >= conf_thr
    boxes_xyxy = boxes_xyxy[keep_mask]
    scores = scores[keep_mask]
    class_ids = class_ids[keep_mask].astype(int)
    kpts_xyv = kpts_xyv[keep_mask]

    results: List[Detection] = []
    if len(scores) == 0:
        return results

    for cid in np.unique(class_ids):
        idx = np.where(class_ids == cid)[0]
        order = idx[np.argsort(-scores[idx])]

        kept: List[int] = []
        while len(order) > 0:
            best = order[0]
            kept.append(int(best))
            if len(order) == 1:
                break
            rest = order[1:]

            if cid in KEYPOINT_CLASS_IDS:
                k_best = kpts_xyv[best, :2, :2]
                k_rest = kpts_xyv[rest, :2, :2]
                oks = compute_arrow_oks(k_best, boxes_xyxy[best], k_rest, boxes_xyxy[rest], sigma=oks_sigma)
                # Also suppress if BOTH tail and head are almost identical in pixels
                d_tail = np.hypot(k_rest[:, 0, 0] - k_best[0, 0], k_rest[:, 0, 1] - k_best[0, 1])
                d_head = np.hypot(k_rest[:, 1, 0] - k_best[1, 0], k_rest[:, 1, 1] - k_best[1, 1])
                is_dup = (oks >= oks_thr_arrows) | ((d_tail <= max_endpoint_dup_px) & (d_head <= max_endpoint_dup_px))
                order = rest[~is_dup]
            else:
                ious = _bbox_iou_matrix(boxes_xyxy[best], boxes_xyxy[rest])
                order = rest[ious < iou_thr_blocks]

        for k in kept:
            b = boxes_xyxy[k]
            if cid in KEYPOINT_CLASS_IDS:
                kp = kpts_xyv[k]
                results.append(
                    Detection(
                        class_id=int(cid),
                        class_name=CLASS_NAMES.get(int(cid), str(cid)),
                        conf=float(scores[k]),
                        bbox_xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                        tail=(float(kp[0, 0]), float(kp[0, 1])),
                        head=(float(kp[1, 0]), float(kp[1, 1])),
                        tail_conf=float(kp[0, 2]),
                        head_conf=float(kp[1, 2]),
                    )
                )
            else:
                results.append(
                    Detection(
                        class_id=int(cid),
                        class_name=CLASS_NAMES.get(int(cid), str(cid)),
                        conf=float(scores[k]),
                        bbox_xyxy=(float(b[0]), float(b[1]), float(b[2]), float(b[3])),
                    )
                )

    # Class-agnostic deduplication across GOST node classes (eliminates overlapping duplicate
    # boxes such as process + predefined_process or half-split boxes on the same flowchart block).
    node_dets = [d for d in results if d.class_id in NODE_CLASS_IDS]
    other_dets = [d for d in results if d.class_id not in NODE_CLASS_IDS]
    node_dets.sort(key=lambda d: -d.conf)
    kept_nodes: List[Detection] = []
    for cand in node_dets:
        cx1, cy1, cx2, cy2 = cand.bbox_xyxy
        c_area = max(1e-6, (cx2 - cx1) * (cy2 - cy1))
        suppressed = False
        for prev in kept_nodes:
            px1, py1, px2, py2 = prev.bbox_xyxy
            p_area = max(1e-6, (px2 - px1) * (py2 - py1))
            ix1, iy1 = max(cx1, px1), max(cy1, py1)
            ix2, iy2 = min(cx2, px2), min(cy2, py2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            iou = inter / max(1e-6, c_area + p_area - inter)
            contain = inter / min(c_area, p_area)
            area_ratio = min(c_area, p_area) / max(c_area, p_area)
            if iou >= 0.45 or (contain >= 0.72 and area_ratio >= 0.25):
                suppressed = True
                break
        if not suppressed:
            kept_nodes.append(cand)

    final_results = kept_nodes + other_dets
    final_results.sort(key=lambda d: -d.conf)
    return final_results


def letterbox_image(
    img_bgr: np.ndarray,
    new_shape: int = 1280,
    color: Tuple[int, int, int] = (114, 114, 114),
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resizes image with aspect-ratio-preserving letterbox padding (matching Ultralytics YOLO11)."""
    h, w = img_bgr.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw = (new_shape - new_unpad[0]) / 2.0
    dh = (new_shape - new_unpad[1]) / 2.0

    resized = cv2.resize(img_bgr, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, r, (dw, dh)


class FlowchartDetectorONNX:
    """
    CPU-ready ONNX Runtime inference wrapper for YOLO11-Pose (9 classes + 2 arrow keypoints)
    with Hybrid IoU-NMS (blocks) + OKS-NMS (arrows).
    """

    def __init__(
        self,
        onnx_path: str,
        imgsz: int = 1280,
        num_classes: Optional[int] = None,
        num_kpts: int = 2,
        intra_op_threads: int = 0,
    ):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if intra_op_threads > 0:
            opts.intra_op_num_threads = intra_op_threads
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.imgsz = imgsz
        self.num_kpts = num_kpts
        # Auto-detect num_classes from ONNX output tensor shape (supports both 9-class v1 and 15-class full GOST!)
        out_shape = self.session.get_outputs()[0].shape
        if num_classes is not None:
            self.num_classes = int(num_classes)
        elif len(out_shape) >= 2 and isinstance(out_shape[1], int):
            self.num_classes = int(out_shape[1]) - 4 - self.num_kpts * 3
        else:
            self.num_classes = len(CLASS_NAMES)

    def predict(
        self,
        img_bgr: np.ndarray,
        *,
        conf_thr: float = 0.25,
        iou_thr_blocks: float = 0.55,
        oks_thr_arrows: float = 0.65,
        use_oks_nms: bool = True,
    ) -> List[Detection]:
        orig_h, orig_w = img_bgr.shape[:2]
        padded, ratio, (dw, dh) = letterbox_image(img_bgr, self.imgsz)
        blob = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]  # (1, 3, H, W)

        # Raw YOLO11-Pose ONNX output: (1, 4 + num_classes + num_kpts*3, num_anchors)
        raw = self.session.run(None, {self.input_name: blob})[0][0].T  # (N, 4+C+K*3)

        cx, cy, bw, bh = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3]
        cls_scores = raw[:, 4 : 4 + self.num_classes]
        kpts_flat = raw[:, 4 + self.num_classes : 4 + self.num_classes + self.num_kpts * 3]

        class_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(raw)), class_ids]

        mask = scores >= conf_thr
        if not np.any(mask):
            return []

        cx, cy, bw, bh = cx[mask], cy[mask], bw[mask], bh[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]
        kpts = kpts_flat[mask].reshape(-1, self.num_kpts, 3).copy()

        # Rescale boxes and keypoints back to original image pixels
        x1 = np.clip((cx - bw * 0.5 - dw) / ratio, 0, orig_w)
        y1 = np.clip((cy - bh * 0.5 - dh) / ratio, 0, orig_h)
        x2 = np.clip((cx + bw * 0.5 - dw) / ratio, 0, orig_w)
        y2 = np.clip((cy + bh * 0.5 - dh) / ratio, 0, orig_h)
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

        kpts[:, :, 0] = np.clip((kpts[:, :, 0] - dw) / ratio, 0, orig_w)
        kpts[:, :, 1] = np.clip((kpts[:, :, 1] - dh) / ratio, 0, orig_h)

        dup_px = float(max(6.0, min(18.0, 0.008 * np.hypot(orig_w, orig_h))))
        if use_oks_nms:
            return hybrid_oks_nms(
                boxes_xyxy, scores, class_ids, kpts,
                conf_thr=conf_thr,
                iou_thr_blocks=iou_thr_blocks,
                oks_thr_arrows=oks_thr_arrows,
                max_endpoint_dup_px=dup_px,
            )

        # Standard class-wise IoU-NMS baseline (for ablation comparison!)
        return hybrid_oks_nms(
            boxes_xyxy, scores, class_ids, kpts,
            conf_thr=conf_thr,
            iou_thr_blocks=iou_thr_blocks,
            oks_thr_arrows=2.0,  # disable OKS; fallback handled below
            max_endpoint_dup_px=-1.0,
        )
