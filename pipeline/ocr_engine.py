"""Task 3: Batched PaddleOCR PP-OCRv5 (DBNet + SVTR ONNX) engine with contour-aware shape masking."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR
from rapidocr.ch_ppocr_rec import TextRecInput

from .schema import canonicalize_connector_id, canonicalize_edge_label, normalize_block_text

# Silence noisy per-call RapidOCR info logs during batch runs
logging.getLogger("RapidOCR").setLevel(logging.ERROR)


@dataclass
class OCRRequest:
    """Single detected text-bearing element (block or edge_label) to recognize."""

    req_id: int
    class_name: str
    bbox_xyxy: Tuple[float, float, float, float]


@dataclass
class OCRResult:
    req_id: int
    raw_text: str
    text: str
    confidence: float


def mask_shape_crop(
    image_bgr: np.ndarray,
    class_name: str,
    bbox_xyxy: Tuple[float, float, float, float],
    pad: int = 12,
) -> np.ndarray:
    """
    Crops a detected element from the original full-resolution image and masks out
    shape borders (especially slanted lines of diamonds, parallelograms, hexagons,
    double bars of predefined_process, and circles of connectors) per main.tex (sec. 1.1.2).
    """
    h_img, w_img = image_bgr.shape[:2]
    x1 = max(0, min(w_img - 1, int(round(bbox_xyxy[0]))))
    y1 = max(0, min(h_img - 1, int(round(bbox_xyxy[1]))))
    x2 = max(x1 + 2, min(w_img, int(round(bbox_xyxy[2]))))
    y2 = max(y1 + 2, min(h_img, int(round(bbox_xyxy[3]))))

    crop = image_bgr[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    if ch < 4 or cw < 4:
        return cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255))

    # Estimate clean paper background from 85th percentile of crop pixels
    bg = np.percentile(crop.reshape(-1, 3), 85, axis=0).astype(np.uint8)
    bg_tuple = (int(bg[0]), int(bg[1]), int(bg[2]))

    mask = np.zeros((ch, cw), dtype=np.uint8)
    if class_name == "decision":
        # Inset diamond polygon by ~9% to exclude diagonal borders without clipping text
        pts = np.array(
            [
                [cw * 0.50, ch * 0.09],
                [cw * 0.91, ch * 0.50],
                [cw * 0.50, ch * 0.91],
                [cw * 0.09, ch * 0.50],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 255)
    elif class_name == "data":
        # Inset parallelogram (slanted top-right / bottom-left; handles 64-78 deg real-world slants cleanly)
        skew = int(ch * 0.34)
        m = max(3, int(min(cw, ch) * 0.09))
        pts = np.array(
            [
                [min(cw - 1, skew + m), m],
                [max(0, cw - m), m],
                [max(0, cw - skew - m), ch - m],
                [min(cw - 1, m), ch - m],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 255)
    elif class_name == "preparation":
        # Inset elongated hexagon
        tip = int(ch * 0.28)
        m = max(3, int(min(cw, ch) * 0.08))
        pts = np.array(
            [
                [tip + m, m],
                [cw - tip - m, m],
                [cw - m, ch // 2],
                [cw - tip - m, ch - m],
                [tip + m, ch - m],
                [m, ch // 2],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 255)
    elif class_name == "predefined_process":
        # Exclude double vertical side bars
        mx = max(6, int(cw * 0.09))
        my = max(3, int(ch * 0.09))
        mask[my : max(my + 1, ch - my), mx : max(mx + 1, cw - mx)] = 255
    elif class_name == "connector":
        # Circular interior mask excluding circle stroke (slightly generous r=0.41 for clean glyphs)
        r = max(2, int(min(cw, ch) * 0.41))
        cv2.circle(mask, (cw // 2, ch // 2), r, 255, -1)
    elif class_name == "terminator":
        mx = max(6, int(ch * 0.20))
        my = max(3, int(ch * 0.09))
        mask[my : max(my + 1, ch - my), mx : max(mx + 1, cw - mx)] = 255
    elif class_name == "process":
        mx = max(3, int(cw * 0.03))
        my = max(3, int(ch * 0.09))
        mask[my : max(my + 1, ch - my), mx : max(mx + 1, cw - mx)] = 255
    elif class_name == "loop_start":
        # Chamfered top corners polygon inset
        c = max(6, int(min(cw * 0.14, ch * 0.36)))
        m = max(3, int(min(cw, ch) * 0.08))
        pts = np.array(
            [[c + m, m], [cw - c - m, m], [cw - m, c + m], [cw - m, ch - m], [m, ch - m], [m, c + m]],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 255)
    elif class_name == "loop_end":
        # Chamfered bottom corners polygon inset
        c = max(6, int(min(cw * 0.14, ch * 0.36)))
        m = max(3, int(min(cw, ch) * 0.08))
        pts = np.array(
            [[m, m], [cw - m, m], [cw - m, ch - c - m], [cw - c - m, ch - m], [c + m, ch - m], [m, ch - c - m]],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 255)
    elif class_name == "comment":
        # Exclude the '[' or ']' square bracket stroke along the left/right edges
        mx = max(6, int(cw * 0.06))
        my = max(4, int(ch * 0.10))
        mask[my : max(my + 1, ch - my), mx : max(mx + 1, cw - mx)] = 255
    else:
        # edge_label has no frame to mask
        mask[:, :] = 255

    out = np.full_like(crop, bg)
    out[mask > 0] = crop[mask > 0]

    # Upscale very small crops (e.g., from low-res web screenshots) for SVTR clarity,
    # and downscale huge crops gently so montage canvas stays compact & fast for DBNet
    min_crop_h = 52
    max_crop_h = 150
    if out.shape[0] < min_crop_h:
        scale = min_crop_h / float(max(1, out.shape[0]))
        out = cv2.resize(out, (max(8, int(round(out.shape[1] * scale))), min_crop_h), interpolation=cv2.INTER_CUBIC)
    elif out.shape[0] > max_crop_h:
        scale = max_crop_h / float(out.shape[0])
        out = cv2.resize(out, (max(8, int(round(out.shape[1] * scale))), max_crop_h), interpolation=cv2.INTER_AREA)

    # Single-character / short-token crops (`connector`, `edge_label`) fed directly to SVTR
    # need generous horizontal padding so CTC doesn't collapse tight square 1:1 glyphs to blank!
    if class_name in ("connector", "edge_label"):
        pad_x = max(20, int(out.shape[0] * 0.65))
        pad_y = max(8, int(out.shape[0] * 0.18))
        out = cv2.copyMakeBorder(out, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=bg_tuple)
    else:
        out = cv2.copyMakeBorder(out, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=bg_tuple)
    return out


def _pack_montage(
    crops: Sequence[np.ndarray],
    cell_pad: int = 22,
) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    """
    Packs all block crops from a page into a single compact white montage grid so
    DBNet runs ONCE per page and SVTR runs in a single batched call (main.tex sec. 1.1.2).
    """
    n = len(crops)
    cols = max(1, int(np.ceil(np.sqrt(n * 1.15))))
    col_widths = [0] * cols
    row_heights: List[int] = []

    for idx, c in enumerate(crops):
        r, cl = divmod(idx, cols)
        ch, cw = c.shape[:2]
        col_widths[cl] = max(col_widths[cl], cw)
        if r >= len(row_heights):
            row_heights.append(ch)
        else:
            row_heights[r] = max(row_heights[r], ch)

    total_w = sum(col_widths) + cell_pad * (cols + 1)
    total_h = sum(row_heights) + cell_pad * (len(row_heights) + 1)
    canvas = np.full((total_h, total_w, 3), 255, dtype=np.uint8)

    rects: List[Tuple[int, int, int, int]] = []
    y = cell_pad
    for r, rh in enumerate(row_heights):
        x = cell_pad
        for cl in range(cols):
            idx = r * cols + cl
            if idx >= n:
                break
            c = crops[idx]
            ch, cw = c.shape[:2]
            canvas[y : y + ch, x : x + cw] = c
            rects.append((x, y, x + cw, y + ch))
            x += col_widths[cl] + cell_pad
        y += rh + cell_pad

    return canvas, rects


def _sort_and_join_lines(items: List[Tuple[float, float, float, str, float]]) -> Tuple[str, float]:
    """
    Clusters detected text boxes into horizontal lines by Y-overlap tolerance (robust to
    small scan/photo skew) and joins left-to-right within each line, top-to-bottom across lines.
    Each item is (y_center, x_left, box_height, text, score).
    """
    if not items:
        return "", 0.0
    items_sorted = sorted(items, key=lambda t: t[0])
    lines: List[List[Tuple[float, float, float, str, float]]] = []
    for it in items_sorted:
        if not lines:
            lines.append([it])
        else:
            prev_y = float(np.mean([x[0] for x in lines[-1]]))
            prev_h = float(np.mean([x[2] for x in lines[-1]]))
            if abs(it[0] - prev_y) < 0.55 * max(prev_h, it[2], 10.0):
                lines[-1].append(it)
            else:
                lines.append([it])

    parts: List[str] = []
    scores: List[float] = []
    for ln in lines:
        ln.sort(key=lambda t: t[1])
        parts.append(" ".join(x[3].strip() for x in ln if x[3].strip()))
        scores.extend(x[4] for x in ln)
    joined = " ".join(p for p in parts if p).strip()
    mean_score = float(np.mean(scores)) if scores else 0.0
    return joined, mean_score


class FlowchartOCREngine:
    """
    Batched PaddleOCR PP-OCRv5 Mobile (DBNet + SVTR ONNX Runtime CPU) engine
    specifically tuned for GOST 19.701-90 Russian/English/math flowcharts.
    Total ONNX weight footprint: ~12.3 MB (4.6 MB det + 7.7 MB cyrillic rec), well under 30 MB.
    """

    def __init__(
        self,
        lang: str = "cyrillic",
        intra_op_threads: int = 8,
        det_limit_side_len: int = 736,
        rec_batch_num: int = 6,
    ) -> None:
        lang_enum = LangRec.CYRILLIC if lang.lower() == "cyrillic" else LangRec.ESLAV
        self.lang_name = lang_enum.name
        self.ocr = RapidOCR(
            params={
                "Global.use_cls": False,
                "EngineConfig.onnxruntime.intra_op_num_threads": int(intra_op_threads),
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Det.lang_type": LangDet.CH,
                "Det.model_type": ModelType.MOBILE,
                "Det.ocr_version": OCRVersion.PPOCRV5,
                "Det.limit_side_len": int(det_limit_side_len),
                "Det.box_thresh": 0.40,
                "Det.unclip_ratio": 1.65,
                "Rec.engine_type": EngineType.ONNXRUNTIME,
                "Rec.lang_type": lang_enum,
                "Rec.model_type": ModelType.MOBILE,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.rec_batch_num": int(rec_batch_num),
            }
        )
        # Warmup ONNX sessions once at init
        dummy = np.full((96, 192, 3), 255, dtype=np.uint8)
        cv2.putText(dummy, "OK", (40, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
        self.ocr(dummy, use_det=True, use_cls=False, use_rec=True)

    def recognize_page_elements(
        self,
        image_bgr: np.ndarray,
        requests: Sequence[OCRRequest],
    ) -> Dict[int, OCRResult]:
        """
        Recognizes all blocks, connectors, and edge labels on a page using:
        1. Direct single-line batched SVTR for tiny 1-line elements (`connector`, narrow `edge_label`)
        2. Single-pass montage DBNet + batched SVTR for multi-line GOST blocks (`process`, `decision`, etc.)
        3. Fallback direct SVTR for any montage cell where DBNet found no box.
        """
        if not requests:
            return {}

        results: Dict[int, OCRResult] = {}

        # Separate connectors / tiny single-line edge labels (direct SVTR, skips DBNet!)
        # from standard multi-line flowchart blocks (montage DBNet + batched SVTR)
        direct_reqs: List[OCRRequest] = []
        direct_crops: List[np.ndarray] = []
        montage_reqs: List[OCRRequest] = []
        montage_crops: List[np.ndarray] = []

        for req in requests:
            # Constant graphical GOST symbols require zero OCR compute!
            if req.class_name == "parallel":
                results[req.req_id] = OCRResult(req_id=req.req_id, raw_text="", text="", confidence=1.0)
                continue
            if req.class_name == "ellipsis":
                results[req.req_id] = OCRResult(req_id=req.req_id, raw_text="...", text="...", confidence=1.0)
                continue
            pad = 6 if req.class_name in ("connector", "edge_label") else 10
            crop = mask_shape_crop(image_bgr, req.class_name, req.bbox_xyxy, pad=pad)
            if req.class_name in ("connector", "edge_label"):
                direct_reqs.append(req)
                direct_crops.append(crop)
            else:
                montage_reqs.append(req)
                montage_crops.append(crop)

        # 1. Montage DBNet + Batched SVTR for all blocks on the page
        fallback_reqs: List[OCRRequest] = []
        fallback_crops: List[np.ndarray] = []

        if montage_reqs:
            canvas, rects = _pack_montage(montage_crops, cell_pad=22)
            res = self.ocr(canvas, use_det=True, use_cls=False, use_rec=True)
            cell_items: List[List[Tuple[float, float, float, str, float]]] = [[] for _ in montage_reqs]

            if res.boxes is not None and res.txts is not None:
                scores = res.scores if res.scores is not None else [1.0] * len(res.txts)
                for box, txt, sc in zip(res.boxes, res.txts, scores):
                    cx = float(np.mean(box[:, 0]))
                    cy = float(np.mean(box[:, 1]))
                    h_box = float(np.max(box[:, 1]) - np.min(box[:, 1]))
                    x_left = float(np.min(box[:, 0]))
                    for idx, (rx1, ry1, rx2, ry2) in enumerate(rects):
                        if rx1 <= cx <= rx2 and ry1 <= cy <= ry2:
                            cell_items[idx].append((cy, x_left, h_box, str(txt), float(sc)))
                            break

            for idx, req in enumerate(montage_reqs):
                if cell_items[idx]:
                    raw, conf = _sort_and_join_lines(cell_items[idx])
                    norm = normalize_block_text(raw)
                    results[req.req_id] = OCRResult(req_id=req.req_id, raw_text=raw, text=norm, confidence=conf)
                else:
                    fallback_reqs.append(req)
                    fallback_crops.append(montage_crops[idx])

        # 2. Direct batched SVTR for connectors, edge_labels, and any empty montage fallbacks
        all_direct_reqs = direct_reqs + fallback_reqs
        all_direct_crops = direct_crops + fallback_crops
        if all_direct_crops:
            # Call RapidOCR's internal batched text_rec directly for true batching on CPU!
            rec_out = self.ocr.text_rec(TextRecInput(img=all_direct_crops))
            txts = list(rec_out.txts) if rec_out.txts is not None else [""] * len(all_direct_reqs)
            scores = list(rec_out.scores) if rec_out.scores is not None else [0.0] * len(all_direct_reqs)
            for req, raw_t, sc in zip(all_direct_reqs, txts, scores):
                raw_s = str(raw_t).strip()
                if req.class_name == "connector":
                    norm_s = canonicalize_connector_id(raw_s)
                elif req.class_name == "edge_label":
                    norm_s = canonicalize_edge_label(raw_s)
                else:
                    norm_s = normalize_block_text(raw_s)
                results[req.req_id] = OCRResult(
                    req_id=req.req_id,
                    raw_text=raw_s,
                    text=norm_s,
                    confidence=float(sc),
                )

        return results
