"""End-to-end FlowchartPipeline orchestrating Detection -> OCR -> Graph Assembly/Stitching -> TikZ."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import cv2
import numpy as np

from detector.oks_nms import ARROW_CLASS_ID, KEYPOINT_CLASS_IDS, Detection, FlowchartDetectorONNX

from .graph_builder import build_page_graph, stitch_page_graphs
from .ocr_engine import FlowchartOCREngine, OCRRequest
from .schema import PageGraph, PipelineOutput, TimingStats
from .tikz_generator import generate_paginated_tikz, generate_stitched_tikz


def load_page_images(paths: Sequence[Union[str, Path]], pdf_dpi: int = 220) -> List[np.ndarray]:
    """
    Loads one or more raster images (PNG/JPG/BMP/TIFF/WEBP, Unicode-path safe on Windows)
    or multi-page PDF files (rasterized via PyMuPDF) into an ordered list of BGR images.
    """
    imgs: List[np.ndarray] = []
    for raw_p in paths:
        p = Path(raw_p)
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")
        if p.suffix.lower() == ".pdf":
            import pymupdf

            doc = pymupdf.open(str(p))
            for page in doc:
                pix = page.get_pixmap(dpi=pdf_dpi, alpha=False)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
                imgs.append(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
            doc.close()
        else:
            buf = np.fromfile(str(p), dtype=np.uint8)
            arr = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
            if arr is None:
                raise ValueError(f"Could not decode image: {p}")
            if arr.ndim == 2:
                arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            elif arr.shape[2] == 4:
                # Composite RGBA/BGRA transparent PNG cleanly onto solid white background
                alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
                rgb = arr[:, :, :3].astype(np.float32)
                arr = np.clip(rgb * alpha + 255.0 * (1.0 - alpha), 0, 255).astype(np.uint8)
            imgs.append(arr)
    return imgs


def _upscale_if_small(img_bgr: np.ndarray, min_long_side: int = 1024) -> np.ndarray:
    """
    Uniformly upscales tiny web screenshots (e.g., 150x320 px) with bicubic interpolation.
    Preserves exact normalized [0, 1] coordinates while drastically improving PP-OCRv5 legibility.
    """
    h, w = img_bgr.shape[:2]
    long_side = max(h, w)
    if long_side >= min_long_side or long_side <= 0:
        return img_bgr
    scale = float(min_long_side) / float(long_side)
    new_w = max(16, int(round(w * scale)))
    new_h = max(16, int(round(h * scale)))
    return cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def _needs_border_pad(img_bgr: np.ndarray) -> bool:
    """Returns True if dark ink/lines touch within 2% of any image border (tight web crop)."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bg_val = float(np.percentile(gray, 90))
    thr = bg_val - 28.0
    m = max(3, int(round(0.02 * min(h, w))))
    strips = [gray[:m, :], gray[-m:, :], gray[:, :m], gray[:, -m:]]
    return any(float(np.mean(s < thr)) > 0.008 for s in strips)


class FlowchartPipeline:
    """
    Complete modular CPU pipeline per main.tex:
      I = (I_1, ..., I_K) --(YOLO11-Pose ONNX + PaddleOCR PP-OCRv5 + NetworkX)--> G = (V, E)
                          --(Layout + Jinja2 GOST TikZ)--> C_LaTeX (stitched & paginated)
    """

    def __init__(
        self,
        onnx_model_path: Union[str, Path],
        imgsz: int = 1280,
        conf_thres: float = 0.25,
        ocr_lang: str = "cyrillic",
        ocr_threads: int = 8,
        det_limit_side_len: int = 640,
        rec_batch_num: int = 6,
    ) -> None:
        self.onnx_model_path = str(onnx_model_path)
        self.imgsz = int(imgsz)
        self.conf_thr = float(conf_thres)
        self.detector = FlowchartDetectorONNX(
            self.onnx_model_path,
            imgsz=self.imgsz,
            intra_op_threads=0,
        )
        self.ocr_engine = FlowchartOCREngine(
            lang=ocr_lang,
            intra_op_threads=ocr_threads,
            det_limit_side_len=det_limit_side_len,
            rec_batch_num=rec_batch_num,
        )

    def detect_page(self, raw_img: np.ndarray) -> tuple[np.ndarray, List[Detection]]:
        """Preprocesses a single page (bicubic upscale for tiny screenshots + temporary pad for tight crops) and runs YOLO11-Pose."""
        img = _upscale_if_small(raw_img, min_long_side=1024)
        h_img, w_img = img.shape[:2]

        pad_px = 0
        det_img = img
        if _needs_border_pad(img):
            pad_px = max(24, int(round(0.055 * max(h_img, w_img))))
            border_col = tuple(int(c) for c in np.percentile(img.reshape(-1, 3), 90, axis=0))
            det_img = cv2.copyMakeBorder(img, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_CONSTANT, value=border_col)

        dets: List[Detection] = self.detector.predict(
            det_img,
            conf_thr=self.conf_thr,
            oks_thr_arrows=0.55,
            use_oks_nms=True,
        )
        if pad_px > 0:
            shifted: List[Detection] = []
            for d in dets:
                bx1 = float(np.clip(d.bbox_xyxy[0] - pad_px, 0.0, float(w_img)))
                by1 = float(np.clip(d.bbox_xyxy[1] - pad_px, 0.0, float(h_img)))
                bx2 = float(np.clip(d.bbox_xyxy[2] - pad_px, 0.0, float(w_img)))
                by2 = float(np.clip(d.bbox_xyxy[3] - pad_px, 0.0, float(h_img)))
                if bx2 - bx1 < 2.0 or by2 - by1 < 2.0:
                    continue
                t_pt = (
                    (float(np.clip(d.tail[0] - pad_px, 0.0, float(w_img))), float(np.clip(d.tail[1] - pad_px, 0.0, float(h_img))))
                    if d.tail is not None
                    else None
                )
                h_pt = (
                    (float(np.clip(d.head[0] - pad_px, 0.0, float(w_img))), float(np.clip(d.head[1] - pad_px, 0.0, float(h_img))))
                    if d.head is not None
                    else None
                )
                shifted.append(
                    Detection(
                        class_id=d.class_id,
                        class_name=d.class_name,
                        conf=d.conf,
                        bbox_xyxy=(bx1, by1, bx2, by2),
                        tail=t_pt,
                        head=h_pt,
                        tail_conf=d.tail_conf,
                        head_conf=d.head_conf,
                    )
                )
            dets = shifted
        return img, dets

    def process_images(
        self,
        images_bgr: Sequence[np.ndarray],
        doc_id: str = "flowchart",
    ) -> PipelineOutput:
        """Runs the full pipeline on an ordered sequence of K page images (BGR numpy arrays)."""
        t_all0 = time.perf_counter()
        detect_ms = 0.0
        ocr_ms = 0.0
        graph_ms = 0.0

        local_graphs: List[PageGraph] = []

        for p_idx, raw_img in enumerate(images_bgr, start=1):
            # 1. YOLO11-Pose ONNX full-page detection
            t0 = time.perf_counter()
            img, dets = self.detect_page(raw_img)
            h_img, w_img = img.shape[:2]
            detect_ms += (time.perf_counter() - t0) * 1000.0

            # 2. Batched PaddleOCR PP-OCRv5 on contour-masked crops (all non-arrow detections)
            t1 = time.perf_counter()
            ocr_reqs: List[OCRRequest] = []
            det_index_map: Dict[int, int] = {}
            for req_id, d in enumerate(dets):
                if d.class_id in KEYPOINT_CLASS_IDS:
                    continue
                det_index_map[id(d)] = req_id
                ocr_reqs.append(OCRRequest(req_id=req_id, class_name=d.class_name, bbox_xyxy=d.bbox_xyxy))
            ocr_results = self.ocr_engine.recognize_page_elements(img, ocr_reqs)
            ocr_ms += (time.perf_counter() - t1) * 1000.0

            # 3. Deterministic local page graph assembly (contour snap + T-merges + edge labels)
            t2 = time.perf_counter()
            pg = build_page_graph(
                page_num=p_idx,
                img_width=w_img,
                img_height=h_img,
                detections=dets,
                ocr_results=ocr_results,
                det_index_map=det_index_map,
            )
            local_graphs.append(pg)
            graph_ms += (time.perf_counter() - t2) * 1000.0

        # 4. Cross-page & intra-page connector stitching via NetworkX
        t3 = time.perf_counter()
        stitched_graph, _ = stitch_page_graphs(local_graphs)
        graph_ms += (time.perf_counter() - t3) * 1000.0

        # 5. Layout + Jinja2 TikZ code generation (both modes per main.tex)
        t4 = time.perf_counter()
        tex_stitched = generate_stitched_tikz(stitched_graph, page_graphs=local_graphs)
        tex_paginated = generate_paginated_tikz(local_graphs)
        tikz_ms = (time.perf_counter() - t4) * 1000.0

        total_ms = (time.perf_counter() - t_all0) * 1000.0
        timings = TimingStats(
            detect_ms=detect_ms,
            ocr_ms=ocr_ms,
            graph_ms=graph_ms,
            tikz_ms=tikz_ms,
            total_ms=total_ms,
            num_pages=len(images_bgr),
        )
        return PipelineOutput(
            doc_id=doc_id,
            local_graphs=local_graphs,
            stitched_graph=stitched_graph,
            tex_stitched=tex_stitched,
            tex_paginated=tex_paginated,
            timings=timings,
        )

    def process_paths(
        self,
        image_paths: Sequence[Union[str, Path]],
        doc_id: Optional[str] = None,
    ) -> PipelineOutput:
        imgs = load_page_images(image_paths)
        resolved_id = doc_id or Path(image_paths[0]).stem
        return self.process_images(imgs, doc_id=resolved_id)
