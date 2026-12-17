"""CLI for end-to-end GOST 19.701-90 flowchart recognition, TikZ translation, and Task 6 evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from detector.oks_nms import KEYPOINT_CLASS_IDS

from .evaluator import evaluate_dataset
from .runner import FlowchartPipeline, load_page_images
from .tikz_generator import compile_tikz_pdflatex


def _save_debug_overlays(pipe: FlowchartPipeline, imgs: list[np.ndarray], out_dir: Path, stem: str) -> None:
    palette = {
        0: (0, 140, 255),
        1: (220, 80, 0),
        2: (0, 180, 0),
        3: (180, 0, 180),
        4: (0, 180, 180),
        5: (120, 60, 200),
        6: (255, 0, 128),
        7: (255, 60, 60),
        8: (40, 160, 255),
        9: (190, 90, 140),
        10: (140, 70, 190),
        11: (30, 110, 190),
        12: (80, 150, 90),
        13: (90, 90, 90),
        14: (160, 120, 40),
    }
    for idx, img in enumerate(imgs, start=1):
        dets = pipe.detector.predict(img, conf_thr=pipe.conf_thr, oks_thr_arrows=0.55, use_oks_nms=True)
        vis = img.copy()
        for d in dets:
            x1, y1, x2, y2 = map(int, d.bbox_xyxy)
            col = palette.get(d.class_id, (0, 0, 0))
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2 if d.class_id not in KEYPOINT_CLASS_IDS else 1)
            if d.class_id in KEYPOINT_CLASS_IDS and d.tail is not None and d.head is not None:
                tx, ty = int(d.tail[0]), int(d.tail[1])
                hx, hy = int(d.head[0]), int(d.head[1])
                cv2.circle(vis, (tx, ty), 7, (0, 200, 0), -1)
                cv2.circle(vis, (hx, hy), 7, (0, 0, 230), -1)
                cv2.arrowedLine(vis, (tx, ty), (hx, hy), (255, 0, 200), 2, tipLength=0.06)
            else:
                cv2.putText(vis, f"{d.class_name}:{d.conf:.2f}", (x1, max(18, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        ok, buf = cv2.imencode(".png", vis)
        if ok:
            (out_dir / f"{stem}_p{idx}_debug.png").write_bytes(buf.tobytes())


def cmd_run(args: argparse.Namespace) -> None:
    pipe = FlowchartPipeline(
        onnx_model_path=args.model,
        imgsz=args.imgsz,
        conf_thres=args.conf,
        ocr_lang=args.ocr_lang,
        ocr_threads=args.threads,
    )
    imgs = load_page_images(args.images)
    doc_id = args.doc_id or Path(args.images[0]).stem
    out = pipe.process_images(imgs, doc_id=doc_id)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out.doc_id

    (out_dir / f"{stem}_graph.json").write_text(
        json.dumps(out.to_json_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / f"{stem}_stitched.tex").write_text(out.tex_stitched, encoding="utf-8")
    (out_dir / f"{stem}_paginated.tex").write_text(out.tex_paginated, encoding="utf-8")

    if args.save_debug:
        _save_debug_overlays(pipe, imgs, out_dir, stem)

    compile_info = {}
    if args.compile_pdf:
        ok_st, err_st = compile_tikz_pdflatex(out.tex_stitched, output_pdf_path=out_dir / f"{stem}_stitched.pdf")
        ok_pg, err_pg = compile_tikz_pdflatex(out.tex_paginated, output_pdf_path=out_dir / f"{stem}_paginated.pdf")
        compile_info = {
            "stitched_pdf_ok": ok_st,
            "stitched_err": err_st,
            "paginated_pdf_ok": ok_pg,
            "paginated_err": err_pg,
        }

    summary = {
        "doc_id": out.doc_id,
        "num_pages": len(out.local_graphs),
        "stitched_vertices": len(out.stitched_graph.vertices),
        "stitched_edges": len(out.stitched_graph.edges),
        "connector_pairs": len(out.stitched_graph.connector_pairs),
        "timings": out.timings.to_dict(),
        **compile_info,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def cmd_eval(args: argparse.Namespace) -> None:
    pipe = FlowchartPipeline(
        onnx_model_path=args.model,
        imgsz=args.imgsz,
        conf_thres=args.conf,
        ocr_lang=args.ocr_lang,
        ocr_threads=args.threads,
    )
    splits = [s.strip() for s in args.splits.split(",") if s.strip()] if args.splits else None
    rep = evaluate_dataset(
        pipeline=pipe,
        dataset_dir=Path(args.dataset_dir),
        splits=splits,
        max_docs_per_split=args.max_docs_per_split,
        verify_compile=not args.no_compile,
        max_compile_checks=args.max_compile_checks,
    )
    if args.out_report:
        out_p = Path(args.out_report)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep["splits"], ensure_ascii=False, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="GOST 19.701-90 Flowchart -> Graph -> TikZ Pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Recognize 1..K flowchart page images and generate TikZ")
    p_run.add_argument("--images", nargs="+", required=True, help="Ordered page image path(s)")
    p_run.add_argument("--model", type=str, default="trained_models/yolo11s-pose_gost_full_img1280/best.onnx")
    p_run.add_argument("--imgsz", type=int, default=1280)
    p_run.add_argument("--conf", type=float, default=0.25)
    p_run.add_argument("--ocr-lang", type=str, default="cyrillic", choices=["cyrillic", "eslav"])
    p_run.add_argument("--threads", type=int, default=8)
    p_run.add_argument("--doc-id", type=str, default=None)
    p_run.add_argument("--out-dir", type=str, default="pipeline_out")
    p_run.add_argument("--compile-pdf", action="store_true")
    p_run.add_argument("--save-debug", action="store_true", help="Save detection & arrow keypoint overlay PNG(s)")
    p_run.set_defaults(func=cmd_run)

    p_eval = sub.add_parser("eval", help="Evaluate full end-to-end metrics on a dataset")
    p_eval.add_argument("--dataset-dir", type=str, required=True)
    p_eval.add_argument("--model", type=str, default="trained_models/yolo11s-pose_gost_full_img1280/best.onnx")
    p_eval.add_argument("--imgsz", type=int, default=1280)
    p_eval.add_argument("--conf", type=float, default=0.25)
    p_eval.add_argument("--ocr-lang", type=str, default="cyrillic", choices=["cyrillic", "eslav"])
    p_eval.add_argument("--threads", type=int, default=8)
    p_eval.add_argument("--splits", type=str, default="", help="Comma-separated splits (empty = all)")
    p_eval.add_argument("--max-docs-per-split", type=int, default=None)
    p_eval.add_argument("--no-compile", action="store_true")
    p_eval.add_argument("--max-compile-checks", type=int, default=None)
    p_eval.add_argument("--out-report", type=str, default="")
    p_eval.set_defaults(func=cmd_eval)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
