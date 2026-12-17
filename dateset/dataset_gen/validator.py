"""Automated dataset validator verifying TeX compilation, YOLO11-Pose format, graph.json, and zero split leakage."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import yaml

from .config import ARROW_CLASS_ID, CLASS_NAMES, GOST_NODE_CLASSES, KEYPOINT_CLASS_IDS
from .tikz_renderer import verify_tex_compiles


def validate_dataset(
    dataset_dir: Path,
    *,
    verify_tex: bool = True,
    max_tex_checks: int = 0,
    min_long_side: int = 1280,
) -> Tuple[bool, Dict[str, Any]]:
    """
    Runs comprehensive validation over a generated dataset directory:
      1. dataset.yaml schema & 9 classes + kpt_shape [2, 3]
      2. Zero document-ID leakage across splits (train, val, test_clean, test_corrupted)
      3. All YOLO11-Pose .txt labels:
         - 11 fields per line, class_id in 0..8
         - xc, yc, w, h in [0, 1], w > 0, h > 0, box edges within [0, 1]
         - arrow (7): vt == 2, vh == 2, tail & head in [0, 1] and inside arrow bbox
         - non-arrow (0..6, 8): literally 0 0 0 0 0 0
      4. All images readable and dimensions match graph.json
      5. All graph.json files valid (local_graphs + stitched_graph with connectors contracted)
      6. Reference .tex files compile cleanly with pdflatex (0 errors)
    """
    errors: List[str] = []
    warnings: List[str] = []
    class_counts: Counter = Counter()
    split_docs: Dict[str, set] = defaultdict(set)
    doc_to_splits: Dict[str, set] = defaultdict(set)

    # 1. Validate dataset.yaml
    yaml_path = dataset_dir / "dataset.yaml"
    if not yaml_path.exists():
        errors.append("Missing dataset.yaml")
    else:
        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        names = cfg.get("names", {})
        if len(names) != len(CLASS_NAMES):
            errors.append(f"dataset.yaml must define {len(CLASS_NAMES)} classes, got {len(names)}")
        else:
            for cid, expected in CLASS_NAMES.items():
                actual = names.get(cid, names.get(str(cid)))
                if actual != expected:
                    errors.append(f"dataset.yaml class {cid}: expected '{expected}', got '{actual}'")
        if cfg.get("kpt_shape") != [2, 3]:
            errors.append(f"dataset.yaml kpt_shape must be [2, 3], got {cfg.get('kpt_shape')}")

    # 2. Scan all graph.json files
    graphs_dir = dataset_dir / "graphs"
    graph_files = sorted(graphs_dir.glob("*.json")) if graphs_dir.exists() else []
    if not graph_files:
        errors.append(f"No graph JSON files found in {graphs_dir}")

    total_pages = 0
    total_labels = 0
    tex_files_to_check: List[Path] = []

    for gf in graph_files:
        try:
            gdata = json.loads(gf.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid JSON in {gf.name}: {exc}")
            continue

        doc_id = gdata.get("doc_id", gf.stem)
        split = gdata.get("split", "")
        if not split:
            errors.append(f"{doc_id}: missing 'split'")
        else:
            split_docs[split].add(doc_id)
            doc_to_splits[doc_id].add(split)

        stitched_tex = gdata.get("stitched_tex_file")
        if stitched_tex:
            stp = dataset_dir / stitched_tex
            if not stp.exists():
                errors.append(f"{doc_id}: missing stitched tex {stitched_tex}")
            else:
                tex_files_to_check.append(stp)

        # Validate stitched_graph
        sg = gdata.get("stitched_graph")
        if not sg or "vertices" not in sg or "edges" not in sg:
            errors.append(f"{doc_id}: missing stitched_graph vertices/edges")
        else:
            sv_ids = set()
            for v in sg["vertices"]:
                for req_k in ("id", "type", "bbox", "text", "page"):
                    if req_k not in v:
                        errors.append(f"{doc_id}: stitched vertex missing '{req_k}'")
                if v.get("type") == "connector":
                    errors.append(f"{doc_id}: uncontracted connector '{v.get('id')}' in stitched_graph!")
                if v.get("type") not in GOST_NODE_CLASSES:
                    errors.append(f"{doc_id}: invalid GOST type '{v.get('type')}' in stitched_graph")
                sv_ids.add(v.get("id"))
            for e in sg["edges"]:
                for req_k in ("src", "dst", "label", "segments"):
                    if req_k not in e:
                        errors.append(f"{doc_id}: stitched edge missing '{req_k}'")
                if e.get("src") not in sv_ids or e.get("dst") not in sv_ids:
                    errors.append(f"{doc_id}: stitched edge ({e.get('src')} -> {e.get('dst')}) references unknown vertex")
                segs = e.get("segments", [])
                if not segs:
                    errors.append(f"{doc_id}: stitched edge has empty segments")
                if e.get("stitched_via") in ("connector", "borderless") and len(segs) < 2:
                    errors.append(f"{doc_id}: stitched edge via {e.get('stitched_via')} has < 2 segments")

        # Validate each page
        pages = gdata.get("pages", [])
        if len(pages) != gdata.get("num_pages"):
            errors.append(f"{doc_id}: num_pages mismatch ({len(pages)} vs {gdata.get('num_pages')})")

        for pinfo in pages:
            total_pages += 1
            pnum = pinfo["page"]
            img_p = dataset_dir / pinfo["image_file"]
            lbl_p = dataset_dir / pinfo["label_file"]
            tex_p = dataset_dir / pinfo["tex_file"]

            # Verify split consistency in file paths
            if f"/{split}/" not in pinfo["image_file"].replace("\\", "/"):
                errors.append(f"{doc_id} p{pnum}: image path not in split '{split}'")
            if f"/{split}/" not in pinfo["label_file"].replace("\\", "/"):
                errors.append(f"{doc_id} p{pnum}: label path not in split '{split}'")

            if not img_p.exists():
                errors.append(f"{doc_id} p{pnum}: missing image {img_p}")
            else:
                img = cv2.imread(str(img_p))
                if img is None:
                    errors.append(f"{doc_id} p{pnum}: unreadable image {img_p}")
                else:
                    ih, iw = img.shape[:2]
                    if iw != pinfo["width"] or ih != pinfo["height"]:
                        errors.append(f"{doc_id} p{pnum}: image size mismatch ({iw}x{ih} vs {pinfo['width']}x{pinfo['height']})")
                    if max(iw, ih) < min_long_side:
                        warnings.append(f"{doc_id} p{pnum}: long side {max(iw, ih)} < {min_long_side}")

            if not tex_p.exists():
                errors.append(f"{doc_id} p{pnum}: missing tex {tex_p}")
            else:
                tex_files_to_check.append(tex_p)

            if not lbl_p.exists():
                errors.append(f"{doc_id} p{pnum}: missing YOLO label {lbl_p}")
            else:
                lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if not lines:
                    errors.append(f"{doc_id} p{pnum}: empty YOLO label file")
                for lno, ln in enumerate(lines, start=1):
                    total_labels += 1
                    toks = ln.split()
                    if len(toks) != 11:
                        errors.append(f"{lbl_p.name}:{lno}: expected 11 fields, got {len(toks)}")
                        continue
                    try:
                        cid = int(toks[0])
                        xc, yc, bw, bh = (float(toks[i]) for i in range(1, 5))
                        xt, yt, vt = float(toks[5]), float(toks[6]), int(float(toks[7]))
                        xh, yh, vh = float(toks[8]), float(toks[9]), int(float(toks[10]))
                    except ValueError as exc:
                        errors.append(f"{lbl_p.name}:{lno}: parse error {exc}")
                        continue

                    if cid not in CLASS_NAMES:
                        errors.append(f"{lbl_p.name}:{lno}: invalid class_id {cid}")
                        continue
                    class_counts[cid] += 1

                    tol = 1e-4
                    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and bw > 0.0 and bh > 0.0 and bw <= 1.0 and bh <= 1.0):
                        errors.append(f"{lbl_p.name}:{lno}: invalid bbox ({xc}, {yc}, {bw}, {bh})")
                    if (xc - bw * 0.5 < -tol) or (xc + bw * 0.5 > 1.0 + tol) or (yc - bh * 0.5 < -tol) or (yc + bh * 0.5 > 1.0 + tol):
                        errors.append(f"{lbl_p.name}:{lno}: bbox out of [0,1] bounds ({xc}, {yc}, {bw}, {bh})")

                    if cid in KEYPOINT_CLASS_IDS:
                        if vt != 2 or vh != 2:
                            errors.append(f"{lbl_p.name}:{lno}: link class {cid} must have v_tail=2, v_head=2 (got {vt}, {vh})")
                        if not (0.0 <= xt <= 1.0 and 0.0 <= yt <= 1.0 and 0.0 <= xh <= 1.0 and 0.0 <= yh <= 1.0):
                            errors.append(f"{lbl_p.name}:{lno}: link keypoints out of [0,1]")
                        # Keypoints must reside inside the link's bounding box
                        x1, x2 = xc - bw * 0.5 - 2e-3, xc + bw * 0.5 + 2e-3
                        y1, y2 = yc - bh * 0.5 - 2e-3, yc + bh * 0.5 + 2e-3
                        if not (x1 <= xt <= x2 and y1 <= yt <= y2 and x1 <= xh <= x2 and y1 <= yh <= y2):
                            errors.append(f"{lbl_p.name}:{lno}: link tail/head outside its own bbox")
                    else:
                        if toks[5:] != ["0", "0", "0", "0", "0", "0"]:
                            errors.append(f"{lbl_p.name}:{lno}: non-link class {cid} must end with '0 0 0 0 0 0', got {' '.join(toks[5:])}")

    # 3. Check zero document-ID leakage across splits
    for did, splits in doc_to_splits.items():
        if len(splits) > 1:
            errors.append(f"Split leakage detected: doc '{did}' appears in {sorted(splits)}")

    # Also cross-check image/label filenames across split directories directly
    split_dirs = ["train", "val", "test_clean", "test_corrupted"]
    seen_doc_split: Dict[str, str] = {}
    for sp in split_dirs:
        img_sp = dataset_dir / "images" / sp
        if not img_sp.exists():
            continue
        for img_f in img_sp.glob("*.png"):
            # Expected naming: <doc_id>_p<k>.png
            base = img_f.stem.rsplit("_p", 1)[0]
            if base in seen_doc_split and seen_doc_split[base] != sp:
                errors.append(f"File-level split leakage: '{base}' in both '{seen_doc_split[base]}' and '{sp}'")
            seen_doc_split[base] = sp

    # 4. Verify .tex compilation with pdflatex
    tex_checked = 0
    tex_passed = 0
    if verify_tex and tex_files_to_check:
        # Deduplicate preserving order
        uniq_tex = list(dict.fromkeys(tex_files_to_check))
        if max_tex_checks > 0:
            uniq_tex = uniq_tex[:max_tex_checks]
        for tp in uniq_tex:
            tex_checked += 1
            ok, err = verify_tex_compiles(tp)
            if ok:
                tex_passed += 1
            else:
                errors.append(f"pdflatex failed on {tp.name}: {err[:240]}")

    report = {
        "valid": len(errors) == 0,
        "num_docs": len(graph_files),
        "num_pages": total_pages,
        "num_label_objects": total_labels,
        "class_counts": {str(k): int(class_counts.get(k, 0)) for k in sorted(CLASS_NAMES.keys())},
        "splits": {sp: len(dset) for sp, dset in split_docs.items()},
        "tex_checked": tex_checked,
        "tex_passed": tex_passed,
        "num_errors": len(errors),
        "num_warnings": len(warnings),
        "errors": errors[:50],
        "warnings": warnings[:50],
    }
    return len(errors) == 0, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate generated GOST 19.701-90 YOLO-Pose dataset")
    parser.add_argument("dataset_dir", type=str, help="Path to generated dataset directory")
    parser.add_argument("--no-tex", action="store_true", help="Skip pdflatex recompilation check")
    parser.add_argument("--max-tex", type=int, default=0, help="Max .tex files to compile (0 = all)")
    args = parser.parse_args()

    ok, rep = validate_dataset(Path(args.dataset_dir), verify_tex=not args.no_tex, max_tex_checks=args.max_tex)
    print(json.dumps(rep, ensure_ascii=False, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
