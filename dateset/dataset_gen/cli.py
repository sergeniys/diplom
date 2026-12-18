"""CLI entry point for generating synthetic GOST 19.701-90 flowchart datasets (demo & full modes)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import yaml
from tqdm import tqdm

from .augmenter import augment_rendered_page
from .config import ARROW_CLASS_ID, CLASS_NAMES, KEYPOINT_CLASS_IDS, sample_style
from .graph_gen import ProceduralAlgorithmGenerator, build_ground_truth_graphs
from .tikz_renderer import DetectedObject, compile_and_rasterize_page, render_stitched_tex
from .validator import validate_dataset
from .visualizer import build_demo_preview_html, draw_debug_visualization

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


@dataclass
class DocJob:
    doc_id: str
    seed: int
    split: str
    tier: str
    layout_mode: str
    output_dir: str
    save_debug_vis: bool = False
    domain_key: Optional[str] = None
    font_key: Optional[str] = None
    arrow_style_key: Optional[str] = None
    branch_labels: Optional[Tuple[str, str]] = None
    line_width_pt: Optional[float] = None
    forced_stages: Optional[List[str]] = None
    num_stages: Optional[int] = None
    max_depth: int = 2
    force_homoglyph: bool = False
    cross_script_mismatch: bool = False
    aug_preset: Optional[str] = None
    omit_standard_arrows: Optional[bool] = None
    style_preset: Optional[str] = None
    scenario_tag: str = "random"
    scenario_desc: str = ""


def _format_yolo_pose_line(obj: DetectedObject) -> str:
    """Formats one object in strict YOLO11-Pose 11-column format."""
    base = f"{obj.class_id} {obj.xc:.6f} {obj.yc:.6f} {obj.w:.6f} {obj.h:.6f}"
    if obj.class_id in KEYPOINT_CLASS_IDS and obj.tail is not None and obj.head is not None:
        return f"{base} {obj.tail[0]:.6f} {obj.tail[1]:.6f} 2 {obj.head[0]:.6f} {obj.head[1]:.6f} 2"
    return f"{base} 0 0 0 0 0 0"


def _is_doc_completed(output_dir: Path, doc_id: str) -> Optional[Dict[str, Any]]:
    """Checks if `doc_id` was already fully generated and all referenced files exist (for resume)."""
    graph_path = output_dir / "graphs" / f"{doc_id}.json"
    if not graph_path.exists():
        return None
    try:
        rec = json.loads(graph_path.read_text(encoding="utf-8"))
        for pinfo in rec.get("pages", []):
            if not (output_dir / pinfo["image_file"]).exists():
                return None
            if not (output_dir / pinfo["label_file"]).exists():
                return None
            if not (output_dir / pinfo["tex_file"]).exists():
                return None
        if rec.get("stitched_tex_file") and not (output_dir / rec["stitched_tex_file"]).exists():
            return None
        return rec
    except Exception:
        return None


def _execute_doc_job(job: DocJob) -> Tuple[bool, Optional[Dict[str, Any]], str]:
    """Worker function executed in a process pool to generate one complete (1..3 page) document."""
    out_dir = Path(job.output_dir)
    rng = random.Random(job.seed)

    try:
        style = sample_style(
            rng,
            font_key=job.font_key,
            arrow_style_key=job.arrow_style_key,
            branch_labels=job.branch_labels,
            line_width_pt=job.line_width_pt,
            omit_standard_arrows=job.omit_standard_arrows,
            flow_direction=("LR" if job.layout_mode == "single_lr" else "TD"),
            compact_mode=(job.layout_mode == "compact_single"),
            style_preset=job.style_preset,
        )
        gen = ProceduralAlgorithmGenerator(rng)
        doc = gen.generate_document(
            job.doc_id,
            style,
            domain_key=job.domain_key,
            layout_mode=job.layout_mode,
            forced_stages=job.forced_stages,
            num_stages=job.num_stages,
            max_depth=job.max_depth,
            force_homoglyph=job.force_homoglyph,
            cross_script_mismatch=job.cross_script_mismatch,
            scenario_tag=job.scenario_tag,
        )

        # Ensure output subdirectories exist
        img_dir = out_dir / "images" / job.split
        lbl_dir = out_dir / "labels" / job.split
        tex_dir = out_dir / "tex"
        graph_dir = out_dir / "graphs"
        vis_dir = out_dir / "debug_vis"
        for d in (img_dir, lbl_dir, tex_dir, graph_dir):
            d.mkdir(parents=True, exist_ok=True)
        if job.save_debug_vis:
            vis_dir.mkdir(parents=True, exist_ok=True)

        # Save clean stitched reference .tex
        stitched_tex = render_stitched_tex(doc)
        stitched_tex_rel = f"tex/{job.doc_id}_stitched.tex"
        (out_dir / stitched_tex_rel).write_text(stitched_tex, encoding="utf-8")

        page_node_bboxes: Dict[int, Dict[str, List[float]]] = {}
        page_edge_segments: Dict[int, Dict[str, Dict[str, Any]]] = {}
        page_records: List[Dict[str, Any]] = []
        class_counts: Counter = Counter()

        for page in doc.pages:
            pnum = page.page_num
            rendered = compile_and_rasterize_page(page, style)
            aug = augment_rendered_page(rendered, tier=job.tier, rng=rng, preset=job.aug_preset)

            page_stem = f"{job.doc_id}_p{pnum}"
            img_rel = f"images/{job.split}/{page_stem}.png"
            lbl_rel = f"labels/{job.split}/{page_stem}.txt"
            tex_rel = f"tex/{page_stem}.tex"

            # Save raster PNG
            cv2.imwrite(str(out_dir / img_rel), aug.image_bgr)
            # Save per-page reference .tex
            (out_dir / tex_rel).write_text(rendered.tex_clean, encoding="utf-8")
            # Save YOLO11-Pose label file
            yolo_lines = [_format_yolo_pose_line(obj) for obj in aug.objects]
            (out_dir / lbl_rel).write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

            for obj in aug.objects:
                class_counts[obj.class_id] += 1

            page_node_bboxes[pnum] = aug.node_bboxes
            page_edge_segments[pnum] = aug.edge_segments

            vis_rel = ""
            if job.save_debug_vis:
                vis_rel = f"debug_vis/{page_stem}_vis.png"
                title = f"{job.doc_id} p{pnum}/{len(doc.pages)} | {job.tier} | {style.font_key} | {job.scenario_tag}"
                vis_img = draw_debug_visualization(aug.image_bgr, aug.objects, title=title)
                cv2.imwrite(str(out_dir / vis_rel), vis_img)

            page_records.append({
                "page": pnum,
                "image_file": img_rel,
                "label_file": lbl_rel,
                "tex_file": tex_rel,
                "debug_vis_file": vis_rel,
                "width": aug.width,
                "height": aug.height,
                "dpi": rendered.dpi_used,
                "applied_effects": aug.applied_effects,
            })

        local_graphs, stitched_graph = build_ground_truth_graphs(doc, page_node_bboxes, page_edge_segments)
        for p_rec, lg in zip(page_records, local_graphs):
            p_rec["local_graph"] = lg

        doc_record: Dict[str, Any] = {
            "doc_id": job.doc_id,
            "split": job.split,
            "degradation_tier": job.tier,
            "domain": doc.domain,
            "num_pages": len(doc.pages),
            "break_types": doc.break_types,
            "scenario_tag": job.scenario_tag,
            "scenario_desc": job.scenario_desc,
            "stitched_tex_file": stitched_tex_rel,
            "style": style.to_dict(),
            "pages": page_records,
            "stitched_graph": stitched_graph,
            "class_counts": {str(k): int(v) for k, v in class_counts.items()},
        }
        (graph_dir / f"{job.doc_id}.json").write_text(
            json.dumps(doc_record, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return True, doc_record, ""
    except Exception as exc:
        return False, None, f"{job.doc_id}: {type(exc).__name__}: {exc}"


def build_demo_jobs(output_dir: str, seed: int) -> List[DocJob]:
    """
    Constructs 20 carefully curated diverse documents covering 100% of main.tex requirements:
      - All 9 Cyrillic fonts, 5 arrow styles, 5 branch-label styles, all 9 classes
      - Clean / moderate / hard tiers across all 4 splits (train, val, test_clean, test_corrupted)
      - Nested loops (decision + preparation), T-junction merges, orthogonal 90° crossings, subroutines
      - On-page breaks (K=1) with paired connectors & decision->connector
      - Multi-page breaks (K=2..3) with paired connectors (homoglyphs, decision->connector, dual-branch)
        AND borderless breaks without connectors!
    """
    specs = [
        # 1-6: Clean digital styles & core topologies
        dict(split="train", tier="clean", layout_mode="single", domain_key="business",
             font_key="cm_serif", arrow_style_key="stealth", branch_labels=("Да", "Нет"), line_width_pt=0.85,
             forced_stages=["if_else", "seq"], max_depth=2,
             scenario_tag="clean_linear_ifelse", scenario_desc="Clean digital (CM Serif), if-else + LaTeX special chars (_, %, &, #, $)"),
        dict(split="train", tier="clean", layout_mode="single", domain_key="arrays",
             font_key="ptsans", arrow_style_key="stealth_open", branch_labels=("Да", "Нет"), line_width_pt=0.70,
             forced_stages=["for_prep", "if_then"], max_depth=2,
             scenario_tag="clean_for_prep", scenario_desc="Clean digital (PT Sans), for-loop via preparation hexagon + subroutines"),
        dict(split="train", tier="clean", layout_mode="single", domain_key="math",
             font_key="tempora", arrow_style_key="latex", branch_labels=("+", "-"), line_width_pt=1.05,
             forced_stages=["while_loop", "if_else"], max_depth=2,
             scenario_tag="clean_while_tmerge", scenario_desc="Clean digital (Tempora), while-loop + T-junction merges + (+/-) labels"),
        dict(split="val", tier="clean", layout_mode="single", domain_key="embedded",
             font_key="cm_mono", arrow_style_key="triangle", branch_labels=("1", "0"), line_width_pt=0.95,
             forced_stages=["do_while", "if_then"], max_depth=2,
             scenario_tag="clean_dowhile_10", scenario_desc="Clean digital (CM Mono), do-while T-merge return + (1/0) labels"),
        dict(split="test_clean", tier="clean", layout_mode="single", domain_key="arrays",
             font_key="ptserif", arrow_style_key="classic", branch_labels=("Да", "Нет"), line_width_pt=0.70,
             forced_stages=["nested_loops"], max_depth=3,
             scenario_tag="clean_nested_loops", scenario_desc="Clean digital (PT Serif), nested loops (preparation + decision, long return arrows)"),
        dict(split="test_clean", tier="clean", layout_mode="single", domain_key="network",
             font_key="cmbright", arrow_style_key="stealth", branch_labels=("Истина", "Ложь"), line_width_pt=1.15,
             forced_stages=["orthogonal_crossing", "if_else"], max_depth=3,
             scenario_tag="clean_crossing_branching", scenario_desc="Clean digital (CM Bright), 90-deg orthogonal crossing + nested branching + T-merges"),

        # 7-8: Single-page (K=1) breaks with paired connectors
        dict(split="train", tier="clean", layout_mode="onpage_connector", domain_key="arrays",
             font_key="ptsansnarrow", arrow_style_key="latex", branch_labels=("Да", "Нет"), line_width_pt=0.80,
             force_homoglyph=False,
             scenario_tag="onpage_conn_digits", scenario_desc="On-page break (K=1, 2 columns) with paired numeric connector (18+ blocks)"),
        dict(split="train", tier="moderate", layout_mode="onpage_decision_connector", domain_key="business",
             font_key="ptmono", arrow_style_key="triangle", branch_labels=("Да", "Нет"), line_width_pt=0.90,
             force_homoglyph=True, cross_script_mismatch=True, aug_preset="scan_yellow",
             scenario_tag="onpage_dec_conn_homoglyph", scenario_desc="On-page decision->connector break with Cyrillic/Latin homoglyph + yellowed scan"),

        # 9-11: Moderate scans & smartphone photos
        dict(split="train", tier="moderate", layout_mode="single", domain_key="math",
             font_key="cm_sans", arrow_style_key="stealth", branch_labels=("Да", "Нет"), line_width_pt=0.95,
             forced_stages=["nested_loops", "if_then"], max_depth=2, aug_preset="light_rot",
             scenario_tag="mod_nested_rot", scenario_desc="Moderate scan (CM Sans, lighting + Affine +-4 deg), nested loops + T-merges"),
        dict(split="val", tier="moderate", layout_mode="single", domain_key="embedded",
             font_key="ptserif", arrow_style_key="latex", branch_labels=("Yes", "No"), line_width_pt=0.75,
             forced_stages=["for_prep", "if_else", "while_loop"], max_depth=2, aug_preset="photo_moderate",
             scenario_tag="mod_photo_persp", scenario_desc="Moderate photo (PT Serif, Perspective + ISONoise + JPEG), 15+ embedded blocks"),
        dict(split="train", tier="moderate", layout_mode="single", domain_key="network",
             font_key="tempora", arrow_style_key="classic", branch_labels=("+", "-"), line_width_pt=1.10,
             forced_stages=["if_else", "do_while", "seq"], max_depth=2, aug_preset="faded_gray",
             scenario_tag="mod_faded_gray", scenario_desc="Moderate scan (Tempora, faded gray ink + Letterpress + blur), (+/-) labels"),

        # 12-14: Hard scans & photos (compact A4 proportions, readable for OCR)
        dict(split="train", tier="hard", layout_mode="single", domain_key="business",
             font_key="cm_serif", arrow_style_key="stealth", branch_labels=("Да", "Нет"), line_width_pt=0.85,
             forced_stages=["for_prep", "if_else", "do_while"], max_depth=2, aug_preset="hard_sepia_shadow",
             scenario_tag="hard_sepia_bleed", scenario_desc="Hard archival scan (brown/sepia ink + BleedThrough + ShadowCast + FoldCrease + Perspective)"),
        dict(split="test_corrupted", tier="hard", layout_mode="single", domain_key="arrays",
             font_key="ptsans", arrow_style_key="triangle", branch_labels=("Да", "Нет"), line_width_pt=1.00,
             forced_stages=["orthogonal_crossing"], max_depth=2, aug_preset="hard_camera",
             scenario_tag="hard_camera_cross", scenario_desc="Hard smartphone photo (Perspective + Affine +-5.5 deg + ISONoise + JPEG) + 90-deg crossing"),
        dict(split="test_corrupted", tier="hard", layout_mode="onpage_connector", domain_key="embedded",
             font_key="ptsansnarrow", arrow_style_key="latex", branch_labels=("1", "0"), line_width_pt=1.15,
             aug_preset="hard_photocopy",
             scenario_tag="hard_photocopy_large", scenario_desc="Hard photocopy (BadPhotoCopy + InkBleed + FoldCrease + Affine +-4 deg), 2-col 18+ blocks"),

        # 15-18: Multi-page 2 sheets (K=2) — strictly GOST 19.701-90 paired connectors!
        dict(split="train", tier="clean", layout_mode="multipage_2_connector", domain_key="math",
             font_key="ptserif", arrow_style_key="stealth", branch_labels=("Да", "Нет"), line_width_pt=0.80,
             force_homoglyph=True, cross_script_mismatch=True,
             scenario_tag="mp2_conn_homoglyph", scenario_desc="Multi-page K=2 (clean), paired GOST connector with Cyrillic/Latin homoglyph mismatch"),
        dict(split="val", tier="moderate", layout_mode="multipage_2_decision_connector", domain_key="network",
             font_key="ptsans", arrow_style_key="latex", branch_labels=("Да", "Нет"), line_width_pt=0.90,
             force_homoglyph=True, cross_script_mismatch=True, aug_preset="scan_yellow",
             scenario_tag="mp2_dec_conn_label", scenario_desc="Multi-page K=2 (moderate), decision->connector preserving edge_label + homoglyph"),
        dict(split="test_clean", tier="clean", layout_mode="multipage_2_connector", domain_key="arrays",
             font_key="tempora", arrow_style_key="triangle", branch_labels=("+", "-"), line_width_pt=0.95,
             force_homoglyph=False,
             scenario_tag="mp2_gost_conn_clean", scenario_desc="Multi-page K=2 (clean), strict GOST paired connector + (+/-) branch labels"),
        dict(split="test_corrupted", tier="hard", layout_mode="multipage_2_decision_connector", domain_key="embedded",
             font_key="cm_serif", arrow_style_key="stealth_open", branch_labels=("Да", "Нет"), line_width_pt=1.05,
             force_homoglyph=True, cross_script_mismatch=True, aug_preset="hard_sepia_shadow",
             scenario_tag="mp2_dec_conn_hard", scenario_desc="Multi-page K=2 (hard scan + perspective), decision->connector with homoglyph"),

        # 19-20: Multi-page 3 sheets (K=3) — strictly GOST 19.701-90 paired connectors!
        dict(split="train", tier="moderate", layout_mode="multipage_3_connector", domain_key="business",
             font_key="ptmono", arrow_style_key="stealth", branch_labels=("Да", "Нет"), line_width_pt=0.85,
             force_homoglyph=True, cross_script_mismatch=True, aug_preset="photo_moderate",
             scenario_tag="mp3_dual_conn", scenario_desc="Multi-page K=3 (moderate photo), dual-branch decision->2 GOST connectors + homoglyphs"),
        dict(split="test_corrupted", tier="hard", layout_mode="multipage_3_chained_connector", domain_key="network",
             font_key="cmbright", arrow_style_key="classic", branch_labels=("+", "-"), line_width_pt=1.05,
             force_homoglyph=True, cross_script_mismatch=True, aug_preset="hard_camera",
             scenario_tag="mp3_chained_conn_hard", scenario_desc="Multi-page K=3 (hard photo), chained GOST connectors (p1->p2 decision->conn, p2->p3 conn)"),

        # 21-24: Full GOST 19.701-90 Program Flowchart showcase (loop_boundary, parallel, switch 3way/comb, ellipsis, comment, dashed_link, LR & arrowheadless п.4.2.1!)
        dict(split="train", tier="clean", layout_mode="single", domain_key="arrays",
             font_key="ptsans", arrow_style_key="stealth", branch_labels=("Да", "Нет"), line_width_pt=0.90,
             forced_stages=["loop_boundary", "parallel"], max_depth=2, omit_standard_arrows=True,
             scenario_tag="gost_loop_parallel_noarrow", scenario_desc="Full GOST: loop_start/loop_end (3.2.2.6) + parallel === (3.2.2.5) + comment + arrowheadless down (4.2.1)"),
        dict(split="val", tier="clean", layout_mode="single", domain_key="math",
             font_key="tempora", arrow_style_key="latex", branch_labels=("Да", "Нет"), line_width_pt=0.85,
             forced_stages=["switch_3way", "ellipsis"], max_depth=2, omit_standard_arrows=False,
             scenario_tag="gost_switch3_ellipsis", scenario_desc="Full GOST: 3-way switch A<B/A=B/A>B (4.3.1.1) + ellipsis ... (3.4.4) + comment + dashed_link"),
        dict(split="test_clean", tier="clean", layout_mode="single", domain_key="network",
             font_key="cm_serif", arrow_style_key="triangle", branch_labels=("Да", "Нет"), line_width_pt=0.90,
             forced_stages=["switch_comb", "loop_boundary"], max_depth=2, omit_standard_arrows=True,
             scenario_tag="gost_switch_comb_clean", scenario_desc="Full GOST: switch-comb (4.3.1.1(2)) + loop_boundary (3.2.2.6) + arrowheadless standard flow"),
        dict(split="test_corrupted", tier="moderate", layout_mode="single_lr", domain_key="embedded",
             font_key="ptserif", arrow_style_key="stealth", branch_labels=("Да", "Нет"), line_width_pt=0.95,
             aug_preset="scan_yellow", omit_standard_arrows=True,
             scenario_tag="gost_lr_horizontal_mod", scenario_desc="Full GOST: horizontal Left-to-Right (LR) layout + arrowheadless rightward flow (4.2.1) + scan"),

        # 25-30: v2 Real-World Domain Randomization showcase (gradients, drop shadows, thick green borders, colorful Paint, draw.io inline, English)
        dict(split="train", tier="clean", layout_mode="compact_single", domain_key="school_simple",
             font_key="ptsans", arrow_style_key="stealth", branch_labels=("да", "нет"),
             forced_stages=["if_else"], omit_standard_arrows=True, style_preset="blue_gradient",
             scenario_tag="v2_blue_gradient_compact", scenario_desc="v2 Real-World: soft blue gradient fill + tight crop + arrowheadless + lowercase labels"),
        dict(split="val", tier="moderate", layout_mode="compact_single", domain_key="english",
             font_key="cm_mono", arrow_style_key="stealth", branch_labels=("yes", "no"),
             forced_stages=["while_loop"], omit_standard_arrows=False, style_preset="gray_shadow", aug_preset="web_blurry_jpeg",
             scenario_tag="v2_gray_shadow_english", scenario_desc="v2 Real-World: gray gradient + drop shadow + English + low-res web JPEG"),
        dict(split="test_clean", tier="clean", layout_mode="compact_single", domain_key="school_simple",
             font_key="ptserif", arrow_style_key="triangle", branch_labels=("Да", "Нет"),
             forced_stages=["linear"], omit_standard_arrows=False, style_preset="green_thick",
             scenario_tag="v2_green_thick_borders", scenario_desc="v2 Real-World: thick olive-green borders (3pt) + tight 5-block vertical crop"),
        dict(split="test_corrupted", tier="moderate", layout_mode="compact_single", domain_key="school_simple",
             font_key="ptserif", arrow_style_key="triangle", branch_labels=("Да", "Нет"),
             forced_stages=["linear"], omit_standard_arrows=False, style_preset="colorful_paint", aug_preset="web_paint_aliased",
             scenario_tag="v2_colorful_paint_aliased", scenario_desc="v2 Real-World: per-block colorful pastel fills + bold uppercase + aliased MS Paint low-res"),
        dict(split="train", tier="clean", layout_mode="compact_single", domain_key="school_simple",
             font_key="ptsans", arrow_style_key="stealth", branch_labels=("Да", "Нет"),
             forced_stages=["if_else"], omit_standard_arrows=False, style_preset="drawio_inline",
             scenario_tag="v2_drawio_inline_sym", scenario_desc="v2 Real-World: draw.io inline white-box labels + symmetric branch merge"),
        dict(split="test_corrupted", tier="hard", layout_mode="compact_single", domain_key="math",
             font_key="cm_sans", arrow_style_key="latex", branch_labels=("да", "нет"),
             forced_stages=["while_loop"], omit_standard_arrows=False, aug_preset="web_blurry_jpeg",
             scenario_tag="v2_compact_while_lowres", scenario_desc="v2 Real-World: compact while-loop + short arrows + low-res blurry web JPEG"),
    ]

    jobs: List[DocJob] = []
    for idx, sp in enumerate(specs, start=1):
        jobs.append(
            DocJob(
                doc_id=f"demo_{idx:02d}",
                seed=seed + idx * 1009,
                output_dir=output_dir,
                save_debug_vis=True,
                **sp,
            )
        )
    return jobs


def build_full_jobs(
    output_dir: str,
    num_docs: int,
    seed: int,
    clean_ratio: float,
    moderate_ratio: float,
    hard_ratio: float,
    vis_sample: int = 0,
) -> List[DocJob]:
    """
    Constructs `num_docs` randomized document jobs with:
      - Strict document-ID split assignment: train (70%), val (15%), test_clean (7.5%), test_corrupted (7.5%)
      - Exact global tier proportions matching clean/moderate/hard ratios
      - Diverse topology mix (~65% single-page incl. on-page breaks, ~35% multi-page K=2..3 -> ~1.35-1.45 pages/doc)
    """
    rng = random.Random(seed)
    total_r = clean_ratio + moderate_ratio + hard_ratio
    c_r, m_r, h_r = clean_ratio / total_r, moderate_ratio / total_r, hard_ratio / total_r

    n_test_clean = max(1, int(round(num_docs * 0.075))) if num_docs >= 14 else 0
    n_test_corr = max(1, int(round(num_docs * 0.075))) if num_docs >= 14 else 0
    n_val = max(1, int(round(num_docs * 0.15))) if num_docs >= 7 else 0
    n_train = max(1, num_docs - n_val - n_test_clean - n_test_corr)

    # Assign splits strictly at document level
    splits = (
        ["train"] * n_train
        + ["val"] * n_val
        + ["test_clean"] * n_test_clean
        + ["test_corrupted"] * n_test_corr
    )
    rng.shuffle(splits)

    # Compute desired tier counts across the entire corpus
    target_clean = int(round(num_docs * c_r))
    target_hard = int(round(num_docs * h_r))
    rem_clean = max(0, target_clean - n_test_clean)

    # Distribute remaining clean / moderate / hard across train + val, and moderate/hard across test_corrupted
    non_test_indices = [i for i, sp in enumerate(splits) if sp in ("train", "val")]
    test_corr_indices = [i for i, sp in enumerate(splits) if sp == "test_corrupted"]
    rng.shuffle(non_test_indices)
    rng.shuffle(test_corr_indices)

    tiers: List[str] = ["moderate"] * num_docs
    for i, sp in enumerate(splits):
        if sp == "test_clean":
            tiers[i] = "clean"

    # Assign hard across test_corrupted (50% of test_corrupted) and train+val
    corr_hard = min(len(test_corr_indices), max(1, len(test_corr_indices) // 2)) if test_corr_indices else 0
    for idx in test_corr_indices[:corr_hard]:
        tiers[idx] = "hard"

    rem_hard = max(0, target_hard - corr_hard)
    for idx in non_test_indices[:rem_clean]:
        tiers[idx] = "clean"
    for idx in non_test_indices[rem_clean : rem_clean + rem_hard]:
        tiers[idx] = "hard"

    layout_modes = [
        ("compact_single", 0.34),
        ("single", 0.18),
        ("single_lr", 0.10),
        ("onpage_connector", 0.07),
        ("onpage_decision_connector", 0.04),
        ("multipage_2_connector", 0.11),
        ("multipage_2_decision_connector", 0.06),
        ("multipage_3_connector", 0.05),
        ("multipage_3_chained_connector", 0.05),
    ]
    lm_keys = [k for k, _ in layout_modes]
    lm_weights = [w for _, w in layout_modes]

    vis_indices = set(rng.sample(range(num_docs), k=min(vis_sample, num_docs))) if vis_sample > 0 else set()

    jobs: List[DocJob] = []
    for i in range(num_docs):
        lmode = rng.choices(lm_keys, weights=lm_weights, k=1)[0]
        forced_stages = None
        if lmode == "single":
            r = rng.random()
            if r < 0.12:
                forced_stages = ["nested_loops", rng.choice(["if_else", "loop_boundary", "seq"])]
            elif r < 0.22:
                forced_stages = ["orthogonal_crossing", rng.choice(["for_prep", "if_else", "seq"])]
            elif r < 0.34:
                forced_stages = ["parallel", rng.choice(["loop_boundary", "if_else", "seq"])]
            elif r < 0.46:
                forced_stages = [rng.choice(["switch_3way", "switch_comb"]), rng.choice(["ellipsis", "loop_boundary", "seq"])]
            elif r < 0.56:
                forced_stages = ["loop_boundary", rng.choice(["ellipsis", "if_else", "while_loop"])]

        jobs.append(
            DocJob(
                doc_id=f"doc_{i + 1:05d}",
                seed=seed + (i + 1) * 7919,
                split=splits[i],
                tier=tiers[i],
                layout_mode=lmode,
                output_dir=output_dir,
                save_debug_vis=(i in vis_indices),
                forced_stages=forced_stages,
                num_stages=rng.randint(1, 2),
                max_depth=rng.choices([2, 3], weights=[0.75, 0.25], k=1)[0],
                force_homoglyph=(rng.random() < 0.55),
                cross_script_mismatch=(rng.random() < 0.40),
                scenario_tag=f"{lmode}_{tiers[i]}",
            )
        )
    return jobs


def write_dataset_yaml(output_dir: Path) -> Path:
    """Writes Ultralytics-ready dataset.yaml for YOLO11-Pose (9 classes, 2 keypoints x 3)."""
    # Ensure split dirs exist even if empty in small runs
    for sp in ("train", "val", "test_clean", "test_corrupted"):
        (output_dir / "images" / sp).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / sp).mkdir(parents=True, exist_ok=True)

    cfg = {
        "path": str(output_dir.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": ["images/test_clean", "images/test_corrupted"],
        "kpt_shape": [2, 3],
        "flip_idx": [0, 1],
        "names": {int(k): v for k, v in CLASS_NAMES.items()},
    }
    yaml_path = output_dir / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return yaml_path


def compute_and_save_stats(
    output_dir: Path,
    records: List[Dict[str, Any]],
    total_attempted: int,
    elapsed_sec: float,
) -> Dict[str, Any]:
    """Computes comprehensive dataset_stats.json."""
    pages_by_split: Counter = Counter()
    docs_by_split: Counter = Counter()
    docs_by_tier: Counter = Counter()
    pages_by_tier: Counter = Counter()
    class_counts: Counter = Counter()
    break_counts: Counter = Counter()
    font_counts: Counter = Counter()

    multipage_docs = 0
    total_pages = 0

    for rec in records:
        sp = rec["split"]
        tr = rec["degradation_tier"]
        npages = int(rec["num_pages"])
        docs_by_split[sp] += 1
        pages_by_split[sp] += npages
        docs_by_tier[tr] += 1
        pages_by_tier[tr] += npages
        total_pages += npages
        if npages > 1:
            multipage_docs += 1
        for bt in rec.get("break_types", []):
            break_counts[bt] += 1
        font_counts[rec.get("style", {}).get("font_key", "unknown")] += 1
        for cid_str, cnt in rec.get("class_counts", {}).items():
            class_counts[int(cid_str)] += int(cnt)

    stats = {
        "total_docs": len(records),
        "total_attempted": total_attempted,
        "compile_success_rate": round(100.0 * len(records) / max(1, total_attempted), 2),
        "total_pages": total_pages,
        "multipage_docs": multipage_docs,
        "multipage_doc_ratio": round(multipage_docs / max(1, len(records)), 4),
        "elapsed_seconds": round(elapsed_sec, 2),
        "docs_by_split": dict(docs_by_split),
        "pages_by_split": dict(pages_by_split),
        "docs_by_tier": dict(docs_by_tier),
        "pages_by_tier": dict(pages_by_tier),
        "class_counts": {str(k): int(class_counts.get(k, 0)) for k in sorted(CLASS_NAMES.keys())},
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "break_type_counts": dict(break_counts),
        "font_counts": dict(font_counts),
    }
    (output_dir / "dataset_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return stats


def run_generation(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "demo":
        jobs = build_demo_jobs(str(output_dir), seed=args.seed)
    else:
        jobs = build_full_jobs(
            str(output_dir),
            num_docs=args.num_docs,
            seed=args.seed,
            clean_ratio=args.clean_ratio,
            moderate_ratio=args.moderate_ratio,
            hard_ratio=args.hard_ratio,
            vis_sample=args.vis_sample,
        )

    completed_records: List[Dict[str, Any]] = []
    pending_jobs: List[DocJob] = []

    if args.resume:
        for job in jobs:
            existing = _is_doc_completed(output_dir, job.doc_id)
            if existing is not None:
                completed_records.append(existing)
            else:
                pending_jobs.append(job)
    else:
        pending_jobs = list(jobs)

    print(
        f"[*] Mode: {args.mode} | Total docs: {len(jobs)} | Resumed: {len(completed_records)} "
        f"| To generate: {len(pending_jobs)} | Workers: {args.workers}"
    )

    t0 = time.time()
    failures: List[str] = []

    if pending_jobs:
        workers = max(1, min(args.workers, len(pending_jobs)))
        if workers == 1:
            for job in tqdm(pending_jobs, desc="Generating flowcharts", unit="doc"):
                ok, rec, err = _execute_doc_job(job)
                if ok and rec is not None:
                    completed_records.append(rec)
                else:
                    failures.append(err)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_execute_doc_job, job): job for job in pending_jobs}
                for fut in tqdm(concurrent.futures.as_completed(futs), total=len(futs), desc="Generating flowcharts", unit="doc"):
                    try:
                        ok, rec, err = fut.result()
                    except Exception as exc:
                        ok, rec, err = False, None, str(exc)
                    if ok and rec is not None:
                        completed_records.append(rec)
                    else:
                        failures.append(err)

    elapsed = time.time() - t0
    completed_records.sort(key=lambda r: r["doc_id"])

    write_dataset_yaml(output_dir)
    stats = compute_and_save_stats(output_dir, completed_records, len(jobs), elapsed)

    if args.mode == "demo":
        html_path = build_demo_preview_html(output_dir, completed_records, stats=stats)
        print(f"[+] Demo preview gallery saved to: {html_path}")

    print(
        f"[OK] Finished in {elapsed:.1f}s | Success: {len(completed_records)}/{len(jobs)} docs "
        f"({stats['total_pages']} pages) | Failures: {len(failures)}"
    )
    if failures:
        for err in failures[:10]:
            print(f"  [!] {err}")

    if args.validate:
        print("[*] Running automated dataset validator...")
        verify_tex = (args.mode == "demo") or (args.max_tex_validate > 0)
        ok, rep = validate_dataset(
            output_dir,
            verify_tex=verify_tex,
            max_tex_checks=0 if args.mode == "demo" else args.max_tex_validate,
        )
        print(
            f"[{'PASS' if ok else 'FAIL'}] Validator: docs={rep['num_docs']}, pages={rep['num_pages']}, "
            f"objects={rep['num_label_objects']}, tex={rep['tex_passed']}/{rep['tex_checked']}, "
            f"errors={rep['num_errors']}, warnings={rep['num_warnings']}"
        )
        if not ok:
            for e in rep["errors"][:15]:
                print(f"  [ERR] {e}")
            return 1

    return 0 if not failures else 1


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dataset_gen",
        description="Synthetic GOST 19.701-90 Flowchart Dataset Generator (YOLO11-Pose + TikZ + Augraphy + Albumentations)",
    )
    parser.add_argument("--mode", choices=["demo", "full"], default="demo", help="Generation mode: 'demo' (20 curated docs) or 'full'")
    parser.add_argument("--num-docs", type=int, default=3000, help="Number of documents in full mode (default: 3000 ~= 4000+ pages)")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 4, 8), help="Number of parallel worker processes")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed")
    parser.add_argument("--output-dir", type=str, default=None, help="Output dataset directory")
    parser.add_argument("--clean-ratio", type=float, default=0.25, help="Target clean tier ratio (default: 0.25)")
    parser.add_argument("--moderate-ratio", type=float, default=0.50, help="Target moderate tier ratio (default: 0.50)")
    parser.add_argument("--hard-ratio", type=float, default=0.25, help="Target hard tier ratio (default: 0.25)")
    parser.add_argument("--resume", dest="resume", action="store_true", default=True, help="Resume from existing completed documents (default: on)")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Regenerate all documents from scratch")
    parser.add_argument("--vis-sample", type=int, default=0, help="Number of debug_vis images to save in full mode")
    parser.add_argument("--validate", dest="validate", action="store_true", default=True, help="Run validator after generation (default: on)")
    parser.add_argument("--no-validate", dest="validate", action="store_false", help="Skip automatic validation")
    parser.add_argument("--max-tex-validate", type=int, default=20, help="Max .tex files to recompile during full-mode validation")
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = "demo_dataset" if args.mode == "demo" else "full_dataset"
    sys.exit(run_generation(args))


if __name__ == "__main__":
    main()
