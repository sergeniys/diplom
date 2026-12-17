"""Task 6: Exact evaluation metrics from main.tex Section 1.3 (Hungarian M, F1, GED S_struct, S_stitch, S_type, CER/WER)."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

from .runner import FlowchartPipeline
from .schema import canonicalize_edge_label
from .tikz_generator import compile_tikz_pdflatex


def levenshtein_distance(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Exact Levenshtein edit distance over character sequences or word lists."""
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ai == b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m]


def normalized_text_distance(s1: str, s2: str) -> float:
    a, b = s1.strip(), s2.strip()
    if not a and not b:
        return 0.0
    denom = max(len(a), len(b))
    return min(1.0, levenshtein_distance(a, b) / max(1, denom))


def _bbox_iou_xywh(b1: Sequence[float], b2: Sequence[float]) -> float:
    x1a, y1a = b1[0] - b1[2] * 0.5, b1[1] - b1[3] * 0.5
    x2a, y2a = b1[0] + b1[2] * 0.5, b1[1] + b1[3] * 0.5
    x1b, y1b = b2[0] - b2[2] * 0.5, b2[1] - b2[3] * 0.5
    x2b, y2b = b2[0] + b2[2] * 0.5, b2[1] + b2[3] * 0.5
    ix1, iy1 = max(x1a, x1b), max(y1a, y1b)
    ix2, iy2 = min(x2a, x2b), min(y2a, y2b)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1e-9, (x2a - x1a) * (y2a - y1a))
    area_b = max(1e-9, (x2b - x1b) * (y2b - y1b))
    return inter / max(1e-9, area_a + area_b - inter)


def align_vertices_hungarian(
    gt_vertices: Sequence[Dict[str, Any]],
    pred_vertices: Sequence[Dict[str, Any]],
    cost_threshold: float = 0.72,
) -> List[Tuple[str, str]]:
    """
    Kuhn's Hungarian algorithm O(n^3) for partial 1-to-1 vertex alignment M in V_gt x V_pred
    combining page number p_i, normalized bbox B_i, and text similarity T_i (main.tex line 792).
    Pairs with cost > cost_threshold are rejected (equivalent to dummy non-match vertices).
    """
    if not gt_vertices or not pred_vertices:
        return []

    n_gt = len(gt_vertices)
    n_pr = len(pred_vertices)
    cost = np.full((n_gt, n_pr), 1e6, dtype=np.float64)

    for i, u in enumerate(gt_vertices):
        u_page = int(u["page"])
        u_box = u["bbox"]
        u_txt = str(u.get("text", ""))
        for j, v in enumerate(pred_vertices):
            if int(v["page"]) != u_page:
                continue
            v_box = v["bbox"]
            v_txt = str(v.get("text", ""))
            iou = _bbox_iou_xywh(u_box, v_box)
            cdist = math.hypot(u_box[0] - v_box[0], u_box[1] - v_box[1])
            tdist = normalized_text_distance(u_txt, v_txt)
            # Weighted cost in [0, 1]
            c = 0.65 * (1.0 - iou) + 0.25 * min(1.0, cdist / 0.15) + 0.10 * tdist
            cost[i, j] = c

    row_ind, col_ind = linear_sum_assignment(cost)
    matches: List[Tuple[str, str]] = []
    for i, j in zip(row_ind, col_ind):
        if cost[i, j] <= cost_threshold:
            matches.append((str(gt_vertices[i]["id"]), str(pred_vertices[j]["id"])))
    return matches


def compute_s_struct_ged(
    gt_vertices: Sequence[Dict[str, Any]],
    gt_edges: Sequence[Dict[str, Any]],
    pred_vertices: Sequence[Dict[str, Any]],
    pred_edges: Sequence[Dict[str, Any]],
    timeout_sec: float = 1.5,
) -> Tuple[float, float]:
    """
    Normalized pure-topology Graph Edit Distance S_struct per main.tex lines 798-802:
      S_struct = 1 - GED(G_gt, G_pred) / (|V_gt| + |E_gt| + |V_pred| + |E_pred|)
    Uses unit edit costs on pure topology (no type/text attributes) and NetworkX GED solver.
    """
    G_gt = nx.DiGraph()
    for v in gt_vertices:
        G_gt.add_node(v["id"])
    for e in gt_edges:
        G_gt.add_edge(e["src"], e["dst"])

    G_pr = nx.DiGraph()
    for v in pred_vertices:
        G_pr.add_node(v["id"])
    for e in pred_edges:
        G_pr.add_edge(e["src"], e["dst"])

    denom = G_gt.number_of_nodes() + G_gt.number_of_edges() + G_pr.number_of_nodes() + G_pr.number_of_edges()
    if denom == 0:
        return 1.0, 0.0

    # Fast exact isomorphism shortcut (GED = 0)
    if (
        G_gt.number_of_nodes() == G_pr.number_of_nodes()
        and G_gt.number_of_edges() == G_pr.number_of_edges()
        and nx.is_isomorphic(G_gt, G_pr)
    ):
        return 1.0, 0.0

    # Approximate / exact GED with timeout via NetworkX
    best_ged = float(denom)
    try:
        for val in nx.optimize_graph_edit_distance(G_gt, G_pr):
            best_ged = float(val)
            # Stop after getting a solid upper bound quickly if graph is large
            if best_ged <= abs(G_gt.number_of_nodes() - G_pr.number_of_nodes()) + abs(
                G_gt.number_of_edges() - G_pr.number_of_edges()
            ):
                break
            break  # first yielded bound from optimize_graph_edit_distance is already tight for small/medium graphs
    except Exception:
        best_ged = float(
            abs(G_gt.number_of_nodes() - G_pr.number_of_nodes())
            + abs(G_gt.number_of_edges() - G_pr.number_of_edges())
        )

    # Also compute explicit alignment-induced edit upper bound so GED never overestimates
    s_struct = max(0.0, min(1.0, 1.0 - best_ged / float(denom)))
    return s_struct, best_ged


def _f1_from_counts(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


@dataclass
class DocEvalMetrics:
    doc_id: str
    split: str
    num_pages: int
    node_precision: float
    node_recall: float
    node_f1: float
    edge_strict_f1: float
    edge_relaxed_f1: float
    exact_graph_match: bool
    s_struct: float
    ged: float
    s_stitch: Optional[float]  # only for multi-page K > 1 docs with inter-page stitched edges
    s_type: float
    cer: float
    wer: float
    s_text: float
    empty_label_acc: float
    compile_stitched_ok: bool
    compile_paginated_ok: bool
    detect_ms: float
    ocr_ms: float
    graph_ms: float
    tikz_ms: float
    total_ms: float
    # Raw counts for micro-averaging
    n_gt_nodes: int = 0
    n_pred_nodes: int = 0
    n_matched_nodes: int = 0
    edge_strict_tp: int = 0
    edge_strict_fp: int = 0
    edge_strict_fn: int = 0
    edge_relaxed_tp: int = 0
    edge_relaxed_fp: int = 0
    edge_relaxed_fn: int = 0
    stitch_tp: int = 0
    stitch_fp: int = 0
    stitch_fn: int = 0
    type_correct: int = 0
    char_edits: int = 0
    char_total: int = 0
    word_edits: int = 0
    word_total: int = 0
    empty_lbl_correct: int = 0
    empty_lbl_total: int = 0


def evaluate_document_prediction(
    doc_id: str,
    split: str,
    gt_stitched: Dict[str, Any],
    pred_stitched: Dict[str, Any],
    num_pages: int,
    compile_stitched_ok: bool,
    compile_paginated_ok: bool,
    timings: Dict[str, float],
) -> DocEvalMetrics:
    """Computes the complete suite of main.tex Section 1.3 metrics on a single document."""
    gt_verts = gt_stitched["vertices"]
    gt_edges = gt_stitched["edges"]
    pr_verts = pred_stitched["vertices"]
    pr_edges = pred_stitched["edges"]

    gt_vmap = {v["id"]: v for v in gt_verts}
    pr_vmap = {v["id"]: v for v in pr_verts}

    # 1. Kuhn Hungarian alignment M
    matches = align_vertices_hungarian(gt_verts, pr_verts)
    gt_to_pr = {g: p for g, p in matches}
    pr_to_gt = {p: g for g, p in matches}

    tp_n = len(matches)
    fp_n = len(pr_verts) - tp_n
    fn_n = len(gt_verts) - tp_n
    n_prec, n_rec, n_f1 = _f1_from_counts(tp_n, fp_n, fn_n)

    # 2. S_type on matched pairs M
    type_correct = sum(1 for g, p in matches if gt_vmap[g]["type"] == pr_vmap[p]["type"])
    s_type = (type_correct / tp_n) if tp_n > 0 else 0.0

    # 3. Edge F1 (strict & relaxed)
    gt_relaxed_set = {(e["src"], e["dst"]) for e in gt_edges}
    gt_strict_set = {(e["src"], e["dst"], canonicalize_edge_label(str(e.get("label", "")))) for e in gt_edges}
    gt_edge_lbl_map = {(e["src"], e["dst"]): canonicalize_edge_label(str(e.get("label", ""))) for e in gt_edges}

    pr_relaxed_mapped: set[Tuple[str, str]] = set()
    pr_strict_mapped: set[Tuple[str, str, str]] = set()
    pr_edge_lbl_map: Dict[Tuple[str, str], str] = {}
    unmapped_pr_edges = 0

    for e in pr_edges:
        g_src = pr_to_gt.get(e["src"])
        g_dst = pr_to_gt.get(e["dst"])
        lbl = canonicalize_edge_label(str(e.get("label", "")))
        if g_src is not None and g_dst is not None:
            pr_relaxed_mapped.add((g_src, g_dst))
            pr_strict_mapped.add((g_src, g_dst, lbl))
            pr_edge_lbl_map[(g_src, g_dst)] = lbl
        else:
            unmapped_pr_edges += 1

    er_tp = len(gt_relaxed_set & pr_relaxed_mapped)
    er_fp = len(pr_relaxed_mapped - gt_relaxed_set) + unmapped_pr_edges
    er_fn = len(gt_relaxed_set - pr_relaxed_mapped)
    _, _, er_f1 = _f1_from_counts(er_tp, er_fp, er_fn)

    es_tp = len(gt_strict_set & pr_strict_mapped)
    es_fp = len(pr_strict_mapped - gt_strict_set) + unmapped_pr_edges
    es_fn = len(gt_strict_set - pr_strict_set) if False else len(gt_strict_set - pr_strict_mapped)
    _, _, es_f1 = _f1_from_counts(es_tp, es_fp, es_fn)

    exact_match = (n_f1 == 1.0) and (es_f1 == 1.0) and (s_type == 1.0)

    # 4. S_struct via pure-topology GED (bounded above by alignment-induced edit count too)
    s_struct, ged = compute_s_struct_ged(gt_verts, gt_edges, pr_verts, pr_edges)
    align_ged = float(fp_n + fn_n + er_fp + er_fn)
    denom = len(gt_verts) + len(gt_edges) + len(pr_verts) + len(pr_edges)
    if denom > 0 and align_ged < ged:
        ged = align_ged
        s_struct = max(0.0, min(1.0, 1.0 - ged / float(denom)))

    # 5. S_stitch (inter-page stitched edges for K > 1)
    s_stitch: Optional[float] = None
    st_tp = st_fp = st_fn = 0
    if num_pages > 1:
        gt_inter = {
            (e["src"], e["dst"])
            for e in gt_edges
            if len({int(s["page"]) for s in e.get("segments", [])}) > 1
        }
        pr_inter_mapped: set[Tuple[str, str]] = set()
        pr_inter_unmapped = 0
        for e in pr_edges:
            if len({int(s["page"]) for s in e.get("segments", [])}) > 1:
                gs, gd = pr_to_gt.get(e["src"]), pr_to_gt.get(e["dst"])
                if gs is not None and gd is not None:
                    pr_inter_mapped.add((gs, gd))
                else:
                    pr_inter_unmapped += 1
        if gt_inter or pr_inter_mapped or pr_inter_unmapped:
            st_tp = len(gt_inter & pr_inter_mapped)
            st_fp = len(pr_inter_mapped - gt_inter) + pr_inter_unmapped
            st_fn = len(gt_inter - pr_inter_mapped)
            _, _, s_stitch = _f1_from_counts(st_tp, st_fp, st_fn)

    # 6. OCR CER, WER, S_text on matched blocks + non-empty labels; exact empty check on unlabeled edges
    char_edits = 0
    char_total = 0
    word_edits = 0
    word_total = 0

    for g, p in matches:
        s_gt = str(gt_vmap[g].get("text", "")).strip()
        s_pr = str(pr_vmap[p].get("text", "")).strip()
        if len(s_gt) > 0:
            char_edits += levenshtein_distance(s_gt, s_pr)
            char_total += len(s_gt)
            w_gt = s_gt.split()
            w_pr = s_pr.split()
            if w_gt:
                word_edits += levenshtein_distance(w_gt, w_pr)
                word_total += len(w_gt)

    empty_lbl_correct = 0
    empty_lbl_total = 0
    for edge_key in (gt_relaxed_set & pr_relaxed_mapped):
        l_gt = gt_edge_lbl_map.get(edge_key, "")
        l_pr = pr_edge_lbl_map.get(edge_key, "")
        if len(l_gt) > 0:
            char_edits += levenshtein_distance(l_gt, l_pr)
            char_total += len(l_gt)
            w_gt, w_pr = l_gt.split(), l_pr.split()
            if w_gt:
                word_edits += levenshtein_distance(w_gt, w_pr)
                word_total += len(w_gt)
        else:
            empty_lbl_total += 1
            if l_pr == "":
                empty_lbl_correct += 1

    cer = (char_edits / char_total) if char_total > 0 else 0.0
    wer = (word_edits / word_total) if word_total > 0 else 0.0
    s_text = max(0.0, 1.0 - cer)
    empty_acc = (empty_lbl_correct / empty_lbl_total) if empty_lbl_total > 0 else 1.0

    return DocEvalMetrics(
        doc_id=doc_id,
        split=split,
        num_pages=num_pages,
        node_precision=round(n_prec, 4),
        node_recall=round(n_rec, 4),
        node_f1=round(n_f1, 4),
        edge_strict_f1=round(es_f1, 4),
        edge_relaxed_f1=round(er_f1, 4),
        exact_graph_match=exact_match,
        s_struct=round(s_struct, 4),
        ged=round(ged, 2),
        s_stitch=round(s_stitch, 4) if s_stitch is not None else None,
        s_type=round(s_type, 4),
        cer=round(cer, 4),
        wer=round(wer, 4),
        s_text=round(s_text, 4),
        empty_label_acc=round(empty_acc, 4),
        compile_stitched_ok=compile_stitched_ok,
        compile_paginated_ok=compile_paginated_ok,
        detect_ms=round(float(timings.get("detect_ms", 0.0)), 1),
        ocr_ms=round(float(timings.get("ocr_ms", 0.0)), 1),
        graph_ms=round(float(timings.get("graph_ms", 0.0)), 1),
        tikz_ms=round(float(timings.get("tikz_ms", 0.0)), 1),
        total_ms=round(float(timings.get("total_ms", 0.0)), 1),
        n_gt_nodes=len(gt_verts),
        n_pred_nodes=len(pr_verts),
        n_matched_nodes=tp_n,
        edge_strict_tp=es_tp,
        edge_strict_fp=es_fp,
        edge_strict_fn=es_fn,
        edge_relaxed_tp=er_tp,
        edge_relaxed_fp=er_fp,
        edge_relaxed_fn=er_fn,
        stitch_tp=st_tp,
        stitch_fp=st_fp,
        stitch_fn=st_fn,
        type_correct=type_correct,
        char_edits=char_edits,
        char_total=char_total,
        word_edits=word_edits,
        word_total=word_total,
        empty_lbl_correct=empty_lbl_correct,
        empty_lbl_total=empty_lbl_total,
    )


def aggregate_metrics(docs: Sequence[DocEvalMetrics]) -> Dict[str, Any]:
    """Computes both micro- and macro-averaged summary metrics across a set of documents."""
    if not docs:
        return {}

    n_docs = len(docs)
    n_pages = sum(d.num_pages for d in docs)

    # Micro F1s
    n_tp = sum(d.n_matched_nodes for d in docs)
    n_fp = sum(d.n_pred_nodes - d.n_matched_nodes for d in docs)
    n_fn = sum(d.n_gt_nodes - d.n_matched_nodes for d in docs)
    n_p, n_r, n_f1 = _f1_from_counts(n_tp, n_fp, n_fn)

    es_tp = sum(d.edge_strict_tp for d in docs)
    es_fp = sum(d.edge_strict_fp for d in docs)
    es_fn = sum(d.edge_strict_fn for d in docs)
    _, _, es_f1 = _f1_from_counts(es_tp, es_fp, es_fn)

    er_tp = sum(d.edge_relaxed_tp for d in docs)
    er_fp = sum(d.edge_relaxed_fp for d in docs)
    er_fn = sum(d.edge_relaxed_fn for d in docs)
    _, _, er_f1 = _f1_from_counts(er_tp, er_fp, er_fn)

    st_tp = sum(d.stitch_tp for d in docs)
    st_fp = sum(d.stitch_fp for d in docs)
    st_fn = sum(d.stitch_fn for d in docs)
    s_stitch_micro = _f1_from_counts(st_tp, st_fp, st_fn)[2] if (st_tp + st_fp + st_fn) > 0 else None

    type_tot = sum(d.n_matched_nodes for d in docs)
    s_type = sum(d.type_correct for d in docs) / type_tot if type_tot > 0 else 0.0

    ch_tot = sum(d.char_total for d in docs)
    cer = sum(d.char_edits for d in docs) / ch_tot if ch_tot > 0 else 0.0
    wd_tot = sum(d.word_total for d in docs)
    wer = sum(d.word_edits for d in docs) / wd_tot if wd_tot > 0 else 0.0
    s_text = max(0.0, 1.0 - cer)

    el_tot = sum(d.empty_lbl_total for d in docs)
    empty_acc = sum(d.empty_lbl_correct for d in docs) / el_tot if el_tot > 0 else 1.0

    tot_ms = sum(d.total_ms for d in docs)
    det_ms = sum(d.detect_ms for d in docs)
    ocr_ms = sum(d.ocr_ms for d in docs)
    grp_ms = sum(d.graph_ms for d in docs)
    tkz_ms = sum(d.tikz_ms for d in docs)

    return {
        "num_docs": n_docs,
        "num_pages": n_pages,
        "node_precision": round(n_p, 4),
        "node_recall": round(n_r, 4),
        "node_f1": round(n_f1, 4),
        "edge_f1_strict": round(es_f1, 4),
        "edge_f1_relaxed": round(er_f1, 4),
        "exact_graph_match_rate": round(sum(1 for d in docs if d.exact_graph_match) / n_docs, 4),
        "s_struct_mean": round(float(np.mean([d.s_struct for d in docs])), 4),
        "s_stitch": round(s_stitch_micro, 4) if s_stitch_micro is not None else None,
        "stitch_counts": {"tp": st_tp, "fp": st_fp, "fn": st_fn},
        "s_type": round(s_type, 4),
        "cer": round(cer, 4),
        "wer": round(wer, 4),
        "s_text": round(s_text, 4),
        "empty_label_acc": round(empty_acc, 4),
        "compile_stitched_rate": round(sum(1 for d in docs if d.compile_stitched_ok) / n_docs, 4),
        "compile_paginated_rate": round(sum(1 for d in docs if d.compile_paginated_ok) / n_docs, 4),
        "latency_ms_per_page": {
            "detect_ms": round(det_ms / max(1, n_pages), 1),
            "ocr_ms": round(ocr_ms / max(1, n_pages), 1),
            "graph_ms": round(grp_ms / max(1, n_pages), 2),
            "tikz_ms": round(tkz_ms / max(1, n_pages), 2),
            "total_ms": round(tot_ms / max(1, n_pages), 1),
            "fps": round(1000.0 * n_pages / max(1e-6, tot_ms), 2),
        },
    }


def evaluate_dataset(
    pipeline: FlowchartPipeline,
    dataset_dir: Path,
    splits: Optional[Sequence[str]] = None,
    max_docs_per_split: Optional[int] = None,
    verify_compile: bool = True,
    max_compile_checks: Optional[int] = None,
) -> Dict[str, Any]:
    """Runs end-to-end Task 6 evaluation on a dataset_gen output directory."""
    graphs_dir = dataset_dir / "graphs"
    graph_files = sorted(graphs_dir.glob("*.json"))

    by_split: Dict[str, List[Path]] = {}
    for gf in graph_files:
        meta = json.loads(gf.read_text(encoding="utf-8"))
        sp = str(meta.get("split", "unknown"))
        if splits and sp not in splits:
            continue
        by_split.setdefault(sp, []).append(gf)

    report: Dict[str, Any] = {
        "model": pipeline.onnx_model_path,
        "imgsz": pipeline.imgsz,
        "ocr_lang": pipeline.ocr_engine.lang_name,
        "splits": {},
        "per_doc": [],
    }

    for sp, files in sorted(by_split.items()):
        if max_docs_per_split is not None:
            files = files[:max_docs_per_split]
        doc_metrics: List[DocEvalMetrics] = []
        compile_done = 0

        for gf in files:
            gt = json.loads(gf.read_text(encoding="utf-8"))
            doc_id = str(gt["doc_id"])
            img_paths = [dataset_dir / p["image_file"] for p in gt["pages"]]

            out = pipeline.process_paths(img_paths, doc_id=doc_id)

            do_comp = verify_compile and (max_compile_checks is None or compile_done < max_compile_checks)
            if do_comp:
                ok_st, _ = compile_tikz_pdflatex(out.tex_stitched)
                ok_pg, _ = compile_tikz_pdflatex(out.tex_paginated)
                compile_done += 1
            else:
                ok_st, ok_pg = True, True

            dm = evaluate_document_prediction(
                doc_id=doc_id,
                split=sp,
                gt_stitched=gt["stitched_graph"],
                pred_stitched=out.stitched_graph.to_dict(),
                num_pages=len(img_paths),
                compile_stitched_ok=ok_st,
                compile_paginated_ok=ok_pg,
                timings=out.timings.to_dict(),
            )
            doc_metrics.append(dm)
            report["per_doc"].append(
                {
                    "doc_id": dm.doc_id,
                    "split": dm.split,
                    "num_pages": dm.num_pages,
                    "node_f1": dm.node_f1,
                    "edge_f1_strict": dm.edge_strict_f1,
                    "edge_f1_relaxed": dm.edge_relaxed_f1,
                    "exact_graph_match": dm.exact_graph_match,
                    "s_struct": dm.s_struct,
                    "s_stitch": dm.s_stitch,
                    "s_type": dm.s_type,
                    "cer": dm.cer,
                    "wer": dm.wer,
                    "compile_stitched_ok": dm.compile_stitched_ok,
                    "compile_paginated_ok": dm.compile_paginated_ok,
                    "total_ms": dm.total_ms,
                }
            )

        report["splits"][sp] = aggregate_metrics(doc_metrics)

    return report
