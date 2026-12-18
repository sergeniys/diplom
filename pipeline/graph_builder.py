"""Task 4: Deterministic NetworkX graph assembly, T-merge resolution, edge-label binding, and connector stitching."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

from detector.oks_nms import (
    ARROW_CLASS_ID,
    DASHED_LINK_CLASS_ID,
    KEYPOINT_CLASS_IDS,
    Detection,
    _bbox_iou_matrix,
    compute_arrow_oks,
)

from .ocr_engine import OCRResult
from .schema import (
    GOST_NODE_CLASSES,
    ConnectorPairRecord,
    EdgeRecord,
    EdgeSegment,
    PageGraph,
    StitchedGraph,
    VertexRecord,
    canonicalize_connector_id,
    canonicalize_edge_label,
)


def refine_arrow_detections_hybrid_nms(
    detections: Sequence[Detection],
    oks_thr: float = 0.55,
    max_endpoint_dup_px: float = 22.0,
    high_iou_dup_thr: float = 0.88,
    high_iou_oks_thr: float = 0.35,
) -> List[Detection]:
    """
    Hybrid OKS-NMS for arrows:
    - Preserves distinct parallel nested-loop arrows whose bounding boxes overlap heavily (IoU > 0.90)
      because their (tail, head) keypoints are far apart (OKS ~ 0).
    - Suppresses shifted duplicate predictions of the SAME arrow via OKS, endpoint proximity,
      or joint (high IoU + moderate OKS).
    """
    non_links = [d for d in detections if d.class_id not in KEYPOINT_CLASS_IDS]
    out: List[Detection] = list(non_links)
    for link_cid in KEYPOINT_CLASS_IDS:
        arrows = [d for d in detections if d.class_id == link_cid and d.tail is not None and d.head is not None]
        if len(arrows) <= 1:
            out.extend(arrows)
            continue
        arrows.sort(key=lambda d: d.conf, reverse=True)
        boxes = np.array([d.bbox_xyxy for d in arrows], dtype=np.float32)
        kpts = np.array([[d.tail, d.head] for d in arrows], dtype=np.float32)

        order = np.arange(len(arrows))
        keep_idx: List[int] = []
        while order.size > 0:
            i = int(order[0])
            keep_idx.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            oks = compute_arrow_oks(kpts[i], boxes[i], kpts[rest], boxes[rest])
            ious = _bbox_iou_matrix(boxes[i], boxes[rest])
            d_tail = np.linalg.norm(kpts[rest, 0, :] - kpts[i, 0, :], axis=1)
            d_head = np.linalg.norm(kpts[rest, 1, :] - kpts[i, 1, :], axis=1)
            is_dup = (
                (oks > oks_thr)
                | ((d_tail < max_endpoint_dup_px) & (d_head < max_endpoint_dup_px))
                | ((ious > high_iou_dup_thr) & (oks > high_iou_oks_thr))
            )
            order = rest[~is_dup]
        out.extend(arrows[i] for i in keep_idx)

    return out


def _point_to_segment_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    len2 = dx * dx + dy * dy
    if len2 < 1e-9:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / len2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _point_in_polygon(px: float, py: float, poly: Sequence[Tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _node_polygon(class_name: str, bbox_xyxy: Tuple[float, float, float, float]) -> List[Tuple[float, float]]:
    x1, y1, x2, y2 = bbox_xyxy
    xc, yc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    if class_name == "decision":
        return [(xc, y1), (x2, yc), (xc, y2), (x1, yc)]
    if class_name == "data":
        skew = min(0.28 * h, 0.35 * w)
        return [(x1 + skew, y1), (x2, y1), (x2 - skew, y2), (x1, y2)]
    if class_name == "preparation":
        tip = min(0.28 * h, 0.35 * w)
        return [(x1 + tip, y1), (x2 - tip, y1), (x2, yc), (x2 - tip, y2), (x1 + tip, y2), (x1, yc)]
    if class_name == "loop_start":
        c = min(0.14 * w, 0.36 * h)
        return [(x1 + c, y1), (x2 - c, y1), (x2, y1 + c), (x2, y2), (x1, y2), (x1, y1 + c)]
    if class_name == "loop_end":
        c = min(0.14 * w, 0.36 * h)
        return [(x1, y1), (x2, y1), (x2, y2 - c), (x2 - c, y2), (x1 + c, y2), (x1, y2 - c)]
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def point_to_node_distance(
    px: float,
    py: float,
    class_name: str,
    bbox_xyxy: Tuple[float, float, float, float],
) -> float:
    """Exact Euclidean distance from (px, py) to a GOST node's geometric contour (0 if inside)."""
    x1, y1, x2, y2 = bbox_xyxy
    if class_name == "connector":
        xc, yc = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        r = 0.5 * min(x2 - x1, y2 - y1)
        return max(0.0, math.hypot(px - xc, py - yc) - r)
    poly = _node_polygon(class_name, bbox_xyxy)
    if _point_in_polygon(px, py, poly):
        return 0.0
    best = float("inf")
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        d = _point_to_segment_dist(px, py, ax, ay, bx, by)
        if d < best:
            best = d
    return best


def _arrow_entry_stems(arrow: Detection) -> List[Tuple[float, float, float, float]]:
    """
    Approximates the orthogonal stem segments of an arrow (used to detect T-junction merges
    where a loop-back or else-branch head terminates onto another arrow's vertical entry stem).
    """
    assert arrow.tail is not None and arrow.head is not None
    tx, ty = arrow.tail
    hx, hy = arrow.head
    x1, y1, x2, y2 = arrow.bbox_xyxy
    stems: List[Tuple[float, float, float, float]] = []
    # 1. Direct tail -> head segment (accurate for straight vertical/horizontal arrows)
    if abs(tx - hx) < 35.0 or abs(ty - hy) < 35.0:
        stems.append((tx, ty, hx, hy))
    else:
        # 2. Orthogonal L/Z final vertical stem entering head from top of bbox (or tail.y)
        stem_top_y = max(y1, min(ty, hy) if hy > ty else y1)
        stems.append((hx, stem_top_y, hx, hy))
        # Also include horizontal segment feeding into that vertical stem
        stems.append((tx, stem_top_y, hx, stem_top_y))
    return stems


@dataclass
class _ResolvedArrow:
    det: Detection
    src_id: Optional[str] = None
    dst_id: Optional[str] = None
    src_dist: float = float("inf")
    dst_dist: float = float("inf")
    is_t_merge: bool = False
    label: str = ""


def build_page_graph(
    page_num: int,
    img_width: int,
    img_height: int,
    detections: Sequence[Detection],
    ocr_results: Dict[int, OCRResult],
    det_index_map: Dict[int, int],
    id_prefix: Optional[str] = None,
) -> PageGraph:
    """
    Builds a single page's deterministic local graph from filtered YOLO11-Pose detections + OCR.
    det_index_map maps object id(det) -> OCR req_id.
    """
    prefix = id_prefix or f"p{page_num}_v"
    refined = refine_arrow_detections_hybrid_nms(detections)

    node_dets = [d for d in refined if d.class_name in GOST_NODE_CLASSES]
    arrow_dets = [d for d in refined if d.class_id in KEYPOINT_CLASS_IDS and d.tail is not None and d.head is not None]
    label_dets = [d for d in refined if d.class_name == "edge_label"]

    # Deterministic reading order for vertices (top-to-bottom, left-to-right)
    node_dets.sort(key=lambda d: (round((d.bbox_xyxy[1] + d.bbox_xyxy[3]) * 0.5 / 25.0), d.bbox_xyxy[0]))

    vertices: List[VertexRecord] = []
    node_bboxes_px: Dict[str, Tuple[float, float, float, float]] = {}
    node_types: Dict[str, str] = {}

    for idx, d in enumerate(node_dets, start=1):
        vid = f"{prefix}{idx}"
        x1, y1, x2, y2 = d.bbox_xyxy
        xc = 0.5 * (x1 + x2) / max(1.0, float(img_width))
        yc = 0.5 * (y1 + y2) / max(1.0, float(img_height))
        bw = (x2 - x1) / max(1.0, float(img_width))
        bh = (y2 - y1) / max(1.0, float(img_height))

        req_id = det_index_map.get(id(d))
        text = ocr_results[req_id].text if (req_id is not None and req_id in ocr_results) else ""
        if d.class_name == "connector":
            text = canonicalize_connector_id(text)

        vertices.append(
            VertexRecord(
                id=vid,
                type=d.class_name,
                bbox=(xc, yc, bw, bh),
                text=text,
                page=page_num,
                conf=float(d.conf),
            )
        )
        node_bboxes_px[vid] = d.bbox_xyxy
        node_types[vid] = d.class_name

    if not vertices or not arrow_dets:
        return PageGraph(page=page_num, width=img_width, height=img_height, vertices=vertices, edges=[])

    diag = math.hypot(img_width, img_height)
    max_snap_px = max(24.0, 0.055 * diag)
    direct_head_thr = max(4.0, min(16.0, 0.008 * diag))
    t_merge_stem_thr = max(8.0, min(22.0, 0.012 * diag))

    resolved: List[_ResolvedArrow] = [_ResolvedArrow(det=a) for a in arrow_dets]

    # Step 1: Attach every link's TAIL to its source GOST block
    for ra in resolved:
        tx, ty = ra.det.tail  # type: ignore[misc]
        is_dashed = ra.det.class_id == DASHED_LINK_CLASS_ID
        best_vid: Optional[str] = None
        best_score = float("inf")
        best_raw_d = float("inf")
        for v in vertices:
            # Flow arrows never start from a comment bracket; dashed_links can connect blocks <-> comments
            if not is_dashed and v.type == "comment":
                continue
            x1, y1, x2, y2 = node_bboxes_px[v.id]
            d_raw = point_to_node_distance(tx, ty, v.type, (x1, y1, x2, y2))
            # Mild GOST p.4.2.4 tie-breaker: flow rarely leaves from the top edge of a block
            penalty = 0.0
            if not is_dashed and ty < y1 - 3.0 and v.type not in ("connector", "parallel"):
                penalty = 10.0
            score = d_raw + penalty
            if score < best_score:
                best_score = score
                best_raw_d = d_raw
                best_vid = v.id
        if best_vid is not None and best_raw_d <= max_snap_px:
            ra.src_id = best_vid
            ra.src_dist = best_raw_d

    # Precompute which blocks already have an outgoing downward arrow leaving their bottom edge
    # (so a T-merge arrow landing near that bottom exit stem defers to Step 2b instead of snapping to south!).
    has_bottom_exit: set[str] = set()
    for ra in resolved:
        if ra.src_id is not None and ra.det.class_id == ARROW_CLASS_ID and ra.det.tail is not None:
            _, y1_s, _, y2_s = node_bboxes_px[ra.src_id]
            if ra.det.tail[1] >= y2_s - max(6.0, 0.005 * diag):
                has_bottom_exit.add(ra.src_id)

    # Step 2a: First pass — directly attach HEADs that clearly land on a target block contour
    for ra in resolved:
        hx, hy = ra.det.head  # type: ignore[misc]
        is_dashed = ra.det.class_id == DASHED_LINK_CLASS_ID
        best_vid: Optional[str] = None
        best_d = float("inf")
        for v in vertices:
            if v.id == ra.src_id:
                continue
            if not is_dashed and v.type == "comment":
                continue
            d_raw = point_to_node_distance(hx, hy, v.type, node_bboxes_px[v.id])
            if d_raw < best_d:
                best_d = d_raw
                best_vid = v.id
        if best_vid is not None and best_d <= direct_head_thr:
            _, _, _, vy2 = node_bboxes_px[best_vid]
            # Defer to Step 2b T-merge if head landed below a block's bottom edge that has a downward exit stem!
            if (
                not is_dashed
                and best_vid in has_bottom_exit
                and node_types.get(best_vid) not in ("connector", "parallel")
                and hy >= vy2 - 2.0
            ):
                continue
            ra.dst_id = best_vid
            ra.dst_dist = best_d

    # Step 2b: T-Junction Merge Resolution (main.tex line 698 & 916, both TD vertical & LR horizontal stems)
    for _ in range(4):
        changed = False
        for i, ra in enumerate(resolved):
            if ra.dst_id is not None or ra.det.class_id == DASHED_LINK_CLASS_ID:
                continue
            hx, hy = ra.det.head  # type: ignore[misc]
            best_trunk_dst: Optional[str] = None
            best_stem_d = float("inf")
            for j, trunk in enumerate(resolved):
                if i == j or trunk.det.class_id == DASHED_LINK_CLASS_ID or trunk.dst_id is None or trunk.dst_id == ra.src_id:
                    continue
                bx1, by1, bx2, by2 = trunk.det.bbox_xyxy
                pad = t_merge_stem_thr
                if not (bx1 - pad <= hx <= bx2 + pad and by1 - pad <= hy <= by2 + pad):
                    continue
                for sx1, sy1, sx2, sy2 in _arrow_entry_stems(trunk.det):
                    d_seg = _point_to_segment_dist(hx, hy, sx1, sy1, sx2, sy2)
                    if d_seg < best_stem_d:
                        best_stem_d = d_seg
                        best_trunk_dst = trunk.dst_id
            nearest_node_d = min(
                (
                    point_to_node_distance(hx, hy, v.type, node_bboxes_px[v.id])
                    for v in vertices if v.id != ra.src_id and v.type != "comment"
                ),
                default=float("inf"),
            )
            if best_trunk_dst is not None and best_stem_d <= t_merge_stem_thr and best_stem_d <= nearest_node_d + 6.0:
                ra.dst_id = best_trunk_dst
                ra.dst_dist = best_stem_d
                ra.is_t_merge = True
                changed = True
        if not changed:
            break

    # Step 2c: Fallback nearest-block snap for any remaining unresolved heads
    for ra in resolved:
        if ra.dst_id is not None:
            continue
        hx, hy = ra.det.head  # type: ignore[misc]
        is_dashed = ra.det.class_id == DASHED_LINK_CLASS_ID
        best_vid: Optional[str] = None
        best_score = float("inf")
        best_raw_d = float("inf")
        for v in vertices:
            if v.id == ra.src_id:
                continue
            if not is_dashed and v.type == "comment":
                continue
            x1, y1, x2, y2 = node_bboxes_px[v.id]
            d_raw = point_to_node_distance(hx, hy, v.type, (x1, y1, x2, y2))
            penalty = 12.0 if (not is_dashed and hy > y2 + 4.0 and v.type not in ("connector", "parallel")) else 0.0
            if d_raw + penalty < best_score:
                best_score = d_raw + penalty
                best_raw_d = d_raw
                best_vid = v.id
        if best_vid is not None and best_raw_d <= max_snap_px:
            ra.dst_id = best_vid
            ra.dst_dist = best_raw_d

    # Filter to valid resolved edges
    valid_arrows = [ra for ra in resolved if ra.src_id is not None and ra.dst_id is not None]

    # Step 3: Associate edge_label detections to outgoing flow arrows of decision/preparation blocks
    if label_dets and valid_arrows:
        lbl_texts: List[str] = []
        lbl_centers: List[Tuple[float, float]] = []
        for ld in label_dets:
            req_id = det_index_map.get(id(ld))
            raw_lbl = ocr_results[req_id].text if (req_id is not None and req_id in ocr_results) else ""
            lbl_texts.append(canonicalize_edge_label(raw_lbl))
            lbl_centers.append((0.5 * (ld.bbox_xyxy[0] + ld.bbox_xyxy[2]), 0.5 * (ld.bbox_xyxy[1] + ld.bbox_xyxy[3])))

        candidate_indices = [
            idx for idx, ra in enumerate(valid_arrows)
            if ra.det.class_id == ARROW_CLASS_ID and node_types.get(ra.src_id or "", "") in ("decision", "preparation")
        ]
        if not candidate_indices:
            candidate_indices = [idx for idx, ra in enumerate(valid_arrows) if ra.det.class_id == ARROW_CLASS_ID]

        if candidate_indices:
            n_lbl = len(label_dets)
            n_arr = len(candidate_indices)
            max_lbl_dist = max(165.0, 0.095 * diag)
            cost = np.full((n_lbl, n_arr), 1e6, dtype=np.float64)

            for li, (lx, ly) in enumerate(lbl_centers):
                for ci, ai in enumerate(candidate_indices):
                    ra = valid_arrows[ai]
                    tx, ty = ra.det.tail  # type: ignore[misc]
                    hx, hy = ra.det.head  # type: ignore[misc]
                    d_tail = math.hypot(lx - tx, ly - ty)
                    sx1, sy1, sx2, sy2 = node_bboxes_px[ra.src_id]  # type: ignore[index]
                    scx, scy = 0.5 * (sx1 + sx2), 0.5 * (sy1 + sy2)
                    vx, vy = tx - scx, ty - scy
                    vnorm = math.hypot(vx, vy)
                    if vnorm > 1e-3:
                        stub_len = 55.0
                        stub_x, stub_y = tx + (vx / vnorm) * stub_len, ty + (vy / vnorm) * stub_len
                        d_stub = _point_to_segment_dist(lx, ly, tx, ty, stub_x, stub_y)
                    else:
                        d_stub = d_tail
                    # Also check distance to vertical drop near head for switch-comb branches (п. 4.3.1.1(2))
                    bx1, by1, bx2, by2 = ra.det.bbox_xyxy
                    d_leg = _point_to_segment_dist(lx, ly, hx, max(by1, hy - 140.0), hx, hy)
                    d_eff = min(d_tail, d_stub, d_leg + 8.0)
                    if node_types.get(ra.src_id or "", "") != "decision":
                        d_eff += 35.0
                    if d_eff <= max_lbl_dist:
                        cost[li, ci] = d_eff

            row_ind, col_ind = linear_sum_assignment(cost)
            for li, ci in zip(row_ind, col_ind):
                if cost[li, ci] <= max_lbl_dist and lbl_texts[li]:
                    valid_arrows[candidate_indices[ci]].label = lbl_texts[li]

    # Step 4: Build EdgeRecords (preserving edge_kind: flow | dashed | comment_link)
    edges: List[EdgeRecord] = []
    seen_edges: Dict[Tuple[str, str, str, str], int] = {}
    for ra in valid_arrows:
        assert ra.src_id is not None and ra.dst_id is not None
        tx, ty = ra.det.tail  # type: ignore[misc]
        hx, hy = ra.det.head  # type: ignore[misc]
        seg = EdgeSegment(
            page=page_num,
            tail=(tx / max(1.0, float(img_width)), ty / max(1.0, float(img_height))),
            head=(hx / max(1.0, float(img_width)), hy / max(1.0, float(img_height))),
        )
        src_id, dst_id = ra.src_id, ra.dst_id
        if ra.det.class_id == DASHED_LINK_CLASS_ID:
            if node_types.get(src_id) == "comment" and node_types.get(dst_id) != "comment":
                # Normalize direction: target block -> comment bracket
                src_id, dst_id = dst_id, src_id
                ekind = "comment_link"
            elif node_types.get(dst_id) == "comment":
                ekind = "comment_link"
            else:
                ekind = "dashed"
        else:
            ekind = "flow"

        key = (src_id, dst_id, ra.label, ekind)
        if key in seen_edges:
            continue
        seen_edges[key] = len(edges)
        edges.append(
            EdgeRecord(
                src=src_id,
                dst=dst_id,
                label=ra.label,
                segments=[seg],
                is_t_merge=ra.is_t_merge,
                edge_kind=ekind,
            )
        )

    return PageGraph(page=page_num, width=img_width, height=img_height, vertices=vertices, edges=edges)


def stitch_page_graphs(page_graphs: Sequence[PageGraph]) -> Tuple[StitchedGraph, nx.DiGraph]:
    """
    Deterministic multi-page and intra-page graph stitching across GOST 19.701-90 paired connectors
    using NetworkX (main.tex lines 702, 876, 887, 898):
    - Classifies external (in_deg >= 1, out_deg == 0) and internal (in_deg == 0, out_deg >= 1) connectors.
    - Matches pairs by homoglyph-canonicalized ID (with safe single-unmatched-neighbor fallback if OCR
      missed a degraded 1-character connector label).
    - Removes paired connector nodes, connects predecessor -> successor directly, preserves non-empty
      branch label ell_j (e.g., decision -> connector), and concatenates ordered segments S_j.
    """
    G = nx.DiGraph()
    vertex_map: Dict[str, VertexRecord] = {}
    all_edges: List[EdgeRecord] = []

    for pg in page_graphs:
        for v in pg.vertices:
            vertex_map[v.id] = v
            G.add_node(v.id, vertex=v)
        for e in pg.edges:
            rec = EdgeRecord(
                src=e.src,
                dst=e.dst,
                label=e.label,
                segments=list(e.segments),
                is_t_merge=e.is_t_merge,
                edge_kind=e.edge_kind,
            )
            all_edges.append(rec)
            # Only flow edges count toward connector in/out degree (so comment_link 'К стр. 2' doesn't confuse ext/int!)
            if e.edge_kind == "flow":
                if G.has_edge(e.src, e.dst):
                    G[e.src][e.dst]["records"].append(rec)
                else:
                    G.add_edge(e.src, e.dst, records=[rec])

    # Identify external & internal connectors
    ext_conns: List[VertexRecord] = []
    int_conns: List[VertexRecord] = []
    for vid, v in vertex_map.items():
        if v.type != "connector":
            continue
        in_d = G.in_degree(vid)
        out_d = G.out_degree(vid)
        if in_d >= 1 and out_d == 0:
            ext_conns.append(v)
        elif in_d == 0 and out_d >= 1:
            int_conns.append(v)

    matched_pairs: List[Tuple[VertexRecord, VertexRecord, str]] = []
    used_ext: set[str] = set()
    used_int: set[str] = set()

    # Pass 1: Exact canonical ID matching (after homoglyph normalization)
    for ext_v in sorted(ext_conns, key=lambda v: (v.page, v.bbox[1], v.bbox[0])):
        cid = canonicalize_connector_id(ext_v.text)
        if not cid:
            continue
        cands = [
            iv for iv in int_conns
            if iv.id not in used_int and canonicalize_connector_id(iv.text) == cid
        ]
        if not cands:
            continue
        # Prefer forward inter-page match (page p -> p+1), then same-page intra-page match
        cands.sort(
            key=lambda iv: (
                0 if iv.page == ext_v.page + 1 else (1 if iv.page > ext_v.page else (2 if iv.page == ext_v.page else 3)),
                abs(iv.page - ext_v.page),
                iv.bbox[1],
            )
        )
        chosen = cands[0]
        used_ext.add(ext_v.id)
        used_int.add(chosen.id)
        matched_pairs.append((ext_v, chosen, cid))

    # Pass 2: Safe fallback for degraded single-char OCR misses between adjacent pages or same page:
    # Group remaining unmatched external connectors on page p with unmatched internal connectors on p+1 (or p)
    # and match 1-to-1 by left-to-right order when counts align.
    rem_ext_by_page: Dict[int, List[VertexRecord]] = {}
    for ev in ext_conns:
        if ev.id not in used_ext:
            rem_ext_by_page.setdefault(ev.page, []).append(ev)
    rem_int_by_page: Dict[int, List[VertexRecord]] = {}
    for iv in int_conns:
        if iv.id not in used_int:
            rem_int_by_page.setdefault(iv.page, []).append(iv)

    for p, evs in sorted(rem_ext_by_page.items()):
        evs = [v for v in evs if v.id not in used_ext]
        if not evs:
            continue
        # Try adjacent page p+1 first, then same page p
        for target_p in (p + 1, p):
            ivs = [v for v in rem_int_by_page.get(target_p, []) if v.id not in used_int]
            if not ivs or len(evs) != len(ivs):
                continue
            evs_sorted = sorted(evs, key=lambda v: (v.bbox[0], v.bbox[1]))
            ivs_sorted = sorted(ivs, key=lambda v: (v.bbox[0], v.bbox[1]))
            for ev, iv in zip(evs_sorted, ivs_sorted):
                cid = canonicalize_connector_id(ev.text) or canonicalize_connector_id(iv.text) or f"P{p}"
                used_ext.add(ev.id)
                used_int.add(iv.id)
                matched_pairs.append((ev, iv, cid))
            break

    # Splice matched connector pairs out of the graph
    connector_pair_records: List[ConnectorPairRecord] = []
    removed_nodes: set[str] = set()

    for ext_v, int_v, cid in matched_pairs:
        connector_pair_records.append(
            ConnectorPairRecord(
                ext_node_id=ext_v.id,
                ext_page=ext_v.page,
                ext_text=ext_v.text,
                int_node_id=int_v.id,
                int_page=int_v.page,
                int_text=int_v.text,
                canonical_id=cid,
                is_inter_page=(ext_v.page != int_v.page),
            )
        )
        in_edges = [e for e in all_edges if e.dst == ext_v.id and e.edge_kind == "flow"]
        out_edges = [e for e in all_edges if e.src == int_v.id and e.edge_kind == "flow"]

        # Prune GOST п. 4.2.6 page-reference comments ('К стр. N' / 'Из стр. N') linked strictly to these connectors
        for e in all_edges:
            if e.edge_kind == "comment_link" and e.src in (ext_v.id, int_v.id) and vertex_map.get(e.dst) and vertex_map[e.dst].type == "comment":
                removed_nodes.add(e.dst)

        # Remove edges touching ext_v or int_v
        all_edges = [e for e in all_edges if e.dst != ext_v.id and e.src != int_v.id and e.src != ext_v.id and e.dst != int_v.id]

        # Connect every predecessor of ext_v directly to every successor of int_v
        for ie in in_edges:
            for oe in out_edges:
                stitched_label = ie.label if ie.label else oe.label
                stitched_segs = list(ie.segments) + list(oe.segments)
                all_edges.append(
                    EdgeRecord(
                        src=ie.src,
                        dst=oe.dst,
                        label=stitched_label,
                        segments=stitched_segs,
                        is_t_merge=(ie.is_t_merge or oe.is_t_merge),
                        edge_kind="flow",
                    )
                )
        removed_nodes.add(ext_v.id)
        removed_nodes.add(int_v.id)

    # Build clean final NetworkX DiGraph and StitchedGraph
    final_G = nx.DiGraph()
    final_vertices: List[VertexRecord] = []
    for pg in page_graphs:
        for v in pg.vertices:
            if v.id in removed_nodes:
                continue
            final_vertices.append(v)
            final_G.add_node(v.id, type=v.type, text=v.text, page=v.page, bbox=v.bbox)

    final_edges: List[EdgeRecord] = []
    for e in all_edges:
        if e.src in removed_nodes or e.dst in removed_nodes:
            continue
        if e.src not in final_G or e.dst not in final_G:
            continue
        final_edges.append(e)
        final_G.add_edge(e.src, e.dst, label=e.label, segments=e.segments)

    stitched = StitchedGraph(
        vertices=final_vertices,
        edges=final_edges,
        connector_pairs=connector_pair_records,
    )
    return stitched, final_G
