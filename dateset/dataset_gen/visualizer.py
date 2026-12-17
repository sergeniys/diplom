"""Visualization of 9-class YOLO-Pose annotations (debug_vis/) and interactive HTML gallery (demo_preview.html)."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import ARROW_CLASS_ID, CLASS_NAMES, KEYPOINT_CLASS_IDS
from .tikz_renderer import DetectedObject

# Distinct high-contrast BGR colors for all 15 GOST 19.701-90 classes
CLASS_COLORS_BGR: Dict[int, Tuple[int, int, int]] = {
    0: (220, 110, 0),    # terminator: deep blue
    1: (180, 90, 20),    # process: steel blue
    2: (0, 140, 255),    # decision: orange
    3: (170, 50, 180),   # data: purple
    4: (160, 160, 0),    # preparation: teal
    5: (40, 140, 40),    # predefined_process: forest green
    6: (180, 0, 120),    # connector: magenta
    7: (200, 130, 0),    # arrow bbox: cyan-blue
    8: (0, 180, 220),    # edge_label: gold/amber
    9: (190, 90, 140),   # loop_start: orchid
    10: (140, 70, 190),  # loop_end: violet
    11: (30, 110, 190),  # parallel: burnt orange
    12: (80, 150, 90),   # comment: sage green
    13: (90, 90, 90),    # ellipsis: slate gray
    14: (160, 120, 40),  # dashed_link: steel cyan
}

TAIL_COLOR_BGR = (83, 200, 0)    # bright green (#00C853)
HEAD_COLOR_BGR = (68, 23, 255)   # bright red (#FF1744)
DASH_COLOR_BGR = (180, 70, 180)  # purple-magenta dashed vector tail -> head


def _draw_dashed_line(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 10,
    gap_len: int = 7,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    dist = float(np.hypot(x2 - x1, y2 - y1))
    if dist < 2.0:
        return
    dx = (x2 - x1) / dist
    dy = (y2 - y1) / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash_len, dist)
        p_a = (int(round(x1 + dx * pos)), int(round(y1 + dy * pos)))
        p_b = (int(round(x1 + dx * end)), int(round(y1 + dy * end)))
        cv2.line(img, p_a, p_b, color, thickness, lineType=cv2.LINE_AA)
        pos += dash_len + gap_len


def draw_debug_visualization(
    image_bgr: np.ndarray,
    objects: List[DetectedObject],
    *,
    title: str = "",
) -> np.ndarray:
    """
    Renders a clear annotation overlay on top of the page image:
      - Colored boxes + class ID & name tags for all 9 classes
      - For every arrow: green dot = tail, red dot = head, dashed line tail -> head
      - Compact legend bar at the top
    """
    h, w = image_bgr.shape[:2]
    legend_h = 84
    canvas = np.full((h + legend_h, w, 3), 248, dtype=np.uint8)
    canvas[legend_h:, :] = image_bgr
    cv2.line(canvas, (0, legend_h - 1), (w, legend_h - 1), (190, 190, 190), 2)

    # Legend header
    if title:
        cv2.putText(canvas, title, (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (30, 30, 30), 2, cv2.LINE_AA)

    lx = 14
    ly = 46
    for cid, cname in CLASS_NAMES.items():
        col = CLASS_COLORS_BGR[cid]
        tag = f"{cid}:{cname}"
        (tw, _), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        if lx + tw + 34 > w - 16 and ly < 68:
            lx = 14
            ly = 70
        cv2.rectangle(canvas, (lx, ly - 12), (lx + 14, ly + 2), col, -1)
        cv2.putText(canvas, tag, (lx + 18, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (35, 35, 35), 1, cv2.LINE_AA)
        lx += tw + 28

    # Keypoint legend at end of current row (or wrapped)
    if lx + 145 > w - 10 and ly < 68:
        lx = 14
        ly = 70
    kx = lx + 12
    cv2.circle(canvas, (kx, ly - 5), 6, TAIL_COLOR_BGR, -1, lineType=cv2.LINE_AA)
    cv2.putText(canvas, "tail", (kx + 11, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.circle(canvas, (kx + 60, ly - 5), 6, HEAD_COLOR_BGR, -1, lineType=cv2.LINE_AA)
    cv2.putText(canvas, "head", (kx + 71, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (30, 30, 30), 1, cv2.LINE_AA)

    overlay = canvas[legend_h:, :]

    # First draw link bboxes (arrow & dashed_link) lightly so block boxes stay crisp on top
    for obj in objects:
        if obj.class_id not in KEYPOINT_CLASS_IDS:
            continue
        x1 = int(round((obj.xc - obj.w * 0.5) * w))
        y1 = int(round((obj.yc - obj.h * 0.5) * h))
        x2 = int(round((obj.xc + obj.w * 0.5) * w))
        y2 = int(round((obj.yc + obj.h * 0.5) * h))
        col = CLASS_COLORS_BGR.get(obj.class_id, (200, 130, 0))
        cv2.rectangle(overlay, (x1, y1), (x2, y2), col, 1, lineType=cv2.LINE_AA)

    # Draw non-link boxes (0..6, 8..13)
    for obj in objects:
        if obj.class_id in KEYPOINT_CLASS_IDS:
            continue
        x1 = int(round((obj.xc - obj.w * 0.5) * w))
        y1 = int(round((obj.yc - obj.h * 0.5) * h))
        x2 = int(round((obj.xc + obj.w * 0.5) * w))
        y2 = int(round((obj.yc + obj.h * 0.5) * h))
        col = CLASS_COLORS_BGR.get(obj.class_id, (100, 100, 100))
        thickness = 2
        cv2.rectangle(overlay, (x1, y1), (x2, y2), col, thickness, lineType=cv2.LINE_AA)

        lbl = f"{obj.class_id}:{obj.class_name}"
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        ty = max(th + 4, y1 - 3)
        cv2.rectangle(overlay, (x1, ty - th - 3), (x1 + tw + 6, ty + 2), col, -1)
        cv2.putText(overlay, lbl, (x1 + 3, ty - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    # Draw arrow & dashed_link tail (GREEN), head (RED), and dashed vector tail -> head on top
    for obj in objects:
        if obj.class_id not in KEYPOINT_CLASS_IDS or obj.tail is None or obj.head is None:
            continue
        tx, ty = int(round(obj.tail[0] * w)), int(round(obj.tail[1] * h))
        hx, hy = int(round(obj.head[0] * w)), int(round(obj.head[1] * h))
        _draw_dashed_line(overlay, (tx, ty), (hx, hy), DASH_COLOR_BGR, thickness=2, dash_len=9, gap_len=6)
        cv2.circle(overlay, (tx, ty), 6, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(overlay, (tx, ty), 5, TAIL_COLOR_BGR, -1, lineType=cv2.LINE_AA)
        cv2.circle(overlay, (hx, hy), 6, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(overlay, (hx, hy), 5, HEAD_COLOR_BGR, -1, lineType=cv2.LINE_AA)

    return canvas


def build_demo_preview_html(
    output_dir: Path,
    doc_records: List[Dict[str, Any]],
    stats: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Generates a clean, self-contained `demo_preview.html` gallery showing each demo document:
    original page image, annotated debug_vis image side-by-side, .tex snippet, and graph summary.
    """
    cards_html: List[str] = []

    for rec in doc_records:
        doc_id = rec["doc_id"]
        tier = rec["degradation_tier"]
        split = rec["split"]
        scenario = rec.get("scenario_desc", rec.get("scenario_tag", ""))
        style = rec.get("style", {})
        stitched = rec.get("stitched_graph", {})
        verts = stitched.get("vertices", [])
        edges = stitched.get("edges", [])
        conn_pairs = stitched.get("connector_pairs", [])
        borderless = stitched.get("borderless_breaks", [])
        break_types = rec.get("break_types", [])

        # Read stitched tex snippet
        stitched_tex_path = output_dir / rec["stitched_tex_file"]
        tex_text = stitched_tex_path.read_text(encoding="utf-8") if stitched_tex_path.exists() else ""
        tex_lines = tex_text.splitlines()
        tex_preview = "\n".join(tex_lines[:42]) + ("\n% ... (truncated)" if len(tex_lines) > 42 else "")

        # Per-page image pairs
        pages_html: List[str] = []
        for pinfo in rec["pages"]:
            pnum = pinfo["page"]
            img_rel = pinfo["image_file"].replace("\\", "/")
            vis_rel = pinfo.get("debug_vis_file", "").replace("\\", "/")
            effs = ", ".join(pinfo.get("applied_effects", [])) or "none (clean digital render)"
            lverts = len(pinfo["local_graph"]["vertices"])
            ledges = len(pinfo["local_graph"]["edges"])
            pages_html.append(
                f"""
                <div class="page-block">
                  <div class="page-meta">
                    <strong>Page {pnum}/{rec['num_pages']}</strong>
                    &bull; {pinfo['width']}&times;{pinfo['height']} px
                    &bull; local nodes: {lverts}, arrows: {ledges}
                    &bull; effects: <code>{html.escape(effs)}</code>
                  </div>
                  <div class="img-grid">
                    <figure>
                      <figcaption>Generated Image</figcaption>
                      <a href="{html.escape(img_rel)}" target="_blank"><img src="{html.escape(img_rel)}" loading="lazy" alt="{html.escape(doc_id)} p{pnum}"></a>
                    </figure>
                    <figure>
                      <figcaption>YOLO11-Pose Ground Truth (green=tail, red=head)</figcaption>
                      <a href="{html.escape(vis_rel)}" target="_blank"><img src="{html.escape(vis_rel)}" loading="lazy" alt="{html.escape(doc_id)} p{pnum} vis"></a>
                    </figure>
                  </div>
                </div>
                """
            )

        # Sample raw texts showing special chars
        sample_texts = [v["text"] for v in verts if any(c in v["text"] for c in "_%&#$<>:")] [:5]
        if not sample_texts:
            sample_texts = [v["text"] for v in verts[:4]]

        cp_str = ""
        if conn_pairs:
            parts = [
                f"p{c['ext_page']}:'{c['ext_text']}' &rarr; p{c['int_page']}:'{c['int_text']}' (canon={c['canonical_id']}"
                + (", <b>homoglyph!</b>)" if c["is_homoglyph_mismatch"] else ")")
                for c in conn_pairs
            ]
            cp_str = "<div><strong>Connectors:</strong> " + "; ".join(parts) + "</div>"
        if borderless:
            bparts = [f"p{b['exit_page']} &rarr; p{b['entry_page']} (no connector)" for b in borderless]
            cp_str += "<div><strong>Borderless breaks:</strong> " + "; ".join(bparts) + "</div>"

        tier_cls = f"badge-{tier}"
        cards_html.append(
            f"""
            <section class="card" id="{html.escape(doc_id)}">
              <div class="card-header">
                <h2>{html.escape(doc_id)} &mdash; {html.escape(scenario)}</h2>
                <div class="badges">
                  <span class="badge {tier_cls}">{html.escape(tier)}</span>
                  <span class="badge badge-split">{html.escape(split)}</span>
                  <span class="badge badge-pages">K={rec['num_pages']} pg</span>
                  <span class="badge badge-font">{html.escape(str(style.get('font_key', '')))} / {html.escape(str(style.get('arrow_style_key', '')))} / {style.get('line_width_pt', '')}pt</span>
                </div>
              </div>
              <div class="summary-bar">
                <div><strong>Stitched Graph G_gt:</strong> |V|={len(verts)}, |E|={len(edges)} &bull;
                     <strong>Branch labels:</strong> {html.escape(str(style.get('true_label', '')))} / {html.escape(str(style.get('false_label', '')))} &bull;
                     <strong>Breaks:</strong> {html.escape(', '.join(break_types))}</div>
                {cp_str}
                <div><strong>Sample raw texts:</strong> <code>{html.escape(' | '.join(sample_texts))}</code></div>
              </div>
              {''.join(pages_html)}
              <details>
                <summary>View reference TikZ (.tex) snippet &mdash; {html.escape(rec['stitched_tex_file'])}</summary>
                <pre><code>{html.escape(tex_preview)}</code></pre>
              </details>
            </section>
            """
        )

    stats_summary = ""
    if stats:
        cls_counts = stats.get("class_counts", {})
        cls_pills = " ".join(
            f"<span class='stat-pill'>{cid}:{CLASS_NAMES[int(cid)]} = <b>{cnt}</b></span>"
            for cid, cnt in sorted(cls_counts.items(), key=lambda x: int(x[0]))
        )
        stats_summary = f"""
        <div class="stats-box">
          <div><b>Documents:</b> {stats.get('total_docs', len(doc_records))} &bull;
               <b>Total Pages:</b> {stats.get('total_pages', 0)} &bull;
               <b>Multi-page docs:</b> {stats.get('multipage_docs', 0)} &bull;
               <b>Compilation success:</b> {stats.get('compile_success_rate', 100.0):.1f}%</div>
          <div class="stat-pills">{cls_pills}</div>
        </div>
        """

    full_html = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<title>GOST 19.701-90 Synthetic Dataset — Demo Preview</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 24px; background: #f3f5f8; color: #1d2430; }}
  h1 {{ margin: 0 0 8px 0; font-size: 24px; }}
  .subtitle {{ color: #526074; margin-bottom: 18px; }}
  .stats-box {{ background: #fff; border: 1px solid #d9e1ec; border-radius: 10px; padding: 14px 18px; margin-bottom: 22px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
  .stat-pills {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
  .stat-pill {{ background: #eef3f9; border-radius: 6px; padding: 4px 10px; font-size: 13px; }}
  .card {{ background: #fff; border: 1px solid #d9e1ec; border-radius: 12px; padding: 18px 20px; margin-bottom: 24px; box-shadow: 0 2px 6px rgba(0,0,0,0.04); }}
  .card-header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; border-bottom: 1px solid #edf1f6; padding-bottom: 10px; margin-bottom: 12px; }}
  .card-header h2 {{ margin: 0; font-size: 18px; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .badge {{ padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .badge-clean {{ background: #e3f7eb; color: #0e7a3b; }}
  .badge-moderate {{ background: #fff4dd; color: #a15c00; }}
  .badge-hard {{ background: #fde6e8; color: #b51929; }}
  .badge-split {{ background: #e8eefc; color: #2451b2; }}
  .badge-pages {{ background: #eee8fc; color: #5b2ca0; }}
  .badge-font {{ background: #f0f2f5; color: #445063; }}
  .summary-bar {{ background: #f8fafc; border-radius: 8px; padding: 10px 14px; font-size: 13.5px; line-height: 1.55; margin-bottom: 14px; }}
  .page-block {{ margin-bottom: 16px; }}
  .page-meta {{ font-size: 13px; color: #475569; margin-bottom: 8px; }}
  .img-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
  figure {{ margin: 0; background: #fafbfd; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px; text-align: center; }}
  figcaption {{ font-size: 12.5px; font-weight: 600; color: #475569; margin-bottom: 6px; }}
  figure img {{ max-width: 100%; max-height: 760px; object-fit: contain; border-radius: 4px; }}
  details {{ margin-top: 10px; }}
  summary {{ cursor: pointer; font-weight: 600; font-size: 13.5px; color: #2563eb; }}
  pre {{ background: #1e293b; color: #e2e8f0; padding: 12px 14px; border-radius: 8px; overflow-x: auto; font-size: 12px; line-height: 1.45; }}
  @media (max-width: 960px) {{ .img-grid {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
  <h1>GOST 19.701-90 Synthetic Flowchart Dataset &mdash; Demo Gallery</h1>
  <div class="subtitle">YOLO11-Pose (9 classes, tail=green, head=red) + Reference TikZ + Local &amp; Stitched Graphs (G_gt)</div>
  {stats_summary}
  {''.join(cards_html)}
</body>
</html>
"""
    html_path = output_dir / "demo_preview.html"
    html_path.write_text(full_html, encoding="utf-8")
    return html_path
