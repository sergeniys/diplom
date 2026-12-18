"""TikZ code generation (via Jinja2), pdflatex compilation, exact PGF coordinate extraction, and PyMuPDF rasterization."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jinja2
import numpy as np

try:
    import pymupdf
except ImportError:
    import fitz as pymupdf  # type: ignore

from .config import (
    ARROW_CLASS_ID,
    DASHED_LINK_CLASS_ID,
    EDGE_LABEL_CLASS_ID,
    NAME_TO_ID,
    PASTEL_SOLID_FILLS,
    StyleConfig,
)
from .graph_gen import DocumentSpec, EdgeSpec, NodeSpec, PageSpec, get_node_half_sizes
from .text_bank import escape_latex, format_node_tex


@dataclass
class DetectedObject:
    """Internal normalized object representation before/after augmentation."""

    class_id: int
    class_name: str
    xc: float
    yc: float
    w: float
    h: float
    # For arrows only (class_id == 7): normalized keypoints + full orthogonal path vertices
    tail: Optional[Tuple[float, float]] = None
    head: Optional[Tuple[float, float]] = None
    polyline: Optional[List[Tuple[float, float]]] = None
    pad_norm_x: float = 0.0
    pad_norm_y: float = 0.0
    ref_id: str = ""  # node id or edge id


@dataclass
class RenderedPage:
    page_num: int
    tex_clean: str
    image_bgr: np.ndarray
    width: int
    height: int
    dpi_used: float
    objects: List[DetectedObject]
    node_bboxes: Dict[str, List[float]]
    edge_segments: Dict[str, Dict[str, Any]]
    canvas_pt: Tuple[float, float, float, float]


_PAGE_TEX_TEMPLATE = jinja2.Template(
    r"""\documentclass[tikz,border=0pt]{standalone}
\usepackage[T2A]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[english,russian]{babel}
{% if font_preamble %}{{ font_preamble }}
{% endif %}\usepackage{xcolor}
\usetikzlibrary{shapes.geometric, shapes.misc, shapes.symbols, arrows.meta, calc{% if drop_shadow %}, shadows{% endif %}}
{% if bbox_log_name %}
\newwrite\bboxfile
\immediate\openout\bboxfile={{ bbox_log_name }}
{% endif %}
\tikzset{
  gost_base/.style={
    draw={{ stroke_color }},
    text={{ text_color }},
    line width={{ line_width_pt }}pt,
    align=center,
    font={{ font_size_cmd }}{% if bold_text %}\bfseries{% endif %},
{% if gradient_spec %}    {{ gradient_spec }},
{% else %}    fill={{ fill_color }},
{% endif %}{% if drop_shadow %}    drop shadow={shadow xshift=2.0pt, shadow yshift=-2.0pt, opacity=0.34, fill=black!50, overlay},
{% endif %}    inner xsep=4pt,
    inner ysep=3pt
  },
  terminator/.style={
    gost_base,
    rounded rectangle,
    minimum width={{ "%.2f"|format(3.4 * width_scale) }}cm,
    minimum height={{ "%.2f"|format(0.98 * height_scale) }}cm
  },
  process/.style={
    gost_base,
    rectangle,
    minimum width={{ "%.2f"|format(3.9 * width_scale) }}cm,
    minimum height={{ "%.2f"|format(1.12 * height_scale) }}cm
  },
  decision/.style={
    gost_base,
    diamond,
    aspect={{ "%.2f"|format(diamond_aspect) }},
    minimum width={{ "%.2f"|format(3.9 * width_scale) }}cm,
    minimum height={{ "%.2f"|format(1.65 * height_scale) }}cm,
    inner xsep=3.5pt,
    inner ysep=2.5pt
  },
  data/.style={
    gost_base,
    trapezium,
    trapezium left angle={{ trapezium_angle }},
    trapezium right angle={{ 180 - trapezium_angle }},
    trapezium stretches body,
    minimum width={{ "%.2f"|format(3.4 * width_scale) }}cm,
    minimum height={{ "%.2f"|format(1.06 * height_scale) }}cm,
    inner xsep=2.5pt,
    inner ysep=2.5pt
  },
  preparation/.style={
    gost_base,
    signal,
    signal to=west and east,
    signal pointer angle=120,
    minimum width={{ "%.2f"|format(3.6 * width_scale) }}cm,
    minimum height={{ "%.2f"|format(1.12 * height_scale) }}cm,
    inner xsep=8pt
  },
  predefined_process/.style={
    gost_base,
    rectangle,
    minimum width={{ "%.2f"|format(4.1 * width_scale) }}cm,
    minimum height={{ "%.2f"|format(1.12 * height_scale) }}cm,
    inner xsep=13pt,
    path picture={
      \draw[{{ stroke_color }}, line width={{ line_width_pt }}pt] ([xshift=6.5pt]path picture bounding box.north west) -- ([xshift=6.5pt]path picture bounding box.south west);
      \draw[{{ stroke_color }}, line width={{ line_width_pt }}pt] ([xshift=-6.5pt]path picture bounding box.north east) -- ([xshift=-6.5pt]path picture bounding box.south east);
    }
  },
  connector/.style={
    gost_base,
    circle,
    minimum size={{ "%.2f"|format(0.86 * width_scale) }}cm,
    inner sep=1.5pt,
    font=\footnotesize
  },
  loop_start/.style={
    gost_base,
    chamfered rectangle,
    chamfered rectangle corners={north west, north east},
    chamfered rectangle xsep=7pt,
    chamfered rectangle ysep=7pt,
    minimum width={{ "%.2f"|format(3.8 * width_scale) }}cm,
    minimum height={{ "%.2f"|format(1.04 * height_scale) }}cm,
    inner xsep=8pt
  },
  loop_end/.style={
    gost_base,
    chamfered rectangle,
    chamfered rectangle corners={south west, south east},
    chamfered rectangle xsep=7pt,
    chamfered rectangle ysep=7pt,
    minimum width={{ "%.2f"|format(3.8 * width_scale) }}cm,
    minimum height={{ "%.2f"|format(1.04 * height_scale) }}cm,
    inner xsep=8pt
  },
  parallel/.style={
    draw=none,
    fill=none,
    minimum width={{ "%.2f"|format(5.6 * width_scale) }}cm,
    minimum height={{ "%.2f"|format(0.36 * height_scale) }}cm,
    inner sep=0pt,
    path picture={
      \draw[{{ stroke_color }}, line width={{ "%.2f"|format(line_width_pt * 1.15) }}pt]
        ([yshift=-1.2pt]path picture bounding box.north west) -- ([yshift=-1.2pt]path picture bounding box.north east);
      \draw[{{ stroke_color }}, line width={{ "%.2f"|format(line_width_pt * 1.15) }}pt]
        ([yshift=1.2pt]path picture bounding box.south west) -- ([yshift=1.2pt]path picture bounding box.south east);
    }
  },
  comment_right/.style={
    draw=none,
    fill=white,
    text={{ text_color }},
    align=left,
    font=\footnotesize,
    minimum width={{ "%.2f"|format(3.1 * width_scale) }}cm,
    minimum height={{ "%.2f"|format(0.92 * height_scale) }}cm,
    inner xsep=7pt,
    inner ysep=3.5pt,
    path picture={
      \draw[{{ stroke_color }}, line width={{ line_width_pt }}pt]
        ([xshift=9pt, yshift=-0.8pt]path picture bounding box.north west) --
        ([xshift=0.8pt, yshift=-0.8pt]path picture bounding box.north west) --
        ([xshift=0.8pt, yshift=0.8pt]path picture bounding box.south west) --
        ([xshift=9pt, yshift=0.8pt]path picture bounding box.south west);
    }
  },
  comment_left/.style={
    draw=none,
    fill=white,
    text={{ text_color }},
    align=right,
    font=\footnotesize,
    minimum width={{ "%.2f"|format(3.1 * width_scale) }}cm,
    minimum height={{ "%.2f"|format(0.92 * height_scale) }}cm,
    inner xsep=7pt,
    inner ysep=3.5pt,
    path picture={
      \draw[{{ stroke_color }}, line width={{ line_width_pt }}pt]
        ([xshift=-9pt, yshift=-0.8pt]path picture bounding box.north east) --
        ([xshift=-0.8pt, yshift=-0.8pt]path picture bounding box.north east) --
        ([xshift=-0.8pt, yshift=0.8pt]path picture bounding box.south east) --
        ([xshift=-9pt, yshift=0.8pt]path picture bounding box.south east);
    }
  },
  ellipsis/.style={
    draw=none,
    fill=white,
    text={{ text_color }},
    align=center,
    font=\bfseries\normalsize,
    minimum width={{ "%.2f"|format(1.05 * width_scale) }}cm,
    minimum height={{ "%.2f"|format(0.54 * height_scale) }}cm,
    inner sep=2pt
  },
  flow_arrow/.style={
    draw={{ stroke_color }},
    {{ arrow_tikz_spec }},
    line width={{ line_width_pt }}pt
  },
  flow_line_std/.style={
    draw={{ stroke_color }},
    line width={{ line_width_pt }}pt
  },
  dashed_line/.style={
    draw={{ stroke_color }},
    dashed,
    dash pattern=on 4pt off 3pt,
    line width={{ line_width_pt }}pt
  },
  dashed_arrow/.style={
    draw={{ stroke_color }},
    dashed,
    dash pattern=on 4pt off 3pt,
    {{ arrow_tikz_spec }},
    line width={{ line_width_pt }}pt
  },
  edge_lbl/.style={
    inner sep=1.5pt,
    font=\footnotesize,
    text={{ text_color }}
  },
  edge_lbl_inline/.style={
    inner sep=1.5pt,
    fill=white,
    font=\footnotesize,
    text={{ text_color }}
  }
}

\begin{document}
\begin{tikzpicture}
  % --- Nodes (Full GOST 19.701-90 Program Flowchart) ---
{% for n in nodes %}{% if bbox_log_name %}  \begin{scope}[local bounding box=nbox_{{ n.id }}]
    \node[{{ n.tikz_style }}{% if n.extra_style %}, {{ n.extra_style }}{% endif %}] ({{ n.id }}) at ({{ "%.3f"|format(n.x) }}, {{ "%.3f"|format(n.y) }}) {{ "{" }}{{ n.tex_text }}{{ "}" }};
  \end{scope}
{% else %}  \node[{{ n.tikz_style }}{% if n.extra_style %}, {{ n.extra_style }}{% endif %}] ({{ n.id }}) at ({{ "%.3f"|format(n.x) }}, {{ "%.3f"|format(n.y) }}) {{ "{" }}{{ n.tex_text }}{{ "}" }};
{% endif %}{% endfor %}
  % --- Edges & Branch Labels ---
{% for cmd in edge_commands %}  {{ cmd }}
{% endfor %}
  % --- Adaptive framing (tight web screenshot crop OR A4-proportioned page margins) ---
  \path (current bounding box.south west); \pgfgetlastxy{\rawminx}{\rawminy}
  \path (current bounding box.north east); \pgfgetlastxy{\rawmaxx}{\rawmaxy}
  \pgfmathsetmacro{\raww}{\rawmaxx - \rawminx}
  \pgfmathsetmacro{\rawh}{\rawmaxy - \rawminy}
  \pgfmathsetmacro{\basew}{\raww + 2*{{ margin_pt }}}
  \pgfmathsetmacro{\baseh}{\rawh + 2*{{ margin_pt }}}
{% if tight_crop %}  \pgfmathsetmacro{\targetw}{\basew}
  \pgfmathsetmacro{\targeth}{\baseh}
{% else %}  \pgfmathsetmacro{\targetw}{max(\basew, \baseh / 1.48)}
  \pgfmathsetmacro{\targeth}{max(\baseh, \basew * 0.48)}
{% endif %}  \pgfmathsetmacro{\padx}{(\targetw - \raww) * 0.5}
  \pgfmathsetmacro{\pady}{(\targeth - \rawh) * 0.5}
  \path ([xshift=-\padx pt, yshift=-\pady pt]current bounding box.south west)
        ([xshift=\padx pt, yshift=\pady pt]current bounding box.north east);
{% if bbox_log_name %}
  % --- Exact PGF coordinate extraction ---
  \path (current bounding box.south west); \pgfgetlastxy{\cminx}{\cminy}
  \path (current bounding box.north east); \pgfgetlastxy{\cmaxx}{\cmaxy}
  \immediate\write\bboxfile{CANVAS,\cminx,\cminy,\cmaxx,\cmaxy}
{% for n in nodes %}  \path (nbox_{{ n.id }}.south west); \pgfgetlastxy{\nx}{\ny}
  \path (nbox_{{ n.id }}.north east); \pgfgetlastxy{\nX}{\nY}
  \immediate\write\bboxfile{NODE,{{ n.id }},{{ n.gost_type }},\nx,\ny,\nX,\nY}
{% endfor %}{% for ae in arrow_logs %}{% for pt_name in ae.point_names %}  \path ({{ pt_name }}); \pgfgetlastxy{\ax}{\ay}
  \immediate\write\bboxfile{ARROW_PT,{{ ae.edge_id }},{{ ae.class_id }},{{ loop.index0 }},\ax,\ay}
{% endfor %}{% endfor %}{% for le in label_logs %}  \path ({{ le.node_name }}.south west); \pgfgetlastxy{\lx}{\ly}
  \path ({{ le.node_name }}.north east); \pgfgetlastxy{\lX}{\lY}
  \immediate\write\bboxfile{LABEL,{{ le.edge_id }},\lx,\ly,\lX,\lY}
{% endfor %}  \immediate\closeout\bboxfile
{% endif %}
\end{tikzpicture}
\end{document}
"""
)


def _build_edge_tikz_commands(
    page: PageSpec,
    style: StyleConfig,
) -> Tuple[List[str], List[Dict[str, Any]], List[Dict[str, str]]]:
    """
    Generates TikZ coordinate + draw commands for every edge on `page`,
    plus metadata for exact PGF logging of every polyline vertex and edge_label node.
    """
    node_map = {n.id: n for n in page.nodes}
    min_y_all = min(
        (n.y - get_node_half_sizes(n.gost_type, style)[1] for n in page.nodes),
        default=0.0,
    )

    cmds: List[str] = []
    arrow_logs: List[Dict[str, Any]] = []
    label_logs: List[Dict[str, str]] = []

    for e in page.edges:
        eid = e.id
        pts: List[str] = []

        if e.routing in ("waypoints", "comb_branch") and len(e.waypoints) >= 2:
            for k, (wx, wy) in enumerate(e.waypoints):
                cmds.append(f"\\coordinate ({eid}_p{k}) at ({wx:.3f}, {wy:.3f});")
                pts.append(f"{eid}_p{k}")

        elif e.boundary == "page_entry" and e.target:
            cmds.append(f"\\coordinate ({eid}_p0) at ($({e.target}.north)+(0, {1.45 * style.height_scale:.3f})$);")
            cmds.append(f"\\coordinate ({eid}_p1) at ({e.target}.north);")
            pts = [f"{eid}_p0", f"{eid}_p1"]

        elif e.boundary == "page_exit" and e.source:
            if e.routing == "bypass_east_exit":
                y_exit = min_y_all - 1.25 * style.height_scale
                cmds.append(f"\\coordinate ({eid}_p0) at ({e.source}.east);")
                cmds.append(f"\\coordinate ({eid}_p1) at ($({e.source}.east)+({e.dx:.3f}, 0)$);")
                cmds.append(f"\\coordinate ({eid}_p2) at ({eid}_p1 |- 0, {y_exit:.3f});")
                pts = [f"{eid}_p0", f"{eid}_p1", f"{eid}_p2"]
            else:
                cmds.append(f"\\coordinate ({eid}_p0) at ({e.source}.south);")
                cmds.append(f"\\coordinate ({eid}_p1) at ($({e.source}.south)+(0, {-1.45 * style.height_scale:.3f})$);")
                pts = [f"{eid}_p0", f"{eid}_p1"]

        elif e.source and e.target:
            sp = f"{e.source}.{e.source_port}"
            tp = f"{e.target}.{e.target_port}"
            dy = e.dy if e.dy > 0 else 0.45

            if e.routing == "straight":
                cmds.append(f"\\coordinate ({eid}_p0) at ({sp});")
                cmds.append(f"\\coordinate ({eid}_p1) at ({tp});")
                pts = [f"{eid}_p0", f"{eid}_p1"]

            elif e.routing == "L_shape":
                cmds.append(f"\\coordinate ({eid}_p0) at ({sp});")
                cmds.append(f"\\coordinate ({eid}_p1) at ({sp} -| {tp});")
                cmds.append(f"\\coordinate ({eid}_p2) at ({tp});")
                pts = [f"{eid}_p0", f"{eid}_p1", f"{eid}_p2"]

            elif e.routing in ("bypass_east", "bypass_west"):
                sign = 1.0 if e.routing == "bypass_east" else -1.0
                cmds.append(f"\\coordinate ({eid}_p0) at ({sp});")
                cmds.append(f"\\coordinate ({eid}_p1) at ($({sp})+({sign * e.dx:.3f}, 0)$);")
                cmds.append(f"\\coordinate ({eid}_m) at ($({e.target}.north)+(0, {dy:.3f})$);")
                cmds.append(f"\\coordinate ({eid}_p2) at ({eid}_p1 |- {eid}_m);")
                cmds.append(f"\\coordinate ({eid}_p3) at ({eid}_m);")
                pts = [f"{eid}_p0", f"{eid}_p1", f"{eid}_p2", f"{eid}_p3"]
                if not e.is_t_merge:
                    cmds.append(f"\\coordinate ({eid}_p4) at ({e.target}.north);")
                    pts.append(f"{eid}_p4")

            elif e.routing in ("side_merge_east", "side_merge_west"):
                cmds.append(f"\\coordinate ({eid}_p0) at ({sp});")
                cmds.append(f"\\coordinate ({eid}_m) at ($({e.target}.north)+(0, {dy:.3f})$);")
                cmds.append(f"\\coordinate ({eid}_p1) at ({sp} |- {eid}_m);")
                cmds.append(f"\\coordinate ({eid}_p2) at ({eid}_m);")
                pts = [f"{eid}_p0", f"{eid}_p1", f"{eid}_p2"]
                if not e.is_t_merge:
                    cmds.append(f"\\coordinate ({eid}_p3) at ({e.target}.north);")
                    pts.append(f"{eid}_p3")

            elif e.routing == "loop_back_west":
                cmds.append(f"\\coordinate ({eid}_p0) at ({sp});")
                cmds.append(f"\\coordinate ({eid}_p1) at ($({sp})+(0, -0.42)$);")
                cmds.append(f"\\coordinate ({eid}_w) at ($({e.target}.west)+({-e.dx:.3f}, 0)$);")
                cmds.append(f"\\coordinate ({eid}_p2) at ({eid}_w |- {eid}_p1);")
                cmds.append(f"\\coordinate ({eid}_p3) at ({eid}_w);")
                cmds.append(f"\\coordinate ({eid}_p4) at ({e.target}.west);")
                pts = [f"{eid}_p0", f"{eid}_p1", f"{eid}_p2", f"{eid}_p3", f"{eid}_p4"]

            elif e.routing == "loop_back_t_merge_west":
                cmds.append(f"\\coordinate ({eid}_p0) at ({sp});")
                cmds.append(f"\\coordinate ({eid}_p1) at ($({sp})+(0, -0.42)$);")
                cmds.append(f"\\coordinate ({eid}_w) at ($({e.target}.west)+({-e.dx:.3f}, 0)$);")
                cmds.append(f"\\coordinate ({eid}_m) at ($({e.target}.north)+(0, {dy:.3f})$);")
                cmds.append(f"\\coordinate ({eid}_p2) at ({eid}_w |- {eid}_p1);")
                cmds.append(f"\\coordinate ({eid}_p3) at ({eid}_w |- {eid}_m);")
                cmds.append(f"\\coordinate ({eid}_p4) at ({eid}_m);")
                pts = [f"{eid}_p0", f"{eid}_p1", f"{eid}_p2", f"{eid}_p3", f"{eid}_p4"]
                if not e.is_t_merge:
                    cmds.append(f"\\coordinate ({eid}_p5) at ({e.target}.north);")
                    pts.append(f"{eid}_p5")

            else:
                cmds.append(f"\\coordinate ({eid}_p0) at ({sp});")
                cmds.append(f"\\coordinate ({eid}_p1) at ({tp});")
                pts = [f"{eid}_p0", f"{eid}_p1"]

        if not pts:
            continue

        path_expr = " -- ".join(f"({p})" for p in pts)
        if e.edge_kind == "comment_link":
            draw_style = "dashed_line"
            edge_cid = DASHED_LINK_CLASS_ID
        elif e.edge_kind == "dashed":
            draw_style = "dashed_line" if e.omit_arrowhead else "dashed_arrow"
            edge_cid = DASHED_LINK_CLASS_ID
        else:
            draw_style = "flow_line_std" if e.omit_arrowhead else "flow_arrow"
            edge_cid = ARROW_CLASS_ID
        cmds.append(f"\\draw[{draw_style}] {path_expr};")
        arrow_logs.append({"edge_id": eid, "class_id": edge_cid, "point_names": pts})

        # Place branch label (edge_label, class 8) cleanly near decision exit
        if e.label:
            lbl_tex = escape_latex(e.label)
            lbl_node = f"elbl_{eid}"
            if e.label_xy is not None:
                cmds.append(
                    f"\\node[edge_lbl, anchor=west] ({lbl_node}) "
                    f"at ({e.label_xy[0]:.3f}, {e.label_xy[1]:.3f}) {{{lbl_tex}}};"
                )
            elif style.inline_edge_labels and len(pts) >= 2 and e.source_port in ("east", "west"):
                # draw.io / Visio style: label sits directly ON the horizontal exit line with white fill!
                cmds.append(
                    f"\\node[edge_lbl_inline] ({lbl_node}) "
                    f"at ($({eid}_p0)!0.48!({eid}_p1)$) {{{lbl_tex}}};"
                )
            elif e.source_port == "south":
                cmds.append(
                    f"\\node[edge_lbl, anchor=west] ({lbl_node}) "
                    f"at ($({eid}_p0)!0.30!({eid}_p1)+(0.14, 0)$) {{{lbl_tex}}};"
                )
            elif e.source_port == "east":
                cmds.append(
                    f"\\node[edge_lbl, anchor=south west] ({lbl_node}) "
                    f"at ($({eid}_p0)+(0.24, 0.13)$) {{{lbl_tex}}};"
                )
            elif e.source_port == "west":
                cmds.append(
                    f"\\node[edge_lbl, anchor=south east] ({lbl_node}) "
                    f"at ($({eid}_p0)+(-0.24, 0.13)$) {{{lbl_tex}}};"
                )
            else:
                cmds.append(
                    f"\\node[edge_lbl, anchor=west] ({lbl_node}) "
                    f"at ($({eid}_p0)!0.35!({eid}_p1)+(0.14, 0)$) {{{lbl_tex}}};"
                )
            label_logs.append({"edge_id": eid, "node_name": lbl_node})

    return cmds, arrow_logs, label_logs


def render_page_tex(
    page: PageSpec,
    style: StyleConfig,
    bbox_log_name: Optional[str] = None,
    margin_pt: Optional[float] = None,
) -> str:
    """Renders standalone TikZ .tex code for a single page (clean or instrumented for PGF bbox logging)."""
    eff_margin = style.margin_pt if margin_pt is None else margin_pt
    node_dicts = []
    for idx, n in enumerate(page.nodes):
        extra = ""
        if style.fill_mode == "per_block_pastel" and n.gost_type not in ("parallel", "comment", "ellipsis"):
            # Terminators stay white half the time (like Paint/Visio school diagrams), body blocks get distinct pastels
            if n.gost_type == "terminator" and (idx % 2 == 0):
                extra = "fill=white"
            else:
                extra = f"fill={PASTEL_SOLID_FILLS[(idx * 3 + len(n.id)) % len(PASTEL_SOLID_FILLS)]}"
        node_dicts.append(
            {
                "id": n.id,
                "gost_type": n.gost_type,
                "tikz_style": (
                    f"comment_{n.comment_side}" if n.gost_type == "comment" else n.gost_type
                ),
                "extra_style": extra,
                "x": n.x,
                "y": n.y,
                "tex_text": format_node_tex(n.text, n.gost_type),
            }
        )
    edge_cmds, arrow_logs, label_logs = _build_edge_tikz_commands(page, style)
    return _PAGE_TEX_TEMPLATE.render(
        font_preamble=style.font_preamble,
        line_width_pt=style.line_width_pt,
        font_size_cmd=style.font_size_cmd,
        fill_color=style.fill_color,
        stroke_color=style.stroke_color,
        text_color=style.text_color,
        bold_text=style.bold_text,
        gradient_spec=style.gradient_spec if style.fill_mode == "gradient" else "",
        drop_shadow=style.drop_shadow,
        tight_crop=style.tight_crop,
        width_scale=style.width_scale,
        height_scale=style.height_scale,
        diamond_aspect=style.diamond_aspect,
        trapezium_angle=style.trapezium_angle,
        arrow_tikz_spec=style.arrow_tikz_spec,
        nodes=node_dicts,
        edge_commands=edge_cmds,
        margin_pt=eff_margin,
        bbox_log_name=bbox_log_name,
        arrow_logs=arrow_logs,
        label_logs=label_logs,
    )


def render_stitched_tex(doc: DocumentSpec) -> str:
    """
    Renders a single unified, clean, compilable TikZ .tex file representing the stitched graph G_gt
    (paired connectors contracted, pages stacked vertically with non-overlapping offsets).
    """
    if len(doc.pages) == 1 and not doc.connector_pairs and not doc.borderless_breaks:
        return render_page_tex(doc.pages[0], doc.style, bbox_log_name=None)

    style = doc.style
    contracted_ids = set()
    ext_to_int: Dict[str, str] = {}
    for cp in doc.connector_pairs:
        contracted_ids.add(cp.ext_node_id)
        contracted_ids.add(cp.int_node_id)
        ext_to_int[cp.ext_node_id] = cp.int_node_id

    # Also exclude page-reference comments ('К стр. N' / 'Из стр. N') attached to contracted connectors
    for p in doc.pages:
        for n in p.nodes:
            if n.role == "page_ref_comment":
                contracted_ids.add(n.id)

    # Stack pages vertically without overlapping y ranges
    stacked_nodes: List[NodeSpec] = []
    page_y_shifts: Dict[int, float] = {}
    y_shift = 0.0
    for p_idx, page in enumerate(doc.pages):
        kept = [n for n in page.nodes if n.id not in contracted_ids]
        if not kept:
            continue
        if p_idx > 0:
            max_y_curr = max(n.y + get_node_half_sizes(n.gost_type, style)[1] for n in kept)
            y_shift = prev_min_y - style.dy_cm - max_y_curr
        page_y_shifts[page.page_num] = y_shift
        for n in kept:
            stacked_nodes.append(
                NodeSpec(
                    id=n.id,
                    gost_type=n.gost_type,
                    text=n.text,
                    x=n.x,
                    y=round(n.y + y_shift, 3),
                    page=1,
                    comment_side=n.comment_side,
                )
            )
        prev_min_y = min(n.y + y_shift - get_node_half_sizes(n.gost_type, style)[1] for n in kept)

    # Collect all local edges and stitch across connectors & borderless breaks
    all_edges: List[EdgeSpec] = [e for p in doc.pages for e in p.edges]
    out_from_int: Dict[str, List[EdgeSpec]] = {}
    for e in all_edges:
        if e.source in contracted_ids and e.edge_kind == "flow":
            out_from_int.setdefault(e.source, []).append(e)

    exit_to_entry = {bb.exit_edge_id: bb.entry_edge_id for bb in doc.borderless_breaks}
    consumed_entries = {bb.entry_edge_id for bb in doc.borderless_breaks}
    edge_by_id = {e.id: e for e in all_edges}
    node_map = {n.id: n for n in stacked_nodes}

    stitched_edges: List[EdgeSpec] = []
    idx_ctr = 0
    for e in all_edges:
        if e.source in contracted_ids or e.id in consumed_entries:
            continue
        if e.id in exit_to_entry:
            entry_e = edge_by_id[exit_to_entry[e.id]]
            if e.source in node_map and entry_e.target in node_map:
                src_n, dst_n = node_map[e.source], node_map[entry_e.target]
                routing = "straight" if abs(src_n.x - dst_n.x) < 0.05 else "side_merge_east"
                stitched_edges.append(
                    EdgeSpec(
                        id=f"se{idx_ctr}", source=e.source, target=entry_e.target,
                        label=e.label or entry_e.label, routing=routing,
                        source_port="south", target_port="north", dy=0.55, is_t_merge=False,
                    )
                )
                idx_ctr += 1
            continue
        if e.target in ext_to_int:
            int_id = ext_to_int[e.target]
            nxt_list = out_from_int.get(int_id, [])
            if nxt_list and e.source in node_map and nxt_list[0].target in node_map:
                dst_id = nxt_list[0].target
                src_n, dst_n = node_map[e.source], node_map[dst_id]
                if abs(src_n.x - dst_n.x) < 0.05 and src_n.y > dst_n.y:
                    routing = "straight"
                    sport = "south"
                elif dst_n.x > src_n.x and abs(src_n.y - dst_n.y) > 0.5:
                    routing = "L_shape"
                    sport = "east"
                else:
                    routing = "side_merge_east"
                    sport = "south"
                stitched_edges.append(
                    EdgeSpec(
                        id=f"se{idx_ctr}", source=e.source, target=dst_id,
                        label=e.label or nxt_list[0].label, routing=routing,
                        source_port=sport, target_port="north", dy=0.55, is_t_merge=False,
                    )
                )
                idx_ctr += 1
            continue
        if e.source in node_map and e.target in node_map:
            y_sh = page_y_shifts.get(e.page, 0.0)
            shifted_wp = [(wx, round(wy + y_sh, 3)) for wx, wy in e.waypoints] if e.waypoints else []
            shifted_lxy = (e.label_xy[0], round(e.label_xy[1] + y_sh, 3)) if e.label_xy else None
            stitched_edges.append(
                EdgeSpec(
                    id=f"se{idx_ctr}", source=e.source, target=e.target,
                    label=e.label, routing=e.routing,
                    source_port=e.source_port, target_port=e.target_port,
                    dx=e.dx, dy=e.dy, is_t_merge=e.is_t_merge,
                    waypoints=shifted_wp, edge_kind=e.edge_kind,
                    omit_arrowhead=e.omit_arrowhead, label_xy=shifted_lxy,
                )
            )
            idx_ctr += 1

    stitched_page = PageSpec(page_num=1, nodes=stacked_nodes, edges=stitched_edges)
    return render_page_tex(stitched_page, style, bbox_log_name=None)


def _parse_pt(val: str) -> float:
    return float(val.strip().replace("pt", ""))


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def compile_and_rasterize_page(
    page: PageSpec,
    style: StyleConfig,
    *,
    min_long_side: int = 1400,
    max_long_side: int = 2100,
    timeout_sec: int = 35,
) -> RenderedPage:
    """
    Compiles a PageSpec with pdflatex, extracts exact PGF coordinates in pt,
    rasterizes the PDF via PyMuPDF at 200-250 DPI (ensuring long side >= min_long_side),
    and builds exact normalized DetectedObject entries for all 9 classes.
    """
    tex_clean = render_page_tex(page, style, bbox_log_name=None)
    tex_build = render_page_tex(page, style, bbox_log_name="bbox.txt")

    tmp_dir = tempfile.mkdtemp(prefix="gost_tex_")
    try:
        tex_path = Path(tmp_dir) / "page.tex"
        tex_path.write_text(tex_build, encoding="utf-8")

        proc = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "page.tex"],
            cwd=tmp_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_sec,
        )
        pdf_path = Path(tmp_dir) / "page.pdf"
        bbox_path = Path(tmp_dir) / "bbox.txt"
        if proc.returncode != 0 or not pdf_path.exists() or not bbox_path.exists():
            log_path = Path(tmp_dir) / "page.log"
            log_tail = ""
            if log_path.exists():
                log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise RuntimeError(f"pdflatex failed (code={proc.returncode}):\n{log_tail}")

        # 1. Parse exact PGF coordinates (in TeX pt)
        canvas_pt: Optional[Tuple[float, float, float, float]] = None
        node_raw: List[Tuple[str, str, float, float, float, float]] = []
        arrow_pts_raw: Dict[str, List[Tuple[int, float, float]]] = {}
        arrow_cid_map: Dict[str, int] = {}
        label_raw: List[Tuple[str, float, float, float, float]] = []

        for line in bbox_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            tag = parts[0]
            if tag == "CANVAS" and len(parts) == 5:
                x1, y1, x2, y2 = (_parse_pt(parts[i]) for i in range(1, 5))
                canvas_pt = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            elif tag == "NODE" and len(parts) == 7:
                nid, gtype = parts[1], parts[2]
                x1, y1, x2, y2 = (_parse_pt(parts[i]) for i in range(3, 7))
                node_raw.append((nid, gtype, min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
            elif tag == "ARROW_PT" and len(parts) == 6:
                eid = parts[1]
                ecid = int(parts[2])
                pidx = int(parts[3])
                px, py = _parse_pt(parts[4]), _parse_pt(parts[5])
                arrow_cid_map[eid] = ecid
                arrow_pts_raw.setdefault(eid, []).append((pidx, px, py))
            elif tag == "ARROW_PT" and len(parts) == 5:
                eid = parts[1]
                pidx = int(parts[2])
                px, py = _parse_pt(parts[3]), _parse_pt(parts[4])
                arrow_cid_map[eid] = ARROW_CLASS_ID
                arrow_pts_raw.setdefault(eid, []).append((pidx, px, py))
            elif tag == "LABEL" and len(parts) == 6:
                eid = parts[1]
                x1, y1, x2, y2 = (_parse_pt(parts[i]) for i in range(2, 6))
                label_raw.append((eid, min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))

        if canvas_pt is None:
            raise RuntimeError("CANVAS coordinates missing from bbox.txt")

        c_xmin, c_ymin, c_xmax, c_ymax = canvas_pt
        c_w = c_xmax - c_xmin
        c_h = c_ymax - c_ymin
        if c_w <= 0 or c_h <= 0:
            raise RuntimeError(f"Degenerate CANVAS bbox: {canvas_pt}")

        # 2. Rasterize PDF with PyMuPDF at 200-250 DPI (clamping long side into [min_long_side, max_long_side])
        pdf_doc = pymupdf.open(str(pdf_path))
        try:
            pdf_page = pdf_doc[0]
            rect = pdf_page.rect
            long_bp = max(rect.width, rect.height)
            dpi = float(style.dpi)
            est_long_px = long_bp * (dpi / 72.0)
            if est_long_px < min_long_side:
                dpi = (min_long_side / long_bp) * 72.0
            elif est_long_px > max_long_side:
                dpi = (max_long_side / long_bp) * 72.0

            zoom = dpi / 72.0
            pix = pdf_page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            img_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
            img_bgr = img_rgb[:, :, ::-1].copy()
            img_w, img_h = pix.width, pix.height
        finally:
            pdf_doc.close()

        def pt_to_norm(px: float, py: float) -> Tuple[float, float]:
            nx = _clamp01((px - c_xmin) / c_w)
            ny = _clamp01(1.0 - (py - c_ymin) / c_h)
            return nx, ny

        def box_pt_to_yolo(bx1: float, by1: float, bx2: float, by2: float) -> Tuple[float, float, float, float]:
            nx1 = _clamp01((bx1 - c_xmin) / c_w)
            nx2 = _clamp01((bx2 - c_xmin) / c_w)
            ny1 = _clamp01(1.0 - (by2 - c_ymin) / c_h)
            ny2 = _clamp01(1.0 - (by1 - c_ymin) / c_h)
            bw = max(1e-5, nx2 - nx1)
            bh = max(1e-5, ny2 - ny1)
            xc = _clamp01(nx1 + bw * 0.5)
            yc = _clamp01(ny1 + bh * 0.5)
            return xc, yc, min(bw, 1.0), min(bh, 1.0)

        objects: List[DetectedObject] = []
        node_bboxes: Dict[str, List[float]] = {}
        edge_segments: Dict[str, Dict[str, Any]] = {}

        # Add GOST block nodes (classes 0..6)
        for nid, gtype, x1, y1, x2, y2 in node_raw:
            cid = NAME_TO_ID[gtype]
            xc, yc, bw, bh = box_pt_to_yolo(x1, y1, x2, y2)
            objects.append(
                DetectedObject(
                    class_id=cid, class_name=gtype,
                    xc=xc, yc=yc, w=bw, h=bh, ref_id=nid,
                )
            )
            node_bboxes[nid] = [xc, yc, bw, bh]

        # Add Arrows (class 7) with full orthogonal path bbox + safety padding + tail/head keypoints
        # Padding in pt covers arrowhead barb half-width (~2.8-3.5pt) + stroke + thin-line margin
        arrow_pad_pt = max(5.0, style.line_width_pt * 1.6 + 4.0)
        pad_norm_x = arrow_pad_pt / c_w
        pad_norm_y = arrow_pad_pt / c_h

        for eid, pts_list in arrow_pts_raw.items():
            pts_list.sort(key=lambda t: t[0])
            xs = [p[1] for p in pts_list]
            ys = [p[2] for p in pts_list]
            bx1 = min(xs) - arrow_pad_pt
            by1 = min(ys) - arrow_pad_pt
            bx2 = max(xs) + arrow_pad_pt
            by2 = max(ys) + arrow_pad_pt
            xc, yc, bw, bh = box_pt_to_yolo(bx1, by1, bx2, by2)

            norm_poly = [pt_to_norm(p[1], p[2]) for p in pts_list]
            tail_pt = norm_poly[0]
            head_pt = norm_poly[-1]

            ecid = arrow_cid_map.get(eid, ARROW_CLASS_ID)
            ename = "dashed_link" if ecid == DASHED_LINK_CLASS_ID else "arrow"
            objects.append(
                DetectedObject(
                    class_id=ecid,
                    class_name=ename,
                    xc=xc,
                    yc=yc,
                    w=bw,
                    h=bh,
                    tail=tail_pt,
                    head=head_pt,
                    polyline=norm_poly,
                    pad_norm_x=pad_norm_x,
                    pad_norm_y=pad_norm_y,
                    ref_id=eid,
                )
            )
            edge_segments[eid] = {
                "tail": [tail_pt[0], tail_pt[1]],
                "head": [head_pt[0], head_pt[1]],
            }

        # Add Edge labels (class 8)
        for eid, x1, y1, x2, y2 in label_raw:
            xc, yc, bw, bh = box_pt_to_yolo(x1, y1, x2, y2)
            objects.append(
                DetectedObject(
                    class_id=EDGE_LABEL_CLASS_ID,
                    class_name="edge_label",
                    xc=xc, yc=yc, w=bw, h=bh, ref_id=eid,
                )
            )

        return RenderedPage(
            page_num=page.page_num,
            tex_clean=tex_clean,
            image_bgr=img_bgr,
            width=img_w,
            height=img_h,
            dpi_used=round(dpi, 1),
            objects=objects,
            node_bboxes=node_bboxes,
            edge_segments=edge_segments,
            canvas_pt=canvas_pt,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def verify_tex_compiles(tex_path: Path, timeout_sec: int = 30) -> Tuple[bool, str]:
    """Compiles a standalone .tex file in an isolated temp directory to verify zero LaTeX errors."""
    tmp_dir = tempfile.mkdtemp(prefix="gost_chk_")
    try:
        dst_tex = Path(tmp_dir) / "check.tex"
        dst_tex.write_text(tex_path.read_text(encoding="utf-8"), encoding="utf-8")
        proc = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "check.tex"],
            cwd=tmp_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_sec,
        )
        ok = proc.returncode == 0 and (Path(tmp_dir) / "check.pdf").exists()
        if ok:
            return True, ""
        log_f = Path(tmp_dir) / "check.log"
        err = log_f.read_text(encoding="utf-8", errors="replace")[-600:] if log_f.exists() else f"exit={proc.returncode}"
        return False, err
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
