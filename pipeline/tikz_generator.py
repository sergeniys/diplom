"""Task 5: Graph layout (paginated & unified stitched) and Jinja2 GOST 19.701-90 TikZ code generator."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import jinja2

from .schema import EdgeRecord, PageGraph, StitchedGraph, VertexRecord, escape_latex


def format_tikz_text(raw: str, max_line_chars: int = 18) -> str:
    """
    Wraps and deterministically escapes raw block text for TikZ nodes.
    Uses `\\\\{}` line breaks so text starting with `[` on the next line never parses
    as a LaTeX optional skip argument.
    """
    s = raw.strip()
    if not s:
        return ""
    words = s.split()
    lines: List[str] = []
    cur = ""
    for w in words:
        if not cur:
            cur = w
        elif len(cur) + 1 + len(w) <= max_line_chars:
            cur = f"{cur} {w}"
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return r"\\{}".join(escape_latex(ln) for ln in lines)


@dataclass
class _NodeLayout:
    id: str
    tikz_id: str
    vtype: str
    x_cm: float
    y_cm: float
    text_tex: str
    half_w_cm: float
    half_h_cm: float


@dataclass
class _EdgeLayout:
    src_tikz: str
    dst_tikz: str
    path_expr: str
    label_tex: str
    label_pos_cmd: str


def _node_half_sizes_cm(vtype: str) -> Tuple[float, float]:
    if vtype == "connector":
        return (0.45, 0.45)
    if vtype == "decision":
        return (2.15, 0.95)
    if vtype == "terminator":
        return (1.90, 0.55)
    if vtype == "data":
        return (2.05, 0.62)
    if vtype == "preparation":
        return (2.15, 0.62)
    if vtype == "predefined_process":
        return (2.25, 0.62)
    return (2.15, 0.62)


def _resolve_overlaps_and_align(
    nodes: List[_NodeLayout],
    edges: Sequence[EdgeRecord] = (),
    min_dx_cm: float = 0.75,
    min_dy_cm: float = 0.85,
) -> None:
    """
    Deterministic post-layout refinement:
    1. Edge-guided & spatial column snapping (eliminates diagonal/jogged lines caused by
       4-6 deg scan/photo skew so vertical chains stay perfectly straight).
    2. Enforces non-overlapping horizontal & vertical clearance between all pairs of nodes
       (main.tex line 702: eliminates node overlaps in unified stitched mode).
    """
    if not nodes:
        return

    # 1a. Edge-guided column snapping: if an edge goes downward between two nodes whose X coords
    # differ only by small scan skew (<= 1.45 cm), pull them into the same column cluster.
    parent_map = {n.id: n.id for n in nodes}

    def find(u: str) -> str:
        while parent_map[u] != u:
            parent_map[u] = parent_map[parent_map[u]]
            u = parent_map[u]
        return u

    def union(u: str, v: str) -> None:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent_map[rv] = ru

    by_id = {n.id: n for n in nodes}
    for e in edges:
        if e.src in by_id and e.dst in by_id:
            a, b = by_id[e.src], by_id[e.dst]
            if b.y_cm < a.y_cm - 0.3 and abs(a.x_cm - b.x_cm) <= 1.45:
                union(a.id, b.id)

    # Also merge clusters whose mean X are within 1.1 cm (general vertical alignment)
    groups: Dict[str, List[_NodeLayout]] = {}
    for n in nodes:
        groups.setdefault(find(n.id), []).append(n)
    for grp in groups.values():
        mean_x = sum(n.x_cm for n in grp) / len(grp)
        for n in grp:
            n.x_cm = mean_x

    xs = sorted(n.x_cm for n in nodes)
    clusters: List[List[float]] = []
    for x in xs:
        if not clusters or abs(x - (sum(clusters[-1]) / len(clusters[-1]))) > 1.05:
            clusters.append([x])
        else:
            clusters[-1].append(x)
    centers = [sum(c) / len(c) for c in clusters]
    for n in nodes:
        nearest = min(centers, key=lambda c: abs(n.x_cm - c))
        if abs(n.x_cm - nearest) <= 1.05:
            n.x_cm = nearest

    # 2. Sort top-to-bottom (TikZ Y goes UP, so higher y_cm is higher on page)
    nodes.sort(key=lambda n: (-n.y_cm, n.x_cm))

    # Iterative overlap push-down / push-apart
    for _ in range(14):
        moved = False
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                a, b = nodes[i], nodes[j]
                req_dx = a.half_w_cm + b.half_w_cm + min_dx_cm
                req_dy = a.half_h_cm + b.half_h_cm + min_dy_cm
                dx = abs(a.x_cm - b.x_cm)
                dy = abs(a.y_cm - b.y_cm)
                if dx < req_dx and dy < req_dy:
                    if dx < 1.3:
                        b.y_cm = a.y_cm - req_dy
                    else:
                        push = 0.5 * (req_dx - dx) + 0.05
                        if b.x_cm >= a.x_cm:
                            b.x_cm += push
                            a.x_cm -= push
                        else:
                            b.x_cm -= push
                            a.x_cm += push
                    moved = True
        if not moved:
            break


def _route_edges(
    nodes_by_id: Dict[str, _NodeLayout],
    edges: Sequence[EdgeRecord],
) -> List[_EdgeLayout]:
    """
    Generates clean orthogonal GOST 19.701-90 TikZ paths for every edge, placing branch labels
    directly on the FIRST outgoing segment so 'Да'/'Нет' always sit right next to the decision exit.
    """
    if not nodes_by_id:
        return []

    all_nodes = list(nodes_by_id.values())
    min_x = min(n.x_cm - n.half_w_cm for n in all_nodes)
    max_x = max(n.x_cm + n.half_w_cm for n in all_nodes)

    left_channel_x = min_x - 1.15
    right_channel_x = max_x + 1.15
    left_loops = 0
    right_loops = 0

    out: List[_EdgeLayout] = []
    for e in edges:
        if e.src not in nodes_by_id or e.dst not in nodes_by_id:
            continue
        sn = nodes_by_id[e.src]
        dn = nodes_by_id[e.dst]
        lbl_tex = escape_latex(e.label) if e.label else ""
        lbl_inline_right = f" node[edgelbl, pos=0.35, right=2pt] {{{lbl_tex}}}" if lbl_tex else ""
        lbl_inline_above = f" node[edgelbl, pos=0.28, above=2pt] {{{lbl_tex}}}" if lbl_tex else ""

        dx = dn.x_cm - sn.x_cm
        dy = dn.y_cm - sn.y_cm  # negative = downward in TikZ coords

        if dy < -0.25:
            # Downward edge
            if abs(dx) < 0.55:
                blocked = any(
                    other.id not in (sn.id, dn.id)
                    and abs(other.x_cm - sn.x_cm) < other.half_w_cm + 0.4
                    and dn.y_cm < other.y_cm < sn.y_cm
                    for other in all_nodes
                )
                if not blocked:
                    path_expr = f"({sn.tikz_id}.south) --{lbl_inline_right} ({dn.tikz_id}.north)"
                else:
                    ch_x = right_channel_x + 0.75 * right_loops
                    right_loops += 1
                    entry_y = dn.y_cm + dn.half_h_cm + 0.45
                    path_expr = (
                        f"({sn.tikz_id}.east) --{lbl_inline_above} ({ch_x:.2f}, {sn.y_cm:.2f}) "
                        f"-- ({ch_x:.2f}, {entry_y:.2f}) -- ({dn.x_cm:.2f}, {entry_y:.2f}) -- ({dn.tikz_id}.north)"
                    )
            elif sn.vtype == "decision":
                side = "east" if dx > 0 else "west"
                path_expr = (
                    f"({sn.tikz_id}.{side}) --{lbl_inline_above} ({dn.x_cm:.2f}, {sn.y_cm:.2f}) "
                    f"-- ({dn.tikz_id}.north)"
                )
            else:
                entry_y = dn.y_cm + dn.half_h_cm + 0.45
                if entry_y < sn.y_cm - sn.half_h_cm - 0.1:
                    path_expr = (
                        f"({sn.tikz_id}.south) --{lbl_inline_right} ({sn.x_cm:.2f}, {entry_y:.2f}) "
                        f"-- ({dn.x_cm:.2f}, {entry_y:.2f}) -- ({dn.tikz_id}.north)"
                    )
                else:
                    path_expr = f"({sn.tikz_id}.south) |- ({dn.tikz_id}.{'west' if dx > 0 else 'east'})"
        elif dy > 0.25:
            # Backward loop edge (goes UP): route cleanly through dedicated outer left channel
            ch_x = left_channel_x - 0.75 * left_loops
            left_loops += 1
            exit_y = sn.y_cm - sn.half_h_cm - 0.45
            entry_y = dn.y_cm + dn.half_h_cm + 0.45
            if sn.vtype == "decision":
                path_expr = (
                    f"({sn.tikz_id}.west) --{lbl_inline_above} ({ch_x:.2f}, {sn.y_cm:.2f}) "
                    f"-- ({ch_x:.2f}, {entry_y:.2f}) -- ({dn.x_cm:.2f}, {entry_y:.2f}) -- ({dn.tikz_id}.north)"
                )
            else:
                path_expr = (
                    f"({sn.tikz_id}.south) --{lbl_inline_right} ({sn.x_cm:.2f}, {exit_y:.2f}) "
                    f"-- ({ch_x:.2f}, {exit_y:.2f}) -- ({ch_x:.2f}, {entry_y:.2f}) "
                    f"-- ({dn.x_cm:.2f}, {entry_y:.2f}) -- ({dn.tikz_id}.north)"
                )
        else:
            if dx >= 0:
                path_expr = f"({sn.tikz_id}.east) --{lbl_inline_above} ({dn.tikz_id}.west)"
            else:
                path_expr = f"({sn.tikz_id}.west) --{lbl_inline_above} ({dn.tikz_id}.east)"

        out.append(
            _EdgeLayout(
                src_tikz=sn.tikz_id,
                dst_tikz=dn.tikz_id,
                path_expr=path_expr,
                label_tex="",
                label_pos_cmd="",
            )
        )

    return out


_GOST_TIKZ_TEMPLATE = jinja2.Template(
    r"""\documentclass[tikz,border=8pt]{standalone}
\usepackage[T2A]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage[english,russian]{babel}
\IfFileExists{tempora.sty}{\usepackage{tempora}}{}
\usepackage{xcolor}
\usetikzlibrary{shapes.geometric, shapes.misc, shapes.symbols, arrows.meta, calc}

% --- GOST 19.701-90 (ISO 5807-85) TikZ styles ---
\tikzset{
  gost_base/.style={
    draw=black,
    line width=0.85pt,
    align=center,
    font=\small,
    fill=white,
    inner xsep=5pt,
    inner ysep=3.5pt
  },
  terminator/.style={
    gost_base,
    rounded rectangle,
    minimum width=3.4cm,
    minimum height=0.95cm
  },
  process/.style={
    gost_base,
    rectangle,
    minimum width=3.9cm,
    minimum height=1.10cm
  },
  decision/.style={
    gost_base,
    diamond,
    aspect=2.1,
    minimum width=3.9cm,
    minimum height=1.65cm,
    inner xsep=3.5pt,
    inner ysep=2.5pt
  },
  data/.style={
    gost_base,
    trapezium,
    trapezium left angle=72,
    trapezium right angle=108,
    trapezium stretches body,
    minimum width=3.4cm,
    minimum height=1.05cm,
    inner xsep=3pt,
    inner ysep=2.5pt
  },
  preparation/.style={
    gost_base,
    signal,
    signal to=west and east,
    signal pointer angle=120,
    minimum width=3.7cm,
    minimum height=1.10cm,
    inner xsep=8pt
  },
  predefined_process/.style={
    gost_base,
    rectangle,
    minimum width=4.1cm,
    minimum height=1.10cm,
    inner xsep=11pt,
    path picture={
      \draw[black, line width=0.85pt]
        ([xshift=6pt]path picture bounding box.north west) --
        ([xshift=6pt]path picture bounding box.south west)
        ([xshift=-6pt]path picture bounding box.north east) --
        ([xshift=-6pt]path picture bounding box.south east);
    }
  },
  connector/.style={
    gost_base,
    circle,
    minimum size=0.85cm,
    inner sep=1.5pt
  },
  flow/.style={
    draw=black,
    line width=0.85pt,
    -{Stealth[length=2.8mm,width=2.0mm]}
  },
  edgelbl/.style={
    font=\footnotesize,
    inner sep=1.5pt,
    fill=white,
    fill opacity=0.85,
    text opacity=1.0
  }
}

\begin{document}
{% for page in pages %}
\begin{tikzpicture}[x=1cm, y=1cm]
  % --- Page {{ page.title }} ---
{% for n in page.nodes %}  \node[{{ n.vtype }}] ({{ n.tikz_id }}) at ({{ "%.2f"|format(n.x_cm) }}, {{ "%.2f"|format(n.y_cm) }}) {% raw %}{{% endraw %}{{ n.text_tex }}{% raw %}}{% endraw %};
{% endfor %}
{% for e in page.edges %}{% if e.label_tex %}  \draw[flow] {{ e.path_expr }} node[edgelbl, {{ e.label_pos_cmd }}] {% raw %}{{% endraw %}{{ e.label_tex }}{% raw %}}{% endraw %};
{% else %}  \draw[flow] {{ e.path_expr }};
{% endif %}{% endfor %}
\end{tikzpicture}
{% endfor %}
\end{document}
"""
)


def _build_page_layout(
    vertices: Sequence[VertexRecord],
    edges: Sequence[EdgeRecord],
    canvas_w_cm: float = 16.0,
    canvas_h_cm: float = 23.0,
) -> Tuple[List[_NodeLayout], List[_EdgeLayout]]:
    nodes: List[_NodeLayout] = []
    for idx, v in enumerate(vertices, start=1):
        xc, yc, _, _ = v.bbox
        hw, hh = _node_half_sizes_cm(v.type)
        # Convert image top-down [0, 1] -> TikZ bottom-up cm
        x_cm = xc * canvas_w_cm
        y_cm = (1.0 - yc) * canvas_h_cm
        max_chars = 6 if v.type == "connector" else (16 if v.type == "decision" else 20)
        nodes.append(
            _NodeLayout(
                id=v.id,
                tikz_id=f"n{idx}",
                vtype=v.type,
                x_cm=x_cm,
                y_cm=y_cm,
                text_tex=format_tikz_text(v.text, max_line_chars=max_chars),
                half_w_cm=hw,
                half_h_cm=hh,
            )
        )

    _resolve_overlaps_and_align(nodes, edges=edges)
    nodes_by_id = {n.id: n for n in nodes}
    edge_layouts = _route_edges(nodes_by_id, edges)
    return nodes, edge_layouts


def generate_paginated_tikz(page_graphs: Sequence[PageGraph]) -> str:
    """
    Mode 1 (main.tex line 702 & 890): Page-by-page TikZ code preserving original page splits
    and GOST paired connectors, scaling normalized coordinates B_i per page.
    """
    rendered_pages = []
    for pg in page_graphs:
        aspect = pg.height / max(1.0, float(pg.width))
        w_cm = 16.0
        h_cm = max(14.0, min(28.0, w_cm * aspect))
        nodes, edges = _build_page_layout(pg.vertices, pg.edges, canvas_w_cm=w_cm, canvas_h_cm=h_cm)
        rendered_pages.append({"title": f"{pg.page} (paginated)", "nodes": nodes, "edges": edges})
    return _GOST_TIKZ_TEMPLATE.render(pages=rendered_pages)


def generate_stitched_tikz(
    stitched: StitchedGraph,
    page_graphs: Optional[Sequence[PageGraph]] = None,
) -> str:
    """
    Mode 2 (main.tex line 702 & 890): Unified stitched TikZ diagram combining all pages into
    one non-overlapping vertical layout (connectors removed, stitched edges routed cleanly).
    """
    aspect_by_page: Dict[int, float] = {}
    if page_graphs:
        for pg in page_graphs:
            aspect_by_page[pg.page] = pg.height / max(1.0, float(pg.width))

    w_cm = 16.0
    # Compute tight cumulative vertical page offsets (eliminating large blank margins between stitched pages)
    pages_present = sorted({v.page for v in stitched.vertices}) or [1]
    page_nodes_y_span: Dict[int, Tuple[float, float]] = {}
    for p in pages_present:
        p_h = max(14.0, min(26.0, w_cm * aspect_by_page.get(p, 1.414)))
        ys = [v.bbox[1] * p_h for v in stitched.vertices if v.page == p]
        page_nodes_y_span[p] = (min(ys), max(ys)) if ys else (0.0, p_h)

    page_top_y: Dict[int, float] = {}
    cur_y = 0.0
    for p in pages_present:
        ymin, ymax = page_nodes_y_span[p]
        page_top_y[p] = cur_y + ymin
        cur_y -= (ymax - ymin) + 2.6  # clean compact vertical gap between stitched pages

    nodes: List[_NodeLayout] = []
    for idx, v in enumerate(stitched.vertices, start=1):
        xc, yc, _, _ = v.bbox
        p_h = max(14.0, min(26.0, w_cm * aspect_by_page.get(v.page, 1.414)))
        hw, hh = _node_half_sizes_cm(v.type)
        x_cm = xc * w_cm
        y_cm = page_top_y.get(v.page, 0.0) - yc * p_h
        max_chars = 6 if v.type == "connector" else (16 if v.type == "decision" else 20)
        nodes.append(
            _NodeLayout(
                id=v.id,
                tikz_id=f"n{idx}",
                vtype=v.type,
                x_cm=x_cm,
                y_cm=y_cm,
                text_tex=format_tikz_text(v.text, max_line_chars=max_chars),
                half_w_cm=hw,
                half_h_cm=hh,
            )
        )

    _resolve_overlaps_and_align(nodes, edges=stitched.edges)
    nodes_by_id = {n.id: n for n in nodes}
    edge_layouts = _route_edges(nodes_by_id, stitched.edges)
    return _GOST_TIKZ_TEMPLATE.render(pages=[{"title": "stitched", "nodes": nodes, "edges": edge_layouts}])


def compile_tikz_pdflatex(
    tex_source: str,
    output_pdf_path: Optional[Path] = None,
    timeout_sec: int = 45,
) -> Tuple[bool, str]:
    """
    Verifies compilability of generated TikZ code using pdflatex (main.tex line 828 & 896).
    Returns (success, error_snippet).
    """
    pdflatex = shutil.which("pdflatex")
    if not pdflatex:
        return False, "pdflatex not found on PATH"

    with tempfile.TemporaryDirectory(prefix="gost_tikz_") as td:
        td_path = Path(td)
        tex_file = td_path / "diagram.tex"
        tex_file.write_text(tex_source, encoding="utf-8")
        try:
            proc = subprocess.run(
                [pdflatex, "-interaction=nonstopmode", "-halt-on-error", "diagram.tex"],
                cwd=str(td_path),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return False, f"pdflatex timed out after {timeout_sec}s"

        pdf_file = td_path / "diagram.pdf"
        if proc.returncode == 0 and pdf_file.exists() and pdf_file.stat().st_size > 100:
            if output_pdf_path is not None:
                output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(pdf_file, output_pdf_path)
            return True, ""

        log_txt = proc.stdout.decode("utf-8", errors="replace")
        err_lines = [ln for ln in log_txt.splitlines() if ln.startswith("!") or "Error" in ln]
        snippet = "\n".join(err_lines[-6:]) if err_lines else log_txt[-500:]
        return False, snippet
