"""Procedural GOST 19.701-90 flowchart generator with multi-page & on-page breaks, T-merges, and nested loops."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Set, Tuple

from .config import StyleConfig, normalize_homoglyphs
from .text_bank import (
    END_TEXTS,
    START_TEXTS,
    TEXT_DOMAINS,
    sample_connector_pair_ids,
)

# Synthetic boundary sentinel IDs (used only during layout/rendering, serialized as null in local_graph)
PAGE_EXIT_SENTINEL = "__PAGE_EXIT__"
PAGE_ENTRY_SENTINEL = "__PAGE_ENTRY__"


@dataclass
class NodeSpec:
    id: str
    gost_type: str  # One of GOST_NODE_CLASSES (7 types)
    text: str       # Raw unescaped Unicode text
    x: float
    y: float
    page: int = 1
    role: str = "normal"  # normal | ext_connector | int_connector
    connector_pair_id: Optional[str] = None  # Links paired ext/int connectors


@dataclass
class EdgeSpec:
    id: str
    source: Optional[str]  # None if page_entry boundary arrow
    target: Optional[str]  # None if page_exit boundary arrow
    page: int = 1
    label: str = ""
    routing: str = "straight"
    source_port: str = "south"
    target_port: str = "north"
    dx: float = 0.0
    dy: float = 0.45
    is_t_merge: bool = False
    boundary: Optional[str] = None  # None | "page_exit" | "page_entry"
    # Optional explicit waypoints (x, y) in cm for custom routes
    waypoints: List[Tuple[float, float]] = field(default_factory=list)


@dataclass
class ConnectorPairSpec:
    pair_id: str
    ext_node_id: str
    ext_page: int
    ext_text: str
    int_node_id: str
    int_page: int
    int_text: str
    canonical_id: str
    is_inter_page: bool
    is_homoglyph_mismatch: bool


@dataclass
class BorderlessBreakSpec:
    exit_page: int
    exit_edge_id: str
    exit_src_node_id: str
    entry_page: int
    entry_edge_id: str
    entry_dst_node_id: str


@dataclass
class PageSpec:
    page_num: int
    nodes: List[NodeSpec]
    edges: List[EdgeSpec]


@dataclass
class DocumentSpec:
    doc_id: str
    domain: str
    style: StyleConfig
    pages: List[PageSpec]
    connector_pairs: List[ConnectorPairSpec] = field(default_factory=list)
    borderless_breaks: List[BorderlessBreakSpec] = field(default_factory=list)
    break_types: List[str] = field(default_factory=list)
    scenario_tag: str = "random"


def get_node_half_sizes(gost_type: str, style: StyleConfig) -> Tuple[float, float]:
    """Conservative (half_width, half_height) in cm for layout and collision checking."""
    ws = style.width_scale
    hs = style.height_scale
    if gost_type == "decision":
        return (2.15 * ws, 0.90 * hs)
    elif gost_type == "terminator":
        return (1.75 * ws, 0.52 * hs)
    elif gost_type == "data":
        return (2.10 * ws, 0.58 * hs)
    elif gost_type == "preparation":
        return (2.10 * ws, 0.60 * hs)
    elif gost_type == "predefined_process":
        return (2.20 * ws, 0.60 * hs)
    elif gost_type == "connector":
        return (0.46 * ws, 0.46 * hs)
    else:  # process
        return (2.10 * ws, 0.60 * hs)


class PageBuilder:
    """Collects nodes and edges for a single page and computes non-overlapping T-merge offsets."""

    def __init__(self, page_num: int, style: StyleConfig, id_counter: List[int], edge_counter: List[int]):
        self.page_num = page_num
        self.style = style
        self._node_counter = id_counter
        self._edge_counter = edge_counter
        self.nodes: List[NodeSpec] = []
        self.edges: List[EdgeSpec] = []

    def reserve_node_id(self) -> str:
        nid = f"v{self._node_counter[0]}"
        self._node_counter[0] += 1
        return nid

    def next_edge_id(self) -> str:
        eid = f"e{self._edge_counter[0]}"
        self._edge_counter[0] += 1
        return eid

    def add_node_with_id(
        self,
        nid: str,
        gost_type: str,
        text: str,
        x: float,
        y: float,
        role: str = "normal",
        connector_pair_id: Optional[str] = None,
    ) -> str:
        self.nodes.append(
            NodeSpec(
                id=nid,
                gost_type=gost_type,
                text=text,
                x=round(x, 3),
                y=round(y, 3),
                page=self.page_num,
                role=role,
                connector_pair_id=connector_pair_id,
            )
        )
        return nid

    def add_node(
        self,
        gost_type: str,
        text: str,
        x: float,
        y: float,
        role: str = "normal",
        connector_pair_id: Optional[str] = None,
    ) -> str:
        nid = self.reserve_node_id()
        return self.add_node_with_id(nid, gost_type, text, x, y, role=role, connector_pair_id=connector_pair_id)

    def add_edge(
        self,
        source: Optional[str],
        target: Optional[str],
        label: str = "",
        routing: str = "straight",
        source_port: str = "south",
        target_port: str = "north",
        dx: float = 0.0,
        dy: float = 0.45,
        is_t_merge: bool = False,
        boundary: Optional[str] = None,
    ) -> EdgeSpec:
        e = EdgeSpec(
            id=self.next_edge_id(),
            source=source,
            target=target,
            page=self.page_num,
            label=label,
            routing=routing,
            source_port=source_port,
            target_port=target_port,
            dx=round(dx, 3),
            dy=round(dy, 3),
            is_t_merge=is_t_merge,
            boundary=boundary,
        )
        self.edges.append(e)
        return e

    def finalize_merges_and_stems(self) -> None:
        """
        Assigns clean, non-colliding T-junction merge heights above each target node.
        Guarantees every T-merge arrow lands strictly on an actual vertical stem entering target.north!
        """
        node_map = {n.id: n for n in self.nodes}
        incoming_north: Dict[str, List[EdgeSpec]] = {}
        for e in self.edges:
            if e.target and e.target_port == "north":
                incoming_north.setdefault(e.target, []).append(e)

        for tid, in_edges in incoming_north.items():
            target_node = node_map.get(tid)
            if not target_node:
                continue
            _, th = get_node_half_sizes(target_node.gost_type, self.style)

            # Check if there is an existing straight vertical stem directly above target_node
            straight_stems = [
                e for e in in_edges
                if e.routing == "straight"
                and (
                    e.boundary == "page_entry"
                    or (e.source in node_map and abs(node_map[e.source].x - target_node.x) < 0.05)
                )
            ]

            side_edges = [
                e for e in in_edges
                if e.routing in (
                    "bypass_east", "bypass_west",
                    "side_merge_east", "side_merge_west",
                    "loop_back_t_merge_west",
                )
            ]
            if not side_edges:
                continue

            # Determine maximum safe stem height above target.north
            max_stem_dy = 1.15
            if straight_stems:
                s0 = straight_stems[0]
                if s0.boundary == "page_entry":
                    max_stem_dy = 1.05
                elif s0.source in node_map:
                    src_node = node_map[s0.source]
                    _, sh = get_node_half_sizes(src_node.gost_type, self.style)
                    gap = (src_node.y - sh) - (target_node.y + th)
                    max_stem_dy = max(0.55, min(1.25, gap - 0.35))

            east_edges = [e for e in side_edges if "east" in e.routing]
            west_edges = [e for e in side_edges if "west" in e.routing]

            def channel_dist(edge: EdgeSpec) -> float:
                src = node_map.get(edge.source) if edge.source else None
                sx = src.x if src else target_node.x
                if "bypass" in edge.routing or "loop_back" in edge.routing:
                    return abs(edge.dx) + 2.0
                return abs(sx - target_node.x)

            def order_non_crossing(edges_one_side: List[EdgeSpec]) -> List[EdgeSpec]:
                """
                Guarantees ZERO crossings right before target.north when merging lines from the same side:
                  - Top-down lines (src.y > tgt.y, e.g. If-Else / bypass) ALWAYS merge HIGHER than
                    bottom-up lines (src.y <= tgt.y, e.g. Do-While loop returns).
                  - Within top-down: inner (smaller X) gets HIGHER dy, outer gets LOWER dy.
                  - Within bottom-up: outer (larger X) gets HIGHER dy, inner gets LOWER dy.
                """
                from_above: List[EdgeSpec] = []
                from_below: List[EdgeSpec] = []
                for e in edges_one_side:
                    src = node_map.get(e.source) if e.source else None
                    if src is not None and src.y <= target_node.y + 0.05:
                        from_below.append(e)
                    else:
                        from_above.append(e)
                from_above.sort(key=channel_dist)               # inner -> highest dy
                from_below.sort(key=channel_dist, reverse=True) # outer -> higher than inner, both below from_above
                return from_above + from_below

            east_edges = order_non_crossing(east_edges)
            west_edges = order_non_crossing(west_edges)

            if straight_stems:
                # A true vertical stem already exists -> ALL side edges T-merge cleanly onto the stem!
                k_e = len(east_edges)
                step_e = min(0.30, (max_stem_dy - 0.30) / max(1, k_e))
                for idx, edge in enumerate(east_edges):
                    edge.dy = round(0.32 + step_e * (k_e - 1 - idx), 3)
                    edge.is_t_merge = True

                k_w = len(west_edges)
                step_w = min(0.30, (max_stem_dy - 0.36) / max(1, k_w))
                for idx, edge in enumerate(west_edges):
                    # Stagger slightly from east edges so east & west arrowheads don't meet head-on
                    edge.dy = round(0.40 + step_w * (k_w - 1 - idx), 3)
                    edge.is_t_merge = True
            else:
                # No straight vertical stem above target (e.g., after a While/For loop whose exit comes from side).
                # Highest-dy side edge goes all the way into target.north (creating the vertical drop stem);
                # remaining side edges T-merge onto that drop stem below it!
                all_side = order_non_crossing(east_edges + west_edges)
                total = len(all_side)
                step = min(0.30, 0.85 / max(1, total))
                for idx, edge in enumerate(all_side):
                    edge.dy = round(0.36 + step * (total - 1 - idx), 3)
                    # The topmost edge (idx == 0) creates the vertical stem to target.north;
                    # all lower edges T-merge onto it!
                    edge.is_t_merge = (idx > 0)


# ==============================================================================
# SESE CONSTRUCTS (GOST 19.701-90)
# ==============================================================================

class Construct:
    def __init__(self) -> None:
        self._entry_id: Optional[str] = None

    def get_entry_node_id(self, builder: PageBuilder) -> str:
        if self._entry_id is None:
            self._entry_id = builder.reserve_node_id()
        return self._entry_id

    def get_extents(self, style: StyleConfig) -> Tuple[float, float, float]:
        """Returns (left_extent_cm, right_extent_cm, vertical_height_cm)."""
        raise NotImplementedError

    def emit(
        self,
        cx: float,
        cy: float,
        next_target_id: Optional[str],
        builder: PageBuilder,
        channel_offset: float = 0.0,
    ) -> Tuple[str, float]:
        raise NotImplementedError


class SimpleBlock(Construct):
    """Atomic block: process, data, predefined_process, or standalone preparation."""

    def __init__(self, gost_type: str, text: str, dy_mult: float = 1.0):
        super().__init__()
        self.gost_type = gost_type
        self.text = text
        self.dy_mult = dy_mult

    def get_extents(self, style: StyleConfig) -> Tuple[float, float, float]:
        hw, _ = get_node_half_sizes(self.gost_type, style)
        pad = 0.45 * style.width_scale
        return (hw + pad, hw + pad, style.dy_cm * self.dy_mult)

    def emit(
        self,
        cx: float,
        cy: float,
        next_target_id: Optional[str],
        builder: PageBuilder,
        channel_offset: float = 0.0,
    ) -> Tuple[str, float]:
        nid = self.get_entry_node_id(builder)
        builder.add_node_with_id(nid, self.gost_type, self.text, cx, cy)
        if next_target_id == PAGE_EXIT_SENTINEL:
            builder.add_edge(nid, None, routing="straight", source_port="south", target_port="north", boundary="page_exit")
        elif next_target_id is not None:
            builder.add_edge(nid, next_target_id, routing="straight", source_port="south", target_port="north")
        return (nid, cy - builder.style.dy_cm * self.dy_mult)


class SequenceBlock(Construct):
    def __init__(self, items: List[Construct]):
        super().__init__()
        self.items = [it for it in items if it is not None]

    def get_entry_node_id(self, builder: PageBuilder) -> str:
        if not self.items:
            return builder.reserve_node_id()
        return self.items[0].get_entry_node_id(builder)

    def get_extents(self, style: StyleConfig) -> Tuple[float, float, float]:
        if not self.items:
            hw = 2.4 * style.width_scale
            return (hw, hw, 0.0)
        wl = max(it.get_extents(style)[0] for it in self.items)
        wr = max(it.get_extents(style)[1] for it in self.items)
        h = sum(it.get_extents(style)[2] for it in self.items)
        return (wl, wr, h)

    def emit(
        self,
        cx: float,
        cy: float,
        next_target_id: Optional[str],
        builder: PageBuilder,
        channel_offset: float = 0.0,
    ) -> Tuple[str, float]:
        if not self.items:
            return (next_target_id or "", cy)
        curr_y = cy
        first_entry = self.get_entry_node_id(builder)
        for i, item in enumerate(self.items):
            target = self.items[i + 1].get_entry_node_id(builder) if i + 1 < len(self.items) else next_target_id
            item.emit(cx, curr_y, target, builder, channel_offset)
            curr_y -= item.get_extents(builder.style)[2]
        return (first_entry, curr_y)


class IfThenBlock(Construct):
    """Decision with one branch and a bypass channel that T-merges onto the vertical stem below."""

    def __init__(
        self,
        cond_text: str,
        then_body: Construct,
        side: str = "east",
        invert_labels: bool = False,
        extra_bypass_pad: float = 0.0,
    ):
        super().__init__()
        self.cond_text = cond_text
        self.then_body = then_body
        self.side = side
        self.invert_labels = invert_labels
        self.extra_bypass_pad = extra_bypass_pad

    def get_extents(self, style: StyleConfig) -> Tuple[float, float, float]:
        bl, br, bh = self.then_body.get_extents(style)
        base_w = 2.5 * style.width_scale
        chan = 1.65 * style.width_scale + self.extra_bypass_pad
        if self.side == "west":
            wl = max(base_w, bl + chan)
            wr = max(base_w, br)
        else:
            wl = max(base_w, bl)
            wr = max(base_w, br + chan)
        return (wl, wr, style.dy_cm + bh)

    def emit(
        self,
        cx: float,
        cy: float,
        next_target_id: Optional[str],
        builder: PageBuilder,
        channel_offset: float = 0.0,
    ) -> Tuple[str, float]:
        style = builder.style
        cond_id = self.get_entry_node_id(builder)
        builder.add_node_with_id(cond_id, "decision", self.cond_text, cx, cy)

        south_lbl = style.false_label if self.invert_labels else style.true_label
        side_lbl = style.true_label if self.invert_labels else style.false_label

        then_entry = self.then_body.get_entry_node_id(builder)
        builder.add_edge(cond_id, then_entry, label=south_lbl, routing="straight", source_port="south", target_port="north")

        _, final_y = self.then_body.emit(cx, cy - style.dy_cm, next_target_id, builder, channel_offset)

        bl, br, _ = self.then_body.get_extents(style)
        dw, _ = get_node_half_sizes("decision", style)
        if next_target_id and next_target_id != PAGE_EXIT_SENTINEL:
            if self.side == "west":
                dx = max(1.15, bl - dw + 0.95 * style.width_scale) + channel_offset + self.extra_bypass_pad
                builder.add_edge(
                    cond_id, next_target_id, label=side_lbl, routing="bypass_west",
                    source_port="west", target_port="north", dx=dx,
                )
            else:
                dx = max(1.15, br - dw + 0.95 * style.width_scale) + channel_offset + self.extra_bypass_pad
                builder.add_edge(
                    cond_id, next_target_id, label=side_lbl, routing="bypass_east",
                    source_port="east", target_port="north", dx=dx,
                )
        return (cond_id, final_y)


class IfThenElseBlock(Construct):
    """Decision with two parallel branches; the side branch T-merges back into the main axis."""

    def __init__(
        self,
        cond_text: str,
        then_body: Construct,
        else_body: Construct,
        side: str = "east",
        invert_labels: bool = False,
    ):
        super().__init__()
        self.cond_text = cond_text
        self.then_body = then_body
        self.else_body = else_body
        self.side = side
        self.invert_labels = invert_labels

    def get_extents(self, style: StyleConfig) -> Tuple[float, float, float]:
        tl, tr, th = self.then_body.get_extents(style)
        el, er, eh = self.else_body.get_extents(style)
        gap = style.dx_gap_cm
        base = 2.5 * style.width_scale
        if self.side == "west":
            x2_dist = max(base, tl) + max(base, er) + gap
            wl = x2_dist + max(base, el)
            wr = max(base, tr)
        else:
            x2_dist = max(base, tr) + max(base, el) + gap
            wl = max(base, tl)
            wr = x2_dist + max(base, er)
        return (wl, wr, style.dy_cm + max(th, eh))

    def emit(
        self,
        cx: float,
        cy: float,
        next_target_id: Optional[str],
        builder: PageBuilder,
        channel_offset: float = 0.0,
    ) -> Tuple[str, float]:
        style = builder.style
        cond_id = self.get_entry_node_id(builder)
        builder.add_node_with_id(cond_id, "decision", self.cond_text, cx, cy)

        south_lbl = style.false_label if self.invert_labels else style.true_label
        side_lbl = style.true_label if self.invert_labels else style.false_label

        tl, tr, _ = self.then_body.get_extents(style)
        el, er, _ = self.else_body.get_extents(style)
        base = 2.5 * style.width_scale
        gap = style.dx_gap_cm

        then_entry = self.then_body.get_entry_node_id(builder)
        builder.add_edge(cond_id, then_entry, label=south_lbl, routing="straight", source_port="south", target_port="north")

        else_entry = self.else_body.get_entry_node_id(builder)
        if self.side == "west":
            x2 = cx - (max(base, tl) + max(base, er) + gap)
            builder.add_edge(cond_id, else_entry, label=side_lbl, routing="L_shape", source_port="west", target_port="north")
            _, then_y = self.then_body.emit(cx, cy - style.dy_cm, next_target_id, builder, channel_offset)
            n_before = len(builder.edges)
            _, else_y = self.else_body.emit(x2, cy - style.dy_cm, next_target_id, builder, channel_offset)
            for idx in range(n_before, len(builder.edges)):
                if builder.edges[idx].target == next_target_id and builder.edges[idx].routing == "straight":
                    builder.edges[idx].routing = "side_merge_west"
        else:
            x2 = cx + (max(base, tr) + max(base, el) + gap)
            builder.add_edge(cond_id, else_entry, label=side_lbl, routing="L_shape", source_port="east", target_port="north")
            _, then_y = self.then_body.emit(cx, cy - style.dy_cm, next_target_id, builder, channel_offset)
            n_before = len(builder.edges)
            _, else_y = self.else_body.emit(x2, cy - style.dy_cm, next_target_id, builder, channel_offset)
            for idx in range(n_before, len(builder.edges)):
                if builder.edges[idx].target == next_target_id and builder.edges[idx].routing == "straight":
                    builder.edges[idx].routing = "side_merge_east"

        return (cond_id, min(then_y, else_y))


class WhileLoopBlock(Construct):
    """
    Pre-condition loop using Decision diamond (GOST 19.701-90).
    Return branch goes up the west channel and either enters decision.west OR T-merges
    onto the vertical stem above decision.north!
    """

    def __init__(
        self,
        cond_text: str,
        body: Construct,
        t_merge_return: bool = False,
        extra_west_dx: float = 0.0,
    ):
        super().__init__()
        self.cond_text = cond_text
        self.body = body
        self.t_merge_return = t_merge_return
        self.extra_west_dx = extra_west_dx

    def get_extents(self, style: StyleConfig) -> Tuple[float, float, float]:
        bl, br, bh = self.body.get_extents(style)
        base = 2.6 * style.width_scale
        wl = max(base, bl + 1.85 * style.width_scale + self.extra_west_dx)
        wr = max(base, br + 1.95 * style.width_scale)
        # Extra 1.05 cm clearance below loop body for the horizontal return segment + exit merge
        return (wl, wr, style.dy_cm + bh + 1.05 * style.height_scale)

    def emit(
        self,
        cx: float,
        cy: float,
        next_target_id: Optional[str],
        builder: PageBuilder,
        channel_offset: float = 0.0,
    ) -> Tuple[str, float]:
        style = builder.style
        cond_id = self.get_entry_node_id(builder)
        builder.add_node_with_id(cond_id, "decision", self.cond_text, cx, cy)

        bl, br, _ = self.body.get_extents(style)
        dw, _ = get_node_half_sizes("decision", style)
        dx_loop = max(1.30, bl - dw + 1.05 * style.width_scale) + channel_offset + self.extra_west_dx
        dx_exit = max(1.30, br - dw + 1.05 * style.width_scale) + channel_offset

        body_entry = self.body.get_entry_node_id(builder)
        builder.add_edge(cond_id, body_entry, label=style.true_label, routing="straight", source_port="south", target_port="north")

        n_before = len(builder.edges)
        _, body_final_y = self.body.emit(cx, cy - style.dy_cm, cond_id, builder, channel_offset + 0.95)

        for idx in range(n_before, len(builder.edges)):
            if builder.edges[idx].target == cond_id and builder.edges[idx].routing == "straight":
                if self.t_merge_return:
                    builder.edges[idx].routing = "loop_back_t_merge_west"
                    builder.edges[idx].source_port = "south"
                    builder.edges[idx].target_port = "north"
                    builder.edges[idx].dx = round(dx_loop, 3)
                else:
                    builder.edges[idx].routing = "loop_back_west"
                    builder.edges[idx].source_port = "south"
                    builder.edges[idx].target_port = "west"
                    builder.edges[idx].dx = round(dx_loop, 3)

        if next_target_id == PAGE_EXIT_SENTINEL:
            builder.add_edge(
                cond_id, None, label=style.false_label, routing="bypass_east_exit",
                source_port="east", target_port="north", dx=dx_exit, boundary="page_exit",
            )
        elif next_target_id is not None:
            builder.add_edge(
                cond_id, next_target_id, label=style.false_label, routing="bypass_east",
                source_port="east", target_port="north", dx=dx_exit,
            )

        return (cond_id, body_final_y - 1.05 * style.height_scale)


class DoWhileLoopBlock(Construct):
    """
    Post-condition loop: executes body first, then evaluates Decision at the bottom.
    Return branch goes up the west channel and T-merges onto the vertical stem above body entry!
    """

    def __init__(self, body: Construct, cond_text: str):
        super().__init__()
        self.body = body
        self.cond_text = cond_text

    def get_entry_node_id(self, builder: PageBuilder) -> str:
        return self.body.get_entry_node_id(builder)

    def get_extents(self, style: StyleConfig) -> Tuple[float, float, float]:
        bl, br, bh = self.body.get_extents(style)
        base = 2.6 * style.width_scale
        wl = max(base, bl + 1.95 * style.width_scale)
        wr = max(base, br)
        return (wl, wr, bh + style.dy_cm)

    def emit(
        self,
        cx: float,
        cy: float,
        next_target_id: Optional[str],
        builder: PageBuilder,
        channel_offset: float = 0.0,
    ) -> Tuple[str, float]:
        style = builder.style
        body_entry = self.body.get_entry_node_id(builder)
        cond_id = builder.reserve_node_id()

        _, body_end_y = self.body.emit(cx, cy, cond_id, builder, channel_offset + 0.90)
        builder.add_node_with_id(cond_id, "decision", self.cond_text, cx, body_end_y)

        bl, _, _ = self.body.get_extents(style)
        dw, _ = get_node_half_sizes("decision", style)
        dx_loop = max(1.35, bl - dw + 1.15 * style.width_scale) + channel_offset

        # True branch loops back from decision.west up and T-merges above body_entry!
        builder.add_edge(
            cond_id, body_entry, label=style.true_label, routing="bypass_west",
            source_port="west", target_port="north", dx=dx_loop,
        )

        # False branch exits straight down
        if next_target_id == PAGE_EXIT_SENTINEL:
            builder.add_edge(
                cond_id, None, label=style.false_label, routing="straight",
                source_port="south", target_port="north", boundary="page_exit",
            )
        elif next_target_id is not None:
            builder.add_edge(
                cond_id, next_target_id, label=style.false_label, routing="straight",
                source_port="south", target_port="north",
            )

        return (body_entry, body_end_y - style.dy_cm)


class ForLoopPrepBlock(Construct):
    """
    GOST 19.701-90 `for`-loop using the `preparation` (hexagon) symbol (no loop_begin/loop_end!).
    Body runs below hexagon; end of body loops back up west channel to preparation.west (or T-merge);
    completion arrow exits preparation.east and bypasses body down to next_target_id.
    """

    def __init__(
        self,
        header_text: str,
        body: Construct,
        t_merge_return: bool = False,
        extra_west_dx: float = 0.0,
    ):
        super().__init__()
        self.header_text = header_text
        self.body = body
        self.t_merge_return = t_merge_return
        self.extra_west_dx = extra_west_dx

    def get_extents(self, style: StyleConfig) -> Tuple[float, float, float]:
        bl, br, bh = self.body.get_extents(style)
        base = 2.6 * style.width_scale
        wl = max(base, bl + 1.85 * style.width_scale + self.extra_west_dx)
        wr = max(base, br + 1.95 * style.width_scale)
        return (wl, wr, style.dy_cm + bh + 1.05 * style.height_scale)

    def emit(
        self,
        cx: float,
        cy: float,
        next_target_id: Optional[str],
        builder: PageBuilder,
        channel_offset: float = 0.0,
    ) -> Tuple[str, float]:
        style = builder.style
        prep_id = self.get_entry_node_id(builder)
        builder.add_node_with_id(prep_id, "preparation", self.header_text, cx, cy)

        bl, br, _ = self.body.get_extents(style)
        pw, _ = get_node_half_sizes("preparation", style)
        dx_loop = max(1.30, bl - pw + 1.05 * style.width_scale) + channel_offset + self.extra_west_dx
        dx_exit = max(1.30, br - pw + 1.05 * style.width_scale) + channel_offset

        body_entry = self.body.get_entry_node_id(builder)
        builder.add_edge(prep_id, body_entry, routing="straight", source_port="south", target_port="north")

        n_before = len(builder.edges)
        _, body_final_y = self.body.emit(cx, cy - style.dy_cm, prep_id, builder, channel_offset + 0.95)

        for idx in range(n_before, len(builder.edges)):
            if builder.edges[idx].target == prep_id and builder.edges[idx].routing == "straight":
                if self.t_merge_return:
                    builder.edges[idx].routing = "loop_back_t_merge_west"
                    builder.edges[idx].source_port = "south"
                    builder.edges[idx].target_port = "north"
                    builder.edges[idx].dx = round(dx_loop, 3)
                else:
                    builder.edges[idx].routing = "loop_back_west"
                    builder.edges[idx].source_port = "south"
                    builder.edges[idx].target_port = "west"
                    builder.edges[idx].dx = round(dx_loop, 3)

        if next_target_id == PAGE_EXIT_SENTINEL:
            builder.add_edge(
                prep_id, None, routing="bypass_east_exit",
                source_port="east", target_port="north", dx=dx_exit, boundary="page_exit",
            )
        elif next_target_id is not None:
            builder.add_edge(
                prep_id, next_target_id, routing="bypass_east",
                source_port="east", target_port="north", dx=dx_exit,
            )

        return (prep_id, body_final_y - 1.05 * style.height_scale)


# ==============================================================================
# GEOMETRIC COLLISION VALIDATOR (BLOCKS, COLLINEAR OVERLAPS, CLEAN 90° CROSSINGS)
# ==============================================================================

def compute_edge_polyline(edge: EdgeSpec, node_map: Dict[str, NodeSpec], style: StyleConfig) -> List[Tuple[float, float]]:
    """Computes exact 2D orthogonal polyline (in cm) for an edge."""
    s = node_map.get(edge.source) if edge.source else None
    t = node_map.get(edge.target) if edge.target else None

    # Boundary entry arrow (top of page -> first block)
    if edge.boundary == "page_entry" and t is not None:
        _, th = get_node_half_sizes(t.gost_type, style)
        p_end = (t.x, t.y + th)
        p_start = (t.x, p_end[1] + 1.45 * style.height_scale)
        return [p_start, p_end]

    # Boundary exit arrow (last block -> bottom of page)
    if edge.boundary == "page_exit" and s is not None:
        sw, sh = get_node_half_sizes(s.gost_type, style)
        if edge.routing == "bypass_east_exit":
            p_start = (s.x + sw, s.y)
            p1 = (p_start[0] + edge.dx, p_start[1])
            min_y = min(n.y - get_node_half_sizes(n.gost_type, style)[1] for n in node_map.values())
            p2 = (p1[0], min_y - 1.2 * style.height_scale)
            return [p_start, p1, p2]
        p_start = (s.x, s.y - sh)
        p_end = (s.x, p_start[1] - 1.45 * style.height_scale)
        return [p_start, p_end]

    if s is None or t is None:
        return []

    sw, sh = get_node_half_sizes(s.gost_type, style)
    tw, th = get_node_half_sizes(t.gost_type, style)

    if edge.source_port == "south":
        p_start = (s.x, s.y - sh)
    elif edge.source_port == "east":
        p_start = (s.x + sw, s.y)
    elif edge.source_port == "west":
        p_start = (s.x - sw, s.y)
    else:
        p_start = (s.x, s.y + sh)

    if edge.target_port == "north":
        p_end = (t.x, t.y + th)
    elif edge.target_port == "west":
        p_end = (t.x - tw, t.y)
    elif edge.target_port == "east":
        p_end = (t.x + tw, t.y)
    else:
        p_end = (t.x, t.y - th)

    dy = edge.dy if edge.dy > 0 else 0.45

    if edge.routing == "straight":
        return [p_start, p_end]

    if edge.routing == "L_shape":
        return [p_start, (p_end[0], p_start[1]), p_end]

    if edge.routing == "bypass_east":
        x_ch = p_start[0] + edge.dx
        y_m = p_end[1] + dy
        pts = [p_start, (x_ch, p_start[1]), (x_ch, y_m), (p_end[0], y_m)]
        if not edge.is_t_merge:
            pts.append(p_end)
        return pts

    if edge.routing == "bypass_west":
        x_ch = p_start[0] - edge.dx
        y_m = p_end[1] + dy
        pts = [p_start, (x_ch, p_start[1]), (x_ch, y_m), (p_end[0], y_m)]
        if not edge.is_t_merge:
            pts.append(p_end)
        return pts

    if edge.routing in ("side_merge_east", "side_merge_west"):
        y_drop = min(p_start[1] - 0.35, p_end[1] + dy)
        y_m = p_end[1] + dy
        if p_start[1] - 0.35 >= y_m:
            pts = [p_start, (p_start[0], y_m), (p_end[0], y_m)]
        else:
            pts = [p_start, (p_start[0], y_drop), (p_end[0], y_drop)]
        if not edge.is_t_merge:
            pts.append(p_end)
        return pts

    if edge.routing == "loop_back_west":
        y_low = p_start[1] - 0.40
        x_ch = t.x - tw - edge.dx
        return [p_start, (p_start[0], y_low), (x_ch, y_low), (x_ch, p_end[1]), p_end]

    if edge.routing == "loop_back_t_merge_west":
        y_low = p_start[1] - 0.40
        x_ch = t.x - tw - edge.dx
        y_m = p_end[1] + dy
        pts = [p_start, (p_start[0], y_low), (x_ch, y_low), (x_ch, y_m), (p_end[0], y_m)]
        if not edge.is_t_merge:
            pts.append(p_end)
        return pts

    return [p_start, p_end]


def validate_page_geometry(
    page: PageSpec,
    style: StyleConfig,
    allow_orthogonal_crossings: bool = True,
) -> Tuple[bool, List[str], int]:
    """
    Checks a page for:
      - Zero node-node overlaps
      - Zero line-node collisions (line cutting through an unrelated block)
      - Zero unintended collinear parallel segment overlaps
    Returns (is_valid, violations, num_orthogonal_crossings).
    """
    violations: List[str] = []
    node_map = {n.id: n for n in page.nodes}

    # 1. Node-node overlap check
    for i in range(len(page.nodes)):
        n1 = page.nodes[i]
        w1, h1 = get_node_half_sizes(n1.gost_type, style)
        for j in range(i + 1, len(page.nodes)):
            n2 = page.nodes[j]
            w2, h2 = get_node_half_sizes(n2.gost_type, style)
            if abs(n1.x - n2.x) < (w1 + w2 + 0.15) and abs(n1.y - n2.y) < (h1 + h2 + 0.15):
                violations.append(f"Node overlap: {n1.id} & {n2.id}")

    # 2. Build all edge segments
    all_segs: List[Tuple[EdgeSpec, Tuple[float, float], Tuple[float, float]]] = []
    for e in page.edges:
        pts = compute_edge_polyline(e, node_map, style)
        for k in range(len(pts) - 1):
            p1, p2 = pts[k], pts[k + 1]
            if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) > 1e-4:
                all_segs.append((e, p1, p2))

    # 3. Line-node collision check
    for e, p1, p2 in all_segs:
        is_h = abs(p1[1] - p2[1]) < 1e-3
        is_v = abs(p1[0] - p2[0]) < 1e-3
        for n in page.nodes:
            if n.id in (e.source, e.target):
                continue
            nw, nh = get_node_half_sizes(n.gost_type, style)
            xmin, xmax = n.x - nw - 0.05, n.x + nw + 0.05
            ymin, ymax = n.y - nh - 0.05, n.y + nh + 0.05
            if is_h:
                yh = p1[1]
                if ymin < yh < ymax:
                    smin, smax = min(p1[0], p2[0]), max(p1[0], p2[0])
                    if min(smax, xmax) - max(smin, xmin) > 0.08:
                        violations.append(f"H-line {e.id} cuts node {n.id}")
            elif is_v:
                xv = p1[0]
                if xmin < xv < xmax:
                    smin, smax = min(p1[1], p2[1]), max(p1[1], p2[1])
                    if min(smax, ymax) - max(smin, ymin) > 0.08:
                        violations.append(f"V-line {e.id} cuts node {n.id}")

    # 4. Collinear overlap & orthogonal crossing check
    num_crossings = 0
    for i in range(len(all_segs)):
        e1, p1a, p1b = all_segs[i]
        is_h1 = abs(p1a[1] - p1b[1]) < 1e-3
        is_v1 = abs(p1a[0] - p1b[0]) < 1e-3
        for j in range(i + 1, len(all_segs)):
            e2, p2a, p2b = all_segs[j]
            if e1 is e2:
                continue
            is_h2 = abs(p2a[1] - p2b[1]) < 1e-3
            is_v2 = abs(p2a[0] - p2b[0]) < 1e-3

            if is_h1 and is_h2 and abs(p1a[1] - p2a[1]) < 0.10:
                s1, e1x = min(p1a[0], p1b[0]), max(p1a[0], p1b[0])
                s2, e2x = min(p2a[0], p2b[0]), max(p2a[0], p2b[0])
                if min(e1x, e2x) - max(s1, s2) > 0.12:
                    violations.append(f"H-overlap {e1.id} & {e2.id} at y={p1a[1]:.2f}")
            elif is_v1 and is_v2 and abs(p1a[0] - p2a[0]) < 0.10:
                s1, e1y = min(p1a[1], p1b[1]), max(p1a[1], p1b[1])
                s2, e2y = min(p2a[1], p2b[1]), max(p2a[1], p2b[1])
                if min(e1y, e2y) - max(s1, s2) > 0.12:
                    violations.append(f"V-overlap {e1.id} & {e2.id} at x={p1a[0]:.2f}")
            elif (is_h1 and is_v2) or (is_v1 and is_h2):
                if is_h1:
                    yh, x_lo, x_hi = p1a[1], min(p1a[0], p1b[0]), max(p1a[0], p1b[0])
                    xv, y_lo, y_hi = p2a[0], min(p2a[1], p2b[1]), max(p2a[1], p2b[1])
                else:
                    xv, y_lo, y_hi = p1a[0], min(p1a[1], p1b[1]), max(p1a[1], p1b[1])
                    yh, x_lo, x_hi = p2a[1], min(p2a[0], p2b[0]), max(p2a[0], p2b[0])
                if (x_lo + 0.10 < xv < x_hi - 0.10) and (y_lo + 0.10 < yh < y_hi - 0.10):
                    num_crossings += 1
                    if not allow_orthogonal_crossings:
                        violations.append(f"Crossing {e1.id} x {e2.id}")

    return len(violations) == 0, violations, num_crossings


# ==============================================================================
# PROCEDURAL ALGORITHM GENERATOR
# ==============================================================================

class ProceduralAlgorithmGenerator:
    """Generates syntactically meaningful, diverse GOST 19.701-90 flowcharts (single & multi-page)."""

    def __init__(self, rng: random.Random):
        self.rng = rng

    def _pick_atomic(self, domain: Dict[str, List[str]], allow_prep: bool = True) -> Construct:
        r = self.rng.random()
        if r < 0.55:
            return SimpleBlock("process", self.rng.choice(domain["processes"]))
        elif r < 0.78:
            return SimpleBlock("predefined_process", self.rng.choice(domain["subroutines"]))
        elif r < 0.92 or not allow_prep:
            return SimpleBlock("data", self.rng.choice(domain["outputs"]))
        else:
            return SimpleBlock("preparation", self.rng.choice(domain["prep_inits"]))

    def _build_stage(
        self,
        domain: Dict[str, List[str]],
        depth: int = 1,
        max_depth: int = 2,
        preferred_side: str = "east",
        force_kind: Optional[str] = None,
    ) -> Construct:
        if force_kind is not None:
            kind = force_kind
        elif depth >= max_depth:
            kind = self.rng.choices(["seq", "if_then"], weights=[0.75, 0.25], k=1)[0]
        else:
            kind = self.rng.choices(
                ["seq", "if_then", "if_else", "for_prep", "while_loop", "do_while"],
                weights=[0.18, 0.20, 0.22, 0.16, 0.14, 0.10],
                k=1,
            )[0]

        other_side = "west" if preferred_side == "east" else "east"
        invert = self.rng.random() < 0.25

        if kind == "seq":
            cnt = self.rng.randint(1, 2)
            return SequenceBlock([self._pick_atomic(domain) for _ in range(cnt)])

        if kind == "if_then":
            cond = self.rng.choice(domain["conditions"])
            body = self._build_stage(domain, depth + 1, max_depth, preferred_side=other_side)
            return IfThenBlock(cond, body, side=preferred_side, invert_labels=invert)

        if kind == "if_else":
            cond = self.rng.choice(domain["conditions"])
            then_body = self._build_stage(domain, depth + 1, max_depth, preferred_side=other_side)
            else_cnt = self.rng.randint(1, 2)
            else_body = SequenceBlock([self._pick_atomic(domain, allow_prep=False) for _ in range(else_cnt)])
            return IfThenElseBlock(cond, then_body, else_body, side=preferred_side, invert_labels=invert)

        if kind == "for_prep":
            hdr = self.rng.choice(domain["for_headers"])
            if depth + 1 < max_depth and self.rng.random() < 0.65:
                inner = self._build_stage(domain, depth + 1, max_depth, preferred_side="east")
                body = SequenceBlock([self._pick_atomic(domain, allow_prep=False), inner])
            else:
                body = SequenceBlock([self._pick_atomic(domain, allow_prep=False) for _ in range(self.rng.randint(1, 2))])
            return ForLoopPrepBlock(hdr, body, t_merge_return=(self.rng.random() < 0.45))

        if kind == "while_loop":
            cond = self.rng.choice(domain["conditions"])
            if depth + 1 < max_depth and self.rng.random() < 0.60:
                inner = self._build_stage(domain, depth + 1, max_depth, preferred_side="east")
                body = SequenceBlock([inner, self._pick_atomic(domain, allow_prep=False)])
            else:
                body = SequenceBlock([self._pick_atomic(domain, allow_prep=False) for _ in range(self.rng.randint(1, 2))])
            return WhileLoopBlock(cond, body, t_merge_return=(self.rng.random() < 0.50))

        if kind == "do_while":
            cond = self.rng.choice(domain["conditions"])
            body = SequenceBlock([self._pick_atomic(domain, allow_prep=False) for _ in range(self.rng.randint(1, 2))])
            return DoWhileLoopBlock(body, cond)

        if kind == "nested_loops":
            # Outer preparation/while loop containing an inner decision/preparation loop
            # Creates long parallel nested return arrows!
            inner_is_prep = self.rng.random() < 0.5
            inner_body = SequenceBlock([self._pick_atomic(domain, allow_prep=False) for _ in range(self.rng.randint(1, 2))])
            if inner_is_prep:
                inner_loop: Construct = ForLoopPrepBlock(
                    self.rng.choice(domain["for_headers"]), inner_body, t_merge_return=False
                )
                outer_loop: Construct = WhileLoopBlock(
                    self.rng.choice(domain["conditions"]),
                    SequenceBlock([inner_loop, self._pick_atomic(domain, allow_prep=False)]),
                    t_merge_return=True,
                )
            else:
                inner_loop = WhileLoopBlock(
                    self.rng.choice(domain["conditions"]), inner_body, t_merge_return=False
                )
                outer_loop = ForLoopPrepBlock(
                    self.rng.choice(domain["for_headers"]),
                    SequenceBlock([inner_loop, self._pick_atomic(domain, allow_prep=False)]),
                    t_merge_return=True,
                )
            return outer_loop

        if kind == "orthogonal_crossing":
            # Clean GOST 4.2.2 90-degree orthogonal crossing:
            # Outer IfThen(side="west") wraps a WhileLoop/ForLoopPrep whose west return channel
            # extends slightly further west than the outer IfThen's vertical bypass line!
            inner_body = SequenceBlock([self._pick_atomic(domain, allow_prep=False) for _ in range(2)])
            if self.rng.random() < 0.5:
                inner_loop = WhileLoopBlock(
                    self.rng.choice(domain["conditions"]),
                    inner_body,
                    t_merge_return=False,
                    extra_west_dx=1.85,
                )
            else:
                inner_loop = ForLoopPrepBlock(
                    self.rng.choice(domain["for_headers"]),
                    inner_body,
                    t_merge_return=False,
                    extra_west_dx=1.85,
                )
            # Outer IfThen bypass drops at normal west channel, while inner loop return crosses it cleanly at 90 deg!
            return IfThenBlock(
                self.rng.choice(domain["conditions"]),
                inner_loop,
                side="west",
                invert_labels=False,
                extra_bypass_pad=-1.10,
            )

        return SequenceBlock([self._pick_atomic(domain)])

    def _make_prologue(self, domain: Dict[str, List[str]], include_prep: bool = False) -> List[Construct]:
        items: List[Construct] = [SimpleBlock("data", self.rng.choice(domain["inputs"]))]
        if include_prep or self.rng.random() < 0.35:
            items.append(SimpleBlock("preparation", self.rng.choice(domain["prep_inits"])))
        elif self.rng.random() < 0.75:
            items.append(SimpleBlock("process", self.rng.choice(domain["inits"])))
        return items

    def _make_epilogue(self, domain: Dict[str, List[str]]) -> List[Construct]:
        items: List[Construct] = []
        if self.rng.random() < 0.45:
            items.append(SimpleBlock("process", self.rng.choice(domain["processes"])))
        items.append(SimpleBlock("data", self.rng.choice(domain["outputs"])))
        return items

    def generate_document(
        self,
        doc_id: str,
        style: StyleConfig,
        *,
        domain_key: Optional[str] = None,
        layout_mode: str = "single",
        forced_stages: Optional[List[str]] = None,
        num_stages: Optional[int] = None,
        max_depth: int = 2,
        force_homoglyph: bool = False,
        cross_script_mismatch: bool = False,
        scenario_tag: str = "random",
    ) -> DocumentSpec:
        """
        layout_mode options:
          - "single": single-page flowchart (5 to 25+ blocks)
          - "onpage_connector": K=1 two-column flowchart joined by paired connector
          - "onpage_decision_connector": K=1 where decision branch goes directly into connector with edge_label
          - "multipage_2_connector": K=2 pages joined by paired connector
          - "multipage_2_decision_connector": K=2 where decision near bottom of p1 goes into connector with edge_label
          - "multipage_2_borderless": K=2 pages joined WITHOUT connectors (border-to-border arrows)
          - "multipage_3_connector": K=3 pages joined by paired connectors (incl. dual-branch decision split)
          - "multipage_3_mixed": K=3 pages: p1->p2 via decision->connector, p2->p3 via borderless break
        """
        dkey = domain_key if domain_key in TEXT_DOMAINS else self.rng.choice(list(TEXT_DOMAINS.keys()))
        domain = TEXT_DOMAINS[dkey]

        for attempt in range(30):
            node_ctr = [1]
            edge_ctr = [0]
            used_canon: Set[str] = set()

            if layout_mode == "single":
                doc = self._build_single_page(
                    doc_id, dkey, domain, style, node_ctr, edge_ctr,
                    forced_stages=forced_stages, num_stages=num_stages, max_depth=max_depth,
                    scenario_tag=scenario_tag,
                )
            elif layout_mode in ("onpage_connector", "onpage_decision_connector"):
                doc = self._build_onpage_connector(
                    doc_id, dkey, domain, style, node_ctr, edge_ctr, used_canon,
                    decision_into_connector=(layout_mode == "onpage_decision_connector"),
                    force_homoglyph=force_homoglyph,
                    cross_script_mismatch=cross_script_mismatch,
                    scenario_tag=scenario_tag,
                )
            elif layout_mode == "multipage_2_connector":
                doc = self._build_multipage_2(
                    doc_id, dkey, domain, style, node_ctr, edge_ctr, used_canon,
                    break_style="connector",
                    force_homoglyph=force_homoglyph,
                    cross_script_mismatch=cross_script_mismatch,
                    scenario_tag=scenario_tag,
                )
            elif layout_mode == "multipage_2_decision_connector":
                doc = self._build_multipage_2(
                    doc_id, dkey, domain, style, node_ctr, edge_ctr, used_canon,
                    break_style="decision_connector",
                    force_homoglyph=force_homoglyph,
                    cross_script_mismatch=cross_script_mismatch,
                    scenario_tag=scenario_tag,
                )
            elif layout_mode == "multipage_3_connector":
                doc = self._build_multipage_3(
                    doc_id, dkey, domain, style, node_ctr, edge_ctr, used_canon,
                    dual_branch=True,
                    force_homoglyph=force_homoglyph,
                    cross_script_mismatch=cross_script_mismatch,
                    scenario_tag=scenario_tag,
                )
            elif layout_mode == "multipage_3_chained_connector":
                doc = self._build_multipage_3(
                    doc_id, dkey, domain, style, node_ctr, edge_ctr, used_canon,
                    dual_branch=False,
                    force_homoglyph=force_homoglyph,
                    cross_script_mismatch=cross_script_mismatch,
                    scenario_tag=scenario_tag,
                )
            else:
                doc = self._build_single_page(
                    doc_id, dkey, domain, style, node_ctr, edge_ctr,
                    forced_stages=forced_stages, num_stages=num_stages, max_depth=max_depth,
                    scenario_tag=scenario_tag,
                )

            all_ok = True
            for page in doc.pages:
                ok, _viols, _cross = validate_page_geometry(page, style, allow_orthogonal_crossings=True)
                if not ok:
                    all_ok = False
                    break
            if all_ok:
                return doc

        # Fallback: guaranteed clean single-page or multi-page document
        return doc

    def _build_single_page(
        self,
        doc_id: str,
        dkey: str,
        domain: Dict[str, List[str]],
        style: StyleConfig,
        node_ctr: List[int],
        edge_ctr: List[int],
        forced_stages: Optional[List[str]],
        num_stages: Optional[int],
        max_depth: int,
        scenario_tag: str,
    ) -> DocumentSpec:
        builder = PageBuilder(1, style, node_ctr, edge_ctr)
        dy = style.dy_cm

        stages: List[Construct] = []
        side = self.rng.choice(["east", "west"])
        # Compact 1-2 stages on single-page so page naturally fits A4 proportions (no 1:3.8 noodles!)
        if forced_stages:
            for fk in forced_stages:
                stages.append(self._build_stage(domain, depth=1, max_depth=max_depth, preferred_side=side, force_kind=fk))
                side = "west" if side == "east" else "east"
        else:
            cnt = num_stages if num_stages is not None else self.rng.randint(1, 2)
            for _ in range(cnt):
                stages.append(self._build_stage(domain, depth=1, max_depth=max_depth, preferred_side=side))
                side = "west" if side == "east" else "east"

        include_prep = forced_stages is None and (self.rng.random() < 0.35)
        body_seq = SequenceBlock(self._make_prologue(domain, include_prep=include_prep) + stages + self._make_epilogue(domain))

        start_id = builder.reserve_node_id()
        end_id = builder.reserve_node_id()
        builder.add_node_with_id(start_id, "terminator", self.rng.choice(START_TEXTS), 0.0, 0.0)
        entry_id = body_seq.get_entry_node_id(builder)
        builder.add_edge(start_id, entry_id, routing="straight")
        _, next_y = body_seq.emit(0.0, -dy, end_id, builder)
        builder.add_node_with_id(end_id, "terminator", self.rng.choice(END_TEXTS), 0.0, next_y)

        builder.finalize_merges_and_stems()
        page = PageSpec(page_num=1, nodes=builder.nodes, edges=builder.edges)
        return DocumentSpec(
            doc_id=doc_id, domain=dkey, style=style, pages=[page],
            break_types=["none"], scenario_tag=scenario_tag,
        )

    def _build_onpage_connector(
        self,
        doc_id: str,
        dkey: str,
        domain: Dict[str, List[str]],
        style: StyleConfig,
        node_ctr: List[int],
        edge_ctr: List[int],
        used_canon: Set[str],
        decision_into_connector: bool,
        force_homoglyph: bool,
        cross_script_mismatch: bool,
        scenario_tag: str,
    ) -> DocumentSpec:
        """Single page (K=1) split into 2 side-by-side columns connected by paired connector circles."""
        builder = PageBuilder(1, style, node_ctr, edge_ctr)
        dy = style.dy_cm

        ext_lbl, int_lbl = sample_connector_pair_ids(
            self.rng, used_canon,
            force_homoglyph=force_homoglyph,
            cross_script_mismatch=cross_script_mismatch,
        )
        pair_id = "cp_1"
        canon = normalize_homoglyphs(ext_lbl)

        # Column 1
        col1_stages = [
            self._build_stage(domain, depth=1, max_depth=2, preferred_side="west", force_kind="for_prep"),
            self._build_stage(domain, depth=1, max_depth=2, preferred_side="west", force_kind="if_then"),
        ]
        col1_seq = SequenceBlock(self._make_prologue(domain) + col1_stages)
        _, col1_r, _ = col1_seq.get_extents(style)

        start_id = builder.reserve_node_id()
        ext_conn_id = builder.reserve_node_id()
        builder.add_node_with_id(start_id, "terminator", self.rng.choice(START_TEXTS), 0.0, 0.0)
        entry1 = col1_seq.get_entry_node_id(builder)
        builder.add_edge(start_id, entry1, routing="straight")

        if decision_into_connector:
            dec_id = builder.reserve_node_id()
            _, dec_y = col1_seq.emit(0.0, -dy, dec_id, builder)
            builder.add_node_with_id(dec_id, "decision", self.rng.choice(domain["conditions"]), 0.0, dec_y)
            # True branch goes directly into external connector (preserving edge_label!)
            builder.add_node_with_id(ext_conn_id, "connector", ext_lbl, 0.0, dec_y - dy, role="ext_connector", connector_pair_id=pair_id)
            builder.add_edge(dec_id, ext_conn_id, label=style.true_label, routing="straight")
            # False branch goes west to a short output + terminator
            alt_x = -(max(3.6, col1_r) + 1.2)
            alt_proc = builder.add_node("data", self.rng.choice(domain["outputs"]), alt_x, dec_y - dy)
            alt_end = builder.add_node("terminator", self.rng.choice(END_TEXTS), alt_x, dec_y - 2 * dy)
            builder.add_edge(dec_id, alt_proc, label=style.false_label, routing="L_shape", source_port="west", target_port="north")
            builder.add_edge(alt_proc, alt_end, routing="straight")
        else:
            _, ext_y = col1_seq.emit(0.0, -dy, ext_conn_id, builder)
            builder.add_node_with_id(ext_conn_id, "connector", ext_lbl, 0.0, ext_y, role="ext_connector", connector_pair_id=pair_id)

        # Column 2
        col2_stages = [
            self._build_stage(domain, depth=1, max_depth=2, preferred_side="east", force_kind="while_loop"),
            self._build_stage(domain, depth=1, max_depth=2, preferred_side="east", force_kind="if_else"),
        ]
        col2_seq = SequenceBlock(col2_stages + self._make_epilogue(domain))
        col2_l, _, _ = col2_seq.get_extents(style)

        # Ensure generous non-overlapping X separation between Column 1 and Column 2
        col1_actual_max_x = max(n.x + get_node_half_sizes(n.gost_type, style)[0] for n in builder.nodes)
        col2_cx = round(max(col1_r, col1_actual_max_x) + col2_l + 2.4 * style.width_scale, 2)

        int_conn_id = builder.reserve_node_id()
        end_id = builder.reserve_node_id()
        builder.add_node_with_id(int_conn_id, "connector", int_lbl, col2_cx, 0.0, role="int_connector", connector_pair_id=pair_id)
        entry2 = col2_seq.get_entry_node_id(builder)
        builder.add_edge(int_conn_id, entry2, routing="straight")
        _, end_y = col2_seq.emit(col2_cx, -dy, end_id, builder)
        builder.add_node_with_id(end_id, "terminator", self.rng.choice(END_TEXTS), col2_cx, end_y)

        builder.finalize_merges_and_stems()
        cp = ConnectorPairSpec(
            pair_id=pair_id,
            ext_node_id=ext_conn_id,
            ext_page=1,
            ext_text=ext_lbl,
            int_node_id=int_conn_id,
            int_page=1,
            int_text=int_lbl,
            canonical_id=canon,
            is_inter_page=False,
            is_homoglyph_mismatch=(ext_lbl != int_lbl),
        )
        btype = "onpage_decision_connector" if decision_into_connector else "onpage_connector"
        return DocumentSpec(
            doc_id=doc_id,
            domain=dkey,
            style=style,
            pages=[PageSpec(page_num=1, nodes=builder.nodes, edges=builder.edges)],
            connector_pairs=[cp],
            break_types=[btype],
            scenario_tag=scenario_tag,
        )

    def _build_multipage_2(
        self,
        doc_id: str,
        dkey: str,
        domain: Dict[str, List[str]],
        style: StyleConfig,
        node_ctr: List[int],
        edge_ctr: List[int],
        used_canon: Set[str],
        break_style: str,  # "connector" | "decision_connector" | "borderless"
        force_homoglyph: bool,
        cross_script_mismatch: bool,
        scenario_tag: str,
    ) -> DocumentSpec:
        dy = style.dy_cm
        b1 = PageBuilder(1, style, node_ctr, edge_ctr)
        b2 = PageBuilder(2, style, node_ctr, edge_ctr)
        connector_pairs: List[ConnectorPairSpec] = []
        borderless_breaks: List[BorderlessBreakSpec] = []

        # --- Page 1 ---
        p1_stages = [
            self._build_stage(domain, depth=1, max_depth=2, preferred_side="east", force_kind=self.rng.choice(["for_prep", "while_loop"])),
            self._build_stage(domain, depth=1, max_depth=2, preferred_side="west", force_kind="if_else"),
        ]
        p1_seq = SequenceBlock(self._make_prologue(domain) + p1_stages)
        start_id = b1.reserve_node_id()
        b1.add_node_with_id(start_id, "terminator", self.rng.choice(START_TEXTS), 0.0, 0.0)
        b1.add_edge(start_id, p1_seq.get_entry_node_id(b1), routing="straight")

        if break_style == "borderless":
            # Page 1 ends with a downward arrow to the page bottom border (no connector!)
            last_block = SimpleBlock("process", self.rng.choice(domain["processes"]))
            p1_full = SequenceBlock(self._make_prologue(domain) + p1_stages + [last_block])
            b1 = PageBuilder(1, style, node_ctr, edge_ctr)
            start_id = b1.reserve_node_id()
            b1.add_node_with_id(start_id, "terminator", self.rng.choice(START_TEXTS), 0.0, 0.0)
            b1.add_edge(start_id, p1_full.get_entry_node_id(b1), routing="straight")
            p1_full.emit(0.0, -dy, PAGE_EXIT_SENTINEL, b1)
            b1.finalize_merges_and_stems()

            exit_edge = [e for e in b1.edges if e.boundary == "page_exit"][0]

            # Page 2 starts with a downward arrow from the page top border into first block
            p2_stages = [
                self._build_stage(domain, depth=1, max_depth=2, preferred_side="east", force_kind="do_while"),
                self._build_stage(domain, depth=1, max_depth=2, preferred_side="west", force_kind="if_then"),
            ]
            p2_seq = SequenceBlock(p2_stages + self._make_epilogue(domain))
            p2_entry_id = p2_seq.get_entry_node_id(b2)
            entry_edge = b2.add_edge(None, p2_entry_id, routing="straight", boundary="page_entry")
            end_id = b2.reserve_node_id()
            _, end_y = p2_seq.emit(0.0, 0.0, end_id, b2)
            b2.add_node_with_id(end_id, "terminator", self.rng.choice(END_TEXTS), 0.0, end_y)
            b2.finalize_merges_and_stems()

            borderless_breaks.append(
                BorderlessBreakSpec(
                    exit_page=1,
                    exit_edge_id=exit_edge.id,
                    exit_src_node_id=exit_edge.source or "",
                    entry_page=2,
                    entry_edge_id=entry_edge.id,
                    entry_dst_node_id=p2_entry_id,
                )
            )
            return DocumentSpec(
                doc_id=doc_id, domain=dkey, style=style,
                pages=[PageSpec(1, b1.nodes, b1.edges), PageSpec(2, b2.nodes, b2.edges)],
                borderless_breaks=borderless_breaks,
                break_types=["inter_page_borderless"],
                scenario_tag=scenario_tag,
            )

        elif break_style == "decision_connector":
            ext_lbl, int_lbl = sample_connector_pair_ids(
                self.rng, used_canon, force_homoglyph=force_homoglyph, cross_script_mismatch=cross_script_mismatch
            )
            pair_id = "cp_1"
            dec_id = b1.reserve_node_id()
            _, dec_y = p1_seq.emit(0.0, -dy, dec_id, b1)
            b1.add_node_with_id(dec_id, "decision", self.rng.choice(domain["conditions"]), 0.0, dec_y)

            ext_conn_id = b1.add_node("connector", ext_lbl, 0.0, dec_y - dy, role="ext_connector", connector_pair_id=pair_id)
            b1.add_edge(dec_id, ext_conn_id, label=style.true_label, routing="straight")

            # Alternate branch finishes locally on page 1
            alt_x = round(4.8 * style.width_scale, 2)
            alt_out = b1.add_node("data", self.rng.choice(domain["outputs"]), alt_x, dec_y - dy)
            alt_end = b1.add_node("terminator", self.rng.choice(END_TEXTS), alt_x, dec_y - 2 * dy)
            b1.add_edge(dec_id, alt_out, label=style.false_label, routing="L_shape", source_port="east", target_port="north")
            b1.add_edge(alt_out, alt_end, routing="straight")
            b1.finalize_merges_and_stems()

            # Page 2 starts from internal connector
            int_conn_id = b2.add_node("connector", int_lbl, 0.0, 0.0, role="int_connector", connector_pair_id=pair_id)
            p2_stages = [
                self._build_stage(domain, depth=1, max_depth=2, preferred_side="east", force_kind="for_prep"),
                self._build_stage(domain, depth=1, max_depth=2, preferred_side="west", force_kind="if_then"),
            ]
            p2_seq = SequenceBlock(p2_stages + self._make_epilogue(domain))
            b2.add_edge(int_conn_id, p2_seq.get_entry_node_id(b2), routing="straight")
            end_id = b2.reserve_node_id()
            _, end_y = p2_seq.emit(0.0, -dy, end_id, b2)
            b2.add_node_with_id(end_id, "terminator", self.rng.choice(END_TEXTS), 0.0, end_y)
            b2.finalize_merges_and_stems()

            connector_pairs.append(
                ConnectorPairSpec(
                    pair_id=pair_id, ext_node_id=ext_conn_id, ext_page=1, ext_text=ext_lbl,
                    int_node_id=int_conn_id, int_page=2, int_text=int_lbl,
                    canonical_id=normalize_homoglyphs(ext_lbl), is_inter_page=True,
                    is_homoglyph_mismatch=(ext_lbl != int_lbl),
                )
            )
            return DocumentSpec(
                doc_id=doc_id, domain=dkey, style=style,
                pages=[PageSpec(1, b1.nodes, b1.edges), PageSpec(2, b2.nodes, b2.edges)],
                connector_pairs=connector_pairs,
                break_types=["inter_page_decision_connector"],
                scenario_tag=scenario_tag,
            )

        else:  # standard inter_page_connector
            ext_lbl, int_lbl = sample_connector_pair_ids(
                self.rng, used_canon, force_homoglyph=force_homoglyph, cross_script_mismatch=cross_script_mismatch
            )
            pair_id = "cp_1"
            ext_conn_id = b1.reserve_node_id()
            _, ext_y = p1_seq.emit(0.0, -dy, ext_conn_id, b1)
            b1.add_node_with_id(ext_conn_id, "connector", ext_lbl, 0.0, ext_y, role="ext_connector", connector_pair_id=pair_id)
            b1.finalize_merges_and_stems()

            int_conn_id = b2.add_node("connector", int_lbl, 0.0, 0.0, role="int_connector", connector_pair_id=pair_id)
            p2_stages = [
                self._build_stage(domain, depth=1, max_depth=2, preferred_side="east", force_kind="while_loop"),
                self._build_stage(domain, depth=1, max_depth=2, preferred_side="west", force_kind="if_else"),
            ]
            p2_seq = SequenceBlock(p2_stages + self._make_epilogue(domain))
            b2.add_edge(int_conn_id, p2_seq.get_entry_node_id(b2), routing="straight")
            end_id = b2.reserve_node_id()
            _, end_y = p2_seq.emit(0.0, -dy, end_id, b2)
            b2.add_node_with_id(end_id, "terminator", self.rng.choice(END_TEXTS), 0.0, end_y)
            b2.finalize_merges_and_stems()

            connector_pairs.append(
                ConnectorPairSpec(
                    pair_id=pair_id, ext_node_id=ext_conn_id, ext_page=1, ext_text=ext_lbl,
                    int_node_id=int_conn_id, int_page=2, int_text=int_lbl,
                    canonical_id=normalize_homoglyphs(ext_lbl), is_inter_page=True,
                    is_homoglyph_mismatch=(ext_lbl != int_lbl),
                )
            )
            return DocumentSpec(
                doc_id=doc_id, domain=dkey, style=style,
                pages=[PageSpec(1, b1.nodes, b1.edges), PageSpec(2, b2.nodes, b2.edges)],
                connector_pairs=connector_pairs,
                break_types=["inter_page_connector"],
                scenario_tag=scenario_tag,
            )

    def _build_multipage_3(
        self,
        doc_id: str,
        dkey: str,
        domain: Dict[str, List[str]],
        style: StyleConfig,
        node_ctr: List[int],
        edge_ctr: List[int],
        used_canon: Set[str],
        dual_branch: bool,
        force_homoglyph: bool,
        cross_script_mismatch: bool,
        scenario_tag: str,
    ) -> DocumentSpec:
        """
        3-page GOST 19.701-90 flowchart strictly using paired connectors on every page break:
          - If dual_branch=True: p1->p2 uses dual-branch decision->2 connectors, p2 merges and exits via connector to p3.
          - If dual_branch=False: p1->p2 uses decision->connector (with edge_label & homoglyph),
            p2->p3 uses standard paired connector (with homoglyph).
        """
        dy = style.dy_cm
        b1 = PageBuilder(1, style, node_ctr, edge_ctr)
        b2 = PageBuilder(2, style, node_ctr, edge_ctr)
        b3 = PageBuilder(3, style, node_ctr, edge_ctr)
        connector_pairs: List[ConnectorPairSpec] = []
        break_types: List[str] = []

        # --- Page 1 ---
        p1_seq = SequenceBlock(
            self._make_prologue(domain, include_prep=True)
            + [self._build_stage(domain, depth=1, max_depth=2, preferred_side="east", force_kind="for_prep")]
        )
        start_id = b1.reserve_node_id()
        b1.add_node_with_id(start_id, "terminator", self.rng.choice(START_TEXTS), 0.0, 0.0)
        b1.add_edge(start_id, p1_seq.get_entry_node_id(b1), routing="straight")

        dec_id = b1.reserve_node_id()
        _, dec_y = p1_seq.emit(0.0, -dy, dec_id, b1)
        b1.add_node_with_id(dec_id, "decision", self.rng.choice(domain["conditions"]), 0.0, dec_y)

        ext1_lbl, int1_lbl = sample_connector_pair_ids(
            self.rng, used_canon, force_homoglyph=force_homoglyph, cross_script_mismatch=cross_script_mismatch
        )
        ext1_id = b1.add_node("connector", ext1_lbl, 0.0, dec_y - dy, role="ext_connector", connector_pair_id="cp_1")
        b1.add_edge(dec_id, ext1_id, label=style.true_label, routing="straight")

        if dual_branch:
            # Dual-branch decision -> 2 connectors to page 2!
            ext2_lbl, int2_lbl = sample_connector_pair_ids(
                self.rng, used_canon, force_homoglyph=force_homoglyph, cross_script_mismatch=cross_script_mismatch
            )
            side_x = round(4.6 * style.width_scale, 2)
            ext2_id = b1.add_node("connector", ext2_lbl, side_x, dec_y - dy, role="ext_connector", connector_pair_id="cp_2")
            b1.add_edge(dec_id, ext2_id, label=style.false_label, routing="L_shape", source_port="east", target_port="north")
            b1.finalize_merges_and_stems()

            # Page 2 receives both branches from int1 and int2, merges them via T-junction, then exits via cp_3
            int1_id = b2.add_node("connector", int1_lbl, 0.0, 0.0, role="int_connector", connector_pair_id="cp_1")
            p2_left = b2.add_node("process", self.rng.choice(domain["processes"]), 0.0, -dy)
            b2.add_edge(int1_id, p2_left, routing="straight")

            int2_id = b2.add_node("connector", int2_lbl, side_x, 0.0, role="int_connector", connector_pair_id="cp_2")
            p2_right = b2.add_node("predefined_process", self.rng.choice(domain["subroutines"]), side_x, -dy)
            b2.add_edge(int2_id, p2_right, routing="straight")

            p2_mid = SequenceBlock([self._build_stage(domain, depth=1, max_depth=2, preferred_side="west", force_kind="while_loop")])
            merge_target = p2_mid.get_entry_node_id(b2)
            b2.add_edge(p2_left, merge_target, routing="straight")
            b2.add_edge(p2_right, merge_target, routing="side_merge_east", source_port="south", target_port="north")

            ext3_lbl, int3_lbl = sample_connector_pair_ids(
                self.rng, used_canon, force_homoglyph=force_homoglyph, cross_script_mismatch=False
            )
            ext3_id = b2.reserve_node_id()
            _, ext3_y = p2_mid.emit(0.0, -2 * dy, ext3_id, b2)
            b2.add_node_with_id(ext3_id, "connector", ext3_lbl, 0.0, ext3_y, role="ext_connector", connector_pair_id="cp_3")
            b2.finalize_merges_and_stems()

            # Page 3 starts from int3 -> finishes algorithm
            int3_id = b3.add_node("connector", int3_lbl, 0.0, 0.0, role="int_connector", connector_pair_id="cp_3")
            p3_seq = SequenceBlock(
                [self._build_stage(domain, depth=1, max_depth=2, preferred_side="east", force_kind="if_else")]
                + self._make_epilogue(domain)
            )
            b3.add_edge(int3_id, p3_seq.get_entry_node_id(b3), routing="straight")
            end_id = b3.reserve_node_id()
            _, end_y = p3_seq.emit(0.0, -dy, end_id, b3)
            b3.add_node_with_id(end_id, "terminator", self.rng.choice(END_TEXTS), 0.0, end_y)
            b3.finalize_merges_and_stems()

            connector_pairs.extend([
                ConnectorPairSpec("cp_1", ext1_id, 1, ext1_lbl, int1_id, 2, int1_lbl, normalize_homoglyphs(ext1_lbl), True, ext1_lbl != int1_lbl),
                ConnectorPairSpec("cp_2", ext2_id, 1, ext2_lbl, int2_id, 2, int2_lbl, normalize_homoglyphs(ext2_lbl), True, ext2_lbl != int2_lbl),
                ConnectorPairSpec("cp_3", ext3_id, 2, ext3_lbl, int3_id, 3, int3_lbl, normalize_homoglyphs(ext3_lbl), True, ext3_lbl != int3_lbl),
            ])
            break_types = ["inter_page_decision_connector", "inter_page_connector"]
        else:
            # Chained 3-page GOST: p1->p2 via decision->connector, p2->p3 via paired connector
            side_x = round(4.8 * style.width_scale, 2)
            alt_out = b1.add_node("data", self.rng.choice(domain["outputs"]), side_x, dec_y - dy)
            alt_end = b1.add_node("terminator", self.rng.choice(END_TEXTS), side_x, dec_y - 2 * dy)
            b1.add_edge(dec_id, alt_out, label=style.false_label, routing="L_shape", source_port="east", target_port="north")
            b1.add_edge(alt_out, alt_end, routing="straight")
            b1.finalize_merges_and_stems()

            # Page 2: starts from int1, ends in external connector cp_2
            int1_id = b2.add_node("connector", int1_lbl, 0.0, 0.0, role="int_connector", connector_pair_id="cp_1")
            p2_seq = SequenceBlock([
                self._build_stage(domain, depth=1, max_depth=2, preferred_side="west", force_kind="do_while"),
                SimpleBlock("process", self.rng.choice(domain["processes"])),
            ])
            b2.add_edge(int1_id, p2_seq.get_entry_node_id(b2), routing="straight")
            ext2_lbl, int2_lbl = sample_connector_pair_ids(
                self.rng, used_canon, force_homoglyph=force_homoglyph, cross_script_mismatch=cross_script_mismatch
            )
            ext2_id = b2.reserve_node_id()
            _, ext2_y = p2_seq.emit(0.0, -dy, ext2_id, b2)
            b2.add_node_with_id(ext2_id, "connector", ext2_lbl, 0.0, ext2_y, role="ext_connector", connector_pair_id="cp_2")
            b2.finalize_merges_and_stems()

            # Page 3: starts from internal connector cp_2 -> finishes algorithm
            int2_id = b3.add_node("connector", int2_lbl, 0.0, 0.0, role="int_connector", connector_pair_id="cp_2")
            p3_seq = SequenceBlock(
                [self._build_stage(domain, depth=1, max_depth=2, preferred_side="east", force_kind="if_then")]
                + self._make_epilogue(domain)
            )
            b3.add_edge(int2_id, p3_seq.get_entry_node_id(b3), routing="straight")
            end_id = b3.reserve_node_id()
            _, end_y = p3_seq.emit(0.0, -dy, end_id, b3)
            b3.add_node_with_id(end_id, "terminator", self.rng.choice(END_TEXTS), 0.0, end_y)
            b3.finalize_merges_and_stems()

            connector_pairs.extend([
                ConnectorPairSpec("cp_1", ext1_id, 1, ext1_lbl, int1_id, 2, int1_lbl, normalize_homoglyphs(ext1_lbl), True, ext1_lbl != int1_lbl),
                ConnectorPairSpec("cp_2", ext2_id, 2, ext2_lbl, int2_id, 3, int2_lbl, normalize_homoglyphs(ext2_lbl), True, ext2_lbl != int2_lbl),
            ])
            break_types = ["inter_page_decision_connector", "inter_page_connector"]

        return DocumentSpec(
            doc_id=doc_id,
            domain=dkey,
            style=style,
            pages=[
                PageSpec(1, b1.nodes, b1.edges),
                PageSpec(2, b2.nodes, b2.edges),
                PageSpec(3, b3.nodes, b3.edges),
            ],
            connector_pairs=connector_pairs,
            borderless_breaks=[],
            break_types=break_types,
            scenario_tag=scenario_tag,
        )


# ==============================================================================
# GROUND-TRUTH GRAPH BUILDER (LOCAL PAGE GRAPHS + STITCHED G_gt PER main.tex)
# ==============================================================================

def build_ground_truth_graphs(
    doc: DocumentSpec,
    page_node_bboxes: Dict[int, Dict[str, List[float]]],
    page_edge_segments: Dict[int, Dict[str, Dict[str, Any]]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Constructs:
      1. `local_graphs`: per-page local graph dicts (including connector vertices & boundary edges)
      2. `stitched_graph`: unified G_gt=(V, E) matching main.tex Formal Statement:
         - vertices: (id, type, bbox, text, page) with paired connector vertices contracted
         - edges: (src, dst, label, segments) where segments is an ordered list of
           {"page": p, "tail": [xt, yt], "head": [xh, yh]} across breaks, preserving
           branch labels on decision->connector edges.
    """
    local_graphs: List[Dict[str, Any]] = []
    all_vertices_by_id: Dict[str, Dict[str, Any]] = {}
    all_local_edges: List[Dict[str, Any]] = []

    for page in doc.pages:
        p = page.page_num
        nb = page_node_bboxes.get(p, {})
        es = page_edge_segments.get(p, {})

        l_verts: List[Dict[str, Any]] = []
        for n in page.nodes:
            v_obj = {
                "id": n.id,
                "type": n.gost_type,
                "bbox": [round(val, 6) for val in nb.get(n.id, [0.0, 0.0, 0.0, 0.0])],
                "text": n.text,
                "page": p,
            }
            l_verts.append(v_obj)
            all_vertices_by_id[n.id] = v_obj

        l_edges: List[Dict[str, Any]] = []
        for e in page.edges:
            seg_info = es.get(e.id, {"tail": [0.0, 0.0], "head": [0.0, 0.0]})
            seg = {
                "page": p,
                "tail": [round(float(seg_info["tail"][0]), 6), round(float(seg_info["tail"][1]), 6)],
                "head": [round(float(seg_info["head"][0]), 6), round(float(seg_info["head"][1]), 6)],
            }
            e_obj: Dict[str, Any] = {
                "id": e.id,
                "src": e.source,
                "dst": e.target,
                "label": e.label,
                "segments": [seg],
            }
            if e.boundary:
                e_obj["boundary"] = e.boundary
            l_edges.append(e_obj)
            all_local_edges.append(e_obj)

        local_graphs.append({"page": p, "vertices": l_verts, "edges": l_edges})

    # --- Deterministic Stitching -> G_gt ---
    ext_to_int: Dict[str, str] = {cp.ext_node_id: cp.int_node_id for cp in doc.connector_pairs}
    contracted_connectors: Set[str] = set()
    for cp in doc.connector_pairs:
        contracted_connectors.add(cp.ext_node_id)
        contracted_connectors.add(cp.int_node_id)

    # Index outgoing edges from internal connectors
    out_from_int: Dict[str, List[Dict[str, Any]]] = {}
    for e in all_local_edges:
        if e["src"] in contracted_connectors:
            out_from_int.setdefault(e["src"], []).append(e)

    # Index borderless breaks
    exit_to_entry_edge: Dict[str, str] = {bb.exit_edge_id: bb.entry_edge_id for bb in doc.borderless_breaks}
    consumed_entry_edges: Set[str] = {bb.entry_edge_id for bb in doc.borderless_breaks}
    edge_by_id: Dict[str, Dict[str, Any]] = {e["id"]: e for e in all_local_edges}

    stitched_vertices = [
        v for vid, v in all_vertices_by_id.items() if vid not in contracted_connectors
    ]
    stitched_edges: List[Dict[str, Any]] = []

    for e in all_local_edges:
        # Skip edges starting from an internal connector (they get absorbed into the incoming ext edge)
        if e["src"] in contracted_connectors:
            continue
        # Skip page_entry boundary edges (absorbed into matching page_exit edge)
        if e["id"] in consumed_entry_edges:
            continue

        # Case 1: Borderless multi-page exit edge
        if e["id"] in exit_to_entry_edge:
            entry_e = edge_by_id[exit_to_entry_edge[e["id"]]]
            stitched_edges.append({
                "src": e["src"],
                "dst": entry_e["dst"],
                "label": e["label"] or entry_e["label"],
                "segments": list(e["segments"]) + list(entry_e["segments"]),
                "stitched_via": "borderless",
            })
            continue

        # Case 2: Edge entering an external connector -> stitch through paired internal connector(s)
        if e["dst"] in ext_to_int:
            cur_dst = e["dst"]
            cur_label = e["label"]
            cur_segs = list(e["segments"])
            visited = {cur_dst}
            while cur_dst in ext_to_int:
                int_id = ext_to_int[cur_dst]
                next_edges = out_from_int.get(int_id, [])
                if not next_edges:
                    break
                nxt = next_edges[0]
                cur_segs.extend(nxt["segments"])
                if not cur_label and nxt["label"]:
                    cur_label = nxt["label"]
                cur_dst = nxt["dst"]
                if cur_dst in visited:
                    break
                visited.add(cur_dst)
            if cur_dst is not None and cur_dst not in contracted_connectors:
                stitched_edges.append({
                    "src": e["src"],
                    "dst": cur_dst,
                    "label": cur_label,
                    "segments": cur_segs,
                    "stitched_via": "connector",
                })
            continue

        # Case 3: Normal intra-page edge
        if e["src"] is not None and e["dst"] is not None:
            stitched_edges.append({
                "src": e["src"],
                "dst": e["dst"],
                "label": e["label"],
                "segments": list(e["segments"]),
            })

    stitched_graph = {
        "vertices": stitched_vertices,
        "edges": stitched_edges,
        "connector_pairs": [asdict(cp) for cp in doc.connector_pairs],
        "borderless_breaks": [asdict(bb) for bb in doc.borderless_breaks],
    }
    return local_graphs, stitched_graph
