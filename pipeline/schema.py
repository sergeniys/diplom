"""Formal data structures, homoglyph normalization, and LaTeX escaping per main.tex."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

CLASS_NAMES: Dict[int, str] = {
    0: "terminator",
    1: "process",
    2: "decision",
    3: "data",
    4: "preparation",
    5: "predefined_process",
    6: "connector",
    7: "arrow",
    8: "edge_label",
    9: "loop_start",
    10: "loop_end",
    11: "parallel",
    12: "comment",
    13: "ellipsis",
    14: "dashed_link",
}

GOST_NODE_CLASSES = {
    "terminator",
    "process",
    "decision",
    "data",
    "preparation",
    "predefined_process",
    "connector",
    "loop_start",
    "loop_end",
    "parallel",
    "comment",
    "ellipsis",
}

# Exact 11 visually identical Cyrillic <-> Latin homoglyph pairs from main.tex (line 712)
CYR_TO_LAT_HOMOGLYPHS: Dict[str, str] = {
    "А": "A", "а": "a",
    "В": "B", "в": "b",
    "Е": "E", "е": "e",
    "К": "K", "к": "k",
    "М": "M", "м": "m",
    "Н": "H", "н": "h",
    "О": "O", "о": "o",
    "Р": "P", "р": "p",
    "С": "C", "с": "c",
    "Т": "T", "т": "t",
    "Х": "X", "х": "x",
    "У": "Y", "у": "y",
}

LAT_TO_CYR_HOMOGLYPHS: Dict[str, str] = {
    "A": "А", "a": "а",
    "B": "В", "b": "в",
    "E": "Е", "e": "е",
    "K": "К", "k": "к",
    "M": "М", "m": "м",
    "H": "Н", "h": "н",
    "O": "О", "o": "о",
    "P": "Р", "p": "р",
    "C": "С", "c": "с",
    "T": "Т", "t": "т",
    "X": "Х", "x": "х",
    "y": "у", "Y": "У",
}


def canonicalize_connector_id(raw: str) -> str:
    """
    Canonicalizes a GOST connector identifier for deterministic pair matching.
    Maps visually identical Cyrillic homoglyphs to uppercase Latin ASCII and strips noise.
    """
    s = raw.strip()
    if not s:
        return ""
    out: List[str] = []
    for ch in s:
        if ch.isalnum():
            mapped = CYR_TO_LAT_HOMOGLYPHS.get(ch, ch)
            out.append(mapped.upper())
    return "".join(out)


def canonicalize_edge_label(raw: str) -> str:
    """
    Normalizes short branch labels ('Да'/'Нет', '+'/'-', '1'/'0', 'True'/'False', etc.)
    resolving Cyrillic/Latin homoglyphs and minor OCR punctuation/serif variants.
    """
    s = raw.strip()
    if not s:
        return ""
    # Normalize unicode dashes and minus signs
    s = s.replace("—", "-").replace("–", "-").replace("−", "-").replace("--", "-")
    # Strip stray leading/trailing punctuation (keep standalone '+' or '-')
    s_clean = re.sub(r"\s+", " ", s).strip()
    if s_clean not in {"+", "-", "＋"}:
        s_clean = s_clean.strip(".,;:!?\"'`()[]·•_- ")
    if not s_clean:
        return ""

    low_cyr = "".join(LAT_TO_CYR_HOMOGLYPHS.get(c, c) for c in s_clean).lower()
    low_lat = "".join(CYR_TO_LAT_HOMOGLYPHS.get(c, c) for c in s_clean).lower()

    if low_cyr in {"да", "дa", "aa"} or s_clean in {"Да", "ДА", "да"}:
        return "Да"
    if low_cyr in {"нет", "нeт", "неr", "нer"} or low_lat in {"het", "net", "her", "ner", "heт", "hет"}:
        return "Нет"
    if low_cyr in {"истина", "ист"}:
        return "Истина"
    if low_cyr in {"ложь", "лож"}:
        return "Ложь"
    if low_lat in {"true", "yes"}:
        return "True" if low_lat == "true" else "Yes"
    if low_lat in {"false", "no"}:
        return "False" if low_lat == "false" else "No"
    if s_clean in {"+", "＋"}:
        return "+"
    if s_clean in {"-", "_", "~"}:
        return "-"
    if s_clean in {"1", "I", "l", "|", "!"}:
        return "1"
    if s_clean in {"0", "O", "О", "o", "о", "Q"}:
        return "0"
    # Normalize short comparison branch labels (GOST п. 4.3.1.1: 'x < 0', 'A = B', '<', '=', '>')
    m_cmp = re.match(r"^\s*([A-Za-z\u0400-\u04ff0-9_]+)?\s*(<=|>=|==|!=|<|>|=)\s*([A-Za-z\u0400-\u04ff0-9_]+)?\s*$", s_clean)
    if m_cmp and (m_cmp.group(1) or m_cmp.group(3)):
        lhs = "".join(CYR_TO_LAT_HOMOGLYPHS.get(c, c) for c in (m_cmp.group(1) or ""))
        op = m_cmp.group(2)
        rhs = "".join(CYR_TO_LAT_HOMOGLYPHS.get(c, c) for c in (m_cmp.group(3) or ""))
        # Normalize OCR uppercase 'X' in 'X < 0' -> 'x < 0' when right-hand side is numeric
        if lhs == "X" and rhs.isdigit():
            lhs = "x"
        if lhs and rhs:
            return f"{lhs} {op} {rhs}"
        if rhs:
            return f"{op} {rhs}"
        return f"{lhs} {op}"
    return s_clean


def fix_mixed_script_word(word: str) -> str:
    """
    Conservative word-level homoglyph repair for OCR outputs.
    Only modifies a word if it contains BOTH Cyrillic and Latin letters in the same token
    (e.g., 'Пyck' -> 'Пуск', 'sеnsог' -> 'sensor'). Never modifies pure-Latin identifiers
    like 'max_val', 'STATUS', or pure-Cyrillic words.
    """
    cyr_cnt = sum(1 for ch in word if "\u0400" <= ch <= "\u04ff")
    lat_cnt = sum(1 for ch in word if ("A" <= ch <= "Z") or ("a" <= ch <= "z"))
    if cyr_cnt == 0 or lat_cnt == 0:
        return word
    # Convert minority script homoglyphs to majority script
    if cyr_cnt >= lat_cnt:
        return "".join(LAT_TO_CYR_HOMOGLYPHS.get(ch, ch) for ch in word)
    return "".join(CYR_TO_LAT_HOMOGLYPHS.get(ch, ch) for ch in word)


def normalize_block_text(raw: str) -> str:
    """Cleans whitespace, normalizes Unicode dashes/quotes, and repairs intra-word mixed-script OCR homoglyphs."""
    if not raw:
        return ""
    s = (
        raw.replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
        .replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
    )
    s = re.sub(r"\s+", " ", s).strip()
    # Normalize spacing around common operators gently without breaking identifiers
    s = re.sub(r"(?<=\w)(==|!=|<=|>=|:=)(?=\w)", r" \1 ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Apply conservative per-token mixed-script repair on alphabetic spans
    return re.sub(r"[A-Za-z\u0400-\u04ff]+", lambda m: fix_mixed_script_word(m.group(0)), s)


_LATEX_ESCAPES: Dict[str, str] = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "_": r"\_",
    "%": r"\%",
    "&": r"\&",
    "#": r"\#",
    "$": r"\$",
    "^": r"\textasciicircum{}",
    "~": r"\textasciitilde{}",
    "<": r"\textless{}",
    ">": r"\textgreater{}",
    # Safe Unicode math / typographic mappings for pdflatex T2A + utf8
    "−": "-",
    "–": "--",
    "—": "---",
    "×": r"$\times$",
    "÷": r"$\div$",
    "≤": r"$\le$",
    "≥": r"$\ge$",
    "≠": r"$\ne$",
    "±": r"$\pm$",
    "°": r"$^\circ$",
    "№": r"\textnumero{}",
    "«": "<<",
    "»": ">>",
    "…": "...",
    "“": "''",
    "”": "''",
    '"': "''",
    "‘": "'",
    "’": "'",
    "\u00a0": " ",
}

_SAFE_CYRILLIC = set("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя")


def escape_latex(text: str) -> str:
    """
    Deterministic pdflatex-safe escaping for arbitrary OCR text and branch labels.
    Guarantees 100% T2A + utf8 compilability even when OCR emits unexpected Unicode characters.
    """
    out: List[str] = []
    for ch in text:
        if ch in _LATEX_ESCAPES:
            out.append(_LATEX_ESCAPES[ch])
        elif (" " <= ch <= "~") or (ch in _SAFE_CYRILLIC):
            out.append(ch)
        else:
            # Drop/replace unsupported exotic Unicode symbols (e.g., stray diacritics/CJK) safely
            mapped = CYR_TO_LAT_HOMOGLYPHS.get(ch, "")
            if mapped:
                out.append(mapped)
    return "".join(out)


@dataclass
class EdgeSegment:
    page: int
    tail: Tuple[float, float]  # normalized [0, 1]
    head: Tuple[float, float]  # normalized [0, 1]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "page": int(self.page),
            "tail": [round(float(self.tail[0]), 6), round(float(self.tail[1]), 6)],
            "head": [round(float(self.head[0]), 6), round(float(self.head[1]), 6)],
        }


@dataclass
class VertexRecord:
    id: str
    type: str
    bbox: Tuple[float, float, float, float]  # normalized (xc, yc, w, h)
    text: str
    page: int
    conf: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "bbox": [round(float(v), 6) for v in self.bbox],
            "text": self.text,
            "page": int(self.page),
        }


@dataclass
class EdgeRecord:
    src: str
    dst: str
    label: str = ""
    segments: List[EdgeSegment] = field(default_factory=list)
    is_t_merge: bool = False
    edge_kind: str = "flow"  # "flow" | "dashed" | "comment_link"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "src": self.src,
            "dst": self.dst,
            "label": self.label,
            "edge_kind": self.edge_kind,
            "segments": [s.to_dict() for s in self.segments],
        }


@dataclass
class PageGraph:
    page: int
    width: int
    height: int
    vertices: List[VertexRecord] = field(default_factory=list)
    edges: List[EdgeRecord] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "page": self.page,
            "width": self.width,
            "height": self.height,
            "vertices": [v.to_dict() for v in self.vertices],
            "edges": [e.to_dict() for e in self.edges],
        }


@dataclass
class ConnectorPairRecord:
    ext_node_id: str
    ext_page: int
    ext_text: str
    int_node_id: str
    int_page: int
    int_text: str
    canonical_id: str
    is_inter_page: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StitchedGraph:
    vertices: List[VertexRecord] = field(default_factory=list)
    edges: List[EdgeRecord] = field(default_factory=list)
    connector_pairs: List[ConnectorPairRecord] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vertices": [v.to_dict() for v in self.vertices],
            "edges": [e.to_dict() for e in self.edges],
            "connector_pairs": [c.to_dict() for c in self.connector_pairs],
        }


@dataclass
class TimingStats:
    detect_ms: float = 0.0
    ocr_ms: float = 0.0
    graph_ms: float = 0.0
    tikz_ms: float = 0.0
    total_ms: float = 0.0
    num_pages: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detect_ms": round(self.detect_ms, 2),
            "ocr_ms": round(self.ocr_ms, 2),
            "graph_ms": round(self.graph_ms, 2),
            "tikz_ms": round(self.tikz_ms, 2),
            "total_ms": round(self.total_ms, 2),
            "ms_per_page": round(self.total_ms / max(1, self.num_pages), 2),
            "num_pages": self.num_pages,
        }


@dataclass
class PipelineOutput:
    doc_id: str
    local_graphs: List[PageGraph]
    stitched_graph: StitchedGraph
    tex_stitched: str
    tex_paginated: str
    timings: TimingStats

    def to_json_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "num_pages": len(self.local_graphs),
            "pages": [pg.to_dict() for pg in self.local_graphs],
            "stitched_graph": self.stitched_graph.to_dict(),
            "timings": self.timings.to_dict(),
        }
