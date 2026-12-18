"""Core configuration, full 15-class GOST 19.701-90 Program Flowchart vocabulary, styles, and homoglyph tables."""

from __future__ import annotations

import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

# Full 15-class GOST 19.701-90 (ISO 5807-85) "Program Flowchart" detector vocabulary C_det
# Covers ALL 13 symbols marked '+' in Section 5 ("Схема программы") + edge_label (4.3.1.2)
# and distinguishes loop_start / loop_end (3.2.2.6) for unambiguous loop structure.
CLASS_NAMES: Dict[int, str] = {
    0: "terminator",          # п. 3.4.2 Терминатор
    1: "process",             # п. 3.2.1.1 Процесс
    2: "decision",            # п. 3.2.2.4 Решение
    3: "data",                # п. 3.1.1.1 Данные
    4: "preparation",         # п. 3.2.2.3 Подготовка
    5: "predefined_process",  # п. 3.2.2.1 Предопределенный процесс
    6: "connector",           # п. 3.4.1 Соединитель
    7: "arrow",               # п. 3.3.1.1 / 4.2.1 Линия потока (с наконечником или без на станд. направлении)
    8: "edge_label",          # п. 4.3.1.2 Подпись ветвления
    9: "loop_start",          # п. 3.2.2.6 Граница цикла (начало)
    10: "loop_end",           # п. 3.2.2.6 Граница цикла (конец)
    11: "parallel",           # п. 3.2.2.5 Параллельные действия (===)
    12: "comment",            # п. 3.4.3 / 4.2.6 Комментарий ([)
    13: "ellipsis",           # п. 3.4.4 Пропуск (...)
    14: "dashed_link",        # п. 3.3.2.3 / 3.4.3 Пунктирная линия / выноска комментария (keypoints v=2)
}

NAME_TO_ID: Dict[str, int] = {name: cid for cid, name in CLASS_NAMES.items()}

# All 12 GOST 19.701-90 Program Flowchart vertex types T_GOST
GOST_NODE_CLASSES: Tuple[str, ...] = (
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
)

ARROW_CLASS_ID: int = 7
EDGE_LABEL_CLASS_ID: int = 8
DASHED_LINK_CLASS_ID: int = 14
KEYPOINT_CLASS_IDS: Tuple[int, ...] = (ARROW_CLASS_ID, DASHED_LINK_CLASS_ID)

# All 9 Cyrillic-capable LaTeX font profiles verified with MiKTeX pdflatex + T2A
FONT_PROFILES: Dict[str, Dict[str, str]] = {
    "cm_serif": {
        "label": "Computer Modern Serif (LH T2A)",
        "preamble": "",
    },
    "cm_sans": {
        "label": "Computer Modern Sans (LH T2A)",
        "preamble": r"\renewcommand{\familydefault}{\sfdefault}",
    },
    "cm_mono": {
        "label": "Computer Modern Mono (LH T2A)",
        "preamble": r"\renewcommand{\familydefault}{\ttdefault}",
    },
    "tempora": {
        "label": "Tempora (Times Cyrillic)",
        "preamble": r"\usepackage{tempora}",
    },
    "ptserif": {
        "label": "ParaType PT Serif",
        "preamble": r"\usepackage{PTSerif}",
    },
    "ptsans": {
        "label": "ParaType PT Sans",
        "preamble": "\\usepackage{PTSans}\n\\renewcommand{\\familydefault}{\\sfdefault}",
    },
    "ptmono": {
        "label": "ParaType PT Mono",
        "preamble": "\\usepackage{PTMono}\n\\renewcommand{\\familydefault}{\\ttdefault}",
    },
    "ptsansnarrow": {
        "label": "ParaType PT Sans Narrow",
        "preamble": "\\usepackage{PTSansNarrow}\n\\renewcommand{\\familydefault}{\\sfdefault}",
    },
    "cmbright": {
        "label": "Computer Modern Bright Sans",
        "preamble": r"\usepackage{cmbright}",
    },
}

FONT_SIZES: Tuple[Tuple[str, float], ...] = (
    (r"\small", 1.00),
    (r"\normalsize", 1.10),
)

ARROW_STYLES: Dict[str, str] = {
    "stealth": "-{Stealth[length=2.6mm, width=1.8mm]}",
    "stealth_open": "-{Stealth[length=2.7mm, width=1.9mm, open]}",
    "latex": "-{Latex[length=2.7mm, width=1.9mm]}",
    "triangle": "-{Triangle[length=2.6mm, width=2.0mm]}",
    "classic": "->",
}

BRANCH_LABEL_PAIRS: List[Tuple[Tuple[str, str], float]] = [
    (("Да", "Нет"), 0.42),
    (("да", "нет"), 0.14),
    (("+", "-"), 0.14),
    (("1", "0"), 0.10),
    (("Истина", "Ложь"), 0.05),
    (("Yes", "No"), 0.06),
    (("yes", "no"), 0.06),
    (("True", "False"), 0.03),
]

# Real-world editor stroke colors (Visio, draw.io, Word, diagrams.net, textbooks)
EDITOR_STROKE_COLORS: List[Tuple[str, float]] = [
    ("black", 0.50),
    ("black!80", 0.08),
    ("black!65", 0.05),
    ("blue!70!black", 0.08),
    ("green!55!black", 0.07),
    ("olive!80!black", 0.05),
    ("teal!70!black", 0.05),
    ("red!65!black", 0.04),
    ("orange!75!black", 0.03),
    ("purple!65!black", 0.03),
    ("brown!70!black", 0.02),
]

# Real-world pastel solid fills & soft gradients (Visio / draw.io / PowerPoint / Paint)
PASTEL_SOLID_FILLS: Tuple[str, ...] = (
    "yellow!28",
    "green!18",
    "cyan!18",
    "blue!14",
    "orange!18",
    "red!12",
    "purple!12",
    "gray!14",
    "lime!22",
    "teal!14",
)

GRADIENT_SPECS: Tuple[str, ...] = (
    "top color=white, bottom color=blue!22!white",
    "top color=white, bottom color=cyan!20!white",
    "top color=white, bottom color=black!18",
    "top color=white, bottom color=green!18!white",
    "top color=white, bottom color=orange!20!white",
    "top color=white, bottom color=yellow!24!white",
    "top color=white, bottom color=purple!16!white",
    "left color=white, right color=blue!20!white",
)

# Cyrillic <-> Latin visual homoglyphs listed in main.tex (Sec. 1.2.2)
HOMOGLYPH_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("А", "A"),
    ("В", "B"),
    ("Е", "E"),
    ("К", "K"),
    ("М", "M"),
    ("Н", "H"),
    ("О", "O"),
    ("Р", "P"),
    ("С", "C"),
    ("Т", "T"),
    ("Х", "X"),
)

CYR_TO_LAT: Dict[str, str] = {cyr: lat for cyr, lat in HOMOGLYPH_PAIRS}
CYR_TO_LAT.update({cyr.lower(): lat.lower() for cyr, lat in HOMOGLYPH_PAIRS})


def normalize_homoglyphs(text: str) -> str:
    """Canonicalizes Cyrillic/Latin homoglyphs to Latin uppercase for deterministic connector matching."""
    cleaned = text.strip()
    return "".join(CYR_TO_LAT.get(ch, ch) for ch in cleaned).upper()


@dataclass
class StyleConfig:
    """Document-wide visual style parameters (consistent across all pages of one document)."""

    font_key: str = "ptsans"
    font_size_cmd: str = r"\small"
    font_scale: float = 1.0
    line_width_pt: float = 0.85
    arrow_style_key: str = "stealth"
    width_scale: float = 1.0
    height_scale: float = 1.0
    diamond_aspect: float = 2.2
    trapezium_angle: int = 72
    dy_cm: float = 2.9
    dx_gap_cm: float = 1.55
    true_label: str = "Да"
    false_label: str = "Нет"
    fill_color: str = "white"
    dpi: int = 220
    # GOST п. 4.2.1: standard flow (top-to-bottom / left-to-right) may omit arrowheads!
    omit_standard_arrows: bool = False
    # GOST п. 4.2.1: flow direction ("TD" = top-down, "LR" = left-to-right)
    flow_direction: str = "TD"
    # --- v2 Domain Randomization fields (Visio / draw.io / Word / Paint / textbooks) ---
    stroke_color: str = "black"
    text_color: str = "black"
    bold_text: bool = False
    fill_mode: str = "white"  # "white" | "solid_pastel" | "per_block_pastel" | "gradient"
    gradient_spec: str = ""
    drop_shadow: bool = False
    inline_edge_labels: bool = False
    tight_crop: bool = False
    margin_pt: float = 24.0
    symmetric_merges: bool = False

    @property
    def arrow_tikz_spec(self) -> str:
        return ARROW_STYLES[self.arrow_style_key]

    @property
    def font_preamble(self) -> str:
        return FONT_PROFILES[self.font_key]["preamble"]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def sample_style(
    rng: random.Random,
    *,
    font_key: Optional[str] = None,
    arrow_style_key: Optional[str] = None,
    branch_labels: Optional[Tuple[str, str]] = None,
    line_width_pt: Optional[float] = None,
    dpi: Optional[int] = None,
    omit_standard_arrows: Optional[bool] = None,
    flow_direction: str = "TD",
    compact_mode: bool = False,
    style_preset: Optional[str] = None,
) -> StyleConfig:
    """Samples a coherent randomized visual style spanning strict GOST A4 and wild real-world editors."""
    fkey = font_key if font_key in FONT_PROFILES else rng.choice(list(FONT_PROFILES.keys()))
    fsize_cmd, fscale = rng.choice(FONT_SIZES)

    # Monospace fonts are wider per character; slightly widen boxes to guarantee zero overflow
    mono_bonus = 1.12 if "mono" in fkey else 1.0

    # Broader shape proportion diversity (tall narrow blocks, wide flat blocks, slim ovals)
    if compact_mode:
        w_scale = round(rng.uniform(0.84, 1.32) * fscale * mono_bonus, 3)
        h_scale = round(rng.uniform(0.82, 1.38) * fscale, 3)
        diamond_aspect = round(rng.uniform(1.65, 2.85), 2)
    else:
        w_scale = round(rng.uniform(0.92, 1.16) * fscale * mono_bonus, 3)
        h_scale = round(rng.uniform(0.92, 1.18) * fscale, 3)
        diamond_aspect = round(rng.uniform(1.85, 2.55), 2)

    if line_width_pt is not None:
        lw = round(line_width_pt, 2)
    else:
        # 65% standard GOST line widths, 35% bold/thick editor borders (Visio/Word/diagrams.net)
        lw = round(rng.uniform(0.60, 1.40) if rng.random() < 0.65 else rng.uniform(1.55, 3.40), 2)

    astyle = arrow_style_key if arrow_style_key in ARROW_STYLES else rng.choice(list(ARROW_STYLES.keys()))

    if branch_labels is not None:
        t_lbl, f_lbl = branch_labels
    else:
        pairs = [p for p, _ in BRANCH_LABEL_PAIRS]
        weights = [w for _, w in BRANCH_LABEL_PAIRS]
        t_lbl, f_lbl = rng.choices(pairs, weights=weights, k=1)[0]

    trap_angle = rng.randint(65, 78)

    # Allow compact tight vertical spacing (short arrows 10-25px) as well as roomy GOST spacing
    if compact_mode and rng.random() < 0.65:
        dy_cm = round(rng.uniform(1.75, 2.35) * h_scale, 2)
        dx_gap_cm = round(rng.uniform(1.05, 1.65) * w_scale, 2)
    else:
        dy_cm = round(rng.uniform(2.30, 2.85) * h_scale, 2)
        dx_gap_cm = round(rng.uniform(1.30, 1.75) * w_scale, 2)

    # Stroke color (50% black, 13% dark gray, 37% colored editor borders)
    sc_keys = [k for k, _ in EDITOR_STROKE_COLORS]
    sc_w = [w for _, w in EDITOR_STROKE_COLORS]
    stroke_color = rng.choices(sc_keys, weights=sc_w, k=1)[0]
    text_color = "black" if rng.random() < 0.88 else stroke_color
    bold_text = rng.random() < (0.24 if compact_mode else 0.12)

    # Fill mode: white (44%), uniform pastel (16%), per-block colorful pastel (16%), gradient (24%)
    r_fill = rng.random()
    fill_color = "white"
    fill_mode = "white"
    gradient_spec = ""
    if r_fill < 0.44:
        fill_mode = "white"
        fill_color = "white" if rng.random() < 0.88 else rng.choice(["black!2", "black!4"])
    elif r_fill < 0.60:
        fill_mode = "solid_pastel"
        fill_color = rng.choice(PASTEL_SOLID_FILLS)
    elif r_fill < 0.76:
        fill_mode = "per_block_pastel"
        fill_color = "white"
    else:
        fill_mode = "gradient"
        gradient_spec = rng.choice(GRADIENT_SPECS)

    drop_shadow = rng.random() < (0.24 if compact_mode else 0.14)
    inline_edge_labels = rng.random() < 0.24
    symmetric_merges = rng.random() < 0.30
    tight_crop = (rng.random() < 0.82) if compact_mode else (rng.random() < 0.20)
    margin_pt = round(rng.uniform(5.0, 16.0), 1) if tight_crop else round(rng.uniform(18.0, 30.0), 1)

    # Optional explicit showcase presets for demo & verification
    if style_preset == "blue_gradient":
        stroke_color = "black"
        lw = 0.85
        fill_mode = "gradient"
        gradient_spec = "top color=white, bottom color=blue!22!white"
        drop_shadow = False
        tight_crop = True
        margin_pt = 10.0
    elif style_preset == "gray_shadow":
        stroke_color = "black!85"
        lw = 0.95
        fill_mode = "gradient"
        gradient_spec = "top color=white, bottom color=black!18"
        drop_shadow = True
        tight_crop = True
        margin_pt = 8.0
    elif style_preset == "green_thick":
        stroke_color = "olive!80!black"
        lw = 3.0
        fill_mode = "white"
        fill_color = "white"
        drop_shadow = False
        tight_crop = True
        margin_pt = 10.0
    elif style_preset == "colorful_paint":
        stroke_color = "black"
        lw = 1.0
        fill_mode = "per_block_pastel"
        bold_text = True
        drop_shadow = False
        tight_crop = True
        margin_pt = 8.0
    elif style_preset == "drawio_inline":
        stroke_color = "black"
        lw = 0.85
        fill_mode = "white"
        inline_edge_labels = True
        symmetric_merges = True
        tight_crop = True
        margin_pt = 10.0

    chosen_dpi = dpi if dpi is not None else rng.randint(185, 240)
    omit_std = omit_standard_arrows if omit_standard_arrows is not None else (rng.random() < 0.40)

    return StyleConfig(
        font_key=fkey,
        font_size_cmd=fsize_cmd,
        font_scale=fscale,
        line_width_pt=lw,
        arrow_style_key=astyle,
        width_scale=w_scale,
        height_scale=h_scale,
        diamond_aspect=diamond_aspect,
        trapezium_angle=trap_angle,
        dy_cm=dy_cm,
        dx_gap_cm=dx_gap_cm,
        true_label=t_lbl,
        false_label=f_lbl,
        fill_color=fill_color,
        dpi=chosen_dpi,
        omit_standard_arrows=omit_std,
        flow_direction=flow_direction,
        stroke_color=stroke_color,
        text_color=text_color,
        bold_text=bold_text,
        fill_mode=fill_mode,
        gradient_spec=gradient_spec,
        drop_shadow=drop_shadow,
        inline_edge_labels=inline_edge_labels,
        tight_crop=tight_crop,
        margin_pt=margin_pt,
        symmetric_merges=symmetric_merges,
    )
