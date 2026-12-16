"""Core configuration, 9-class detector vocabulary, domain randomization styles, and homoglyph tables."""

from __future__ import annotations

import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

# Exact 9-class detector vocabulary C_det from main.tex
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
}

NAME_TO_ID: Dict[str, int] = {name: cid for cid, name in CLASS_NAMES.items()}

# 7 GOST 19.701-90 vertex types T_GOST
GOST_NODE_CLASSES: Tuple[str, ...] = (
    "terminator",
    "process",
    "decision",
    "data",
    "preparation",
    "predefined_process",
    "connector",
)

ARROW_CLASS_ID: int = 7
EDGE_LABEL_CLASS_ID: int = 8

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
    (r"\footnotesize", 0.92),
    (r"\small", 1.00),
    (r"\normalsize", 1.12),
)

ARROW_STYLES: Dict[str, str] = {
    "stealth": "-{Stealth[length=2.6mm, width=1.8mm]}",
    "stealth_open": "-{Stealth[length=2.7mm, width=1.9mm, open]}",
    "latex": "-{Latex[length=2.7mm, width=1.9mm]}",
    "triangle": "-{Triangle[length=2.6mm, width=2.0mm]}",
    "classic": "->",
}

BRANCH_LABEL_PAIRS: List[Tuple[Tuple[str, str], float]] = [
    (("Да", "Нет"), 0.55),
    (("+", "-"), 0.20),
    (("1", "0"), 0.15),
    (("Истина", "Ложь"), 0.05),
    (("Yes", "No"), 0.05),
]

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
) -> StyleConfig:
    """Samples a coherent randomized visual style for a single document."""
    fkey = font_key if font_key in FONT_PROFILES else rng.choice(list(FONT_PROFILES.keys()))
    fsize_cmd, fscale = rng.choice(FONT_SIZES)

    # Monospace fonts are wider per character; slightly widen boxes to guarantee zero overflow
    mono_bonus = 1.12 if "mono" in fkey else 1.0

    w_scale = round(rng.uniform(0.95, 1.12) * fscale * mono_bonus, 3)
    h_scale = round(rng.uniform(0.95, 1.12) * fscale, 3)

    lw = round(line_width_pt if line_width_pt is not None else rng.uniform(0.55, 1.35), 2)
    astyle = arrow_style_key if arrow_style_key in ARROW_STYLES else rng.choice(list(ARROW_STYLES.keys()))

    if branch_labels is not None:
        t_lbl, f_lbl = branch_labels
    else:
        pairs = [p for p, _ in BRANCH_LABEL_PAIRS]
        weights = [w for _, w in BRANCH_LABEL_PAIRS]
        t_lbl, f_lbl = rng.choices(pairs, weights=weights, k=1)[0]

    diamond_aspect = round(rng.uniform(2.05, 2.45), 2)
    trap_angle = rng.randint(68, 76)
    dy_cm = round(rng.uniform(2.8, 3.25) * h_scale, 2)
    dx_gap_cm = round(rng.uniform(1.45, 1.85) * w_scale, 2)
    fill_color = "white" if rng.random() < 0.85 else rng.choice(["black!2", "black!3"])
    chosen_dpi = dpi if dpi is not None else rng.randint(200, 250)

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
    )
