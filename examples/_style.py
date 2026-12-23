"""Shared plotting style for the examples (plain matplotlib, no extra packages)."""

from __future__ import annotations

import matplotlib as mpl

#: One colour per number of layers, the same in every example (Okabe-Ito).
LAYER_COLORS = {2: "#0072B2", 3: "#D55E00", 4: "#009E73", 5: "#CC79A7"}
THEORY = "#000000"
REFERENCE = "#6B6B6B"


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlelocation": "left",
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
        }
    )
