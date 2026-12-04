"""One look for every figure.

Follows the Copernicus (EGU journals) figure guidance: colour-vision-deficiency-safe colours,
one sans-serif family (Segoe UI,
Arial where it is not installed, so figures redrawn elsewhere can look slightly different), symbols explained by a legend, captions kept outside the figure file,
lower-case bracketed panel labels. Continuous colour maps are F. Crameri's Scientific colour
maps (cmcrameri; cite Crameri et al. 2020). Line colours are the Okabe-Ito set.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from cmcrameri import cm
from matplotlib.lines import Line2D

INK, MUTED, GRID, OTHER, SHADE = "#1a1a1a", "#2b4066", "#e8e8e8", "#b3b3b3", "#efeff2"
NEUTRAL = "#6e6e6e"       # data markers of the reference baselines, distinct from BLUE
BLUE, ORANGE, GREEN, YELLOW, PALE_BLUE = "#0072B2", "#D55E00", "#009E73", "#F0E442", "#9ecae9"

TEMPERATURE = cm.vik      # diverging, centred on the freezing point
ERROR = cm.vik            # diverging, centred on zero
DIFFERENCE = cm.bam       # diverging, kept distinct from temperature
FREQUENCY = cm.oslo_r     # sequential, white = none

BASE = {"font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans", "mathtext.default": "regular",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300,
        "figure.facecolor": "white"}


def apply():
    """Set the shared Matplotlib defaults."""
    plt.rcParams.update(BASE)


def line_key(label, color=INK, **kwargs):
    """A legend entry for something that is not drawn as its own labelled artist."""
    kwargs.setdefault("linewidth", 1.6)
    return Line2D([], [], color=color, label=label, **kwargs)


def marker_key(label, marker="o", color=INK, filled=True, size=6):
    """A legend entry showing a marker only."""
    return Line2D([], [], color=color, marker=marker, linestyle="none", markersize=size,
                  markerfacecolor=color if filled else "white", label=label)


def add_to_legend(ax, extra, **kwargs):
    """Legend of the labelled artists on `ax`, followed by the `extra` entries."""
    handles = ax.get_legend_handles_labels()[0] + list(extra)
    return ax.legend(handles=handles, **kwargs)


def panel_labels(axes):
    """Prefix panel titles with (a), (b), ... as Copernicus journals ask."""
    for i, ax in enumerate(axes):
        title = ax.get_title(loc="left")
        ax.set_title(f"({chr(97 + i)}) {title}", loc="left")


def globe(ax, lon, lat, values, **kwargs):
    """Map on a Mollweide axis; longitude 0 (centre) is the substellar point."""
    lat = np.asarray(lat, dtype=float)
    lat_edges = np.concatenate([[-90.0], (lat[1:] + lat[:-1]) / 2, [90.0]])
    lon_edges = np.linspace(-180.0, 180.0, len(lon) + 1)
    mesh = ax.pcolormesh(np.radians(lon_edges), np.radians(lat_edges), values, shading="flat",
                         rasterized=True, **kwargs)
    ax.grid(False)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    y = np.radians(np.linspace(-90, 90, 91))
    for x in (-np.pi / 2, np.pi / 2):  # terminator: day-night boundary
        ax.plot(np.full(y.size, x), y, color=INK, linewidth=0.7, linestyle=":")
    return mesh


def write_captions(path, captions):
    """Captions go to a text file instead of being printed under the figures."""
    text = "# Figure captions\n\n" + "".join(
        f"**{name}.** {' '.join(note.split())}\n\n" for name, note in sorted(captions.items()))
    Path(path).write_text(text, encoding="utf-8")
