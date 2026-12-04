"""Step 6b: draw the figures. Every number is read from results/tables/*.csv (METHODS.md rule 6).

Writes PNG (slides) and PDF (poster/print) files to results/figures:

  fig1_ts_bias          D1  temperature bias by true-temperature bin and by hemisphere
  fig1_ts_bias_um/_exocam   the same, one GCM at a time
  fig2_f_open           D2  open-ocean bias at both freezing points, with the errors behind it
  fig3_radiation        D3  TOA imbalance and negative absorbed starlight
  fig4_yardstick        D4  emulator error relative to the UM-vs-ExoCAM disagreement

Only the two multi-GCM subsets are shown. Intervals are 95 % bootstrap intervals over
planets; they do not include training-seed variability (one seed is released).
Captions are written to results/figures/captions_core.md.

Run from the project folder (needs only the committed CSVs):  python scripts/06_make_figures.py
f_open is a surface-temperature threshold proxy; the benchmark has no sea-ice variable.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
import plotstyle as ps  # noqa: E402

TABLES = PROJECT / "results" / "tables"
FIGURES = PROJECT / "results" / "figures"
CAPTIONS = {}

SUBSETS = ("multi-partial", "multi-complete")
# One fixed order and name per method in every figure; train_mean (no skill) comes last.
METHODS = {"gplfr": "GPLFR", "ppca_icm": "PPCA-ICM", "pca_mlp": "PCA-MLP",
           "pca_gbt": "PCA-GBT", "pca_ridge": "PCA-Ridge", "knn": "KNN",
           "coord_deeponet": "CoordDeepONet", "coord_mlp": "CoordMLP",
           "conv_decoder": "ConvDecoder", "sfno": "SFNO", "train_mean": "Train mean (no skill)"}
# Colour and marker follow the method everywhere (shape backs up colour).
HIGHLIGHT = {"gplfr": (ps.BLUE, "o"), "ppca_icm": (ps.ORANGE, "s"),
             "pca_mlp": (ps.GREEN, "^"), "train_mean": (ps.NEUTRAL, "D")}
INK, MUTED, GRID, OTHER = ps.INK, ps.MUTED, ps.GRID, ps.OTHER
BLUE, ORANGE = ps.BLUE, ps.ORANGE
ps.apply()


def read(name):
    return pd.read_csv(TABLES / name)


def finish(fig, name, caption):
    """Save a figure as PNG and PDF and remember its caption."""
    CAPTIONS[name] = caption
    for suffix in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{suffix}", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.png / .pdf")


def dots(ax, y, value, low, high, color, marker, filled=True, label=None):
    """Horizontal dot with its interval (skipped where no interval was computed)."""
    value, low, high = (np.asarray(v, dtype=float) for v in (value, low, high))
    ax.hlines(y, low, high, color=color, linewidth=1.6)
    ax.plot(value, y, marker, color=color, markersize=5.5, linestyle="none", label=label,
            markerfacecolor=color if filled else "white")


def method_axis(ax, labels=True):
    """Y axis listing the methods, in the same order in every figure."""
    ax.set_yticks(range(len(METHODS)), METHODS.values() if labels else [""] * len(METHODS))
    ax.set_ylim(len(METHODS) - 0.5, -0.5)  # first method at the top
    ax.grid(axis="y", visible=False)


# --- Figure 1: D1 temperature bias ------------------------------------------------------

def figure1(gcm="all"):
    """D1: bias by true-temperature bin (top row) and by hemisphere (bottom row)."""
    d = read("d1_ts_bias.csv")
    d = d[d["gcm"] == gcm]
    bins = ["-inf to 220", "220 to 250", "250 to 280", "280 to inf"]
    labels = ["<220", "220–250", "250–280", "≥280"]
    # One subfigure per row, so each row's legend gets its own space below it.
    fig = plt.figure(figsize=(11, 9.2), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1.15])
    axes = np.array([top.subplots(1, 2), bottom.subplots(1, 2)])
    for col, subset in enumerate(SUBSETS):
        ax = axes[0, col]
        part = d[(d["subset"] == subset) & (d["binned_by"] == "Ts_true")]
        counts = part[part["method"] == "train_mean"].set_index("bin").reindex(bins)
        offsets = dict(zip(HIGHLIGHT, (-0.21, -0.07, 0.07, 0.21)))
        for method in METHODS:
            row = part[part["method"] == method].set_index("bin").reindex(bins)
            x = np.arange(len(bins))
            if method not in HIGHLIGHT:  # context only
                ax.plot(x, row["bias_global"], "_", color=OTHER, markersize=11,
                        label="other released baselines" if method == "pca_gbt" else None)
                continue
            color, marker = HIGHLIGHT[method]
            xs = x + offsets[method]
            # Hollow marker and no interval: fewer than 10 planets, description only.
            solid = row["descriptive_only"].astype(str).eq("False").to_numpy()
            ax.vlines(xs[solid], row["bias_global_lo"].to_numpy()[solid],
                      row["bias_global_hi"].to_numpy()[solid], color=color, linewidth=1.6)
            ax.plot(xs, row["bias_global"], color=color, linewidth=0.8, alpha=0.5,
                    linestyle="--" if method == "train_mean" else "-")
            ax.plot(xs[solid], row["bias_global"].to_numpy()[solid], marker, color=color,
                    linestyle="none", label="Train mean (no-skill tilt)" if method == "train_mean" else METHODS[method])
            ax.plot(xs[~solid], row["bias_global"].to_numpy()[~solid], marker, color=color,
                    linestyle="none", markerfacecolor="white")
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_xticks(range(len(bins)), [f"{t} K\n{n:.0f} planets" if np.isfinite(n) else f"{t} K\nnone"
                                         for t, n in zip(labels, counts["n_planets"])])
        ax.set_title(f"{subset}: by true global-mean temperature", loc="left")
        ax.set_ylabel("Ts bias, emulator − GCM (K)")

        ax = axes[1, col]
        part = d[(d["subset"] == subset) & (d["binned_by"] == "overall")].set_index("method")
        part = part.reindex(METHODS)
        for shift, column, color, marker, label in (
                (-0.24, "bias_global", INK, "o", "global"),
                (0.0, "bias_dayside", ORANGE, "^", "dayside"),
                (0.24, "bias_nightside", BLUE, "s", "nightside")):
            dots(ax, np.arange(len(METHODS)) + shift, part[column], part[f"{column}_lo"],
                 part[f"{column}_hi"], color, marker, label=label)
        ax.axvline(0, color=INK, linewidth=0.8)
        method_axis(ax, labels=col == 0)
        ax.set_title(f"{subset}: all test planets, by hemisphere", loc="left")
        ax.set_xlabel("Ts bias, emulator − GCM (K)")
    low = min(a.get_ylim()[0] for a in axes[0])
    high = max(a.get_ylim()[1] for a in axes[0])
    for ax in axes[0]:
        ax.set_ylim(low, high)
    for row, subfig, extra in (
            (0, top, [ps.marker_key("hollow: < 10 planets, descriptive", filled=False)]),
            (1, bottom, [])):
        handles = axes[row, 0].get_legend_handles_labels()[0] + extra
        subfig.legend(handles=handles + [ps.line_key("bars: 95 % interval")], fontsize=8,
                      loc="outside lower center", ncols=4)
    ps.panel_labels(axes.ravel())
    scope = {"all": "both GCMs pooled", "um": "UM simulations only",
             "exocam": "ExoCAM simulations only"}[gcm]
    fig.suptitle(f"Surface-temperature bias ({scope}); positive = emulator too warm",
                 x=0.01, ha="left", fontsize=11)
    finish(fig, "fig1_ts_bias" if gcm == "all" else f"fig1_ts_bias_{gcm}",
           "Bars: 95 % planet bootstrap. Hollow markers: fewer than 10 planets, description only.\n"
           "Grey dashes: other methods' bin means, without intervals whatever the planet count.\n"
           "Binning by the true value tilts any imperfect predictor (warm in cold bins, cold in warm "
           "bins). Train mean shows that tilt with no skill;\nit does not measure how much of another "
           "method's tilt has this cause.")


# --- Figure 2: D2 open ocean ------------------------------------------------------------

def figure2():
    """D2: net open-ocean change, its split by GCM, and the two errors that make it up."""
    d = read("gate_c_f_open_bias.csv")
    y = np.arange(len(METHODS))
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.6), sharey=True, layout="constrained")
    for row, subset in enumerate(SUBSETS):
        part = d[d["subset"] == subset]

        def pick(gcm, quantity):
            q = part[(part["gcm"] == gcm) & (part["quantity"] == quantity)]
            return q.set_index("method").reindex(METHODS)

        ax = axes[row, 0]
        net = pick("all", "delta_f_open")
        dots(ax, y - 0.16, 100 * net["sea"], 100 * net["sea_lo"], 100 * net["sea_hi"],
             INK, "o", label="271.35 K")
        dots(ax, y + 0.16, 100 * net["fresh"], 100 * net["fresh_lo"], 100 * net["fresh_hi"],
             INK, "o", filled=False, label="273.15 K")
        ax.set_title(f"{subset}: net change, pooled", loc="left")

        ax = axes[row, 1]
        for shift, gcm, color, marker, label in ((-0.16, "um", BLUE, "o", "UM"),
                                                 (0.16, "exocam", ORANGE, "s", "ExoCAM")):
            q = pick(gcm, "delta_f_open")
            dots(ax, y + shift, 100 * q["sea"], 100 * q["sea_lo"], 100 * q["sea_hi"],
                 color, marker, label=label)
        ax.set_title("net change by GCM (271.35 K)", loc="left")

        ax = axes[row, 2]
        for shift, quantity, color, label in ((-0.18, "false_ocean", ORANGE, "false ocean"),
                                              (0.18, "false_ice", BLUE, "false ice")):
            q = pick("all", quantity)
            ax.barh(y + shift, 100 * q["sea"], height=0.32, color=color, label=label)
        ax.set_title("errors that cancel in the net (271.35 K)", loc="left")

        for col, ax in enumerate(axes[row]):
            method_axis(ax)
            if col < 2:
                ax.axvline(0, color=INK, linewidth=0.8)
    # Same scale down each column, and for the two net-change columns.
    for group in (axes[:, :2].ravel(), axes[:, 2]):
        low = min(a.get_xlim()[0] for a in group)
        high = max(a.get_xlim()[1] for a in group)
        for ax in group:
            ax.set_xlim(low, high)
    for col, label in enumerate(("Δ open ocean (% of surface)", "Δ open ocean (% of surface)",
                                 "% of surface")):
        axes[1, col].set_xlabel(label)
        # Below the bottom panel, where it cannot cover data.
        extra = [ps.line_key("95 % interval")] if col < 2 else []
        ps.add_to_legend(axes[1, col], extra, fontsize=8, loc="upper center",
                         bbox_to_anchor=(0.5, -0.09), ncols=3)
    ps.panel_labels(axes.ravel())
    fig.suptitle("Open-ocean fraction (surface-temperature threshold proxy), emulator − GCM",
                 x=0.01, ha="left", fontsize=11)
    finish(fig, "fig2_f_open",
           "Bars on dots: 95 % planet bootstrap. A net change near zero can hide large false-ocean "
           "and false-ice areas that offset each other (right column).")


# --- Figure 3: D3 radiation consistency --------------------------------------------------

def figure3():
    """D3: size of the energy imbalance and of the negative absorbed starlight."""
    d = read("d3_consistency.csv")
    d = d[d["gcm"] == "all"]
    floor = read("truth_toa_imbalance.csv")
    t21 = read("d3_t21_reference.csv").set_index("subset")
    y = np.arange(len(METHODS))
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=True, sharex="col",
                             layout="constrained")
    for row, subset in enumerate(SUBSETS):
        part = d[d["subset"] == subset].set_index("method").reindex(METHODS)
        truth = floor[(floor["subset"] == subset) & (floor["gcm"] == "all")].iloc[0]

        ax = axes[row, 0]
        ax.axvspan(truth["mean_abs_Wm2"], truth["p95_abs_Wm2"], color=GRID,
                   label="true GCMs: mean to 95th percentile")
        ax.axvline(truth["mean_abs_Wm2"], color=MUTED, linestyle="--", linewidth=1)
        dots(ax, y, part["toa_abs_emu"], part["toa_abs_emu_lo"], part["toa_abs_emu_hi"], INK, "o")
        ax.set_xscale("log")
        ax.set_title(f"{subset}: mean |TOA imbalance|", loc="left")

        ax = axes[row, 1]
        ax.axvline(t21.loc[subset, "neg_asr_flux"], color=MUTED, linestyle="--", linewidth=1,
                   label="T21-smoothed truth (reference, not a limit)")
        dots(ax, y, part["neg_asr_flux_emu"], part["neg_asr_flux_emu_lo"],
             part["neg_asr_flux_emu_hi"], INK, "o")
        ax.set_title("negative absorbed starlight (unphysical)", loc="left")
        for ax in axes[row]:
            method_axis(ax)
    axes[1, 0].set_xlabel("W m$^{-2}$ (log scale)")
    axes[1, 1].set_xlabel("global mean of the negative part (W m$^{-2}$)")
    for ax in axes[0]:
        ps.add_to_legend(ax, [ps.marker_key("emulator, with 95 % interval")], fontsize=8,
                         loc="upper right")
    ps.panel_labels(axes.ravel())
    fig.suptitle("Energy-budget consistency of the emulated maps", x=0.01, ha="left", fontsize=11)
    finish(fig, "fig3_radiation",
           "Bars: 95 % planet bootstrap. The T21 line is a reference for smoothing alone, not a lower "
           "limit: KNN and Train mean, which average\nnon-negative GCM maps, have no negative values. "
           "The pattern does not by itself show which design choice causes it.")


# --- Figure 4: D4 yardstick --------------------------------------------------------------

def figure4():
    """D4: mean- and median-based error ratios for every method and quantity."""
    d = read("d4_yardstick.csv")
    d = d[d["prediction"] == "point"]
    quantities = {"Ts_global_K": "global-mean Ts", "f_open_sea": "open ocean, 271.35 K",
                  "f_open_fresh": "open ocean, 273.15 K", "albedo": "Bond albedo",
                  "greenhouse": "greenhouse parameter"}
    y = np.arange(len(METHODS))
    fig, axes = plt.subplots(2, len(quantities), figsize=(14, 8), sharex=True, sharey=True,
                             layout="constrained")
    for row, subset in enumerate(SUBSETS):
        for col, (quantity, title) in enumerate(quantities.items()):
            ax = axes[row, col]
            part = d[(d["subset"] == subset) & (d["quantity"] == quantity)]
            part = part.set_index("method").reindex(METHODS)
            for shift, name, color, marker, label in (
                    (-0.17, "mean_ratio", INK, "o", "mean-based (primary), 95 % interval"),
                    (0.17, "median_ratio", ORANGE, "s", "median-based, 95 % interval")):
                dots(ax, y + shift, part[name], part[f"{name}_lo"], part[f"{name}_hi"],
                     color, marker, label=label)
            ax.axvline(1, color=INK, linewidth=0.9, linestyle="--")
            ax.set_xscale("log")
            ax.set_xticks([0.25, 0.5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
            ax.minorticks_off()
            method_axis(ax)
            ax.set_title(f"{subset}\n{title}" if col == 0 else title, loc="left")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper right", ncols=2)
    fig.supxlabel("emulator error ÷ UM-vs-ExoCAM disagreement (log scale); left of 1 = "
                  "emulator error is smaller", fontsize=9)
    fig.suptitle("Inter-GCM yardstick on shared planets", x=0.01, ha="left", fontsize=11)
    finish(fig, "fig4_yardstick",
           "Bars: 95 % bootstrap over planet pairs. Each ratio has its own denominator, so compare "
           "methods within a column; across columns, check the disagreement size in d4_yardstick.csv.\n"
           "Mean and median differ where a few planets dominate the disagreement. TOA imbalance is "
           "omitted: the no-skill Train mean already scores about 1.")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    for gcm in ("all", "um", "exocam"):
        figure1(gcm)
    figure2()
    figure3()
    figure4()
    ps.write_captions(FIGURES / "captions_core.md", CAPTIONS)


if __name__ == "__main__":
    main()
