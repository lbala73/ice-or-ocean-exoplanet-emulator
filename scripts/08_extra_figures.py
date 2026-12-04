"""Step 7b: extra figures, read only from results/tables/*.csv.

results/figures/talk/         one question per slide, plain language, large text (16:9)
results/figures/paper_extra/  information-dense figures for a paper or backup slides

Style, method names and colours are shared with 06_make_figures.py. Captions are written to
results/figures/captions_talk_and_extra.md. f_open is a surface-temperature threshold proxy;
the benchmark has no sea-ice variable.

Run from the project folder (needs only the committed CSVs):  python scripts/08_extra_figures.py
"""

import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, TwoSlopeNorm

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
import plotstyle as ps  # noqa: E402

# Shared names, colours and helpers from the Step 6 figure script.
_spec = importlib.util.spec_from_file_location("base", PROJECT / "scripts" / "06_make_figures.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
read, METHODS, HIGHLIGHT, INK, MUTED, GRID = (base.read, base.METHODS, base.HIGHLIGHT, base.INK,
                                              base.MUTED, base.GRID)
BLUE, ORANGE = base.BLUE, base.ORANGE

TALK = PROJECT / "results" / "figures" / "talk"
PAPER = PROJECT / "results" / "figures" / "paper_extra"
MAIN = "multi-partial"
TF = 271.35
TALK_STYLE = {"font.size": 14, "axes.titlesize": 14, "axes.labelsize": 14,
              "xtick.labelsize": 12.5, "ytick.labelsize": 12.5, "legend.fontsize": 12.5}
GCM_STYLE = {"um": (BLUE, "o", "UM"), "exocam": (ORANGE, "s", "ExoCAM")}
SLIDE = (13.33, 7.0)
CAPTIONS = {}


def save(fig, folder, name, caption):
    """Save a figure as PNG and PDF and remember its caption."""
    CAPTIONS[f"{folder.name}/{name}"] = caption
    for suffix in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{suffix}", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {folder.name}/{name}")


def heading(fig, question, explanation):
    """Question and one-line explanation above the figure."""
    height = fig.get_figheight()
    fig.text(0.01, 1 + 0.50 / height, question, fontsize=20, fontweight="bold", va="bottom")
    fig.text(0.01, 1 + 0.15 / height, explanation, fontsize=13, color=MUTED, va="bottom")


def talk_figure(*args, **kwargs):
    """Slide-shaped figure."""
    kwargs.setdefault("figsize", SLIDE)
    return plt.subplots(*args, layout="constrained", **kwargs)


def as_grid(frame, column):
    """Long table with lat/lon columns -> (lon, lat, 2-D array)."""
    table = frame.pivot(index="lat", columns="lon", values=column)
    return table.columns.to_numpy(), table.index.to_numpy(), table.to_numpy()


# =========================================================================================
# Talk figures
# =========================================================================================

def talk_example_maps():
    """t1: truth, emulator and difference for one planet of each regime."""
    d = read("example_maps.csv")
    regimes = ["Snowball", "Eyeball", "Ice-Free"]
    fig, axes = talk_figure(3, 3, figsize=(13.33, 8.8), subplot_kw={"projection": "mollweide"})
    norm = TwoSlopeNorm(vmin=min(d["Ts_K"].min(), 170), vcenter=TF, vmax=max(d["Ts_K"].max(), 330))
    differences = {}
    for regime in regimes:
        part = d[d["regime"] == regime]
        differences[regime] = (as_grid(part[part["source"] == "gplfr"], "Ts_K")[2]
                               - as_grid(part[part["source"] == "truth"], "Ts_K")[2])
    limit = max(np.abs(v).max() for v in differences.values())
    for row, regime in enumerate(regimes):
        part = d[d["regime"] == regime]
        for col, (source, title) in enumerate((("truth", "Climate model (truth)"),
                                               ("gplfr", "Emulator (GPLFR)"))):
            lon, lat, ts = as_grid(part[part["source"] == source], "Ts_K")
            temp = ps.globe(axes[row, col], lon, lat, ts, cmap=ps.TEMPERATURE, norm=norm)
            if ts.min() < TF < ts.max():
                axes[row, col].contour(np.radians(lon), np.radians(lat), ts, levels=[TF],
                                       colors=INK, linewidths=2)
            if row == 0:
                axes[row, col].set_title(title, pad=10)
        diff = ps.globe(axes[row, 2], lon, lat, differences[regime], cmap=ps.DIFFERENCE,
                        vmin=-limit, vmax=limit)
        if row == 0:
            axes[row, 2].set_title("Emulator − truth", pad=10)
        gcm = GCM_STYLE[part["gcm"].iat[0]][2]
        axes[row, 0].set_ylabel(f"{regime}\n({gcm} planet)")
    fig.colorbar(temp, ax=axes[:, :2], label="surface temperature (K)", location="bottom",
                 shrink=0.6, aspect=40)
    fig.colorbar(diff, ax=axes[:, 2], label="difference (K)", location="bottom", shrink=0.9,
                 aspect=20)
    fig.legend(handles=[ps.line_key("freezing point (ocean-edge proxy)", linewidth=2),
                        ps.line_key("day–night boundary", linestyle=":", linewidth=1)],
               title="Centre of each globe faces the star", loc="outside lower center", ncols=2)
    heading(fig, "What does an emulator get right and wrong?",
            "One planet of each climate type: the one with that type’s median GPLFR error.")
    save(fig, TALK, "t1_example_maps",
         "One test simulation per regime (multi-partial), chosen by rule: median absolute global "
         "Ts error of GPLFR within the regime. Freezing point 271.35 K; the dataset has no "
         "sea-ice variable.")


def talk_open_ocean_scatter():
    """t2: true against emulated open-ocean fraction."""
    d = read("audit_per_simulation.csv")
    d = d[d["subset"] == MAIN]
    methods = ("gplfr", "pca_mlp", "knn", "train_mean")
    fig, axes = talk_figure(1, 4, figsize=(13.33, 4.3), sharex=True, sharey=True)
    for ax, method in zip(axes, methods):
        part = d[d["method"] == method]
        ax.plot([0, 100], [0, 100], color=INK, linewidth=1, label="perfect")
        for gcm, (color, marker, label) in GCM_STYLE.items():
            q = part[part["gcm"] == gcm]
            ax.scatter(100 * q["f_open_true_sea"], 100 * q["f_open_emu_sea"], s=26,
                       color=color, marker=marker, alpha=0.75, label=label, edgecolors="none")
        ax.set_title(METHODS[method])
        ax.set_aspect("equal")
        ax.set(xlim=(-3, 103), ylim=(-3, 103), xticks=[0, 50, 100], yticks=[0, 50, 100])
    axes[0].set_ylabel("emulator: open ocean (%)")
    fig.supxlabel("climate model: open ocean (% of surface; proxy: warmer than 271.35 K)", fontsize=14)
    axes[-1].legend(loc="lower right")
    heading(fig, "Can emulators tell how much of a planet is ocean?",
            "Each point is one test simulation. On the diagonal = perfect. Above it = too much "
            "ocean; below = too much ice.")
    save(fig, TALK, "t2_open_ocean_scatter",
         "multi-partial test set. Open ocean = surface warmer than 271.35 K (a temperature "
         "proxy, not simulated sea ice).")


def talk_where_warm():
    """t3: mean temperature error against longitude from the substellar point."""
    d = read("longitude_profile.csv")
    d = d[d["subset"] == MAIN]
    fig, ax = talk_figure(figsize=(13.33, 6.0))
    for x0, x1 in ((-180, -90), (90, 180)):
        ax.axvspan(x0, x1, color="#e8e8ee", zorder=0)
    for method in ("gplfr", "ppca_icm", "pca_mlp"):
        color, _ = HIGHLIGHT[method]
        q = d[d["method"] == method].sort_values("lon")
        ax.fill_between(q["lon"], q["lo"], q["hi"], color=color, alpha=0.13, linewidth=0)
        ax.plot(q["lon"], q["error_K"], color=color, linewidth=2.5, label=METHODS[method])
    ax.axhline(0, color=INK, linewidth=1)
    ax.set(xlim=(-180, 180), xticks=[-180, -90, 0, 90, 180])
    ax.set_xticklabels(["midnight\n−180°", "terminator\n−90°", "noon (star overhead)\n0°",
                        "terminator\n90°", "midnight\n180°"])
    ax.set_ylabel("emulator − climate model (K)\nabove zero = too warm")
    top = ax.get_ylim()[1]
    for x, text in ((-135, "NIGHT"), (0, "DAY"), (135, "NIGHT")):
        ax.text(x, top * 0.9, text, ha="center", color=MUTED)
    # The ExoCAM / UM wording below is fixed text, so check it still matches the table.
    c = read("day_night_contrast.csv")
    c = c[(c["subset"] == MAIN) & c["method"].isin(["gplfr", "ppca_icm", "pca_mlp"])]
    clear = c[c["lo"] > 0]
    assert set(clear.loc[clear["gcm"] == "um", "method"]) == {"gplfr", "ppca_icm", "pca_mlp"}
    assert set(clear.loc[clear["gcm"] == "exocam", "method"]) == {"gplfr"}
    fig.legend(loc="outside lower center", ncols=3, title_fontsize=12,
               title="Shading: 95 % interval; both climate models pooled\n"
                     "Night more warm-biased than day: clear on UM for all three; "
                     "on ExoCAM only for GPLFR")
    heading(fig, "Where on the planet are emulators too warm?",
            "Average temperature error against longitude on tidally locked planets, which keep "
            "one face to their star.")
    save(fig, TALK, "t3_where_too_warm",
         "multi-partial, all test planets; shading: 95 % planet bootstrap. Both GCMs pooled. "
         "Night-minus-day bias (day_night_contrast.csv) is clearly positive on UM for all three "
         "methods,\nbut on ExoCAM planets alone only for GPLFR.")


def talk_snowball_scorecard():
    """t4: share of true Snowballs found, with the range over definitions."""
    d = read("gate_c_regime_counts.csv")
    d = d[(d["subset"] == MAIN) & (d["regime"] == "Snowball")].copy()
    d["found"] = 100 * d["n_correct"] / d["n_true"]
    fig, ax = talk_figure(figsize=(13.33, 6.6))
    y = np.arange(len(METHODS))
    for i, method in enumerate(METHODS):
        q = d[d["method"] == method]
        main = q[(q["tf"] == "sea") & (q["cutoff_percent"] == 1)].iloc[0]
        ax.hlines(i, q["found"].min(), q["found"].max(), color=ps.PALE_BLUE, linewidth=9)
        ax.plot(main["found"], i, "o", color=INK, markersize=9)
        ax.text(104, i, f"{main['n_correct']:.0f} of {main['n_true']:.0f}", va="center")
    base.method_axis(ax)
    fig.legend(handles=[ps.marker_key("main definition (count at right)", size=9),
                        ps.line_key("range over 4 definitions (freezing point, area cutoff)",
                                    color=ps.PALE_BLUE, linewidth=9)],
               loc="outside lower center", ncols=2)
    ax.set(xlim=(-3, 118), xticks=[0, 25, 50, 75, 100])
    ax.set_xlabel("share of true Snowball test simulations that the emulator also calls Snowball (%)")
    heading(fig, "Do emulators find the frozen “Snowball” planets?",
            "Few Snowball cases, mostly from one climate model: small differences are not meaningful.")
    save(fig, TALK, "t4_snowball_scorecard",
         "multi-partial. Definitions: freezing point 271.35 or 273.15 K, and less than 1 % or "
         "5 % open ocean. Few Snowball planets, mostly from one GCM:\nsmall differences between "
         "methods are not meaningful.")


def talk_accuracy_vs_physics():
    """t5: released temperature RMSE against energy imbalance."""
    rmse = read("released_rmse.csv")
    d3 = read("d3_consistency.csv")
    d = rmse.merge(d3[d3["gcm"] == "all"], on=["subset", "method"])
    d = d[d["subset"] == MAIN]
    floor = read("truth_toa_imbalance.csv")
    truth = floor[(floor["subset"] == MAIN) & (floor["gcm"] == "all")].iloc[0]
    fig, ax = talk_figure(figsize=(13.33, 6.6))
    ax.axhspan(0.3, truth["p95_abs_Wm2"], color=ps.SHADE,
               label="within the climate models’ own 95th percentile")
    spectral = ("gplfr", "ppca_icm", "pca_mlp", "pca_gbt", "pca_ridge")
    neural = ("coord_deeponet", "coord_mlp", "conv_decoder", "sfno")
    for group, color, marker, label in (
            (spectral, BLUE, "o", "predict a compressed set of patterns"),
            (neural, ORANGE, "s", "neural networks predicting the field directly"),
            (("knn", "train_mean"), ps.NEUTRAL, "D", "reuse or average training simulations")):
        q = d[d["method"].isin(group)]
        ax.scatter(q["Ts_rmse_K"], q["toa_abs_emu"], s=110, color=color, marker=marker, label=label)
    for _, r in d.iterrows():
        below = r["method"] in spectral and r["method"] != "pca_mlp"
        ax.annotate(METHODS[r["method"]].replace(" (no skill)", ""),
                    (r["Ts_rmse_K"], r["toa_abs_emu"]), textcoords="offset points",
                    xytext=(0, -18) if below else (8, 4), ha="center" if below else "left",
                    fontsize=12)
    ax.set_xlim(8.8, 27)
    ax.set_yscale("log")
    ax.set_ylim(0.38, 45)
    ax.set_yticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    ax.set_xlabel("temperature map error, RMSE (K)  — further left is more accurate")
    ax.set_ylabel("energy imbalance (W m$^{-2}$)\ninside grey band = like the climate models")
    ax.legend(loc="upper left", title="Colour: kind of output (not a proven cause)")
    heading(fig, "Is an accurate temperature map also physically consistent?",
            "A settled climate absorbs about as much starlight as it emits as heat. "
            "These emulators are not forced to keep the two in balance.")
    save(fig, TALK, "t5_accuracy_vs_physics",
         "multi-partial. Temperature error: released seed-0 RMSE. Imbalance: mean |absorbed − "
         "emitted|. Grouping describes the output format; it does not prove the cause.")


def talk_uncertainty():
    """t6: coverage of the 64-sample ranges."""
    d = read("ensemble_coverage.csv")
    d = d[d["subset"] == MAIN]
    fig, axes = talk_figure(1, 2, figsize=(13.33, 6.0), sharex=True, sharey=True)
    for ax, quantity, title in zip(axes, ("global-mean Ts", "open-ocean fraction"),
                                   ("global temperature", "open-ocean fraction (proxy)")):
        # Reference: what a perfectly calibrated ensemble of this size would score.
        ref = d[(d["method"] == "gplfr") & (d["quantity"] == quantity)]
        ax.plot(100 * ref["nominal"], 100 * ref["expected"], color=INK, linewidth=1.2,
                linestyle="--", label="perfect 64-sample ensemble (below: too narrow or off-centre)")
        for method, shift in (("gplfr", -0.7), ("ppca_icm", 0.7)):
            color, marker = HIGHLIGHT[method]
            q = d[(d["method"] == method) & (d["quantity"] == quantity)]
            x = 100 * q["nominal"] + shift
            ax.errorbar(x, 100 * q["coverage"],
                        yerr=[100 * (q["coverage"] - q["lo"]), 100 * (q["hi"] - q["coverage"])],
                        color=color, marker=marker, markersize=9, linewidth=2, label=METHODS[method])
        ax.set_title(title)
        ax.set(xlim=(45, 95), ylim=(25, 100), xticks=[50, 80, 90])
        ax.set_xlabel("stated confidence (%)")
    axes[0].set_ylabel("how often the truth is inside (%)")
    axes[1].legend(loc="lower right", title="bars: 95 % interval")
    heading(fig, "Can we trust the emulators’ error bars?",
            "Two emulators give 64 possible climates per planet. Do their ranges contain the truth "
            "as often as a perfect 64-sample ensemble would?")
    save(fig, TALK, "t6_error_bars",
         "multi-partial; bars: 95 % planet bootstrap. One released training seed.")


def talk_yardstick():
    """t7: emulator error relative to UM-vs-ExoCAM disagreement."""
    d = read("d4_yardstick.csv")
    d = d[(d["prediction"] == "point") & (d["subset"] == MAIN)]
    methods = ("gplfr", "ppca_icm", "pca_mlp", "knn", "train_mean")
    quantities = {"Ts_global_K": "global\ntemperature", "f_open_sea": "open ocean\n(proxy)",
                  "albedo": "reflected\nstarlight (albedo)", "greenhouse": "greenhouse\neffect"}
    fig, axes = talk_figure(1, 4, sharex=True, sharey=True, figsize=(13.33, 5.8))
    y = np.arange(len(methods))
    for ax, (quantity, title) in zip(axes, quantities.items()):
        q = d[d["quantity"] == quantity].set_index("method").reindex(methods)
        ax.axvspan(0.2, 1, color="#e3eff8", zorder=0)
        ax.axvline(1, color=INK, linewidth=1.2)
        for i, method in enumerate(methods):
            r = q.loc[method]
            ax.hlines(i, r["mean_ratio_lo"], r["mean_ratio_hi"], color=INK, linewidth=2.5)
        ax.plot(q["mean_ratio"], y, "o", color=INK, markersize=9, label="average planet (bar: 95 % interval)")
        ax.plot(q["median_ratio"], y, "D", color=ORANGE, markersize=8, markerfacecolor="white",
                markeredgewidth=2, label="typical (median) planet")
        ax.set_xscale("log")
        ax.set_xlim(0.2, 9)
        ax.set_xticks([0.25, 1, 4], ["¼×", "1×", "4×"])
        ax.minorticks_off()
        ax.set_title(title)
        ax.set_yticks(y, [METHODS[mm] for mm in methods])
        ax.set_ylim(len(methods) - 0.5, -0.5)
        ax.grid(axis="y", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower right", ncols=2,
               bbox_to_anchor=(0.99, 1 + 0.45 / fig.get_figheight()))
    fig.supxlabel("emulator error ÷ disagreement between two climate models   (blue zone: emulator "
                  "error is smaller)", fontsize=13)
    heading(fig, "How good is “good enough”?",
            "Compare each emulator’s error with how much two climate models (UM and ExoCAM) "
            "disagree about the same planet.")
    save(fig, TALK, "t7_yardstick",
         "multi-partial shared planets; black bars: 95 % bootstrap on the average-based ratio. "
         "A bar crossing 1× means we cannot say which is larger.")


# =========================================================================================
# Paper / backup figures
# =========================================================================================

def paper_error_maps(subset):
    """p1: mean temperature-error map for every method."""
    d = read("map_mean_error.csv")
    d = d[d["subset"] == subset]
    limit = np.percentile(np.abs(d["mean_error_K"]), 99)
    fig, axes = plt.subplots(3, 4, figsize=(14, 7.4), layout="constrained",
                             subplot_kw={"projection": "mollweide"})
    for ax, method in zip(axes.flat, METHODS):
        lon, lat, values = as_grid(d[d["method"] == method], "mean_error_K")
        mesh = ps.globe(ax, lon, lat, values, cmap=ps.ERROR, vmin=-limit, vmax=limit)
        ax.set_title(METHODS[method], loc="left")
    axes.flat[-1].axis("off")
    fig.colorbar(mesh, ax=axes, label="mean Ts error, emulator − GCM (K)", extend="both")
    ps.panel_labels(list(axes.flat)[:-1])
    axes.flat[-1].legend(handles=[ps.line_key("day–night boundary", linestyle=":", linewidth=1)],
                         title="centre faces the star", loc="center")
    fig.suptitle(f"Mean surface-temperature error maps, {subset}", x=0.01, ha="left")
    save(fig, PAPER, f"p1_error_maps_{subset}",
         "Average over test simulations; no significance is shown. Colour scale clipped at the "
         "99th percentile of |error|. Dotted lines: terminator.")


def paper_false_maps():
    """p2: how often each grid cell is wrongly unfrozen or frozen."""
    d = read("map_mean_error.csv")
    d = d[d["subset"] == MAIN]
    methods = ("gplfr", "ppca_icm", "pca_mlp", "knn", "train_mean")
    top = 100 * d[d["method"].isin(methods)][["false_ocean_frequency", "false_ice_frequency"]].max().max()
    fig, axes = plt.subplots(len(methods), 2, figsize=(9, 11.5), layout="constrained",
                             subplot_kw={"projection": "mollweide"})
    for row, method in enumerate(methods):
        for col, kind in enumerate(("false_ocean", "false_ice")):
            lon, lat, values = as_grid(d[d["method"] == method], f"{kind}_frequency")
            mesh = ps.globe(axes[row, col], lon, lat, 100 * values, cmap=ps.FREQUENCY, vmin=0, vmax=top)
            axes[row, col].set_title(f"{METHODS[method]}: {kind.replace('_', ' ')}", loc="left")
    fig.colorbar(mesh, ax=axes, label="share of test simulations wrong in this cell (%)")
    ps.panel_labels(axes.ravel())
    fig.legend(handles=[ps.line_key("day–night boundary", linestyle=":", linewidth=1)],
               title="centre faces the star", loc="outside lower center")
    fig.suptitle("Where the open-ocean proxy is wrong, multi-partial", x=0.01, ha="left")
    save(fig, PAPER, "p2_false_ocean_ice_maps",
         "False ocean: emulator above 271.35 K where the GCM is not; false ice: the reverse.")


def paper_bias_by_s0():
    """p3: temperature bias by stellar-flux bin, pooled and per GCM."""
    d = read("d1_ts_bias.csv")
    d = d[d["binned_by"] == "S0"]
    bins = ["500 to 800", "800 to 1100", "1100 to 1500"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True, sharey=True, layout="constrained")
    for row, subset in enumerate(base.SUBSETS):
        for col, (gcm, title) in enumerate((("all", "pooled"), ("um", "UM"), ("exocam", "ExoCAM"))):
            ax = axes[row, col]
            part = d[(d["subset"] == subset) & (d["gcm"] == gcm)]
            for offset, method in zip((-0.2, -0.07, 0.07, 0.2), HIGHLIGHT):
                color, marker = HIGHLIGHT[method]
                q = part[part["method"] == method].set_index("bin").reindex(bins)
                x = np.arange(3) + offset
                solid = q["descriptive_only"].astype(str).eq("False").to_numpy()
                ax.vlines(x[solid], q["bias_global_lo"].to_numpy()[solid],
                          q["bias_global_hi"].to_numpy()[solid], color=color)
                ax.plot(x[solid], q["bias_global"].to_numpy()[solid], marker, color=color,
                        label=METHODS[method])
                ax.plot(x[~solid], q["bias_global"].to_numpy()[~solid], marker, color=color,
                        markerfacecolor="white")
            counts = part[part["method"] == "gplfr"].set_index("bin").reindex(bins)["n_planets"]
            ax.axhline(0, color=INK, linewidth=0.8)
            ax.set_title(f"{subset}, {title}  (planets: " + ", ".join(f"{n:.0f}" for n in counts) + ")",
                         loc="left", fontsize=8.5)
            ax.set_xticks(range(3), ["500–800", "800–1100", "1100–1500"])
    ps.add_to_legend(axes[0, 0], [ps.marker_key("hollow: < 10 planets", filled=False),
                                  ps.line_key("bars: 95 % interval")], fontsize=8)
    ps.panel_labels(axes.ravel())
    fig.supylabel("global Ts bias, emulator − GCM (K)", fontsize=9)
    fig.supxlabel("stellar flux S0 (W m$^{-2}$)", fontsize=9)
    fig.suptitle("D1: temperature bias by stellar flux", x=0.01, ha="left")
    save(fig, PAPER, "p3_bias_by_stellar_flux",
         "Bars: 95 % planet bootstrap. Hollow markers: fewer than 10 planets, description only.")


def paper_confusion(subset):
    """p4: true against emulated regime counts."""
    d = read("d2_confusion.csv")
    d = d[(d["subset"] == subset) & (d["gcm"] == "all")]
    order = ["Snowball", "Eyeball", "Ice-Free"]
    fig, axes = plt.subplots(3, 4, figsize=(11, 8.4), layout="constrained")
    for ax, method in zip(axes.flat, METHODS):
        counts = d[d["method"] == method].pivot(index="true_regime", columns="predicted_regime",
                                                values="count").loc[order, order].to_numpy()
        share = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=ps.FREQUENCY, vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{counts[i, j]}", ha="center", va="center",
                        color="white" if share[i, j] > 0.55 else INK)
        ax.set_xticks(range(3), order, fontsize=7.5)
        ax.set_yticks(range(3), ["Snowball", "Eyeball", "Ice-Free\n(too few\nfor rates)"], fontsize=7.5)
        ax.set_title(METHODS[method], loc="left")
        ax.grid(False)
    axes.flat[-1].axis("off")
    fig.supxlabel("emulator regime", fontsize=9)
    fig.supylabel("GCM (true) regime", fontsize=9)
    fig.suptitle(f"D2: regime confusion matrices, {subset} (counts of simulations)", x=0.01, ha="left")
    save(fig, PAPER, f"p4_confusion_{subset}",
         "Colour: share of each true regime (row). 271.35 K, 1 %/99 % cutoffs. Ice-Free rows have "
         "too few planets for rates (Gate A).")


def paper_pairwise():
    """p5: which method of each pair is better, from the paired comparisons."""
    d = read("paired_comparisons.csv")
    d = d[d["subset"] == MAIN].drop_duplicates(["quantity", "method_a", "method_b"])
    quantities = {"abs_Ts_bias_K": "|global Ts bias|", "abs_delta_f_open": "|Δ open ocean|",
                  "regime_accuracy": "regime accuracy", "abs_toa_error_Wm2": "TOA imbalance error",
                  "abs_albedo_error": "albedo error", "abs_greenhouse_error": "greenhouse error"}
    names = list(METHODS)
    short = [METHODS[n].replace(" (no skill)", "") for n in names]
    fig, axes = plt.subplots(2, 3, figsize=(14, 9.5), layout="constrained")
    colors = ListedColormap([ORANGE, "#f2f2f2", ps.YELLOW, BLUE])
    for ax, (quantity, title) in zip(axes.flat, quantities.items()):
        grid = np.full((len(names), len(names)), np.nan)
        for _, r in d[d["quantity"] == quantity].iterrows():
            i, j = names.index(r["method_a"]), names.index(r["method_b"])
            for a, b in ((i, j), (j, i)):
                if r["verdict"] == "holds":
                    grid[a, b] = 3 if r["better"] == names[a] else 0
                else:
                    grid[a, b] = 2 if r["verdict"] == "not robust" else 1
        ax.imshow(grid, cmap=colors, vmin=0, vmax=3)
        ax.set_xticks(range(len(names)), short, rotation=90, fontsize=7.5)
        ax.set_yticks(range(len(names)), short, fontsize=7.5)
        ax.set_title(title, loc="left")
        ax.grid(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors(i)) for i in (3, 0, 2, 1)]
    fig.legend(handles, ["row better", "column better", "depends on threshold", "no clear difference"],
               loc="outside upper right", ncols=4)
    fig.suptitle("Paired model comparisons, multi-partial", x=0.01, ha="left")
    save(fig, PAPER, "p5_paired_comparisons",
         "95 % paired planet bootstrap; no multiple-comparison correction; one released seed. "
         "'No clear difference' is not evidence of equality.")


def paper_pairs():
    """p6: GPLFR error against GCM disagreement, one point per planet."""
    d = read("d4_per_pair.csv")
    d = d[(d["method"] == "gplfr") & (d["prediction"] == "point")]
    quantities = {"Ts_global_K": ("global-mean Ts (K)", 1), "f_open_sea": ("open ocean (%)", 100),
                  "greenhouse": ("greenhouse parameter", 1)}
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.8), layout="constrained")
    for row, subset in enumerate(base.SUBSETS):
        for col, (quantity, (title, scale)) in enumerate(quantities.items()):
            ax = axes[row, col]
            q = d[(d["subset"] == subset) & (d["quantity"] == quantity)].dropna(
                subset=["abs_disagreement", "abs_error_um", "abs_error_exocam"])
            x = scale * q["abs_disagreement"]
            y = scale * (q["abs_error_um"] + q["abs_error_exocam"]) / 2
            top = 1.08 * max(x.max(), y.max())
            ax.plot([0, top], [0, top], color=INK, linewidth=0.8, label="error = disagreement")
            ax.scatter(x, y, s=22, color=BLUE)
            worst = q.loc[x.idxmax()]
            ax.annotate(f"planet {worst['planet_id']:.0f}", (x.max(), y[x.idxmax()]),
                        xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=8)
            ax.set(xlim=(0, top), ylim=(0, top))
            ax.set_aspect("equal")
            ax.set_title(f"{subset}: {title}", loc="left")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    ps.panel_labels(axes.ravel())
    fig.supxlabel("UM-vs-ExoCAM disagreement for the planet", fontsize=9)
    fig.supylabel("GPLFR error (mean of its UM and ExoCAM errors)", fontsize=9)
    fig.suptitle("D4 planet by planet: GPLFR", x=0.01, ha="left")
    save(fig, PAPER, "p6_yardstick_per_planet",
         "Points above the diagonal: the emulator's error exceeds the two GCMs' disagreement on "
         "that planet.")


def paper_coverage():
    """p7: calibration for both subsets and four quantities."""
    d = read("ensemble_coverage.csv")
    quantities = ["global-mean Ts", "dayside Ts", "nightside Ts", "open-ocean fraction"]
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6), sharex=True, sharey=True, layout="constrained")
    for row, subset in enumerate(base.SUBSETS):
        for col, quantity in enumerate(quantities):
            ax = axes[row, col]
            ref = d[(d["subset"] == subset) & (d["quantity"] == quantity) & (d["method"] == "gplfr")]
            ax.plot(100 * ref["nominal"], 100 * ref["expected"], color=INK, linewidth=0.9,
                    linestyle="--", label="perfect 64-sample ensemble")
            for method, shift in (("gplfr", -0.7), ("ppca_icm", 0.7)):
                color, marker = HIGHLIGHT[method]
                q = d[(d["subset"] == subset) & (d["quantity"] == quantity) & (d["method"] == method)]
                ax.errorbar(100 * q["nominal"] + shift, 100 * q["coverage"],
                            yerr=[100 * (q["coverage"] - q["lo"]), 100 * (q["hi"] - q["coverage"])],
                            color=color, marker=marker, label=METHODS[method])
            ax.set_title(f"{subset}: {quantity}", loc="left")
            ax.set(xlim=(45, 95), ylim=(25, 100), xticks=[50, 80, 90])
    axes[0, 0].legend(title="bars: 95 % interval", fontsize=8)
    ps.panel_labels(axes.ravel())
    fig.supxlabel("nominal central interval (%)", fontsize=9)
    fig.supylabel("empirical coverage (%)", fontsize=9)
    fig.suptitle("Ensemble calibration from 64 samples", x=0.01, ha="left")
    save(fig, PAPER, "p7_ensemble_coverage",
         "Dashed: expected coverage of a perfectly calibrated 64-sample ensemble. 95 % planet bootstrap.\nInterval ends count as inside, which favours coverage where many "
         "samples equal 0 or 1 (open-ocean fraction).")


def main():
    TALK.mkdir(parents=True, exist_ok=True)
    PAPER.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(TALK_STYLE):
        for draw in (talk_example_maps, talk_open_ocean_scatter, talk_where_warm,
                     talk_snowball_scorecard, talk_accuracy_vs_physics, talk_uncertainty,
                     talk_yardstick):
            draw()
    for subset in base.SUBSETS:
        paper_error_maps(subset)
        paper_confusion(subset)
    paper_false_maps()
    paper_bias_by_s0()
    paper_pairwise()
    paper_pairs()
    paper_coverage()
    ps.write_captions(PROJECT / "results" / "figures" / "captions_talk_and_extra.md", CAPTIONS)


if __name__ == "__main__":
    main()
