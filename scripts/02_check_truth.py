"""Step 2: audit the TRUE GCM simulations (no emulators). Writes CSVs to results/tables.

  1. Gate A: how many test planets are Snowball / Eyeball / Ice-Free, using the rule in METHODS.md.
  2. TOA imbalance floor: how far from energy balance (<ASR> - <OLR> = 0) the GCMs themselves are.

f_open is a surface-temperature threshold proxy; the benchmark has no sea-ice variable.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import thousandworlds as tw

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from metrics import REGIMES, SNOWBALL, classify_regime, f_open, global_mean  # noqa: E402

DATA = PROJECT.parent / "ThousandWorlds" / "dataset"
TABLES = PROJECT / "results" / "tables"
SUBSETS = ("multi-partial", "multi-complete")  # standard test sets, as fixed by Gate A
TF = 271.35     # seawater freezing point [K]
CUTOFF = 0.01   # Snowball below 1 % open ocean, Ice-Free above 99 %
MIN_N = 10      # minimum count before percentage rates are reported


def per_simulation(subset, w):
    """One row per true test simulation: global means, f_open proxy, regime, TOA imbalance."""
    b = tw.load(subset, data_dir=DATA)
    col = {name: b.field_names.index(name) for name in ("surface_temperature", "asr", "olr")}
    table = b.meta_test[["simulation_id", "planet_id", "gcm_label"]].copy()
    table.insert(0, "subset", subset)
    table["S0_Wm2"] = b.meta_test["stellar_flux"]

    # Climate of each simulated planet: area-weighted mean surface temperature, the fraction
    # of surface above the seawater freezing point (a stand-in for open ocean), and from that
    # fraction one of three regimes: Snowball, Eyeball (partly open) or Ice-Free.
    ts = b.Y_test[:, col["surface_temperature"]]
    assert b.field_mask_test[:, col["surface_temperature"]].all(), "Ts missing"
    table["Ts_mean_K"] = global_mean(ts, w)
    table["f_open_proxy"] = f_open(ts, w, TF)
    table["regime"] = classify_regime(table["f_open_proxy"], CUTOFF)

    # Fluxes are missing for some simulations; those stay NaN (empty in the CSV).
    for name in ("asr", "olr"):
        ok = b.field_mask_test[:, col[name]]
        means = np.full(len(table), np.nan)
        means[ok] = global_mean(b.Y_test[ok, col[name]], w)
        table[f"{name}_mean_Wm2"] = means
    # Top-of-atmosphere energy imbalance: positive means the planet is still gaining energy.
    # A fully equilibrated climate simulation would give zero.
    table["toa_imbalance_Wm2"] = table["asr_mean_Wm2"] - table["olr_mean_Wm2"]
    return table


def gate_a_counts(table):
    """Counts per regime: simulations, per GCM, and unique planets (all runs / any run)."""
    rows = []
    for regime in REGIMES:
        is_regime = table["regime"] == regime
        by_planet = is_regime.groupby(table["planet_id"])
        row = {"subset": table["subset"].iat[0], "regime": regime,
               "n_simulations": int(is_regime.sum())}
        for gcm in ("um", "exocam"):
            row[f"n_{gcm}"] = int((is_regime & (table["gcm_label"] == gcm)).sum())
        # A planet run by two GCMs can be classified differently by each. n_all counts planets in
        # this regime in every run (strict); n_any counts planets in it in at least one run.
        row["n_all"] = int(by_planet.all().sum())
        row["n_any"] = int(by_planet.any().sum())
        rows.append(row)
    return rows


def gate_a_decision(counts):
    """Apply the three-tier rule to the Snowball row."""
    snow = next(r for r in counts if r["regime"] == SNOWBALL)
    # Enough Snowball planets are needed before a percentage means anything. This rule was
    # fixed in METHODS.md before the counts were run.
    if snow["n_all"] >= MIN_N:
        tier = "report per-regime rates"
    elif snow["n_any"] >= MIN_N:
        tier = "exploratory rates; lead with Delta f_open and D1"
    else:
        tier = "no per-regime rates; lead with Delta f_open and D1"
    return {"subset": snow["subset"], "n_all": snow["n_all"], "n_any": snow["n_any"],
            "decision": tier,
            "um_snowball_rate_allowed": snow["n_any"] >= MIN_N and snow["n_um"] >= MIN_N,
            "exocam_snowball_rate_allowed": snow["n_any"] >= MIN_N and snow["n_exocam"] >= MIN_N}


def shared_disagreements(table):
    """Planets run by both UM and ExoCAM, and whether the two put them in the same regime."""
    # One row per planet with a column per GCM; planets run by only one GCM drop out.
    both = table.pivot(index="planet_id", columns="gcm_label",
                       values=["regime", "f_open_proxy", "Ts_mean_K"]).dropna()
    both.columns = [f"{value}_{gcm}" for value, gcm in both.columns]
    both = both.infer_objects()  # pivot mixes text and numbers; restore numeric column types
    both.insert(0, "subset", table["subset"].iat[0])
    n_pairs = len(both)
    return both[both["regime_um"] != both["regime_exocam"]].reset_index(), n_pairs


def toa_floor(table):
    """Spread of the true TOA imbalance, per GCM and overall."""
    rows = []
    groups = list(table.groupby("gcm_label")) + [("all", table)]
    for gcm, group in groups:
        x = group["toa_imbalance_Wm2"].dropna()
        rows.append({"subset": table["subset"].iat[0], "gcm": gcm, "n": len(x),
                     "mean_Wm2": x.mean(), "median_Wm2": x.median(),
                     "mean_abs_Wm2": x.abs().mean(), "p95_abs_Wm2": x.abs().quantile(0.95),
                     "max_abs_Wm2": x.abs().max()})
    return rows


def main():
    # Weights proportional to the surface area of each latitude row.
    w = tw.load_latitude_weights()
    sims, counts, decisions, disagreements, floor = [], [], [], [], []
    for subset in SUBSETS:
        table = per_simulation(subset, w)
        subset_counts = gate_a_counts(table)
        differ, n_pairs = shared_disagreements(table)
        sims.append(table)
        counts += subset_counts
        decisions.append({**gate_a_decision(subset_counts),
                          "shared_pairs": n_pairs, "pairs_with_different_regime": len(differ)})
        disagreements.append(differ)
        floor += toa_floor(table)

    TABLES.mkdir(parents=True, exist_ok=True)
    outputs = {
        "truth_per_simulation.csv": pd.concat(sims, ignore_index=True),
        "gate_a_counts.csv": pd.DataFrame(counts),
        "gate_a_decision.csv": pd.DataFrame(decisions),
        "gate_a_disagreements.csv": pd.concat(disagreements, ignore_index=True),
        "truth_toa_imbalance.csv": pd.DataFrame(floor),
    }
    print(f"True GCM test planets. Tf = {TF} K, regime cutoff = {CUTOFF:.0%}. "
          "f_open is a temperature-threshold proxy.")
    for name, frame in outputs.items():
        frame.to_csv(TABLES / name, index=False, float_format="%.6f")
        if name != "truth_per_simulation.csv":
            print(f"\n--- {name} ---")
            print(frame.to_string(index=False, float_format=lambda v: f"{v:.3f}")
                  if len(frame) else "(no rows)")
    print(f"\nWrote {len(outputs)} files to {TABLES}")


if __name__ == "__main__":
    main()
