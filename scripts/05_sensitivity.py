"""Step 6a: Gate C (do the D2 findings survive other thresholds?) and paired model comparisons.

Reads only the CSVs written by Steps 4 and 5; no predictions are reloaded.

Gate C (METHODS.md): a D2 finding is reported only if it holds at both freezing points
(271.35 K and 273.15 K) and, when it is about regimes, also at both area cutoffs (1 %/99 %
and 5 %/95 %). Here "holds" means the 95 % interval is on the same side of the reference
(zero for a difference, one for a D4 ratio) in every setting. The verdicts are:

    holds        same side, interval clear of the reference, in every setting
    not robust   clear of the reference in some settings only
    not found    never clear of the reference ("no evidence", not "no difference")

Model comparisons are paired: both methods are scored on the same simulations and the same
resampled planets. Many pairs are tested with no multiple-comparison correction, and only
one training seed is released, so read single borderline results with caution.

f_open is a surface-temperature threshold proxy; the benchmark has no sea-ice variable.
"""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
import metrics as m  # noqa: E402

TABLES = PROJECT / "results" / "tables"
TAGS = ("sea", "fresh")          # Tf = 271.35 K, 273.15 K
CUTOFFS = (0.01, 0.05)
MIN_N = 10
N_BOOT = 10_000


def save(frame, name):
    frame.to_csv(TABLES / name, index=False, float_format="%.6f")
    print(f"  wrote {name} ({len(frame)} rows)")


def verdict(low, high, reference=0.0):
    """Gate C verdict and direction from one interval per threshold setting."""
    low, high = np.asarray(low, dtype=float), np.asarray(high, dtype=float)
    # An interval entirely above (or below) the reference is evidence of a real offset; one
    # that straddles it is not.
    above, below = low > reference, high < reference  # a missing interval counts as neither
    if above.all():
        return "holds", "above"
    if below.all():
        return "holds", "below"
    if above.any() or below.any():
        return "not robust", ""
    return "not found", ""


def interval(values, planets):
    """Mean of each column with a planet-clustered bootstrap interval."""
    # Planets are redrawn with repeats; both GCM runs of a planet always stay together.
    return m.cluster_bootstrap(lambda v: v.mean(axis=0), planets, values, n_boot=N_BOOT)[:3]


def add_regimes(sims):
    """Regimes of truth and emulator for every (Tf, cutoff) setting."""
    # Reclassify truth and emulator together under each definition, so a changed threshold
    # moves the answer key as well as the prediction. Keys read e.g. 'fresh_5'.
    for tag in TAGS:
        for cutoff in CUTOFFS:
            key = f"{tag}_{int(cutoff * 100)}"
            sims[f"true_{key}"] = m.classify_regime(sims[f"f_open_true_{tag}"], cutoff)
            sims[f"emu_{key}"] = m.classify_regime(sims[f"f_open_emu_{tag}"], cutoff)
            sims[f"correct_{key}"] = (sims[f"true_{key}"] == sims[f"emu_{key}"]).astype(float)
    # Same classification as Step 4 at the primary setting.
    assert (sims["true_sea_1"] == sims["regime_true"]).all()
    assert (sims["emu_sea_1"] == sims["regime_emu"]).all()
    return [f"{tag}_{int(c * 100)}" for tag in TAGS for c in CUTOFFS]


def regime_counts(sims, settings):
    """How the true counts and each method's correct counts move with the thresholds."""
    # n_true: how many climates are truly in the regime; n_correct: of those, how many the
    # emulator also puts there; n_predicted: how many it puts there in total. n_all and n_any
    # are the planet counts that decide whether rates may be reported (Gate A).
    rows = []
    for (subset, method), part in sims.groupby(["subset", "method"], sort=False):
        for key in settings:
            tag, cutoff = key.split("_")
            for regime in m.REGIMES:
                is_true = part[f"true_{key}"] == regime
                by_planet = is_true.groupby(part["planet_id"])
                rows.append({"subset": subset, "method": method, "tf": tag,
                             "cutoff_percent": int(cutoff), "regime": regime,
                             "n_true": int(is_true.sum()),
                             "n_correct": int((is_true & (part[f"emu_{key}"] == regime)).sum()),
                             "n_predicted": int((part[f"emu_{key}"] == regime).sum()),
                             "n_all": int(by_planet.all().sum()),
                             "n_any": int(by_planet.any().sum())})
    return pd.DataFrame(rows)


def bias_gate(sims):
    """Does each method's mean change in open-ocean fraction differ from zero at both Tf?"""
    rows = []
    for (subset, method), part in sims.groupby(["subset", "method"], sort=False):
        # Pooled, then per GCM. With only one GCM the pooled row would merely repeat it.
        groups = [("all", part)] + list(part.groupby("gcm"))
        if part["gcm"].nunique() == 1:
            groups = groups[1:]
        for gcm, group in groups:
            # delta_f_open: net change in open-ocean area (emulator minus GCM). false_ocean and
            # false_ice: the two kinds of error, which cancel inside the net change.
            for quantity in ("delta_f_open", "false_ocean", "false_ice"):
                columns = [f"{quantity}_{tag}" for tag in TAGS]
                est, low, high = interval(group[columns].to_numpy(float),
                                          group["planet_id"].to_numpy())
                row = {"subset": subset, "method": method, "gcm": gcm, "quantity": quantity,
                       "n_planets": group["planet_id"].nunique()}
                for i, tag in enumerate(TAGS):
                    row[f"{tag}"], row[f"{tag}_lo"], row[f"{tag}_hi"] = est[i], low[i], high[i]
                # false ocean / false ice are areas (never negative): only the bias is gated.
                if quantity == "delta_f_open":
                    row["verdict"], row["direction"] = verdict(low, high)
                    if row["n_planets"] < MIN_N:
                        row["verdict"], row["direction"] = "descriptive only", ""
                rows.append(row)
    return pd.DataFrame(rows)


def comparisons(sims, settings):
    """Every pair of methods on the same simulations. Difference = method_a minus method_b."""
    # name -> (diagnostic, list of (setting, column), larger is better, restrict to Snowballs)
    specs = {
        "abs_Ts_bias_K": ("D1", [("-", "bias_global_abs")], False, False),
        "abs_delta_f_open": ("D2", [(t, f"delta_f_open_{t}_abs") for t in TAGS], False, False),
        "regime_accuracy": ("D2", [(k, f"correct_{k}") for k in settings], True, False),
        "snowball_accuracy": ("D2", [(k, f"correct_{k}") for k in settings], True, True),
        "abs_toa_error_Wm2": ("D3", [("-", "toa_abs_error")], False, False),
        "abs_albedo_error": ("D3", [("-", "albedo_abs_error")], False, False),
        "abs_greenhouse_error": ("D3", [("-", "greenhouse_abs_error")], False, False),
    }
    rows = []
    for subset, part in sims.groupby("subset", sort=False):
        # All pairs of methods at once: one column per method, one row per simulation, so every
        # resample of planets is applied to all methods identically (a paired test).
        methods = sorted(part["method"].unique())
        pairs = list(combinations(range(len(methods)), 2))
        a, b = [i for i, _ in pairs], [j for _, j in pairs]
        planet = part.pivot(index="simulation_id", columns="method", values="planet_id")
        assert planet.notna().all().all() and planet.nunique(axis=1).eq(1).all()
        planets = planet.iloc[:, 0].to_numpy()
        for name, (diagnostic, columns, higher_better, snowballs) in specs.items():
            print(f"  {subset}: {name}", flush=True)
            results = []
            # D2 quantities are repeated for each threshold definition; D1 and D3 have only one.
            for setting, column in columns:
                wide = part.pivot(index="simulation_id", columns="method", values=column)[methods]
                values = wide.to_numpy(float)
                keep = np.isfinite(values).all(axis=1)  # flux errors: drop missing truth
                if snowballs:
                    truth = part.pivot(index="simulation_id", columns="method",
                                       values=f"true_{setting}")[methods[0]]
                    keep &= truth.to_numpy() == m.SNOWBALL
                # For Snowball accuracy only true Snowballs are kept, and which ones those are depends
                # on the definition.
                x, p = values[keep], planets[keep]
                n_planets = len(np.unique(p))
                est, low, high, _ = m.cluster_bootstrap(
                    lambda v: v.mean(axis=0)[a] - v.mean(axis=0)[b], p, x, n_boot=N_BOOT)
                if n_planets < MIN_N:
                    low, high = np.full_like(est, np.nan), np.full_like(est, np.nan)
                results.append((setting, x.mean(axis=0), est, low, high, len(x), n_planets))
            # Turn the intervals into one verdict per pair, and name the better method only if the
            # result holds in every setting.
            for k, (i, j) in enumerate(pairs):
                call, side = verdict([r[3][k] for r in results], [r[4][k] for r in results])
                if min(r[6] for r in results) < MIN_N:
                    call, side = "too few planets", ""
                better = ""
                if call == "holds":
                    better = methods[i] if (side == "above") == higher_better else methods[j]
                for setting, means, est, low, high, n, n_planets in results:
                    rows.append({"subset": subset, "diagnostic": diagnostic, "quantity": name,
                                 "method_a": methods[i], "method_b": methods[j],
                                 "setting": setting, "n_simulations": n, "n_planets": n_planets,
                                 "mean_a": means[i], "mean_b": means[j], "difference": est[k],
                                 "lo": low[k], "hi": high[k], "verdict": call, "better": better})
    return pd.DataFrame(rows)


def yardstick_gate():
    """D4 open-ocean ratios must be on the same side of 1 at both Tf."""
    t = pd.read_csv(TABLES / "d4_yardstick.csv")
    t = t[t["diagnostic"] == "D2"]
    # Ratio below 1: the emulator is closer to its GCM than the two GCMs are to each other.
    rows = []
    for key, part in t.groupby(["subset", "method", "prediction"], sort=False):
        part = part.set_index("quantity").loc[[f"f_open_{tag}" for tag in TAGS]]
        for statistic in ("mean_ratio", "median_ratio"):
            row = dict(zip(("subset", "method", "prediction"), key), statistic=statistic)
            for tag, (_, r) in zip(TAGS, part.iterrows()):
                row[tag], row[f"{tag}_lo"], row[f"{tag}_hi"] = (
                    r[statistic], r[f"{statistic}_lo"], r[f"{statistic}_hi"])
            row["verdict"], row["direction"] = verdict(part[f"{statistic}_lo"],
                                                       part[f"{statistic}_hi"], reference=1.0)
            rows.append(row)
    return pd.DataFrame(rows)


def mean_vs_samples_gate():
    """Is the mean map's f_open error smaller than the 64-sample average's, at both Tf?"""
    t = pd.read_csv(TABLES / "mean_vs_samples_per_sim.csv")
    rows = []
    for (subset, method), part in t.groupby(["subset", "method"], sort=False):
        # Per simulation: |error of mean map| minus |error of 64-sample average|.
        difference = np.column_stack(
            [(part[f"f_open_mean_map_{tag}"] - part[f"f_open_true_{tag}"]).abs()
             - (part[f"f_open_sample_avg_{tag}"] - part[f"f_open_true_{tag}"]).abs()
             for tag in TAGS])
        est, low, high = interval(difference, part["planet_id"].to_numpy())
        row = {"subset": subset, "method": method}
        for i, tag in enumerate(TAGS):
            row[tag], row[f"{tag}_lo"], row[f"{tag}_hi"] = est[i], low[i], high[i]
        row["verdict"], row["direction"] = verdict(low, high)  # below 0: mean map closer
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    sims = pd.read_csv(TABLES / "audit_per_simulation.csv")
    settings = add_regimes(sims)
    print("Gate C and paired comparisons")
    save(regime_counts(sims, settings), "gate_c_regime_counts.csv")
    save(bias_gate(sims), "gate_c_f_open_bias.csv")
    save(yardstick_gate(), "gate_c_d4_f_open.csv")
    save(mean_vs_samples_gate(), "gate_c_mean_vs_samples.csv")
    save(comparisons(sims, settings), "paired_comparisons.csv")


if __name__ == "__main__":
    main()
