"""Step 4: audit the released emulator predictions on each standard test set.

First Gate B: reproduce the released seed-0 RMSEs with the official scorer. If it fails,
the script stops and no diagnostic is written. Then D1-D3 for every method with a
prediction file on disk. All numbers go to results/tables/*.csv.

f_open is a surface-temperature threshold proxy; the benchmark has no sea-ice variable.
"""

import json
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import thousandworlds as tw

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
import metrics as m  # noqa: E402

UPSTREAM = PROJECT.parent / "ThousandWorlds"
DATA = UPSTREAM / "dataset"
MODELS = UPSTREAM / "results" / "models"
TABLES = PROJECT / "results" / "tables"

# Freezing points [K] of seawater (primary) and fresh water (sensitivity check).
TF_PRIMARY, TF_FRESH = 271.35, 273.15
# CUTOFF: open-ocean fraction below which a planet is a Snowball (above 1 - CUTOFF,
# Ice-Free). MIN_N: fewest cases for a percentage or interval. N_BOOT: bootstrap repeats.
CUTOFF = 0.01
MIN_N = 10
N_BOOT = 10_000
BINS = {"Ts_true": [-np.inf, 220, 250, 280, np.inf], "S0": [500, 800, 1100, 1500]}  # METHODS.md
FIELDS = ("surface_temperature", "asr", "olr")


def save(frame, name):
    TABLES.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLES / name, index=False, float_format="%.6f")
    print(f"  wrote {name} ({len(frame)} rows)")


# --- Gate B -----------------------------------------------------------------------------

def gate_b():
    """Score GPLFR (mean file) and PCA-MLP with upstream evaluate.py against saved values."""
    rows = []
    # If our scoring reproduces the published errors, the files, test order and units are
    # being read correctly. RMSE = root-mean-square error.
    for method, filename in (("gplfr", "predictions_mean.npz"), ("pca_mlp", "predictions.npz")):
        folder = MODELS / "multi-partial" / method
        reference = json.loads((folder / "metrics_standard.json").read_text())["rmse"]["per_variable"]
        result = tw.evaluate.score(folder / filename, data_dir=DATA, subset="multi-partial",
                                   include_probabilistic=False)["rmse"]["per_variable"]
        for variable in FIELDS:
            diff = result[variable] - reference[variable]
            rows.append({"method": method, "variable": variable, "released": reference[variable],
                         "recomputed": result[variable], "difference": diff,
                         "passed": abs(diff) < 1e-3})
    table = pd.DataFrame(rows)
    save(table, "gate_b.csv")
    print(table.to_string(index=False))
    if not table["passed"].all():
        sys.exit("GATE B FAILED: stopping before any diagnostic.")
    print("GATE B PASSED")


# --- Per-simulation diagnostics ---------------------------------------------------------

def load_truth(subset, protocol="standard"):
    """True Ts, ASR, OLR maps and their masks for one test set (other fields are dropped)."""
    b = tw.load(subset, protocol, data_dir=DATA)
    cols = [b.field_names.index(name) for name in FIELDS]
    truth = {name: b.Y_test[:, j].copy() for name, j in zip(FIELDS, cols)}
    mask = {name: b.field_mask_test[:, j].copy() for name, j in zip(FIELDS, cols)}
    meta = b.meta_test[["simulation_id", "planet_id", "gcm_label", "stellar_flux"]].copy()
    return {"truth": truth, "mask": mask, "meta": meta, "ids": b.test_ids,
            "names": b.field_names, "raw_names": b.raw_field_names, "cols": cols}


def point_prediction_file(folder):
    """Probabilistic methods are judged on their _mean file, the others on predictions.npz."""
    mean = folder / "predictions_mean.npz"
    return mean if mean.exists() else folder / "predictions.npz"


def load_point_prediction(path, s):
    # The official loader also checks simulation order and field names.
    pred = tw.evaluate._load_point_predictions(
        path, expected_ids=s["ids"], expected_field_names=s["names"],
        raw_field_names=s["raw_names"])
    assert pred.shape[0] == 1, f"{path} is not a single point prediction"
    out = {name: pred[0, :, j].copy() for name, j in zip(FIELDS, s["cols"])}
    for name, values in out.items():
        assert np.isfinite(values[s["mask"][name]]).all(), f"non-finite {name} in {path}"
    return out


def per_simulation(subset, method, s, pred, w):
    """One row per test simulation with every D1-D3 scalar, for truth and emulator."""
    truth, mask = s["truth"], s["mask"]
    assert mask["surface_temperature"].all(), "Ts missing"
    ts_t, ts_e = truth["surface_temperature"], pred["surface_temperature"]
    meta = s["meta"]
    s0 = meta["stellar_flux"].to_numpy(dtype=float)
    row = pd.DataFrame({"subset": subset, "method": method,
                        "simulation_id": meta["simulation_id"].to_numpy(),
                        "planet_id": meta["planet_id"].to_numpy(),
                        "gcm": meta["gcm_label"].to_numpy(), "S0": s0,
                        "Ts_true": m.global_mean(ts_t, w)})
    # D1: emulator minus GCM surface temperature [K]; positive means the emulator is too warm.
    # The planets keep one face to the star, so dayside and nightside are reported separately.
    row["bias_global"], row["bias_dayside"] = m.ts_bias(ts_e, ts_t, w)
    row["bias_nightside"] = m.nightside_mean(ts_e.astype(float) - ts_t, w)

    for tag, tf in (("sea", TF_PRIMARY), ("fresh", TF_FRESH)):
        row[f"f_open_true_{tag}"] = m.f_open(ts_t, w, tf)
        row[f"f_open_emu_{tag}"] = m.f_open(ts_e, w, tf)
        row[f"delta_f_open_{tag}"] = row[f"f_open_emu_{tag}"] - row[f"f_open_true_{tag}"]
        row[f"false_ocean_{tag}"], row[f"false_ice_{tag}"] = m.false_ocean_ice(ts_e, ts_t, w, tf)
    # Regime of each planet according to the GCM and according to the emulator.
    row["regime_true"] = m.classify_regime(row["f_open_true_sea"], CUTOFF)
    row["regime_emu"] = m.classify_regime(row["f_open_emu_sea"], CUTOFF)

    # D3: are the emulator's temperature and radiation maps physically consistent?
    #   toa        absorbed starlight minus emitted heat; near zero for an equilibrium climate
    #   albedo     fraction of incoming starlight reflected back to space
    #   greenhouse fraction of surface thermal emission that does not escape to space
    #   neg_*      physically impossible negative radiation: area, size and worst grid cell
    # D3 needs both fluxes; simulations lacking either stay NaN.
    ok = mask["asr"] & mask["olr"]
    for tag, maps in (("true", truth), ("emu", pred)):
        asr, olr, ts = maps["asr"][ok], maps["olr"][ok], maps["surface_temperature"][ok]
        values = {"toa": m.toa_imbalance(asr, olr, w),
                  "albedo": m.bond_albedo(asr, s0[ok], w),
                  "greenhouse": m.greenhouse_parameter(olr, ts, w),
                  "neg_asr_area": m.negative_area_fraction(asr, w),
                  "neg_olr_area": m.negative_area_fraction(olr, w),
                  "neg_asr_flux": m.negative_magnitude(asr, w),
                  "min_asr": asr.min(axis=(-2, -1))}
        for name, value in values.items():
            row[f"{name}_{tag}"] = np.nan
            row.loc[ok, f"{name}_{tag}"] = value
    for name in ("toa", "albedo", "greenhouse"):
        row[f"{name}_error"] = row[f"{name}_emu"] - row[f"{name}_true"]
        row[f"{name}_abs_error"] = row[f"{name}_error"].abs()
    row["toa_abs_emu"] = row["toa_emu"].abs()
    row["bias_global_abs"] = row["bias_global"].abs()
    row["delta_f_open_sea_abs"] = row["delta_f_open_sea"].abs()
    row["delta_f_open_fresh_abs"] = row["delta_f_open_fresh"].abs()
    return row


# --- Reference: what spectral truncation alone does to the TRUE ASR ------------------------

def t21_reference(subset, s, w):
    """Negative-ASR measures for true maps rebuilt from their T21 spectral coefficients.

    The coefficient archive stores ASR divided by F_star, so it is multiplied back here.
    The reconstruction is compared with the grid truth to confirm the units.
    """
    b = tw.load(subset, data_dir=DATA, space="spectral")
    assert np.array_equal(b.test_ids, s["ids"])
    ok = s["mask"]["asr"]
    j = b.field_names.index("asr")
    f_star = s["meta"]["stellar_flux"].to_numpy(dtype=float)[ok, None, None]
    # Many emulators work with a smoothed (spherical-harmonic, T21) form of each map, which
    # itself dips below zero near the sharp day-night edge. Applying it to the true maps
    # shows how much negative ASR that smoothing alone explains.
    rebuilt = np.asarray(tw.to_grid(b.Y_test[ok, j:j + 1]), dtype=float)[:, 0] * f_star
    error = np.abs(rebuilt - s["truth"]["asr"][ok])
    assert error.mean() < 5.0, "T21 reconstruction does not match the grid truth in W m^-2"
    return {"subset": subset, "n_simulations": int(ok.sum()),
            "mean_abs_reconstruction_error": error.mean(),
            "neg_asr_area": m.negative_area_fraction(rebuilt, w).mean(),
            "neg_asr_flux": m.negative_magnitude(rebuilt, w).mean(),
            "median_min_asr": np.median(rebuilt.min(axis=(-2, -1))),
            "worst_min_asr": rebuilt.min()}


# --- Summaries --------------------------------------------------------------------------

def gcm_groups(table):
    """Pooled first, then each GCM (METHODS.md: report per GCM as well as pooled)."""
    yield "all", table
    for gcm in sorted(table["gcm"].unique()):
        yield gcm, table[table["gcm"] == gcm]


def mean_with_ci(group, columns):
    """Means with 95 % intervals from a bootstrap over planet_id."""
    def statistic(values):
        with warnings.catch_warnings():  # a resample can lack any flux value
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(values, axis=0)

    # Bootstrap: redraw the planets at random, with repeats, many times and see how much the
    # mean varies. All runs of one planet are drawn together because they are not independent.
    estimate, low, high, _ = m.cluster_bootstrap(
        statistic, group["planet_id"].to_numpy(), group[columns].to_numpy(float), n_boot=N_BOOT)
    out = {}
    for i, column in enumerate(columns):
        out[column], out[f"{column}_lo"], out[f"{column}_hi"] = estimate[i], low[i], high[i]
    return out


def d1_summary(table):
    """D1 rows for one method: pooled and per GCM, overall and in each fixed bin."""
    # D1: mean temperature bias overall, by true global-mean Ts and by stellar flux S0.
    columns = ["bias_global", "bias_dayside", "bias_nightside", "bias_global_abs"]
    rows = []
    for gcm, part in gcm_groups(table):
        selections = [("overall", "all", part)]
        for variable, edges in BINS.items():
            index = m.bin_index(part[variable], edges)
            for i, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
                selections.append((variable, f"{low:g} to {high:g}", part[index == i]))
        for variable, label, group in selections:
            n_planets = group["planet_id"].nunique()
            row = {"gcm": gcm, "binned_by": variable, "bin": label, "n_simulations": len(group),
                   "n_planets": n_planets, "descriptive_only": n_planets < MIN_N}
            if n_planets >= MIN_N:
                row.update(mean_with_ci(group, columns))
            elif len(group):  # count and mean only, no interval
                row.update({c: group[c].mean() for c in columns})
            rows.append(row)
    return rows


def d2_summary(table):
    """D2 open-ocean proxy errors for one method, pooled and per GCM."""
    # D2: change in open-ocean fraction, plus area wrongly made ocean or wrongly made ice
    # (these can cancel in the net change). Repeated for both freezing points.
    columns = [f"{name}_{tag}" for tag in ("sea", "fresh")
               for name in ("delta_f_open", "false_ocean", "false_ice")]
    columns += ["delta_f_open_sea_abs", "delta_f_open_fresh_abs"]
    return [{"gcm": gcm, "n_simulations": len(part), "n_planets": part["planet_id"].nunique(),
             **mean_with_ci(part, columns)} for gcm, part in gcm_groups(table)]


def d3_summary(table):
    """D3 energy-budget consistency for one method, pooled and per GCM."""
    # D3: average imbalance, errors against the GCM and unphysical negative radiation.
    columns = ["toa_true", "toa_emu", "toa_abs_emu", "toa_error", "toa_abs_error",
               "albedo_error", "albedo_abs_error", "greenhouse_error", "greenhouse_abs_error",
               "neg_asr_area_emu", "neg_olr_area_emu", "neg_asr_flux_emu"]
    rows = []
    for gcm, part in gcm_groups(table):
        part = part.dropna(subset=["toa_emu"])
        rows.append({"gcm": gcm, "n_simulations": len(part),
                     "n_planets": part["planet_id"].nunique(), **mean_with_ci(part, columns),
                     "max_neg_asr_area_emu": part["neg_asr_area_emu"].max(),
                     "median_min_asr_emu": part["min_asr_emu"].median(),
                     "worst_min_asr_emu": part["min_asr_emu"].min()})
    return rows


def confusion_rows(table):
    """Regime confusion matrix in long (one row per cell) form."""
    rows = []
    for gcm, part in gcm_groups(table):
        # Counts of true regime (rows) against emulated regime (columns).
        matrix = m.confusion_matrix(part["regime_true"], part["regime_emu"])
        for i, true in enumerate(m.REGIMES):
            for j, predicted in enumerate(m.REGIMES):
                rows.append({"gcm": gcm, "true_regime": true, "predicted_regime": predicted,
                             "count": matrix[i, j]})
    return rows


def rate_rows(table, subset):
    """Share of each true regime that the emulator classifies correctly, under Gate A rules."""
    # n_all: unique planets in this regime in all of their runs (decides pooled reporting).
    rows = []
    for regime in m.REGIMES:
        by_planet = (table["regime_true"] == regime).groupby(table["planet_id"])
        n_all, n_any = int(by_planet.all().sum()), int(by_planet.any().sum())
        for gcm, part in gcm_groups(table):
            if subset == "single-complete" and gcm == "all":
                continue  # one GCM only; Gate A pooling does not apply
            inside = part[part["regime_true"] == regime]
            n, correct = len(inside), int((inside["regime_emu"] == regime).sum())
            row = {"gcm": gcm, "true_regime": regime, "n_true": n, "n_correct": correct,
                   "n_all": n_all, "n_any": n_any, "status": "counts only",
                   "interval": "", "rate": np.nan, "lo": np.nan, "hi": np.nan}
            # Gate A concerns the multi subsets; single-complete uses the per-GCM minimum.
            gated = subset != "single-complete"
            enough = n >= MIN_N and (not gated or n_any >= MIN_N)
            if enough:
                label = "reportable" if not gated or n_all >= MIN_N else "exploratory"
                row.update(status=label, rate=correct / n)
                # Pooled rates can include a planet twice (two GCMs), so they use the planet bootstrap;
                # within one GCM each planet appears once, so the Wilson interval for a proportion applies.
                if gcm == "all":
                    hit = (inside["regime_emu"] == regime).to_numpy(float)
                    _, lo, hi, _ = m.cluster_bootstrap(
                        np.mean, inside["planet_id"].to_numpy(), hit, n_boot=N_BOOT)
                    row.update(interval="bootstrap over planet_id", lo=float(lo), hi=float(hi))
                else:
                    lo, hi = m.wilson_interval(correct, n)
                    row.update(interval="Wilson", lo=lo, hi=hi)
            rows.append(row)
    return rows


# --- Probabilistic methods: mean prediction against the 64 samples --------------------------------------

def iter_samples(path):
    """Yield one sample (simulations, fields, lat, lon) at a time; the file is too big to hold."""
    with zipfile.ZipFile(path) as archive, archive.open("predictions.npy") as f:
        version = np.lib.format.read_magic(f)
        read = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = read(f)
        assert not fortran and len(shape) == 5
        size = int(np.prod(shape[1:])) * dtype.itemsize
        for _ in range(shape[0]):
            buffer = f.read(size)
            assert len(buffer) == size, "truncated prediction file"
            yield np.frombuffer(buffer, dtype=dtype).reshape(shape[1:])


def sample_file(subset, method):
    """Local Ts/ASR/OLR cut of the ensemble if present, else the full upstream file.

    Only call this for probabilistic methods: for the others predictions.npz is one sample.
    """
    for path in (PROJECT / "data" / subset / method / "predictions_samples_3var.npz",
                 MODELS / subset / method / "predictions.npz"):
        if path.exists():
            return path
    return None


def mean_vs_samples(path, s, table, w):
    """Per simulation: nonlinear diagnostics from the mean map against the sample average."""
    with np.load(path, allow_pickle=False) as npz:
        assert np.array_equal(npz["simulation_id"], s["ids"])
        names = [tw.public_name(n) for n in npz["field_names"].tolist()]
    # Columns are looked up by name: the reduced files hold only three fields.
    j_ts, j_olr = names.index("surface_temperature"), names.index("olr")
    # A probabilistic emulator gives 64 possible climates. Thresholds and Ts^4 are nonlinear,
    # so "average the maps, then diagnose" differs from "diagnose each, then average".
    fractions, greenhouse = {"sea": [], "fresh": []}, []
    for sample in iter_samples(path):
        ts = sample[:, j_ts]
        for tag, tf in (("sea", TF_PRIMARY), ("fresh", TF_FRESH)):
            fractions[tag].append(m.f_open(ts, w, tf))
        greenhouse.append(m.greenhouse_parameter(sample[:, j_olr], ts, w))  # per sample
    out = table[["subset", "method", "simulation_id", "planet_id", "gcm", "regime_true",
                 "regime_emu"]].rename(columns={"regime_emu": "regime_from_mean"})
    out["n_samples"] = len(greenhouse)
    for tag in ("sea", "fresh"):
        out[f"f_open_true_{tag}"] = table[f"f_open_true_{tag}"]
        out[f"f_open_mean_map_{tag}"] = table[f"f_open_emu_{tag}"]
        out[f"f_open_sample_avg_{tag}"] = np.mean(fractions[tag], axis=0)
    probabilities = m.regime_probabilities(np.array(fractions["sea"]), CUTOFF)
    for i, regime in enumerate(m.REGIMES):
        out[f"p_{regime}"] = probabilities[:, i]
    out["regime_most_likely"] = np.array(m.REGIMES)[probabilities.argmax(axis=1)]
    out["greenhouse_mean_map"] = table["greenhouse_emu"]
    out["greenhouse_samples"] = np.where(table["greenhouse_emu"].notna(),
                                         np.mean(greenhouse, axis=0), np.nan)
    return out


def difference_summary(samples):
    """How much the mean map and the samples disagree, and which is closer to the GCM."""
    rows = []
    for gcm, part in gcm_groups(samples):
        diff = (part["f_open_mean_map_sea"] - part["f_open_sample_avg_sea"]).abs()
        green = (part["greenhouse_mean_map"] - part["greenhouse_samples"]).abs()
        rows.append({
            "subset": part["subset"].iat[0], "method": part["method"].iat[0], "gcm": gcm, "n_simulations": len(part),
            "mean_abs_f_open_difference": diff.mean(), "max_abs_f_open_difference": diff.max(),
            "mae_f_open_mean_map": (part["f_open_mean_map_sea"] - part["f_open_true_sea"]).abs().mean(),
            "mae_f_open_sample_avg": (part["f_open_sample_avg_sea"] - part["f_open_true_sea"]).abs().mean(),
            "n_regime_differs": int((part["regime_from_mean"] != part["regime_most_likely"]).sum()),
            "n_correct_mean_map": int((part["regime_from_mean"] == part["regime_true"]).sum()),
            "n_correct_most_likely": int((part["regime_most_likely"] == part["regime_true"]).sum()),
            "mean_abs_greenhouse_difference": green.mean()})
    return rows


def main():
    print("Gate B: released seed-0 RMSE, multi-partial standard")
    gate_b()

    # Weights proportional to the surface area of each latitude row.
    w = tw.load_latitude_weights()
    per_sim, d1, d2, d3, confusion, rates, inventory = [], [], [], [], [], [], []
    samples, sample_summary, reference = [], [], []
    for subset in tw.BENCHMARK_SUBSETS:
        s = load_truth(subset)
        reference.append(t21_reference(subset, s, w))
        folders = [f for f in sorted((MODELS / subset).iterdir()) if f.is_dir()]
        for folder in folders:
            method = folder.name
            path = point_prediction_file(folder)
            inventory.append({"subset": subset, "method": method, "audited": path.exists(),
                              "point_file": path.name if path.exists() else "",
                              "has_samples": (folder / "predictions_mean.npz").exists()
                              and sample_file(subset, method) is not None})
            if not path.exists():
                continue
            print(f"{subset} / {method}", flush=True)
            table = per_simulation(subset, method, s, load_point_prediction(path, s), w)
            per_sim.append(table)
            tag = {"subset": subset, "method": method}
            d1 += [{**tag, **row} for row in d1_summary(table)]
            d2 += [{**tag, **row} for row in d2_summary(table)]
            d3 += [{**tag, **row} for row in d3_summary(table)]
            confusion += [{**tag, **row} for row in confusion_rows(table)]
            rates += [{**tag, **row} for row in rate_rows(table, subset)]
            # Only probabilistic methods ship a mean file next to their samples.
            if (folder / "predictions_mean.npz").exists():  # probabilistic method
                ensemble = sample_file(subset, method)
                assert ensemble is not None, f"no sample file for {subset}/{method}"
                frame = mean_vs_samples(ensemble, s, table, w)
                samples.append(frame)
                sample_summary += difference_summary(frame)

    print("\nTables")
    save(pd.DataFrame(inventory), "methods_audited.csv")
    save(pd.concat(per_sim, ignore_index=True), "audit_per_simulation.csv")
    save(pd.DataFrame(d1), "d1_ts_bias.csv")
    save(pd.DataFrame(d2), "d2_f_open.csv")
    save(pd.DataFrame(confusion), "d2_confusion.csv")
    save(pd.DataFrame(rates), "d2_regime_rates.csv")
    save(pd.DataFrame(d3), "d3_consistency.csv")
    save(pd.DataFrame(reference), "d3_t21_reference.csv")
    if samples:
        save(pd.concat(samples, ignore_index=True), "mean_vs_samples_per_sim.csv")
        save(pd.DataFrame(sample_summary), "mean_vs_samples.csv")


if __name__ == "__main__":
    main()
