"""Step 5 (D4): is an emulator's error larger or smaller than the UM-vs-ExoCAM disagreement?

Uses the `shared_planets` test sets, where every planet was simulated by both GCMs. For each
D1-D3 quantity of a simulation (one number per map):

    ratio = typical |emulator - GCM| / typical |UM - ExoCAM|

A ratio below 1 means the emulator is closer to the GCM it imitates than the two GCMs are to
each other. It is a ratio of aggregates over planets (mean primary, median alongside), not
upstream `relative_rmse`. Quantities are whole-map numbers, so spatial errors that cancel in
a mean are not counted here.

f_open is a surface-temperature threshold proxy; the benchmark has no sea-ice variable.
"""

import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import thousandworlds as tw

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
import metrics as m  # noqa: E402

# Reuse the Step 4 loaders and per-simulation diagnostics (a module name cannot start with a
# digit, so it is imported from its path).
_spec = importlib.util.spec_from_file_location("audit", PROJECT / "scripts" / "03_audit_models.py")
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)

SUBSETS = ("multi-partial", "multi-complete")
PROTOCOL = "shared_planets"
GCMS = ("um", "exocam")  # column order of every (pairs, 2) array

# D4 quantity -> (diagnostic, name used in the tables)
QUANTITIES = {"Ts_global_K": "D1", "Ts_dayside_K": "D1", "Ts_nightside_K": "D1",
              "f_open_sea": "D2", "f_open_fresh": "D2",
              "toa_Wm2": "D3", "albedo": "D3", "greenhouse": "D3"}


def load_pairs(subset):
    """Truth for one shared-planet test set, plus the row numbers of each (UM, ExoCAM) pair."""
    s = audit.load_truth(subset, PROTOCOL)
    meta = s["meta"].reset_index(drop=True)
    assert s["meta"].index.equals(meta.index), "pair indices must be row positions"
    pairs = np.array(tw.evaluate._shared_planet_pair_indices(s["meta"]))[:, ::-1]  # (um, exocam)
    gcm, planet = meta["gcm_label"].to_numpy(), meta["planet_id"].to_numpy()
    assert (gcm[pairs] == np.array(GCMS)).all()
    assert (planet[pairs[:, 0]] == planet[pairs[:, 1]]).all()
    return s, pairs, planet[pairs[:, 0]]


def point_file(folder):
    mean = folder / f"predictions_{PROTOCOL}_mean.npz"
    return mean if mean.exists() else folder / f"predictions_{PROTOCOL}.npz"


def rmse_check(path, folder, subset):
    """The prediction file must reproduce its released RMSE with the official scorer."""
    released = json.loads((folder / f"metrics_{PROTOCOL}.json").read_text())["rmse"]["per_variable"]
    result = tw.evaluate.score(path, data_dir=audit.DATA, subset=subset, protocol=PROTOCOL,
                               include_probabilistic=False)["rmse"]["per_variable"]
    return [{"subset": subset, "method": folder.name, "variable": v, "released": released[v],
             "recomputed": result[v], "passed": abs(result[v] - released[v]) < 1e-3}
            for v in audit.FIELDS]


def scalars(s, maps, table, tag, w):
    """One number per simulation for every D4 quantity, for truth or emulator maps."""
    ts = maps["surface_temperature"]
    return {"Ts_global_K": m.global_mean(ts, w), "Ts_dayside_K": m.dayside_mean(ts, w),
            "Ts_nightside_K": m.nightside_mean(ts, w),
            "f_open_sea": table[f"f_open_{tag}_sea"].to_numpy(),
            "f_open_fresh": table[f"f_open_{tag}_fresh"].to_numpy(),
            # NaN where the true fluxes are missing, so yardstick drops that pair.
            "toa_Wm2": table[f"toa_{tag}"].to_numpy(),
            "albedo": table[f"albedo_{tag}"].to_numpy(),
            "greenhouse": table[f"greenhouse_{tag}"].to_numpy()}


def sample_scalars(subset, method, s, emu, w):
    """f_open and greenhouse parameter averaged over the 64 samples (they are nonlinear)."""
    for path in (PROJECT / "data" / subset / method / f"predictions_{PROTOCOL}_samples_3var.npz",
                 audit.MODELS / subset / method / f"predictions_{PROTOCOL}.npz"):
        if path.exists():
            break
    else:
        raise FileNotFoundError(f"no sample file for {subset}/{method}")
    with np.load(path, allow_pickle=False) as npz:
        assert np.array_equal(npz["simulation_id"], s["ids"])
        names = [tw.public_name(n) for n in npz["field_names"].tolist()]
    j_ts, j_olr = names.index("surface_temperature"), names.index("olr")
    values = {"f_open_sea": [], "f_open_fresh": [], "greenhouse": []}
    for sample in audit.iter_samples(path):
        ts = sample[:, j_ts]
        values["f_open_sea"].append(m.f_open(ts, w, audit.TF_PRIMARY))
        values["f_open_fresh"].append(m.f_open(ts, w, audit.TF_FRESH))
        values["greenhouse"].append(m.greenhouse_parameter(sample[:, j_olr], ts, w))
    out = {name: np.mean(v, axis=0) for name, v in values.items()}
    out["greenhouse"] = np.where(np.isfinite(emu["greenhouse"]), out["greenhouse"], np.nan)
    return out


def summarise(true, emu, planets):
    """yardstick() for one quantity, with 95 % intervals from resampling planets."""
    keep = np.isfinite(true).all(axis=1) & np.isfinite(emu).all(axis=1)
    true, emu, planets = true[keep], emu[keep], planets[keep]
    row = m.yardstick(emu, true)

    def ratios(e, t):
        result = m.yardstick(e, t)
        return np.array([result["mean_ratio"], result["median_ratio"]])

    with warnings.catch_warnings():  # a resample can have zero disagreement (ratio undefined)
        warnings.simplefilter("ignore", RuntimeWarning)
        _, low, high, n_valid = m.cluster_bootstrap(ratios, planets, emu, true,
                                                    n_boot=audit.N_BOOT)
    for i, name in enumerate(("mean_ratio", "median_ratio")):
        usable = n_valid[i] >= 0.95 * audit.N_BOOT  # otherwise no interval
        row[f"{name}_lo"] = low[i] if usable else np.nan
        row[f"{name}_hi"] = high[i] if usable else np.nan
        row[f"{name}_n_boot_valid"] = int(n_valid[i])
    for j, gcm in enumerate(GCMS):  # emulator error for each GCM separately
        row[f"mean_error_{gcm}"] = float(np.abs(emu[:, j] - true[:, j]).mean())
    return row


def main():
    w = tw.load_latitude_weights()
    checks, summary, per_pair = [], [], []
    for subset in SUBSETS:
        s, pairs, planets = load_pairs(subset)
        print(f"{subset}: {len(pairs)} UM/ExoCAM pairs", flush=True)
        for folder in sorted(f for f in (audit.MODELS / subset).iterdir() if f.is_dir()):
            method, path = folder.name, point_file(folder)
            if not path.exists():
                print(f"  {method}: no prediction file, skipped")
                continue
            print(f"  {method}", flush=True)
            check = rmse_check(path, folder, subset)
            checks += check
            if not all(row["passed"] for row in check):
                audit.save(pd.DataFrame(checks), "d4_rmse_check.csv")
                sys.exit(f"RMSE check failed for {subset}/{method}: stopping before D4.")
            pred = audit.load_point_prediction(path, s)
            table = audit.per_simulation(subset, method, s, pred, w)
            true = scalars(s, s["truth"], table, "true", w)
            emu = scalars(s, pred, table, "emu", w)
            predictions = {"point": emu}
            if (folder / f"predictions_{PROTOCOL}_mean.npz").exists():  # probabilistic method
                predictions["samples"] = sample_scalars(subset, method, s, emu, w)
            for source, values in predictions.items():
                for quantity, value in values.items():
                    t, e = true[quantity][pairs], value[pairs]
                    tag = {"subset": subset, "method": method, "prediction": source,
                           "diagnostic": QUANTITIES[quantity], "quantity": quantity}
                    summary.append({**tag, **summarise(t, e, planets)})
                    per_pair.append(pd.DataFrame({
                        **tag, "planet_id": planets,
                        "true_um": t[:, 0], "true_exocam": t[:, 1],
                        "emu_um": e[:, 0], "emu_exocam": e[:, 1],
                        "abs_error_um": np.abs(e[:, 0] - t[:, 0]),
                        "abs_error_exocam": np.abs(e[:, 1] - t[:, 1]),
                        "abs_disagreement": np.abs(t[:, 0] - t[:, 1])}))

    print("\nTables")
    audit.save(pd.DataFrame(checks), "d4_rmse_check.csv")
    audit.save(pd.DataFrame(summary), "d4_yardstick.csv")
    audit.save(pd.concat(per_pair, ignore_index=True), "d4_per_pair.csv")


if __name__ == "__main__":
    main()
