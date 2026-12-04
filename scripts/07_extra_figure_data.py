"""Step 7a: write the numbers behind the extra figures to CSV (no plotting here).

  map_mean_error.csv    per grid cell: mean Ts error and how often the open-ocean proxy is wrong
  longitude_profile.csv mean Ts error against longitude from the substellar point
  example_maps.csv      true and emulated Ts for one planet of each regime
  ensemble_coverage.csv how often the truth lies inside the 64-sample ranges (GPLFR, PPCA-ICM)
  released_rmse.csv     the released seed-0 Ts RMSE of every method
  day_night_contrast.csv nightside minus dayside Ts bias, pooled and per GCM

f_open is a surface-temperature threshold proxy; the benchmark has no sea-ice variable.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import thousandworlds as tw
from thousandworlds.viz import _grid

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
import metrics as m  # noqa: E402

_spec = importlib.util.spec_from_file_location("audit", PROJECT / "scripts" / "03_audit_models.py")
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)

SUBSETS = ("multi-partial", "multi-complete")
LEVELS = (0.5, 0.8, 0.9)
EXAMPLE_SUBSET = "multi-partial"
EXAMPLE_METHODS = ("gplfr", "pca_mlp", "knn")
EXAMPLE_RULE_METHOD = "gplfr"
N_BOOT = 2000


def coordinates():
    """Latitude and longitude of cell centres; longitude 0 is the substellar point."""
    lat, lon = _grid(tw.GRID_SHAPE)
    lat, lon = np.asarray(lat), np.asarray(lon)
    lat = lat[:, 0] if lat.ndim == 2 else lat
    lon = lon[0] if lon.ndim == 2 else lon
    dayside = np.abs(lon) < 90
    assert np.array_equal(np.flatnonzero(dayside), np.arange(64)[m.DAYSIDE]), "longitude origin"
    return lat, lon


def grid_frame(lat, lon, **columns):
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    return pd.DataFrame({"lat": la.ravel(), "lon": lo.ravel(),
                         **{k: np.asarray(v).ravel() for k, v in columns.items()}})


def error_maps_and_profiles(w, lat, lon):
    maps, profiles = [], []
    for subset in SUBSETS:
        s = audit.load_truth(subset)
        truth = s["truth"]["surface_temperature"].astype(float)
        planets = s["meta"]["planet_id"].to_numpy()
        for folder in sorted(f for f in (audit.MODELS / subset).iterdir() if f.is_dir()):
            path = audit.point_prediction_file(folder)
            if not path.exists():
                continue
            print(f"  maps: {subset} / {folder.name}", flush=True)
            emu = audit.load_point_prediction(path, s)["surface_temperature"].astype(float)
            error = emu - truth
            warm_emu, warm_true = emu > audit.TF_PRIMARY, truth > audit.TF_PRIMARY
            tag = {"subset": subset, "method": folder.name}
            maps.append(grid_frame(
                lat, lon, mean_error_K=error.mean(axis=0),
                false_ocean_frequency=(warm_emu & ~warm_true).mean(axis=0),
                false_ice_frequency=(~warm_emu & warm_true).mean(axis=0)).assign(**tag))
            # Area-weighted mean over latitude, leaving one value per simulation and longitude.
            by_lon = (error * (w / w.sum())[:, None]).sum(axis=1)
            estimate, low, high, _ = m.cluster_bootstrap(
                lambda v: v.mean(axis=0), planets, by_lon, n_boot=N_BOOT)
            profiles.append(pd.DataFrame({**tag, "lon": lon, "error_K": estimate,
                                          "lo": low, "hi": high}))
    return pd.concat(maps, ignore_index=True), pd.concat(profiles, ignore_index=True)


def day_night_contrast(w):
    """Is the Ts bias larger at night than by day? The difference is taken per simulation, so the
    interval refers to the contrast itself and not to the nightside bias alone."""
    rows = []
    for subset in SUBSETS:
        s = audit.load_truth(subset)
        truth = s["truth"]["surface_temperature"].astype(float)
        planets = s["meta"]["planet_id"].to_numpy()
        gcms = s["meta"]["gcm_label"].to_numpy()
        for folder in sorted(f for f in (audit.MODELS / subset).iterdir() if f.is_dir()):
            path = audit.point_prediction_file(folder)
            if not path.exists():
                continue
            emu = audit.load_point_prediction(path, s)["surface_temperature"].astype(float)
            contrast = m.night_minus_day(emu - truth, w)
            for gcm in ("all", *sorted(set(gcms))):
                keep = np.ones(len(gcms), bool) if gcm == "all" else gcms == gcm
                estimate, low, high, _ = m.cluster_bootstrap(
                    np.mean, planets[keep], contrast[keep], n_boot=audit.N_BOOT)
                rows.append({"subset": subset, "method": folder.name, "gcm": gcm,
                             "n_simulations": int(keep.sum()),
                             "n_planets": len(np.unique(planets[keep])),
                             "night_minus_day_K": float(estimate), "lo": float(low),
                             "hi": float(high)})
    return pd.DataFrame(rows)


def example_maps(lat, lon):
    """One planet per true regime, chosen by a fixed rule so the choice is not hand-picked:
    the simulation with the median absolute global Ts bias (GPLFR) within that regime."""
    sims = pd.read_csv(PROJECT / "results" / "tables" / "audit_per_simulation.csv")
    pool = sims[(sims["subset"] == EXAMPLE_SUBSET) & (sims["method"] == EXAMPLE_RULE_METHOD)]
    s = audit.load_truth(EXAMPLE_SUBSET)
    maps = {"truth": s["truth"]["surface_temperature"]}
    for method in EXAMPLE_METHODS:
        path = audit.point_prediction_file(audit.MODELS / EXAMPLE_SUBSET / method)
        maps[method] = audit.load_point_prediction(path, s)["surface_temperature"]
    rows = []
    for regime in m.REGIMES:
        part = pool[pool["regime_true"] == regime].sort_values(["bias_global_abs", "simulation_id"])
        chosen = part.iloc[(len(part) - 1) // 2]
        i = int(np.flatnonzero(s["ids"] == chosen["simulation_id"])[0])
        for source, values in maps.items():
            rows.append(grid_frame(lat, lon, Ts_K=values[i]).assign(
                regime=regime, source=source, simulation_id=chosen["simulation_id"],
                planet_id=chosen["planet_id"], gcm=chosen["gcm"], S0=chosen["S0"]))
    return pd.concat(rows, ignore_index=True)


def ensemble_coverage(w):
    """Share of planets whose true value lies inside the central 50/80/90 % of the samples."""
    rows = []
    for subset in SUBSETS:
        s = audit.load_truth(subset)
        planets = s["meta"]["planet_id"].to_numpy()
        truth_ts = s["truth"]["surface_temperature"]
        truth = {"global-mean Ts": m.global_mean(truth_ts, w),
                 "dayside Ts": m.dayside_mean(truth_ts, w),
                 "nightside Ts": m.nightside_mean(truth_ts, w),
                 "open-ocean fraction": m.f_open(truth_ts, w, audit.TF_PRIMARY)}
        for method in ("gplfr", "ppca_icm"):
            print(f"  coverage: {subset} / {method}", flush=True)
            path = audit.sample_file(subset, method)
            with np.load(path, allow_pickle=False) as npz:
                assert np.array_equal(npz["simulation_id"], s["ids"])
                names = [tw.public_name(n) for n in npz["field_names"].tolist()]
            j = names.index("surface_temperature")
            values = {name: [] for name in truth}
            for sample in audit.iter_samples(path):
                ts = sample[:, j]
                values["global-mean Ts"].append(m.global_mean(ts, w))
                values["dayside Ts"].append(m.dayside_mean(ts, w))
                values["nightside Ts"].append(m.nightside_mean(ts, w))
                values["open-ocean fraction"].append(m.f_open(ts, w, audit.TF_PRIMARY))
            for quantity, v in values.items():
                for level in LEVELS:
                    inside = m.inside_central_interval(np.array(v), truth[quantity], level)
                    estimate, low, high, _ = m.cluster_bootstrap(
                        np.mean, planets, inside.astype(float), n_boot=audit.N_BOOT)
                    rows.append({"subset": subset, "method": method, "quantity": quantity,
                                 "nominal": level,
                                 "expected": m.expected_interval_coverage(len(v), level),
                                 "coverage": float(estimate), "lo": float(low),
                                 "hi": float(high), "n_simulations": len(inside),
                                 "n_samples": len(v)})
    return pd.DataFrame(rows)


def released_rmse():
    rows = []
    for subset in SUBSETS:
        for folder in sorted(f for f in (audit.MODELS / subset).iterdir() if f.is_dir()):
            path = folder / "metrics_standard.json"
            if path.exists():
                value = json.loads(path.read_text())["rmse"]["per_variable"]["surface_temperature"]
                rows.append({"subset": subset, "method": folder.name, "Ts_rmse_K": value})
    return pd.DataFrame(rows)


def main():
    w = tw.load_latitude_weights()
    lat, lon = coordinates()
    maps, profiles = error_maps_and_profiles(w, lat, lon)
    audit.save(maps, "map_mean_error.csv")
    audit.save(profiles, "longitude_profile.csv")
    audit.save(example_maps(lat, lon), "example_maps.csv")
    audit.save(ensemble_coverage(w), "ensemble_coverage.csv")
    audit.save(released_rmse(), "released_rmse.csv")
    audit.save(day_night_contrast(w), "day_night_contrast.csv")


if __name__ == "__main__":
    main()
