"""Count TRUE test planets in the D1 bins, before any emulator result exists.

Uses only GCM temperatures and inputs. Writes results/tables/d1_bin_counts.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import thousandworlds as tw

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))
from metrics import global_mean  # noqa: E402

DATA = PROJECT.parent / "ThousandWorlds" / "dataset"

# Edges fixed in METHODS.md. Ts is open-ended; the S0 edges span the test range.
BINS = {
    "Ts_mean_K": [-np.inf, 220, 250, 280, np.inf],
    "S0_Wm2": [500, 800, 1100, 1500],
}


def bin_labels(edges):
    """Half-open [low, high) labels; the last S0 bin also includes its upper edge."""
    return [f"{low:g} to {high:g}" for low, high in zip(edges[:-1], edges[1:])]


def main():
    # For each test set, count how many true climates fall in each temperature bin and each
    # stellar-flux bin, to see which bins hold enough planets to support a conclusion.
    w = tw.load_latitude_weights()
    rows = []
    for subset in tw.BENCHMARK_SUBSETS:
        b = tw.load(subset, data_dir=DATA)
        values = {
            "Ts_mean_K": global_mean(b.Y_test[:, b.field_names.index("surface_temperature")], w),
            "S0_Wm2": b.meta_test["stellar_flux"].to_numpy(dtype=float),
        }
        for variable, edges in BINS.items():
            x = values[variable]
            assert x.min() >= edges[0] and x.max() <= edges[-1], f"{variable} outside bins"
            # Bin number of each simulation; a value on an edge goes to the upper bin.
            index = np.minimum(np.searchsorted(edges, x, side="right") - 1, len(edges) - 2)
            for i, label in enumerate(bin_labels(edges)):
                inside = b.meta_test[index == i]
                # Planets, not simulations, are the independent cases; UM and ExoCAM counts show
                # whether a bin is dominated by one model.
                rows.append({"subset": subset, "variable": variable, "bin": label,
                             "n_simulations": len(inside),
                             "n_planets": inside["planet_id"].nunique(),
                             "n_um": int((inside["gcm_label"] == "um").sum()),
                             "n_exocam": int((inside["gcm_label"] == "exocam").sum())})
    table = pd.DataFrame(rows)
    out = PROJECT / "results" / "tables" / "d1_bin_counts.csv"
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
