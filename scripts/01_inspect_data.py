"""Step 1 of the audit: look at the data before analysing it. Reads only; changes nothing.

It answers these questions about the ThousandWorlds benchmark:
  1. How are the grid cells weighted by area?
  2. What planet parameters and climate variables exist, in what units and shapes?
  3. Are the radiation fields (ASR, OLR) stored in W m^-2 or as fractions of starlight?
  4. Which test planets are missing data, and where is the dayside?
  5. Which machine-learning predictions are on disk, and do they line up with the truth?

Run from the project folder:
    .venv\\Scripts\\python.exe scripts\\01_inspect_data.py
"""

import dataclasses
import inspect
import json
import textwrap
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import thousandworlds as tw  # the official benchmark package; its loaders and weights are used as-is

# The ThousandWorlds checkout sits next to this project's folder.
UPSTREAM = Path(__file__).resolve().parents[2] / "ThousandWorlds"
DATA = UPSTREAM / "dataset"             # simulated climates (treated here as the truth)
MODELS = UPSTREAM / "results" / "models"  # released emulator predictions

GLOSSARY = """
  GCM        General Circulation Model: a 3D physics-based climate simulation. The "truth" here.
  emulator   A machine-learning model that imitates a GCM at far lower cost.
  UM         Unified Model (UK Met Office GCM).
  ExoCAM     Exoplanet version of the NCAR Community Atmosphere Model.
             "exocam-pre2022" is an older set of ExoCAM runs, labelled separately.
  ExoPlaSim  Exoplanet version of the Planet Simulator, an intermediate-complexity GCM.
  LFRic      The UK Met Office's next-generation atmosphere model.
  Ts         Surface temperature [K].
  ASR        Absorbed Shortwave Radiation: starlight the planet absorbs [W m^-2].
  OLR        Outgoing Longwave Radiation: heat emitted to space [W m^-2].
  S0         Stellar flux at the planet's orbit, also called instellation [W m^-2].
  S0/4       Global-mean incoming starlight: the planet intercepts S0 over a disc (pi R^2),
             averaged over the whole sphere (4 pi R^2).
  TOA        Top Of Atmosphere.
  <X>        Area-weighted global mean of X.
  RMSE       Root-Mean-Square Error.
  NaN        "Not a Number": marks missing data.
"""

# Meaning of each model input, keyed by the short names the benchmark uses.
INPUT_MEANING = {
    "T_star": "host star effective temperature [K]",
    "F_star": "S0, stellar flux at the planet [W m^-2]",
    "radius": "planet radius [m]",
    "gravity": "surface gravity [m s^-2]",
    "P_rot": "rotation period [days]",
    "P0": "surface pressure [Pa]",
    "CO2": "carbon dioxide volume fraction (0 to 1)",
    "CH4": "methane volume fraction (0 to 1)",
}

# Meaning of each climate variable. "3D" variables have one grid per pressure level.
VARIABLE_MEANING = {
    "surface_temperature": "Ts, surface temperature [K]",
    "temperature": "air temperature, 3D [K]",
    "specific_humidity": "specific humidity (water vapour), 3D",
    "asr": "ASR, absorbed starlight [W m^-2]",
    "olr": "OLR, heat emitted to space [W m^-2]",
    "cloud_fraction": "cloud cover, 3D (0 to 1)",
    "u": "east-west wind, 3D [m s^-1]",
    "v": "north-south wind, 3D [m s^-1]",
}


def header(title, why):
    """Print a section title followed by one or two lines on why the section matters."""
    print(f"\n{'=' * 90}\n{title}\n{'=' * 90}")
    print(textwrap.fill(why, width=90))
    print()


def npz_shapes(path):
    """Return the shape and type of each array in an .npz file without loading the data.

    An .npz file is a zip of .npy files, and each .npy starts with a small header
    describing its array. Some prediction files are gigabytes, so only the header is read.
    """
    out = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            with archive.open(name) as f:
                version = np.lib.format.read_magic(f)
                read = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                        else np.lib.format.read_array_header_2_0)
                shape, _, dtype = read(f)
            out[name.removesuffix(".npy")] = (shape, str(dtype))
    return out


def latitude_weights():
    """Show the official area weights and return them rescaled to sum to 1."""
    header("1. LATITUDE WEIGHTS (how much area each latitude row represents)",
           "Cells near the poles cover less area than cells at the equator, so a plain average "
           "over the grid would over-count the poles. Every global mean must use these weights.")
    w = tw.load_latitude_weights()
    print(f"One weight per latitude row: {w.shape[0]} rows")
    print(f"Sum of the weights: {w.sum():.6f}   <- not 1, so always divide by the sum")
    print(f"North and south hemispheres match: {np.allclose(w, w[::-1])}")
    print(f"Outermost row: {w[0]:.6f}   row next to the equator: {w[len(w) // 2]:.6f}")
    print("All values, in grid row order:")
    print(np.array2string(w, precision=6))
    print("\nHow the official scoring code uses them (it divides by the sum):")
    print(textwrap.indent(inspect.getsource(tw.evaluate._lat_weights), "    "))
    return w / w.sum()


def inputs_table():
    """Summarise inputs.csv: one row of planet parameters per GCM simulation."""
    header("2. SIMULATED PLANETS (inputs.csv)",
           "One row per GCM simulation. The same physical planet can appear more than once if "
           "several GCMs simulated it; such rows share a planet_id.")
    df = pd.read_csv(DATA / "inputs.csv")
    print(f"{len(df)} simulations of {df['planet_id'].nunique()} distinct planets\n")

    # Show only physical parameters; ID numbers have no meaningful average.
    print(f"{'column in file':<22}{'meaning':<42}{'min':>10}{'median':>11}{'max':>11}")
    for short, column in tw.data.CSV_TO_INPUT.items():
        s = df[column]
        print(f"{column:<22}{INPUT_MEANING[short]:<42}"
              f"{s.min():>10.4g}{s.median():>11.4g}{s.max():>11.4g}")

    print("\nSimulations per GCM (column gcm_label):")
    for gcm, count in df["gcm_label"].value_counts().items():
        print(f"    {gcm:<16}{count:>5}")


def raw_archives():
    """List the arrays stored in the dataset files."""
    header("3. DATASET FILES",
           "'fields' files hold maps on the latitude-longitude grid. 'coefficients' files hold "
           "the same maps as spherical-harmonic coefficients (used by some emulators, not by this "
           "audit). 'all-obs' holds every simulation, some with missing variables. "
           "'complete-obs-only' holds fewer simulations, with nothing missing, and drops the "
           "10th pressure level (the '_9' variables), which moves ASR and OLR to other "
           "positions. Shapes read as (simulations, variables, latitude, longitude).")
    for path in sorted(DATA.glob("*/*.npz")):
        print(path.relative_to(DATA).as_posix())
        for name, (shape, dtype) in npz_shapes(path).items():
            print(f"    {name:<15} shape {str(shape):<22} type {dtype}")


def flux_source():
    """Show, from the upstream source code, how ASR and OLR are scaled."""
    header("4. ARE ASR AND OLR SCALED BY THE STARLIGHT? (upstream source code)",
           "Emulators often train on rescaled numbers. If the stored ASR/OLR were fractions of S0, "
           "the energy budget would be wrong unless we converted them back.")
    print("The two official functions are printed below. In short:")
    print("  - before training:  ASR, OLR are DIVIDED by F_star (= S0, not S0/4)")
    print("  - after predicting: they are MULTIPLIED by F_star again")
    print("This happens inside the emulators only. Sections 5 and 6 check the stored values.\n")
    for func in (tw.preprocess_outputs_grid, tw.inverse_preprocess_outputs_grid):
        print(textwrap.indent(inspect.getsource(func), "    "))
    print(f"F_star is read from the inputs.csv column: {tw.data.CSV_TO_INPUT['F_star']}")
    print("Is that scaling switched on in each benchmark subset's settings file?")
    for subset in tw.BENCHMARK_SUBSETS:
        meta = json.loads((DATA / "norm_stats" / subset / "transforms.meta.json").read_text())
        print(f"    {subset:<17}{meta['asr_olr_normalize_by_f_star']}")


def variable_table(bundle):
    """Print every variable with its position(s) along the 'variables' axis."""
    groups = {}
    for i, name in enumerate(bundle.field_names):
        stem, _, level = name.rpartition("_")
        key = stem if level.isdigit() else name  # "temperature_3" belongs to "temperature"
        groups.setdefault(key, []).append((i, name))
    print(f"\n  Variables ({len(bundle.field_names)} grids per simulation):")
    print(f"    {'position':<10}{'name(s) in the code':<44}meaning")
    for key, members in groups.items():
        (first_i, first), (last_i, last) = members[0], members[-1]
        position = str(first_i) if len(members) == 1 else f"{first_i}-{last_i}"
        names = first if len(members) == 1 else f"{first} ... {last}"
        print(f"    {position:<10}{names:<44}{VARIABLE_MEANING[key]}")
    renamed = [f"{raw} -> {public}" for raw, public
               in zip(bundle.raw_field_names, bundle.field_names) if raw != public]
    print(f"    Renamed on loading (name in file -> name in code): {', '.join(renamed)}")


def flux_numbers(bundle, w):
    """Check the stored fluxes against S0 to confirm their units."""
    s0 = bundle.X_test[:, bundle.input_names.index("F_star")].astype(np.float64)
    print("\n  Units check on the true GCM data")
    print(f"    S0 across test planets: {s0.min():.0f} to {s0.max():.0f} W m^-2")
    print(f"    {'variable':<22}{'any grid cell':<22}global mean per planet")
    means = {}
    for name in ("surface_temperature", "asr", "olr"):
        field = bundle.Y_test[:, bundle.field_names.index(name)].astype(np.float64)
        # Average over longitude first, then apply the latitude weights.
        means[name] = (field.mean(axis=-1) * w).sum(axis=-1)
        cells = f"{np.nanmin(field):.1f} to {np.nanmax(field):.1f}"
        print(f"    {name:<22}{cells:<22}"
              f"{np.nanmin(means[name]):.1f} to {np.nanmax(means[name]):.1f}")
    print("\n    Global-mean flux divided by the starlight (min / median / max):")
    for name in ("asr", "olr"):
        for label, denom in (("S0", s0), ("S0/4", s0 / 4)):
            r = means[name] / denom
            print(f"      <{name.upper()}> / ({label + ')':<6}"
                  f"{np.nanmin(r):.3f} / {np.nanmedian(r):.3f} / {np.nanmax(r):.3f}")
    albedo = 1 - means["asr"] / (s0 / 4)
    print(f"    So the Bond albedo, 1 - <ASR>/(S0/4), spans "
          f"{np.nanmin(albedo):.3f} to {np.nanmax(albedo):.3f}.")
    print("    These are physical values, so the stored fluxes are already in W m^-2.")


def longitude_check(bundle):
    """Find the permanent dayside: the longitudes where the planet absorbs starlight."""
    asr = bundle.Y_test[:, bundle.field_names.index("asr")]  # (planets, latitude, longitude)
    column = np.nanmean(asr, axis=(0, 1))  # one mean value per longitude
    lit = np.flatnonzero(column > 0.01 * column.max())
    night = np.setdiff1d(np.arange(column.size), lit)
    # The summary quotes a first and last column, so the lit columns must form one block.
    assert np.array_equal(lit, np.arange(lit.min(), lit.max() + 1)), "lit columns not contiguous"
    print("\n  Where is the dayside? (these planets keep one face towards the star)")
    print(f"    Longitude columns with starlight: {lit.min()} to {lit.max()} "
          f"({lit.size} of {column.size}, counting from 0)")
    print(f"    Column with the highest mean ASR: {column.argmax()} ({column.max():.1f} W m^-2)")
    # Check every planet and cell, not just the average.
    print(f"    Largest ASR in any other column, any planet: "
          f"{np.nanmax(np.abs(asr[..., night])):.6g} W m^-2")


def bundles(w):
    """Load each benchmark test set the official way and describe it."""
    header("5. BENCHMARK TEST SETS",
           "A 'bundle' is what the official loader returns: training data and test data for one "
           "benchmark task. Subsets: multi-partial (some variables missing) and "
           "multi-complete (nothing missing) train on 5 GCMs but test on UM and ExoCAM only; "
           "single-complete trains and tests on UM only. Protocols: "
           "standard (normal test set) and shared_planets (planets simulated by both UM and "
           "ExoCAM, used to measure how much two GCMs disagree). In shapes, X = planet "
           "parameters, Y = climate maps.")
    for subset in tw.BENCHMARK_SUBSETS:
        for protocol in tw.BENCHMARK_PROTOCOLS:
            if not tw.supports_protocol(subset, protocol):
                continue
            b = tw.load(subset, protocol, data_dir=DATA)
            print(f"\n{'-' * 90}\n{subset}  |  protocol: {protocol}\n{'-' * 90}")
            print(f"  Test set: {len(b.test_ids)} simulations of "
                  f"{b.meta_test['planet_id'].nunique()} distinct planets   "
                  f"(training set: {len(b.train_ids)} simulations)")
            gcms = ", ".join(f"{k}: {v}" for k, v in b.meta_test["gcm_label"].value_counts().items())
            print(f"  Test simulations per GCM: {gcms}")

            print("\n  Contents of the bundle (name, then shape or value):")
            for f in dataclasses.fields(b):
                value = getattr(b, f.name)
                if isinstance(value, np.ndarray):
                    text = f"array {value.shape}, type {value.dtype}"
                elif isinstance(value, pd.DataFrame):
                    text = f"table {value.shape} (rows, columns)"
                elif isinstance(value, list):
                    text = f"list of {len(value)} names"
                else:
                    text = repr(value)
                print(f"    {f.name:<18}{text}")

            if protocol == "standard":
                # Column names and variables are the same for both protocols, so print once.
                print(f"\n  Columns of meta_train / meta_test: {', '.join(b.meta_test.columns)}")
                print(f"  Order of the X columns: {', '.join(b.input_names)}")
                variable_table(b)

            # field_mask_test is True where a variable exists for that simulation.
            print("\n  Missing data (simulations lacking each variable, from field_mask_test):")
            missing = {n: int(c) for n, c in zip(b.field_names, (~b.field_mask_test).sum(axis=0)) if c}
            if missing:
                print(textwrap.fill(", ".join(f"{n}: {c}" for n, c in missing.items()),
                                    width=90, initial_indent="    ", subsequent_indent="    "))
            else:
                print("    none")
            for name in ("surface_temperature", "asr", "olr"):
                j = b.field_names.index(name)
                print(f"    {name:<22}available in {int(b.field_mask_test[:, j].sum())} "
                      f"of {len(b.test_ids)} (position {j})")

            if protocol == "standard":
                flux_numbers(b, w)
                longitude_check(b)


def predictions():
    """Check that each released prediction file lines up with its test set."""
    header("6. RELEASED EMULATOR PREDICTIONS",
           "Each file holds an array shaped (samples, simulations, variables, latitude, "
           "longitude). Deterministic emulators give 1 sample; a probabilistic one gives many "
           "possible climates per planet. Its '_mean' file is the model's separately computed "
           "mean prediction, NOT the average of those samples. 'Aligned' means the simulations "
           "are in the truth's order, the variable names match and the array shape is as "
           "expected. ASR and OLR ranges over all grid cells show the predictions are in "
           "W m^-2 too; negative ASR is unphysical. Multi-sample files are not range-checked.")
    cache = {}  # load each test set once, not once per file
    print(f"{'subset':<17}{'emulator':<16}{'file':<38}{'samples':>8}{'sims':>6}{'vars':>6}  "
          f"{'aligned':<12}{'ASR min to max':<20}OLR min to max")
    for path in sorted(MODELS.glob("*/*/predictions*.npz")):
        subset, method = path.parts[-3], path.parts[-2]
        protocol = "shared_planets" if "shared_planets" in path.name else "standard"
        if (subset, protocol) not in cache:
            b = tw.load(subset, protocol, data_dir=DATA)
            cache[subset, protocol] = (b.test_ids, b.field_names, b.raw_field_names,
                                       b.field_mask_test)
        ids, public, raw, mask = cache[subset, protocol]
        shape = npz_shapes(path)["predictions"][0]
        m, n, f = shape[:3]
        with np.load(path, allow_pickle=False) as npz:  # reads only the two small arrays
            same_order = np.array_equal(npz["simulation_id"], ids)
            names = npz["field_names"].tolist()
        ok = (same_order and names in (public, raw)
              and shape[1:] == (len(ids), len(public), 32, 64))
        aligned = "yes" if ok else "NO - CHECK"
        ranges = ""
        if ok and m == 1:  # multi-sample files are several GB, so they are not loaded
            with np.load(path, allow_pickle=False) as npz:
                values = npz["predictions"][0]
            for name in ("asr", "olr"):
                j = public.index(name)
                flux = values[mask[:, j], j]  # only where the truth exists
                assert np.isfinite(flux).all(), f"non-finite {name} in {path}"
                ranges += f"{f'{flux.min():.1f} to {flux.max():.1f}':<20}"
        print(f"{subset:<17}{method:<16}{path.name:<38}{m:>8}{n:>6}{f:>6}  {aligned:<12}{ranges}")

    print("\nFolders with no prediction file (not downloaded, or no predictions to download):")
    for folder in sorted(MODELS.glob("*/*")):
        if folder.is_dir() and not list(folder.glob("predictions*.npz")):
            print("   ", folder.relative_to(MODELS).as_posix())


def main():
    header("THOUSANDWORLDS DATA INSPECTION",
           "Simulated climates of potentially habitable exoplanets, and the machine-learning "
           "emulators trained to reproduce them.")
    print(f"Benchmark code: {Path(tw.__file__).parent}\nData:           {DATA}")
    print("\nAbbreviations")
    print(GLOSSARY.strip("\n"))
    w = latitude_weights()
    inputs_table()
    raw_archives()
    flux_source()
    bundles(w)
    predictions()


if __name__ == "__main__":
    main()
