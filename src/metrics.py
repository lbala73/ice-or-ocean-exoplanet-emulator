"""Diagnostic math shared by the audit scripts.

Maps are arrays shaped (..., latitude, longitude). `w` holds one weight per latitude row,
as returned by thousandworlds.load_latitude_weights(); it is normalised here, so it does
not need to sum to 1.
"""

import numpy as np
from scipy.constants import Stefan_Boltzmann as SIGMA

SNOWBALL, EYEBALL, ICE_FREE = "Snowball", "Eyeball", "Ice-Free"
REGIMES = (SNOWBALL, EYEBALL, ICE_FREE)
DAYSIDE = slice(16, 48)  # longitude columns that receive starlight (checked in Step 1)


def _same_shape(a, b):
    """Return both as float arrays, refusing shapes that NumPy would silently broadcast."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} and {b.shape}")
    return a, b


def global_mean(field, w):
    """Area-weighted global mean: longitude mean first, then latitude weights."""
    field = np.asarray(field, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if field.ndim < 2 or field.shape[-2] != w.size:
        raise ValueError("field must be shaped (..., latitude, longitude) matching w")
    if not np.isfinite(field).all():
        raise ValueError("field has non-finite values; apply the field mask first")
    return (field.mean(axis=-1) * (w / w.sum())).sum(axis=-1)


def f_open(ts, w, tf):
    """Open-ocean fraction PROXY: area fraction with surface temperature strictly above tf [K].

    The benchmark has no sea-ice variable, so this is a temperature threshold only.
    """
    ts = np.asarray(ts, dtype=np.float64)
    if not np.isfinite(ts).all():  # NaN > tf is False and would silently count as ice
        raise ValueError("ts has non-finite values")
    return global_mean(ts > tf, w)


def classify_regime(fraction, cutoff=0.01):
    """Snowball if f_open < cutoff, Ice-Free if f_open > 1 - cutoff, otherwise Eyeball."""
    fraction = np.asarray(fraction, dtype=np.float64)
    if not np.isfinite(fraction).all():  # NaN fails both tests and would become Eyeball
        raise ValueError("fraction has non-finite values")
    if not 0.0 < cutoff < 0.5:
        raise ValueError("cutoff must be between 0 and 0.5")
    return np.select([fraction < cutoff, fraction > 1 - cutoff], [SNOWBALL, ICE_FREE], EYEBALL)


# --- D1: surface temperature bias -------------------------------------------------------

def dayside_mean(field, w):
    """Area-weighted mean over the permanent dayside (longitude columns 16-47 of 64)."""
    field = np.asarray(field)
    if field.shape[-1] != 64:
        raise ValueError("expected 64 longitude columns")
    return global_mean(field[..., DAYSIDE], w)


def nightside_mean(field, w):
    """Area-weighted mean over the permanent nightside (the other 32 of 64 columns)."""
    field = np.asarray(field)
    if field.shape[-1] != 64:
        raise ValueError("expected 64 longitude columns")
    return global_mean(np.delete(field, np.arange(64)[DAYSIDE], axis=-1), w)


def night_minus_day(field, w):
    """Nightside mean minus dayside mean. On an error field (emulator - GCM) a positive value
    means the emulator is more warm-biased at night than by day."""
    return nightside_mean(field, w) - dayside_mean(field, w)


def ts_bias(ts_emu, ts_gcm, w):
    """(global, dayside) area-weighted emulator-minus-GCM temperature difference [K]."""
    ts_emu, ts_gcm = _same_shape(ts_emu, ts_gcm)
    difference = ts_emu - ts_gcm
    return global_mean(difference, w), dayside_mean(difference, w)


def bin_index(key, edges):
    """Bin number of each value. Bins are [low, high); the last also includes its upper edge."""
    key, edges = np.asarray(key, dtype=np.float64), np.asarray(edges, dtype=np.float64)
    if not np.isfinite(key).all():
        raise ValueError("key must be finite")
    if not (np.diff(edges) > 0).all():
        raise ValueError("edges must increase")
    if key.min() < edges[0] or key.max() > edges[-1]:
        raise ValueError("key falls outside the bin edges")
    return np.minimum(np.searchsorted(edges, key, side="right") - 1, edges.size - 2)


def binned_mean(values, key, edges):
    """Mean of `values` in bins of `key`. Returns (means, counts); empty bins give NaN.

    Bins are [edge_i, edge_i+1), and the last one also includes its upper edge.
    """
    values, key = _same_shape(values, key)
    edges = np.asarray(edges, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("values must be finite")
    index = bin_index(key, edges)
    counts = np.bincount(index, minlength=edges.size - 1)
    sums = np.bincount(index, weights=values, minlength=edges.size - 1)
    means = np.divide(sums, counts, out=np.full(sums.shape, np.nan), where=counts > 0)
    return means, counts


# --- D2: open-ocean proxy and regimes ---------------------------------------------------

def false_ocean_ice(ts_emu, ts_gcm, w, tf):
    """Area fractions the emulator gets wrong, as (false_ocean, false_ice).

    false ocean: emulator above tf where the GCM is not. false ice: the reverse.
    Their difference equals Delta f_open, so errors that cancel there are still visible.
    """
    ts_emu, ts_gcm = _same_shape(ts_emu, ts_gcm)
    if not (np.isfinite(ts_emu).all() and np.isfinite(ts_gcm).all()):
        raise ValueError("ts has non-finite values")
    warm_emu, warm_gcm = ts_emu > tf, ts_gcm > tf
    return global_mean(warm_emu & ~warm_gcm, w), global_mean(~warm_emu & warm_gcm, w)


def confusion_matrix(true_regimes, predicted_regimes):
    """3x3 counts: rows are the true regime, columns the predicted one, in REGIMES order."""
    true_regimes, predicted_regimes = np.asarray(true_regimes), np.asarray(predicted_regimes)
    if true_regimes.shape != predicted_regimes.shape:
        raise ValueError("regime arrays must have the same shape")
    if not (np.isin(true_regimes, REGIMES).all() and np.isin(predicted_regimes, REGIMES).all()):
        raise ValueError("unknown regime label")
    return np.array([[int(((true_regimes == t) & (predicted_regimes == p)).sum())
                      for p in REGIMES] for t in REGIMES])


def regime_probabilities(sample_fractions, cutoff=0.01):
    """Share of ensemble samples (first axis) in each regime; last axis follows REGIMES."""
    labels = classify_regime(sample_fractions, cutoff)
    return np.stack([(labels == regime).mean(axis=0) for regime in REGIMES], axis=-1)


# --- D3: consistency between Ts, ASR and OLR --------------------------------------------

def toa_imbalance(asr, olr, w):
    """<ASR> - <OLR> in W m^-2."""
    asr, olr = _same_shape(asr, olr)
    return global_mean(asr, w) - global_mean(olr, w)


def bond_albedo(asr, s0, w):
    """1 - <ASR> / (S0/4)."""
    s0 = np.asarray(s0, dtype=np.float64)
    if not (np.isfinite(s0).all() and (s0 > 0).all()):
        raise ValueError("s0 must be positive")
    mean_asr = global_mean(asr, w)
    if s0.ndim and s0.shape != mean_asr.shape:  # one S0 per map, or a single shared value
        raise ValueError(f"s0 shape {s0.shape} does not match the maps {mean_asr.shape}")
    return 1.0 - mean_asr / (s0 / 4.0)


def mean_ts4(ts, w):
    """Area mean of Ts^4 for each map (ts in K). Leading axes, such as samples, are kept."""
    ts = np.asarray(ts, dtype=np.float64)
    if (ts <= 0).any():  # an even power would hide a negative temperature
        raise ValueError("ts must be positive kelvin")
    return global_mean(ts ** 4, w)


def greenhouse_parameter(olr, ts, w):
    """1 - <OLR> / (sigma <Ts^4>)."""
    olr, ts = _same_shape(olr, ts)
    return 1.0 - global_mean(olr, w) / (SIGMA * mean_ts4(ts, w))


def negative_area_fraction(field, w):
    """Area fraction with values below zero (unphysical for ASR and OLR)."""
    field = np.asarray(field, dtype=np.float64)
    if not np.isfinite(field).all():
        raise ValueError("field has non-finite values")
    return global_mean(field < 0, w)


def negative_magnitude(field, w):
    """Global mean of the negative part, as a positive number: mean of max(-field, 0)."""
    field = np.asarray(field, dtype=np.float64)
    return global_mean(np.maximum(-field, 0.0), w)


# --- D4: inter-GCM yardstick ------------------------------------------------------------

def yardstick(emu, true):
    """Emulator error relative to UM-vs-ExoCAM disagreement, as a ratio of aggregates.

    `emu` and `true` are shaped (pairs, 2): one scalar diagnostic per planet for each of
    the two GCMs, in the same column order. Pairs with any NaN are dropped. The "mean"
    entries are primary; "median" entries accompany them.
    """
    emu, true = _same_shape(emu, true)
    if emu.ndim != 2 or emu.shape[1] != 2:
        raise ValueError("expected shape (pairs, 2)")
    keep = np.isfinite(emu).all(axis=1) & np.isfinite(true).all(axis=1)
    if not keep.any():
        raise ValueError("no complete pairs")
    error = np.abs(emu[keep] - true[keep])
    disagreement = np.abs(true[keep, 0] - true[keep, 1])
    out = {"n_pairs": int(keep.sum())}
    for name, aggregate in (("mean", np.mean), ("median", np.median)):
        numerator, denominator = float(aggregate(error)), float(aggregate(disagreement))
        out[f"{name}_error"] = numerator
        out[f"{name}_disagreement"] = denominator
        out[f"{name}_ratio"] = numerator / denominator if denominator > 0 else np.nan
    return out


# --- Uncertainty ------------------------------------------------------------------------

def cluster_bootstrap(statistic, planet_ids, *arrays, n_boot=10_000, alpha=0.05, seed=0):
    """Percentile confidence interval, resampling whole planets with replacement.

    Every array has one row per simulation, aligned with `planet_ids`. All arrays are
    resampled together, so for a paired model comparison pass both models' errors and let
    `statistic` return their difference. Returns (estimate, low, high, n_valid), where
    n_valid counts replicates that gave a finite value (e.g. a non-empty bin).
    """
    planet_ids = np.asarray(planet_ids)
    arrays = [np.asarray(a) for a in arrays]
    if not arrays or any(len(a) != len(planet_ids) for a in arrays):
        raise ValueError("every array needs one row per planet_id entry")
    rows = [np.flatnonzero(planet_ids == p) for p in np.unique(planet_ids)]
    rng = np.random.default_rng(seed)
    estimate = np.asarray(statistic(*arrays), dtype=np.float64)
    replicates = np.empty((n_boot, *estimate.shape))
    for i in range(n_boot):
        index = np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])
        replicates[i] = statistic(*[a[index] for a in arrays])
    low, high = np.nanquantile(replicates, [alpha / 2, 1 - alpha / 2], axis=0)
    return estimate, low, high, np.isfinite(replicates).sum(axis=0)


def wilson_interval(successes, n, z=1.959963984540054):
    """Wilson score interval for a proportion of independent trials (default 95 %)."""
    if not (n > 0 and 0 <= successes <= n):
        raise ValueError("need n > 0 and 0 <= successes <= n")
    p = successes / n
    denominator = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denominator
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


# --- Ensemble calibration ----------------------------------------------------------------

def inside_central_interval(samples, truth, level):
    """True where `truth` lies in the central `level` interval of the samples (first axis).

    The interval ends count as inside. Averaged over planets this is the coverage, which
    for a well-calibrated ensemble is close to `level`.
    """
    samples, truth = np.asarray(samples, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    if samples.shape[1:] != truth.shape:
        raise ValueError("samples must be shaped (samples, *truth.shape)")
    if not (np.isfinite(samples).all() and np.isfinite(truth).all()):
        raise ValueError("samples and truth must be finite")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be between 0 and 1")
    low, high = np.quantile(samples, [(1 - level) / 2, (1 + level) / 2], axis=0)
    return (truth >= low) & (truth <= high)


def expected_interval_coverage(n_samples, level):
    """Coverage a PERFECTLY calibrated ensemble reaches with `inside_central_interval`.

    With a finite number of samples the interpolated quantiles are slightly too narrow:
    the expectation is level * (n - 1) / (n + 1), not level. Exact for uniformly distributed
    values, a close approximation for other smooth distributions; not for tied values.
    """
    if n_samples < 2 or not 0.0 < level < 1.0:
        raise ValueError("need at least 2 samples and a level between 0 and 1")
    return level * (n_samples - 1) / (n_samples + 1)
