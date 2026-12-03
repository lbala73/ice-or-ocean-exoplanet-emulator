"""Diagnostic math shared by the audit scripts.

Maps are arrays shaped (..., latitude, longitude). `w` holds one weight per latitude row,
as returned by thousandworlds.load_latitude_weights(); it is normalised here, so it does
not need to sum to 1.
"""

import numpy as np

SNOWBALL, EYEBALL, ICE_FREE = "Snowball", "Eyeball", "Ice-Free"
REGIMES = (SNOWBALL, EYEBALL, ICE_FREE)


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
