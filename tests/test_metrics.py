"""Tests on synthetic planets whose answers are known analytically."""

import sys
from pathlib import Path

import numpy as np
import pytest
import thousandworlds as tw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from metrics import classify_regime, f_open, global_mean  # noqa: E402

W = tw.load_latitude_weights()
TF = 271.35


def planet(value=200.0):
    return np.full((32, 64), value)


def test_global_mean_of_uniform_planet():
    assert global_mean(planet(288.0), W) == pytest.approx(288.0)


def test_global_mean_ignores_weight_scale():
    field = np.random.default_rng(0).normal(250, 30, (32, 64))
    assert global_mean(field, W) == pytest.approx(global_mean(field, W * 7.3))


def test_global_mean_of_sin2_latitude_is_one_third():
    # Over a sphere the mean of sin^2(latitude) is exactly 1/3. The weights are Gaussian
    # quadrature weights, so use the matching Gaussian latitudes.
    sin_lat, gauss_w = np.polynomial.legendre.leggauss(32)
    assert W / W.sum() == pytest.approx(gauss_w / gauss_w.sum(), abs=1e-6)
    field = np.repeat(sin_lat[:, None] ** 2, 64, axis=1)
    assert global_mean(field, W) == pytest.approx(1 / 3, abs=1e-6)


def test_global_mean_keeps_leading_axes():
    stack = np.stack([planet(100.0), planet(300.0)])
    assert global_mean(stack, W) == pytest.approx([100.0, 300.0])


def test_f_open_all_frozen_and_all_open():
    assert f_open(planet(200.0), W, TF) == 0.0
    assert f_open(planet(300.0), W, TF) == pytest.approx(1.0)


def test_f_open_at_threshold_counts_as_frozen():
    assert f_open(planet(TF), W, TF) == 0.0


def test_f_open_warm_dayside_is_half():
    ts = planet()
    ts[:, 16:48] = 300.0
    assert f_open(ts, W, TF) == pytest.approx(0.5)


def test_f_open_equatorial_band_uses_area_weights():
    ts = planet()
    ts[8:24] = 300.0
    assert f_open(ts, W, TF) == pytest.approx(W[8:24].sum() / W.sum())
    assert f_open(ts, W, TF) > 0.5  # half the rows, but more than half the area


@pytest.mark.parametrize("func", [lambda x: global_mean(x, W), lambda x: f_open(x, W, TF)])
def test_nan_is_rejected(func):
    ts = planet()
    ts[0, 0] = np.nan
    with pytest.raises(ValueError):
        func(ts)


def test_wrong_shape_is_rejected():
    with pytest.raises(ValueError):
        global_mean(planet().T, W)


def test_regime_boundaries():
    fractions = [0.0, 0.0099, 0.01, 0.5, 0.99, 0.9901, 1.0]
    assert classify_regime(fractions).tolist() == [
        "Snowball", "Snowball", "Eyeball", "Eyeball", "Eyeball", "Ice-Free", "Ice-Free"]


def test_regime_other_cutoff():
    assert classify_regime([0.03, 0.97], cutoff=0.05).tolist() == ["Snowball", "Ice-Free"]


def test_regime_rejects_nan():
    with pytest.raises(ValueError):
        classify_regime([0.5, np.nan])


@pytest.mark.parametrize("cutoff", [0.0, 0.5, -0.01, 0.99, np.nan])
def test_regime_rejects_bad_cutoff(cutoff):
    with pytest.raises(ValueError):
        classify_regime([0.5], cutoff=cutoff)
