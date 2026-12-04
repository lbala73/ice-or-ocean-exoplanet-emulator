"""Tests on synthetic planets whose answers are known analytically."""

import sys
from pathlib import Path

import numpy as np
import pytest
import thousandworlds as tw
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import metrics as m  # noqa: E402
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


# --- D1 ---------------------------------------------------------------------------------

def test_dayside_mean_sees_only_dayside():
    field = planet(100.0)
    field[:, 16:48] = 300.0
    assert m.dayside_mean(field, W) == pytest.approx(300.0)
    assert global_mean(field, W) == pytest.approx(200.0)


def test_dayside_mean_needs_64_longitudes():
    with pytest.raises(ValueError):
        m.dayside_mean(np.zeros((32, 32)), W)


def test_ts_bias_sign_and_dayside():
    truth = planet(250.0)
    emu = truth.copy()
    emu[:, 16:48] += 4.0  # too warm on the dayside only
    assert m.ts_bias(emu, truth, W) == (pytest.approx(2.0), pytest.approx(4.0))
    assert m.ts_bias(truth, emu, W)[0] == pytest.approx(-2.0)


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError):
        m.ts_bias(np.stack([planet(), planet()]), planet(), W)


def test_binned_mean_edges_and_empty_bin():
    means, counts = m.binned_mean([1.0, 3.0, 10.0, 20.0], [0, 5, 10, 30], [0, 10, 20, 30])
    assert counts.tolist() == [2, 1, 1]
    assert means.tolist() == [2.0, 10.0, 20.0]
    means, counts = m.binned_mean([1.0], [5], [0, 10, 20])
    assert counts.tolist() == [1, 0] and np.isnan(means[1])


def test_binned_mean_rejects_out_of_range():
    with pytest.raises(ValueError):
        m.binned_mean([1.0], [50], [0, 10])


# --- D2 ---------------------------------------------------------------------------------

def test_false_ocean_and_ice_can_cancel_in_delta_f_open():
    truth, emu = planet(), planet()
    truth[:, :32] = 300.0
    emu[:, 16:48] = 300.0
    assert f_open(emu, W, TF) - f_open(truth, W, TF) == pytest.approx(0.0)
    false_ocean, false_ice = m.false_ocean_ice(emu, truth, W, TF)
    assert false_ocean == pytest.approx(0.25) and false_ice == pytest.approx(0.25)


def test_confusion_matrix_rows_are_truth():
    matrix = m.confusion_matrix(["Snowball", "Snowball", "Ice-Free"],
                                ["Eyeball", "Snowball", "Ice-Free"])
    assert matrix.tolist() == [[1, 1, 0], [0, 0, 0], [0, 0, 1]]
    with pytest.raises(ValueError):
        m.confusion_matrix(["snowball"], ["Snowball"])


def test_regime_probabilities():
    samples = np.array([[0.0, 0.5], [0.0, 1.0], [0.5, 1.0], [1.0, 1.0]])  # (samples, planets)
    assert m.regime_probabilities(samples).tolist() == [[0.5, 0.25, 0.25], [0.0, 0.25, 0.75]]


# --- D3 ---------------------------------------------------------------------------------

def test_radiative_equilibrium_planet():
    s0, albedo = 1360.0, 0.3
    asr = planet(s0 / 4 * (1 - albedo))
    ts = planet((s0 / 4 * (1 - albedo) / m.SIGMA) ** 0.25)  # blackbody, no greenhouse
    assert m.toa_imbalance(asr, asr, W) == pytest.approx(0.0)
    assert m.bond_albedo(asr, s0, W) == pytest.approx(albedo)
    assert m.greenhouse_parameter(asr, ts, W) == pytest.approx(0.0, abs=1e-12)


def test_toa_imbalance_sign():
    assert m.toa_imbalance(planet(240.0), planet(230.0), W) == pytest.approx(10.0)


def test_greenhouse_half():
    ts = planet(300.0)
    assert m.greenhouse_parameter(planet(0.5 * m.SIGMA * 300.0 ** 4), ts, W) == pytest.approx(0.5)


def test_mean_ts4_is_not_mean_ts_to_the_4():
    ts = planet(100.0)
    ts[:, 16:48] = 300.0
    assert m.mean_ts4(ts, W) == pytest.approx((100.0 ** 4 + 300.0 ** 4) / 2)
    assert m.mean_ts4(ts, W) > global_mean(ts, W) ** 4


def test_bond_albedo_rejects_bad_s0():
    with pytest.raises(ValueError):
        m.bond_albedo(planet(), 0.0, W)


def test_negative_area_fraction():
    asr = planet(0.0)  # zero is physical (nightside)
    assert m.negative_area_fraction(asr, W) == 0.0
    asr[:, :16] = -5.0
    assert m.negative_area_fraction(asr, W) == pytest.approx(0.25)


# --- D4 ---------------------------------------------------------------------------------

def test_yardstick_ratio_of_aggregates():
    true = np.array([[0.0, 0.0], [10.0, 20.0], [0.0, 30.0]])  # one pair agrees exactly
    out = m.yardstick(true + 2.0, true)
    assert out["n_pairs"] == 3
    assert out["mean_error"] == 2.0
    assert out["mean_disagreement"] == pytest.approx(40.0 / 3)
    assert out["mean_ratio"] == pytest.approx(0.15)
    assert out["median_ratio"] == pytest.approx(0.2)


def test_yardstick_drops_incomplete_pairs_and_handles_zero_denominator():
    true = np.array([[1.0, 1.0], [np.nan, 5.0]])
    out = m.yardstick(true + 1.0, true)
    assert out["n_pairs"] == 1 and np.isnan(out["mean_ratio"])


# --- Uncertainty ------------------------------------------------------------------------

def test_bootstrap_constant_data_has_zero_width():
    estimate, low, high, n_valid = m.cluster_bootstrap(
        np.mean, np.arange(5), np.full(5, 3.0), n_boot=200)
    assert (estimate, low, high, n_valid) == (3.0, 3.0, 3.0, 200)


def test_bootstrap_keeps_pairs_of_one_planet_together():
    ids = np.repeat(np.arange(20), 2)
    values = np.tile([-1.0, 1.0], 20)  # every planet averages exactly zero
    _, low, high, _ = m.cluster_bootstrap(np.mean, ids, values, n_boot=300)
    assert low == 0.0 and high == 0.0
    _, low, high, _ = m.cluster_bootstrap(np.mean, np.arange(40), values, n_boot=300)
    assert low < 0.0 < high  # resampling rows instead would invent uncertainty


def test_bootstrap_is_paired():
    a = np.random.default_rng(1).normal(10, 5, 50)
    _, low, high, _ = m.cluster_bootstrap(
        lambda x, y: np.mean(x - y), np.arange(50), a, a - 2.0, n_boot=300)
    assert low == pytest.approx(2.0) and high == pytest.approx(2.0)


def test_bootstrap_matches_standard_error():
    values = np.random.default_rng(2).normal(0, 1, 400)
    _, low, high, _ = m.cluster_bootstrap(np.mean, np.arange(400), values, n_boot=3000)
    assert (high - low) / 2 == pytest.approx(1.96 * values.std() / 20, rel=0.1)


def test_bootstrap_rejects_misaligned_arrays():
    with pytest.raises(ValueError):
        m.cluster_bootstrap(np.mean, [1, 2], [1.0, 2.0, 3.0])


@pytest.mark.parametrize("k, n", [(0, 12), (3, 12), (12, 12), (47, 108)])
def test_wilson_matches_scipy(k, n):
    expected = binomtest(k, n).proportion_ci(method="wilson")
    assert m.wilson_interval(k, n) == pytest.approx((expected.low, expected.high), abs=1e-9)


def test_wilson_rejects_empty():
    with pytest.raises(ValueError):
        m.wilson_interval(0, 0)


def test_bin_index_edges_go_up_and_top_edge_stays():
    assert m.bin_index([100, 220, 279.9, 280, 400], [-np.inf, 220, 280, np.inf]).tolist() == [0, 1, 1, 2, 2]
    assert m.bin_index([500, 800, 1500], [500, 800, 1100, 1500]).tolist() == [0, 1, 2]


def test_nightside_mean_complements_dayside():
    field = np.random.default_rng(3).normal(250, 20, (32, 64))
    both = (m.dayside_mean(field, W) + m.nightside_mean(field, W)) / 2
    assert both == pytest.approx(global_mean(field, W))
    field[:, 16:48] = 999.0
    field[:, :16] = field[:, 48:] = 100.0
    assert m.nightside_mean(field, W) == pytest.approx(100.0)


def test_negative_magnitude():
    asr = planet(10.0)
    assert m.negative_magnitude(asr, W) == 0.0
    asr[:, :16] = -8.0  # a quarter of the planet
    assert m.negative_magnitude(asr, W) == pytest.approx(2.0)


def test_bond_albedo_rejects_broadcastable_s0():
    maps = np.stack([planet(), planet()])
    with pytest.raises(ValueError):
        m.bond_albedo(maps, np.array([[1000.0], [1200.0]]), W)


def test_mean_ts4_rejects_non_positive_temperature():
    with pytest.raises(ValueError):
        m.mean_ts4(-planet() - 1.0, W)


def test_inside_central_interval_known_quantiles():
    samples = np.tile(np.arange(101.0)[:, None], (1, 4))  # 5 % and 95 % points are 5 and 95
    inside = m.inside_central_interval(samples, np.array([50.0, 5.0, 4.9, 99.0]), 0.9)
    assert inside.tolist() == [True, True, False, False]


def test_inside_central_interval_matches_level_for_calibrated_ensemble():
    rng = np.random.default_rng(1)
    inside = m.inside_central_interval(rng.normal(size=(2000, 4000)), rng.normal(size=4000), 0.8)
    assert inside.mean() == pytest.approx(0.8, abs=0.03)


def test_inside_central_interval_rejects_bad_shape():
    with pytest.raises(ValueError):
        m.inside_central_interval(np.zeros((10, 3)), np.zeros(4), 0.9)


@pytest.mark.parametrize("level", [0.5, 0.8, 0.9])
def test_expected_coverage_matches_simulated_perfect_ensemble(level):
    rng = np.random.default_rng(2)
    inside = m.inside_central_interval(rng.random((16, 100_000)), rng.random(100_000), level)
    assert inside.mean() == pytest.approx(m.expected_interval_coverage(16, level), abs=0.005)


def test_night_minus_day_on_a_two_hemisphere_error():
    w = np.cos(np.deg2rad(np.linspace(-87, 87, 32)))
    error = np.full((32, 64), 5.0)
    error[:, m.DAYSIDE] = 2.0
    assert np.isclose(m.night_minus_day(error, w), 3.0)
    # A uniform bias, however large, has no day-night contrast.
    assert np.isclose(m.night_minus_day(np.full((32, 64), 7.0), w), 0.0)
