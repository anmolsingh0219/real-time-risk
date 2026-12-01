import numpy as np

from rtrisk.book import valuation as V
from rtrisk.pricing import black, svi

F, T = 7000.0, 2.0 / (365 * 24)  # two hours to the close
RAW = np.array([0.4e-5, 2.0e-4, -0.7, 0.002, 0.01])
S0 = float(np.sqrt(svi.w(RAW, 0.0)))


def test_up_prob_matches_svi_digital():
    K = np.array([6950.0, 7000.0, 7030.0])
    assert np.allclose(V.up_prob(K, F, T, RAW), svi.digital(RAW, np.log(K / F)))


def test_flat_smile_delta_is_phi_over_fs():
    s = 0.004
    flat = np.array([s * s, 0.0, 0.0, 0.0, 0.1])
    K = np.array([6980.0, 7010.0])
    g = V.greeks(lambda **kw: V.kalshi_value(K, np.inf, **kw), F, T, flat, s)
    d2 = black.d1_d2(F, K, s)[1]
    assert np.allclose(g["delta"], black.npdf(d2) / (F * s), rtol=5e-3)  # central difference, h = 0.1 stdev


def test_kalshi_range_is_difference_of_ups():
    lo, hi = 6975.0, 7000.0
    assert np.isclose(V.kalshi_value(lo, hi, F, T, RAW), V.up_prob(lo, F, T, RAW) - V.up_prob(hi, F, T, RAW))
    assert np.isclose(V.kalshi_value(-np.inf, hi, F, T, RAW), 1 - V.up_prob(hi, F, T, RAW))


def test_call_spread_replicates_digital_away_from_expiry():
    K = np.array([6980.0, 7000.0, 7020.0])
    digital = V.up_prob(K, F, T, RAW)
    assert np.allclose(V.spread_value(K, F, T, RAW) / 1000.0, digital, atol=0.01)


def test_expiry_pays_intrinsic():
    K = np.array([6990.0, 7010.0])
    assert np.allclose(V.up_prob(K, F, T, RAW, dt=T), [1.0, 0.0])
    assert np.allclose(V.spread_value(np.array([6998.0]), F, T, RAW, dt=T), V.spread_payoff(6998.0, F))


def test_sticky_rules_agree_without_a_move():
    K = np.array([6990.0])
    assert np.allclose(V.up_prob(K, F, T, RAW, dvol=0.01), V.up_prob(K, F, T, RAW, dvol=0.01, sticky="strike"))


def test_theta_of_otm_digital_is_negative():
    g = V.greeks(lambda **kw: V.kalshi_value(np.array([7040.0]), np.inf, **kw), F, T, RAW, S0)
    assert g["theta"][0] < 0 and g["vega"][0] > 0
