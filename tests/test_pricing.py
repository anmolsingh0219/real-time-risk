import numpy as np
import pytest

from rtrisk.pricing import black, svi

F = 7000.0
RAW = np.array([0.4e-5, 2.0e-4, -0.7, 0.002, 0.01])  # a plausible 1-day SPX smile (raw, k-space)


def test_implied_stdev_round_trip():
    K = np.linspace(6600, 7400, 33)
    s = 0.012 + 0.04 * np.abs(np.log(K / F))
    is_call = K >= F
    px = np.where(is_call, black.call(F, K, s), black.put(F, K, s))
    got = black.implied_stdev(px, F, K, is_call)
    assert np.allclose(got, s, rtol=1e-8)


def test_implied_stdev_rejects_arbitrage_prices():
    # below intrinsic, above the forward, zero
    got = black.implied_stdev([10.0, 7001.0, 0.0], F, [6900.0, 6900.0, 7100.0], [True, True, True])
    assert np.isnan(got).all()


def test_flat_smile_digital_is_n_d2():
    s = 0.01
    flat = np.array([s * s, 0.0, 0.0, 0.0, 0.1])  # b = 0 -> w = a everywhere
    K = np.array([6900.0, 7000.0, 7100.0])
    assert np.allclose(svi.digital(flat, np.log(K / F)), black.digital_flat(F, K, s))


def test_svi_digital_equals_minus_dcall_dk():
    K = np.linspace(6800, 7200, 9)
    h = 0.01

    def c(KK):
        return black.call(F, KK, np.sqrt(svi.w(RAW, np.log(KK / F))))

    fd = -(c(K + h) - c(K - h)) / (2 * h)
    assert np.allclose(svi.digital(RAW, np.log(K / F)), fd, atol=1e-6)


def test_negative_skew_raises_up_digital_above_n_d2():
    k = 0.0
    s = np.sqrt(svi.w(RAW, k))
    assert svi.digital(RAW, k) > black.digital_flat(F, F, s)


def test_digital_infinite_strikes():
    assert svi.digital(RAW, -np.inf) == 1.0
    assert svi.digital(RAW, np.inf) == 0.0


def test_normalisation_is_exact():
    s0 = np.sqrt(svi.w(RAW, 0.0))
    pn = svi.to_norm(RAW, s0)
    x = np.linspace(-5, 5, 21)
    assert np.allclose(svi.w(RAW, s0 * x), s0 ** 2 * svi.w(pn, x))
    assert np.allclose(svi.to_raw(pn, s0), RAW)


def test_fit_recovers_synthetic_smile():
    s0 = np.sqrt(svi.w(RAW, 0.0))
    true_n = svi.to_norm(RAW, s0)
    x = np.linspace(-6, 4, 60)
    y = svi.w(true_n, x)
    pn, res = svi.fit(x, y, np.full_like(x, 0.01))
    assert np.allclose(svi.w(pn, x), y, atol=1e-4)
    assert res.success


@pytest.mark.parametrize("k", [-0.02, 0.0, 0.015])
def test_butterfly_function_positive_for_sane_smile(k):
    assert svi.g(RAW, k) > 0
