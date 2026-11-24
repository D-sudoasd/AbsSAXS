import math

import pytest

from saxsabs.core.normalization import compute_norm_factor, monitor_norm_formula


def test_monitor_norm_formula():
    assert monitor_norm_formula("rate") == "exp * I0 * T"
    assert monitor_norm_formula("integrated") == "I0 * T"


def test_compute_norm_factor_rate_ok():
    out = compute_norm_factor(exp=2.0, mon=100.0, trans=0.8, mode="rate")
    assert out == 160.0


def test_compute_norm_factor_integrated_ok():
    out = compute_norm_factor(exp=None, mon=100.0, trans=0.8, mode="integrated")
    assert out == 80.0


def test_compute_norm_factor_invalid_inputs_return_nan():
    out1 = compute_norm_factor(exp=1.0, mon=-1.0, trans=0.8, mode="rate")
    out2 = compute_norm_factor(exp=1.0, mon=1.0, trans=0.0, mode="rate")
    out3 = compute_norm_factor(exp=None, mon=1.0, trans=0.8, mode="rate")
    out4 = compute_norm_factor(exp=1.0, mon=1.0, trans=1.2, mode="rate")
    assert math.isnan(out1)
    assert math.isnan(out2)
    assert math.isnan(out3)
    assert math.isnan(out4)


def test_compute_norm_factor_overflow_returns_nan():
    out = compute_norm_factor(
        exp=1.0e308,
        mon=1.0e308,
        trans=1.0,
        mode="rate",
    )

    assert math.isnan(out)


@pytest.mark.parametrize(
    ("exp", "mon", "trans", "mode"),
    [
        (1.0e-200, 1.0e-200, 1.0e-200, "rate"),
        (None, 1.0e-200, 1.0e-200, "integrated"),
    ],
)
def test_compute_norm_factor_underflow_returns_nan(exp, mon, trans, mode):
    assert math.isnan(compute_norm_factor(exp, mon, trans, mode))


def test_compute_norm_factor_unknown_mode_raises_before_missing_inputs():
    with pytest.raises(ValueError, match="Unknown I0 normalization mode"):
        compute_norm_factor(exp=None, mon=None, trans=None, mode="unsupported")


def test_compute_norm_factor_rejects_numpy_booleans():
    import numpy as np

    assert math.isnan(compute_norm_factor(np.bool_(True), 10.0, 0.5, "rate"))
    assert math.isnan(compute_norm_factor(1.0, np.bool_(True), 0.5, "rate"))
    assert math.isnan(compute_norm_factor(1.0, 10.0, np.bool_(True), "integrated"))
