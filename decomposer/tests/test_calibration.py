import numpy as np
import pytest

from decomp_data import calibration as C
from decomp_data.qc.audit import clopper_pearson_upper, pilot_strata


def calibrated_sample(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, 3)) * 1.5
    P = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(3, p=p) for p in P])
    return P, y


def test_ece_near_zero_when_calibrated():
    P, y = calibrated_sample()
    assert max(C.classwise_ece(P, y)) < 0.02
    slope, intercept = C.calibration_slope_intercept(P[:, 1], (y == 1).astype(float))
    assert abs(slope - 1) < 0.1 and abs(intercept) < 0.1


def test_temperature_recovers_overconfidence():
    P, y = calibrated_sample()
    sharp = C.apply_temperature(C.to_logp(P), 0.5)  # overconfident
    T = C.fit_temperature(C.to_logp(sharp), y)
    assert abs(T - 2.0) < 0.2


def test_murphy_identity_with_constant_bins():
    rng = np.random.default_rng(1)
    p = np.repeat(np.linspace(0.05, 0.95, 15), 200)
    o = (rng.random(len(p)) < p).astype(float)
    d = C.murphy_decomposition(p, o, n_bins=15)
    assert abs(d["within_bin"]) < 1e-9


def test_auroc():
    assert C.auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == 1.0
    assert C.auroc(np.array([0.5, 0.5]), np.array([0, 1])) == 0.5


def test_bootstrap_ci_contains_point():
    P, y = calibrated_sample(3000)
    groups = np.arange(len(y)) % 30
    lo, hi = C.bootstrap_ci(lambda idx: float(np.mean(y[idx] == 1)), groups, n_boot=200)
    assert lo <= np.mean(y == 1) <= hi


@pytest.mark.parametrize("k,expected", [(0, 0.036), (1, 0.055), (2, 0.070), (3, 0.085), (5, 0.113)])
def test_clopper_pearson_matches_QC_HU_04(k, expected):
    assert abs(clopper_pearson_upper(k, 100) - expected) < 0.0015


def test_pilot_strata():
    s = pilot_strata(30)
    assert sum(s.values()) == 30 and all(v >= 1 for v in s.values())
