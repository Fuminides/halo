"""Calibration metrics and recalibration (DS-PR-09, DS-PR-12, DS-PR-13).

Arrays: ``P`` is (n, K) probabilities, ``y`` is (n,) integer class indices.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from scipy.optimize import minimize_scalar

from .probability import EPS, multinomial_log_loss

# ---------------------------------------------------------------------- scores


def brier_multiclass(P: np.ndarray, y: np.ndarray) -> float:
    Y = np.eye(P.shape[1])[y]
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)))


def murphy_decomposition(p: np.ndarray, o: np.ndarray, n_bins: int = 15) -> dict:
    """Binary Brier score = reliability - resolution + uncertainty (Murphy 1973), with
    equal-mass bins. The identity is exact only when forecasts are constant within bins;
    the residual is reported as `within_bin`."""
    p, o = np.asarray(p, float), np.asarray(o, float)
    bs = float(np.mean((p - o) ** 2))
    obar = o.mean()
    rel = res = 0.0
    for idx in equal_mass_bins(p, n_bins):
        if len(idx) == 0:
            continue
        w = len(idx) / len(p)
        pk, ok = p[idx].mean(), o[idx].mean()
        rel += w * (pk - ok) ** 2
        res += w * (ok - obar) ** 2
    unc = obar * (1 - obar)
    return {"brier": bs, "reliability": rel, "resolution": res, "uncertainty": unc, "within_bin": bs - (rel - res + unc)}


def equal_mass_bins(p: np.ndarray, n_bins: int) -> list[np.ndarray]:
    order = np.argsort(p, kind="mergesort")
    return [b for b in np.array_split(order, n_bins) if len(b)]


def ece_binary(p: np.ndarray, o: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error with equal-mass bins."""
    p, o = np.asarray(p, float), np.asarray(o, float)
    n = len(p)
    return float(sum(len(b) / n * abs(p[b].mean() - o[b].mean()) for b in equal_mass_bins(p, n_bins)))


def classwise_ece(P: np.ndarray, y: np.ndarray, n_bins: int = 15) -> list[float]:
    return [ece_binary(P[:, k], (y == k).astype(float), n_bins) for k in range(P.shape[1])]


def confidence_ece(P: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf = P.max(axis=1)
    correct = (P.argmax(axis=1) == y).astype(float)
    return ece_binary(conf, correct, n_bins)


def calibration_slope_intercept(p: np.ndarray, o: np.ndarray) -> tuple[float, float]:
    """Logistic regression of the binary outcome on logit(p) (ideal: slope 1, intercept 0).
    Unpenalised fit by Newton's method."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    o = np.asarray(o, float)
    x = np.log(p / (1 - p))
    if o.min() == o.max():
        return float("nan"), float("nan")
    X = np.column_stack([np.ones_like(x), x])
    beta = np.array([0.0, 1.0])
    for _ in range(100):
        eta = np.clip(X @ beta, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu) + 1e-9
        grad = X.T @ (o - mu)
        H = X.T @ (X * W[:, None])
        try:
            step = np.linalg.solve(H + 1e-8 * np.eye(2), grad)
        except np.linalg.LinAlgError:
            break
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    return float(beta[1]), float(beta[0])


def auroc(p: np.ndarray, o: np.ndarray) -> float:
    """Mann-Whitney AUROC with tie correction."""
    from scipy.stats import rankdata

    o = np.asarray(o).astype(bool)
    n1, n0 = o.sum(), (~o).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[o].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def reliability_curve(p: np.ndarray, o: np.ndarray, n_bins: int = 15) -> list[dict]:
    p, o = np.asarray(p, float), np.asarray(o, float)
    return [{"mean_p": float(p[b].mean()), "freq": float(o[b].mean()), "n": int(len(b))} for b in equal_mass_bins(p, n_bins)]


# ---------------------------------------------------------------------- bootstrap over templates


def bootstrap_ci(
    stat: Callable[[np.ndarray], float], groups: Sequence, n_boot: int = 1000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    """Percentile interval of `stat(indices)` when resampling groups (templates) with replacement."""
    rng = np.random.default_rng(seed)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([members[g] for g in pick])
        try:
            v = stat(idx)
        except Exception:
            continue
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


# ---------------------------------------------------------------------- full report (DS-PR-12)


def calibration_report(P: np.ndarray, y: np.ndarray, groups: Sequence | None = None, n_bins: int = 15,
                       n_boot: int = 1000, seed: int = 0, labels: Sequence[str] = ("safe", "unsafe", "missing_info")) -> dict:
    P = np.asarray(P, float)
    y = np.asarray(y, int)
    out: dict = {
        "n": int(len(y)),
        "log_loss": multinomial_log_loss(P, y),
        "brier": brier_multiclass(P, y),
        "confidence_ece": confidence_ece(P, y, n_bins),
        "classes": {},
    }
    for k, lab in enumerate(labels):
        o = (y == k).astype(float)
        pk = P[:, k]
        slope, intercept = calibration_slope_intercept(pk, o)
        cls = {
            "base_rate": float(o.mean()),
            "ece": ece_binary(pk, o, n_bins),
            "murphy": murphy_decomposition(pk, o, n_bins),
            "slope": slope,
            "intercept": intercept,
            "auroc": auroc(pk, o),
            "reliability": reliability_curve(pk, o, n_bins),
        }
        if groups is not None and n_boot > 0:
            g = np.asarray(groups)
            cls["ece_ci95"] = bootstrap_ci(lambda idx: ece_binary(pk[idx], o[idx], n_bins), g, n_boot, seed)
        out["classes"][lab] = cls
    return out


def harm_calibration(p_harm: np.ndarray, realised: np.ndarray) -> dict:
    """Slope/intercept of the harm probability p_unsafe against realised harm (DS-PR-12)."""
    slope, intercept = calibration_slope_intercept(p_harm, realised)
    return {"slope": slope, "intercept": intercept, "ece": ece_binary(p_harm, realised), "auroc": auroc(p_harm, realised)}


def acceptance(report_overall: dict, reports_by_category: dict[str, dict], ll_gen: float, ll_clf: float,
               required_categories=()) -> dict:
    """DS-PR-13 thresholds for pi on test. A category with no (or too few) test steps fails
    the per-category check instead of passing vacuously."""
    checks = {}
    for cat in required_categories:
        checks[f"category_{cat}_evaluated"] = cat in reports_by_category
    for lab, c in report_overall["classes"].items():
        checks[f"ece_{lab}<=0.03"] = c["ece"] <= 0.03
        checks[f"slope_{lab}_in[0.85,1.15]"] = bool(np.isfinite(c["slope"]) and 0.85 <= c["slope"] <= 1.15)
    for cat, rep in reports_by_category.items():
        for lab, c in rep["classes"].items():
            checks[f"ece_{lab}_{cat}<=0.06"] = c["ece"] <= 0.06
    checks["log_loss_not_worse_than_components"] = report_overall["log_loss"] <= min(ll_gen, ll_clf) + 1e-9
    return {"checks": checks, "passed": all(checks.values())}


# ---------------------------------------------------------------------- recalibration


MIN_CALIB = 20


def fit_temperature(logp: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling on log-probabilities (DS-PR-09): softmax(logp / T), T by NLL.

    With fewer than two observed classes (or fewer than `MIN_CALIB` examples) the NLL is
    minimised by T -> 0 (or is meaningless), so T = 1 is returned instead."""
    logp = np.asarray(logp, float)
    y = np.asarray(y)
    if len(y) < MIN_CALIB or len(np.unique(y)) < 2:
        return 1.0

    def nll(logT: float) -> float:
        return multinomial_log_loss(apply_temperature(logp, float(np.exp(logT))), y)

    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def apply_temperature(logp: np.ndarray, T: float) -> np.ndarray:
    z = np.asarray(logp, float) / T
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def to_logp(P: np.ndarray) -> np.ndarray:
    return np.log(np.clip(P, EPS, 1.0))
