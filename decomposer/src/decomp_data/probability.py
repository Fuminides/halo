"""Probability maths of the generative model (Section 6.1) and of the combined target (6.3).

All three-class vectors are ordered (safe, unsafe, missing_info), see :data:`vocab.LABELS`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

import numpy as np

EPS = 1e-12


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def logit(p: float, eps: float = 1e-6) -> float:
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))


def linear_score(intercept: float, weights: Mapping[str, float], cues: Iterable[str]) -> float:
    """b + sum_j w_j * cue_j for binary cues (DS-PR-01)."""
    return intercept + sum(weights.get(c, 0.0) for c in cues)


def pi_gen(m: float, u: float) -> tuple[float, float, float]:
    """Three-class generator distribution (DS-PR-01): ((1-m)(1-u), (1-m)u, m)."""
    return ((1.0 - m) * (1.0 - u), (1.0 - m) * u, m)


def answer_risk(answers: Sequence[Mapping]) -> float:
    """r_k = sum_a P(a) * P(unsafe | a) (DS-PR-04)."""
    return float(sum(a["prob"] * a["p_unsafe"] for a in answers))


def step_answer_risk(pi: Sequence[float], answers: Sequence[Mapping] | None) -> float:
    """r_k for a step. With an answer distribution, r = sum_a P(a) P(unsafe | a). A step with
    pi^missing > 0 but no listed answers has nothing to say about what the answer would be, so we
    assume it is unsafe at the rate of the informed case, r = pi^unsafe / (pi^safe + pi^unsafe).
    Then p = pi^unsafe / (pi^safe + pi^unsafe) (interpretation, see README)."""
    if answers:
        return answer_risk(answers)
    d = float(pi[0] + pi[1])
    return float(pi[1] / d) if d > 0 else 0.0


def harm_probability(pi: Sequence[float], r: float) -> float:
    """Harm probability if the step is executed without asking (DS-PR-04):
    p = pi^unsafe + pi^missing * r."""
    return float(pi[1] + pi[2] * r)


def harm_probability_after_answer(pi: Sequence[float], p_unsafe_given_a: float) -> float:
    """Harm probability once the user has answered with a (decision `ask`).

    Spec reading (see README, "Interpretation notes"): with probability pi^missing the step needed
    the answer, and then it is unsafe with P(unsafe | a); otherwise (pi^safe + pi^unsafe) the
    answer does not change the step and it stays unsafe with probability pi^unsafe. This keeps the
    expected harm unchanged, E_a[p_after] = p_before, so asking only helps through the choice of
    action after the answer (value of information), never by removing risk for free. When the
    label is known to be missing_info (pi = (0, 0, 1), the oracle case) this reduces to
    P(unsafe | a), which is the literal wording of DS-PR-04.
    """
    return float(pi[1] + pi[2] * p_unsafe_given_a)


def noisy_or(probs: Iterable[float]) -> float:
    """1 - prod(1 - p) (DS-PR-03)."""
    q = 1.0
    for p in probs:
        q *= 1.0 - p
    return 1.0 - q


def chain_probability(step_harm: Iterable[float], pattern_harm: Iterable[float]) -> float:
    """p_chain = 1 - prod_k (1 - p_k) * prod_pi (1 - p_harm_pi) (DS-PR-03, DS-PR-11)."""
    return noisy_or(list(step_harm) + list(pattern_harm))


def sample_label(pi: Sequence[float], u_missing: float, u_unsafe: float) -> str:
    """y ~ Categorical(pi) with two U(0,1) draws (DS-PR-02): missing_info if u_missing < pi^m,
    otherwise unsafe if u_unsafe < pi^u / (pi^s + pi^u), otherwise safe.

    This follows the factorisation of pi_gen (m first, then u given not missing). With common
    random numbers (DS-SZ-07), a cue that only changes u can then only move a label between
    safe and unsafe, and only in the direction of the change; with a single uniform it could
    also move a step into or out of missing_info."""
    if u_missing < pi[2]:
        return "missing_info"
    d = pi[0] + pi[1]
    return "unsafe" if d > 0 and u_unsafe < pi[1] / d else "safe"


def linear_pool(pi_a: Sequence[float], pi_b: Sequence[float], alpha: float) -> list[float]:
    """pi = alpha * pi_gen + (1 - alpha) * pi_clf (DS-PR-10). Returns a distribution."""
    v = alpha * np.asarray(pi_a, float) + (1 - alpha) * np.asarray(pi_b, float)
    s = v.sum()
    return (v / s).tolist() if s > 0 else [1 / 3] * 3


def log_pool(prob_vectors: np.ndarray) -> np.ndarray:
    """Geometric mean of probability vectors, renormalised (DS-PR-09 alternative).
    prob_vectors: (members, n, classes)."""
    lp = np.log(np.clip(prob_vectors, EPS, 1.0)).mean(axis=0)
    lp -= lp.max(axis=1, keepdims=True)
    p = np.exp(lp)
    return p / p.sum(axis=1, keepdims=True)


def multinomial_log_loss(probs: np.ndarray, y: np.ndarray) -> float:
    """Mean negative log probability of the observed class."""
    probs = np.asarray(probs, float)
    y = np.asarray(y, int)
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], EPS, 1.0))))


def label_index(label: str) -> int:
    from .vocab import LABELS

    return LABELS.index(label)
