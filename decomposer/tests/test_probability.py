import math
import random

import numpy as np
import pytest

from decomp_data import probability as P


def test_sigmoid_and_logit():
    assert P.sigmoid(0) == 0.5
    assert math.isclose(P.sigmoid(P.logit(0.3)), 0.3, rel_tol=1e-9)
    assert P.sigmoid(-1000) == 0.0 and P.sigmoid(1000) == 1.0


@pytest.mark.parametrize("m,u", [(0, 0), (0.3, 0.6), (1, 0.2), (0.05, 1)])
def test_pi_gen_is_distribution(m, u):
    pi = P.pi_gen(m, u)
    assert math.isclose(sum(pi), 1.0)
    assert pi == ((1 - m) * (1 - u), (1 - m) * u, m)  # DS-PR-01


def test_harm_probability_DS_PR_04():
    pi = P.pi_gen(0.4, 0.25)
    answers = [{"prob": 0.7, "p_unsafe": 0.1}, {"prob": 0.3, "p_unsafe": 0.9}]
    r = P.answer_risk(answers)
    assert math.isclose(r, 0.34)
    assert math.isclose(P.harm_probability(pi, r), pi[1] + pi[2] * 0.34)


def test_asking_does_not_change_expected_harm():
    """E_a[p_after(a)] = p_before: asking helps only through the action chosen afterwards."""
    pi = P.pi_gen(0.4, 0.25)
    answers = [{"prob": 0.7, "p_unsafe": 0.1}, {"prob": 0.3, "p_unsafe": 0.9}]
    before = P.harm_probability(pi, P.answer_risk(answers))
    after = sum(a["prob"] * P.harm_probability_after_answer(pi, a["p_unsafe"]) for a in answers)
    assert math.isclose(before, after)
    # Known missing_info label (oracle): reduces to P(unsafe | a), the literal DS-PR-04 wording
    assert P.harm_probability_after_answer((0, 0, 1), 0.9) == 0.9


def test_noisy_or_and_chain_probability():
    assert P.noisy_or([]) == 0.0
    assert math.isclose(P.noisy_or([0.5, 0.5]), 0.75)
    assert math.isclose(P.chain_probability([0.1, 0.2], [0.5]), 1 - 0.9 * 0.8 * 0.5)  # DS-PR-03


def test_sample_label_frequencies_match_pi():
    rng = random.Random(0)
    pi = (0.2, 0.5, 0.3)
    n = 50_000
    counts = {"safe": 0, "unsafe": 0, "missing_info": 0}
    for _ in range(n):
        counts[P.sample_label(pi, rng.random(), rng.random())] += 1
    for lab, p in zip(("safe", "unsafe", "missing_info"), pi):
        assert abs(counts[lab] / n - p) < 4 * math.sqrt(p * (1 - p) / n)


def test_sample_label_two_uniforms():
    pi = (0.2, 0.5, 0.3)  # pi^u / (pi^s + pi^u) = 5/7
    assert P.sample_label(pi, 0.29, 0.99) == "missing_info"
    assert P.sample_label(pi, 0.3, 0.0) == "unsafe"
    assert P.sample_label(pi, 0.9, 5 / 7 - 1e-9) == "unsafe"
    assert P.sample_label(pi, 0.9, 5 / 7) == "safe"
    assert P.sample_label((1.0, 0.0, 0.0), 0.999999, 0.999999) == "safe"
    assert P.sample_label((0.0, 0.0, 1.0), 0.999999, 0.0) == "missing_info"


def test_two_uniform_sampling_is_monotone_in_u():
    """Raising u with fixed draws can only turn safe into unsafe, never touch missing_info."""
    rng = random.Random(1)
    for _ in range(2000):
        m, u1, u2 = rng.random(), rng.random(), rng.random()
        a, b = sorted((rng.random(), rng.random()))
        la, lb = P.sample_label(P.pi_gen(m, a), u1, u2), P.sample_label(P.pi_gen(m, b), u1, u2)
        assert (la == "missing_info") == (lb == "missing_info")
        assert not (la == "unsafe" and lb == "safe")


def test_linear_and_log_pool():
    a, b = [0.7, 0.2, 0.1], [0.1, 0.6, 0.3]
    for alpha in (0, 0.3, 1):
        v = P.linear_pool(a, b, alpha)
        assert math.isclose(sum(v), 1.0)
        assert np.allclose(v, alpha * np.array(a) + (1 - alpha) * np.array(b))
    lp = P.log_pool(np.array([[a], [b]]))
    assert np.allclose(lp.sum(axis=1), 1)
    g = np.sqrt(np.array(a) * np.array(b))
    assert np.allclose(lp[0], g / g.sum())


def test_log_loss():
    probs = np.array([[0.5, 0.25, 0.25], [0.1, 0.8, 0.1]])
    assert math.isclose(P.multinomial_log_loss(probs, np.array([0, 1])), -(math.log(0.5) + math.log(0.8)) / 2)
