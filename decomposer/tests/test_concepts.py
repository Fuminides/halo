import numpy as np


def test_every_concept_is_reachable(cmap, lib):
    cues = set(lib.cue_table.cues)
    for c in cmap.ids:
        assert set(cmap.rules[c]["any"]) <= cues  # DS-CB-02


def test_unless_rule(cmap):
    assert cmap.concepts_of(["ext_recipient"])["external_destination"] == 1
    assert cmap.concepts_of(["ext_recipient", "own_account"])["external_destination"] == 0


def test_steps_carry_ground_truth_concepts(skeletons, cmap):
    for r in skeletons[:50]:
        for s in r["chain"]:
            assert set(s["concepts"]) == set(cmap.ids)


def test_concept_classifier_and_checks():
    from decomp_data.concepts import completeness_gap, fit_concept_classifier, interventions

    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, size=(3000, 4)).astype(float)
    logit_u = -2 + 3 * X[:, 0]
    pu = 1 / (1 + np.exp(-logit_u))
    pi = np.column_stack([1 - pu, pu, np.zeros_like(pu)])
    y = np.array([rng.choice(3, p=p) for p in pi])
    clf = fit_concept_classifier(X[:2000], y[:2000], X[2000:2500], y[2000:2500])
    gap = completeness_gap(clf, X[2500:], y[2500:], pi[2500:])
    assert gap["gap"] < 0.05
    iv = interventions(clf, X[2500:], X[2500:], ["a", "b", "c", "d"], n=100)
    assert iv["on_minus_off"]["a"][1] > 0.3  # switching the risky concept on raises P(unsafe)
