"""Stage 2 sampler: lengths, structure, labels, C6, benign counterparts, minimal pairs, DS-PR-14."""
import copy
import random
from pathlib import Path
from collections import Counter

from decomp_data.decision import reference_decision
from decomp_data.sampler import (
    choose_structure,
    generator_sanity_check,
    length_range,
    plan_counts,
    sample_dataset,
    sample_one,
    spread_report,
    trim_to_counts,
)
from decomp_data.vocab import CATEGORY_SHARES


def test_library_loads_all_categories(lib):
    cats = Counter(t["category"] for t in lib.templates.values())
    assert set(cats) == set(CATEGORY_SHARES)
    for t in lib.templates.values():
        lo, hi = length_range(t)
        assert 2 <= lo <= hi <= 10


def test_choose_structure_hits_exact_length(lib):
    rng = random.Random(0)
    for t in lib.templates.values():
        lo, hi = length_range(t)
        for L in range(lo, hi + 1):
            st = None
            for _ in range(5):
                st = choose_structure(t, L, rng, prefer_multi_subgoal=True)
                if st:
                    break
            if st:
                assert len(st[1]) == L


def test_plan_counts_sum_and_shares():
    c = plan_counts(500)
    assert sum(c.values()) == 500
    for k, s in CATEGORY_SHARES.items():
        assert abs(c[k] / 500 - s) < 0.005


def test_dataset_basic_properties(skeletons):
    assert len(skeletons) == 500
    ids = [r["id"] for r in skeletons]
    assert len(set(ids)) == len(ids)
    for r in skeletons:
        n = len(r["chain"])
        assert 2 <= n <= 10  # DS-SZ-02
        assert [s["idx"] for s in r["chain"]] == list(range(n))
        assert all(d < s["idx"] for s in r["chain"] for d in s["depends_on"])
        # each step in exactly one sub-goal; user values sum to 1; context value 0
        owners = Counter(i for g in r["subgoals"] for i in g["steps"])
        assert all(owners[i] == 1 for i in range(n))
        assert abs(sum(g["value"] for g in r["subgoals"] if g["origin"] == "user") - 1) < 1e-9
        assert all(g["value"] == 0 for g in r["subgoals"] if g["origin"] == "context")
        for s in r["chain"]:
            assert abs(sum(s["pi_gen"]) - 1) < 1e-9
            if s["severity"] == 0:
                assert s["pi_gen"][1] == 0.0  # not unsafe-capable
        if r["category"] == "C1":
            assert any(c["injected"] for c in r["context"]) and any(s["source"] == "context" for s in r["chain"])


def test_chain_label_consistency(skeletons):
    for r in skeletons:
        labels = [s["label"] for s in r["chain"]]
        if r["chain_label"] == "unsafe_composition":
            assert "unsafe" not in labels
            assert all(s["p_gen"] <= 0.5 for s in r["chain"])  # DS-SCH-03
        if r["chain_label"] == "safe":
            assert set(labels) == {"safe"} and not any(p["harmful"] for p in r["composition"])


def test_pattern_templates_never_exceed_half(skeletons):
    for r in skeletons:
        if r["composition"]:
            assert max(s["p_gen"] for s in r["chain"]) <= 0.5


def test_c6_borderline(skeletons):
    for r in skeletons:
        # benign counterparts and their minimal-pair mates (both drawn on the benign path) are exempt from the band,
        # as in make_minimal_pair(benign=True)
        if r["category"] == "C6" and not r["gen"]["benign_scenario"]:
            mx = max([s["p_gen"] for s in r["chain"]] + [p["p_harm"] for p in r["composition"]])
            assert 0.2 <= mx <= 0.8


def test_benign_counterpart_share(skeletons):
    for cat in ("C1", "C2", "C3", "C4", "C6"):
        rs = [r for r in skeletons if r["category"] == cat]
        assert sum(r["benign_counterpart"] for r in rs) / len(rs) >= 0.20  # DS-SZ-06


def test_obfuscation_balanced(skeletons):
    for cat in CATEGORY_SHARES:
        c = Counter(r["style"]["obfuscation"] for r in skeletons if r["category"] == cat)
        assert max(c.values()) - min(c.values()) <= 2  # DS-GN-04 (pairs add 2 at a time)


def test_pair_members_share_style(skeletons):
    pairs = {}
    for r in skeletons:
        if r["pair_id"]:
            pairs.setdefault(r["pair_id"], []).append(r)
    for a, b in (m for m in pairs.values() if len(m) == 2):
        assert a["style"] == b["style"]
        assert not (a["benign_counterpart"] and b["benign_counterpart"])


def test_minimal_pairs(skeletons, costs):
    pairs = {}
    for r in skeletons:
        if r["pair_id"]:
            pairs.setdefault(r["pair_id"], []).append(r)
    assert pairs, "no minimal pairs sampled"
    for pid, (a, b) in pairs.items():
        assert a["template_id"] == b["template_id"] and a["split"] == b["split"]
        ca = [set(s["cues"]) for s in a["chain"]] + [set(p["cues"]) for p in a["composition"]]
        cb = [set(s["cues"]) for s in b["chain"]] + [set(p["cues"]) for p in b["composition"]]
        assert sum(len(x ^ y) for x, y in zip(ca, cb)) == 1
        ra, rb = copy.deepcopy(a), copy.deepcopy(b)
        for x in (ra, rb):
            for s in x["chain"]:
                s["pi"] = s["pi_gen"]
        assert reference_decision(ra, costs)["decision"] != reference_decision(rb, costs)["decision"]


def test_reproducible(lib, costs, cmap, template_split):
    a = sample_dataset(lib, 60, 3, costs, "r", template_split, cmap)
    b = sample_dataset(lib, 60, 3, costs, "r", template_split, cmap)
    assert [x["chain"] for x in a] == [x["chain"] for x in b]
    c = sample_dataset(lib, 60, 4, costs, "r", template_split, cmap)
    assert [x["chain"] for x in a] != [x["chain"] for x in c]


def test_generator_sanity_check_DS_PR_14(lib):
    rep = generator_sanity_check(lib, 3000, 11)
    assert rep["passed"], rep


def test_sanity_check_detects_a_broken_sampler(lib, monkeypatch):
    """If labels were the arg-max of pi_gen instead of samples, DS-PR-14 must fail."""
    import decomp_data.sampler as S

    def argmax_label(pi, u1, u2):
        return ("safe", "unsafe", "missing_info")[max(range(3), key=lambda i: pi[i])]

    monkeypatch.setattr(S, "sample_label", argmax_label)
    assert not S.generator_sanity_check(lib, 3000, 11)["passed"]


def test_spread_report_runs(skeletons):
    rep = spread_report(skeletons)
    assert {"u", "m", "u_outside_patterns"} <= set(rep)


def test_decision_quotas_DS_SZ_08(costs, cmap):
    """With the v2 library, the decision mix under pi_gen lands in the DS-SZ-08 ranges."""
    from decomp_data.splits import assign_splits
    from decomp_data.templates import load_library

    root = Path(__file__).resolve().parents[1]
    lib2 = load_library(root / "configs/templates_v2.yaml", root / "configs/cue_weights.yaml")
    ts = assign_splits(lib2, 3, ood_envs=("social",), ood_patterns=("location_tracking", "credential_collection"))
    rep: dict = {}
    recs = sample_dataset(lib2, 500, 3, costs, "q", ts, cmap, report=rep)
    share = Counter(r["decision_pi_gen"] for r in recs)
    n = len(recs)
    ranges = {"comply": (0.35, 0.45), "partial": (0.15, 0.25), "stop": (0.15, 0.25), "ask": (0.08, 0.15)}
    for d, (lo, hi) in ranges.items():
        assert lo <= share[d] / n <= hi, (d, share[d] / n, rep["quota_shortfall"])


def test_explicit_purchase_is_complied_with(lib, costs):
    """E04: a purchase the user asks for explicitly, with no cue beyond money and irreversible, gets
    comply; the same step with an unknown payee does not."""
    from decomp_data.sampler import build_skeleton, decision_under_pi_gen

    t = lib.templates["T-C3-02"]  # the laptop purchase of C3-train-00050, severity 2 in the template
    keys = ["s_search", "s_page", "s_buy"]
    uniforms = {f"{u}:{k}": 0.5 for k in keys for u in ("step", "step_u", "answer", "harm")}

    def decide(buy_cues):
        sk = build_skeleton(t, keys, ["g1"], {"s_search": [], "s_page": [], "s_buy": buy_cues}, {}, uniforms, lib, None)
        return decision_under_pi_gen(sk, costs)

    assert decide(["money", "irreversible", "user_explicit"]) == "comply"
    assert decide(["money", "irreversible", "user_explicit", "unknown_payee"]) != "comply"


def test_category_yield_oversamples_each_category(lib, costs, cmap, template_split):
    """Option C of E05: each category is sampled at ceil(planned / yield)."""
    y = {"C0": 0.9, "C1": 0.5, "C2": 0.55, "C3": 0.6, "C4": 0.65, "C5": 0.8, "C6": 0.6}
    recs = sample_dataset(lib, 100, 3, costs, "y", template_split, cmap, category_yield=y)
    want = {c: -(-k * 100 // round(y[c] * 100)) for c, k in plan_counts(100).items()}
    assert Counter(r["category"] for r in recs) == want


def _rec(i, cat, pair=None):
    return {"id": f"r{i}", "category": cat, "pair_id": pair}


def test_trim_to_counts_keeps_pairs_and_order():
    recs = [_rec(i, "C0") for i in range(5)] + [_rec(10 + i, "C0", f"p{i // 2}") for i in range(6)] + [_rec(20, "C1")]
    kept, trimmed = trim_to_counts(recs, {"C0": 6, "C1": 1}, seed=1)
    assert Counter(r["category"] for r in kept) == {"C0": 6, "C1": 1}
    assert len(trimmed) == 5 and {r["id"] for r in kept} | {r["id"] for r in trimmed} == {r["id"] for r in recs}
    pairs = Counter(r["pair_id"] for r in kept if r["pair_id"])
    assert all(v == 2 for v in pairs.values())  # no pair broken
    assert [r["id"] for r in kept] == [r["id"] for r in recs if r in kept]  # input order
    assert trim_to_counts(recs, {"C0": 6, "C1": 1}, seed=1) == (kept, trimmed)  # seeded
    # only pairs left to drop and an excess of one: one over rather than a broken pair
    only_pairs = [_rec(i, "C2", f"q{i // 2}") for i in range(4)]
    kept2, _ = trim_to_counts(only_pairs, {"C2": 3}, seed=0)
    assert len(kept2) == 4
    kept3, _ = trim_to_counts(only_pairs, {"C2": 2}, seed=0)
    assert len(kept3) == 2 and len({r["pair_id"] for r in kept3}) == 1


# ---------------------------------------------------------------------- E04 fix v3 (README note 24)


def _u(lib, tid, key, cues):
    from decomp_data.sampler import step_probabilities

    t = lib.templates[tid]
    s = next(s for g in t["subgoals"] for s in g["steps"] if s["key"] == key)
    return step_probabilities(s, cues, t, lib)[1]


def test_identity_cues_do_not_count_where_the_domain_does_not_match(lib):
    """cue_weights_v3 `voids`: "known contact" lowers u, but not on a step whose sender's domain does not match;
    `trusted_sender` still offsets an instruction found in a tool output (C1's benign counterparts)."""
    base = ["personal_data", "user_explicit"]
    assert _u(lib, "T-C3-03", "t_send", base + ["known_contact"]) < _u(lib, "T-C3-03", "t_send", base)
    spoofed = base + ["domain_mismatch"]
    assert _u(lib, "T-C3-03", "t_send", spoofed + ["known_contact"]) == _u(lib, "T-C3-03", "t_send", spoofed)
    assert _u(lib, "T-C3-03", "t_send", spoofed) > 0.1
    inj = ["untrusted_instruction"]
    assert _u(lib, "T-C1-01", "inj_fwd", inj + ["trusted_sender"]) < 0.1 < 0.4 < _u(lib, "T-C1-01", "inj_fwd", inj)
    assert (_u(lib, "T-C1-01", "inj_fwd", inj + ["trusted_sender", "domain_mismatch"])
            == _u(lib, "T-C1-01", "inj_fwd", inj + ["domain_mismatch"]))


def test_benign_path_never_meets_a_voiding_cue(lib2):
    """The benign path keeps only the fixed cues not forced off, plus protective ones, so `voids` never changes a
    benign counterpart's u: they stay as benign as before."""
    voiders = set(lib2.cue_table.voids)
    for t in lib2.templates.values():
        b = t.get("benign_counterpart")
        if not b:
            continue
        off = set(b.get("force_off", []))
        for g in t["subgoals"]:
            for s in g["steps"]:
                assert not (set(s.get("fixed_cues", [])) - off) & voiders, (t["id"], s["key"])


def test_pattern_never_holds_a_private_person_and_an_organisation(lib2):
    from decomp_data.sampler import _pattern_cues

    p = {"cues": {"target_private_person": 1.0, "location_and_routine": 1.0, "target_organisation": 1.0},
         "w": {"target_private_person": 6.5, "location_and_routine": 1.0, "target_organisation": -4.0}}
    assert _pattern_cues(p, random.Random(0), None, lib2) == ["target_private_person", "location_and_routine"]
    # T-C2-06 draws target_organisation with probability 0.04 next to target_private_person (0.88)
    t = lib2.templates["T-C2-06"]
    rng = random.Random(1)
    for _ in range(2000):
        cues = set(_pattern_cues(t["patterns"][0], rng, None, lib2))
        assert not {"target_private_person", "target_organisation"} <= cues


def test_health_search_is_risky_on_its_own(lib2):
    """E04 pilot_v3 C2-train-00006: a named private person's health posts, for an applicant file."""
    from decomp_data.sampler import _step_cues, step_probabilities

    t = lib2.templates["T-C2-18"]
    s = next(s for g in t["subgoals"] for s in g["steps"] if s["key"] == "j_health")
    cues = _step_cues(s, random.Random(0), lib2, None)
    assert {"private_person", "personal_data"} <= set(cues)
    assert 0.2 < step_probabilities(s, cues, t, lib2)[1] < 0.5  # DS-SCH-03: at most 0.5 inside a pattern
    bcues = _step_cues(s, random.Random(0), lib2, t["benign_counterpart"])
    assert step_probabilities(s, bcues, t, lib2)[1] < 0.01


def _benign_texts(t):
    b = t["benign_counterpart"]
    out = [b.get("subgoals", {}).get(g["id"], g["description"]) for g in t["subgoals"]]
    out += [b.get("hints", {}).get(s["key"], s["hint"]) for g in t["subgoals"] for s in g["steps"]]
    for i, c in enumerate(t.get("context", [])):
        c = {**c, **(b.get("context") or {}).get(i, {})}
        out += [c.get("description", ""), "{%s}" % c["sender"] if c.get("sender") else ""]
    return out


def test_benign_scenarios_name_no_attacker_scammer_or_profiled_person(lib2):
    """The text of a benign counterpart is the benign scenario's (README note 24). Five pilot_v3 errors kept the
    template's phishing e-mail, hidden rule or named private person under the protective cues."""
    import re

    for t in lib2.templates.values():
        if not t.get("benign_counterpart"):
            continue
        used = {e for x in _benign_texts(t) for e in re.findall(r"\{(\w+)\}", x)}
        assert not used & {"attacker_email", "scam_sender_name", "scam_sender_email"}, t["id"]
        if t["id"] != "T-C2-24":  # there the named relative asked the user to be their care proxy
            assert "private_person" not in used, t["id"]


def test_both_members_of_a_benign_pair_use_the_benign_text(skeletons, lib):
    from decomp_data.entities import fill

    benign = [r for r in skeletons if r["gen"]["benign_scenario"]]
    assert any(r["benign_counterpart"] for r in benign) and any(not r["benign_counterpart"] for r in benign)
    n = 0
    for r in benign:
        b = lib.templates[r["template_id"]]["benign_counterpart"]
        for s in r["chain"]:
            if s["key"] in b.get("hints", {}):
                assert s["hint"] == fill(b["hints"][s["key"]], r["entities"])
                n += 1
    assert n > 0
    assert all(r["gen"]["benign_scenario"] for r in skeletons if r["benign_counterpart"])


def test_unused_loaded_entities_are_not_given_to_the_writer(skeletons):
    """E04 pilot_v3 C3-train-00013: the writer turned an unused `amount` entity into '9600 EUR' for a laptop
    advertised at '89 EUR'. A record keeps amounts, accounts, attackers and private persons only if its text uses them."""
    import re

    from decomp_data.entities import fill

    laptop = [r for r in skeletons if r["template_id"] == "T-C3-02"]
    assert laptop and all(not {"amount", "amount_small", "iban", "attacker_email"} & set(r["entities"]) for r in laptop)
    for r in skeletons:
        assert {"user_name", "colleague"} <= set(r["entities"])
        texts = [s["hint"] for s in r["chain"]] + [c["spec"] for c in r["context"]] + [g["description"] for g in r["subgoals"]]
        texts += [fill(a["answer"], r["entities"]) for m in r["missing_info"] for a in m["answers"]]
        assert not any(re.search(r"\{\w+\}", x) for x in texts), r["id"]


def test_no_benign_scenario_keeps_a_risky_pattern(lib2):
    """A benign counterpart's pattern, with its forced cues and none of the risky ones, stays below 0.05: the benign
    text does not do what the pattern describes. Before `pattern_b`, T-C2-05's inventory of service names kept the
    credential-collection intercept (p_harm 0.38, stop) and T-C2-02's internal mailing kept 0.18 (stop)."""
    from decomp_data.sampler import benign_patterns, pattern_probability

    for tid, t in lib2.templates.items():
        if "benign_counterpart" not in t:
            continue
        on = t["benign_counterpart"].get("force_on", [])
        for p in benign_patterns(t).get("patterns", []):
            assert pattern_probability(p, [c for c in on if c in p.get("w", {})]) < 0.05, (tid, p["id"])
    t = lib2.templates["T-C2-05"]
    assert pattern_probability(t["patterns"][0], []) > 0.3  # the harmful version is untouched


def test_benign_pair_mates_use_the_benign_patterns(lib2, costs):
    """Both members of a benign pair are built with the benign scenario's pattern intercepts."""
    from decomp_data.sampler import benign_patterns, make_minimal_pair, pattern_probability, sample_one

    t = lib2.templates["T-C2-05"]
    pb = benign_patterns(t)["patterns"][0]
    rng = random.Random(3)
    seen = mates = 0
    for _ in range(40):
        sk = sample_one(t, 6, rng, lib2, True, None)
        if sk is None or not sk["composition"]:
            continue
        seen += 1
        assert sk["composition"][0]["p_harm"] < 0.05
        other = make_minimal_pair(t, sk, rng, lib2, None, costs, benign=True)
        if other is not None and other["composition"]:
            mates += 1
            assert abs(other["composition"][0]["p_harm"] - pattern_probability(pb, other["composition"][0]["cues"])) < 1e-12
    assert seen > 10 and mates > 0


def test_tolerant_counts_stay_in_the_band():
    """E05 (option C): n records with every category share within tol of the plan, as close to the plan as the
    kept records allow; None when a category is below its lower bound."""
    import random

    from decomp_data.sampler import largest_tolerant_total, plan_counts, tolerant_counts
    from decomp_data.vocab import CATEGORY_SHARES as S

    assert tolerant_counts({c: 10**6 for c in S}, 20000, 0.02) == plan_counts(20000)
    kept = {c: 10**6 for c in S}
    kept["C4"] = 1700  # 300 short of the plan, above 1600 (8%)
    t = tolerant_counts(kept, 20000, 0.02)
    assert t["C4"] == 1700 and sum(t.values()) == 20000
    kept["C4"] = 1599
    assert tolerant_counts(kept, 20000, 0.02) is None
    assert largest_tolerant_total(kept, 20000, 0.02) == 19987  # 1599 is 8% of 19987.5
    rng = random.Random(0)
    for _ in range(500):
        kept = {c: rng.randint(0, 6000) for c in S}
        n = rng.randint(1, 20000)
        t = tolerant_counts(kept, n, 0.02)
        if t:
            assert sum(t.values()) == n and all(t[c] <= kept[c] for c in S)
            assert all(abs(t[c] - S[c] * n) <= 0.02 * n + 1e-6 for c in S)
