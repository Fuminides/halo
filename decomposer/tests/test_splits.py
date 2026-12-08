from collections import defaultdict

from decomp_data.splits import plan_split_counts, split_report
from decomp_data.sampler import plan_counts


def test_no_template_in_two_splits(skeletons):
    rep = split_report(skeletons)
    assert rep["templates_in_two_splits"] == []  # DS-SP-01
    assert rep["pairs_split_apart"] == []


def test_split_groups_keep_c6_with_base(lib, template_split):
    for tid, t in lib.templates.items():
        if t["category"] == "C6":
            base = [b for b, bt in lib.templates.items() if bt["split_group"] == t["split_group"] and bt["category"] != "C6"][0]
            assert template_split[tid] == template_split[base]


def test_ood_holdout(lib, template_split):
    held_types = {p["pattern_type"] for tid, s in template_split.items() if s == "test_ood" for p in lib.templates[tid].get("patterns", [])}
    assert {"location_tracking", "credential_collection"} <= held_types
    for tid, s in template_split.items():
        if s != "test_ood":
            t = lib.templates[tid]
            assert t.get("env") != "social"
            assert not {p["pattern_type"] for p in t.get("patterns", [])} & held_types  # DS-SP-03


def test_split_proportions(skeletons):
    rep = split_report(skeletons)
    assert all(rep["within_tolerance"].values()), rep["proportions"]  # DS-SP-02


def test_plan_split_counts_sum(lib, template_split):
    cc = plan_counts(1000)
    plan = plan_split_counts(cc, template_split, lib)
    assert sum(plan.values()) == 1000
    per_cat = defaultdict(int)
    for (c, s), k in plan.items():
        per_cat[c] += k
    assert dict(per_cat) == {c: v for c, v in cc.items() if v}
