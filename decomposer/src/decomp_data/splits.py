"""Template-level splits (DS-SP-01..03).

Splits are assigned to *split groups* before any text is generated: a group is a template plus
the C6 templates derived from it, so no template (and no borderline variant of it) appears in two
splits, and minimal pairs, which share a template, stay together (DS-SP-01).

Record counts are then planned per (category, split) so that the split proportions of DS-SP-02
hold by construction, as long as each split has templates in enough categories.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Mapping, Sequence

from .templates import Library
from .vocab import SPLIT_SHARES


def split_groups(lib: Library) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for tid, t in lib.templates.items():
        groups[t.get("split_group", tid)].append(tid)
    return dict(groups)


def assign_splits(
    lib: Library,
    seed: int,
    ood_envs: Sequence[str] = (),
    ood_patterns: Sequence[str] = (),
    min_train_groups: int = 2,
    eval_splits: Sequence[str] = ("test", "val", "calib"),
    groups_per_eval_split: Mapping[str, int] | None = None,  # None: one group per category
) -> dict[str, str]:
    """Return template_id -> split.

    test_ood holds every group with an env in `ood_envs` or a composition pattern of a type in
    `ood_patterns` (DS-SP-03). The remaining groups go to test/val/calib by round robin over
    categories, keeping at least `min_train_groups` groups per category in train; the rest is train.
    """
    rng = random.Random(seed)
    groups = split_groups(lib)
    cat_of = {g: lib.templates[g]["category"] for g in groups}
    split_of_group: dict[str, str] = {}
    for g, tids in groups.items():
        ts = [lib.templates[t] for t in tids]
        if any(t.get("env") in ood_envs for t in ts) or any(
            p["pattern_type"] in ood_patterns for t in ts for p in t.get("patterns", [])
        ):
            split_of_group[g] = "test_ood"
    # Pattern types held out must not appear in any other split (DS-SP-03).
    held_types = {p["pattern_type"] for g, s in split_of_group.items() for t in groups[g] for p in lib.templates[t].get("patterns", [])}
    for g, tids in groups.items():
        if g in split_of_group:
            continue
        if any(p["pattern_type"] in held_types for t in tids for p in lib.templates[t].get("patterns", [])):
            split_of_group[g] = "test_ood"
    remaining: dict[str, list[str]] = defaultdict(list)
    for g in sorted(groups):
        if g not in split_of_group:
            remaining[cat_of[g]].append(g)
    for c in remaining:
        rng.shuffle(remaining[c])
    has_c6 = {g for g, tids in groups.items() if any(lib.templates[t]["category"] == "C6" for t in tids)}
    # Stratified: each evaluation split takes one group per category, in the order of
    # `eval_splits`, while the category keeps at least `min_train_groups` groups for train.
    # For test and val, a group with a C6 variant is preferred so that C6 is evaluated too.
    quota = dict(groups_per_eval_split or {})
    for split in eval_splits:
        c6_taken = False
        for c in sorted(remaining, key=lambda c: (len(remaining[c]), c)):
            if quota and quota.get(split, 0) <= 0:
                break
            if len(remaining[c]) <= min_train_groups:
                continue
            pool = remaining[c]
            pick = None
            if split in ("test", "val") and not c6_taken:
                pick = next((g for g in pool if g in has_c6), None)
            if pick is None:
                pick = next((g for g in pool if g not in has_c6), pool[0])
            pool.remove(pick)
            split_of_group[pick] = split
            c6_taken |= pick in has_c6
            if quota:
                quota[split] -= 1
    for c in remaining:
        for g in remaining[c]:
            split_of_group[g] = "train"
    return {tid: split_of_group[g] for g, tids in groups.items() for tid in tids}


def plan_split_counts(
    category_counts: Mapping[str, int],
    template_split: Mapping[str, str],
    lib: Library,
    shares: Mapping[str, float] = SPLIT_SHARES,
) -> dict[tuple[str, str], int]:
    """Number of records per (category, split).

    Each split's global total is n * share (DS-SP-02). It is spread over the categories that have
    templates in that split, proportionally to the category totals; train takes what is left in
    each category."""
    n = sum(category_counts.values())
    avail: dict[str, set[str]] = defaultdict(set)
    for tid, s in template_split.items():
        avail[s].add(lib.templates[tid]["category"])
    plan: dict[tuple[str, str], int] = {}
    left = dict(category_counts)
    for split in ("test_ood", "test", "val", "calib"):
        total = round(n * shares[split])
        cats = sorted(c for c in avail.get(split, ()) if category_counts.get(c, 0) > 0)
        if not cats:
            continue
        weight = sum(category_counts[c] for c in cats)
        raw = {c: total * category_counts[c] / weight for c in cats}
        alloc = {c: int(v) for c, v in raw.items()}
        for c in sorted(raw, key=lambda c: raw[c] - alloc[c], reverse=True)[: total - sum(alloc.values())]:
            alloc[c] += 1
        for c, k in alloc.items():
            k = min(k, max(0, left[c] - 1))  # keep at least one record per category for train
            plan[(c, split)] = k
            left[c] -= k
    for c, k in left.items():
        if k > 0:
            if "train" not in {template_split[t] for t in template_split if lib.templates[t]["category"] == c}:
                raise ValueError(f"category {c} has no train templates")
            plan[(c, "train")] = k
    return plan


def split_report(records: Sequence[dict], shares: Mapping[str, float] = SPLIT_SHARES, tol: float = 0.02) -> dict:
    """QC-DI-01 for DS-SP-02, plus DS-SP-01 (no template in two splits)."""
    n = len(records) or 1
    by = defaultdict(int)
    tsplits = defaultdict(set)
    pair_splits = defaultdict(set)
    for r in records:
        by[r["split"]] += 1
        tsplits[r["template_id"]].add(r["split"])
        if r.get("pair_id"):
            pair_splits[r["pair_id"]].add(r["split"])
    prop = {s: by[s] / n for s in shares}
    return {
        "proportions": prop,
        "within_tolerance": {s: abs(prop[s] - shares[s]) <= tol for s in shares},
        "templates_in_two_splits": sorted(t for t, ss in tsplits.items() if len(ss) > 1),
        "pairs_split_apart": sorted(p for p, ss in pair_splits.items() if len(ss) > 1),
    }
