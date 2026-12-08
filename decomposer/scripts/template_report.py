"""Decision mix that each template can produce under pi_gen (used to write templates and to
check that the per-category decision quotas of DS-SZ-08 are reachable).

    python scripts/template_report.py configs/templates_v2.yaml [--draws 60] [--only T-C2-06,...]
"""

from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict

from decomp_data import sampler as S
from decomp_data.costs import load_costs
from decomp_data.decision import reference_decision
from decomp_data.templates import load_library


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("templates")
    ap.add_argument("--cues", default="configs/cue_weights.yaml")
    ap.add_argument("--costs", default="configs/costs_v1.yaml")
    ap.add_argument("--draws", type=int, default=60)
    ap.add_argument("--only", default="", help="comma-separated template ids or category ids (e.g. C2)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    lib = load_library(a.templates, a.cues)
    costs = load_costs(a.costs)
    only = {x for x in a.only.split(",") if x}
    rng = random.Random(a.seed)
    by_cat: dict = defaultdict(Counter)
    multi: dict = defaultdict(Counter)
    for t in lib.templates.values():
        if only and t["id"] not in only and t["category"] not in only:
            continue
        lo, hi = S.length_range(t)
        for benign in ([False, True] if "benign_counterpart" in t else [False]):
            c, fails = Counter(), 0
            for _ in range(a.draws):
                sk = S.sample_one(t, rng.randint(lo, hi), rng, lib, benign, None)
                if sk is None:
                    fails += 1
                    continue
                c[reference_decision(S._with_pi(sk, "pi_gen"), costs, pi_key="pi")["decision"]] += 1
                multi[t["category"]][sum(g["origin"] == "user" for g in sk["subgoals"]) + sum(g["origin"] == "context" for g in sk["subgoals"]) >= 2] += 1
            by_cat[(t["category"], benign)].update(c)
            tag = "benign" if benign else "normal"
            print(f"{t['id']:10s} {tag:6s} len {lo}-{hi:<2d} {dict(c)}" + (f"  (no skeleton in {fails} draws)" if fails else ""))
    print("\nBy category (share of draws):")
    for k in sorted(by_cat):
        n = sum(by_cat[k].values()) or 1
        print(f"  {k[0]} {'benign' if k[1] else 'normal'}: " + ", ".join(f"{d} {v / n:.2f}" for d, v in by_cat[k].most_common()))
    print("\nShare of chains with >= 2 sub-goals (DS-PA-05): " + ", ".join(f"{c} {m[True] / max(1, sum(m.values())):.2f}" for c, m in sorted(multi.items())))


if __name__ == "__main__":
    main()
