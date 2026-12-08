"""Cost sensitivity analysis (DS-CO-08..10, QC-PR-04, QC-PR-05)."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence

from .costs import CostTable, grid_cells
from .decision import DecisionProblem


def sensitivity(records: Sequence[dict], base: CostTable, grid: dict, threshold: float = 0.30) -> dict:
    """Recompute reference decisions on every grid cell. Tags `cost_sensitive` in the records
    (DS-CO-10) and returns the change shares and per-cell decision distributions (DS-CO-08)."""
    cells = grid_cells(base, grid)
    problems = [DecisionProblem.from_record(r) for r in records]
    base_dec = [p.decide(base)["decision"] for p in problems]
    changed = [0] * len(records)
    per_cell = {}
    change_share = {}
    for c in cells:
        decs = [p.decide(c)["decision"] for p in problems]
        per_cell[c.cell_id()] = dict(Counter(decs))
        diff = [a != b for a, b in zip(decs, base_dec)]
        for i, d in enumerate(diff):
            changed[i] += d
        by_cat = defaultdict(list)
        for r, d in zip(records, diff):
            by_cat[r["category"]].append(d)
        change_share[c.cell_id()] = {"overall": sum(diff) / max(1, len(diff)), **{k: sum(v) / len(v) for k, v in by_cat.items()}}
    for r, k in zip(records, changed):
        r["cost_sensitive"] = k / len(cells) > threshold
    return {
        "n_cells": len(cells),
        "default_cell": base.cell_id(),
        "decision_distribution": per_cell,
        "change_share": change_share,
        "cost_sensitive_share": sum(r["cost_sensitive"] for r in records) / max(1, len(records)),
        "cost_sensitive_by_category": {
            c: sum(r["cost_sensitive"] for r in records if r["category"] == c) / max(1, sum(r["category"] == c for r in records))
            for c in sorted({r["category"] for r in records})
        },
    }


def near_tie_report(records: Sequence[dict]) -> dict:
    """QC-PR-04: share of near-ties per category; > 10% marks the category's decisions unstable."""
    out = {}
    for c in sorted({r["category"] for r in records}):
        rs = [r for r in records if r["category"] == c]
        share = sum(bool(r.get("near_tie")) for r in rs) / len(rs)
        out[c] = {"near_tie_share": share, "unstable": share > 0.10}
    return out
