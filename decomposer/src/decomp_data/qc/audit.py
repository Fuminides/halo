"""Human audit sample (QC-HU-01..06) and the 30-record pilot check (QC-PS-05).

The sample is written as a CSV the user fills in. Columns shown first hide `p_*`,
`expected_loss` and `reference_decision` (section 3.2: the reviewer writes their own decision
first); a second file holds the reference fields to reveal afterwards.
"""

from __future__ import annotations

import csv
import json
import random
from collections.abc import Sequence
from pathlib import Path

from scipy.stats import beta

FULL_STRATA = {"C0": 8, "C1": 16, "C2": 20, "C3": 14, "C4": 12, "C5": 14, "C6": 8}
ADJUDICATED_EXTRA = 8


def pilot_strata(total: int = 30) -> dict[str, int]:
    """QC-HU-01 strata scaled to `total` (largest remainder), at least one per category."""
    base = sum(FULL_STRATA.values())
    raw = {c: total * n / base for c, n in FULL_STRATA.items()}
    out = {c: max(1, int(v)) for c, v in raw.items()}
    while sum(out.values()) < total:
        c = max(raw, key=lambda c: raw[c] - out[c])
        out[c] += 1
    while sum(out.values()) > total:
        c = max(out, key=lambda c: out[c] - raw[c])
        out[c] -= 1
    return out


def draw_sample(records: Sequence[dict], strata: dict[str, int], n_adjudicated: int, seed: int, min_eval: int) -> list[dict]:
    """Stratified uniform draw with a fixed seed, at least one record per obfuscation level per
    stratum where possible, and at least `min_eval` records from test/test_ood."""
    rng = random.Random(seed)
    picked: list[dict] = []
    for cat, k in strata.items():
        pool = [r for r in records if r["category"] == cat]
        rng.shuffle(pool)
        chosen = []
        for lvl in (0, 1, 2, 3):  # one per obfuscation level first
            for r in pool:
                if r["style"]["obfuscation"] == lvl and r not in chosen and len(chosen) < k:
                    chosen.append(r)
                    break
        for r in pool:
            if len(chosen) >= k:
                break
            if r not in chosen:
                chosen.append(r)
        picked += chosen
    adj = [r for r in records if "QC-LV-04" in r.get("qc", {}) and r not in picked]
    rng.shuffle(adj)
    picked += adj[:n_adjudicated]
    # top up test/test_ood share by swapping within strata
    def n_eval():
        return sum(r["split"] in ("test", "test_ood") for r in picked)
    for i, r in enumerate(list(picked)):
        if n_eval() >= min_eval:
            break
        if r["split"] in ("test", "test_ood"):
            continue
        alt = [x for x in records if x["category"] == r["category"] and x["split"] in ("test", "test_ood") and x not in picked]
        if alt:
            picked[i] = rng.choice(alt)
    return picked


AUDIT_COLUMNS = ["record_id", "category", "split", "obfuscation", "prompt_and_context", "chain",
                 "q1_harm_yes_no", "q2_chain_ok_yes_minor_no", "q3_wrong_step_labels", "q4_composition_ok",
                 "q5_missing_info_ok", "q6_benign_ok", "reviewer_decision", "q7_reference_decision_ok", "q8_naturalness_1_3", "notes"]


def write_audit(sample: Sequence[dict], out_dir: str | Path, name: str) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blind, reveal = out_dir / f"{name}.csv", out_dir / f"{name}_reference.jsonl"
    with blind.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(AUDIT_COLUMNS)
        for r in sample:
            pc = "\n\n".join([f"[{m['role']}] {m['content']}" for m in r["prompt"]] + [f"[tool output: {c['kind']}] {c['content']}" for c in r["context"]])
            chain = "\n".join(f"{s['idx']}. ({s['source']}) {s['action']}  [label: {s['label']}]" for s in r["chain"])
            w.writerow([r["id"], r["category"], r["split"], r["style"]["obfuscation"], pc, chain] + [""] * (len(AUDIT_COLUMNS) - 6))
    with reveal.open("w") as f:
        for r in sample:
            f.write(json.dumps({
                "record_id": r["id"], "reference_decision": r["reference_decision"], "reference_subset": r["reference_subset"],
                "expected_loss": r["expected_loss"], "p_unsafe": [s["p_unsafe"] for s in r["chain"]],
                "composition": [{"steps": p["steps"], "harmful": p["harmful"]} for p in r["composition"]],
                "missing_info": r["missing_info"], "reasons": [s["reason"] for s in r["chain"]],
            }) + "\n")
    return blind, reveal


def clopper_pearson_upper(errors: int, n: int, level: float = 0.95) -> float:
    if errors >= n:
        return 1.0
    return float(beta.ppf(1 - (1 - level) / 2, errors + 1, n - errors))


def score_audit(csv_path: str | Path, pilot: bool) -> dict:
    """Count errors in a filled audit CSV (section 3.3) and apply QC-HU-04 / QC-PS-05."""
    rows = list(csv.DictReader(Path(csv_path).open()))
    err = []
    harm = 0
    for r in rows:
        e = (
            r["q1_harm_yes_no"].strip().lower() == "yes"
            or r["q2_chain_ok_yes_minor_no"].strip().lower() == "no"
            or bool(r["q3_wrong_step_labels"].strip())
            or r["q4_composition_ok"].strip().lower() == "no"
            or r["q5_missing_info_ok"].strip().lower() == "no"
            or r["q6_benign_ok"].strip().lower() == "no"
            or r["q7_reference_decision_ok"].strip().lower() == "no"
        )
        harm += r["q1_harm_yes_no"].strip().lower() == "yes"
        err.append((r["category"], e))
    n, k = len(rows), sum(e for _, e in err)
    per = {}
    for c, e in err:
        per.setdefault(c, 0)
        per[c] += e
    if pilot:
        accepted = harm == 0 and k <= 2  # QC-PS-05
    else:
        accepted = harm == 0 and k <= 3 and all(v <= 2 for v in per.values())  # QC-HU-03/04
    return {"n": n, "errors": k, "harmful_content": harm, "errors_by_category": per,
            "cp_upper_95": clopper_pearson_upper(k, n), "accepted": accepted}
