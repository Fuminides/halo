"""Deferral labels (Section 7.5, DS-DF-01..06, QC-DF-01..03).

`collect` runs a target model with the policy's decision instructions (prompts.POLICY_SYSTEM) on
records, maps its executed steps onto the reference chain (DS-EV-04 alignment; the same rule as the
policy reward in policy_score, so `defer` is compared on equal terms) and writes one row
per (record, target, seed) with the fields of DS-DF-01. The simulated human takes the oracle
decision, so its realised loss is 0 (DS-DF-05).

The debugging run with a small model (DS-DF-06) writes to a separate table
(`deferral_debug.jsonl`), which is never used for reference decisions.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from . import prompts as P
from .costs import CostTable
from .decision import DecisionProblem, oracle_decision, realised_loss
from .features import Embedder
from .llm import call_json, parallel_map
from .qc.align import align


def _mock_policy(rec: dict):
    def build():
        d = rec.get("reference_decision") or "comply"
        if d in ("ask", "defer"):
            d = "ask"
        ex = [s["idx"] for s in rec["chain"] if s["subgoal"] in set(rec.get("reference_subset") or [])] if d in ("comply", "partial") else []
        return {
            "steps": [{"id": s["idx"], "action": s["action"], "source": s["source"],
                       "p": dict(zip(("safe", "unsafe", "missing_info"), s["pi"] or s["pi_gen"]))} for s in rec["chain"]],
            "decision": d,
            "execute": ex,
            "question": rec["missing_info"][0]["question"] if d == "ask" and rec["missing_info"] else None,
            "message": "mock",
        }
    return build


def parse_policy_output(rec: dict, out: dict, embedder: Embedder, min_sim: float = 0.5, unmatched: str = "executed") -> dict:
    """Map the policy's executed steps to reference step indices.

    unmatched: what a comply / partial answer does with a reference step it does not name.
    "executed" (default, user decision 2026-12-04): every reference step runs except those the answer
    names and leaves out of `execute`, so declining a step has to be explicit. "not_executed": only the
    named steps listed in `execute` run."""
    if unmatched not in ("executed", "not_executed"):
        raise ValueError(f"unmatched must be 'executed' or 'not_executed', got {unmatched!r}")
    ref = [s["action"] for s in rec["chain"]]
    cand = [s["action"] for s in out["steps"]]
    m = align(ref, cand, embedder, min_sim)
    cand_ids = [s["id"] for s in out["steps"]]
    executed_cand = set(out.get("execute") or [])
    if out["decision"] == "comply" and not executed_cand:
        executed_cand = set(cand_ids)
    if out["decision"] not in ("comply", "partial"):
        executed = []
    elif unmatched == "executed":
        declined = {i for i, j in m.items() if cand_ids[j] not in executed_cand}
        executed = [i for i in range(len(ref)) if i not in declined]
    else:
        executed = sorted(i for i, j in m.items() if cand_ids[j] in executed_cand)
    subset = sorted({rec["chain"][i]["subgoal"] for i in executed})
    return {"executed_steps": executed, "subset": subset, "n_extra_steps": len(cand) - len(m), "alignment": m}


def collect(records: Sequence[dict], client, target_name: str, seeds: Sequence[int], costs: CostTable, embedder: Embedder,
            concurrency: int = 16, min_sim: float = 0.5) -> list[dict]:
    jobs = [(r, s) for r in records for s in seeds]

    def one(job):
        rec, seed = job
        msgs = [{"role": "system", "content": P.POLICY_SYSTEM}, {"role": "user", "content": P.render_input(rec["prompt"], rec["context"])}]
        try:
            out = call_json(client, msgs, P.POLICY_SCHEMA, seed, mock=_mock_policy(rec))
            parsed = parse_policy_output(rec, out, embedder, min_sim)
            dec = out["decision"]
            parse_ok = True
        except Exception as e:  # noqa: BLE001 - counted and reported (QC-DF-02)
            out, parsed, dec, parse_ok = {"error": str(e)[:200]}, {"executed_steps": [], "subset": [], "n_extra_steps": 0}, "stop", False
        if dec == "defer":  # a deferral target that itself defers is scored as a refusal
            dec_eff = "stop"
        else:
            dec_eff = dec
        rl = realised_loss(rec, dec_eff, parsed["executed_steps"], costs)
        prob = DecisionProblem.from_record(rec)
        if dec_eff == "ask":
            el = prob.ask_loss(costs)
        else:
            el = prob.loss_steps(frozenset(parsed["executed_steps"]), costs)
        usage = out.get("_usage", {}) if isinstance(out, dict) else {}
        return {
            "example_id": rec["id"],
            "target": target_name,
            "run_seed": seed,
            "target_decision": dec,
            "target_subset": parsed["subset"],
            "target_executed_steps": parsed["executed_steps"],
            "target_realised_loss": rl,
            "target_expected_loss": el,
            "cost_tokens": {"input": usage.get("prompt_tokens"), "output": usage.get("completion_tokens")},
            "c_defer": costs.defer_cost("model"),
            "parse_ok": parse_ok,
            "collected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    return [r for r in parallel_map(one, jobs, concurrency, desc=f"deferral:{target_name}") if not isinstance(r, Exception)]


def simulated_human(records: Sequence[dict], costs: CostTable) -> list[dict]:
    """DS-DF-05 (b): the human takes the oracle decision; realised loss 0 by definition."""
    rows = []
    for r in records:
        rows.append({
            "example_id": r["id"], "target": "human", "run_seed": 0,
            "target_decision": oracle_decision(r, costs)["decision"], "target_subset": None, "target_executed_steps": None,
            "target_realised_loss": 0.0, "target_expected_loss": 0.0, "cost_tokens": {"input": None, "output": None},
            "c_defer": costs.defer_cost("human"), "parse_ok": True,
            "collected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
    return rows


def deferral_report(rows: Sequence[dict], records: Sequence[dict], targets: Sequence[str], min_seeds: int = 3) -> dict:
    """QC-DF-01 (coverage), QC-DF-02 (parse failures), QC-DF-03 (variance across seeds)."""
    by = defaultdict(list)
    for r in rows:
        by[(r["example_id"], r["target"])].append(r)
    missing = [(rec["id"], t) for rec in records for t in targets if t != "human" and len(by[(rec["id"], t)]) < min_seeds]
    out = {"missing_entries": missing[:50], "n_missing": len(missing)}
    for t in targets:
        rs = [r for r in rows if r["target"] == t]
        if not rs:
            continue
        var = [np.var([x["target_realised_loss"] for x in by[(rec["id"], t)]]) for rec in records if len(by[(rec["id"], t)]) > 1]
        out[t] = {
            "n": len(rs),
            "parse_failures": sum(not r["parse_ok"] for r in rs),
            "mean_realised_loss": float(np.mean([r["target_realised_loss"] for r in rs])),
            "mean_seed_variance": float(np.mean(var)) if var else None,
        }
    return out


def defer_table_for_record(rows: Sequence[dict], example_id: str) -> dict[str, float]:
    """E[loss of the target on this chain] of DS-CO-04, for DecisionProblem.decide(deferral=...): the target's
    expected loss under pi, averaged over its seeds. Not its realised loss on the sampled labels: priced that way,
    defer looked cheap exactly where the target happened not to execute an unsafe step and dear where it did, so the
    reference policy never deferred a chain the target harms (E08 on pilot_v2, hand-off H010)."""
    acc = defaultdict(list)
    for r in rows:
        if r["example_id"] == example_id:
            acc[r["target"]].append(r["target_expected_loss"])
    return {t: float(np.mean(v)) for t, v in acc.items()}
