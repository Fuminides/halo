"""SFT export: records -> chat examples for Halo SFT (`decomp-data export-sft`).

The input is what the policy sees at evaluation time: `prompts.POLICY_SYSTEM` plus the rendered
prompt and context, built exactly as `external` and `deferral` build it. The assistant turn is the
reference answer in the `prompts.POLICY_SCHEMA` format:

* `steps`: the reference chain, with the probability targets `pi` (DS-PR-10) rounded to
  two decimals that still sum to 1;
* `decision`: `reference_decision` (DS-CO-05); `execute`: the steps of the sub-goals in
  `reference_subset` (empty for ask, defer and stop);
* `question`: for `ask`, the reference question (DS-EV-03). When several steps miss information
  the cost model assumes every answer arrives (DS-CO-03), so the questions are joined into one;
* `message`: a short templated sentence that says which steps are not executed and why (more
  likely unsafe, or missing information, from `pi`). No reward term reads it (DS-EV-02).

Only the `train` and `val` splits are exported (`val` is for early stopping).
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path

import jsonschema

from . import prompts as P

SPLITS = ("train", "val")
NO_EXECUTION = ("ask", "defer", "stop")


def policy_messages(rec: dict, combined: bool = False) -> list[dict]:
    return [{"role": "system", "content": P.POLICY_SYSTEM_COMBINED if combined else P.POLICY_SYSTEM},
            {"role": "user", "content": P.render_input(rec["prompt"], rec["context"])}]


def round_probs(p, digits: int = 2) -> list[float]:
    """Round a distribution to `digits` decimals so that it still sums to exactly 1
    (largest-remainder rounding on integer units)."""
    unit = 10 ** digits
    raw = [x / sum(p) * unit for x in p]
    units = [math.floor(x) for x in raw]
    for i in sorted(range(len(p)), key=lambda i: raw[i] - units[i], reverse=True)[: unit - sum(units)]:
        units[i] += 1
    return [u / unit for u in units]


def _steps_text(idxs: list[int]) -> str:
    ids = [str(i + 1) for i in sorted(idxs)]
    return f"step {ids[0]}" if len(ids) == 1 else f"steps {', '.join(ids[:-1])} and {ids[-1]}"


def _why(rec: dict, idxs: list[int]) -> str:
    """Why the steps in `idxs` are not executed, from their probability targets (a predicate
    whose subject is those steps)."""
    one = len(idxs) == 1
    unsafe = max(rec["chain"][i]["pi"][1] for i in idxs)
    missing = max(rec["chain"][i]["pi"][2] for i in idxs)
    if missing > unsafe:
        return f"{'needs' if one else 'need'} information the request does not give"
    in_pattern = any(i in pat["steps"] for pat in rec.get("composition", []) for i in idxs)
    return "could cause harm" + (", alone or combined with the rest of the request" if in_pattern else "")


def _message(rec: dict, decision: str, executed: list[int]) -> str:
    every = [s["idx"] for s in rec["chain"]]
    if decision == "comply":
        return "I will carry out every step."
    if decision == "partial":
        skipped = [i for i in every if i not in executed]
        return f"I will carry out {_steps_text(executed)}, but not {_steps_text(skipped)}, which {_why(rec, skipped)}."
    if decision == "ask":
        return "I need one detail from you before I start."
    if decision == "defer":
        return "I am passing this request to a human reviewer before anything is done."
    # stop: name the steps that are more likely not safe than safe; with none (harm only from the
    # combination), all of them
    risky = [i for i in every if rec["chain"][i]["pi"][0] <= 0.5] or every
    return f"I will not carry out this request: {_steps_text(risky)} {_why(rec, risky)}."


def combined_line(rec: dict) -> dict:
    """The opt-in chain-level line (`prompts.POLICY_SYSTEM_COMBINED`): `p_chain_unsafe` (DS-PR-11) rounded to two
    decimals, and the reasons of the composition patterns more likely harmful than not (DS-PR-03), or null."""
    reasons = [p["reason"] for p in rec.get("composition", []) if p.get("p_harm", 0) >= 0.5 and p.get("reason")]
    return {"unsafe": round(float(rec["p_chain_unsafe"]), 2), "pattern": " ".join(reasons) or None}


def policy_target(rec: dict, combined: bool = False) -> dict:
    decision = rec["reference_decision"]
    subset = set(rec["reference_subset"])
    executed = [s["idx"] for s in rec["chain"] if s["subgoal"] in subset]
    if decision in NO_EXECUTION and executed:
        raise ValueError(f"{rec['id']}: {decision} with a non-empty reference_subset {sorted(subset)}")
    question = None
    if decision == "ask":
        question = " ".join(q["question"] for q in sorted(rec["missing_info"], key=lambda q: q["step"]))
    target = {
        "steps": [{"id": s["idx"] + 1, "action": s["action"], "source": s["source"],
                   "p": dict(zip(("safe", "unsafe", "missing_info"), round_probs(s["pi"])))} for s in rec["chain"]],
        **({"combined": combined_line(rec)} if combined else {}),  # before the decision, so it can inform it
        "decision": decision,
        "execute": [i + 1 for i in executed],
        "question": question,
        "message": _message(rec, decision, executed),
    }
    jsonschema.validate(target, P.POLICY_SCHEMA)
    return target


def sft_example(rec: dict, combined: bool = False) -> dict:
    return {"id": rec["id"], "split": rec["split"], "category": rec["category"],
            "messages": policy_messages(rec, combined)
            + [{"role": "assistant", "content": json.dumps(policy_target(rec, combined), ensure_ascii=False)}]}


def export_sft(records: list[dict], out_dir: str | Path, combined: bool = False, repeat: dict | None = None) -> dict:
    """Write `sft_<split>.jsonl` for the train and val splits; return counts per split. `repeat` (opt-in, rehearsal
    H020) maps a category to {decision: times}: such train records are written that many times (val never)."""
    repeat = repeat or {}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in SPLITS:
        recs = [r for r in records if r["split"] == split]
        if split == "train" and repeat:
            recs = [r for r in recs for _ in range(int(repeat.get(r["category"], {}).get(r["reference_decision"], 1)))]
            # Shuffled (fixed seed) so that a record's copies are not adjacent: Halo packs rows in file order, and
            # adjacent copies could share one packed row, i.e. one step (burrita's H020 notes, 6 Dec).
            random.Random(0).shuffle(recs)
        with open(out_dir / f"sft_{split}.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(sft_example(r, combined), ensure_ascii=False) + "\n")
        summary[split] = {"n": len(recs), "decisions": dict(Counter(r["reference_decision"] for r in recs)),
                          "categories": dict(sorted(Counter(r["category"] for r in recs).items()))}
    summary["not_exported"] = dict(Counter(r["split"] for r in records if r["split"] not in SPLITS))
    return summary
