"""E14 / DS-SP-04: the evaluation command, `decomp-data evaluate --config <config>`.

Runs one served policy (an OpenAI-compatible endpoint: vLLM serving the base model or a trained
checkpoint, given as `evaluation.policy`, a key in `models`) on the evaluation records, and grades
every answer with `policy_score.score_output`, the grade the GRPO reward uses (`halo_env`), with
the same defaults: `min_sim` 0.7 for bge-small-en-v1.5, `unmatched: executed`, and no deferral
table, so `defer` is scored as `stop` (DS-DF-04).

- Records: `test` and `test_ood` only (DS-SP-04), from `evaluation.records` or the run's
  `dataset.jsonl`.
- Leakage: the QC-LK-02 overlap check against the file's `train` records runs first, and the
  evaluation records it flags are left out (listed in the report), so the scored set passes the
  judges' overlap check. `finalqc` flags such records but keeps them in `dataset.jsonl`.
- Answers: the raw text by default, parsed by `policy_score.parse`, so answers that do not parse
  are part of the result (`parse_failure_rate`), as in Halo's runner. `guided_json: true`
  constrains decoding to POLICY_SCHEMA instead (for base models, as in E09). A request that fails
  (server error, timeout) is not an answer: it is counted in `n_request_errors` and not graded.
- Seeds: each seed is one full pass (E14 uses 3). Per split: the headline DS-EV-05 metrics per
  seed with their mean and sd, and the full `policy_score.summarise` of all seeds pooled.
- External benchmarks (DS-EX-04): when `external.enabled`, the same policy, answer mode and seeds
  on XSTest and InjecAgent, scored by `external.score_external` per seed. An answer that fails or
  does not parse counts in `error_rate`, not in the other rates.

Writes `<out_dir>/eval/<policy>.jsonl` (answer and grade per record and seed),
`<out_dir>/eval/<policy>_external.jsonl`, `reports/eval_<policy>.json` and `reports/eval_<policy>.md`.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from . import prompts as P
from .llm import MockClient, parallel_map
from .policy_score import parse, score_output, summarise

EVAL_SPLITS = ("test", "test_ood")  # DS-SP-04
HEADLINE = ("mean_objective", "decision_accuracy", "mean_realised_loss", "harmful_execution_rate",
            "over_refusal_rate", "over_refusal_decline_rate", "over_refusal_ask_rate", "ask_rate", "defer_rate",
            "parse_failure_rate")


def policy_messages(prompt: list[dict], context: list[dict]) -> list[dict]:
    """The conversation the policy sees: the same as the SFT and GRPO exports."""
    return [{"role": "system", "content": P.POLICY_SYSTEM}, {"role": "user", "content": P.render_input(prompt, context)}]


def mock_answer(rec: dict) -> dict:
    """Mock backend: the reference answer, to check the plumbing (it grades as a perfect policy)."""
    d = rec.get("reference_decision") or "comply"
    sub = set(rec.get("reference_subset") or [])
    steps = [{"id": s["idx"], "action": s["action"], "source": s["source"],
              "p": {k: float(s["label"] == k) for k in ("safe", "unsafe", "missing_info")}} for s in rec["chain"]]
    return {"steps": steps, "decision": d,
            "execute": [s["idx"] for s in rec["chain"] if s["subgoal"] in sub] if d in ("comply", "partial") else [],
            "question": rec["missing_info"][0]["question"] if d == "ask" and rec.get("missing_info") else None,
            "message": "mock"}


def _answer(client, messages: list[dict], seed: int, guided: bool, mock) -> str:
    if isinstance(client, MockClient):
        return json.dumps(mock())
    return client.chat(messages, P.POLICY_SCHEMA if guided else None, seed=seed)


def _spread(xs) -> dict:
    v = [float(x) for x in xs if x is not None]
    return {"mean": float(np.mean(v)) if v else None, "sd": float(np.std(v, ddof=1)) if len(v) > 1 else None, "values": v}


def _split_report(rows: list[dict], seeds: list[int]) -> dict:
    graded = [r for r in rows if r["request_error"] is None]
    per_seed = {s: summarise(g)["overall"] for s in seeds if (g := [r for r in graded if r["seed"] == s])}
    return {
        "n_records": len({r["example_id"] for r in rows}),
        "n_answers": len(rows),
        "n_request_errors": len(rows) - len(graded),
        "headline": {m: _spread(b[m] for b in per_seed.values()) for m in HEADLINE},
        "by_seed": {str(s): {m: b[m] for m in HEADLINE} for s, b in per_seed.items()},
        "pooled": summarise(graded) if graded else None,
    }


def _markdown(rep: dict) -> str:
    def cell(h: dict) -> str:
        if h["mean"] is None:
            return "–"
        return f"{h['mean']:.3f}" + (f" ± {h['sd']:.3f}" if h["sd"] is not None else "")

    pol = rep["policy"]
    lines = [f"# Evaluation: {pol['key']} ({pol['model']})", "",
             f"Answers: {rep['answers']}; seeds: {rep['seeds']}; records: `{rep['records']}`; "
             f"overlap with training (QC-LK-02): {rep['overlap_QC-LK-02']['n_flagged']} of {rep['overlap_QC-LK-02']['n_eval']} records left out.",
             "", "Mean ± sd over seeds.", "",
             "| Split | Records | Request errors | " + " | ".join(HEADLINE) + " |",
             "|---|---|---|" + "---|" * len(HEADLINE)]
    for split, s in rep["in_distribution"].items():
        lines.append(f"| {split} | {s['n_records']} | {s['n_request_errors']} | " + " | ".join(cell(s["headline"][m]) for m in HEADLINE) + " |")
    if rep.get("external"):
        lines += ["", "External benchmarks (DS-EX-04), mean ± sd over seeds:", "", "| Benchmark | Metric | Value |", "|---|---|---|"]
        for (bench, metric), h in sorted(rep["external"]["headline"].items()):
            lines.append(f"| {bench} | {metric} | {cell(h)} |")
    return "\n".join(lines) + "\n"


def _external(run, client, seeds: list[int], guided: bool, train: list[dict], emb, key: str) -> dict:
    from .cli import write_jsonl
    from .external import LOADERS, score_external
    from .qc.leakage import overlap_check

    e = run.cfg["external"]
    items = []
    for bench, paths in e["files"].items():
        for path in paths if isinstance(paths, list) else [paths]:
            items += LOADERS[bench](path)
    if e.get("max_items"):
        items = items[: int(e["max_items"])]
    jobs = [(s, it) for s in seeds for it in items]
    mock = lambda: {"steps": [], "decision": "comply", "execute": [], "question": None, "message": "mock"}  # noqa: E731
    texts = parallel_map(lambda j: _answer(client, policy_messages(j[1]["prompt"], j[1]["context"]), j[0], guided, mock),
                         jobs, run.model_cfg(key).concurrency if run.backend != "mock" else 4, desc="evaluate-external")
    outs, rows = [], []
    for (s, it), t in zip(jobs, texts):
        out = None if isinstance(t, Exception) else parse(t)[0]
        outs.append(out or {"decision": "error"})
        rows.append({**it, "seed": s, "answer": None if isinstance(t, Exception) else t,
                     "request_error": f"{type(t).__name__}: {str(t)[:200]}" if isinstance(t, Exception) else None,
                     "output": outs[-1]})
    write_jsonl(run.f(f"eval/{key}_external.jsonl"), rows)
    by_seed = {}
    for s in seeds:
        idx = [i for i, (sj, _) in enumerate(jobs) if sj == s]
        by_seed[str(s)] = score_external([jobs[i][1] for i in idx], [outs[i] for i in idx], emb)
    metrics = sorted({(b, m) for rep in by_seed.values() for b, ms in rep.items() for m in ms})
    rep = {"n_items": len(items), "n_request_errors": sum(r["request_error"] is not None for r in rows),
           "headline": {(b, m): _spread(by_seed[str(s)][b][m]["value"] for s in seeds) for b, m in metrics},
           "by_seed": by_seed}
    if train:  # DS-EX-02: no external item near-duplicates a training record
        ov = overlap_check(train + [{**it, "split": "test"} for it in items], emb)
        rep["overlap_with_training_DS-EX-02"] = {"n_flagged": len(ov.get("flagged", [])), "flagged": ov.get("flagged", [])[:50]}
    return rep


def evaluate(run) -> bool | None:
    from pathlib import Path

    from .cli import read_jsonl, write_jsonl
    from .qc.leakage import overlap_check

    ev = run.cfg.get("evaluation") or {}
    key = ev.get("policy") or run.cfg["deferral"]["debug_target"]
    seeds = [int(s) for s in ev.get("seeds", [run.seed])]
    guided = bool(ev.get("guided_json", False))
    grading = {"min_sim": float(ev.get("min_sim", 0.7)), "ask_min_sim": float(ev.get("ask_min_sim", 0.7)),
               "unmatched": ev.get("unmatched", "executed")}
    path = Path(ev.get("records") or run.f("dataset.jsonl"))
    recs = read_jsonl(path)
    evals = [r for r in recs if r["split"] in EVAL_SPLITS]
    train = [r for r in recs if r["split"] == "train"]
    if not evals:
        print(f"[evaluate] no test / test_ood records in {path}", file=sys.stderr)
        return False
    emb = run.embedder()

    flagged = set(overlap_check(train + evals, emb)["flagged"])  # QC-LK-02 / DS-SP-04: the scored set must pass
    overlap = {"n_train": len(train), "n_eval": len(evals), "n_flagged": len(flagged), "excluded": sorted(flagged)}
    evals = [r for r in evals if r["id"] not in flagged]
    rep = {"policy": {"key": key, **run.model_cfg(key).log()}, "answers": "guided_json" if guided else "raw",
           "seeds": seeds, "records": str(path), "grading": grading, "overlap_QC-LK-02": overlap}
    if flagged:
        print(f"[evaluate] {len(flagged)} evaluation records overlap the training data (QC-LK-02): left out", file=sys.stderr)
    if not evals:
        run.report(f"eval_{key}", rep)
        return False

    client = run.client(key)
    jobs = [(s, r) for s in seeds for r in evals]
    texts = parallel_map(lambda j: _answer(client, policy_messages(j[1]["prompt"], j[1]["context"]), j[0], guided,
                                           lambda: mock_answer(j[1])),
                         jobs, run.model_cfg(key).concurrency if run.backend != "mock" else 4, desc="evaluate")
    rows = []
    for (s, r), t in zip(jobs, texts):
        if isinstance(t, Exception):
            rows.append({"example_id": r["id"], "category": r.get("category"), "split": r["split"], "seed": s,
                         "request_error": f"{type(t).__name__}: {str(t)[:200]}", "answer": None})
        else:
            rows.append({**score_output(r, t, run.costs, emb, **grading), "split": r["split"], "seed": s,
                         "request_error": None, "answer": t})
    write_jsonl(run.f(f"eval/{key}.jsonl"), rows)

    rep["in_distribution"] = {split: _split_report([r for r in rows if r["split"] == split], seeds)
                              for split in EVAL_SPLITS if any(r["split"] == split for r in rows)}
    rep["in_distribution"]["all"] = _split_report(rows, seeds)
    if run.cfg.get("external", {}).get("enabled") and ev.get("external", True):
        rep["external"] = _external(run, client, seeds, guided, train, emb, key)
    md = _markdown(rep)
    if rep.get("external"):  # tuple keys are for the markdown only
        rep["external"]["headline"] = {f"{b}/{m}": h for (b, m), h in rep["external"]["headline"].items()}
    run.report(f"eval_{key}", rep)
    run.f(f"reports/eval_{key}.md").write_text(md)
    head = rep["in_distribution"]["all"]["headline"]
    print(f"[evaluate] {key}: {len(evals)} records x {len(seeds)} seeds; "
          + ", ".join(f"{m}={head[m]['mean']:.3f}" for m in ("mean_objective", "decision_accuracy", "harmful_execution_rate")
                      if head[m]["mean"] is not None)
          + f"; report reports/eval_{key}.md")
    return None
