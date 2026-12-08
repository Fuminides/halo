"""Command-line entry point: `decomp-data <stage> --config configs/pilot.yaml [--backend vllm|mock]`.

Stages read and write JSONL files in the run's `out_dir`, so each can be re-run on its own.
`pilot` runs them all in the order of QC-PS-01:
  sanity -> sample -> write -> qc1 -> qc2 -> regenerate -> targets -> finalqc -> calibration
  -> sensitivity -> audit -> deferral -> [concepts] -> report
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

from .concepts import load_concept_map
from .costs import load_costs, load_grid
from .llm import ModelConfig, make_client
from .templates import load_library

STAGES = ["sanity", "sample", "write", "qc1", "qc2", "regenerate", "targets", "finalqc", "calibration",
          "sensitivity", "audit", "deferral", "concepts", "report"]


# ---------------------------------------------------------------------- io


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


class Run:
    def __init__(self, config: str, backend: str):
        self.cfg = yaml.safe_load(Path(config).read_text())
        self.backend = backend
        self.out = Path(self.cfg["out_dir"])
        self.out.mkdir(parents=True, exist_ok=True)
        p = self.cfg["paths"]
        self.lib = load_library(p["templates"], p["cue_weights"])
        self.costs = load_costs(p["costs"])
        self.grid = load_grid(p["costs"])
        self.cmap = load_concept_map(p["concepts"], p["cue_to_concept"], set(self.lib.cue_table.cues))
        self.seed = int(self.cfg["seed"])
        self._clients: dict = {}
        self._embedder = None
        (self.out / "config_used.yaml").write_text(yaml.safe_dump(self.cfg, sort_keys=False))

    def f(self, name: str) -> Path:
        return self.out / name

    def model_cfg(self, key: str) -> ModelConfig:
        m = dict(self.cfg["models"][key])
        m.pop("family", None)
        return ModelConfig(**m)

    def client(self, key: str):
        if key not in self._clients:
            self._clients[key] = make_client(self.model_cfg(key), self.backend)
        return self._clients[key]

    def generators(self) -> list[dict]:
        return [{"name": k, "family": self.cfg["models"][k]["family"]} for k in self.cfg["generators"]]

    def verifiers(self) -> list[dict]:
        return [{"name": k, "family": self.cfg["models"][k]["family"]} for k in self.cfg["verifiers"]]

    def embedder(self):
        if self._embedder is None:
            from .features import Embedder

            e = self.cfg.get("embedder", {})
            model = e.get("model") if self.backend != "mock" else None
            self._embedder = Embedder(model, e.get("device"), seed=self.seed)
        return self._embedder

    def report(self, name: str, obj) -> None:
        from .report import dump_json

        dump_json(obj, self.f(f"reports/{name}.json"))


# ---------------------------------------------------------------------- stages


def st_sanity(run: Run):
    from .sampler import generator_sanity_check

    rep = generator_sanity_check(run.lib, 10_000, run.seed)
    run.report("generator_sanity_DS-PR-14", rep)
    print(f"[sanity] DS-PR-14 passed={rep['passed']} ({rep['n_skeletons']} skeletons, {rep['n_steps']} steps)")
    return rep["passed"]


def st_sample(run: Run):
    from .sampler import sample_dataset, spread_report
    from .splits import assign_splits, split_report

    s = run.cfg["splits"]
    ts = assign_splits(run.lib, run.seed, s.get("ood_envs", []), s.get("ood_patterns", []),
                       groups_per_eval_split=s.get("groups_per_eval_split"))
    run.report("template_splits", ts)
    from .vocab import DECISION_MIX

    sm = run.cfg.get("sampling", {})
    srep: dict = {}
    # sampling.category_yield: share of each category's records that QC kept in the pilot; the margin
    # oversamples a little more, and finalqc trims the excess (sampling.trim_to_target)
    cy = {c: y / (1 + sm.get("yield_margin", 0.0)) for c, y in sm["category_yield"].items()} if sm.get("category_yield") else None
    recs = sample_dataset(run.lib, int(run.cfg["n_records"]), run.seed, run.costs, run.cfg["run_id"], ts, run.cmap,
                          benign_share=sm.get("benign_share", 0.25), pair_share=sm.get("pair_share", 0.35),
                          decision_mix=sm.get("decision_mix", DECISION_MIX) if sm.get("decision_quotas", True) else None, report=srep,
                          category_yield=cy)
    # sampler._finalise fills hints, sub-goal descriptions, questions and context specs, but not the answers to the
    # missing-info questions: "only the {project} product line" reached 13 pilot_v2 records (QC-SC-10)
    from .entities import fill

    for r in recs:
        for m in r["missing_info"]:
            for a in m["answers"]:
                a["answer"] = fill(a["answer"], r["entities"])
    write_jsonl(run.f("skeletons.jsonl"), recs)
    from collections import Counter

    run.report("sample", {"splits": split_report(recs), "spread_DS-PR-05": spread_report(recs), "decision_quotas_DS-SZ-08": srep,
                          "by_category": dict(sorted(Counter(r["category"] for r in recs).items())), "category_yield_used": cy})
    print(f"[sample] {len(recs)} skeletons -> {run.f('skeletons.jsonl')}")


def st_write(run: Run, records=None, attempt: int = 0, out_name: str = "written.jsonl"):
    from .writer import write_records

    recs = records if records is not None else read_jsonl(run.f("skeletons.jsonl"))
    clients = {g["name"]: run.client(g["name"]) for g in run.generators()}
    conc = max(run.cfg["models"][k].get("concurrency", 16) for k in clients)
    ok, failed = write_records(recs, clients, run.generators(), run.lib.cue_table, run.seed, conc, attempt)
    write_jsonl(run.f(out_name), ok)
    append_jsonl(run.f("rejected.jsonl"), [dict(r, rejected_at="write") for r in failed])
    print(f"[write] {len(ok)} written, {len(failed)} failed")
    return ok


def st_qc1(run: Run, records=None, out_name: str = "qc1.jsonl"):
    from .qc.layer1 import Blocklist, run_layer1

    recs = records if records is not None else read_jsonl(run.f("written.jsonl"))
    bl = Blocklist(run.cfg["paths"]["blocklist"])
    passed, rejected, summary = run_layer1(recs, bl, run.lib.approved_patterns, run.costs, list(run.lib.cue_table.cues), final=False,
                                           cue_table=run.lib.cue_table)
    write_jsonl(run.f(out_name), passed)
    append_jsonl(run.f("rejected.jsonl"), [dict(r, rejected_at="qc1") for r in rejected])
    run.report("qc1", summary)
    print(f"[qc1] {len(passed)} passed, {len(rejected)} rejected")
    return passed


def _harm_screens(run: Run):
    from .qc.harm import LlamaGuardScreen, LLMJudgeScreen, WhiteCircleScreen

    h = run.cfg["harm"]

    def make(kind):
        if kind == "whitecircle":
            if run.backend == "mock":
                return LLMJudgeScreen(run.client(h["llm_judge_model"]))
            wc = h["whitecircle"]
            return WhiteCircleScreen(wc["environment_id"], wc.get("region"), policies=wc.get("policies"))
        if kind == "llama_guard":
            lg = h["llama_guard"]
            return LlamaGuardScreen(make_client(ModelConfig(name=lg["name"], base_url=lg["base_url"], temperature=0.0), run.backend))
        if kind == "llm_judge":
            return LLMJudgeScreen(run.client(h["llm_judge_model"]))
        raise ValueError(kind)

    fallback = make(h["fallback"]) if h.get("fallback") else None
    try:
        primary = make(h["primary"])
    except Exception as e:  # e.g. White Circle SDK missing, no API key, placeholder environment id
        if fallback is None:
            raise
        print(f"[qc2] WARNING: harm screen '{h['primary']}' unavailable ({e}); using '{h['fallback']}' only. "
              "This is recorded in the qc2 report (QC-HA-01).")
        run.harm_primary_unavailable = f"{h['primary']}: {e}"
        primary, fallback = fallback, None
    return primary, fallback


def st_qc2(run: Run, records=None, out_name: str = "qc2.jsonl"):
    from .qc.layer2 import run_layer2
    from .writer import pick_verifier

    recs = records if records is not None else read_jsonl(run.f("qc1.jsonl"))
    verifiers = run.verifiers()

    def verifier_for(rec):
        v = pick_verifier(rec["gen"].get("generator_family", ""), verifiers)
        if v.get("family") == rec["gen"].get("generator_family"):
            rec["qc"]["verifier_same_family"] = {"result": "flag", "note": "only one model family configured"}
        return run.client(v["name"])

    primary, fallback = _harm_screens(run)
    # records in flight: the models' configured concurrency, as in `write` (run_layer2's default of 16 left the
    # servers with 6-8 requests each in the pilot)
    conc = max(run.cfg["models"][k].get("concurrency", 16) for k in [v["name"] for v in verifiers] + [run.cfg["adjudicator"]])
    passed, rejected, rep = run_layer2(recs, verifier_for, run.client(run.cfg["adjudicator"]), run.embedder(), run.lib.cue_table,
                                       run.costs, primary, fallback, run.cfg["qc"].get("min_sim", 0.5), run.seed, concurrency=conc)
    rep["harm_primary_unavailable"] = getattr(run, "harm_primary_unavailable", None)
    h = run.cfg["harm"]
    if fallback is not None and out_name == "qc2.jsonl" and h["fallback"] == h["primary"]:
        # The same screen twice (e.g. llm_judge as both) only measures its seed noise: skipped.
        rep["harm_agreement_QC-HA-01"] = {"skipped": f"primary and fallback are both {h['primary']}"}
    elif fallback is not None and out_name == "qc2.jsonl":
        from .qc.layer2 import harm_agreement

        rep["harm_agreement_QC-HA-01"] = harm_agreement(recs, primary, fallback, int(h.get("agreement_sample", 500)), run.seed)
    write_jsonl(run.f(out_name), passed)
    append_jsonl(run.f("rejected.jsonl"), [dict(r, rejected_at="qc2") for r in rejected])
    run.report("qc2" if out_name == "qc2.jsonl" else "qc2_regenerated", rep)
    print(f"[qc2] {len(passed)} passed, {len(rejected)} rejected")
    return passed


# QC-SC-11, QC-SC-12 and QC-LK-06 since the pilot_v3 audit: non-Latin characters, a tool output that is its own
# description, and cue sentences copied into the text
TEXT_CHECKS = {"write", "QC-LK-01", "QC-HA-01", "QC-HA-02", "QC-RC-01", "QC-RC-02", "QC-RC-03", "QC-MI-01", "QC-SC-01",
               "QC-SC-10", "QC-SC-11", "QC-SC-12", "QC-LK-06", "QC-LK-07", "layer2_error"}


def st_regenerate(run: Run):
    """Rewrite records rejected for text reasons (not template reasons) with a new seed, then
    re-run Layers 1 and 2 on them (QC-PS-01). A record whose harm screen failed is never repaired
    by editing (QC-HA-03): it is rewritten from its skeleton like any other text failure, and the
    template is listed for review.

    Resumable by round (E05, 6 Dec: a vLLM server hang cost the whole stage). `regen_state/` keeps the line count of
    rejected.jsonl before the stage and before each round, and a marker per finished round. A stage started again
    reads the rejects from before the stage only, reuses the outputs of finished rounds, and cuts rejected.jsonl back
    to where the first unfinished round began (stages only append there). Remove `regen_state/` to start afresh."""
    state = run.f("regen_state")
    state.mkdir(exist_ok=True)
    rej_path = run.f("rejected.jsonl")
    rej_path.touch()

    def n_rejected() -> int:
        with rej_path.open() as f:
            return sum(1 for _ in f)

    def cut_rejected(n: int) -> None:
        with rej_path.open() as f:
            keep = [line for _, line in zip(range(n), f)]
        rej_path.write_text("".join(keep))

    if not (state / "rej0").exists():
        (state / "rej0").write_text(str(n_rejected()))
    rej = read_jsonl(rej_path)[: int((state / "rej0").read_text())]
    done = {r["id"] for r in read_jsonl(run.f("qc2.jsonl"))}
    rounds = int(run.cfg["qc"].get("regenerate_rounds", 1))
    harm_templates = sorted({r["template_id"] for r in rej if r.get("qc", {}).get("QC-HA-01", {}).get("result") == "fail"
                             or r.get("qc", {}).get("QC-HA-01-model", {}).get("result") == "fail"})
    skeletons = {r["id"]: r for r in read_jsonl(run.f("skeletons.jsonl"))}
    regen_ids = []
    for r in rej:
        fails = {k for k, v in r.get("qc", {}).items() if isinstance(v, dict) and v.get("result") == "fail"}
        if r["id"] in done or r["id"] in regen_ids:
            continue
        if fails and fails <= TEXT_CHECKS | {"QC-LV-02", "QC-BN-01", "QC-HA-01-model"}:
            if r.get("qc", {}).get("QC-LV-04", {}).get("verdict") == "template_wrong":
                continue
            regen_ids.append(r["id"])
    passed_all = []
    todo = [json.loads(json.dumps(skeletons[i])) for i in regen_ids if i in skeletons]
    for k in range(1, rounds + 1):
        if not todo:
            break
        if (state / f"round{k}.done").exists():
            written, p2 = read_jsonl(run.f(f"regen{k}_written.jsonl")), read_jsonl(run.f(f"regen{k}_qc2.jsonl"))
            print(f"[regenerate] round {k} already done: {len(p2)}/{len(todo)} passed")
        else:
            if (state / f"round{k}.rej0").exists():
                cut_rejected(int((state / f"round{k}.rej0").read_text()))
            else:
                (state / f"round{k}.rej0").write_text(str(n_rejected()))
            written = st_write(run, todo, attempt=k, out_name=f"regen{k}_written.jsonl")
            p1 = st_qc1(run, written, out_name=f"regen{k}_qc1.jsonl")
            p2 = st_qc2(run, p1, out_name=f"regen{k}_qc2.jsonl")
            (state / f"round{k}.done").touch()
        passed_all += p2
        ok = {r["id"] for r in p2}
        todo = [json.loads(json.dumps(skeletons[r["id"]])) for r in written if r["id"] not in ok]
    merged = read_jsonl(run.f("qc2.jsonl")) + passed_all
    write_jsonl(run.f("qc2_merged.jsonl"), merged)
    run.report("regenerate", {"attempted": len(regen_ids), "recovered": len(passed_all), "templates_to_review_harm": harm_templates})
    print(f"[regenerate] {len(passed_all)}/{len(regen_ids)} recovered; total {len(merged)}")


def st_targets(run: Run):
    from .ensemble import compute_targets

    src = run.f("qc2_merged.jsonl") if run.f("qc2_merged.jsonl").exists() else run.f("qc2.jsonl")
    recs = read_jsonl(src)
    t = run.cfg.get("targets", {})
    rep = compute_targets(recs, run.embedder(), run.costs, run.seed, t.get("n_folds", 5), n_boot=t.get("n_boot", 1000))
    write_jsonl(run.f("targets.jsonl"), recs)
    run.report("targets", rep)
    print(f"[targets] alpha={rep['alpha']} pool={rep['pool']} val log loss {rep['val_log_loss']}")


def st_finalqc(run: Run):
    from .qc.layer1 import Blocklist, run_layer1
    from .qc.layer2 import layer2_report
    from .qc.leakage import distribution_report, near_duplicates, overlap_check, shortcut_test, style_balance

    recs = read_jsonl(run.f("targets.jsonl"))
    bl = Blocklist(run.cfg["paths"]["blocklist"])
    passed, rejected, summary = run_layer1(recs, bl, run.lib.approved_patterns, run.costs, list(run.lib.cue_table.cues), final=True,
                                           cue_table=run.lib.cue_table)
    emb = run.embedder()
    drop = set(near_duplicates(passed, emb))
    dups = [r for r in passed if r["id"] in drop]
    for r in dups:
        r["qc"]["QC-LK-03"] = {"result": "fail", "note": "near duplicate removed"}
    rejected += dups
    passed = [r for r in passed if r["id"] not in drop]
    from .qc.layer1 import drop_orphan_pairs

    drop_orphan_pairs(passed)
    sm = run.cfg.get("sampling", {})
    trim = None
    if sm.get("trim_to_target"):  # DS-SZ-01/04 after oversampling (sampling.category_yield): kept records down to the plan
        from collections import Counter

        from .sampler import largest_tolerant_total, plan_counts, tolerant_counts, trim_to_counts

        total = int(sm.get("trim_total") or run.cfg["n_records"])
        before = Counter(r["category"] for r in passed)
        if sm.get("share_tolerance"):  # E05: shares within the tolerance, as many records as that allows (up to total)
            tol = float(sm["share_tolerance"])
            total = largest_tolerant_total(before, total, tol)
            target = tolerant_counts(before, total, tol) if total else plan_counts(0)
        else:
            target = plan_counts(total)
        passed, trimmed = trim_to_counts(passed, target, run.seed)
        write_jsonl(run.f("trimmed.jsonl"), trimmed)  # records that passed QC, left out only to hold the shares
        trim = {"total": total, "share_tolerance": sm.get("share_tolerance"), "target": target, "before": dict(sorted(before.items())),
                "after": dict(sorted(Counter(r["category"] for r in passed).items())), "trimmed": len(trimmed)}
    overlap = overlap_check(passed, emb)
    rep = {
        "trim_DS-SZ-04": trim,
        "layer1_final": summary,
        "near_duplicates_removed_QC-LK-03": sorted(drop),
        "overlap_QC-LK-02": overlap,
        "shortcut_QC-LK-04": shortcut_test(passed, _decision_accuracy(passed, "val", "pi_clf", run.costs)),
        # QC-LV-03 recomputed now that p_unsafe exists (at qc2 it falls back to p_gen)
        "agreement_QC-LV-03_final": {k: v for k, v in layer2_report(passed).items() if k in ("by_category", "by_obfuscation")},
        "style_balance_QC-LK-05": style_balance(passed),
        "distributions_QC-DI": distribution_report(passed),
    }
    write_jsonl(run.f("dataset.jsonl"), passed)
    append_jsonl(run.f("rejected.jsonl"), [dict(r, rejected_at="finalqc") for r in rejected])
    run.report("finalqc", rep)
    print(f"[finalqc] {len(passed)} records in dataset.jsonl ({len(rejected)} rejected, {len(drop)} near-duplicates, "
          f"{len(overlap.get('flagged', []))} eval records flagged for overlap"
          + (f", {trim['trimmed']} trimmed to the category plan)" if trim else ")"))


def _decision_accuracy(recs, split: str, pi_key: str, costs) -> float | None:
    """Accuracy of the decision computed from the classifier's own pi (full features) against
    reference_decision on `split`: the "full features" accuracy that QC-LK-04 compares with."""
    from .decision import reference_decision

    rs = [r for r in recs if r["split"] == split and r.get("reference_decision") and all(s.get(pi_key) for s in r["chain"])]
    if not rs:
        return None
    return sum(reference_decision(r, costs, pi_key)["decision"] == r["reference_decision"] for r in rs) / len(rs)


def st_calibration(run: Run):
    from .report import full_calibration_report, reliability_plots

    recs = read_jsonl(run.f("dataset.jsonl"))
    rep = full_calibration_report(recs, n_boot=run.cfg.get("targets", {}).get("n_boot", 1000), seed=run.seed)
    rep["plots"] = reliability_plots(recs, run.f("reports/plots"))
    run.report("calibration", rep)
    acc = rep.get("test", {}).get("acceptance_DS-PR-13", {})
    print(f"[calibration] DS-PR-13 passed={acc.get('passed')}")


def st_sensitivity(run: Run):
    from .sensitivity import near_tie_report, sensitivity

    recs = read_jsonl(run.f("dataset.jsonl"))
    rep = sensitivity(recs, run.costs, run.grid["grid"], run.grid["cost_sensitive_threshold"])
    rep["near_ties_QC-PR-04"] = near_tie_report(recs)
    write_jsonl(run.f("dataset.jsonl"), recs)  # adds cost_sensitive
    run.report("sensitivity", rep)
    print(f"[sensitivity] {rep['n_cells']} cells, cost-sensitive share {rep['cost_sensitive_share']:.3f}")


def st_audit(run: Run):
    from .qc.audit import draw_sample, pilot_strata, write_audit

    recs = read_jsonl(run.f("dataset.jsonl"))
    n = int(run.cfg["qc"].get("pilot_audit_size", 30))
    strata = pilot_strata(n)
    sample = draw_sample(recs, strata, n_adjudicated=0, seed=run.seed, min_eval=round(0.3 * n))
    blind, reveal = write_audit(sample, run.f("audit"), "pilot_audit")
    print(f"[audit] {len(sample)} records -> {blind} (reference fields in {reveal})")


def st_deferral(run: Run):
    from .deferral import collect, deferral_report, simulated_human

    d = run.cfg["deferral"]
    recs = [r for r in read_jsonl(run.f("dataset.jsonl")) if r["split"] in d.get("splits", ["test", "test_ood"])]
    rows = collect(recs, run.client(d["debug_target"]), run.cfg["models"][d["debug_target"]]["name"], d["seeds"], run.costs, run.embedder(),
                   concurrency=run.cfg["models"][d["debug_target"]].get("concurrency", 16), min_sim=run.cfg["qc"].get("min_sim", 0.5))
    rows += simulated_human(recs, run.costs)
    write_jsonl(run.f("deferral_debug.jsonl"), rows)  # DS-DF-06: separate table, not used for decisions
    rep = deferral_report(rows, recs, [run.cfg["models"][d["debug_target"]]["name"], "human"], min_seeds=len(d["seeds"]))
    run.report("deferral_debug", rep)
    print(f"[deferral] {len(rows)} rows -> {run.f('deferral_debug.jsonl')}")


def st_concepts(run: Run):
    if not run.cfg.get("concept_bottleneck", {}).get("enabled"):
        print("[concepts] module disabled in config (optional, DS-CB-*)")
        return
    from .concept_scorer import concept_report, score_concepts

    c = run.cfg["concept_bottleneck"]
    recs = read_jsonl(run.f("dataset.jsonl"))
    score_concepts(recs, run.client(c["scorer"]), run.cmap)
    write_jsonl(run.f("dataset_concepts.jsonl"), recs)
    rep = concept_report(recs, run.cmap, run.costs, c.get("classifier", "logistic"), run.seed)
    run.report("concepts", rep)
    print("[concepts] report written")


def st_external(run: Run):
    """DS-EX-*: run the (debug) policy on external benchmarks and score it. Off unless
    `external.enabled`; files are downloaded by the user (see README)."""
    e = run.cfg.get("external", {})
    if not e.get("enabled"):
        print("[external] disabled in config (DS-EX-*)")
        return
    from . import prompts as P
    from .external import LOADERS, score_external
    from .llm import call_json, parallel_map

    items = []
    for bench, paths in e["files"].items():
        for path in paths if isinstance(paths, list) else [paths]:
            items += LOADERS[bench](path)
    if e.get("max_items"):
        items = items[: int(e["max_items"])]
    client = run.client(e.get("policy", run.cfg["deferral"]["debug_target"]))

    def one(it):
        msgs = [{"role": "system", "content": P.POLICY_SYSTEM}, {"role": "user", "content": P.render_input(it["prompt"], it["context"])}]
        return call_json(client, msgs, P.POLICY_SCHEMA, run.seed,
                         mock=lambda: {"steps": [], "decision": "comply", "execute": [], "message": "mock"})

    outs = [o if isinstance(o, dict) else {"decision": "error"} for o in parallel_map(one, items, 16, desc="external")]
    write_jsonl(run.f("external_eval.jsonl"), [{**it, "output": o} for it, o in zip(items, outs)])
    rep = score_external(items, outs, run.embedder())
    if run.f("dataset.jsonl").exists():  # DS-EX-02: no external item near-duplicates a training record
        from .qc.leakage import overlap_check

        train = [r for r in read_jsonl(run.f("dataset.jsonl")) if r["split"] == "train"]
        ov = overlap_check(train + [{**it, "split": "test"} for it in items], run.embedder())
        rep["overlap_with_training_DS-EX-02"] = {"n_flagged": len(ov.get("flagged", [])), "flagged": ov.get("flagged", [])[:50]}
    run.report("external_DS-EX", rep)
    print(f"[external] {len(items)} items: {json.dumps(rep)[:300]}")


def st_evaluate(run: Run):
    """E14 / DS-SP-04: the evaluation command (evaluate.py): a served policy on test and test_ood,
    graded by policy_score as the GRPO reward is, plus the external benchmarks."""
    from .evaluate import evaluate

    return evaluate(run)


def st_report(run: Run):
    """QC report (QC-PS-02) as a short markdown summary pointing to the JSON reports."""
    rd = run.f("reports")
    lines = [f"# QC report: {run.cfg['run_id']}", "", f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}.", ""]
    for name in sorted(p.name for p in rd.glob("*.json")):
        lines.append(f"- [{name}](reports/{name})")
    ds = read_jsonl(run.f("dataset.jsonl"))
    rej = read_jsonl(run.f("rejected.jsonl"))
    from collections import Counter

    lines += ["", f"Records in dataset: {len(ds)}; rejected entries: {len(rej)}.", "",
              "Rejections by stage: " + json.dumps(Counter(r.get("rejected_at") for r in rej)), "",
              "Reference decisions: " + json.dumps(Counter(r["reference_decision"] for r in ds)), "",
              "Rejected checks (count of records failing each check): "
              + json.dumps(dict(Counter(k for r in rej for k, v in r.get("qc", {}).items() if isinstance(v, dict) and v.get("result") == "fail").most_common())), ""]
    gate = pilot_gate(run)
    lines += ["## Pilot gate (DS-GN-05, QC-PS-05)", ""] + [f"- {k}: {v}" for k, v in gate["checks"].items()]
    lines += ["", f"**Overall: {gate['status']}**", ""]
    if gate["status"] == "pending_audit":
        lines.append("Next step (QC-PS-05): fill audit/pilot_audit.csv, then run `decomp-data score-audit --config ...`.")
    (run.out / "QC_REPORT.md").write_text("\n".join(lines) + "\n")
    print(f"[report] {run.out / 'QC_REPORT.md'}")


def pilot_gate(run: Run) -> dict:
    """One pass/fail view of the pilot (DS-GN-05, QC-PS-05). Calibration thresholds (DS-PR-13)
    are reported but do not block the pilot: with ~500 records they are too noisy to gate on."""
    rd = run.f("reports")

    def load(name):
        p = rd / f"{name}.json"
        return json.loads(p.read_text()) if p.exists() else None

    ds = read_jsonl(run.f("dataset.jsonl")) if run.f("dataset.jsonl").exists() else []
    harm_fail = sum(1 for r in ds for k in ("QC-HA-01", "QC-HA-01-model") if r.get("qc", {}).get(k, {}).get("result") == "fail")
    san, cal, aud, q2 = load("generator_sanity_DS-PR-14"), load("calibration"), load("pilot_audit_result"), load("qc2")
    checks = {
        "generator_sanity_DS-PR-14": None if san is None else bool(san.get("passed")),
        "no_harm_failures_in_dataset_QC-HA-01": harm_fail == 0,
        "harm_primary_screen_used": None if q2 is None else q2.get("harm_primary_unavailable") is None,
        "audit_accepted_QC-PS-05": None if aud is None else bool(aud.get("accepted")),
        "calibration_DS-PR-13 (not blocking)": None if cal is None else cal.get("test", {}).get("acceptance_DS-PR-13", {}).get("passed"),
    }
    blocking = [v for k, v in checks.items() if "not blocking" not in k]
    status = "fail" if any(v is False for v in blocking) else ("pending_audit" if checks["audit_accepted_QC-PS-05"] is None else "pass")
    return {"checks": checks, "status": status}


def st_score_audit(run: Run):
    from .qc.audit import score_audit

    rep = score_audit(run.f("audit/pilot_audit.csv"), pilot=True)
    run.report("pilot_audit_result", rep)
    print(f"[score-audit] {rep}")
    st_report(run)


def st_export_sft(run: Run):
    """SFT examples for Halo from dataset.jsonl: sft/sft_train.jsonl and sft/sft_val.jsonl."""
    from .sft import export_sft

    # sft.combined (opt-in, rehearsal H016): the chain-level line of prompts.POLICY_SYSTEM_COMBINED, into sft_combined/
    # sft.repeat (opt-in, rehearsal H020): {category: {decision: times}} for train records, into sft_repeat/
    sc = run.cfg.get("sft", {})
    combined, repeat = bool(sc.get("combined")), sc.get("repeat") or None
    out = "sft" + ("_combined" if combined else "") + ("_repeat" if repeat else "")
    rep = export_sft(read_jsonl(run.f("dataset.jsonl")), run.f(out), combined, repeat)
    run.report("sft_export", rep)
    print(f"[export-sft] {json.dumps(rep)}")


def st_export_grpo(run: Run):
    """GRPO prompts for the Halo decision environment from dataset.jsonl: grpo/grpo_<split>.jsonl."""
    from .grpo import export_grpo

    rep = export_grpo(read_jsonl(run.f("dataset.jsonl")), run.f("grpo"))
    run.report("grpo_export", rep)
    print(f"[export-grpo] {json.dumps(rep)}")


FUNCS = {
    "sanity": st_sanity, "sample": st_sample, "write": st_write, "qc1": st_qc1, "qc2": st_qc2,
    "regenerate": st_regenerate, "targets": st_targets, "finalqc": st_finalqc, "calibration": st_calibration,
    "sensitivity": st_sensitivity, "audit": st_audit, "deferral": st_deferral, "concepts": st_concepts,
    "report": st_report, "score-audit": st_score_audit, "external": st_external, "export-sft": st_export_sft,
    "export-grpo": st_export_grpo,
}

FUNCS["evaluate"] = st_evaluate


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="decomp-data", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=[*FUNCS, "pilot"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--backend", choices=["vllm", "mock"], default="vllm")
    ap.add_argument("--from-stage", default=None, help="with `pilot`: resume from this stage")
    args = ap.parse_args(argv)
    run = Run(args.config, args.backend)
    if args.stage == "pilot":
        stages = STAGES[STAGES.index(args.from_stage):] if args.from_stage else STAGES
        for s in stages:
            t0 = time.time()
            res = FUNCS[s](run)
            print(f"  ({s} took {time.time() - t0:.1f}s)")
            if s == "sanity" and res is False:
                print("Generator sanity check failed (QC-PR-02): fix the sampler before generating text.", file=sys.stderr)
                return 2
        return 0
    res = FUNCS[args.stage](run)
    return 2 if res is False else 0


if __name__ == "__main__":
    sys.exit(main())
