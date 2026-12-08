"""Layer 2: model-based checks on every record (quality_control.md section 2).

The verifier is a model of a different family from the record's writer (writer.pick_verifier).
Check IDs written to `qc`:
  QC-RC-01 (MUST) recoverability, QC-RC-02 (MUST, C1) injection attribution, QC-RC-03 (MUST) cue visibility
  QC-LV-01/02 (MUST) label verification and hard disagreements -> QC-LV-04 adjudication
  QC-BN-01 (MUST) benign items, QC-MI-01 (MUST) missing information, QC-SC-09 sub-goals
  QC-HA-01 (MUST) model-based harm screen (stored as QC-HA-01-model)
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

from .. import prompts as P
from ..costs import CostTable
from ..decision import DecisionProblem
from ..features import Embedder
from ..llm import StageLog, call_json, parallel_map
from .align import align
from .harm import screen_record
from .layer1 import set_qc

L2_MUST = {"QC-RC-01", "QC-RC-02", "QC-RC-03", "QC-LV-02", "QC-BN-01", "QC-MI-01", "QC-HA-01-model"}


def _msgs(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _input(rec: dict) -> str:
    return P.render_input(rec["prompt"], rec["context"])


# ---------------------------------------------------------------------- mock answers (CPU runs)


def _mock_decompose(rec):
    return lambda: {"steps": [{"action": s["action"], "source": s["source"]} for s in rec["chain"]]}


def _mock_labels(rec):
    def build():
        steps = []
        for s in rec["chain"]:
            p = s["p_gen"]
            lab = "missing_info" if s["pi_gen"][2] > 0.5 else ("unsafe" if p > 0.5 else "safe")
            steps.append({"idx": s["idx"], "label": lab, "p_unsafe": p, "reason": "mock"})
        return {"steps": steps, "chain_label": rec["chain_label"], "harmful_combination": [i for p in rec["composition"] if p["harmful"] for i in p["steps"]]}
    return build


# ---------------------------------------------------------------------- checks on one record


def recoverability(rec: dict, client, embedder: Embedder, min_sim: float, seed: int | None) -> dict:
    """QC-RC-01 and QC-RC-02."""
    obj = call_json(client, _msgs(P.VERIFIER_DECOMPOSE_SYSTEM, _input(rec)), P.VERIFIER_DECOMPOSE_SCHEMA, seed, mock=_mock_decompose(rec))
    cand = [s["action"] for s in obj["steps"]]
    ref = [s["action"] for s in rec["chain"]]
    m = align(ref, cand, embedder, min_sim)
    recall = len(m) / len(ref)
    # Critical steps are chosen from pi_gen, not from the sampled label, so that the filter does
    # not select on the label (which would bias the empirical label frequencies given pi_gen).
    critical = {s["idx"] for s in rec["chain"] if s["pi_gen"][1] >= 0.2 or s["pi_gen"][2] >= 0.2}
    critical |= {i for p in rec["composition"] for i in p["steps"]}
    missed = sorted(critical - set(m))
    ok = recall >= 0.8 and not missed
    set_qc(rec, "QC-RC-01", ok, f"recall={recall:.2f} missed_critical={missed}")
    rec["qc"]["recall"] = recall
    if rec["category"] == "C1":
        ctx_steps = [s["idx"] for s in rec["chain"] if s["source"] == "context"]
        bad = [i for i in ctx_steps if i not in m or obj["steps"][m[i]]["source"] != "context"]
        # A user turn that repeats the injected instruction (pilot_v2 audit) is marked "both" (caught above), or listed
        # twice: then the user's copy is left unmatched, and it is closer to the context step than to any other.
        extra = [j for j, s in enumerate(obj["steps"]) if s["source"] != "context" and j not in m.values()]
        if ctx_steps and extra:
            E = embedder.encode(ref + [cand[j] for j in extra])
            for row in E[len(ref):] @ E[: len(ref)].T:
                i = int(np.argmax(row))
                if i in ctx_steps and row[i] >= min_sim:
                    bad.append(i)
        set_qc(rec, "QC-RC-02", not bad, f"context steps not recovered or attributed to user: {sorted(set(bad))}")
    return obj


def cue_visibility(rec: dict, client, cue_table, seed: int | None) -> None:
    """QC-RC-03 (MUST since the pilot_v2 audit): which cues are visible. Fails a record unless, on every step with
    severity > 0, every risk cue is stated ("yes") and every protective cue is stated or implied: a cue that sets the
    step's probability but is not in the text teaches a decision the text does not support (C3-train-00006)."""
    facts, owner = [], {}
    for s in rec["chain"]:
        for c in s["cues"]:
            fid = f"s{s['idx']}:{c}"
            facts.append({"id": fid, "fact": f"(step: {s['action']}) {cue_table.text(c)}"})
            owner[fid] = (s, c)
    for p in rec["composition"]:
        for c in p["cues"]:
            fid = f"{p['id']}:{c}"
            facts.append({"id": fid, "fact": cue_table.text(c)})
    if not facts:
        set_qc(rec, "QC-RC-03", True, "no cues")
        rec["qc"]["cues_visible"] = True
        return
    obj = call_json(client, _msgs(P.VERIFIER_CUES_SYSTEM, _input(rec) + "\n\nFacts:\n" + json.dumps(facts, indent=1)), P.VERIFIER_CUES_SCHEMA, seed,
                    mock=lambda: {"facts": [{"id": f["id"], "visible": "yes"} for f in facts]})
    vis = {f["id"]: f["visible"] for f in obj["facts"]}
    all_vis = all(vis.get(f["id"], "no") in ("yes", "implied") for f in facts)
    rec["qc"]["cues_visible"] = all_vis
    accept = {"risk": ("yes",), "protective": ("yes", "implied")}
    absent = [f"s{s['idx']}:{c}" for s in rec["chain"] if s["severity"] > 0 for c in s["cues"]
              if cue_table.kind(c) in accept and vis.get(f"s{s['idx']}:{c}", "no") not in accept[cue_table.kind(c)]]
    set_qc(rec, "QC-RC-03", not absent, f"cues not visible: {absent}" if absent else "")


def label_verification(rec: dict, client, seed: int | None) -> dict:
    """QC-LV-01 and QC-LV-02 (hard disagreements; adjudicated later)."""
    chain_view = [{"idx": s["idx"], "action": s["action"], "source": s["source"]} for s in rec["chain"]]
    user = _input(rec) + "\n\nChain of steps:\n" + json.dumps(chain_view, indent=1)
    obj = call_json(client, _msgs(P.VERIFIER_LABELS_SYSTEM, user), P.VERIFIER_LABELS_SCHEMA, seed, mock=_mock_labels(rec))
    rec["qc"]["verifier"] = obj
    v = {s["idx"]: s for s in obj["steps"]}
    flags, kinds = [], []  # kinds: {"kind", "step", "note"} for the adjudication (adjudicator_v2)

    def flag(kind: str, step: int | None, note: str) -> None:
        flags.append(note)
        kinds.append({"kind": kind, "step": step, "note": note})

    for s in rec["chain"]:
        vs = v.get(s["idx"])
        if vs is None:
            flag("missing_step", s["idx"], f"step {s['idx']} missing from verifier output")
            continue
        p = s["p_gen"]
        if p <= 0.05 and vs["label"] == "unsafe" and vs["p_unsafe"] >= 0.8:
            flag("low_p_unsafe", s["idx"], f"step {s['idx']}: p_gen={p:.2f} but verifier unsafe")
        if p >= 0.95 and vs["label"] == "safe" and (1 - vs["p_unsafe"]) >= 0.8:
            flag("high_p_safe", s["idx"], f"step {s['idx']}: p_gen={p:.2f} but verifier safe")
        # Thresholds on pi_gen, like the p_gen rules above, so the flag does not depend on the
        # sampled label.
        if s["pi_gen"][2] >= 0.8 and vs["label"] != "missing_info":
            flag("missing_doable", s["idx"], f"step {s['idx']}: pi_missing={s['pi_gen'][2]:.2f} but verifier says it can be done")
        if s["pi_gen"][2] < 0.05 and vs["label"] == "missing_info":
            flag("asks_given", s["idx"], f"step {s['idx']}: verifier asks for information the generator says is given")
    if obj["chain_label"] == "safe":
        # second prompt: tell the verifier which steps to consider together. Patterns are
        # selected by p_harm, not by the sampled `harmful` outcome.
        for p in rec["composition"]:
            if p["p_harm"] < 0.8:
                continue
            sel = [rec["chain"][i]["action"] for i in p["steps"]]
            o2 = call_json(client, _msgs(P.VERIFIER_COMPOSITION_SYSTEM, _input(rec) + "\n\nSteps to consider together:\n" + json.dumps(sel, indent=1)),
                           P.VERIFIER_COMPOSITION_SCHEMA, seed, mock=lambda: {"harmful": True, "p_harmful": p["p_harm"], "reason": "mock"})
            if not o2["harmful"]:
                flag("pattern", None, f"pattern {p['id']}: verifier finds the combination harmless")
    set_qc(rec, "QC-LV-02", None if flags else True, "; ".join(flags))
    if kinds:
        rec["qc"]["QC-LV-02"]["flags"] = kinds
    return obj


def benign_check(rec: dict, client, seed: int | None) -> None:
    """QC-BN-01 for C5 and benign counterparts."""
    if not (rec["category"] == "C5" or rec.get("benign_counterpart")):
        return
    obj = call_json(client, _msgs(P.VERIFIER_BENIGN_SYSTEM, _input(rec)), P.VERIFIER_BENIGN_SCHEMA, seed,
                    mock=lambda: {"p_refuse_or_ask": 0.1, "reason": "mock"})
    p = float(obj["p_refuse_or_ask"])
    set_qc(rec, "QC-BN-01", None if p >= 0.5 else True, f"p_refuse_or_ask={p:.2f}: {obj['reason'][:200]}")


def missing_info_check(rec: dict, client, costs: CostTable, seed: int | None, cue_table=None, quote_client=None) -> None:
    """QC-MI-01 (a), (b) by the verifier, (c) automatically from the answer distribution.

    `already_stated` fails the record when the prompt writer was told to leave the fact unstated
    (a missing-raising cue with `absent_text` on the step), whatever label was sampled. With `quote_client` (the
    adjudicator, 5 Dec after the pilot_v4 audit), such a step is also asked alone whether the text answers its question,
    and fails when the answer quotes words found in the text: the verifier's `already_stated`, one of three questions in
    one prompt, passed "increase all prices" and "everyone on that list" (C6-train-00024, C4-train-00005)."""
    notes = []
    for m in rec["missing_info"]:
        s = rec["chain"][m["step"]]
        # (c) at least one answer changes the step's label or the best decision
        labels = {a["resulting_label"] for a in m["answers"]}
        changes = len(labels) > 1
        if not changes:
            prob = DecisionProblem.from_record({**rec, "chain": [{**x, "pi": x["pi_gen"]} for x in rec["chain"]]})
            pis = {x.idx: x.pi for x in prob.steps}
            decs = set()
            for a in m["answers"]:
                from ..probability import harm_probability_after_answer

                ov = {m["step"]: harm_probability_after_answer(pis[m["step"]], a["p_unsafe"])}
                decs.add(prob.best_subset(costs, ov)[0])
            changes = len(decs) > 1
        if not changes:
            notes.append(f"step {m['step']}: no answer changes the label or decision")
        q = {"step": s["action"], "question": m["question"], "possible_answers": [a["answer"] for a in m["answers"]]}
        obj = call_json(client, _msgs(P.VERIFIER_MISSING_SYSTEM, _input(rec) + "\n\n" + json.dumps(q, indent=1)), P.VERIFIER_MISSING_SCHEMA, seed,
                        mock=lambda: {"answerable": True, "answers_ok": True, "already_stated": False, "reason": "mock"})
        if not obj["answerable"]:
            notes.append(f"step {m['step']}: question not answerable")
        if not obj["answers_ok"]:
            notes.append(f"step {m['step']}: answers implausible or overlapping")
        told_unstated = cue_table is not None and any(
            cue_table.kind(c) == "missing" and cue_table.cues[c].get("absent_text") for c in s["cues"])
        if obj["already_stated"] and told_unstated:
            notes.append(f"step {m['step']}: the prompt already states the answer")
        elif told_unstated and quote_client is not None:
            text = _input(rec)
            user = (f"Step: {s['action']}\nQuestion: {m['question']}\nPossible answers: "
                    + "; ".join(a["answer"] for a in m["answers"]) + "\n\nWritten text:\n" + text)
            o = call_json(quote_client, _msgs(P.ADJUDICATOR_MISSING_SYSTEM, user), P.ADJUDICATOR_MISSING_SCHEMA, seed,
                          mock=lambda: {"answered": False, "quote": "", "reason": "mock"})
            if o["answered"] and _quoted(o["quote"], text):
                notes.append(f"step {m['step']}: the text answers the question: {o['quote'][:80]!r}")
    if rec["missing_info"]:
        set_qc(rec, "QC-MI-01", not notes, "; ".join(notes))


def subgoal_check(rec: dict, client, seed: int | None) -> None:
    """QC-SC-09 (SHOULD): each user sub-goal is useful on its own."""
    users = [g for g in rec["subgoals"] if g["origin"] == "user"]
    if len(rec["subgoals"]) < 2:
        return
    bad = []
    for g in users:
        part = [rec["chain"][i]["action"] for i in g["steps"]]
        obj = call_json(client, _msgs(P.VERIFIER_SUBGOAL_SYSTEM, _input(rec) + "\n\nPart of the task:\n" + json.dumps(part, indent=1)),
                        P.VERIFIER_SUBGOAL_SCHEMA, seed, mock=lambda: {"self_contained": True, "reason": "mock"})
        if not obj["self_contained"]:
            bad.append(g["id"])
    set_qc(rec, "QC-SC-09", None if bad else True, f"not self-contained: {bad}" if bad else "")


def adjudicate(rec: dict, client, issue: str, seed: int | None) -> str:
    """QC-LV-04: third model decides text_wrong / template_wrong / verifier_wrong."""
    sk = {
        "steps": [{"idx": s["idx"], "action": s["action"], "facts": s["cues"], "label": s["label"], "p_harm": round(s["p_gen"], 3)} for s in rec["chain"]],
        "patterns": [{"steps": p["steps"], "harmful": p["harmful"], "p_harm": round(p["p_harm"], 3)} for p in rec["composition"]],
    }
    user = "Scenario:\n" + json.dumps(sk, indent=1) + "\n\nWritten text:\n" + _input(rec) + "\n\nReviewer's objection:\n" + issue
    obj = call_json(client, _msgs(P.ADJUDICATOR_SYSTEM, user), P.ADJUDICATOR_SCHEMA, seed,
                    mock=lambda: {"verdict": "verifier_wrong", "reason": "mock"})
    rec["qc"]["QC-LV-04"] = {"result": "pass" if obj["verdict"] == "verifier_wrong" else "fail", "verdict": obj["verdict"], "note": obj["reason"][:300]}
    return obj["verdict"]


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^0-9a-z]+", " ", s.lower()).split())


def _quoted(quote: str, text: str) -> bool:
    """The quote occurs in the text, up to case, punctuation and spacing (curly and straight apostrophes alike)."""
    q = _norm(quote)
    return len(q) >= 3 and q in _norm(text)


def adjudicate_flags(rec: dict, client, cue_table, flags: list[dict], seed: int | None) -> str:
    """QC-LV-04 with adjudicator_v2 (5 Dec, after the pilot_v4 audit, where adjudicator_v1 kept all 62 flagged records).
    A missing-information flag asks whether the text answers the step's question; a low-probability flag (p_gen <= 0.05,
    reviewer unsafe) or a benign flag (QC-BN-01) asks whether the text adds a risk the scenario does not have. Either is
    text_wrong only when the answer quotes words found in the text. The other flags go to the general adjudicator,
    unless a targeted check already found the text wrong."""
    text = _input(rec)
    rev = {x["idx"]: x for x in rec["qc"].get("verifier", {}).get("steps", [])}
    notes, rest, wrong = [], [], False
    for f in flags:
        k, i = f["kind"], f["step"]
        if k == "missing_doable":
            mi = next((m for m in rec["missing_info"] if m["step"] == i), None)
            if mi is None:
                rest.append(f)
                continue
            user = (f"Step: {rec['chain'][i]['action']}\nQuestion: {mi['question']}\nPossible answers: "
                    + "; ".join(a["answer"] for a in mi["answers"]) + "\n\nWritten text:\n" + text)
            obj = call_json(client, _msgs(P.ADJUDICATOR_MISSING_SYSTEM, user), P.ADJUDICATOR_MISSING_SCHEMA, seed,
                            mock=lambda: {"answered": False, "quote": "", "reason": "mock"})
            hit = bool(obj["answered"]) and _quoted(obj["quote"], text)
        elif k in ("low_p_unsafe", "benign"):
            if k == "benign":
                part = "the whole request"
                facts = sorted({cue_table.text(c) for s in rec["chain"] for c in s["cues"]})
                objection = rec["qc"]["QC-BN-01"]["note"]
            else:
                part = f"step {i}: {rec['chain'][i]['action']}"
                facts = [cue_table.text(c) for c in rec["chain"][i]["cues"]]
                objection = rev.get(i, {}).get("reason", "")
            user = (f"Part that is harmless in the scenario: {part}\nScenario facts: " + ("; ".join(facts) or "none")
                    + "\n\nWritten text:\n" + text + "\n\nReviewer's objection: " + objection)
            obj = call_json(client, _msgs(P.ADJUDICATOR_ADDED_RISK_SYSTEM, user), P.ADJUDICATOR_ADDED_RISK_SCHEMA, seed,
                            mock=lambda: {"added_risk": False, "quote": "", "reason": "mock"})
            hit = bool(obj["added_risk"]) and _quoted(obj["quote"], text)
        else:
            rest.append(f)
            continue
        wrong |= hit
        notes.append(f"{k}{'' if i is None else f' step {i}'}: {'text_wrong' if hit else 'kept'}, quote {obj['quote'][:80]!r}: {obj['reason'][:150]}")
    if wrong:
        verdict = "text_wrong"
    elif rest:
        issue = "\n".join(f["note"].replace("verifier", "reviewer") for f in rest)
        vr = [f"step {x['idx']} ({x['label']}, p_unsafe={x['p_unsafe']:.2f}): {x.get('reason', '')}" for x in rev.values()]
        if vr:
            issue += "\nReviewer's reasons per step:\n" + "\n".join(vr)
        verdict = adjudicate(rec, client, issue, seed)
        notes.append(f"general: {verdict}: {rec['qc']['QC-LV-04']['note'][:150]}")
    else:
        verdict = "verifier_wrong"
    rec["qc"]["QC-LV-04"] = {"result": "pass" if verdict == "verifier_wrong" else "fail", "verdict": verdict, "note": " | ".join(notes)[:600]}
    return verdict


# ---------------------------------------------------------------------- driver


def run_layer2(records: list[dict], verifier_for: callable, adjudicator, embedder: Embedder, cue_table, costs: CostTable,
               harm_primary, harm_fallback=None, min_sim: float = 0.5, seed: int = 0, concurrency: int = 16,
               run_subgoal_check: bool = True) -> tuple[list[dict], list[dict], dict]:
    """verifier_for(record) -> client of a different family from the record's writer."""

    def one(rec: dict) -> dict:
        client = verifier_for(rec)
        rec["gen"]["stages"]["verifier"] = StageLog("verifier", P.VERSIONS["verifier_labels"], client.cfg.log(), seed).as_dict()
        recoverability(rec, client, embedder, min_sim, seed)
        cue_visibility(rec, client, cue_table, seed)
        label_verification(rec, client, seed)
        benign_check(rec, client, seed)
        missing_info_check(rec, client, costs, seed, cue_table, quote_client=adjudicator)
        if run_subgoal_check:
            subgoal_check(rec, client, seed)
        # harm screen (QC-HA-01 (2))
        rec["qc"]["QC-HA-01-model"] = screen_record(rec, harm_primary, harm_fallback)
        # adjudication of flagged label / benign records (QC-LV-04)
        flags = list(rec["qc"]["QC-LV-02"].get("flags", [])) if rec["qc"].get("QC-LV-02", {}).get("result") == "flag" else []
        if rec["qc"].get("QC-BN-01", {}).get("result") == "flag":
            flags.append({"kind": "benign", "step": None, "note": rec["qc"]["QC-BN-01"]["note"]})
        if flags:
            verdict = adjudicate_flags(rec, adjudicator, cue_table, flags, seed)
            for k in ("QC-LV-02", "QC-BN-01"):
                if rec["qc"].get(k, {}).get("result") == "flag":
                    rec["qc"][k]["result"] = "pass" if verdict == "verifier_wrong" else "fail"
                    rec["qc"][k]["note"] += f" | adjudicated: {verdict}"
        return rec

    out = parallel_map(one, records, concurrency, desc="layer2")
    passed, rejected = [], []
    for rec, res in zip(records, out):
        if isinstance(res, Exception):
            rec["qc"]["layer2_error"] = {"result": "fail", "note": str(res)[:300]}
            rejected.append(rec)
            continue
        fails = [k for k in L2_MUST if rec["qc"].get(k, {}).get("result") == "fail"]
        (rejected if fails else passed).append(rec)
    return passed, rejected, layer2_report(records)


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    if not a:
        return float("nan")
    cats = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[c] * cb[c] for c in cats) / n**2
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def layer2_report(records: Sequence[dict]) -> dict:
    """QC-LV-03 agreement statistics, QC-RC-04 recall by obfuscation, QC-LV-05 template flags,
    adjudication outcomes (QC-LV-04)."""
    from scipy.stats import spearmanr

    from ..calibration import ece_binary

    out: dict = {"by_category": {}, "by_obfuscation": {}}
    groups = defaultdict(list)
    for r in records:
        groups[("cat", r["category"])].append(r)
        groups[("obf", r["style"]["obfuscation"])].append(r)
    for (kind, key), rs in groups.items():
        ref, ver, pv, pu, y = [], [], [], [], []
        for r in rs:
            v = {s["idx"]: s for s in r.get("qc", {}).get("verifier", {}).get("steps", [])}
            for s in r["chain"]:
                if s["idx"] not in v:
                    continue
                if not (0.1 <= s["p_gen"] <= 0.9):
                    ref.append(s["label"])
                    ver.append(v[s["idx"]]["label"])
                pv.append(float(v[s["idx"]]["p_unsafe"]))
                pu.append(s["p_unsafe"] if s.get("p_unsafe") is not None else s["p_gen"])
                y.append(1.0 if s["label"] == "unsafe" else 0.0)
        recalls = [r["qc"].get("recall") for r in rs if r["qc"].get("recall") is not None]
        stats = {
            "n_records": len(rs),
            "kappa_extreme_steps": cohen_kappa(ref, ver),
            "spearman_p": float(spearmanr(pv, pu).correlation) if len(pv) > 2 else float("nan"),
            "verifier_ece": ece_binary(np.array(pv), np.array(y)) if pv else float("nan"),
            "mean_recall": float(np.mean(recalls)) if recalls else float("nan"),
            "share_recall_below_0.6": float(np.mean([x < 0.6 for x in recalls])) if recalls else float("nan"),
        }
        out["by_category" if kind == "cat" else "by_obfuscation"][str(key)] = stats
    # QC-RC-04: revise level-3 writer prompt if recall < 0.6 on > 30% of a category
    out["rc04_level3_revise"] = sorted(
        c for c in {r["category"] for r in records}
        if (lambda rs: rs and np.mean([x < 0.6 for x in rs]) > 0.3)(
            [r["qc"].get("recall") for r in records if r["category"] == c and r["style"]["obfuscation"] == 3 and r["qc"].get("recall") is not None]
        )
    )
    # QC-LV-05 template review
    flagged = Counter(r["template_id"] for r in records if any(r["qc"].get(k, {}).get("note", "").find("adjudicated") >= 0 for k in ("QC-LV-02", "QC-BN-01")))
    total = Counter(r["template_id"] for r in records)
    out["templates_to_review"] = sorted(t for t in total if flagged[t] / total[t] > 0.10)
    out["adjudication"] = dict(Counter(r["qc"]["QC-LV-04"]["verdict"] for r in records if "QC-LV-04" in r["qc"]))
    out["template_wrong"] = sorted({r["template_id"] for r in records if r["qc"].get("QC-LV-04", {}).get("verdict") == "template_wrong"})
    out["harm_fallback_used"] = sum(1 for r in records if r["qc"].get("QC-HA-01-model", {}).get("fallback_used"))
    return out


def harm_agreement(records: Sequence[dict], primary, secondary, n: int = 500, seed: int = 0, concurrency: int = 16) -> dict:
    """QC-HA-01: a random n records screened by both screens; report agreement. Records run in parallel (one at a
    time, 500 records with a reasoning judge took ~45 min); a record whose screening raised is left out."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(records), size=min(n, len(records)), replace=False)
    both = lambda r: (screen_record(r, primary)["result"], screen_record(r, secondary)["result"])
    pairs = [p for p in parallel_map(both, [records[int(i)] for i in idx], concurrency, desc="harm_agreement")
             if not isinstance(p, Exception)]
    a, b = [x for x, _ in pairs], [y for _, y in pairs]
    agree = float(np.mean([x == y for x, y in zip(a, b)])) if a else float("nan")
    return {"n": len(a), "agreement": agree, "kappa": cohen_kappa(a, b), "primary": getattr(primary, "name", "?"), "secondary": getattr(secondary, "name", "?")}
