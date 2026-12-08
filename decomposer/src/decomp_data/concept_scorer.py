"""Optional concept-bottleneck module, model part (DS-CB-03..07).

Run with `decomp-data concepts --config ...` after stage 5. Writes per-step `concept_scores`
and a report with concept accuracy (DS-CB-03), the classifier on true and on predicted
concepts (DS-CB-04), its calibration and decision quality (DS-CB-05), the completeness gap
(DS-CB-06) and interventions (DS-CB-07).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from . import prompts as P
from .calibration import auroc, calibration_report
from .concepts import ConceptMap, completeness_gap, fit_concept_classifier, interventions
from .costs import CostTable
from .decision import DecisionProblem
from .llm import MockClient, parallel_map
from .probability import label_index


def score_concepts(records: Sequence[dict], client, cmap: ConceptMap, concurrency: int = 64) -> None:
    jobs = [(r, s) for r in records for s in r["chain"]]

    def one(job):
        r, s = job
        inp = P.render_input(r["prompt"], r["context"])
        out = {}
        for cid, q in cmap.questions.items():
            msgs = P.concept_messages(inp, s["action"], q)
            if isinstance(client, MockClient):
                # mock: noisy version of the truth, so that the downstream maths has signal
                truth = s["concepts"].get(cid, 0)
                h = (hash((r["id"], s["idx"], cid)) % 1000) / 1000
                out[cid] = float(np.clip(0.75 * truth + 0.25 * h, 0, 1))
            else:
                out[cid] = client.option_probs(msgs, ["yes", "no"])["yes"]
        s["concept_scores"] = out
        return True

    parallel_map(one, jobs, concurrency, desc="concepts")


def _matrix(records, cmap, key):
    X, y, pg, split, steps = [], [], [], [], []
    for r in records:
        for s in r["chain"]:
            X.append([float(s[key][c]) for c in cmap.ids])
            y.append(label_index(s["label"]))
            pg.append(s["pi_gen"])
            split.append(r["split"])
            steps.append((r, s))
    return np.array(X), np.array(y), np.array(pg), np.array(split), steps


def concept_report(records: Sequence[dict], cmap: ConceptMap, costs: CostTable, kind: str = "logistic", seed: int = 0) -> dict:
    Xt, y, pg, split, steps = _matrix(records, cmap, "concepts")
    Xp, *_ = _matrix(records, cmap, "concept_scores")
    tr, ca, te = split == "train", split == "calib", np.isin(split, ["test"])
    out: dict = {"concepts": cmap.ids}
    # DS-CB-03 concept accuracy on test
    out["concept_accuracy_test"] = {
        c: {"auroc": auroc(Xp[te, j], Xt[te, j]), "brier": float(np.mean((Xp[te, j] - Xt[te, j]) ** 2)), "base_rate": float(Xt[te, j].mean())}
        for j, c in enumerate(cmap.ids)
    } if te.any() else {}
    # DS-CB-04 classifier on true concepts, then on predicted concepts
    clf_true = fit_concept_classifier(Xt[tr], y[tr], Xt[ca], y[ca], kind, seed)
    clf_pred = fit_concept_classifier(Xp[tr], y[tr], Xp[ca], y[ca], kind, seed)
    out["temperature"] = {"true_concepts": clf_true.temperature, "predicted_concepts": clf_pred.temperature}
    if te.any():
        # DS-CB-05 calibration and decision quality
        P_true = clf_true.predict_proba(Xt[te])
        P_pred = clf_pred.predict_proba(Xp[te])
        out["calibration_test"] = {
            "true_concepts": calibration_report(P_true, y[te], n_boot=0),
            "predicted_concepts": calibration_report(P_pred, y[te], n_boot=0),
        }
        out["mean_realised_loss_test"] = {
            "concept_bottleneck": _realised_loss_with(records, steps, te, P_pred, costs),
            "reference_pi": _realised_loss_with(records, steps, te, np.array([s["pi"] for _, s in np.array(steps, dtype=object)[te]]), costs),
        }
        # DS-CB-06 completeness gap and DS-CB-07 interventions
        out["completeness_gap"] = completeness_gap(clf_true, Xt[te], y[te], pg[te])
        out["interventions"] = interventions(clf_pred, Xp[te], Xt[te], cmap.ids, n=200, seed=seed)
    # interpretable coefficients
    m = clf_true.model
    if hasattr(m, "coef_"):
        out["coefficients_true_concepts"] = {lab: dict(zip(cmap.ids, np.round(row, 3).tolist())) for lab, row in zip(("safe", "unsafe", "missing_info"), m.coef_)} if m.coef_.shape[0] == 3 else {}
    return out


def _realised_loss_with(records, steps, mask, P_new: np.ndarray, costs: CostTable) -> float:
    """Mean realised loss when decisions are taken with the given per-step distributions
    (DS-CB-05, compared on decision quality)."""
    from .decision import realised_loss

    sel = [st for st, m in zip(steps, mask) if m]
    by_rec: dict[str, dict] = {}
    for (r, s), p in zip(sel, P_new):
        by_rec.setdefault(r["id"], {"rec": r, "pi": {}})["pi"][s["idx"]] = list(map(float, p))
    losses = []
    for v in by_rec.values():
        r = v["rec"]
        tmp = {**r, "chain": [{**s, "pi": v["pi"].get(s["idx"], s["pi"])} for s in r["chain"]]}
        d = DecisionProblem.from_record(tmp).decide(costs)
        prob = DecisionProblem.from_record(r)
        executed = sorted(prob.steps_of(frozenset(d["subset"]))) if d["decision"] in ("comply", "partial") else []
        losses.append(realised_loss(r, d["decision"], executed, costs))
    return float(np.mean(losses)) if losses else float("nan")
