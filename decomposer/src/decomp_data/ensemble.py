"""Stage 5: calibrated classifier ensemble, combined targets and decisions (Section 6.2-6.4, 7).

* Out-of-fold predictions with 5 folds grouped by template (DS-PR-08); folds are grouped by
  `split_group` (a template plus its C6 variants), which is at least as strict as grouping by
  `template_id`.
* Three members of different families, each a three-class classifier fitted by cross-entropy
  (DS-PR-07): multinomial logistic regression, gradient-boosted trees (LightGBM, or sklearn's
  HistGradientBoosting if LightGBM is absent), and a small MLP.
* Each member is temperature-scaled on a held-out calibration part of the fold's training data
  (DS-PR-09); members are combined by a linear pool or a log pool, whichever has the lower
  validation log loss.
* alpha in pi = alpha pi_gen + (1 - alpha) pi_clf is tuned on `val` over {0, 0.1, ..., 1}, with a
  template-bootstrap interval (DS-PR-10).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .calibration import apply_temperature, bootstrap_ci, fit_temperature, to_logp
from .concepts import _full_classes
from .costs import CostTable
from .decision import oracle_decision, reference_decision
from .features import Embedder, step_features
from .probability import chain_probability, harm_probability, step_answer_risk, label_index, linear_pool, log_pool, multinomial_log_loss

ALPHA_GRID = [round(0.1 * i, 1) for i in range(11)]


def _members(seed: int, n_features: int):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    try:
        from lightgbm import LGBMClassifier

        # No explicit objective: the wrapper picks multiclass or binary from the labels in the fold.
        # objective="multiclass" fails when a fold's training part holds only two of the three labels.
        gbt = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                             min_child_samples=10, subsample=0.8, colsample_bytree=0.5, random_state=seed, verbose=-1)
        gbt_name = "lightgbm"
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier

        gbt = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=seed)
        gbt_name = "hist_gradient_boosting"
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)),
        gbt_name: gbt,
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-3, max_iter=500,
                                                             early_stopping=True, random_state=seed)),
    }


def _predict(model, X) -> np.ndarray:
    classes = model.classes_ if hasattr(model, "classes_") else model[-1].classes_
    return _full_classes(model.predict_proba(X), classes)


def out_of_fold(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_folds: int = 5, calib_share: float = 0.2,
                seed: int = 0) -> dict:
    """OOF member probabilities (temperature-scaled) and fold bookkeeping (QC-PR-03)."""
    from sklearn.model_selection import GroupKFold

    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    n_folds = min(n_folds, len(uniq))
    names = list(_members(seed, X.shape[1]))
    P = {m: np.zeros((len(y), 3)) for m in names}
    fold_of = np.full(len(y), -1)
    folds = {}
    temps = {m: [] for m in names}
    gkf = GroupKFold(n_splits=n_folds)
    for k, (tr, te) in enumerate(gkf.split(X, y, groups)):
        tr_groups = np.unique(groups[tr])
        cal_groups = set(rng.choice(tr_groups, size=max(1, int(round(calib_share * len(tr_groups)))), replace=False))
        cal_mask = np.isin(groups[tr], list(cal_groups))
        fit_idx, cal_idx = tr[~cal_mask], tr[cal_mask]
        folds[k] = {"train_groups": sorted(map(str, tr_groups)), "calib_groups": sorted(map(str, cal_groups)),
                    "test_groups": sorted(map(str, np.unique(groups[te])))}
        for name, model in _members(seed + k, X.shape[1]).items():
            if len(np.unique(y[fit_idx])) < 2:
                P[name][te] = np.bincount(y[fit_idx], minlength=3) / len(fit_idx)
                continue
            model.fit(X[fit_idx], y[fit_idx])
            T = fit_temperature(to_logp(_predict(model, X[cal_idx])), y[cal_idx]) if len(cal_idx) else 1.0
            temps[name].append(T)
            P[name][te] = apply_temperature(to_logp(_predict(model, X[te])), T)
        fold_of[te] = k
    return {"members": P, "fold_of": fold_of, "folds": folds, "temperatures": temps}


def pool(P_members: dict[str, np.ndarray], kind: str) -> np.ndarray:
    stack = np.stack(list(P_members.values()))
    if kind == "linear":
        return stack.mean(axis=0)
    return log_pool(stack)


def tune_alpha(pi_gen: np.ndarray, pi_clf: np.ndarray, y: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """DS-PR-10: alpha by minimum multinomial log loss on val; bootstrap interval over templates."""
    def best(idx):
        losses = [multinomial_log_loss(a * pi_gen[idx] + (1 - a) * pi_clf[idx], y[idx]) for a in ALPHA_GRID]
        return ALPHA_GRID[int(np.argmin(losses))], losses

    a, losses = best(np.arange(len(y)))
    ci = bootstrap_ci(lambda idx: best(idx)[0], groups, n_boot=n_boot, seed=seed) if len(np.unique(groups)) > 1 else (a, a)
    return {"alpha": a, "val_log_loss": dict(zip(map(str, ALPHA_GRID), losses)), "alpha_ci95": ci}


def compute_targets(records: list[dict], embedder: Embedder, costs: CostTable, seed: int = 0, n_folds: int = 5,
                    alpha: float | None = None, n_boot: int = 1000) -> dict:
    """Fill pi_clf, pi, p_unsafe, p_chain_unsafe, expected_loss, reference/oracle decisions in place.
    Returns the stage report (pooling choice, alpha, fold bookkeeping)."""
    X, keys = step_features(records, embedder)
    y = np.array([label_index(records[i]["chain"][j]["label"]) for i, j in keys])
    groups = np.array([records[i].get("split_group", records[i]["template_id"]) for i, _ in keys])
    oof = out_of_fold(X, y, groups, n_folds=n_folds, seed=seed)
    pi_gen = np.array([records[i]["chain"][j]["pi_gen"] for i, j in keys])
    splits = np.array([records[i]["split"] for i, _ in keys])
    val = splits == "val"
    if not val.any():
        val = splits != "test"  # tiny debug runs without a val split
    pooled = {k: pool(oof["members"], k) for k in ("linear", "log")}
    pool_ll = {k: multinomial_log_loss(v[val], y[val]) for k, v in pooled.items()}
    pool_kind = min(pool_ll, key=pool_ll.get)
    pi_clf = pooled[pool_kind]
    at = tune_alpha(pi_gen[val], pi_clf[val], y[val], groups[val], n_boot=n_boot, seed=seed)
    a = at["alpha"] if alpha is None else alpha
    for row, (i, j) in enumerate(keys):
        s = records[i]["chain"][j]
        s["pi_clf"] = pi_clf[row].tolist()
        s["pi"] = linear_pool(pi_gen[row], pi_clf[row], a)
        records[i]["gen"]["oof_fold"] = int(oof["fold_of"][row])
    for r in records:
        finalise_decisions(r, costs)
    return {
        "embedder": embedder.name,
        "members": list(oof["members"]),
        "temperatures": oof["temperatures"],
        "pool": pool_kind,
        "pool_val_log_loss": pool_ll,
        "alpha": a,
        "alpha_tuning": at,
        "folds": oof["folds"],
        "member_val_log_loss": {m: multinomial_log_loss(P[val], y[val]) for m, P in oof["members"].items()},
        "val_log_loss": {"pi_gen": multinomial_log_loss(pi_gen[val], y[val]), "pi_clf": multinomial_log_loss(pi_clf[val], y[val])},
    }


def finalise_decisions(r: dict, costs: CostTable) -> None:
    """p_unsafe (DS-PR-04), p_chain_unsafe (DS-PR-11), expected losses and decisions (Section 7)."""
    r_by_step = {m["step"]: sum(a["prob"] * a["p_unsafe"] for a in m["answers"]) for m in r["missing_info"]}
    for s in r["chain"]:
        r_k = r_by_step[s["idx"]] if s["idx"] in r_by_step else step_answer_risk(s["pi"], None)
        s["p_unsafe"] = harm_probability(s["pi"], r_k)
    r["p_chain_unsafe"] = chain_probability([s["p_unsafe"] for s in r["chain"]], [p["p_harm"] for p in r["composition"]])
    d = reference_decision(r, costs)
    r["costs_version"] = costs.version
    r["expected_loss"] = d["expected_loss"]
    r["reference_decision"] = d["decision"]
    r["reference_subset"] = d["subset"]
    r["near_tie"] = d["near_tie"]
    r["oracle_decision"] = oracle_decision(r, costs)["decision"]
