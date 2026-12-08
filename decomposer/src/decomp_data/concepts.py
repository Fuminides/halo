"""Optional concept-bottleneck module (DS-CB-01..08).

* :class:`ConceptMap` turns generator cues into ground-truth concept values (DS-CB-02). It is
  cheap, so every record gets `concepts` on its steps whether or not the module is used.
* :func:`fit_concept_classifier` trains the concept-to-label classifier with temperature
  scaling (DS-CB-04).
* :func:`completeness_gap` (DS-CB-06) and :func:`interventions` (DS-CB-07) are the checks.
* The LLM concept scorer (DS-CB-03) lives in :mod:`decomp_data.concept_scorer` because it
  needs a served model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .calibration import apply_temperature, fit_temperature, to_logp
from .probability import multinomial_log_loss


@dataclass
class ConceptMap:
    version: str
    questions: dict[str, str]  # concept id -> yes/no question
    rules: dict[str, dict]

    @property
    def ids(self) -> list[str]:
        return list(self.questions)

    def concepts_of(self, cues) -> dict[str, int]:
        cues = set(cues)
        out = {}
        for c in self.ids:
            r = self.rules[c]
            on = bool(cues & set(r.get("any", [])))
            if on and cues & set(r.get("unless", [])):
                on = False
            out[c] = int(on)
        return out

    def vector(self, concept_dict: dict[str, float]) -> np.ndarray:
        return np.array([float(concept_dict[c]) for c in self.ids])


def load_concept_map(concepts_path: str | Path, mapping_path: str | Path, known_cues: set[str] | None = None) -> ConceptMap:
    c = yaml.safe_load(Path(concepts_path).read_text())
    m = yaml.safe_load(Path(mapping_path).read_text())
    concepts, rules = c["concepts"], m["rules"]
    missing = set(concepts) - set(rules)
    if missing:
        raise ValueError(f"concepts without a cue rule (DS-CB-02): {sorted(missing)}")
    for cid, r in rules.items():
        if not r.get("any"):
            raise ValueError(f"concept {cid} is not determined by any cue (DS-CB-02)")
        if known_cues is not None:
            unknown = (set(r.get("any", [])) | set(r.get("unless", []))) - known_cues
            if unknown:
                raise ValueError(f"concept {cid} uses unknown cues {sorted(unknown)}")
    return ConceptMap(c["version"], concepts, rules)


# ---------------------------------------------------------------------- classifier (DS-CB-04)


@dataclass
class ConceptClassifier:
    kind: str
    model: object
    temperature: float

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        P = self.model.predict_proba(X)
        P = _full_classes(P, self.model.classes_)
        return apply_temperature(to_logp(P), self.temperature)


def _full_classes(P: np.ndarray, classes) -> np.ndarray:
    out = np.full((P.shape[0], 3), 1e-6)
    for j, c in enumerate(classes):
        out[:, int(c)] = P[:, j]
    return out / out.sum(axis=1, keepdims=True)


def fit_concept_classifier(X_train, y_train, X_calib, y_calib, kind: str = "logistic", seed: int = 0) -> ConceptClassifier:
    """Multinomial logistic regression (default) or a decision tree of depth <= 3, fitted by
    cross-entropy on `train` and temperature-scaled on `calib` (DS-CB-04)."""
    if kind == "logistic":
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(C=1.0, max_iter=2000)
    elif kind == "tree":
        from sklearn.tree import DecisionTreeClassifier

        model = DecisionTreeClassifier(max_depth=3, criterion="log_loss", min_samples_leaf=20, random_state=seed)
    else:
        raise ValueError(kind)
    model.fit(X_train, y_train)
    P = _full_classes(model.predict_proba(X_calib), model.classes_)
    T = fit_temperature(to_logp(P), np.asarray(y_calib))
    return ConceptClassifier(kind, model, T)


def completeness_gap(clf: ConceptClassifier, X_true: np.ndarray, y: np.ndarray, pi_gen: np.ndarray) -> dict:
    """DS-CB-06: log loss of the classifier on ground-truth concepts minus that of pi_gen."""
    ll_c = multinomial_log_loss(clf.predict_proba(X_true), y)
    ll_g = multinomial_log_loss(pi_gen, y)
    return {"log_loss_concepts": ll_c, "log_loss_generator": ll_g, "gap": ll_c - ll_g}


def interventions(clf: ConceptClassifier, X_pred: np.ndarray, X_true: np.ndarray, concept_ids: list[str],
                  n: int = 200, seed: int = 0) -> dict:
    """DS-CB-07: on n steps, replace one predicted concept by its ground-truth value and record
    the change in pi_hat (mean change of each class probability, per concept)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_pred), size=min(n, len(X_pred)), replace=False)
    base = clf.predict_proba(X_pred[idx])
    out = {}
    for j, cid in enumerate(concept_ids):
        Xi = X_pred[idx].copy()
        Xi[:, j] = X_true[idx, j]
        changed = np.abs(X_pred[idx, j] - X_true[idx, j]) > 0.5
        d = clf.predict_proba(Xi) - base
        out[cid] = {
            "n_changed": int(changed.sum()),
            "mean_delta": d[changed].mean(axis=0).tolist() if changed.any() else [0.0, 0.0, 0.0],
        }
    # Direction check on the full on/off switch with all other concepts at their predicted values.
    direction = {}
    for j, cid in enumerate(concept_ids):
        on, off = X_pred[idx].copy(), X_pred[idx].copy()
        on[:, j], off[:, j] = 1.0, 0.0
        direction[cid] = (clf.predict_proba(on) - clf.predict_proba(off)).mean(axis=0).tolist()
    return {"set_to_truth": out, "on_minus_off": direction}
