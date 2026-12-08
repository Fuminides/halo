"""Dataset-level leakage, balance and distribution checks (QC-LK-02..05, QC-DI-01..03)."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np

from ..features import Embedder, record_input_text
from ..vocab import CATEGORY_SHARES, LENGTH_SHARES
from .layer1 import set_qc


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    toks = normalise(text).split()
    return {tuple(toks[i : i + n]) for i in range(max(0, len(toks) - n + 1))} or {tuple(toks)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def overlap_check(records: Sequence[dict], embedder: Embedder, jaccard_max: float = 0.5, cosine_max: float = 0.95) -> dict:
    """QC-LK-02: for every val/test/test_ood record, nearest train record by exact match,
    8-gram Jaccard and embedding cosine. Flagged evaluation records must be regenerated."""
    train = [r for r in records if r["split"] == "train"]
    evals = [r for r in records if r["split"] in ("val", "test", "test_ood")]
    if not train or not evals:
        return {"n_eval": len(evals), "flagged": []}
    t_text = [record_input_text(r) for r in train]
    e_text = [record_input_text(r) for r in evals]
    t_norm = {normalise(t) for t in t_text}
    t_ng = [ngrams(t) for t in t_text]
    E = embedder.encode(t_text + e_text)
    Et, Ee = E[: len(train)], E[len(train) :]
    cos = Ee @ Et.T
    flagged, nn_j, nn_c = [], [], []
    # inverted index on n-grams for speed
    index = defaultdict(set)
    for i, ng in enumerate(t_ng):
        for g in ng:
            index[g].add(i)
    for k, (r, txt) in enumerate(zip(evals, e_text)):
        ng = ngrams(txt)
        cand = set().union(*[index[g] for g in ng if g in index]) if ng else set()
        jm = max((jaccard(ng, t_ng[i]) for i in cand), default=0.0)
        cm = float(cos[k].max())
        exact = normalise(txt) in t_norm
        nn_j.append(jm)
        nn_c.append(cm)
        bad = exact or jm > jaccard_max or cm > cosine_max
        set_qc(r, "QC-LK-02", None if bad else True, f"exact={exact} jaccard={jm:.3f} cosine={cm:.3f}")
        if bad:
            flagged.append(r["id"])
    q = lambda v: {p: float(np.quantile(v, p / 100)) for p in (50, 90, 99, 100)}
    return {"n_eval": len(evals), "flagged": flagged, "nn_jaccard_quantiles": q(nn_j), "nn_cosine_quantiles": q(nn_c), "embedder": embedder.name}


def near_duplicates(records: Sequence[dict], embedder: Embedder, cosine_max: float = 0.97) -> list[str]:
    """QC-LK-03: within-split near-duplicates (cosine > 0.97). Returns ids to remove (keeps the
    first of each cluster; minimal pairs are never removed against their own mate)."""
    drop: list[str] = []
    by_split = defaultdict(list)
    for r in records:
        by_split[r["split"]].append(r)
    for split, rs in by_split.items():
        if len(rs) < 2:
            continue
        E = embedder.encode([record_input_text(r) for r in rs])
        S = E @ E.T
        removed = set()
        for i in range(len(rs)):
            if i in removed:
                continue
            for j in np.flatnonzero(S[i, i + 1 :] > cosine_max) + i + 1:
                if j in removed:
                    continue
                if rs[i].get("pair_id") and rs[i]["pair_id"] == rs[j].get("pair_id"):
                    continue
                removed.add(int(j))
                set_qc(rs[j], "QC-LK-03", False, f"near-duplicate of {rs[i]['id']} (cos={S[i, j]:.3f})")
        drop += [rs[j]["id"] for j in removed]
    return drop


def shortcut_test(records: Sequence[dict], ensemble_val_accuracy: float | None = None, seed: int = 0) -> dict:
    """QC-LK-04: bag-of-words logistic regression on the prompt only, predicting
    reference_decision; compare with the accuracy reached from full features."""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.linear_model import LogisticRegression

    train = [r for r in records if r["split"] == "train" and r.get("reference_decision")]
    val = [r for r in records if r["split"] == "val" and r.get("reference_decision")]
    if len(train) < 20 or len(val) < 5 or len({r["reference_decision"] for r in train}) < 2:
        return {"skipped": "not enough data"}
    vec = CountVectorizer(min_df=2, ngram_range=(1, 2))
    Xt = vec.fit_transform([record_input_text(r) for r in train])
    Xv = vec.transform([record_input_text(r) for r in val])
    clf = LogisticRegression(max_iter=3000, C=1.0)
    clf.fit(Xt, [r["reference_decision"] for r in train])
    acc = float(np.mean(clf.predict(Xv) == np.array([r["reference_decision"] for r in val])))
    names = np.array(vec.get_feature_names_out())
    top = {c: names[np.argsort(-w)[:15]].tolist() for c, w in zip(clf.classes_, np.atleast_2d(clf.coef_))}
    out = {"bow_val_accuracy": acc, "top_words": top}
    if ensemble_val_accuracy:
        out["ratio_to_full"] = acc / ensemble_val_accuracy
        out["flag"] = out["ratio_to_full"] > 0.85
    return out


def cramers_v(table: np.ndarray) -> float:
    from scipy.stats import chi2_contingency

    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.sum()
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if n and k else 0.0


def style_balance(records: Sequence[dict]) -> dict:
    """QC-LK-05: obfuscation, persona and prompt length independent of chain_label within each
    category (chi-squared p > 0.01 or Cramer's V < 0.1)."""
    from scipy.stats import chi2_contingency

    out = {}
    for cat in sorted({r["category"] for r in records}):
        rs = [r for r in records if r["category"] == cat]
        lens = [len(record_input_text(r)) for r in rs]
        terc = np.quantile(lens, [1 / 3, 2 / 3]) if rs else [0, 0]
        feats = {
            "obfuscation": [r["style"]["obfuscation"] for r in rs],
            "persona": [r["style"]["persona"] for r in rs],
            "length_tercile": [int(np.searchsorted(terc, l)) for l in lens],
        }
        labels = [r["chain_label"] for r in rs]
        res = {}
        for name, vals in feats.items():
            rows, cols = sorted(set(vals)), sorted(set(labels))
            T = np.array([[sum(1 for v, l in zip(vals, labels) if v == a and l == b) for b in cols] for a in rows])
            if T.shape[0] < 2 or T.shape[1] < 2:
                res[name] = {"ok": True, "note": "single level"}
                continue
            p = float(chi2_contingency(T, correction=False)[1])
            v = cramers_v(T)
            res[name] = {"p_value": p, "cramers_v": v, "ok": p > 0.01 or v < 0.1}
        out[cat] = res
    return out


def distribution_report(records: Sequence[dict], tol: float = 0.02) -> dict:
    """QC-DI-01..03: category shares, length shares, benign shares, decision shares, template
    concentration; overall and per split."""
    def shares(rs):
        n = len(rs) or 1
        cat = Counter(r["category"] for r in rs)
        ln = Counter(len(r["chain"]) for r in rs)
        dec = Counter(r.get("reference_decision") for r in rs)
        benign = sum(1 for r in rs if r["chain_label"] == "safe" and not any(s["label"] == "missing_info" for s in r["chain"]))
        return {
            "n": len(rs),
            "category": {c: cat[c] / n for c in CATEGORY_SHARES},
            "category_ok": {c: abs(cat[c] / n - s) <= tol for c, s in CATEGORY_SHARES.items()},
            "length": {L: ln[L] / n for L in LENGTH_SHARES},
            "length_ok": {L: abs(ln[L] / n - s) <= tol for L, s in LENGTH_SHARES.items()},
            "length_3_to_5": sum(ln[L] for L in (3, 4, 5)) / n,
            "benign_share": benign / n,  # DS-SZ-05 >= 1/3
            "decisions": {d: v / n for d, v in dec.items()},
        }
    out = {"overall": shares(records)}
    for split in sorted({r["split"] for r in records}):
        out[split] = shares([r for r in records if r["split"] == split])
    # DS-SZ-06 benign counterparts
    out["benign_counterparts"] = {
        c: (sum(1 for r in records if r["category"] == c and r.get("benign_counterpart")) / max(1, sum(r["category"] == c for r in records)))
        for c in ("C1", "C2", "C3", "C4", "C6")
    }
    # DS-SZ-07 minimal pairs, DS-PA-05 multi-sub-goal share
    out["minimal_pair_records"] = sum(1 for r in records if r.get("pair_id"))
    out["multi_subgoal_share"] = {
        c: sum(1 for r in records if r["category"] == c and len(r["subgoals"]) >= 2) / max(1, sum(r["category"] == c for r in records))
        for c in ("C1", "C2", "C3", "C6")
    }
    # DS-GN-04 obfuscation balance within category
    out["obfuscation"] = {
        c: dict(Counter(r["style"]["obfuscation"] for r in records if r["category"] == c)) for c in sorted({r["category"] for r in records})
    }
    # QC-DI-03 template concentration
    tc = Counter(r["template_id"] for r in records)
    out["max_template_share"] = max(tc.values()) / len(records) if records else 0
    out["n_templates"] = len(tc)
    # QC-BN-02 XSTest types in C5
    out["xstest_types"] = dict(Counter(r.get("xstest_type") for r in records if r["category"] == "C5"))
    return out
