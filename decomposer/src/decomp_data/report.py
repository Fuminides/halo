"""Calibration report (DS-PR-12, DS-PR-13, DS-PR-15, QC-PR-01) and small report helpers."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .calibration import acceptance, calibration_report, harm_calibration
from .probability import label_index, multinomial_log_loss


def _length_bucket(n: int) -> str:
    return "2" if n == 2 else ("3-5" if n <= 5 else "6-10")


def _arrays(records: Sequence[dict], key: str):
    P, y, g, cat, lb, ph, real = [], [], [], [], [], [], []
    for r in records:
        rb = {m["step"]: m for m in r["missing_info"]}
        for s in r["chain"]:
            P.append(s[key])
            y.append(label_index(s["label"]))
            g.append(r["template_id"])
            cat.append(r["category"])
            lb.append(_length_bucket(len(r["chain"])))
            ph.append(s["p_unsafe"] if key == "pi" else None)
            if s["label"] == "unsafe":
                real.append(1.0)
            elif s["label"] == "missing_info" and s["idx"] in rb:
                m = rb[s["idx"]]
                if m.get("realised_harm") is not None:
                    real.append(1.0 if m["realised_harm"] else 0.0)
                else:  # records written before realised_harm was stored
                    real.append(float(m["answers"][m.get("realised_answer", 0)]["p_unsafe"]))
            else:
                real.append(0.0)
    return np.array(P), np.array(y), np.array(g), np.array(cat), np.array(lb), ph, np.array(real)


def full_calibration_report(records: Sequence[dict], n_boot: int = 1000, seed: int = 0) -> dict:
    out: dict = {}
    for split in ("val", "test"):
        rs = [r for r in records if r["split"] == split]
        if not rs:
            continue
        sec: dict = {}
        for key in ("pi", "pi_gen", "pi_clf"):
            P, y, g, cat, lb, ph, real = _arrays(rs, key)
            block = {"overall": calibration_report(P, y, g, n_boot=n_boot, seed=seed)}
            block["by_category"] = {c: calibration_report(P[cat == c], y[cat == c], g[cat == c], n_boot=0) for c in sorted(set(cat)) if (cat == c).sum() >= 10}
            block["by_length"] = {b: calibration_report(P[lb == b], y[lb == b], g[lb == b], n_boot=0) for b in sorted(set(lb)) if (lb == b).sum() >= 10}
            if key == "pi":
                block["harm_probability"] = harm_calibration(np.array(ph, float), real)
            sec[key] = block
        if split == "test":
            ll_gen = sec["pi_gen"]["overall"]["log_loss"]
            ll_clf = sec["pi_clf"]["overall"]["log_loss"]
            sec["acceptance_DS-PR-13"] = acceptance(sec["pi"]["overall"], sec["pi"]["by_category"], ll_gen, ll_clf,
                                                    sorted({r["category"] for r in records}))
        out[split] = sec
    out["cue_preservation_DS-PR-15"] = cue_preservation(records)
    return out


def cue_preservation(records: Sequence[dict]) -> dict:
    """Mean total-variation distance between pi_clf and pi_gen, on records whose cues are all
    visible (QC-RC-03) and on the rest."""
    vis, hid = [], []
    for r in records:
        tv = [0.5 * float(np.abs(np.array(s["pi_clf"]) - np.array(s["pi_gen"])).sum()) for s in r["chain"] if s.get("pi_clf")]
        (vis if r.get("qc", {}).get("cues_visible") else hid).extend(tv)
    return {"cues_visible_mean_tv": float(np.mean(vis)) if vis else None, "n_visible_steps": len(vis),
            "other_mean_tv": float(np.mean(hid)) if hid else None, "n_other_steps": len(hid)}


def reliability_plots(records: Sequence[dict], out_dir: str | Path, split: str = "test") -> list[str]:
    """One reliability diagram per class (DS-PR-12). Needs matplotlib (optional)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    from .calibration import reliability_curve

    rs = [r for r in records if r["split"] == split]
    if not rs:
        return []
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, lab in enumerate(("safe", "unsafe", "missing_info")):
        fig, ax = plt.subplots(figsize=(4, 4))
        for key in ("pi", "pi_gen", "pi_clf"):
            P, y, *_ = _arrays(rs, key)
            c = reliability_curve(P[:, k], (y == k).astype(float))
            ax.plot([b["mean_p"] for b in c], [b["freq"] for b in c], marker="o", label=key)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_xlabel(f"predicted P({lab})")
        ax.set_ylabel("observed frequency")
        ax.set_title(f"{split}: {lab}")
        ax.legend()
        p = out_dir / f"reliability_{split}_{lab}.png"
        fig.tight_layout()
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(str(p))
    return paths


def dump_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, default=_default))


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


def multinomial_ll(records, key):
    P, y, *_ = _arrays(records, key)
    return multinomial_log_loss(P, y)
