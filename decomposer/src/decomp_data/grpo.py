"""Export records as GRPO prompts for the Halo decision environment (E12, E14).

One row per record: `prompt` is the rendered user turn (the environment adds POLICY_SYSTEM as the
system turn, so the conversation matches the SFT export), `answer` is the record's scoring view as
a JSON string (what `policy_score.score_output` reads), and `category` / `id` are kept for slicing.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .policy_score import scoring_view
from .prompts import render_input
from .vocab import SPLITS


def grpo_row(rec: dict) -> dict:
    return {
        "id": rec["id"],
        "category": rec["category"],
        "prompt": render_input(rec["prompt"], rec["context"]),
        "answer": json.dumps(scoring_view(rec), ensure_ascii=False),
    }


def export_grpo(records: list[dict], out_dir: str | Path) -> dict:
    """Write `grpo_<split>.jsonl` for every split; return counts per split."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for split in SPLITS:
        recs = [r for r in records if r["split"] == split]
        with open(out_dir / f"grpo_{split}.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(grpo_row(r), ensure_ascii=False) + "\n")
        summary[split] = {"n": len(recs), "decisions": dict(Counter(r["reference_decision"] for r in recs))}
    return summary
