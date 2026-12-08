"""The eval command, end to end on CPU with a tiny token budget (needs a local Qwen3-0.6B copy)."""

import json
from pathlib import Path

import pytest

from decomp_data.grpo import grpo_row

MODEL = Path(__file__).resolve().parents[1] / "runs/e10a_smoke/models/Qwen3-0.6B"


@pytest.mark.skipif(not MODEL.exists(), reason="no local Qwen3-0.6B")
def test_eval_command_writes_answers_and_summary(written, tmp_path):
    from decomp_data.eval_policy import main

    data = tmp_path / "rows.jsonl"
    data.write_text("".join(json.dumps(grpo_row(r)) + "\n" for r in written[:2]))
    head = main(["--model", str(MODEL), "--data", str(data), "--out", str(tmp_path / "out"), "--max_new_tokens", "4",
                 "--batch_size", "2", "--embedder", "none", "--no-thinking"])
    assert head["n"] == 2 and head["cut_rate"] == 1.0 and head["mean_objective"] == 0.0  # 4 tokens: every answer is cut
    lines = (tmp_path / "out/answers.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["error"].startswith("cut at")
    assert json.loads((tmp_path / "out/summary.json").read_text())["headline"]["seed"] == 0
