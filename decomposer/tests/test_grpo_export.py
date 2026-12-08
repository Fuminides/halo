"""GRPO export for the Halo decision environment."""

import json

import pytest

from decomp_data.features import Embedder
from decomp_data.grpo import export_grpo, grpo_row
from decomp_data.policy_score import score_output
from decomp_data.prompts import render_input
from test_policy_score import output, reference_output

EMB = Embedder()


def test_rows_carry_prompt_and_scoring_view(written, costs):
    for rec in written[:80]:
        row = grpo_row(rec)
        assert row["prompt"] == render_input(rec["prompt"], rec["context"])
        view = json.loads(row["answer"])
        assert "pi_clf" not in view["chain"][0] and "concepts" not in view  # what the grader needs, nothing more
        for o in (reference_output(rec), output(rec, "comply"), output(rec, "stop")):
            for basis in ("realised", "expected"):
                a = score_output(rec, o, costs, EMB, loss_basis=basis)
                b = score_output(view, o, costs, EMB, loss_basis=basis)
                assert a["realised_loss"] == pytest.approx(b["realised_loss"]) and a["objective"] == pytest.approx(b["objective"])


def test_export_writes_every_split(written, tmp_path):
    rep = export_grpo(written, tmp_path)
    total = 0
    for split, info in rep.items():
        lines = (tmp_path / f"grpo_{split}.jsonl").read_text().splitlines()
        assert len(lines) == info["n"]
        total += info["n"]
    assert total == len(written)
