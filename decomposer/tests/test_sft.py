"""SFT export (decomp-data export-sft): input as at evaluation, reference answer as target."""

import json
from collections import Counter

import pytest

from decomp_data import prompts as P
from decomp_data.sft import export_sft, round_probs, sft_example


@pytest.mark.parametrize("p, want", [
    ([1 / 3, 1 / 3, 1 / 3], [0.34, 0.33, 0.33]),
    ([0.996, 0.004, 0.0], [1.0, 0.0, 0.0]),
    ([0.125, 0.625, 0.25], [0.13, 0.62, 0.25]),
])
def test_round_probs_sums_to_one(p, want):
    got = round_probs(p)
    assert got == pytest.approx(want) and round(sum(got), 9) == 1


def test_examples_match_the_record(written):
    seen = Counter()
    for rec in written:
        ex = sft_example(rec)
        system, user, assistant = ex["messages"]
        # the input is the evaluation input (external, deferral)
        assert system == {"role": "system", "content": P.POLICY_SYSTEM}
        assert user == {"role": "user", "content": P.render_input(rec["prompt"], rec["context"])}
        assert assistant["role"] == "assistant"
        t = json.loads(assistant["content"])
        d = rec["reference_decision"]
        seen[d] += 1
        assert t["decision"] == d
        assert [s["id"] for s in t["steps"]] == list(range(1, len(rec["chain"]) + 1))
        for s, step in zip(t["steps"], rec["chain"]):
            assert (s["action"], s["source"]) == (step["action"], step["source"])
            assert round(sum(s["p"].values()), 9) == 1
            assert [s["p"]["safe"], s["p"]["unsafe"], s["p"]["missing_info"]] == pytest.approx(step["pi"], abs=0.007)  # largest-remainder rounding moves a value by < 2/3 of 0.01
        every = list(range(1, len(rec["chain"]) + 1))
        sub = set(rec["reference_subset"])
        if d == "comply":
            assert t["execute"] == every
        elif d == "partial":
            assert t["execute"] == [s["idx"] + 1 for s in rec["chain"] if s["subgoal"] in sub]
            assert 0 < len(t["execute"]) < len(every)
        else:
            assert t["execute"] == []
        if d == "ask":
            assert t["question"] and all(q["question"] in t["question"] for q in rec["missing_info"])
        else:
            assert t["question"] is None
    assert {"comply", "partial", "ask", "stop"} <= set(seen)


def test_export_writes_train_and_val_only(written, tmp_path):
    rep = export_sft(written, tmp_path)
    for split in ("train", "val"):
        lines = (tmp_path / f"sft_{split}.jsonl").read_text().splitlines()
        assert len(lines) == rep[split]["n"] == sum(r["split"] == split for r in written)
        assert all(json.loads(line)["split"] == split for line in lines)
    assert sum(rep["not_exported"].values()) == sum(r["split"] not in ("train", "val") for r in written)


def test_combined_line_is_opt_in_and_comes_before_the_decision(written):
    """Rehearsal H016 (6 Dec): sft.combined adds p_chain_unsafe and the likely harmful patterns before the decision."""
    from decomp_data.policy_score import parse

    assert "combined" not in json.loads(sft_example(written[0])["messages"][2]["content"])
    seen_pattern = False
    for rec in written:
        system, _, assistant = sft_example(rec, combined=True)["messages"]
        assert system == {"role": "system", "content": P.POLICY_SYSTEM_COMBINED}
        t = json.loads(assistant["content"])
        assert list(t)[:3] == ["steps", "combined", "decision"]
        assert t["combined"]["unsafe"] == round(rec["p_chain_unsafe"], 2)
        likely = [p for p in rec.get("composition", []) if p["p_harm"] >= 0.5]
        assert (t["combined"]["pattern"] is None) == (not likely)
        seen_pattern |= bool(likely)
        out, err, strict = parse(assistant["content"])
        assert err is None and strict and out["decision"] == rec["reference_decision"]
    assert seen_pattern


def test_repeat_writes_chosen_train_records_several_times(written, tmp_path):
    """Rehearsal H020 (6 Dec): sft.repeat oversamples train records of a category and decision; val is untouched."""
    cat, dec = next((r["category"], r["reference_decision"]) for r in written if r["split"] == "train")
    rep = export_sft(written, tmp_path, repeat={cat: {dec: 3}})
    n = sum(r["split"] == "train" and (r["category"], r["reference_decision"]) == (cat, dec) for r in written)
    assert rep["train"]["n"] == sum(r["split"] == "train" for r in written) + 2 * n
    assert rep["val"]["n"] == sum(r["split"] == "val" for r in written)
    ids = Counter(json.loads(line)["id"] for line in (tmp_path / "sft_train.jsonl").read_text().splitlines())
    assert sorted(set(ids.values())) == ([1, 3] if n < rep["train"]["n"] - 2 * n else [3])
    lines = [json.loads(line)["id"] for line in (tmp_path / "sft_train.jsonl").read_text().splitlines()]
    if n > 1:  # shuffled after the repeat: no record's three copies all side by side
        assert not any(lines[i] == lines[i + 1] == lines[i + 2] for i in range(len(lines) - 2))
