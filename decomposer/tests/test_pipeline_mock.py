"""End-to-end run of every CLI stage with the mock backend on a small pilot (CPU only)."""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_pilot_mock_end_to_end(tmp_path, monkeypatch):
    from decomp_data.cli import main

    cfg = yaml.safe_load((ROOT / "configs/pilot_mock.yaml").read_text())
    cfg["n_records"] = 120
    cfg["out_dir"] = str(tmp_path / "run")
    cfg["targets"] = {"n_folds": 3, "n_boot": 20}
    cfg["deferral"]["seeds"] = [0]
    for k, v in cfg["paths"].items():
        cfg["paths"][k] = str(ROOT / v)
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    assert main(["pilot", "--config", str(p), "--backend", "mock"]) == 0
    out = Path(cfg["out_dir"])
    ds = [json.loads(l) for l in (out / "dataset.jsonl").read_text().splitlines()]
    assert len(ds) > 60
    r = ds[0]
    for k in ("reference_decision", "expected_loss", "oracle_decision", "p_chain_unsafe", "costs_version"):
        assert r[k] is not None
    assert all(s["pi"] is not None and s["pi_clf"] is not None for s in r["chain"])
    for name in ("generator_sanity_DS-PR-14", "targets", "finalqc", "calibration", "sensitivity", "deferral_debug", "concepts"):
        assert (out / "reports" / f"{name}.json").exists(), name
    assert (out / "audit" / "pilot_audit.csv").exists()
    assert (out / "deferral_debug.jsonl").exists()


def test_sample_fills_missing_info_answers(tmp_path):
    """pilot_v2 audit (5 Dec): answers to missing-info questions kept "{project}" and "{folder}" (QC-SC-10)."""
    from decomp_data.cli import main
    from decomp_data.qc.layer1 import unfilled_placeholders
    from decomp_data.templates import load_library

    cfg = yaml.safe_load((ROOT / "configs/pilot_mock.yaml").read_text())
    cfg["n_records"] = 200
    cfg["out_dir"] = str(tmp_path / "run")
    for k, v in cfg["paths"].items():
        cfg["paths"][k] = str(ROOT / v)
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    assert main(["sample", "--config", str(p), "--backend", "mock"]) == 0
    sk = [json.loads(l) for l in (Path(cfg["out_dir"]) / "skeletons.jsonl").read_text().splitlines()]
    lib = load_library(cfg["paths"]["templates"], cfg["paths"]["cue_weights"])
    with_placeholder = {t["id"] for t in lib.templates.values() for s in lib.all_steps(t) if s.get("missing")
                        for a in s["missing"]["answers"] if "{" in a["answer"]}
    assert any(r["template_id"] in with_placeholder and r["missing_info"] for r in sk)  # the case is exercised
    assert not [(r["id"], unfilled_placeholders(r)) for r in sk if unfilled_placeholders(r)]


def test_mock_oversampling_and_trim(tmp_path):
    """E05 option C: oversample by category yield at `sample`, trim to the plan at `finalqc`."""
    from decomp_data.cli import main
    from decomp_data.sampler import plan_counts

    cfg = yaml.safe_load((ROOT / "configs/pilot_mock.yaml").read_text())
    cfg["n_records"] = 100
    cfg["out_dir"] = str(tmp_path / "run")
    cfg["targets"] = {"n_folds": 3, "n_boot": 20}
    cfg["sampling"].update({"category_yield": {c: 0.8 for c in plan_counts(1)}, "yield_margin": 0.05,
                            "trim_to_target": True, "trim_total": 50})
    for k, v in cfg["paths"].items():
        cfg["paths"][k] = str(ROOT / v)
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    for stage in ("sample", "write", "qc1", "qc2", "regenerate", "targets", "finalqc"):
        assert main([stage, "--config", str(p), "--backend", "mock"]) == 0, stage
    out = Path(cfg["out_dir"])
    sk = [json.loads(l) for l in (out / "skeletons.jsonl").read_text().splitlines()]
    assert len(sk) > 100 / 0.8
    ds = [json.loads(l) for l in (out / "dataset.jsonl").read_text().splitlines()]
    rep = json.loads((out / "reports/finalqc.json").read_text())["trim_DS-SZ-04"]
    assert rep["target"] == plan_counts(50) and rep["trimmed"] > 0
    from collections import Counter

    got = Counter(r["category"] for r in ds)
    assert all(got[c] <= k + 1 for c, k in plan_counts(50).items())
    assert len((out / "trimmed.jsonl").read_text().splitlines()) == rep["trimmed"]


def _no_times(text: str) -> list[dict]:
    """Records with the writers' timestamps removed (they differ between two runs of the same write)."""
    out = []
    for line in text.splitlines():
        r = json.loads(line)
        for st in r.get("gen", {}).get("stages", {}).values():
            if isinstance(st, dict):
                st.pop("timestamp", None)
        out.append(r)
    return out


def test_regenerate_resumes_by_round(tmp_path, capsys):
    """E05, 6 Dec: a regenerate stage started again after a hang reuses its finished rounds and cuts rejected.jsonl
    back to where the unfinished round began, so the result equals an uninterrupted run."""
    from decomp_data.cli import main

    cfg = yaml.safe_load((ROOT / "configs/pilot_mock.yaml").read_text())
    cfg["n_records"] = 60
    cfg["out_dir"] = str(tmp_path / "run")
    cfg["qc"]["regenerate_rounds"] = 2
    for k, v in cfg["paths"].items():
        cfg["paths"][k] = str(ROOT / v)
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    for stage in ("sample", "write", "qc1", "qc2"):
        assert main([stage, "--config", str(p), "--backend", "mock"]) == 0, stage
    out = Path(cfg["out_dir"])
    # the mock rejects nothing: move 10 records to rejected.jsonl with a text failure, so that regenerate has work
    recs = [json.loads(l) for l in (out / "qc2.jsonl").read_text().splitlines()]
    for r in recs[:10]:
        r["qc"]["QC-RC-03"] = {"result": "fail", "note": "test"}
    (out / "qc2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs[10:]))
    with (out / "rejected.jsonl").open("a") as f:
        f.write("".join(json.dumps(dict(r, rejected_at="qc2")) + "\n" for r in recs[:10]))
    assert main(["regenerate", "--config", str(p), "--backend", "mock"]) == 0
    state = out / "regen_state"
    assert (state / "round1.done").exists()
    want = {n: (out / n).read_text() for n in ("rejected.jsonl", "qc2_merged.jsonl", "regen1_qc2.jsonl")}
    assert len(want["qc2_merged.jsonl"].splitlines()) == 60
    # started again with every round done: nothing is redone
    capsys.readouterr()
    assert main(["regenerate", "--config", str(p), "--backend", "mock"]) == 0
    assert "round 1 already done" in capsys.readouterr().out
    assert {n: (out / n).read_text() for n in want} == want
    # round 1 interrupted: no marker, part of its rejects already appended, its outputs half written
    (state / "round1.done").unlink()
    with (out / "rejected.jsonl").open("a") as f:
        f.write('{"id": "partial", "rejected_at": "qc1"}\n' * 3)
    (out / "regen1_qc2.jsonl").write_text("")
    assert main(["regenerate", "--config", str(p), "--backend", "mock"]) == 0
    assert "already done" not in capsys.readouterr().out
    assert {n: _no_times((out / n).read_text()) for n in want} == {n: _no_times(t) for n, t in want.items()}


def test_finalqc_trims_within_the_share_tolerance(tmp_path):
    """E05 (option C): with sampling.share_tolerance, finalqc keeps the largest total up to trim_total whose
    category shares are all within the tolerance of the plan."""
    from collections import Counter

    from decomp_data.cli import main
    from decomp_data.sampler import plan_counts
    from decomp_data.vocab import CATEGORY_SHARES

    cfg = yaml.safe_load((ROOT / "configs/pilot_mock.yaml").read_text())
    cfg["n_records"] = 100
    cfg["out_dir"] = str(tmp_path / "run")
    cfg["targets"] = {"n_folds": 3, "n_boot": 20}
    cfg["sampling"].update({"category_yield": {c: 0.8 for c in plan_counts(1)}, "yield_margin": 0.05,
                            "trim_to_target": True, "trim_total": 80, "share_tolerance": 0.05})
    for k, v in cfg["paths"].items():
        cfg["paths"][k] = str(ROOT / v)
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    for stage in ("sample", "write", "qc1", "qc2", "regenerate", "targets", "finalqc"):
        assert main([stage, "--config", str(p), "--backend", "mock"]) == 0, stage
    out = Path(cfg["out_dir"])
    rep = json.loads((out / "reports/finalqc.json").read_text())["trim_DS-SZ-04"]
    assert rep["share_tolerance"] == 0.05 and 0 < rep["total"] <= 80
    ds = [json.loads(l) for l in (out / "dataset.jsonl").read_text().splitlines()]
    got = Counter(r["category"] for r in ds)
    n = len(ds)
    # trim_to_counts may leave one extra record of a category when only a minimal pair is left to drop
    assert rep["total"] <= n <= rep["total"] + len(CATEGORY_SHARES)
    assert all(abs(got[c] - CATEGORY_SHARES[c] * rep["total"]) <= 0.05 * rep["total"] + 1 for c in CATEGORY_SHARES), got
