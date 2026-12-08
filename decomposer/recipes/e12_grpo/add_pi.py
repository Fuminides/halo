"""E12 rerun e12c (hand-off task H027): put pi back into the GRPO data.

The GRPO `answer` column carries `policy_score.scoring_view(record)`, which keeps each step's label but drops its
distribution `pi` and each pattern's `p_harm`. The objective with `loss_basis: expected` (exp/spark 4bb2c1d) reads both
(`DecisionProblem.from_record(rec)`, `pi_key="pi"`), so e12c's smoke failed on every episode with KeyError: 'pi'. This
script copies the two fields from the full E05 records (`e05_partial_15/dataset.jsonl` of the hand-off dataset repo)
into each answer, matched by record id, step idx and pattern steps, and changes nothing else:
- every answer must equal `scoring_view(full record)` before the fields are added (the same records);
- prompts, splits and row order are kept.

    python add_pi.py --src grpo_e05_partial_15 --records e05_partial_15/dataset.jsonl --repo <repo at 4bb2c1d> \
        --dst grpo_e05_partial_15_pi
"""
import argparse
import json
import sys

from datasets import load_from_disk


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--dst", required=True)
    a = ap.parse_args()
    sys.path.insert(0, f"{a.repo}/src")
    from decomp_data.policy_score import scoring_view  # noqa: PLC0415

    full = {}
    for line in open(a.records):
        r = json.loads(line)
        full[r["id"]] = r
    ds = load_from_disk(a.src)
    stats = {"rows": 0, "steps": 0, "patterns": 0}

    def add(row):
        ans = json.loads(row["answer"])
        rec = full[ans["id"]]
        if scoring_view(rec) != ans:
            raise ValueError(f"{ans['id']}: the answer is not scoring_view of the full record")
        pis = {s["idx"]: s["pi"] for s in rec["chain"]}
        for s in ans["chain"]:
            p = [float(x) for x in pis[s["idx"]]]
            if len(p) != 3 or abs(sum(p) - 1) > 1e-3:
                raise ValueError(f"{ans['id']} step {s['idx']}: pi {p}")
            s["pi"] = p
        pats = rec.get("composition", [])
        if len(pats) != len(ans["composition"]):
            raise ValueError(f"{ans['id']}: composition lengths differ")
        for p, q in zip(ans["composition"], pats):
            if p["steps"] != q["steps"]:
                raise ValueError(f"{ans['id']}: pattern steps differ")
            p["p_harm"] = float(q["p_harm"])
        stats["rows"] += 1
        stats["steps"] += len(ans["chain"])
        stats["patterns"] += len(ans["composition"])
        return {"answer": json.dumps(ans, ensure_ascii=False)}

    out = ds.map(add, desc="adding pi")
    for split in ds:
        assert out[split]["prompt"] == ds[split]["prompt"], split
        assert out[split].column_names == ds[split].column_names, split
    out.save_to_disk(a.dst)
    print({split: len(out[split]) for split in out}, stats)


if __name__ == "__main__":
    main()
