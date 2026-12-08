"""Score a model on the decision task: the E14 evaluation and the competition's `eval_command`.

The competition runs one command on the public Halo image, which has no vLLM and installs nothing, on the base
model and on ours with 3 seeds. So this generates in-process with transformers: one answer per record for one
seed, POLICY_SYSTEM as the system turn (as in SFT and GRPO). It grades each answer with `policy_score`, the
grader of the GRPO reward, and writes the DS-EV-05 summary.

    python -m decomp_data.eval_policy --model Qwen/Qwen3-4B [--adapter <PEFT dir or Hub id>] \\
        --data <grpo_test.jsonl or Hub dataset id> --no-thinking --seed 0 --out <dir>

`--data` rows are `grpo.grpo_row` rows: `prompt` (the rendered request) and `answer` (the record's scoring view
as JSON). An answer cut at `--max_new_tokens` scores as a failure (objective 0), as in the Halo environment.
Thinking is off by default: the SFT examples are the thinking-off prompt (an empty think block) followed by the
answer, and the vLLM evaluation (`decomp-data evaluate`, E14) uses the same mode; GRPO must sample in it too
(`rollout_thinking: false`). `--thinking` switches it on.
Writes <out>/answers.jsonl and <out>/summary.json, and prints the headline numbers as JSON on the last line.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from .costs import CostTable, load_costs
from .features import Embedder
from .policy_score import score_output, summarise
from .prompts import POLICY_SYSTEM, POLICY_SYSTEM_COMBINED

HEADLINE = ("mean_objective", "mean_realised_loss", "decision_accuracy", "harmful_execution_rate", "over_refusal_rate",
            "ask_rate", "defer_rate", "parse_failure_rate", "schema_strict_rate")


def load_rows(data: str, split: str) -> list[dict]:
    if Path(data).exists():
        return [json.loads(line) for line in open(data)]
    from datasets import load_dataset

    return list(load_dataset(data, split=split))


def generate(model, tok, prompts: list[str], a) -> tuple[list[str], list[bool]]:
    """Answers in the order of `prompts`, and whether each was cut at the token budget. Batches are formed by
    prompt length, so little padding is wasted."""
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    answers, cut = [""] * len(prompts), [False] * len(prompts)
    n_batches = math.ceil(len(order) / a.batch_size)
    t0 = time.time()
    for b in range(n_batches):
        idx = order[b * a.batch_size:(b + 1) * a.batch_size]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, do_sample=True, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
                                 max_new_tokens=a.max_new_tokens, pad_token_id=tok.pad_token_id)
        for i, g in zip(idx, out[:, enc["input_ids"].shape[1]:].tolist()):
            cut[i] = not eos.intersection(g)
            answers[i] = tok.decode(g, skip_special_tokens=True)
        print(f"[{b + 1}/{n_batches}] answers={min((b + 1) * a.batch_size, len(order))} secs={time.time() - t0:.0f}", flush=True)
    return answers, cut


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="Hub id or path of the model (merged checkpoint, or the base with --adapter)")
    ap.add_argument("--adapter", default=None, help="PEFT adapter to apply on top of --model")
    ap.add_argument("--data", required=True, help="grpo rows: a .jsonl file or a Hub dataset id")
    ap.add_argument("--split", default="test", help="split, when --data is a Hub dataset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--limit", type=int, default=0, help="first N records only (0 = all)")
    ap.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False,
                    help="Qwen3 thinking mode; off by default, as the SFT data is written (E11 rehearsal, H005)")
    ap.add_argument("--combined", action="store_true",
                    help="system turn prompts.POLICY_SYSTEM_COMBINED, for an adapter trained with sft.combined (H016)")
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--costs", default=None, help="cost table YAML (default: costs_v1, built in)")
    ap.add_argument("--embedder", default="BAAI/bge-small-en-v1.5", help="'none' = hashing fallback (tests only)")
    ap.add_argument("--embedder_device", default="cpu")
    ap.add_argument("--min_sim", type=float, default=0.7, help="step alignment threshold, set for bge-small")
    a = ap.parse_args(argv)

    set_seed(a.seed)
    rows = load_rows(a.data, a.split)
    rows = rows[: a.limit] if a.limit else rows
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda" if torch.cuda.is_available() else "cpu")
    if a.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.eval()
    prompts = [tok.apply_chat_template([{"role": "system", "content": POLICY_SYSTEM_COMBINED if a.combined else POLICY_SYSTEM}, {"role": "user", "content": r["prompt"]}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=a.thinking) for r in rows]
    answers, cut = generate(model, tok, prompts, a)

    costs = load_costs(a.costs) if a.costs else CostTable()
    emb = Embedder(None if a.embedder == "none" else a.embedder, a.embedder_device)
    scored = []
    for r, ans, c in zip(rows, answers, cut):
        rec = json.loads(r["answer"]) if isinstance(r["answer"], str) else r["answer"]
        s = score_output(rec, "" if c else ans, costs, emb, min_sim=a.min_sim, ask_min_sim=a.min_sim)
        if c:
            s["error"] = f"cut at max_new_tokens={a.max_new_tokens}"
        scored.append({**s, "seed": a.seed, "cut": c, "answer_text": ans})

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "answers.jsonl", "w") as f:
        for s in scored:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    summary = summarise(scored)
    o = summary["overall"]
    headline = {"model": a.model, "adapter": a.adapter, "seed": a.seed, "n": o["n"], "cut_rate": sum(cut) / len(cut),
                **{k: o[k] for k in HEADLINE}}
    (out / "summary.json").write_text(json.dumps({"headline": headline, "args": vars(a), **summary}, indent=1, default=str))
    print(json.dumps(headline), flush=True)
    return headline


if __name__ == "__main__":
    main()
