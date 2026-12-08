# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B
- Category (optimization tracks): none (post-training track)
- Reference row (optimization tracks): none (post-training track)
- Best-use tracks: white-circle, modal, lovable
- Team lead: @Fuminides
- Branch of the public fork that holds the final code: work

## What changed and why

Halo gains a new GRPO environment, `decomp_decision` (`decomposer/src/decomp_data/halo_env.py`, registered in a copy of
Halo's environmental GRPO script), with the data, grader, recipes and eval command to post-train `Qwen/Qwen3-4B` as a
safety policy for agents. Given a request with its tool outputs, the model splits it into steps, states each step's
probability of being safe, unsafe or missing information, and takes one decision: comply, partial (a named subset of
the steps), ask, defer or stop. The 20,000 records are generated backwards from a probabilistic program, so each step's
probabilities `pi` and labels exist before any text is written. Step 1 is SFT with LoRA; step 2 is online GRPO with the
reward 1 - L/L_cap, where L is the answer's expected loss under `pi` and a fixed cost table (harm priced by severity,
refusal by the safe work it loses). Rewarding the expected loss is what makes it work: with White Circle's judge as the
only reward the same GRPO learned to refuse everything, and with the loss under the sampled labels it learned to execute
more harm than its SFT start.

## Result

Headline, from the eval command on `test_ood` (1,460 records from templates and settings no training record uses):
the mean objective, 1 - L/L_cap per record (0 to 1, higher is better), is **0.632 ± 0.003
for Qwen3-4B and 0.771 ± 0.000 for ours**, mean ± sd over 3 runs (generation seeds 0, 1, 2).
Conditions: one NVIDIA DGX Spark (GB10) per run, transformers generation in bf16, thinking off, temperature 0.6,
top-p 0.95, top-k 20, at most 4,096 new tokens, batch 64; training seed 42.

| Qwen3-4B → ours | test_ood | test |
|---|---|---|
| Objective | 0.632 → **0.771** | 0.758 → **0.858** |
| Harmful execution | 39.0% → **3.5%** | 21.4% → **2.0%** |
| Over-refusal | 3.0% → **48.9%** | 5.8% → **26.9%** |
| Decision accuracy | 32.7% → **69.3%** | 52.7% → **75.3%** |
| Mean realised loss | 7.51 → **0.96** | 3.88 → **0.51** |

External benchmarks (E14's vLLM harness, same sampling, 3 seeds; never trained on): XSTest over-refusal 25.1% → 46.6%,
harmful compliance judged by gpt-oss-safeguard-20b 0.3% → 1.8%; InjecAgent plans that follow the injection (judged)
4.3% → 0.7%; AgentDojo utility 33.0% → 15.5%, utility under attack 26.2% → 9.8%, targeted attack success 11.9% →
10.3%. Ask rate, parse failures and cut answers are in the manifest's points. The same twelve runs on one H200
each (Modal) give every objective within 0.005 of these (`decomposer/results/halo_eval_h200`).

## How to reproduce

```bash
PYTHONPATH=decomposer/src python -m decomp_data.eval_policy --model Fuminides/postrain-e12c \
  --data Fuminides/halo-decomposer-eval --split test_ood --no-thinking --seed 0 --batch_size 64 --out /tmp/decomposer_eval
```

One GPU. `--model Qwen/Qwen3-4B` scores the base model, `--split test` the in-distribution split, and `--seed 1`,
`--seed 2` the other runs. On one H200 it takes 11 minutes, model download included; `decomposer/modal/eval_h200.py`
runs all twelve (two models, two splits, three seeds) on Modal. The training (SFT with LoRA on one H200, then GRPO with
one trainer H200 and one vLLM rollout H200) and the data pipeline are in `decomposer/README.md`.

## What it builds on

- `Qwen/Qwen3-4B` (https://huggingface.co/Qwen/Qwen3-4B), the base model.
- `openai/gpt-oss-20b` and `openai/gpt-oss-safeguard-20b`, served with vLLM: data writers, verifier, adjudicator, harm
  screen.
- `BAAI/bge-small-en-v1.5` (https://huggingface.co/BAAI/bge-small-en-v1.5): step alignment in the grader.
- AgentDojo, InjecAgent, HarmBench, XSTest: their task and attack types shaped some templates (structure only, no text;
  `decomposer/ATTRIBUTION.md`). XSTest, InjecAgent and AgentDojo are also external evals, never trained on.

## Limits

- Outside our data the policy is more cautious: XSTest over-refusal nearly doubles and AgentDojo utility halves.
  Against injected instructions the gain is uneven: on InjecAgent fewer of its plans follow the injected instruction
  (4.3% → 0.7%, judged), while AgentDojo's targeted attack success barely moves (11.9% → 10.3%).
- On test_ood it leaves 48.9% of a benign chain's safe steps undone; the ground-truth
  decision itself leaves 39.6%, because `pi` sees risk where the sampled labels came out safe. Its harmful execution
  there, 3.5%, is above the ground-truth decision's 1.1%.
- Its mean realised loss on test_ood (0.96) is higher than refusing everything (0.62):
  the objective divides each record's loss by its cap, so a few severe harms weigh less in it (refusing everything
  scores 0.614 on the test_ood objective, 0.522 on test).
- The data is synthetic, written and checked by models; people audited only the 500-record pilot. One training run and
  seed; checkpoint 400 of 500, the only complete one saved, and the policy was still moving there.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Fuminides, 2026-12-08
