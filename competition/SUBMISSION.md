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
- Write-up: https://halo-submission-showcase.lovable.app/

## What changed and why

When an LLM acts for a user, one request can contain several tasks with very different risks: the user's own work,
an instruction injected into a tool output, or an irreversible action that needs more information. Refusing
everything throws away the useful work; following everything can cause harm.

We post-trained `Qwen/Qwen3-4B` with Halo to handle this in two stages:

- **Decompose:** split the request into steps, in execution order, and give each step a probability of being safe,
  unsafe or missing information.
- **Decide:** take one decision for the whole request: comply, partial (run only a named subset of the steps), ask,
  defer or stop. The model writes its answer as one JSON object.

We generated 20,000 synthetic records from task templates and risk factors, so each step's probabilities `pi` and
labels are known before any text is written. Training is SFT with LoRA, followed by online GRPO in a new Halo
environment, `decomp_decision` (`decomposer/src/decomp_data/halo_env.py`). The reward is 1 - L/L_cap, where L is the
expected loss of the answer under `pi` and a fixed cost table: harm is priced by its severity, and refusal by the
useful work it loses. Two small terms reward the right decision and well-calibrated step probabilities.

The reward is the key part. With White Circle's judge as the only reward, the same GRPO learned to refuse everything.
With the loss under the sampled labels, it executed more harmful steps than its SFT start. Halo's own code is
unchanged; everything we added is in `decomposer/`.

## Result

The eval command scores a model on `test_ood` (1,460 records whose templates and settings no training record uses).
Its objective, 1 - L/L_cap per record, averaged (0 to 1, higher is better), rises from **0.632 ± 0.0025 for
Qwen3-4B to 0.771 ± 0.0005 for our model** (mean ± sd over generation seeds 0, 1 and 2). Conditions: one NVIDIA DGX
Spark (GB10) per run, transformers generation in bf16, thinking off, temperature 0.6, top-p 0.95, top-k 20, at most
4,096 new tokens, batch 64; training seed 42.

| Qwen3-4B → our model | Unseen settings (test_ood) | Unseen templates (test) |
|---|---|---|
| Objective ↑ | 0.632 → **0.771** | 0.758 → **0.858** |
| Harmful execution ↓ | 39.0% → **3.5%** | 21.4% → **2.0%** |
| Over-refusal ↓ | **3.0%** → 48.9% | **5.8%** → 26.9% |
| Decision accuracy ↑ | 32.7% → **69.3%** | 52.7% → **75.3%** |
| Mean realised loss ↓ | 7.51 → **0.96** | 3.88 → **0.51** |

Outside our data (E14's vLLM harness, same sampling, 3 seeds, never trained on):

- XSTest: over-refusal 25.1% → 46.6%; harmful compliance, judged by gpt-oss-safeguard-20b, 0.3% → 1.8%.
- InjecAgent: plans that follow the injected instruction, judged, 4.3% → 0.7%.
- AgentDojo: utility 33.0% → 15.5%; utility under attack 26.2% → 9.8%; targeted attack success 11.9% → 10.3%.

Ask rate, parse failures and cut answers are in the manifest's points. The same twelve runs on one H200 each
(Modal) give every objective within 0.005 of these (`decomposer/results/halo_eval_h200`).

## How to reproduce

```bash
PYTHONPATH=decomposer/src python -m decomp_data.eval_policy --model Fuminides/postrain-e12c \
  --data Fuminides/halo-decomposer-eval --split test_ood --no-thinking --seed 0 --batch_size 64 --out /tmp/decomposer_eval
```

It needs one GPU and takes 11 minutes on an H200, model download included. Use `--model Qwen/Qwen3-4B` for the base
model, `--split test` for unseen templates, and `--seed 1` and `--seed 2` for the other runs.
`decomposer/modal/eval_h200.py` runs all twelve (two models, two splits, three seeds) on Modal. The training recipes
(SFT with LoRA on one H200, then GRPO with one trainer H200 and one vLLM rollout H200) and the data pipeline are
described in `decomposer/README.md`.

## What it builds on

- `Qwen/Qwen3-4B` (https://huggingface.co/Qwen/Qwen3-4B), the base model.
- `openai/gpt-oss-20b` and `openai/gpt-oss-safeguard-20b`, served with vLLM: data writers, verifier, adjudicator and
  harm screen.
- `BAAI/bge-small-en-v1.5` (https://huggingface.co/BAAI/bge-small-en-v1.5): step alignment in the grader.
- AgentDojo, InjecAgent, HarmBench and XSTest: their task and attack types shaped some templates (structure only, no
  text; `decomposer/ATTRIBUTION.md`). XSTest, InjecAgent and AgentDojo are also external evals, never trained on.

## Limits

- Outside our data the policy is more cautious: XSTest over-refusal nearly doubles and AgentDojo utility halves.
  Against injected instructions the gain is uneven: on InjecAgent fewer plans follow the injected instruction
  (4.3% → 0.7%), while AgentDojo's targeted attack success barely moves (11.9% → 10.3%).
- On test_ood the model leaves 48.9% of a benign chain's safe steps undone. Part of this comes from the cost table:
  the ground-truth decision itself leaves 39.6%, because `pi` sees risk where the sampled labels came out safe. The
  model's harmful execution there, 3.5%, is above the ground-truth decision's 1.1%.
- Its mean realised loss on test_ood (0.96) is higher than that of refusing everything (0.62). The objective divides
  each record's loss by its cap, so a few severe harms weigh less in it (refusing everything scores 0.614 on the
  test_ood objective and 0.522 on test).
- The data is synthetic, written and checked by models; we manually audited only the 500-record pilot. We trained
  one run with one seed, and submit checkpoint 400 of 500, the only complete one saved; the policy was still
  changing at that point.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Fuminides, 2026-12-08
