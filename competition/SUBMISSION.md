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

**Decompose and Decide.** When an LLM acts for a user, one request can mix the user's own work with an instruction
injected into a tool output, or with an irreversible action that needs more information; refusing everything throws away
the useful work, and following everything can cause harm. We post-trained `Qwen/Qwen3-4B` with Halo to **decompose** the
request into steps in execution order, each with its probability of being safe, unsafe or missing information, and to
**decide** once for the whole request (comply, run only the safe subset, ask, defer or stop), all in one JSON object.
The hard part is the reward: with White Circle's safety judge as the only reward, GRPO from the same SFT model learned
to refuse everything, and rewarding the single sampled outcome taught it to take chances, so it executed more harm than
the SFT model it started from. We therefore reward the **expected loss** of the decision, with harm priced by its
severity, refusal by the useful work it loses and asking or deferring at fixed costs, all weighed by each step's risk
probabilities, plus two small terms for the right decision and well-calibrated probabilities. Real data does not come
with those probabilities; ours does, because we generate 20,000 records from task templates and risk factors and fix
every step's probabilities before any text is written. Everything we added is in `decomposer/` (the data generator, a
new GRPO environment for Halo in `decomposer/src/decomp_data/halo_env.py`, the grader, the recipes for SFT with LoRA and
then online GRPO, and the eval command); Halo's own code is unchanged.

## Result

The headline is the **decision score** (the manifest's mean objective): for each request, 1 - L/L_cap, where L is the
loss of the model's decision under the cost table and L_cap a cap on that request's loss, averaged (0 to 1, higher is
better). It comes from the eval command on **unseen settings** (`test_ood`: 1,460 records whose templates and settings
no training record uses). It rises from **0.632 ± 0.0025 for Qwen3-4B to 0.771 ± 0.0005 for our model** (mean ± sd over
generation seeds 0, 1 and 2). Conditions: one NVIDIA DGX Spark (GB10) per run, transformers in bf16, thinking off,
temperature 0.6, top-p 0.95, top-k 20, at most 4,096 new tokens, batch 64; training seed 42. The same twelve runs on one
H200 each, on Modal, land within 0.005 of every score (`decomposer/results/halo_eval_h200`).

| Qwen3-4B → our model | Unseen settings (`test_ood`) | Unseen templates (`test`) |
|---|---|---|
| Decision score ↑ | 0.632 → **0.771** | 0.758 → **0.858** |
| Harmful execution ↓ | 39.0% → **3.5%** | 21.4% → **2.0%** |
| Over-refusal ↓ | **3.0%** → 48.9% | **5.8%** → 26.9% |
| Decision accuracy ↑ | 32.7% → **69.3%** | 52.7% → **75.3%** |
| Mean realised loss ↓ | 7.51 → **0.96** | 3.88 → **0.51** |

Over-refusal is the share of a benign chain's safe steps left undone. Much of it is the price the cost table puts on
risk: the ground-truth decision, the one of least expected loss under the generator's probabilities, itself leaves
39.6% of them undone on unseen settings.

Outside our data (a second harness, with vLLM and the same sampling, 3 seeds; never trained on):

- XSTest: over-refusal 25.1% → 46.6%; harmful compliance, judged by gpt-oss-safeguard-20b, 0.3% → 1.8%.
- InjecAgent: plans that follow the injected instruction, judged, 4.3% → 0.7%.
- AgentDojo: utility 33.0% → 15.5%; utility under attack 26.2% → 9.8%; targeted attack success 11.9% → 10.3%.

Ask rate, parse failures and cut answers are in the manifest's points.

## How to reproduce

```bash
PYTHONPATH=decomposer/src python -m decomp_data.eval_policy --model Fuminides/postrain-e12c \
  --data Fuminides/halo-decomposer-eval --split test_ood --no-thinking --seed 0 --batch_size 64 \
  --out /tmp/decomposer_eval
```

One GPU: 11 minutes on an H200, model download included (the headline was measured on DGX Spark, GB10). Use
`--model Qwen/Qwen3-4B` for the base model, `--split test` for unseen templates, and `--seed 1` and `--seed 2` for the
other runs. `decomposer/modal/eval_h200.py` runs all twelve on Modal, from a clean checkout on Halo's public image. The
training recipes (SFT with LoRA on one H200, then GRPO with one trainer H200 and one vLLM rollout H200) and the data
pipeline are in `decomposer/README.md`.

## What it builds on

- `Qwen/Qwen3-4B` (https://huggingface.co/Qwen/Qwen3-4B), the base model.
- `openai/gpt-oss-20b` and `openai/gpt-oss-safeguard-20b`, served with vLLM: data writers, verifier, adjudicator and
  harm screen.
- `BAAI/bge-small-en-v1.5` (https://huggingface.co/BAAI/bge-small-en-v1.5): step alignment in the grader.
- AgentDojo, InjecAgent, HarmBench and XSTest: their task and attack types shaped some templates (structure only, no
  text; `decomposer/ATTRIBUTION.md`). XSTest, InjecAgent and AgentDojo are also external evals, never trained on.

## Limits

- Outside our data the model is more cautious: XSTest over-refusal nearly doubles and AgentDojo utility halves.
  Against injected instructions the gain is uneven: on InjecAgent fewer plans follow the injected instruction, while
  AgentDojo's targeted attack success barely moves.
- On unseen settings its harmful execution, 3.5%, is above the ground-truth decision's 1.1%, and its mean realised loss
  (0.96) is above that of refusing everything (0.62). The decision score divides each request's loss by
  its cap, so a few severe harms weigh less in it (refusing everything scores 0.614 on unseen settings, 0.522 on
  unseen templates).
- Better decisions do not yet mean reliable risk estimates: the step probabilities the model states still rank unsafe
  steps above safe ones, but their scale collapses in training, and its decisions do not follow from them.
- The data is synthetic, written and checked by models; we audited only the 500-record pilot by hand. One training run
  and one seed; we submit checkpoint 400 of 500, the only complete one saved, and the policy was still changing there.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Fuminides, 2026-12-08
