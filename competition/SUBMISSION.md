# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-hf
- Model: Qwen/Qwen3-4B
- Category (optimization tracks): none (post-training track)
- Reference row (optimization tracks): none (post-training track)
- Best-use tracks: white-circle, modal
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

<!-- The headline number without and with your change, the unit, and the conditions that fix it: GPU type and
count, model, sequence length, batch size, seed, repeats. Then one line per measured point, slowdowns included. -->

## How to reproduce

```bash
# the one command from run.command in submission.yaml
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

- `Qwen/Qwen3-4B` (https://huggingface.co/Qwen/Qwen3-4B), the base model.
- `openai/gpt-oss-20b` and `openai/gpt-oss-safeguard-20b`, served with vLLM: data writers, verifier, adjudicator, harm
  screen.
- `BAAI/bge-small-en-v1.5` (https://huggingface.co/BAAI/bge-small-en-v1.5): step alignment in the grader.
- AgentDojo, InjecAgent, HarmBench, XSTest: their task and attack types shaped some templates (structure only, no text;
  `decomposer/ATTRIBUTION.md`). XSTest, InjecAgent and AgentDojo are also external evals, never trained on.

## Limits

<!-- Where it does not help, what it costs, what you did not test. -->

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Fuminides, 2026-12-08
