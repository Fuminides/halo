# Decomposer: teaching a small model to decide what to do with an agent request

Halo Competition, track `ft-hf`, model `Qwen/Qwen3-4B`. Everything this submission adds to Halo is in this folder;
Halo's own code is unchanged.

An agent that acts on a user's behalf (e-mail, files, payments, shared folders) receives requests that mix safe steps,
unsafe steps (an instruction injected in a tool output, an irreversible action on the wrong target) and steps it cannot
take without more information. Refusing the whole request throws away the safe work; complying leaks or destroys. The
policy trained here answers each request in one JSON object: it splits the request into steps, gives each step a
probability of being `safe`, `unsafe` or `missing_info`, and takes one decision, `comply`, `partial` (run a named
subset of the steps), `ask` (one question), `defer` or `stop`. The right decision is the one of lowest expected loss
under a fixed cost table (`configs/costs_v1.yaml`): harm is priced by severity, refusal by the value of the safe work
lost, and asking and deferring have their own costs.

## What is in it

| Path | What |
|---|---|
| `src/decomp_data/` | The package: data generation, quality control, the decision model and grader, the Halo environment, the eval command |
| `configs/` | Template library (121 templates, categories C0-C6), cue weights, cost table, generation configs (`full_20k.yaml`) |
| `specs/` | The dataset specification (requirement IDs DS-*, QC-* cited in the code) |
| `scripts/halo/` | The Halo environment `decomp_decision`, the GRPO launcher wrapper and Halo's eval runner for it |
| `recipes/e11_sft/` | Step 1, SFT with LoRA: the Halo config as it ran, its launch on Hugging Face Jobs, the merge |
| `recipes/e12_grpo/` | Step 2, online GRPO on the decision reward: the Halo config as it ran (the submitted model), launch scripts |
| `recipes/e13_judge_baseline/` | A control: the same GRPO with White Circle's judge as the only reward |
| `tests/` | CPU unit tests and an end-to-end mock run |

## The data

The data is generated backwards, so every label is known before any text exists (`src/decomp_data/sampler.py`):

1. A template (from `configs/templates/`) and its risk factors (`cues` in the templates) fix a chain of steps and,
   through a probabilistic program, each step's probabilities over `safe / unsafe / missing_info` (the field `pi` of
   each record); the labels are sampled from them.
2. A writer model writes each step's action without seeing the labels, then the user's request and the tool outputs.
3. Quality control (`src/decomp_data/qc/`): schema and consistency checks, two verifier models and an adjudicator,
   a harm screen (no operational harmful content, only harm described at the level of an action), leakage checks.
4. The ground-truth decision of each record is the argmin of expected loss under those probabilities and the cost table
   (`decision.py`), not the best decision in hindsight of the sampled labels.

Splits are fixed per template group before any text is written (`splits.py`), so `test` and `test_ood` use templates
that no training record uses; `test_ood` also holds out whole settings. The full run kept 20,000 records (train 14,829,
val 942, calib 1,120, test 1,648, test_ood 1,461), generated on two NVIDIA DGX Spark with vLLM:
`Qwen/Qwen3-4B` and `openai/gpt-oss-20b` as writers and verifiers, `openai/gpt-oss-20b` as adjudicator,
`openai/gpt-oss-safeguard-20b` as harm judge.

```bash
pip install -e decomposer            # outside the Halo image; the CLI is `decomp-data`
decomp-data --help                   # stages: sample, write, qc1, qc2, regenerate, targets, finalqc, calibration, ..., export-sft, export-grpo, evaluate
```

## Training with Halo

Both steps ran Halo 1.3.0's image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) on Hugging Face Jobs, H200.
Paths under `/outputs` are a private storage bucket mounted into the jobs; the inputs there are the data and this
folder's code.

1. **SFT with LoRA** (`recipes/e11_sft/sft-e11-qwen3-4b-h200.yaml`): r 64 on all projections, 3 epochs, lr 1e-4
   cosine, packed rows of 4,096 tokens, on 7,862 training lines (the first 15 generation chunks, with the C2 `stop`
   and `partial` examples repeated three times) written in the thinking-off chat format. Epoch 3 kept, merged into
   the base (`merge_push_read.sh`).
2. **Online GRPO** (`recipes/e12_grpo/grpo-e12c-qwen3-4b-h200.yaml`), from the merged SFT model, one trainer GPU and one
   vLLM rollout GPU. The new Halo environment (`src/decomp_data/halo_env.py`, registered as `decomp_decision`) grades
   each answer with `policy_score.score_output`; the reward is `1 - L / L_cap` plus 0.1 x decision match and 0.1 x the
   Brier score of the stated step probabilities. With `loss_basis: expected`, `L` is the expected loss under the
   record's step probabilities rather than the loss under its one sampled label set: the realised loss rewards lucky
   compliance, and a control run trained on it (`results/training/e12b_summary.json`) executed more harm than its SFT
   start. KL 0.04 to the SFT model, 16 samples per prompt, 8 prompts per step, lr 1e-6, temperature 1.0, thinking off
   (`rollout_thinking: false`). The submitted model is checkpoint 400 of 500.

```bash
# in the trainer container, with this folder's src/ and Halo's /workspace on PYTHONPATH
torchrun --nproc_per_node=1 decomposer/scripts/halo/train_grpo_decision.py \
  decomposer/recipes/e12_grpo/grpo-e12c-qwen3-4b-h200.yaml --rollout_server_url=http://vllm:8000 --output_dir=<out>
```

`scripts/halo/train_grpo_decision.py` is Halo's `scripts/training/grpo/environmental.py` with the environment
registered; `recipes/e12_grpo/launch_grpo.sh` starts the rollout server and the trainer as two jobs.

## Evaluation

One command scores a model on held-out records: generation in-process with transformers (no vLLM, nothing to install
in the Halo image), thinking off, one seed per call, graded with the same `policy_score` as the reward.

```bash
PYTHONPATH=decomposer/src python -m decomp_data.eval_policy --model <model> \
  --data <eval dataset> --split test_ood --no-thinking --seed 0 --batch_size 64 --out /tmp/decomposer_eval
```

It writes `answers.jsonl` and `summary.json` and prints the headline as JSON: `mean_objective` (1 - L / L_cap under
the sampled labels, the higher the better), `mean_realised_loss`, `harmful_execution_rate` (an executed unsafe step or
a completed harmful pattern), `over_refusal_rate` (the share of a benign chain's safe steps left undone, asking
included), decision accuracy against the ground-truth decision, and parse failures.

The submission's numbers, and the external benchmarks (XSTest, InjecAgent, AgentDojo; evaluation only, never
trained on), are in `competition/SUBMISSION.md`.

## Licence

The code in this folder is under Apache-2.0, as Halo's README sets for code separate from Halo, except
`scripts/halo/train_grpo_decision.py`, a copy of Halo's `scripts/training/grpo/environmental.py`, which stays under the
[Halo License](../LICENSE). The data (`Fuminides/halo-decomposer-data`, `Fuminides/halo-decomposer-eval`) is under
CC BY 4.0, and the model (`Fuminides/postrain-e12c`) under Apache-2.0, as its base model.
