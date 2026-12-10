# The Halo decision environment (GRPO training and the eval command)

`src/decomp_data/halo_env.py` registers the Halo environment type `decomp_decision`: one turn, `POLICY_SYSTEM` as the
system turn, graded by `policy_score.score_output` against the record carried in the row's `answer` column. The
episode reward is `reward/objective` (1 − L / L_cap) plus `reward/decision_match` and `reward/brier_score`, each
times its weight in `environment_kwargs`. A White Circle term goes in the YAML `rewards:` list.

Everything here runs inside the Halo image, with this repo's `src/` and the image's `/workspace` (Halo's own
`scripts/`) on `PYTHONPATH`. The repo is mounted at `/repo` below.

## Data

```bash
decomp-data export-grpo --config configs/pilot.yaml   # <out_dir>/grpo/grpo_<split>.jsonl: id, category, prompt, answer
```

## Tests (CPU)

```bash
docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -e PYTHONPATH=/repo/src:/repo/tests \
  -v $PWD:/repo:ro -w /repo --entrypoint python halo:blackwell-1.3.0 \
  -m pytest -q -p no:cacheprovider tests/test_halo_env.py
```

## The eval command (the competition's `eval_command`)

The competition reruns one command on the public Halo image, which has no vLLM and installs nothing. So
`decomp_data.eval_policy` generates in-process with transformers and grades with `policy_score`, one seed per
call:

```bash
docker run --rm --gpus all --user $(id -u):$(id -g) -e HOME=/tmp -e PYTHONPATH=/repo/src -v $PWD:/repo:ro \
  -v $PWD/runs/out:/out -w /repo --entrypoint python halo:blackwell-1.3.0 -m decomp_data.eval_policy \
  --model Qwen/Qwen3-4B [--adapter <PEFT dir or Hub id>] --data <grpo_test.jsonl or Hub dataset id> \
  --no-thinking --seed 0 --out /out/seed0
```

It writes `answers.jsonl` and `summary.json` (DS-EV-05, overall and per category) and prints the headline as JSON.
Defaults: thinking off (`--no-thinking`, also written out in the command above), temperature 0.6, top-p 0.95,
top-k 20, 4096 new tokens, bge-small with `min_sim` 0.7. Thinking is off because the SFT data is written that way:
Halo renders each SFT example as the thinking-off prompt (an empty think block) followed by the answer, so with
thinking on a trained model would be scored on a prompt it was not trained on (found in an SFT rehearsal). GRPO must
sample in the same mode: set `rollout_thinking: false` in the GRPO config (Halo's default is true).

## Evaluation through Halo's runner

Against any OpenAI-compatible server (vLLM on `localhost:8000` here); `--env_kwargs` takes the environment options.

```bash
docker run --rm --network host --user $(id -u):$(id -g) -e HOME=/tmp -e HF_HUB_OFFLINE=1 \
  -e PYTHONPATH=/repo/src:/workspace -v $PWD:/repo:ro -v $PWD/runs/out:/out -v $PWD/runs/models:/models:ro \
  -w /workspace --entrypoint python halo:blackwell-1.3.0 /repo/scripts/halo/eval_decision.py \
  --env_type decomp_decision --dataset /out/grpo/grpo_test.jsonl --group_by category \
  --num_examples 0 --num_samples 3 --max_tokens 4096 \
  --base_url http://localhost:8000/v1 --model <served model> \
  --env_kwargs '{"embedder_model": "/models/bge-small-en-v1.5"}' \
  --output_path /out/results.json --save_trajectories /out/trajectories.jsonl
```

Halo's `success@k` counts rewards ≥ 1 and means nothing here; read `mean_reward`, or re-grade the trajectories
with `policy_score.summarise` for the DS-EV-05 metrics.

## Training (GRPO)

The environment section of the async GRPO config:

```yaml
environment_type: decomp_decision
rewards:
  - source: environment
  # - source: whitecircle     # logged and priced separately (DS-EV-02 c)
environment_kwargs:
  costs_path: /repo/configs/costs_v1.yaml
  embedder_model: /models/bge-small-en-v1.5   # local copy; actors load it on CPU at their first grade
  min_sim: 0.7          # tuned for bge-small on the pilot data; another embedder needs its own
  ask_min_sim: 0.7
  unmatched: executed   # a step the answer does not name counts as executed: declining must be explicit
  decision_match_weight: 0.1
  brier_weight: 0.1
```

Launch the wrapper in place of Halo's stock script (`scripts/training/grpo/environmental.py`); Ray actors inherit
`PYTHONPATH` from the trainer process on one node, and from `ray start` on several:

```bash
PYTHONPATH=/repo/src:/workspace torchrun --nproc_per_node=N /repo/scripts/halo/train_grpo_decision.py <config.yaml>
```

With `whitehalo launch`, a custom method is a script under `scripts/training/` of the Halo checkout given with
`--repo`: copy `train_grpo_decision.py` there and add `--mount <this repo>:/repo:ro --env PYTHONPATH=/repo/src:/workspace`.

On the one-GPU workstation used for these checks, everything up to the trainer (environment, grading, Halo's eval
runner against vLLM) is tested; the trainer needs the rollout server on a GPU of its own (NCCL weight sync), so it ran
on Hugging Face Jobs with two H200 (`recipes/e12_grpo/launch_grpo.sh`).
