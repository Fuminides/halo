#!/bin/bash
# E12/E13 (hand-off tasks H025, H026): launch the rollout-server job and the trainer job in one Hugging Face Jobs
# network group, then a watchdog that cancels the server if the trainer job ends first. Run on the Mac (burrita until
# 7 Dec; it is gone for the rest of the project).
#   RUN=e12 CFG=/outputs/e12/inputs/cfg/grpo-e12-qwen3-4b-h200.yaml OUT=/outputs/e12/checkpoints/grpo-e12 \
#     TIMEOUT=12h bash launch_grpo.sh
# MODEL: what vLLM serves (default the merged E11 model). EXTRA: trainer arguments after the config. SECRET: the
# name of an environment variable of this shell to pass to the trainer job only as an HF Jobs secret (E13's key).
# WC_PACE: the arguments of E13's wc_pace.install(...) (see wc_pace.py and trainer.sh), e.g. WC_PACE="8, drop_system=True":
# 8 events per second for the whole trainer container, system turn left out of the judged events.
# IN: where the trainer finds the repo code (trainer.sh's default: /outputs/e11/inputs; H027: /outputs/e12c/inputs).
# TIMEOUT is also the spending stop: the pair costs $10/h.
# SECRET may name several variables, separated by spaces (e12j: "WHITECIRCLE_API_KEY HF_TOKEN").
# TRAINER_SH: the trainer job's script (default trainer.sh in $SCRIPTS; e12j: h029/trainer_flush.sh, which waits for
# the last checkpoint to reach the bucket).
set -eu
RUN=${RUN:?}; CFG=${CFG:?}; OUT=${OUT:?}; TIMEOUT=${TIMEOUT:?}
MODEL=${MODEL:-/outputs/e11/merged}; EXTRA=${EXTRA:-}; SECRET=${SECRET:-}
DONE=/outputs/flags/$RUN-$(date -u +%m%d%H%M)_done
BUCKET=hf://buckets/Fuminides/postrain-runs
SCRIPTS=/outputs/e12/inputs/cfg
TRAINER_SH=${TRAINER_SH:-$SCRIPTS/trainer.sh}
SECRET_ARGS=""; for s in $SECRET; do SECRET_ARGS="$SECRET_ARGS -s $s"; done
LOGS=${LOGS:-$HOME/Documents/GitHub/postrain_hackathon/runs/h025/logs}
export PATH=~/mamba/envs/datasci/bin:$PATH
mkdir -p $LOGS
V=$(hf jobs run --detach --name "$RUN-vllm" --flavor h200 --timeout "$TIMEOUT" \
  --network-group "$RUN" --network-alias vllm \
  -e VLLM_SERVER_DEV_MODE=1 -e NCCL_IB_DISABLE=1 -e NCCL_NET=Socket -e NCCL_DEBUG=WARN \
  -e MODEL="$MODEL" -e DONE="$DONE" \
  -v "$BUCKET:/outputs" \
  public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -- bash $SCRIPTS/vllm_serve.sh 2>&1 | tee -a "$LOGS/launch_raw_$RUN.log" | grep -xE "[0-9a-f]{24}" | head -1)
T=$(hf jobs run --detach --name "$RUN-trainer" --flavor h200 --timeout "$TIMEOUT" \
  --network-group "$RUN" --network-alias trainer $SECRET_ARGS ${WC_PACE:+-e WC_PACE="$WC_PACE"} ${IN:+-e IN="$IN"} \
  -e DONE="$DONE" -e CFG="$CFG" -e OUT="$OUT" -e EXTRA="$EXTRA" \
  -v "$BUCKET:/outputs" \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- bash $TRAINER_SH 2>&1 | tee -a "$LOGS/launch_raw_$RUN.log" | grep -xE "[0-9a-f]{24}" | head -1)
echo "run=$RUN vllm=$V trainer=$T done=$DONE"
[ -n "$V" ] && [ -n "$T" ] || { echo "launch failed:"; grep -iE "error|required|insufficient" "$LOGS/launch_raw_$RUN.log" | tail -4; [ -n "$V" ] && hf jobs cancel "$V"; exit 1; }
nohup caffeinate -i bash "$(dirname "$0")/watchdog.sh" "$V" "$T" > "$LOGS/watchdog_$RUN.log" 2>&1 &
