#!/bin/bash
# E11 (hand-off task H023): LoRA SFT of Qwen3-4B, 3 epochs, one H200 on Hugging Face Jobs. Run on burrita (logged in
# to the Hub as the user). Inputs: hf://buckets/Fuminides/postrain-runs/e11/inputs (private), synced from
# runs/h023/inputs. Adapters are saved each epoch to /outputs/e11/checkpoints/ (the job's disk is deleted at exit).
# The 2 h timeout is also the spending stop: 2 h of h200 is $10 of H023's $15.
set -eu
BUCKET=hf://buckets/Fuminides/postrain-runs
YAML=/outputs/e11/inputs/cfg/sft-e11-qwen3-4b-h200.yaml
export PATH=~/datasci/bin:$PATH
hf jobs run --detach --name e11-sft --flavor h200 --timeout 2h \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v "$BUCKET:/outputs" \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- \
  bash -lc "date -u +start=%FT%T; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; cd /workspace && halo launch sft $YAML; rc=\$?; ls -la /outputs/e11/checkpoints/sft-e11-qwen3-4b; date -u +end=%FT%T; exit \$rc"
