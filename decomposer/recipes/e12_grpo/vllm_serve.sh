#!/bin/bash
# E12/E13 (hand-off tasks H025, H026), rollout-server job: Halo's vLLM image, the docker-compose.vllm.yml flags,
# serving $MODEL (the merged E11 model on the bucket mount). Stops once the trainer job writes $DONE; burrita's
# watchdog also cancels it if the trainer job ends without writing it.
set -u
MODEL=${MODEL:-/outputs/e11/merged}
DONE=${DONE:?}
date -u +start=%FT%T
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "prefix=${HF_NETWORK_GROUP_PREFIX:-} host=$(hostname) model=$MODEL"
vllm serve "$MODEL" \
  --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 \
  --dtype auto \
  --weight-transfer-config '{"backend": "nccl"}' \
  --moe-backend triton \
  --return-tokens-as-token-ids \
  --logprobs-mode processed_logprobs \
  --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser hermes &
PID=$!
while kill -0 $PID 2>/dev/null; do
  if [ -e "$DONE" ]; then echo "trainer done: stopping vLLM"; kill $PID; wait $PID; date -u +end=%FT%T; exit 0; fi
  sleep 20
done
wait $PID; rc=$?
date -u +end=%FT%T
exit $rc
