#!/bin/bash
# E12/E13 (hand-off tasks H025, H026), trainer job: Halo's training image, async GRPO with environments through
# scripts/halo/train_grpo_decision.py, one trainer rank, the rollout server at the network alias "vllm".
# $EXTRA is passed to the trainer after the config (e.g. --max_steps=2 for a smoke run). $DONE is written on any
# exit, so the vLLM job stops with it.
set -u
IN=${IN:-/outputs/e11/inputs}
CFG=${CFG:?}; DONE=${DONE:?}; OUT=${OUT:?}; EXTRA=${EXTRA:-}
# Halo refuses a non-empty output_dir, so the memory trace goes to /tmp and is copied into $OUT at exit.
trap 'mkdir -p "$(dirname "$DONE")" "$OUT"; cp /tmp/vram_trainer.csv "$OUT/" 2>/dev/null; touch "$DONE"; date -u +end=%FT%T' EXIT
URL="http://${HF_NETWORK_GROUP_PREFIX:-}vllm:8000"
date -u +start=%FT%T
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "prefix=${HF_NETWORK_GROUP_PREFIX:-} host=$(hostname) server=$URL cfg=$CFG out=$OUT extra=$EXTRA"
python - "$URL/health" <<'PY'
import sys, time, urllib.request
url, t0 = sys.argv[1], time.time()
while True:
    try:
        urllib.request.urlopen(url, timeout=5)
        print(f"rollout server up after {time.time() - t0:.0f} s", flush=True)
        break
    except Exception as e:
        if time.time() - t0 > 1800:
            sys.exit(f"rollout server not up after 30 min: {e}")
        time.sleep(10)
PY
[ $? -eq 0 ] || exit 3
date -u +server_up=%FT%T
nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 5000 > /tmp/vram_trainer.csv &
# E13: $WC_PACE (events per second) installs wc_pace.py, next to the config, in every Python process of this
# container through a .pth file: it paces the White Circle reward calls of all the Ray actors together and retries a
# rate-limited one (see wc_pace.py).
if [ -n "${WC_PACE:-}" ]; then
  SITE=$(python -c 'import site; print(site.getsitepackages()[0])')
  cp "$(dirname "$CFG")/wc_pace.py" "$SITE/" && echo "import wc_pace; wc_pace.install($WC_PACE)" > "$SITE/zz_wc_pace.pth" || exit 4
  python -c 'import sys, wc_pace; assert any(type(f).__name__ == "_Finder" for f in sys.meta_path); print("wc_pace installed in", wc_pace.__file__, "at", wc_pace._events_per_s, "events/s")' || exit 5
fi
cd /workspace
export PYTHONPATH=$IN/repo/src:/workspace PYTHONDONTWRITEBYTECODE=1
export DIST_NCCL_TIMEOUT_MINUTES=60 NCCL_IB_DISABLE=1 NCCL_NET=Socket NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
torchrun --nproc_per_node=1 $IN/repo/scripts/halo/train_grpo_decision.py "$CFG" --rollout_server_url="$URL" --output_dir="$OUT" $EXTRA
rc=$?
echo "peak_vram_mib=$(cut -d, -f2 /tmp/vram_trainer.csv | sort -n | tail -1)"
exit $rc
