#!/bin/bash
# Cancel the rollout-server job $1 once the trainer job $2 has left RUNNING (completed, failed, cancelled or timed
# out) and the server has not stopped by itself within 3 minutes, so no server bills $5/h on its own.
export PATH=~/mamba/envs/datasci/bin:~/datasci/bin:$PATH
V=$1; T=$2; ended=""
stage() { hf jobs inspect --format json "$1" 2>/dev/null | python3 -c 'import json, sys
d = json.load(sys.stdin); d = d[0] if isinstance(d, list) else d; s = d.get("status")
print(s.get("stage") if isinstance(s, dict) else s)' 2>/dev/null; }
while true; do
  ts=$(stage "$T"); vs=$(stage "$V")
  echo "$(date -u +%FT%T) trainer=$ts vllm=$vs"
  case "$vs" in COMPLETED|ERROR|CANCELED|CANCELLED|DELETED) echo "server ended"; exit 0;; esac
  case "$ts" in
    COMPLETED|ERROR|CANCELED|CANCELLED|DELETED|TIMEOUT) [ -z "$ended" ] && ended=$(date +%s)
       if [ $(( $(date +%s) - ended )) -gt 180 ]; then echo "trainer $ts for 3 min: cancelling $V"; hf jobs cancel "$V"; exit 0; fi;;
    *) ended="";;
  esac
  sleep 60
done
