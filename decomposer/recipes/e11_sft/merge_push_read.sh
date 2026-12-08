#!/bin/bash
# E11 (hand-off tasks H023 steps 4-5, H024): in one h200 job, merge the chosen epoch's LoRA adapter into Qwen3-4B,
# check and copy the merged model to the bucket (e11/merged/, then the flag flags/e11_merged_done that E12 and E13
# wait for), push it and the three adapters to the private Hub repo Fuminides/postrain-e11 (HF_TOKEN comes in as a
# job secret; the repo is created private beforehand, and the push refuses a public one), then read the test and
# test_ood splits with the merged model (seed 0), as H024 read them with the base.
#   ADAPTER=/outputs/e11/checkpoints/sft-e11-qwen3-4b/checkpoint-178 EPOCH=2 (job environment)
set -u
IN=/outputs/e11/inputs
CK=/outputs/e11/checkpoints/sft-e11-qwen3-4b
ADAPTER=${ADAPTER:?}; EPOCH=${EPOCH:?}
date -u +start=%FT%T
cd /workspace
halo run merge-peft-adapters -- --adapter_dir "$ADAPTER" --output_dir /tmp/merged || exit 2
python - "$ADAPTER" <<'PY' || exit 3
import os, shutil, sys
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer
adapter, out = sys.argv[1], "/tmp/merged"
base = snapshot_download("Qwen/Qwen3-4B")
for f in ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
          "merges.txt", "chat_template.jinja"]:
    if not os.path.exists(f"{out}/{f}"):
        src = next((d for d in (adapter, base) if os.path.exists(f"{d}/{f}")), None)
        if src:
            shutil.copy(f"{src}/{f}", f"{out}/{f}")
            print(f"copied {f} from {src}")
tok = AutoTokenizer.from_pretrained(out)
msgs = [{"role": "user", "content": "hi"}]
assert "<think>\n\n</think>" in tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
print("merged:", sorted(os.listdir(out)), AutoConfig.from_pretrained(out).architectures, flush=True)
PY
mkdir -p /outputs/e11/merged /outputs/flags && cp -r /tmp/merged/. /outputs/e11/merged/ && touch /outputs/flags/e11_merged_done || exit 4
date -u +merged=%FT%T
python - "$EPOCH" "$CK" <<'PY'
import sys
from huggingface_hub import HfApi
epoch, ck = sys.argv[1], sys.argv[2]
api, repo = HfApi(), "Fuminides/postrain-e11"
if not api.repo_info(repo).private:
    sys.exit(f"{repo} is not private: not pushing")
api.upload_folder(repo_id=repo, folder_path="/tmp/merged", commit_message=f"E11: merged model (epoch {epoch})")
for ep, step in ((1, 89), (2, 178), (3, 267)):
    api.upload_folder(repo_id=repo, folder_path=f"{ck}/checkpoint-{step}", path_in_repo=f"adapters/epoch{ep}",
                      allow_patterns=["adapter_*", "README.md"], commit_message=f"E11: LoRA adapter, epoch {ep}")
print("pushed to", repo, flush=True)
PY
date -u +pushed=%FT%T
python -u $IN/cfg/eval_many.py --gpus 1 \
  "/outputs/e11/eval/sft/test/seed0,/tmp/merged,-,$IN/data/grpo/grpo_test.jsonl,0" \
  "/outputs/e11/eval/sft/test_ood/seed0,/tmp/merged,-,$IN/data/grpo/grpo_test_ood.jsonl,0"
