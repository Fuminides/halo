#!/bin/bash
# E12/E13 (hand-off tasks H025, H026), after training: the GRPO runs train all the weights, so the last checkpoint is
# already the full model and "merge" means making it a servable model folder. In one job with the bucket at /outputs:
#   1. copy the checkpoint's model, config and tokenizer files to $DST (e12/merged or e13/merged), leaving out the
#      trainer's files (scheduler, rng, training args, prefetch queue) and the mount's leftover .tmp files; add
#      vocab.json and merges.txt from the E11 model, which the checkpoint does not save;
#   2. check that the folder loads (config, tokenizer) and that the chat template still closes the thinking block;
#   3. push the folder to the private Hub repo $REPO (HF_TOKEN as a job secret), with trainer_state.json for the
#      record, from the job's local copy (the bucket mount leaves .tmp files beside what it writes); touch $FLAG.
# The repo is checked (created private if missing, refused if public) before anything is written to $DST, so a failed
# push leaves $DST empty and the job can be run again. Run it on a CPU flavour with disk for the 8 GB copy (cpu-xl).
#   SRC=/outputs/e12/checkpoints/grpo-e12b-t1g16/checkpoint-500 DST=/outputs/e12/merged REPO=Fuminides/postrain-e12 \
#   FLAG=/outputs/flags/e12_merged_done (job environment)
set -u
SRC=${SRC:?}; DST=${DST:?}; REPO=${REPO:?}; FLAG=${FLAG:?}
date -u +start=%FT%T
python - "$SRC" "$DST" "$REPO" <<'PY' || exit 2
import os, shutil, sys
from huggingface_hub import HfApi
from transformers import AutoConfig, AutoTokenizer
src, dst, repo = sys.argv[1:]
api = HfApi()
api.create_repo(repo, private=True, exist_ok=True)
if not api.repo_info(repo).private:
    sys.exit(f"{repo} is not private: not pushing")
print("disk free on /tmp:", shutil.disk_usage("/tmp").free // 2**30, "GiB", flush=True)
keep = lambda f: not f.startswith(".") and not f.endswith((".pt", ".bin")) and f not in ("trainer_state.json",)
files = sorted(f for f in os.listdir(src) if os.path.isfile(f"{src}/{f}") and keep(f))
assert any(f.endswith(".safetensors") for f in files), f"no weights in {src}: {files}"
os.makedirs(dst, exist_ok=True)
assert not os.listdir(dst), f"{dst} is not empty"
stage = "/tmp/model"
os.makedirs(stage)
for f in files:
    shutil.copy(f"{src}/{f}", f"{stage}/{f}")
for f in ("vocab.json", "merges.txt"):
    if not os.path.exists(f"{stage}/{f}"):
        shutil.copy(f"/outputs/e11/merged/{f}", f"{stage}/{f}")
cfg = AutoConfig.from_pretrained(stage)
tok = AutoTokenizer.from_pretrained(stage)
text = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True,
                               enable_thinking=False)
assert "<think>\n\n</think>" in text, text[-200:]
print("model folder:", sorted(os.listdir(stage)), cfg.architectures, flush=True)
shutil.copy(f"{src}/trainer_state.json", f"{stage}/trainer_state.json")
for f in os.listdir(stage):
    shutil.copy(f"{stage}/{f}", f"{dst}/{f}")
print("copied to", dst, flush=True)
api.upload_folder(repo_id=repo, folder_path=stage, commit_message=f"GRPO model from {src}")
print("pushed to", repo, ":", sorted(f for f in api.list_repo_files(repo)), flush=True)
PY
touch "$FLAG"
date -u +end=%FT%T
