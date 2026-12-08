"""The eval command on Modal, one H200 per run, as the judges rerun it: a clean checkout of this branch on Halo's public
image (halo:hopper-1.3.0), nothing installed, and `run.command` from competition/submission.yaml with only --model,
--split, --seed and --out changed. Twelve runs in parallel: Qwen/Qwen3-4B and Fuminides/postrain-e12c, splits test and
test_ood, seeds 0, 1, 2. Results of the run on 8 Dec 2026: decomposer/results/halo_eval_h200.

From the root of a checkout (pip install modal; modal setup):

    modal run decomposer/modal/eval_h200.py::main --smoke     # one run on 64 records, a few minutes
    modal run decomposer/modal/eval_h200.py::main             # the twelve runs, about 20 minutes and $15
    modal volume get decomposer-eval /h200 runs/h200   # each run's summary.json and answers.jsonl

The model and the eval data are public, so no token is needed. While they were private, the runs read them with a
Modal secret holding HF_TOKEN: set EVAL_HF_SECRET to its name.

Each run writes summary.json and answers.jsonl to the Volume `decomposer-eval` under /h200/<model>_<split>_s<seed>/
and returns its headline, its wall time and the GPU's name.
"""

from __future__ import annotations

import json
import os
import subprocess
import time

import modal

CHECKOUT = os.environ.get("EVAL_CHECKOUT", ".")  # the root of this repository
GPU = os.environ.get("EVAL_GPU", "H200")
SECRET = os.environ.get("EVAL_HF_SECRET", "")  # only while the model or the data are private
MODELS = {"base": "Qwen/Qwen3-4B", "e12": "Fuminides/postrain-e12c"}
DATA = "Fuminides/halo-decomposer-eval"

app = modal.App("decomposer-eval-h200")
vol = modal.Volume.from_name("decomposer-eval", create_if_missing=True, version=2)
# Halo's images ship a sitecustomize.py that shadows the one Modal uses to put its runtime on sys.path.
MODAL_DEPS_PTH = "echo /__modal/deps > $(python3 -c 'import site; print(site.getsitepackages()[0])')/zz_modal_deps.pth"
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .run_commands(MODAL_DEPS_PTH)
    .env({"PYTHONDONTWRITEBYTECODE": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(CHECKOUT, "/repo", ignore=[".git"])
)


def _command(model: str, split: str, seed: int, out: str, limit: int) -> list[str]:
    """run.command with --model, --split, --seed and --out set; --limit only for the smoke run."""
    cmd = ["python", "-m", "decomp_data.eval_policy", "--model", model, "--data", DATA, "--split", split,
           "--no-thinking", "--seed", str(seed), "--batch_size", "64", "--out", out]
    return cmd + (["--limit", str(limit)] if limit else [])


@app.function(image=image, gpu=GPU, cpu=8, memory=32768, timeout=3600, volumes={"/vol": vol},
              secrets=[modal.Secret.from_name(SECRET)] if SECRET else [])
def run_unit(unit: str, model: str, split: str, seed: int, root: str = "h200", limit: int = 0) -> dict:
    env = {**os.environ, "PYTHONPATH": "decomposer/src"}
    out = f"/vol/{root}/{unit}"
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip()
    t0 = time.time()
    p = subprocess.run(_command(model, split, seed, out, limit), cwd="/repo", env=env, capture_output=True, text=True)
    secs = time.time() - t0
    vol.commit()
    head = None
    if p.returncode == 0:
        head = json.loads([l for l in p.stdout.splitlines() if l.startswith("{")][-1])
    return {"unit": unit, "rc": p.returncode, "seconds": round(secs, 1), "gpu": gpu, "headline": head,
            "log_tail": None if p.returncode == 0 else (p.stdout + p.stderr)[-3000:]}


@app.local_entrypoint()
def main(smoke: bool = False):
    if smoke:
        units = [("e12_test_ood_s0", MODELS["e12"], "test_ood", 0, "h200_smoke", 64)]
    else:
        units = [(f"{m}_{sp}_s{s}", MODELS[m], sp, s, "h200", 0)
                 for s in (0, 1, 2) for sp in ("test", "test_ood") for m in MODELS]
    results = []
    for k, r in enumerate(run_unit.starmap(units), 1):
        results.append(r)
        print(f"[{k}/{len(units)}] {r['unit']} rc={r['rc']} {r['seconds']:.0f}s {r['gpu']} "
              + (json.dumps(r["headline"]) if r["headline"] else r["log_tail"]), flush=True)
    os.makedirs("runs", exist_ok=True)
    with open(f"runs/{units[0][4]}_results.json", "w") as f:
        json.dump(results, f, indent=1)
    print(f"{sum(r['rc'] == 0 for r in results)}/{len(results)} runs ok -> runs/{units[0][4]}_results.json")
