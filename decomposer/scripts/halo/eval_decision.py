"""Halo's eval_env.py with the `decomp_decision` environment registered (E14, and E12 smoke tests).

Run inside the Halo image with this repo's src/ and the image's /workspace on PYTHONPATH; see
scripts/halo/README.md. Arguments are eval_env.py's (`--env_type decomp_decision --dataset <grpo_test.jsonl> ...`).
"""
from decomp_data.halo_env import register

register()

from scripts.environments.inference.eval_env import main  # noqa: E402  (Halo's, under /workspace)

main()
