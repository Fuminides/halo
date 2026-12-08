"""Halo's async GRPO script (scripts/training/grpo/environmental.py) with `decomp_decision` registered (E12).

Launch it in place of the stock script, e.g. `torchrun --nproc_per_node=N scripts/halo/train_grpo_decision.py
<config.yaml>`, with this repo's src/ and the image's /workspace on PYTHONPATH (Ray actors inherit it); see
scripts/halo/README.md.
"""
from decomp_data.halo_env import register

register()

from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from scripts.training.grpo.environmental import main  # noqa: E402  (Halo's, under /workspace)

with_distributed_teardown(main)()
