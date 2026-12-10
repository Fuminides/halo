# The eval command on H200 (Modal)

The twelve runs behind the headline, rerun on 8 Dec 2026 on Modal with one NVIDIA H200 per run: `Qwen/Qwen3-4B` and
`Fuminides/postrain-e12c`, splits `test` and `test_ood`, generation seeds 0, 1 and 2. Each run is the manifest's
`run.command` with only `--model`, `--split`, `--seed` and `--out` changed, from a clean checkout of this branch
(commit 384bc876) on Halo's public image `halo:hopper-1.3.0`. Nothing was installed; one path file was added so that
Modal's own runtime loads. The app is `decomposer/modal/eval_h200.py` (the run used it with a token secret, as the
model and the data were still private then).

`summary.md` and `summary.json` hold the means and sds over the three seeds. The headline in the manifest was measured
on NVIDIA DGX Spark (GB10), in `../halo_eval`. Every objective here is within 0.005 of it, and every rate within half a
point:

| Objective, H200 (GB10) | test | test_ood |
|---|---|---|
| Qwen3-4B | 0.763 (0.758) | 0.630 (0.632) |
| Ours | 0.856 (0.858) | 0.772 (0.771) |

Wall time of the eval command on one H200, model download included, in seconds:

| run | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| Qwen3-4B, test | 781 | 848 | 776 |
| Qwen3-4B, test_ood | 540 | 665 | 525 |
| Ours, test | 1039 | 831 | 1039 |
| Ours, test_ood | 613 | 594 | 586 |

`run.command` (ours, `test_ood`, seed 0) took 613 s, so `run.minutes` is 11. The twelve runs ran in parallel in 20
minutes of wall time, and Modal billed $15.39 for them and a 64-record smoke run.

On 10 Dec, with the model and the data public, the same app's smoke run (our model, `test_ood`, seed 0, 64 records)
ran from a clean clone of the public fork with no Hugging Face token set: exit code 0, 119 s on one H200, $0.21.
The command:

```bash
modal run decomposer/modal/eval_h200.py::main --smoke
```
