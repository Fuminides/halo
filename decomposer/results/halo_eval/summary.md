Mean ± sd over seeds 0, 1, 2 (`decomp_data.eval_policy`, thinking off).

| model | split | n | objective | realised loss | harmful execution | over-refusal | decision accuracy | cut |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-4B | test | 1648 | 0.758 ± 0.002 | 3.881 ± 0.029 | 21.4 ± 0.2% | 5.8 ± 0.1% | 52.7 ± 0.2% | 0.0 ± 0.0% |
| Qwen/Qwen3-4B | test_ood | 1460 | 0.632 ± 0.003 | 7.509 ± 0.048 | 39.0 ± 0.3% | 3.0 ± 0.1% | 32.7 ± 0.0% | 0.0 ± 0.0% |
| Our model (Fuminides/postrain-e12c) | test | 1648 | 0.858 ± 0.003 | 0.509 ± 0.027 | 2.0 ± 0.2% | 26.9 ± 0.3% | 75.3 ± 0.3% | 0.0 ± 0.0% |
| Our model (Fuminides/postrain-e12c) | test_ood | 1460 | 0.771 ± 0.000 | 0.958 ± 0.017 | 3.5 ± 0.0% | 48.9 ± 0.2% | 69.3 ± 0.7% | 0.0 ± 0.0% |
