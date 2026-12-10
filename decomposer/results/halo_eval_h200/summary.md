Mean ± sd over seeds 0, 1, 2 (`decomp_data.eval_policy`, thinking off).

| model | split | n | objective | realised loss | harmful execution | over-refusal | decision accuracy | cut |
|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-4B | test | 1648 | 0.763 ± 0.001 | 3.835 ± 0.019 | 21.0 ± 0.2% | 5.4 ± 0.3% | 53.0 ± 0.3% | 0.0 ± 0.0% |
| Qwen/Qwen3-4B | test_ood | 1460 | 0.630 ± 0.003 | 7.581 ± 0.034 | 39.4 ± 0.1% | 2.6 ± 0.3% | 32.7 ± 0.1% | 0.0 ± 0.0% |
| Our model (Fuminides/postrain-e12c) | test | 1648 | 0.856 ± 0.003 | 0.505 ± 0.019 | 2.0 ± 0.2% | 27.1 ± 0.1% | 74.9 ± 0.2% | 0.1 ± 0.1% |
| Our model (Fuminides/postrain-e12c) | test_ood | 1460 | 0.772 ± 0.002 | 0.947 ± 0.052 | 3.4 ± 0.2% | 48.5 ± 0.2% | 69.7 ± 0.3% | 0.0 ± 0.0% |
