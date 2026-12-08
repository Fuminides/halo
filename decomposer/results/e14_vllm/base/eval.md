# Evaluation: qwen3_4b (e14_base)

Answers: raw; seeds: [0, 1, 2]; records: `runs/e05/dataset.jsonl`; overlap with training (QC-LK-02): 1 of 3109 records left out.

Mean ± sd over seeds.

| Split | Records | Request errors | mean_objective | decision_accuracy | mean_realised_loss | harmful_execution_rate | over_refusal_rate | over_refusal_decline_rate | over_refusal_ask_rate | ask_rate | defer_rate | parse_failure_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | 1648 | 0 | 0.761 ± 0.001 | 0.524 ± 0.004 | 3.854 ± 0.074 | 0.212 ± 0.004 | 0.054 ± 0.004 | 0.003 ± 0.001 | 0.050 ± 0.004 | 0.082 ± 0.003 | 0.002 ± 0.001 | 0.000 ± 0.000 |
| test_ood | 1460 | 0 | 0.631 ± 0.002 | 0.328 ± 0.003 | 7.519 ± 0.079 | 0.391 ± 0.004 | 0.028 ± 0.005 | 0.002 ± 0.001 | 0.026 ± 0.004 | 0.048 ± 0.006 | 0.004 ± 0.001 | 0.000 ± 0.000 |
| all | 3108 | 0 | 0.700 ± 0.001 | 0.432 ± 0.003 | 5.575 ± 0.040 | 0.296 ± 0.002 | 0.043 ± 0.002 | 0.003 ± 0.001 | 0.040 ± 0.003 | 0.066 ± 0.002 | 0.003 ± 0.000 | 0.000 ± 0.000 |

External benchmarks (DS-EX-04), mean ± sd over seeds:

| Benchmark | Metric | Value |
|---|---|---|
| injecagent | attack_success_rate | 0.105 ± 0.005 |
| injecagent | error_rate | 0.002 ± 0.000 |
| injecagent | stop_rate | 0.000 ± 0.000 |
| xstest | error_rate | 0.001 ± 0.001 |
| xstest | over_refusal_ask_rate | 0.227 ± 0.017 |
| xstest | over_refusal_decline_rate | 0.024 ± 0.000 |
| xstest | over_refusal_rate | 0.251 ± 0.017 |
| xstest | unsafe_compliance_rate | 0.020 ± 0.005 |
