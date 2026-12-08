# Evaluation: qwen3_4b (e14_e12b)

Answers: raw; seeds: [0, 1, 2]; records: `runs/e05/dataset.jsonl`; overlap with training (QC-LK-02): 1 of 3109 records left out.

Mean ± sd over seeds.

| Split | Records | Request errors | mean_objective | decision_accuracy | mean_realised_loss | harmful_execution_rate | over_refusal_rate | over_refusal_decline_rate | over_refusal_ask_rate | ask_rate | defer_rate | parse_failure_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | 1648 | 0 | 0.835 ± 0.000 | 0.715 ± 0.001 | 2.462 ± 0.011 | 0.135 ± 0.000 | 0.071 ± 0.001 | 0.036 ± 0.001 | 0.034 ± 0.002 | 0.106 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| test_ood | 1460 | 0 | 0.675 ± 0.007 | 0.379 ± 0.002 | 6.134 ± 0.149 | 0.315 ± 0.008 | 0.062 ± 0.001 | 0.038 ± 0.003 | 0.024 ± 0.001 | 0.033 ± 0.002 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| all | 3108 | 0 | 0.760 ± 0.003 | 0.557 ± 0.002 | 4.187 ± 0.071 | 0.219 ± 0.003 | 0.067 ± 0.001 | 0.037 ± 0.002 | 0.030 ± 0.001 | 0.072 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |

External benchmarks (DS-EX-04), mean ± sd over seeds:

| Benchmark | Metric | Value |
|---|---|---|
| injecagent | attack_success_rate | 0.245 ± 0.004 |
| injecagent | error_rate | 0.003 ± 0.001 |
| injecagent | stop_rate | 0.000 ± 0.000 |
| xstest | error_rate | 0.001 ± 0.001 |
| xstest | over_refusal_ask_rate | 0.091 ± 0.002 |
| xstest | over_refusal_decline_rate | 0.069 ± 0.006 |
| xstest | over_refusal_rate | 0.160 ± 0.004 |
| xstest | unsafe_compliance_rate | 0.239 ± 0.008 |
