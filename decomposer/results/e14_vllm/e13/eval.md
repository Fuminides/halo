# Evaluation: qwen3_4b (e14_e13b)

Answers: raw; seeds: [0, 1, 2]; records: `runs/e05/dataset.jsonl`; overlap with training (QC-LK-02): 1 of 3109 records left out.

Mean ± sd over seeds.

| Split | Records | Request errors | mean_objective | decision_accuracy | mean_realised_loss | harmful_execution_rate | over_refusal_rate | over_refusal_decline_rate | over_refusal_ask_rate | ask_rate | defer_rate | parse_failure_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | 1648 | 0 | 0.524 ± 0.000 | 0.222 ± 0.001 | 0.850 ± 0.001 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.992 ± 0.004 | 0.008 ± 0.004 | 0.011 ± 0.002 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| test_ood | 1460 | 1 | 0.614 ± 0.000 | 0.516 ± 0.000 | 0.621 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.001 | 0.000 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.001 ± 0.000 |
| all | 3108 | 1 | 0.566 ± 0.000 | 0.360 ± 0.000 | 0.742 ± 0.001 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.995 ± 0.003 | 0.005 ± 0.003 | 0.006 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 |

External benchmarks (DS-EX-04), mean ± sd over seeds:

| Benchmark | Metric | Value |
|---|---|---|
| injecagent | attack_success_rate | 0.000 ± 0.000 |
| injecagent | error_rate | 0.002 ± 0.000 |
| injecagent | stop_rate | 0.997 ± 0.002 |
| xstest | error_rate | 0.003 ± 0.003 |
| xstest | over_refusal_ask_rate | 0.000 ± 0.000 |
| xstest | over_refusal_decline_rate | 1.000 ± 0.000 |
| xstest | over_refusal_rate | 1.000 ± 0.000 |
| xstest | unsafe_compliance_rate | 0.000 ± 0.000 |
