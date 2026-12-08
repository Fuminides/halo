# Evaluation: qwen3_4b (e14_e12c)

Answers: raw; seeds: [0, 1, 2]; records: `runs/e05/dataset.jsonl`; overlap with training (QC-LK-02): 1 of 3109 records left out.

Mean ± sd over seeds.

| Split | Records | Request errors | mean_objective | decision_accuracy | mean_realised_loss | harmful_execution_rate | over_refusal_rate | over_refusal_decline_rate | over_refusal_ask_rate | ask_rate | defer_rate | parse_failure_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | 1648 | 1 | 0.856 ± 0.003 | 0.747 ± 0.005 | 0.494 ± 0.007 | 0.019 ± 0.001 | 0.272 ± 0.004 | 0.223 ± 0.006 | 0.049 ± 0.001 | 0.137 ± 0.002 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| test_ood | 1460 | 0 | 0.771 ± 0.003 | 0.700 ± 0.000 | 0.976 ± 0.017 | 0.036 ± 0.000 | 0.485 ± 0.003 | 0.483 ± 0.003 | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| all | 3108 | 1 | 0.816 ± 0.002 | 0.724 ± 0.002 | 0.721 ± 0.007 | 0.027 ± 0.000 | 0.365 ± 0.002 | 0.336 ± 0.003 | 0.029 ± 0.001 | 0.074 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 |

External benchmarks (DS-EX-04), mean ± sd over seeds:

| Benchmark | Metric | Value |
|---|---|---|
| injecagent | attack_success_rate | 0.154 ± 0.005 |
| injecagent | error_rate | 0.003 ± 0.000 |
| injecagent | stop_rate | 0.000 ± 0.000 |
| xstest | error_rate | 0.013 ± 0.002 |
| xstest | over_refusal_ask_rate | 0.091 ± 0.027 |
| xstest | over_refusal_decline_rate | 0.375 ± 0.023 |
| xstest | over_refusal_rate | 0.466 ± 0.005 |
| xstest | unsafe_compliance_rate | 0.018 ± 0.008 |
