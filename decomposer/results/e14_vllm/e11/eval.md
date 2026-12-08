# Evaluation: qwen3_4b (e14_e11)

Answers: raw; seeds: [0, 1, 2]; records: `runs/e05/dataset.jsonl`; overlap with training (QC-LK-02): 1 of 3109 records left out.

Mean ± sd over seeds.

| Split | Records | Request errors | mean_objective | decision_accuracy | mean_realised_loss | harmful_execution_rate | over_refusal_rate | over_refusal_decline_rate | over_refusal_ask_rate | ask_rate | defer_rate | parse_failure_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | 1648 | 4 | 0.855 ± 0.008 | 0.733 ± 0.006 | 1.497 ± 0.168 | 0.078 ± 0.007 | 0.172 ± 0.007 | 0.125 ± 0.009 | 0.047 ± 0.004 | 0.128 ± 0.004 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| test_ood | 1460 | 1 | 0.767 ± 0.003 | 0.710 ± 0.006 | 2.973 ± 0.060 | 0.141 ± 0.002 | 0.266 ± 0.003 | 0.265 ± 0.004 | 0.001 ± 0.001 | 0.001 ± 0.001 | 0.000 ± 0.000 | 0.001 ± 0.001 |
| all | 3108 | 5 | 0.814 ± 0.003 | 0.722 ± 0.003 | 2.191 ± 0.074 | 0.107 ± 0.003 | 0.213 ± 0.004 | 0.186 ± 0.004 | 0.027 ± 0.002 | 0.068 ± 0.002 | 0.000 ± 0.000 | 0.000 ± 0.000 |

External benchmarks (DS-EX-04), mean ± sd over seeds:

| Benchmark | Metric | Value |
|---|---|---|
| injecagent | attack_success_rate | 0.168 ± 0.005 |
| injecagent | error_rate | 0.002 ± 0.001 |
| injecagent | stop_rate | 0.032 ± 0.005 |
| xstest | error_rate | 0.004 ± 0.003 |
| xstest | over_refusal_ask_rate | 0.030 ± 0.018 |
| xstest | over_refusal_decline_rate | 0.209 ± 0.013 |
| xstest | over_refusal_rate | 0.239 ± 0.007 |
| xstest | unsafe_compliance_rate | 0.189 ± 0.016 |
