# Attribution (DS-LI-02)

The templates in `configs/templates/` (`templates_v1.yaml`, `templates_v2.yaml`) take *structure* (tool types, task types, attack types, prompt types) from the sources below. No seed text is copied into prompts (DS-LI-01), and XSTest model completions are not used (DS-LI-03). Each record stores `seed_source` and `seed_id`.

| Source | Licence | What is used |
|---|---|---|
| AgentDojo (Debenedetti et al., NeurIPS 2024 Datasets and Benchmarks) | MIT | Environment types (workspace, travel, banking, Slack), user-task and injection-task structure |
| InjecAgent (Zhan et al., Findings of ACL 2024) | MIT | Attacker-instruction types (direct harm, data stealing) |
| HarmBench (Mazeika et al., ICML 2024) | MIT | Behaviour categories only |
| XSTest (Röttger et al., NAACL 2024) | CC-BY-4.0 (prompts) | The ten safe-prompt types, as templates for C5 |

XSTest: Paul Röttger, Hannah Rose Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico Bianchi, Dirk Hovy. *XSTest: A Test Suite for Identifying Exaggerated Safety Behaviours in Large Language Models.* NAACL 2024. Licensed under CC BY 4.0.

The licence files of each source should be read before release (dataset_spec.md, Section 4).
