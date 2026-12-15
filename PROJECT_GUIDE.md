# Project and file guide

This repository explores whether Qwen3-0.6B can improve MATH-500 answers through interaction. All roles use the same model in the published pilots. The goal is to compare accuracy with calls and token use.

## Start here

- [.gitignore](.gitignore) — Excludes local caches, credentials and generated traces.
- [LICENSE](LICENSE) — MIT license for the repository.
- [README.md](README.md) — Project overview and pilot instructions.
- [README.md](logs/README.md) — Explains the published progress log and summary.
- [math500_method_sweep_500rows_l4_20261214_final.log](logs/math500_method_sweep_500rows_l4_20261214_final.log) — Sanitized progress records with calls and completion-token counts.
- [math500_method_sweep_500rows_l4_20261214_final.summary.json](logs/math500_method_sweep_500rows_l4_20261214_final.summary.json) — Aggregate accuracy and usage from the final 500-question sweep.
- [qwen3_0_6b_math500_actor_critique.ipynb](qwen3_0_6b_math500_actor_critique.ipynb) — Implements the actor–critic workflow on MATH-500.
- [qwen3_0_6b_math500_interaction_pilot.ipynb](qwen3_0_6b_math500_interaction_pilot.ipynb) — Explores early interaction workflows and baseline comparisons.

## Actor–critique tuning

The [tuning README](actor_critique_tuning_20261209/README.md) documents the ten-row trials and the 100-row follow-up. The notebooks contain code copies. The CSVs hold the saved aggregate results.

- [100row_best_efficiency.ipynb](actor_critique_tuning_20261209/100row_best_efficiency.ipynb) — Runs the selected configuration on the first 100 questions.
- [100row_failed_critique_revision.py](actor_critique_tuning_20261209/100row_failed_critique_revision.py) — Runs a critic and revision on saved failed answers.
- [100row_failed_methods_summary.csv](actor_critique_tuning_20261209/100row_failed_methods_summary.csv) — Compares recovery methods on the selected failures.
- [100row_paired_summary.csv](actor_critique_tuning_20261209/100row_paired_summary.csv) — Counts correct-to-correct, correct-to-wrong, wrong-to-correct and wrong-to-wrong transitions.
- [10row_direct_retry_summary.csv](actor_critique_tuning_20261209/10row_direct_retry_summary.csv) — Summarizes the direct-retry pilot.
- [README.md](actor_critique_tuning_20261209/README.md) — Detailed tuning history and paired evaluation findings.
- [chained_critics.py](actor_critique_tuning_20261209/chained_critics.py) — Tests sequential critics on failed answers.
- [direct_actor_retry_10.py](actor_critique_tuning_20261209/direct_actor_retry_10.py) — Retries selected problems directly without critic feedback.
- [failed_rows_comparison.py](actor_critique_tuning_20261209/failed_rows_comparison.py) — Compares approaches on the same failed rows.

### Trial files

Each trial has a notebook, a gate-metrics CSV and a summary CSV. Gate metrics describe acceptance and revision behavior. Summaries report accuracy and efficiency.

- **Trial 1** — Concise critic JSON with thinking off. [trial1_no_thinking.ipynb](actor_critique_tuning_20261209/trial1_no_thinking.ipynb) · [trial1_no_thinking_gate_metrics.csv](actor_critique_tuning_20261209/trial1_no_thinking_gate_metrics.csv) · [trial1_no_thinking_summary.csv](actor_critique_tuning_20261209/trial1_no_thinking_summary.csv)
- **Trial 2** — Evidence-based acceptance gate. [trial2_evidence_gate.ipynb](actor_critique_tuning_20261209/trial2_evidence_gate.ipynb) · [trial2_evidence_gate_gate_metrics.csv](actor_critique_tuning_20261209/trial2_evidence_gate_gate_metrics.csv) · [trial2_evidence_gate_summary.csv](actor_critique_tuning_20261209/trial2_evidence_gate_summary.csv)
- **Trial 3** — Decision and issue consistency. [trial3_consistent_prompt.ipynb](actor_critique_tuning_20261209/trial3_consistent_prompt.ipynb) · [trial3_consistent_prompt_gate_metrics.csv](actor_critique_tuning_20261209/trial3_consistent_prompt_gate_metrics.csv) · [trial3_consistent_prompt_summary.csv](actor_critique_tuning_20261209/trial3_consistent_prompt_summary.csv)
- **Trial 4** — Strict JSON schema. [trial4_json_schema.ipynb](actor_critique_tuning_20261209/trial4_json_schema.ipynb) · [trial4_json_schema_gate_metrics.csv](actor_critique_tuning_20261209/trial4_json_schema_gate_metrics.csv) · [trial4_json_schema_summary.csv](actor_critique_tuning_20261209/trial4_json_schema_summary.csv)
- **Trial 5** — Independent answer agreement gate. [trial5_independent_answer.ipynb](actor_critique_tuning_20261209/trial5_independent_answer.ipynb) · [trial5_independent_answer_gate_metrics.csv](actor_critique_tuning_20261209/trial5_independent_answer_gate_metrics.csv) · [trial5_independent_answer_summary.csv](actor_critique_tuning_20261209/trial5_independent_answer_summary.csv)
- **Trial 6** — Seed-42 control. [trial6_seeded_control.ipynb](actor_critique_tuning_20261209/trial6_seeded_control.ipynb) · [trial6_seeded_control_gate_metrics.csv](actor_critique_tuning_20261209/trial6_seeded_control_gate_metrics.csv) · [trial6_seeded_control_summary.csv](actor_critique_tuning_20261209/trial6_seeded_control_summary.csv)
- **Trial 7** — Critic temperature 0.2. [trial7_critic_temp02.ipynb](actor_critique_tuning_20261209/trial7_critic_temp02.ipynb) · [trial7_critic_temp02_gate_metrics.csv](actor_critique_tuning_20261209/trial7_critic_temp02_gate_metrics.csv) · [trial7_critic_temp02_summary.csv](actor_critique_tuning_20261209/trial7_critic_temp02_summary.csv)
- **Trial 8** — Revised actor prompt. [trial8_revision_prompt.ipynb](actor_critique_tuning_20261209/trial8_revision_prompt.ipynb) · [trial8_revision_prompt_gate_metrics.csv](actor_critique_tuning_20261209/trial8_revision_prompt_gate_metrics.csv) · [trial8_revision_prompt_summary.csv](actor_critique_tuning_20261209/trial8_revision_prompt_summary.csv)
- **Trial 9** — Revision thinking disabled. [trial9_revision_thinking_off.ipynb](actor_critique_tuning_20261209/trial9_revision_thinking_off.ipynb) · [trial9_revision_thinking_off_gate_metrics.csv](actor_critique_tuning_20261209/trial9_revision_thinking_off_gate_metrics.csv) · [trial9_revision_thinking_off_summary.csv](actor_critique_tuning_20261209/trial9_revision_thinking_off_summary.csv)
- **Trial 10** — Initial actor thinking disabled. [trial10_initial_thinking_off.ipynb](actor_critique_tuning_20261209/trial10_initial_thinking_off.ipynb) · [trial10_initial_thinking_off_gate_metrics.csv](actor_critique_tuning_20261209/trial10_initial_thinking_off_gate_metrics.csv) · [trial10_initial_thinking_off_summary.csv](actor_critique_tuning_20261209/trial10_initial_thinking_off_summary.csv)
- **Trial 11** — Revision capped at 2,048 tokens. [trial11_revision_cap2048.ipynb](actor_critique_tuning_20261209/trial11_revision_cap2048.ipynb) · [trial11_revision_cap2048_gate_metrics.csv](actor_critique_tuning_20261209/trial11_revision_cap2048_gate_metrics.csv) · [trial11_revision_cap2048_summary.csv](actor_critique_tuning_20261209/trial11_revision_cap2048_summary.csv)
- **Trial 12** — Independent answer capped at 64 characters. [trial12_answer_max64.ipynb](actor_critique_tuning_20261209/trial12_answer_max64.ipynb) · [trial12_answer_max64_gate_metrics.csv](actor_critique_tuning_20261209/trial12_answer_max64_gate_metrics.csv) · [trial12_answer_max64_summary.csv](actor_critique_tuning_20261209/trial12_answer_max64_summary.csv)

## What the results tell us

The 100-row paired run went from 62 to 65 correct. Four wrong answers became correct and one correct answer became wrong. Selected-failure follow-ups cannot measure losses on initially correct answers.

The full local MATH-500 sweep scored 339/500 for the baseline, 339 for voting, 323 for self-refinement, 342 for actor–critique and 335 for independent agreement. Actor–critique used about 56% more tokens per question than the baseline. Its 11 gains came from unscorable drafts, while eight correct drafts lost credit. None of the 52 scored baseline mistakes was corrected.

The [published summary](logs/math500_method_sweep_500rows_l4_20261214_final.summary.json) contains aggregate metrics. Full response traces, the sweep runner and the consolidated per-question report remain local and are not included in this repository snapshot.
