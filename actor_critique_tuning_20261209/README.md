# Actor–critique tuning on the same ten MATH-500 rows

All trials used the original first ten rows of MATH-500 with Qwen3-0.6B. The earlier base and samples pilot scored 8/10 each. Actor and revision budgets were 4,028 tokens. Critic reasoning was disabled except for short diagnostic probes. The tuning notebooks are included as code copies; raw per-row JSONL runs remain local and are not included in the code push.

| Trial | Change | Initial → final | Readout |
|---|---|---:|---|
| 9 | Revision thinking off, critic temperature 0.2, seed 42 | 6/10 → 7/10 | Same actor drafts and critic responses as Trial 7; mean tokens fell about 29%, mean latency about 32%, and missing-boxed errors fell from two to zero. Accuracy stayed 7/10. |
| 10 | Initial actor thinking off, seed 42 | 7/10 → 7/10 | Latency fell to 4.4 seconds and mean tokens to 423, but the critic accepted three wrong drafts. |
| 11 | Revision cap 2,048, seed 42 | 6/10 → 7/10 | No effect; all revision outputs used 72–557 tokens, below the new cap. |
| 12 | Independent-answer maximum length 64, seed 42 | 6/10 → 7/10 | No effect; the longest answer was 42 characters. |
| 1 | Concise critic JSON, thinking off, 1,024-token cap | 7/10 → 8/10 | Fixed one wrong answer; accepted another wrong answer. Tied base and samples. |
| 2 | Evidence prompt, 20-character check threshold | 7/10 → 7/10 | Critic said accept but listed issues on every row; gate revised all ten. |
| 3 | Explicit decision/issues consistency | 7/10 → 7/10 | All ten JSON-object replies omitted the required check field; parser failed closed. |
| 4 | Strict JSON Schema output | 5/10 → 6/10 | All critic outputs valid; still one false accept and lower final score. |
| 5 | Independent answer field and answer-agreement gate | 9/10 → 9/10 | No false accept in this run, but revision did not fix the one wrong answer. No within-run accuracy gain. |
| 6 | Seed-42 control, critic temperature 0.6 | 6/10 → 7/10 | Fixed-sampling control for temperature and revision comparisons. |
| 7 | Critic temperature 0.2, same seed | 6/10 → 7/10 | Actor drafts and critic responses exactly matched Trial 6; no change on these rows. |
| 8 | Revision prompt changed, same seed and temperature | 6/10 → 7/10 | Fixed one missing-boxed answer but caused another revision to lose its boxed answer. No net gain. |

## Readout

The independent-answer gate is the most promising design change so far: in Trial 5 it accepted eight correct drafts and rejected the one wrong draft. But the revision still failed to fix that wrong answer, and the initial actor was already 9/10, so final accuracy remained 9/10. This does not establish a method-level gain.

For a controlled follow-up, Trials 6–8 held sampling seed 42 fixed. Reducing critic temperature from 0.6 to 0.2 made no difference to actor drafts or critic responses. Changing the revision prompt shifted which revision succeeded, but final accuracy remained 7/10. Disabling thinking only for actor revisions kept that same 7/10 score while lowering mean completion tokens from 3,220.7 to 2,281.2 and mean latency from 43.1 to 29.3 seconds. It removed two missing-boxed errors, though one previously correct revision became wrong while another was fixed. Turning off initial-actor thinking was much faster but led to three false accepts, so it is not a good setting for accuracy. The 2,048 revision cap and 64-character answer limit did not engage on this sample.

The ten-row set is a tuning set. These results are useful for locating failure modes, not for claiming general accuracy improvement. A full run should use a held-out set after selecting a configuration.


## 100-row paired baseline evaluation (2026-12-09)

Ran the trial9 best-efficiency configuration on the original first 100 MATH-500 rows. For every row, the initial actor answer was scored against the gold answer, and the final actor–critique answer was scored separately. The gold answer was used only for offline scoring and was not included in the critic prompt.

| Paired outcome | Rows |
| --- | ---: |
| Initially correct → finally correct | 61 |
| Initially correct → finally wrong | 1 |
| Initially wrong → finally correct | 4 |
| Initially wrong → finally wrong | 34 |

Initial actor accuracy was 62/100 (62%); actor–critique final accuracy was 65/100 (65%), a net gain of 3 percentage points. Critique fixed 4 initially wrong answers and damaged 1 initially correct answer. The gate accepted 61 answers and called revision on 39. There were 239 model calls, 257,725 reported tokens, about 56.4 minutes aggregate elapsed request time, and no row errors. This is a modest descriptive gain on the first 100 rows, not evidence of statistical significance or a guarantee of parity on the full benchmark.

Artifacts: 100row_best_efficiency.ipynb and 100row_paired_summary.csv. The detailed 100row_results.jsonl remains local and contains checkpointed row fields, including initial and final correctness.

## Follow-up inference on failed rows

100row_failed_critique_revision.py selects the 35 rows whose saved final correct field is false, resolves each problem by its MATH-500 unique_id, sends the saved failed answer to the JSON critic, then calls the actor once with the critic output. It always performs both calls for selected rows, including cases where the critic accepts. It does not send gold answers to either model and does not score the new revisions. Results are written incrementally to 100row_failed_critique_revision.jsonl.

Run from WSL after setting the current tunnel URL (including /v1):

    export OPENAI_BASE_URL=https://YOUR-CURRENT-TUNNEL.trycloudflare.com/v1
    export OPENAI_API_KEY=YOUR-VLLM-API-KEY
    /home/sagar/miniconda3/bin/python 100row_failed_critique_revision.py

Use --limit 1 for a one-row smoke run, or --output PATH to choose another output file.

### Inference pass status (2026-12-09)

The failed-row script ran against the existing active Cloudflare quick tunnel after its authenticated /v1/models endpoint returned HTTP 200. It processed all 35 selected rows: 35/35 critic outputs parsed as valid JSON, all 35 critic decisions were accept, all 35 actor revision calls returned boxed answers, and there were no request errors. The outputs are in 100row_failed_critique_revision.jsonl. These new revisions have not yet been scored; the all-accept critic result is a useful signal to inspect during offline scoring.


### Offline-scored failed-row follow-up (2026-12-09)
The earlier critic-guided revision was scored offline: it corrected 1 of 35 selected failed rows. Two additional inference arms used those same rows: (1) a direct actor-only retry, asking the actor to re-solve and check the prior draft; (2) a more skeptical JSON critic followed by actor revision. The direct retry corrected 3/35. The skeptical critic accepted 28 drafts, requested revision on 5, and had 2 invalid JSON responses; its actor revisions scored 0/35 correct. The earlier critic-guided revisions scored 1/35. The actor-only retry used one call per row and averaged 419 completion tokens; the skeptical path used two calls and averaged 480 completion tokens.
For the skeptical critic condition, accept means the critic judged the draft sound after its independent solve and checks; revise means it found an issue or was uncertain. Even with the more skeptical instructions, it accepted most drafts selected from known failures. On this deliberately failure-selected set, direct actor retry performed best among these runs, but 35 rows are too few and too selected to infer benchmark-wide performance. Gold answers were only used offline for scoring. See 100row_failed_methods_scored.jsonl and 100row_failed_methods_summary.csv.


### Chained-critic pass (2026-12-09)
For the same 35 known failed rows, a second critic received the problem, the original actor draft, the failed final draft, and the first critic JSON. The actor then received both critic reviews and both drafts. The second critic returned valid JSON and chose accept on all 35; the actor revisions scored 0/35 correct. This chaining variant did not recover any failures in this sample. Gold answers were used only for offline scoring. See 100row_failed_chained_critics.jsonl and 100row_failed_chained_critics_scored.jsonl.


### 10-row direct-retry code validation (2026-12-09)
Ran the direct actor-only retry on the first 10 rows, using each problem and its original actor draft, with no critic. All 10 requests completed without errors. Offline paired scores: initial actor 6/10, actor-critique 7/10, direct retry 8/10. From the initial actor, direct retry kept all 6 correct answers correct, fixed 2 wrong answers, and left 2 wrong; it caused no regressions. Mean retry use was 339 completion tokens and 3.61 seconds per row. This first-ten subset was already used during tuning, so this validates the code path but does not establish a general accuracy gain. See 10row_direct_retry.jsonl, 10row_direct_retry_scored.jsonl, and 10row_direct_retry_summary.csv.


## Consolidated notes: actor–critique experiments
### Method and configuration
The experiment uses Qwen/Qwen3-0.6B served by vLLM through an OpenAI-compatible Cloudflare tunnel. The actor is prompted to solve the problem, show a concise derivation, and finish with an exact boxed answer. The critic sees the problem and actor draft, independently solves the problem, and returns strict JSON fields: decision (accept/revise), independent_answer, issues, and check. The gold answer is used only by the offline scorer, never in actor or critic prompts.
The selected best-efficiency configuration used seed 42, temperature 0.6, and top_p 0.95. Initial actor generation had a 4,028-token cap with Qwen3 thinking enabled. The critic had temperature 0.2, top_p 0.95, a 1,024-token cap, and thinking disabled. Actor revisions had a 4,028-token cap and thinking disabled. The gate accepted only a complete valid critic JSON response with accept, no listed issues, a nonempty check, a boxed initial answer, a completed actor response, and agreement between the critic independent answer and actor answer. Otherwise it called the actor for revision. An accepted row used two model calls; a revised row used three.
### What the tuning showed
On the initial ten-row trials, changing critic temperature from 0.6 to 0.2 did not change outputs with seed fixed. Disabling thinking for revisions preserved the 7/10 score while reducing mean tokens and latency. Disabling thinking for the initial actor was much faster but increased false accepts. The 2,048-token revision cap and shorter independent-answer limit did not bind. The independent-answer JSON gate was a useful control, but did not itself ensure that revisions repaired wrong answers.
On the first 100 rows, initial actor accuracy was 62/100 and actor–critique final accuracy was 65/100. Paired transitions were 61 correct→correct, 1 correct→wrong, 4 wrong→correct, and 34 wrong→wrong. That is a net gain of three percentage points on these rows, with 239 model calls and about 56.4 minutes of aggregate request time. This was a tuning sample rather than a held-out benchmark evaluation.
On the 35 rows whose actor–critique final answer was wrong, a follow-up critic reviewing the failed final draft accepted all 35; its actor revisions fixed 1/35. A skeptical-critic prompt accepted 28, requested revision on 5, and had 2 invalid JSON responses; its actor revisions fixed 0/35. A chained second critic saw the original critic JSON plus the drafts, accepted all 35, and its actor revisions fixed 0/35. A direct actor retry on those same 35 failures fixed 3/35 using one call per row. These failure-selected results measure recovery only; they are not overall accuracy comparisons.
On a separate code-validation pass over the first 10 rows, a direct actor-only retry from the original actor draft scored 8/10, versus 6/10 for initial actor and 7/10 for actor–critique. It retained all six initially correct answers and fixed two initially wrong answers without regressions. Those same first ten were part of tuning, so this is not independent confirmation.
### Current interpretation
We do not have evidence that actor–critique is optimal or saturated. The 100-row result shows a modest paired gain for the tested configuration, while failure-focused comparisons suggest that a direct actor retry may be a cheaper recovery path than the tested critic variants. The model is small and the critic shares the actor model, so correlated errors remain a central limitation. Results on 10 or 35 selected rows should be treated as exploratory.
### Next controlled comparison
The next pending run is a direct actor retry on all 100 questions, using each original actor draft and the same problem. This lets us compare initial actor, actor–critique, and direct retry over the same complete 100-row set, including regressions on initially correct answers. The reusable script is direct_actor_retry_10.py; run it with --n-rows 100 and a new output path. Score gold answers offline and report the four paired transition counts, accuracy, calls, tokens, and latency. The full 100-row direct-retry run has not yet been started.


### Artifact index
The folder contains the 12 executed tuning trials (notebooks, row JSONL, summaries, and gate-metric CSVs); the executed 100-row notebook and row results; the failed-row critique, skeptical-critic, chained-critic, and direct-retry inference outputs; and row-level offline scoring files. Reusable inference scripts are 100row_failed_critique_revision.py, failed_rows_comparison.py, chained_critics.py, and direct_actor_retry_10.py. The main paired baseline is 100row_paired_summary.csv; the recent 10-row direct-retry comparison is 10row_direct_retry_summary.csv.

### Push contents
The code push includes source notebooks with cell outputs cleared, reusable inference scripts, this report, and compact summary/gate-metric CSVs. Raw per-row JSONL generations and unrelated baseline run artifacts remain local. The notebooks read OPENAI_BASE_URL and OPENAI_API_KEY from the environment; configure the current tunnel and key before running.
