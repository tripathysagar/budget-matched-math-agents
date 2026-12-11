# Self-Critique Findings

**Run date:** 2026-12-11  
**Model:** `Qwen/Qwen3-0.6B`  
**Dataset:** First 50 rows of `HuggingFaceH4/MATH-500` test split after shuffle with seed 42

## Question

Does adding a self-critique before revision improve answer accuracy over asking the same model to directly reconsider its draft?

## Method

Each question received one shared baseline answer. Two arms started from that exact draft:

1. **Direct revision:** the model re-solved and checked its previous draft, without a critique.
2. **Self-critique:** the model critiqued its draft, then revised using that critique.

Both arms used two fixed rounds and the same deterministic boxed-answer check. The model did not receive gold answers; gold was used only for offline scoring. Hidden reasoning was disabled to avoid the truncation problem seen in the earlier pilot.

## Results

| Stage or arm | Correct | Scorable | Accuracy over 50 |
|---|---:|---:|---:|
| Baseline | 23 | 49 | 46% |
| Direct revision, final | 23 | 50 | 46% |
| Self-critique, final | 23 | 49 | 46% |

The paired final outcomes were:

- Both arms correct: 22
- Only self-critique correct: 1
- Only direct revision correct: 1
- Both arms incorrect: 25
- Unscorable: 1

Self-critique fixed one baseline-wrong answer and regressed one baseline-correct answer. It had no net accuracy gain over direct revision. Direct revision did not change the 49 scorable baseline outcomes; the one unscorable baseline became an incorrect scorable answer.

## Critic behavior

Across 100 possible critique slots (50 rows × 2 rounds), one critique had a parse or truncation error. Of the remaining entries, two reviewed unscorable drafts and were excluded from calibration. Among 97 evaluable decisions:

| Verdict | Count |
|---|---:|
| Accept | 0 |
| Revise | 8 |
| Uncertain | 89 |

The critic's non-uncertain coverage was **8.2%**. All 8 revise verdicts were on wrong drafts (**100% precision**), but they identified only 8 of 51 wrong inputs (**15.7% recall**). The critic was accurate when it flagged an error, but rarely made a usable judgment.

## Cost

Per refinement arm, excluding the shared baseline call:

| Arm | Mean calls per row | Mean generated tokens per row |
|---|---:|---:|
| Direct revision | 2.00 | 774 |
| Self-critique | 4.06 | 1,140 |

Self-critique used about **47% more generated tokens** without increasing final accuracy.

## Conclusion

On this sample, self-critique was **not more helpful overall** than direct self-revision. It changed which individual questions were answered correctly, but both methods ended at 23/50. The main weakness is critic coverage: the critic was highly cautious and returned “uncertain” for most drafts.

## Next step

Validate the lower-cost refiner on a genuinely fresh sample before using critic verdicts to stop refinement. If tuning continues, change one lever at a time and keep accuracy as the primary objective.

## Hill-Climb Updates

The search reused the same saved baseline drafts. Rows 0–39 were the tuning slice; rows 40–49 were reported separately as an internal slice. The latter is not a blind holdout because the earlier run on those rows was already inspected.

| Candidate | Tuning result | Internal slice | Decision |
|---|---|---|---|
| More decisive, concrete-step critic prompt | 16/40 vs 17/40 for the previous setting | 7/10 vs 6/10 | Rejected on tuning accuracy |
| Conservative refiner; preserve the answer unless the critique's error checks out | 17/40, same as previous; same baseline fix/regression counts | 6/10, same as previous | Kept as a lower-cost setting |
| Critic temperature 0.2 instead of 0.0 | 16/40, with one baseline regression | Not run | Rejected |

The kept refiner mutation reduced estimated two-round cost from **1,243 to 741 generated tokens per row** on the tuning slice, about a **40% reduction**, while matching accuracy and baseline fix/regression counts. The internal slice also matched the previous setting's 6/10. This is a local improvement in cost, not an accuracy improvement or a global optimum.

### Current Best Setting

- Same model: `Qwen/Qwen3-0.6B`
- Hidden reasoning disabled
- Actor/reviser temperature: `0.4`; critic temperature: `0.0`
- Two fixed critique/revision epochs
- Actor budget: 1,536 tokens, retry at 3,072; critic budget: 640, retry at 1,280
- Refiner treats critique as a hypothesis; it preserves the current answer unless it verifies a concrete error

The critic prompt and decision behavior are unchanged from the original paired run. The lower-cost refiner setting still scores **17/40** on tuning rows and **6/10** on the internal slice; a fresh sample is needed before adopting it more broadly.

## Files

- [50-row inference script](self_critique_paired_50.py)
- [Per-row results](self_critique_paired_50rows.jsonl)
- [Run summary](self_critique_paired_50rows.summary.json)
- [Paired analysis](self_critique_paired_50rows.analysis.json)
- [Accepted two-round refiner setting](self_critique_hillclimb_refiner_two_epoch_50rows.summary.json)
- [Rejected critic-prompt mutation](self_critique_hillclimb_step2_50rows.summary.json)
- [Rejected temperature mutation](self_critique_hillclimb_critic_temp02_train40.summary.json)

