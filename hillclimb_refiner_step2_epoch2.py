#!/usr/bin/env python3
"""Continue the accepted refiner mutation through the second critique epoch."""
import argparse
import asyncio
import json
import os
import time
from pathlib import Path

from openai import AsyncOpenAI

from self_critique_paired_50 import (
    CRITIC_SCHEMA,
    CRITIC_SYSTEM,
    check_format,
    parse_critique,
    request,
    score,
)
from hillclimb_refiner_prompt_step2 import REFINER_SYSTEM


async def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default=str(here / "self_critique_paired_50rows.jsonl"))
    ap.add_argument("--first-pass", default=str(here / "self_critique_hillclimb_refiner_step2_50rows.jsonl"))
    ap.add_argument("--output", default=str(here / "self_critique_hillclimb_refiner_two_epoch_50rows.jsonl"))
    ap.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
    ap.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "sk-local-vllm-key"))
    ap.add_argument("--actor-tokens", type=int, default=1536)
    ap.add_argument("--actor-retry-tokens", type=int, default=3072)
    ap.add_argument("--critic-tokens", type=int, default=640)
    ap.add_argument("--critic-retry-tokens", type=int, default=1280)
    ap.add_argument("--actor-temperature", type=float, default=0.4)
    ap.add_argument("--critic-temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if not args.base_url:
        ap.error("Set OPENAI_BASE_URL or pass the active tunnel /v1 URL")
    with Path(args.source).open(encoding="utf-8") as f:
        prior = [json.loads(line) for line in f if line.strip()]
    with Path(args.first_pass).open(encoding="utf-8") as f:
        first = {str(r["unique_id"]): r for line in f if line.strip() for r in [json.loads(line)]}
    prior = [r for r in prior if "baseline" in r and str(r["unique_id"]) in first]
    if not prior:
        ap.error("No matching first-pass and baseline rows")

    client = AsyncOpenAI(base_url=args.base_url.rstrip("/"), api_key=args.api_key, timeout=300, max_retries=0)
    records, output = [], Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        for index, row in enumerate(prior, 1):
            started = time.perf_counter()
            first_pass = first[str(row["unique_id"])]
            draft = {"text": first_pass["candidate_solution"],
                     "finish_reason": first_pass["candidate_finish_reason"]}
            format_feedback = json.dumps(check_format(draft["text"]), ensure_ascii=False)
            critique_response = await request(client, [
                {"role": "system", "content": CRITIC_SYSTEM},
                {"role": "user", "content": (f"Problem:\n{row['problem']}\n\nActor draft to critique:\n{draft['text']}"
                                                 f"\n\nDeterministic boxed-answer check:\n{format_feedback}")},
            ], args.critic_tokens, args.critic_retry_tokens, args.seed + 2, args.critic_temperature, CRITIC_SCHEMA)
            critique, critique_error = parse_critique(critique_response)
            feedback = json.dumps(critique if critique else {
                "verdict": "uncertain", "raw": critique_response["text"], "error": critique_error
            }, ensure_ascii=False)
            refined = await request(client, [
                {"role": "system", "content": REFINER_SYSTEM},
                {"role": "user", "content": (
                    f"Problem:\n{row['problem']}\n\nCurrent solution:\n{draft['text']}"
                    f"\n\nDeterministic boxed-answer check:\n{format_feedback}"
                    f"\n\nSelf-critique:\n{feedback}"
                    "\n\nCheck the critique and provide your best concise solution."
                )},
            ], args.actor_tokens, args.actor_retry_tokens, args.seed + 2, args.actor_temperature)
            gold = row["gold_answer"]
            old_first_epoch = row["arms"]["self_critique"]["epochs"][0]
            reused_critique_tokens = max(0, (old_first_epoch.get("tokens_total") or 0) -
                                         (old_first_epoch.get("refined_tokens") or 0))
            total_tokens = reused_critique_tokens + (first_pass["candidate_tokens"] or 0) + \
                           (critique_response["tokens"] or 0) + (refined["tokens"] or 0)
            records.append({
                "row": row["row"], "unique_id": row["unique_id"],
                "baseline_correct": row["baseline"]["correct"],
                "prior_two_epoch_correct": row["arms"]["self_critique"]["final_correct"],
                "direct_two_epoch_correct": row["arms"]["direct_revision"]["final_correct"],
                "candidate_epoch1_correct": first_pass["candidate_correct"],
                "epoch2_input_correct": score(draft["text"], gold, draft["finish_reason"]),
                "epoch2_critique": critique,
                "epoch2_critique_error": critique_error,
                "epoch2_refined_solution": refined["text"],
                "epoch2_refined_correct": score(refined["text"], gold, refined["finish_reason"]),
                "epoch2_finish_reason": refined["finish_reason"],
                "total_tokens_two_epochs": total_tokens,
                "seconds_epoch2": time.perf_counter() - started,
            })
            print(f"Finished {index}/{len(prior)} row={row['row']} "
                  f"prior={row['arms']['self_critique']['final_correct']} "
                  f"candidate={records[-1]['epoch2_refined_correct']}", flush=True)
            output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    finally:
        await client.close()

    def metrics(part):
        n = len(part)
        count_true = lambda key: sum(r[key] is True for r in part)
        return {"rows": n, "baseline_correct": sum(r["baseline_correct"] is True for r in part),
                "direct_revision_correct": count_true("direct_two_epoch_correct"),
                "prior_self_critique_correct": count_true("prior_two_epoch_correct"),
                "candidate_self_critique_correct": count_true("epoch2_refined_correct"),
                "candidate_accuracy_all_rows": count_true("epoch2_refined_correct") / n if n else None,
                "candidate_fixes_vs_baseline": sum(r["baseline_correct"] is False and r["epoch2_refined_correct"] is True for r in part),
                "candidate_regressions_vs_baseline": sum(r["baseline_correct"] is True and r["epoch2_refined_correct"] is False for r in part),
                "candidate_mean_tokens_two_epochs": sum(r["total_tokens_two_epochs"] for r in part) / n if n else None}
    train = [r for r in records if int(r["row"]) < 40]
    validation = [r for r in records if int(r["row"]) >= 40]
    a, b = metrics(train), metrics(validation)
    prior_train_regressions = sum(r["baseline_correct"] is True and r["prior_two_epoch_correct"] is False for r in train)
    prior_train_tokens = sum(r["arms"]["self_critique"]["tokens"] for r in prior[:40]) / max(len(train), 1)
    candidate_accepted = (
        a["candidate_self_critique_correct"] > a["prior_self_critique_correct"] or
        (a["candidate_self_critique_correct"] == a["prior_self_critique_correct"] and
         a["candidate_regressions_vs_baseline"] < prior_train_regressions) or
        (a["candidate_self_critique_correct"] == a["prior_self_critique_correct"] and
         a["candidate_regressions_vs_baseline"] == prior_train_regressions and
         a["candidate_mean_tokens_two_epochs"] < prior_train_tokens)
    ) if train else False
    summary = {"candidate": "conservative refiner for both epochs; original critic",
               "train": a, "internal_validation": b,
               "candidate_accepted_on_tuning_slice": candidate_accepted,
               "objective_reference_tokens_per_row": prior_train_tokens,
               "note": "Rows 0-39 are the tuning slice; rows 40-49 are an internal slice from a previously inspected run."}
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved results: {output}\nSaved summary: {summary_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())

