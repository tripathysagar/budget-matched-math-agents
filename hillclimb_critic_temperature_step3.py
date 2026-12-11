#!/usr/bin/env python3
"""Test critic temperature 0.2 against the current 0.0 setting on rows 0-39."""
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
    ap.add_argument("--best", default=str(here / "self_critique_hillclimb_refiner_two_epoch_50rows.jsonl"))
    ap.add_argument("--output", default=str(here / "self_critique_hillclimb_critic_temp02_train40.jsonl"))
    ap.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
    ap.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "sk-local-vllm-key"))
    ap.add_argument("--rows", type=int, default=40)
    ap.add_argument("--actor-tokens", type=int, default=1536)
    ap.add_argument("--actor-retry-tokens", type=int, default=3072)
    ap.add_argument("--critic-tokens", type=int, default=640)
    ap.add_argument("--critic-retry-tokens", type=int, default=1280)
    ap.add_argument("--actor-temperature", type=float, default=0.4)
    ap.add_argument("--critic-temperature", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if not args.base_url:
        ap.error("Set OPENAI_BASE_URL or pass the active tunnel /v1 URL")
    with Path(args.source).open(encoding="utf-8") as f:
        prior = [json.loads(line) for line in f if line.strip()]
    with Path(args.best).open(encoding="utf-8") as f:
        best = {str(r["unique_id"]): r for line in f if line.strip() for r in [json.loads(line)]}
    prior = [r for r in prior if "baseline" in r and int(r["row"]) < args.rows]
    if not prior:
        ap.error("No tuning rows found")

    client = AsyncOpenAI(base_url=args.base_url.rstrip("/"), api_key=args.api_key, timeout=300, max_retries=0)
    records, output = [], Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        for index, row in enumerate(prior, 1):
            started = time.perf_counter()
            draft = {"text": row["baseline"]["text"], "finish_reason": row["baseline"]["finish_reason"]}
            epochs, branch_tokens, decisions = [], 0, []
            for epoch in range(1, 3):
                fmt = json.dumps(check_format(draft["text"]), ensure_ascii=False)
                critique_response = await request(client, [
                    {"role": "system", "content": CRITIC_SYSTEM},
                    {"role": "user", "content": (f"Problem:\n{row['problem']}\n\nActor draft to critique:\n{draft['text']}"
                                                     f"\n\nDeterministic boxed-answer check:\n{fmt}")},
                ], args.critic_tokens, args.critic_retry_tokens, args.seed + epoch,
                    args.critic_temperature, CRITIC_SCHEMA)
                critique, critique_error = parse_critique(critique_response)
                if critique:
                    decisions.append(critique["verdict"])
                feedback = json.dumps(critique if critique else {
                    "verdict": "uncertain", "raw": critique_response["text"], "error": critique_error
                }, ensure_ascii=False)
                refined = await request(client, [
                    {"role": "system", "content": REFINER_SYSTEM},
                    {"role": "user", "content": (
                        f"Problem:\n{row['problem']}\n\nCurrent solution:\n{draft['text']}"
                        f"\n\nDeterministic boxed-answer check:\n{fmt}"
                        f"\n\nSelf-critique:\n{feedback}"
                        "\n\nCheck the critique and produce your best concise solution."
                    )},
                ], args.actor_tokens, args.actor_retry_tokens, args.seed + epoch, args.actor_temperature)
                epoch_tokens = (critique_response["tokens"] or 0) + (refined["tokens"] or 0)
                branch_tokens += epoch_tokens
                epochs.append({"epoch": epoch, "input_correct": score(draft["text"], row["gold_answer"], draft["finish_reason"]),
                               "critique": critique, "critique_error": critique_error,
                               "refined_correct": score(refined["text"], row["gold_answer"], refined["finish_reason"]),
                               "refined_solution": refined["text"], "finish_reason": refined["finish_reason"],
                               "tokens": epoch_tokens})
                draft = refined
            records.append({"row": row["row"], "unique_id": row["unique_id"],
                            "baseline_correct": row["baseline"]["correct"],
                            "candidate_correct": score(draft["text"], row["gold_answer"], draft["finish_reason"]),
                            "candidate_solution": draft["text"], "epochs": epochs,
                            "tokens": branch_tokens, "decisions": decisions,
                            "seconds": time.perf_counter() - started})
            print(f"Finished {index}/{len(prior)} row={row['row']} "
                  f"best={best[str(row['unique_id'])]['epoch2_refined_correct']} "
                  f"candidate={records[-1]['candidate_correct']}", flush=True)
            output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    finally:
        await client.close()

    n = len(records)
    best_rows = [best[str(r["unique_id"])] for r in records]
    candidate_correct = sum(r["candidate_correct"] is True for r in records)
    best_correct = sum(r["epoch2_refined_correct"] is True for r in best_rows)
    candidate_regressions = sum(r["baseline_correct"] is True and r["candidate_correct"] is False for r in records)
    best_regressions = sum(r["baseline_correct"] is True and r["epoch2_refined_correct"] is False for r in best_rows)
    candidate_tokens = sum(r["tokens"] for r in records) / n
    best_tokens = sum(r["total_tokens_two_epochs"] for r in best_rows) / n
    verdicts = {v: sum(v == d for r in records for d in r["decisions"]) for v in ("accept", "revise", "uncertain")}
    summary = {"candidate_critic_temperature": args.critic_temperature,
               "rows": n, "best_correct": best_correct, "candidate_correct": candidate_correct,
               "best_accuracy": best_correct / n, "candidate_accuracy": candidate_correct / n,
               "best_regressions": best_regressions, "candidate_regressions": candidate_regressions,
               "best_mean_tokens": best_tokens, "candidate_mean_tokens": candidate_tokens,
               "candidate_verdicts": verdicts,
               "candidate_parse_errors": sum(e["critique_error"] is not None for r in records for e in r["epochs"]),
               "accepted_on_tuning_slice": (candidate_correct > best_correct or
                   (candidate_correct == best_correct and candidate_regressions < best_regressions) or
                   (candidate_correct == best_correct and candidate_regressions == best_regressions and candidate_tokens < best_tokens)),
               "note": "Rows 0-39 are the tuning slice; final blind validation still requires a fresh sample."}
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved results: {output}\nSaved summary: {summary_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())

