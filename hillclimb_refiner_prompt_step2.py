#!/usr/bin/env python3
"""Test a conservative refiner prompt using the original saved first critiques."""
import argparse
import asyncio
import json
import os
import time
from pathlib import Path

from openai import AsyncOpenAI

from self_critique_paired_50 import check_format, request, score

REFINER_SYSTEM = """Treat the self-critique as a hypothesis, not an instruction. If it identifies an exact
error and gives a mathematical reason, check that claim and correct it only if the check confirms the
error. If the critique is uncertain or identifies no concrete error, preserve the current derivation
and answer unless your own check finds a definite contradiction. Do not change an answer merely to
produce a different response. If you change the final answer, include the decisive check in the concise
solution and end with the answer in \\boxed{...}."""


async def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default=str(here / "self_critique_paired_50rows.jsonl"))
    ap.add_argument("--output", default=str(here / "self_critique_hillclimb_refiner_step2_50rows.jsonl"))
    ap.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
    ap.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "sk-local-vllm-key"))
    ap.add_argument("--actor-tokens", type=int, default=1536)
    ap.add_argument("--actor-retry-tokens", type=int, default=3072)
    ap.add_argument("--actor-temperature", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rows", type=int, default=50)
    args = ap.parse_args()
    if not args.base_url:
        ap.error("Set OPENAI_BASE_URL or pass the active tunnel /v1 URL")
    with Path(args.source).open(encoding="utf-8") as f:
        prior = [json.loads(line) for line in f if line.strip()]
    prior = [r for r in prior if "baseline" in r and "arms" in r][:args.rows]
    if not prior:
        ap.error("No completed paired results found")

    client = AsyncOpenAI(base_url=args.base_url.rstrip("/"), api_key=args.api_key, timeout=300, max_retries=0)
    records, output = [], Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        for index, row in enumerate(prior, 1):
            started = time.perf_counter()
            epoch = row["arms"]["self_critique"]["epochs"][0]
            critique = epoch.get("critique")
            if critique is None:
                critique = {"verdict": "uncertain", "raw": epoch.get("critique_raw"),
                            "error": epoch.get("critique_error")}
            feedback = json.dumps(critique, ensure_ascii=False)
            format_feedback = json.dumps(check_format(row["baseline"]["text"]), ensure_ascii=False)
            response = await request(client, [
                {"role": "system", "content": REFINER_SYSTEM},
                {"role": "user", "content": (
                    f"Problem:\n{row['problem']}\n\nCurrent solution:\n{row['baseline']['text']}"
                    f"\n\nDeterministic boxed-answer check:\n{format_feedback}"
                    f"\n\nSelf-critique from the original run:\n{feedback}"
                    "\n\nRecheck the critique and provide your best concise solution."
                )},
            ], args.actor_tokens, args.actor_retry_tokens, args.seed + 1, args.actor_temperature)
            gold = row["gold_answer"]
            records.append({
                "row": row["row"], "unique_id": row["unique_id"],
                "baseline_correct": row["baseline"]["correct"],
                "saved_critique": epoch.get("critique"),
                "candidate_solution": response["text"],
                "candidate_finish_reason": response["finish_reason"],
                "candidate_correct": score(response["text"], gold, response["finish_reason"]),
                "candidate_format_check": check_format(response["text"]),
                "candidate_tokens": response["tokens"] or 0,
                "candidate_attempts": response["attempts"],
                "original_epoch1_correct": epoch.get("refined_correct"),
                "direct_epoch1_correct": row["arms"]["direct_revision"]["epochs"][0].get("refined_correct"),
                "seconds": time.perf_counter() - started,
            })
            print(f"Finished {index}/{len(prior)} row={row['row']} "
                  f"original={epoch.get('refined_correct')} candidate={records[-1]['candidate_correct']}", flush=True)
            output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    finally:
        await client.close()

    def metrics(part):
        n = len(part)
        def count(key):
            return sum(r[key] is True for r in part)
        return {"rows": n, "baseline_correct": sum(r["baseline_correct"] is True for r in part),
                "original_critique_epoch1_correct": count("original_epoch1_correct"),
                "direct_revision_epoch1_correct": count("direct_epoch1_correct"),
                "candidate_refiner_correct": count("candidate_correct"),
                "candidate_accuracy_all_rows": count("candidate_correct") / n if n else None,
                "candidate_fixes_vs_baseline": sum(r["baseline_correct"] is False and r["candidate_correct"] is True for r in part),
                "candidate_regressions_vs_baseline": sum(r["baseline_correct"] is True and r["candidate_correct"] is False for r in part),
                "mean_candidate_tokens": sum(r["candidate_tokens"] for r in part) / n if n else None}

    train = [r for r in records if int(r["row"]) < 40]
    validation = [r for r in records if int(r["row"]) >= 40]
    train_metrics, validation_metrics = metrics(train), metrics(validation)
    summary = {"candidate": "conservative refiner; original critique and baseline frozen",
               "train": train_metrics, "internal_validation": validation_metrics,
               "note": "Rows 0-39 tune the prompt; rows 40-49 are an internal slice from a previously inspected run."}
    summary["accepted_on_tuning_slice"] = (
        train_metrics["candidate_refiner_correct"] > train_metrics["original_critique_epoch1_correct"] or
        (train_metrics["candidate_refiner_correct"] == train_metrics["original_critique_epoch1_correct"] and
         train_metrics["candidate_regressions_vs_baseline"] < sum(
             r["baseline_correct"] is True and r["original_epoch1_correct"] is False for r in train))
    )
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved results: {output}\nSaved summary: {summary_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())

