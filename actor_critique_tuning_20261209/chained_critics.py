#!/usr/bin/env python3
"""Inference pass: original critic review -> second critic review -> actor revision."""
import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path

from datasets import load_dataset
from openai import AsyncOpenAI

MODEL = "Qwen/Qwen3-0.6B"
ACTOR_SYSTEM = "Solve the math problem carefully. Show a concise derivation and finish with the exact final answer in \\boxed{...}."
CRITIC_SYSTEM = (
    "You are the second independent reviewer of a math solution. Solve the problem independently before "
    "reading the prior review. Then inspect both the current failed draft and the first critic's JSON review. "
    "Check the solution step by step, including assumptions, algebra, arithmetic, units, and whether the "
    "final answer satisfies the problem. Specifically identify any flaw the first critic may have missed "
    "or any unsupported accept decision. Do not agree with the first critic without verifying its reasoning. "
    "Return your independent_answer as only the concise answer; decide accept only if the current draft is "
    "sound and independently verified. If uncertain or flawed, choose revise and state the issue. Output only JSON."
)
SCHEMA = {"name": "critic_decision", "strict": True, "schema": {
    "type": "object", "properties": {
        "decision": {"type": "string", "enum": ["accept", "revise"]},
        "independent_answer": {"type": "string", "minLength": 1},
        "issues": {"type": "array", "items": {"type": "string"}},
        "check": {"type": "string"},
    }, "required": ["decision", "independent_answer", "issues", "check"],
    "additionalProperties": False,
}}


def clean(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def reasoning(msg):
    return getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or ""


def load_problems(rows):
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    wanted = {str(r["unique_id"]) for r in rows}
    found = {}
    for item in ds:
        uid = str(item.get("unique_id"))
        if uid in wanted:
            found[uid] = item["problem"]
            if len(found) == len(wanted):
                break
    if wanted - found.keys():
        raise RuntimeError(f"Unresolved IDs: {sorted(wanted - found.keys())[:5]}")
    return found


async def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=str(here / "100row_results.jsonl"))
    ap.add_argument("--output", default=str(here / "100row_failed_chained_critics.jsonl"))
    ap.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
    ap.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    if not args.base_url:
        ap.error("Set OPENAI_BASE_URL or pass the active Cloudflare /v1 endpoint")
    if not args.api_key:
        ap.error("Set OPENAI_API_KEY or pass --api-key")
    rows = [json.loads(x) for x in open(args.results, encoding="utf-8") if x.strip()]
    failed = [r for r in rows if r.get("correct") is False]
    if args.limit is not None:
        failed = failed[:args.limit]
    problems = load_problems(failed)
    client = AsyncOpenAI(base_url=args.base_url.rstrip("/"), api_key=args.api_key, timeout=180)
    outpath = Path(args.output)
    outpath.parent.mkdir(parents=True, exist_ok=True)

    with outpath.open("w", encoding="utf-8") as out:
        for i, row in enumerate(failed, 1):
            uid = str(row["unique_id"])
            problem = problems[uid]
            old_stages = row.get("stages") or {}
            initial = (old_stages.get("actor_initial") or {}).get("text") or ""
            failed_draft = row.get("prediction") or ""
            first_critic = old_stages.get("critic") or {}
            first_review = first_critic.get("parsed")
            first_review_text = json.dumps(first_review, ensure_ascii=False) if first_review else (
                first_critic.get("text") or "[first critic response unavailable]")
            record = {"row": row["row"], "unique_id": row["unique_id"], "problem": problem,
                      "original_actor_draft": initial, "failed_final_draft": failed_draft,
                      "first_critic_response": first_review, "second_critic_response": None,
                      "actor_revision": None, "errors": {}}

            started = time.perf_counter()
            try:
                response = await client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "system", "content": CRITIC_SYSTEM},
                              {"role": "user", "content": (
                                  f"Problem:\n{problem}\n\nOriginal actor draft reviewed first:\n{initial}"
                                  f"\n\nCurrent failed final draft to audit:\n{failed_draft}"
                                  f"\n\nFirst critic review (JSON):\n{first_review_text}"
                              )}],
                    max_tokens=1024, seed=42, temperature=0.2, top_p=0.95,
                    response_format={"type": "json_schema", "json_schema": SCHEMA},
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                msg = response.choices[0].message
                raw = msg.content or ""
                try:
                    parsed = json.loads(raw)
                    parse_error = None
                except Exception as exc:
                    parsed, parse_error = None, f"{type(exc).__name__}: {exc}"
                second = {"text": raw, "parsed": parsed, "parse_error": parse_error,
                          "reasoning": reasoning(msg),
                          "tokens": response.usage.completion_tokens if response.usage else None,
                          "seconds": time.perf_counter() - started,
                          "finish_reason": response.choices[0].finish_reason}
            except Exception as exc:
                second = {"text": "", "parsed": None,
                          "parse_error": f"{type(exc).__name__}: {exc}", "reasoning": "",
                          "tokens": None, "seconds": time.perf_counter() - started,
                          "finish_reason": None}
                record["errors"]["second_critic"] = second["parse_error"]
            record["second_critic_response"] = second

            # The actor receives both reviews, not just the second review.
            both_reviews = ("First critic review (JSON):\n" + first_review_text +
                            "\n\nSecond critic review (JSON when valid):\n" +
                            (json.dumps(second["parsed"], ensure_ascii=False) if second["parsed"] else
                             second["text"] or "[second critic response unavailable]"))
            started = time.perf_counter()
            try:
                response = await client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "system", "content": ACTOR_SYSTEM +
                               " Evaluate both reviews rather than accepting them blindly. Correct valid issues."},
                              {"role": "user", "content": (
                                  f"Problem:\n{problem}\n\nOriginal actor draft:\n{initial}"
                                  f"\n\nFailed final draft:\n{failed_draft}\n\n{both_reviews}"
                                  "\n\nWrite the best corrected solution and finish with the exact answer in \\boxed{...}."
                              )}],
                    max_tokens=4028, seed=42, temperature=0.6, top_p=0.95,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                msg = response.choices[0].message
                record["actor_revision"] = {
                    "text": clean(msg.content), "reasoning": reasoning(msg),
                    "tokens": response.usage.completion_tokens if response.usage else None,
                    "seconds": time.perf_counter() - started,
                    "finish_reason": response.choices[0].finish_reason,
                }
            except Exception as exc:
                record["errors"]["actor_revision"] = f"{type(exc).__name__}: {exc}"
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"Finished {i}/{len(failed)} (row={row['row']})")
    await client.close()
    print(f"Saved: {outpath}")


if __name__ == "__main__":
    asyncio.run(main())
