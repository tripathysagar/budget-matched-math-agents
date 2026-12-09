#!/usr/bin/env python3
"""Run critic then actor-revision inference on rows marked incorrect in saved results."""
from __future__ import annotations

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
ACTOR_SYSTEM = (
    "Solve the math problem carefully. Show a concise derivation and finish "
    "with the exact final answer in \\boxed{...}."
)
CRITIC_SYSTEM = (
    "Solve the problem independently first, then compare your exact answer with the actor draft. "
    "Return independent_answer as only your concise final answer, without explanation. Verify the key "
    "steps and exact answer. If the independent answer agrees and the draft is sound, return decision=accept "
    "and issues=[]. If it differs, any step is wrong, or you are uncertain, return decision=revise and list "
    "the specific issue. Return exactly one JSON object with decision, independent_answer, issues, and a "
    "short check. No markdown."
)
SCHEMA = {
    "name": "critic_decision",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "decision": {"type": "string", "enum": ["accept", "revise"]},
            "independent_answer": {"type": "string", "minLength": 1},
            "issues": {"type": "array", "items": {"type": "string"}},
            "check": {"type": "string"},
        },
        "required": ["decision", "independent_answer", "issues", "check"],
        "additionalProperties": False,
    },
}


def clean_answer(text: str | None) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def get_reasoning(message) -> str:
    return getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None) or ""


def lookup_problems(rows: list[dict]) -> dict[str, str]:
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    wanted = {str(r["unique_id"]) for r in rows}
    found = {}
    for item in ds:
        uid = str(item.get("unique_id"))
        if uid in wanted:
            found[uid] = item["problem"]
            if len(found) == len(wanted):
                break
    missing = wanted - found.keys()
    if missing:
        raise RuntimeError(f"Could not find MATH-500 IDs: {sorted(missing)[:5]}")
    return found


async def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=str(here / "100row_results.jsonl"))
    ap.add_argument("--output", default=str(here / "100row_failed_critique_revision.jsonl"))
    ap.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"), help="Active Cloudflare endpoint ending in /v1")
    ap.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    ap.add_argument("--limit", type=int, help="Optional smoke-test limit")
    ap.add_argument("--actor-max-tokens", type=int, default=4028)
    ap.add_argument("--critic-max-tokens", type=int, default=1024)
    args = ap.parse_args()
    if not args.base_url:
        ap.error("Set OPENAI_BASE_URL or pass --base-url to the current Cloudflare /v1 endpoint")
    if not args.api_key:
        ap.error("Set OPENAI_API_KEY or pass --api-key")

    with Path(args.results).open(encoding="utf-8") as f:
        prior_rows = [json.loads(line) for line in f if line.strip()]
    failed = [r for r in prior_rows if r.get("correct") is False]
    if args.limit is not None:
        failed = failed[: args.limit]
    if not failed:
        print("No failed rows selected.")
        return
    problems = lookup_problems(failed)
    client = AsyncOpenAI(base_url=args.base_url.rstrip("/"), api_key=args.api_key, timeout=180)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Selected {len(failed)} failed rows of {len(prior_rows)}; endpoint={args.base_url}")

    with out_path.open("w", encoding="utf-8") as out:
        for i, prior in enumerate(failed, 1):
            uid = str(prior["unique_id"])
            problem = problems[uid]
            draft = prior.get("prediction") or ""
            # Correctness and gold are only used locally for row selection; neither is sent to the model.
            record = {
                "row": prior.get("row"), "unique_id": prior.get("unique_id"),
                "problem": problem, "prior_failed_draft": draft,
                "critic": None, "actor_revision": None, "errors": {},
            }

            started = time.perf_counter()
            try:
                response = await client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": CRITIC_SYSTEM},
                        {"role": "user", "content": f"Problem:\n{problem}\n\nActor draft to check:\n{draft or '[empty draft]'}"},
                    ],
                    max_tokens=args.critic_max_tokens, seed=42, temperature=0.2, top_p=0.95,
                    response_format={"type": "json_schema", "json_schema": SCHEMA},
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                msg = response.choices[0].message
                raw = msg.content or ""
                try:
                    parsed = json.loads(raw)
                    if parsed.get("decision") not in {"accept", "revise"}:
                        raise ValueError("invalid decision")
                    parse_error = None
                    if response.choices[0].finish_reason == "length":
                        parse_error = "critic response truncated at max_tokens"
                except Exception as exc:
                    parsed, parse_error = None, f"{type(exc).__name__}: {exc}"
                critic = {
                    "text": raw, "parsed": parsed, "parse_error": parse_error,
                    "reasoning": get_reasoning(msg),
                    "tokens": response.usage.completion_tokens if response.usage else None,
                    "seconds": time.perf_counter() - started,
                    "finish_reason": response.choices[0].finish_reason,
                }
            except Exception as exc:
                critic = {"text": "", "parsed": None, "parse_error": f"{type(exc).__name__}: {exc}",
                          "reasoning": "", "tokens": None, "seconds": time.perf_counter() - started,
                          "finish_reason": None}
                record["errors"]["critic"] = critic["parse_error"]
            record["critic"] = critic

            # Always issue the revision on these known failed cases, even if critic says accept.
            review = json.dumps(critic["parsed"], ensure_ascii=False) if critic["parsed"] else (
                critic["text"] or "[critic call failed; independently re-solve]"
            )
            started = time.perf_counter()
            try:
                response = await client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": ACTOR_SYSTEM +
                         " Evaluate the critique rather than accepting it blindly. Correct valid issues and preserve sound work."},
                        {"role": "user", "content": (
                            f"Problem:\n{problem}\n\nYour prior failed draft:\n{draft}"
                            f"\n\nCritic review (JSON when valid):\n{review}"
                            "\n\nWrite the best corrected solution with the exact answer in \\boxed{...}."
                        )},
                    ],
                    max_tokens=args.actor_max_tokens, seed=42, temperature=0.6, top_p=0.95,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                msg = response.choices[0].message
                revision = {
                    "text": clean_answer(msg.content), "reasoning": get_reasoning(msg),
                    "tokens": response.usage.completion_tokens if response.usage else None,
                    "seconds": time.perf_counter() - started,
                    "finish_reason": response.choices[0].finish_reason,
                }
            except Exception as exc:
                revision = None
                record["errors"]["actor_revision"] = f"{type(exc).__name__}: {exc}"
            record["actor_revision"] = revision
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"Finished {i}/{len(failed)} (row={record['row']}, id={uid})")

    await client.close()
    print(f"Saved inference output: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
