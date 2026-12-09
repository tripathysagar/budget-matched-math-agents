#!/usr/bin/env python3
"""Paired inference: direct actor retry vs skeptical critic then actor revision."""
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
DIRECT_SYSTEM = (
    ACTOR_SYSTEM + " Re-solve independently from the problem. Treat the previous draft as untrusted context; "
    "check the key reasoning and arithmetic, and do not repeat it unless you verify it."
)
CRITIC_SYSTEM = (
    "You are auditing a math solution that may contain a subtle error. Solve the problem independently first. "
    "Then check the actor draft step by step, including assumptions, algebra, arithmetic, units, and whether "
    "the final answer actually satisfies the problem. Do not accept merely because the work looks plausible. "
    "Return independent_answer as only your concise final answer. Accept only when your independent answer "
    "matches and you have verified the draft's reasoning; if uncertain, return revise and name the specific "
    "check that failed. Return exactly the required JSON fields, without markdown."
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


def get_reasoning(message):
    return getattr(message, "reasoning", None) or getattr(message, "reasoning_content", None) or ""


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


async def request(client, model, messages, max_tokens, temperature, thinking):
    started = time.perf_counter()
    response = await client.chat.completions.create(
        model=model, messages=messages, max_tokens=max_tokens, seed=42,
        temperature=temperature, top_p=0.95,
        extra_body={"chat_template_kwargs": {"enable_thinking": thinking}},
    )
    msg = response.choices[0].message
    return {"text": clean(msg.content), "reasoning": get_reasoning(msg),
            "tokens": response.usage.completion_tokens if response.usage else None,
            "seconds": time.perf_counter() - started,
            "finish_reason": response.choices[0].finish_reason}


async def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=str(here / "100row_results.jsonl"))
    ap.add_argument("--output", default=str(here / "100row_failed_comparison.jsonl"))
    ap.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
    ap.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    ap.add_argument("--limit", type=int, help="Optional smoke-test limit")
    args = ap.parse_args()
    if not args.base_url:
        ap.error("Set OPENAI_BASE_URL or pass the current Cloudflare /v1 endpoint")
    if not args.api_key:
        ap.error("Set OPENAI_API_KEY or pass --api-key")
    rows = [json.loads(x) for x in open(args.results, encoding="utf-8") if x.strip()]
    failed = [r for r in rows if r.get("correct") is False]
    if args.limit is not None:
        failed = failed[:args.limit]
    if not failed:
        print("No failed rows selected")
        return
    problems = load_problems(failed)
    client = AsyncOpenAI(base_url=args.base_url.rstrip("/"), api_key=args.api_key, timeout=180)
    outpath = Path(args.output)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    with outpath.open("w", encoding="utf-8") as out:
        for i, row in enumerate(failed, 1):
            problem = problems[str(row["unique_id"])]
            draft = row.get("prediction") or ""
            record = {"row": row["row"], "unique_id": row["unique_id"], "problem": problem,
                      "prior_failed_draft": draft, "direct_actor_retry": None,
                      "skeptical_critic": None, "skeptical_revision": None, "errors": {}}
            # Arm A: one actor-only retry. The old answer is supplied as context but not as authority.
            try:
                record["direct_actor_retry"] = await request(
                    client, MODEL,
                    [{"role": "system", "content": DIRECT_SYSTEM},
                     {"role": "user", "content": f"Problem:\n{problem}\n\nPrevious draft to audit, not trust:\n{draft}"}],
                    4028, 0.6, False)
            except Exception as exc:
                record["errors"]["direct_actor_retry"] = f"{type(exc).__name__}: {exc}"
            # Arm B: skeptical independent critic, then actor receives the critique and prior draft.
            try:
                response = await client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "system", "content": CRITIC_SYSTEM},
                              {"role": "user", "content": f"Problem:\n{problem}\n\nActor draft to audit:\n{draft}"}],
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
                critic = {"text": raw, "parsed": parsed, "parse_error": parse_error,
                          "reasoning": get_reasoning(msg),
                          "tokens": response.usage.completion_tokens if response.usage else None,
                          "finish_reason": response.choices[0].finish_reason}
                record["skeptical_critic"] = critic
            except Exception as exc:
                critic = {"text": "", "parsed": None, "parse_error": f"{type(exc).__name__}: {exc}"}
                record["skeptical_critic"] = critic
                record["errors"]["skeptical_critic"] = critic["parse_error"]
            review = json.dumps(critic["parsed"], ensure_ascii=False) if critic["parsed"] else (
                critic["text"] or "[critic call failed; independently re-solve]")
            try:
                record["skeptical_revision"] = await request(
                    client, MODEL,
                    [{"role": "system", "content": ACTOR_SYSTEM +
                      " Evaluate the critique rather than accepting it blindly. Correct valid issues and preserve sound work."},
                     {"role": "user", "content": (
                         f"Problem:\n{problem}\n\nYour prior draft:\n{draft}"
                         f"\n\nCritic review (JSON when valid):\n{review}"
                         "\n\nWrite the best corrected solution with the exact answer in \\boxed{...}.")}],
                    4028, 0.6, False)
            except Exception as exc:
                record["errors"]["skeptical_revision"] = f"{type(exc).__name__}: {exc}"
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"Finished {i}/{len(failed)} (row={row['row']})")
    await client.close()
    print(f"Saved: {outpath}")


if __name__ == "__main__":
    asyncio.run(main())
