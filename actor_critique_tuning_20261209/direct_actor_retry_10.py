#!/usr/bin/env python3
"""Run a direct actor-only retry on the first N rows in the saved 100-row run."""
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
SYSTEM = (
    "Solve the math problem carefully. Show a concise derivation and finish with the exact final answer in \\boxed{...}. "
    "Re-solve independently from the problem. Treat the previous draft as untrusted context; check the key reasoning "
    "and arithmetic, and do not repeat it unless you verify it."
)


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
        raise RuntimeError(f"Could not find IDs: {sorted(wanted - found.keys())[:5]}")
    return found


async def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=str(here / "100row_results.jsonl"))
    ap.add_argument("--output", default=str(here / "10row_direct_retry.jsonl"))
    ap.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
    ap.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    ap.add_argument("--n-rows", type=int, default=10)
    args = ap.parse_args()
    if not args.base_url:
        ap.error("Set OPENAI_BASE_URL or pass the active Cloudflare /v1 endpoint")
    if not args.api_key:
        ap.error("Set OPENAI_API_KEY or pass --api-key")
    with open(args.results, encoding="utf-8") as f:
        source = [json.loads(line) for line in f if line.strip()]
    selected = source[: args.n_rows]
    problems = load_problems(selected)
    client = AsyncOpenAI(base_url=args.base_url.rstrip("/"), api_key=args.api_key, timeout=180)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as out:
        for i, row in enumerate(selected, 1):
            problem = problems[str(row["unique_id"])]
            draft = row.get("initial_prediction") or ""
            record = {"row": row["row"], "unique_id": row["unique_id"],
                      "problem": problem, "initial_actor_draft": draft,
                      "actor_retry": None, "error": None}
            started = time.perf_counter()
            try:
                response = await client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "system", "content": SYSTEM},
                              {"role": "user", "content": (
                                  f"Problem:\n{problem}\n\nPrevious actor draft (may be empty or wrong):\n{draft}"
                              )}],
                    max_tokens=4028, seed=42, temperature=0.6, top_p=0.95,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                msg = response.choices[0].message
                text = re.sub(r"<think>.*?</think>", "", msg.content or "", flags=re.S).strip()
                record["actor_retry"] = {
                    "text": text,
                    "reasoning": getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or "",
                    "tokens": response.usage.completion_tokens if response.usage else None,
                    "seconds": time.perf_counter() - started,
                    "finish_reason": response.choices[0].finish_reason,
                }
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"Finished {i}/{len(selected)} (row={row['row']})")
    await client.close()
    print(f"Saved: {output}")


if __name__ == "__main__":
    asyncio.run(main())
