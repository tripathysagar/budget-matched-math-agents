#!/usr/bin/env python3
"""Paired test: direct self-revision vs self-critique then revision.

Both paths start from the same baseline draft on the same deterministic MATH-500
rows. Gold answers are used only by the local scorer, never in model prompts.
"""
import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path

from datasets import load_dataset
from math_verify import parse, verify
from openai import AsyncOpenAI

MODEL = "Qwen/Qwen3-0.6B"
ACTOR_SYSTEM = r"Solve the problem carefully. Give a concise derivation and finish with the answer in \boxed{...}."
DIRECT_REVISION_SYSTEM = """Re-solve the problem independently, then review your previous draft. Preserve correct
work, repair any errors, and give a concise derivation ending in a boxed final answer. Do not merely
repeat the previous answer; check the decisive reasoning."""
CRITIC_SYSTEM = """Independently audit the actor's solution against the problem. Recompute the decisive
steps instead of judging by plausibility. Identify the weakest or most consequential step. If you
find an error, quote that exact step, explain the mathematical problem, and give a correction. Accept
only when you can check the decisive reasoning and answer; if uncertain, say uncertain. Do not use or
claim access to a gold answer. Return exactly the required JSON."""
CRITIC_SCHEMA = {"name": "self_critique", "strict": True, "schema": {
    "type": "object", "properties": {
        "verdict": {"type": "string", "enum": ["revise", "accept", "uncertain"]},
        "issues": {"type": "array", "items": {"type": "string"}},
        "key_step": {"type": "string"},
        "check": {"type": "string"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    }, "required": ["verdict", "issues", "key_step", "check", "confidence"],
    "additionalProperties": False,
}}
CRITIQUE_REVISION_SYSTEM = """Revise your solution using the self-critique. The critique may be mistaken, so check its
claims yourself against the problem. Correct valid issues, preserve sound work, and provide a concise
derivation ending with the exact answer in \\boxed{...}."""


def boxed_answers(text):
    found, cursor, text = [], 0, text or ""
    while True:
        match = re.search(r"\\boxed\s*\{", text[cursor:])
        if not match:
            break
        start = cursor + match.end()
        depth, end = 1, start
        while end < len(text):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    payload = text[start:end].strip()
                    if payload:
                        found.append(payload)
                    cursor = end + 1
                    break
            end += 1
        else:
            break
    return found


def check_format(text):
    answers = boxed_answers(text)
    if not answers:
        return {"regex": "failed", "parse": "not_run", "reason": "no complete boxed answer"}
    try:
        parsed = parse(r"\boxed{" + answers[-1] + "}", parsing_timeout=5)
        return {"regex": "passed", "parse": "passed" if parsed else "failed",
                "reason": "answer parseability only; not proof verification"}
    except Exception as exc:
        return {"regex": "passed", "parse": "error", "reason": f"{type(exc).__name__}: {exc}"}


def score(text, gold, finish_reason):
    if finish_reason == "length":
        return None
    answers = boxed_answers(text)
    if not answers:
        return None
    try:
        actual = parse(r"\boxed{" + answers[-1] + "}", parsing_timeout=5)
        expected = parse(r"\boxed{" + str(gold) + "}", parsing_timeout=5)
        return bool(actual and expected and verify(actual, expected)) if actual and expected else None
    except Exception:
        return None


async def request(client, messages, budget, retry_budget, seed, temperature, schema=None):
    def params(max_tokens):
        body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens,
                "seed": seed, "temperature": temperature, "top_p": 0.95,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": schema}
        return body

    started = time.perf_counter()
    response = await client.chat.completions.create(**params(budget))
    choice = response.choices[0]
    attempts = 1
    total_tokens = response.usage.completion_tokens if response.usage else None
    if choice.finish_reason == "length" and retry_budget > budget:
        response = await client.chat.completions.create(**params(retry_budget))
        choice = response.choices[0]
        attempts = 2
        retry_tokens = response.usage.completion_tokens if response.usage else None
        total_tokens = (total_tokens or 0) + retry_tokens if retry_tokens is not None else None
    return {"text": choice.message.content or "", "finish_reason": choice.finish_reason,
            "tokens": total_tokens,
            "attempts": attempts, "seconds": time.perf_counter() - started}


def parse_critique(response):
    if response["finish_reason"] == "length":
        return None, "critique truncated after budget escalation"
    try:
        obj = json.loads(response["text"])
        if obj.get("verdict") not in {"revise", "accept", "uncertain"}:
            raise ValueError("invalid verdict")
        if not isinstance(obj.get("issues"), list) or not all(isinstance(x, str) for x in obj["issues"]):
            raise ValueError("issues must be an array of strings")
        if not all(isinstance(obj.get(k), str) for k in ("key_step", "check", "confidence")):
            raise ValueError("key_step, check, and confidence must be strings")
        if obj["verdict"] == "revise" and not obj["issues"]:
            raise ValueError("revise verdict has no stated issue")
        if obj["verdict"] == "accept" and obj["issues"]:
            raise ValueError("accept verdict contains issues")
        return obj, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


async def run_revision(client, problem, draft, gold, epoch, args, with_critique):
    current_score = score(draft["text"], gold, draft["finish_reason"])
    format_feedback = json.dumps(check_format(draft["text"]), ensure_ascii=False)
    event = {"epoch": epoch, "input_solution": draft["text"],
             "input_correct": current_score, "input_format_check": json.loads(format_feedback)}
    calls, tokens = 0, 0
    if with_critique:
        critique_response = await request(client, [
            {"role": "system", "content": CRITIC_SYSTEM},
            {"role": "user", "content": (f"Problem:\n{problem}\n\nActor draft to critique:\n{draft['text']}"
                                             f"\n\nDeterministic boxed-answer check:\n{format_feedback}")},
        ], args.critic_tokens, args.critic_retry_tokens, args.seed + epoch, args.critic_temperature, CRITIC_SCHEMA)
        calls += critique_response["attempts"]
        tokens += critique_response["tokens"] or 0
        critique, critique_error = parse_critique(critique_response)
        event.update({"critique": critique, "critique_raw": critique_response["text"] if critique is None else None,
                      "critique_error": critique_error, "critique_finish_reason": critique_response["finish_reason"]})
        revision_feedback = json.dumps(critique if critique else {
            "verdict": "uncertain", "raw": critique_response["text"], "error": critique_error
        }, ensure_ascii=False)
        system = CRITIQUE_REVISION_SYSTEM
        user = (f"Problem:\n{problem}\n\nYour current solution:\n{draft['text']}"
                f"\n\nDeterministic boxed-answer check:\n{format_feedback}"
                f"\n\nYour self-critique:\n{revision_feedback}"
                "\n\nRecheck the issue and return your best complete solution.")
    else:
        system = DIRECT_REVISION_SYSTEM
        user = (f"Problem:\n{problem}\n\nYour previous solution:\n{draft['text']}"
                f"\n\nDeterministic boxed-answer check:\n{format_feedback}"
                "\n\nRe-solve and check it independently. Return your best complete solution.")

    refined = await request(client, [
        {"role": "system", "content": system}, {"role": "user", "content": user}
    ], args.actor_tokens, args.actor_retry_tokens, args.seed + epoch, args.actor_temperature)
    calls += refined["attempts"]
    tokens += refined["tokens"] or 0
    event.update({"refinement_skipped": False, "refined_solution": refined["text"],
                  "refined_finish_reason": refined["finish_reason"],
                  "refined_format_check": check_format(refined["text"]),
                  "refined_correct": score(refined["text"], gold, refined["finish_reason"]),
                  "refined_tokens": refined["tokens"], "tokens_total": tokens,
                  "calls": calls, "seconds": refined["seconds"]})
    return refined, event, calls, tokens


async def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
    ap.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "sk-local-vllm-key"))
    ap.add_argument("--output", default=str(here / "self_critique_paired_50rows.jsonl"))
    ap.add_argument("--rows", type=int, default=50)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--dataset-seed", type=int, default=42)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--actor-tokens", type=int, default=1536)
    ap.add_argument("--actor-retry-tokens", type=int, default=3072)
    ap.add_argument("--critic-tokens", type=int, default=640)
    ap.add_argument("--critic-retry-tokens", type=int, default=1280)
    ap.add_argument("--actor-temperature", type=float, default=0.4)
    ap.add_argument("--critic-temperature", type=float, default=0.0)
    args = ap.parse_args()
    if not args.base_url:
        ap.error("Set OPENAI_BASE_URL or pass the active tunnel /v1 URL")
    if args.rows < 1 or args.epochs < 1:
        ap.error("--rows and --epochs must be positive")

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test").shuffle(seed=args.dataset_seed).select(range(args.rows))
    client = AsyncOpenAI(base_url=args.base_url.rstrip("/"), api_key=args.api_key, timeout=300, max_retries=0)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows_out = []
    try:
        for index, item in enumerate(ds, 1):
            started = time.perf_counter()
            row = {"row": index - 1, "unique_id": item.get("unique_id"), "problem": item["problem"],
                   "gold_answer": item["answer"]}
            print(f"Starting {index}/{len(ds)} row={row['row']} uid={row['unique_id']}", flush=True)
            try:
                baseline = await request(client, [
                    {"role": "system", "content": ACTOR_SYSTEM},
                    {"role": "user", "content": row["problem"]},
                ], args.actor_tokens, args.actor_retry_tokens, args.seed, args.actor_temperature)
                row["baseline"] = {"text": baseline["text"], "finish_reason": baseline["finish_reason"],
                                    "format_check": check_format(baseline["text"]),
                                    "correct": score(baseline["text"], row["gold_answer"], baseline["finish_reason"]),
                                    "tokens": baseline["tokens"], "attempts": baseline["attempts"]}
                arms = {}
                for arm, with_critique in (("direct_revision", False), ("self_critique", True)):
                    draft = baseline
                    epochs = []
                    arm_calls = 0
                    arm_tokens = 0
                    for epoch in range(1, args.epochs + 1):
                        draft, event, calls, tokens = await run_revision(
                            client, row["problem"], draft, row["gold_answer"], epoch, args, with_critique)
                        epochs.append(event)
                        arm_calls += calls
                        arm_tokens += tokens
                        if event.get("refinement_skipped"):
                            break
                    arms[arm] = {"epochs": epochs,
                                 "final_correct": score(draft["text"], row["gold_answer"], draft["finish_reason"]),
                                 "final_solution": draft["text"], "calls": arm_calls, "tokens": arm_tokens}
                row["arms"] = arms
                row["seconds"] = time.perf_counter() - started
                rows_out.append(row)
                print(f"Finished {index}/{len(ds)} baseline={row['baseline']['correct']} "
                      f"direct={arms['direct_revision']['final_correct']} "
                      f"critique={arms['self_critique']['final_correct']}", flush=True)
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                row["seconds"] = time.perf_counter() - started
                rows_out.append(row)
                print(f"Failed row={row['row']}: {type(exc).__name__}: {exc}", flush=True)
            out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows_out), encoding="utf-8")
    finally:
        await client.close()

    valid = [r for r in rows_out if "arms" in r]
    n = len(valid)
    summary = {"model": MODEL, "rows_requested": args.rows, "rows_completed": n,
               "rows_failed": len(rows_out) - n, "baseline_correct": sum(r["baseline"]["correct"] is True for r in valid),
               "baseline_scorable": sum(r["baseline"]["correct"] is not None for r in valid), "arms": {}}
    for arm in ("direct_revision", "self_critique"):
        output = [r["arms"][arm] for r in valid]
        summary["arms"][arm] = {
            "correct": sum(r["final_correct"] is True for r in output),
            "scorable": sum(r["final_correct"] is not None for r in output),
            "accuracy_all_rows": sum(r["final_correct"] is True for r in output) / n if n else None,
            "fixed_vs_baseline": sum(r["baseline"]["correct"] is False and r["arms"][arm]["final_correct"] is True for r in valid),
            "regressed_vs_baseline": sum(r["baseline"]["correct"] is True and r["arms"][arm]["final_correct"] is False for r in valid),
            "mean_calls": sum(r["calls"] for r in output) / n if n else None,
            "mean_tokens": sum(r["tokens"] for r in output) / n if n else None,
            "mean_epochs": sum(len(r["epochs"]) for r in output) / n if n else None,
        }
    critiques = [e for r in valid for e in r["arms"]["self_critique"]["epochs"] if "critique" in e]
    scored = [e for e in critiques if e.get("input_correct") is not None and e.get("critique")]
    summary["critic"] = {
        "valid_decisions": len(scored),
        "accepts": sum(e["critique"]["verdict"] == "accept" for e in scored),
        "revisions": sum(e["critique"]["verdict"] == "revise" for e in scored),
        "uncertain": sum(e["critique"]["verdict"] == "uncertain" for e in scored),
        "accept_precision": (sum(e["input_correct"] is True for e in scored if e["critique"]["verdict"] == "accept") /
                             sum(e["critique"]["verdict"] == "accept" for e in scored)) if any(e["critique"]["verdict"] == "accept" for e in scored) else None,
        "revise_precision": (sum(e["input_correct"] is False for e in scored if e["critique"]["verdict"] == "revise") /
                             sum(e["critique"]["verdict"] == "revise" for e in scored)) if any(e["critique"]["verdict"] == "revise" for e in scored) else None,
        "parse_errors": sum(e.get("critique_error") is not None for e in critiques),
    }
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved results: {out_path}\nSaved summary: {summary_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())

