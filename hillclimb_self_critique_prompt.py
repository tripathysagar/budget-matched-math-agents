#!/usr/bin/env python3
"""Test one self-critique prompt mutation on frozen 50-row baseline drafts.

Rows 0-39 form the tuning slice; rows 40-49 are reported separately as an
internal validation slice. Only the critic prompt changes from the prior run.
"""
import argparse
import asyncio
import json
import os
import time
from pathlib import Path

from openai import AsyncOpenAI

from self_critique_paired_50 import (
    CRITIQUE_REVISION_SYSTEM,
    check_format,
    request,
    score,
)

MODEL = "Qwen/Qwen3-0.6B"
MUTATED_CRITIC_SYSTEM = """Audit the draft by checking the decisive mathematical steps, not by trying to certify the entire proof.
First identify the single most important equation, calculation, substitution, or logical step. Recompute or
test that step independently against the problem. Be decisive when the check resolves the issue:

- Use error_found when you can point to a specific false step and explain a correction.
- Use no_error_found when you checked the decisive step and found no concrete error.
- Use cannot_check only when necessary information is missing or notation cannot be interpreted.

Return exactly the required JSON. `checked_step` is the step you tested, not necessarily an error.
`correction` must be nonempty only when verdict is error_found. Never use or claim access to a gold answer."""
MUTATED_CRITIC_SCHEMA = {"name": "step_audit", "strict": True, "schema": {
    "type": "object", "properties": {
        "verdict": {"type": "string", "enum": ["error_found", "no_error_found", "cannot_check"]},
        "checked_step": {"type": "string"},
        "reason": {"type": "string"},
        "correction": {"type": "string"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    }, "required": ["verdict", "checked_step", "reason", "correction", "confidence"],
    "additionalProperties": False,
}}


def parse_mutated_critique(response):
    if response["finish_reason"] == "length":
        return None, "critic truncated after budget escalation"
    try:
        value = json.loads(response["text"])
        if value.get("verdict") not in {"error_found", "no_error_found", "cannot_check"}:
            raise ValueError("invalid verdict")
        if not all(isinstance(value.get(k), str) for k in ("checked_step", "reason", "correction")):
            raise ValueError("checked_step, reason, and correction must be strings")
        if not isinstance(value.get("confidence"), str):
            raise ValueError("confidence must be a string")
        if value["verdict"] == "error_found" and not (value["checked_step"].strip() and value["correction"].strip()):
            raise ValueError("error_found requires the checked step and a correction")
        return value, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def summarize(rows, prior, arm, start, end):
    selected = [r for r in rows if start <= int(r["row"]) < end]
    prior_by_uid = {str(r["unique_id"]): r for r in prior}
    n = len(selected)
    prior_scores, direct_scores, candidate_scores = [], [], []
    for row in selected:
        old = prior_by_uid[str(row["unique_id"])]
        prior_scores.append(old["arms"]["self_critique"]["final_correct"])
        direct_scores.append(old["arms"]["direct_revision"]["final_correct"])
        candidate_scores.append(row["final_correct"])
    candidate_fixes = sum(prior_by_uid[str(r["unique_id"])]["baseline"]["correct"] is False and
                           r["final_correct"] is True for r in selected)
    candidate_regressions = sum(prior_by_uid[str(r["unique_id"])]["baseline"]["correct"] is True and
                                r["final_correct"] is False for r in selected)
    prior_fixes = sum(prior_by_uid[str(r["unique_id"])]["baseline"]["correct"] is False and
                      prior_by_uid[str(r["unique_id"])]["arms"]["self_critique"]["final_correct"] is True
                      for r in selected)
    prior_regressions = sum(prior_by_uid[str(r["unique_id"])]["baseline"]["correct"] is True and
                            prior_by_uid[str(r["unique_id"])]["arms"]["self_critique"]["final_correct"] is False
                            for r in selected)
    def count(values):
        return {"correct": sum(x is True for x in values),
                "incorrect": sum(x is False for x in values),
                "unscorable": sum(x is None for x in values),
                "accuracy_all_rows": sum(x is True for x in values) / n if n else None}
    return {
        "rows": n,
        "baseline": count([prior_by_uid[str(r["unique_id"])]["baseline"]["correct"] for r in selected]),
        "direct_revision": count(direct_scores),
        "prior_self_critique": count(prior_scores),
        "candidate_self_critique": count(candidate_scores),
        "prior_fixes": prior_fixes,
        "prior_regressions": prior_regressions,
        "candidate_fixes": candidate_fixes,
        "candidate_regressions": candidate_regressions,
        "candidate_mean_tokens": sum(r["tokens"] for r in selected) / n if n else None,
    }


async def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", default=str(here / "self_critique_paired_50rows.jsonl"))
    ap.add_argument("--output", default=str(here / "self_critique_hillclimb_step1_50rows.jsonl"))
    ap.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL"))
    ap.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY", "sk-local-vllm-key"))
    ap.add_argument("--actor-tokens", type=int, default=1536)
    ap.add_argument("--actor-retry-tokens", type=int, default=3072)
    ap.add_argument("--critic-tokens", type=int, default=640)
    ap.add_argument("--critic-retry-tokens", type=int, default=1280)
    ap.add_argument("--actor-temperature", type=float, default=0.4)
    ap.add_argument("--critic-temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=2)
    args = ap.parse_args()
    if not args.base_url:
        ap.error("Set OPENAI_BASE_URL or pass the active tunnel /v1 URL")
    with Path(args.source).open(encoding="utf-8") as f:
        prior = [json.loads(line) for line in f if line.strip()]
    prior = [r for r in prior if "baseline" in r and "arms" in r]
    if not prior:
        ap.error("No completed 50-row paired results found")

    client = AsyncOpenAI(base_url=args.base_url.rstrip("/"), api_key=args.api_key, timeout=300, max_retries=0)
    records = []
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        for index, row in enumerate(prior, 1):
            start = time.perf_counter()
            draft = {"text": row["baseline"]["text"], "finish_reason": row["baseline"]["finish_reason"]}
            epochs = []
            calls, tokens = 0, 0
            for epoch in range(1, args.epochs + 1):
                format_feedback = json.dumps(check_format(draft["text"]), ensure_ascii=False)
                critique_response = await request(client, [
                    {"role": "system", "content": MUTATED_CRITIC_SYSTEM},
                    {"role": "user", "content": (f"Problem:\n{row['problem']}\n\nActor draft:\n{draft['text']}"
                                                     f"\n\nBoxed-answer check:\n{format_feedback}")},
                ], args.critic_tokens, args.critic_retry_tokens, args.seed + epoch, args.critic_temperature, MUTATED_CRITIC_SCHEMA)
                critique, critique_error = parse_mutated_critique(critique_response)
                if critique:
                    critique = {**critique,
                                "verdict": {"error_found": "revise", "no_error_found": "accept",
                                            "cannot_check": "uncertain"}[critique["verdict"]]}
                refinement_context = json.dumps(critique if critique else {
                    "verdict": "uncertain", "raw": critique_response["text"], "error": critique_error
                }, ensure_ascii=False)
                refined = await request(client, [
                    {"role": "system", "content": CRITIQUE_REVISION_SYSTEM},
                    {"role": "user", "content": (
                        f"Problem:\n{row['problem']}\n\nCurrent solution:\n{draft['text']}"
                        f"\n\nDeterministic boxed-answer check:\n{format_feedback}"
                        f"\n\nSelf-critique:\n{refinement_context}"
                        "\n\nCheck the critique and produce your best concise solution."
                    )},
                ], args.actor_tokens, args.actor_retry_tokens, args.seed + epoch, args.actor_temperature)
                epoch_calls = critique_response["attempts"] + refined["attempts"]
                epoch_tokens = (critique_response["tokens"] or 0) + (refined["tokens"] or 0)
                calls += epoch_calls
                tokens += epoch_tokens
                epochs.append({
                    "epoch": epoch,
                    "input_correct": score(draft["text"], row["gold_answer"], draft["finish_reason"]),
                    "critique": critique,
                    "critique_raw": critique_response["text"] if critique is None else None,
                    "critique_error": critique_error,
                    "critique_finish_reason": critique_response["finish_reason"],
                    "refined_correct": score(refined["text"], row["gold_answer"], refined["finish_reason"]),
                    "refined_solution": refined["text"],
                    "refined_finish_reason": refined["finish_reason"],
                    "refined_format_check": check_format(refined["text"]),
                    "tokens": epoch_tokens,
                    "calls": epoch_calls,
                })
                draft = refined
            records.append({"row": row["row"], "unique_id": row["unique_id"],
                            "final_correct": score(draft["text"], row["gold_answer"], draft["finish_reason"]),
                            "final_solution": draft["text"], "epochs": epochs,
                            "tokens": tokens, "calls": calls, "seconds": time.perf_counter() - start})
            print(f"Finished {index}/{len(prior)} row={row['row']} "
                  f"baseline={row['baseline']['correct']} candidate={records[-1]['final_correct']}", flush=True)
            out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    finally:
        await client.close()

    train = summarize(records, prior, "self_critique", 0, 40)
    validation = summarize(records, prior, "self_critique", 40, 50)
    train_objective = (train["candidate_self_critique"]["correct"], -train["candidate_regressions"],
                       -train["candidate_mean_tokens"])
    old_objective = (train["prior_self_critique"]["correct"], -train["prior_regressions"],
                     -sum(prior[int(r["row"])]["arms"]["self_critique"]["tokens"] for r in prior[:40]) / 40)
    summary = {"candidate": "concrete-step audit; same model settings and revision prompt",
               "tuning_rows": "0-39", "internal_validation_rows": "40-49",
               "train": train, "internal_validation": validation,
               "hill_climb_objective": "maximize correct, then minimize regressions, then minimize tokens",
               "train_objective_candidate": train_objective, "train_objective_prior": old_objective,
               "candidate_accepted_on_tuning_slice": train_objective > old_objective,
               "note": "Rows 40-49 are an internal validation slice from a previously inspected run, not an untouched blind test set."}
    critique_records = [e for r in records for e in r["epochs"] if e["critique"]]
    evaluable = [e for e in critique_records if e["input_correct"] is not None]
    revise = [e for e in evaluable if e["critique"]["verdict"] == "revise"]
    wrong = [e for e in evaluable if e["input_correct"] is False]
    summary["candidate_critic"] = {
        "evaluable": len(evaluable),
        "verdict_counts": {v: sum(e["critique"]["verdict"] == v for e in evaluable)
                           for v in ("accept", "revise", "uncertain")},
        "parse_errors": sum(e["critique_error"] is not None for r in records for e in r["epochs"]),
        "revise_precision": sum(e["input_correct"] is False for e in revise) / len(revise) if revise else None,
        "revise_recall": sum(e["input_correct"] is False for e in revise) / len(wrong) if wrong else None,
    }
    summary_path = out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved results: {out}\nSaved summary: {summary_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())

