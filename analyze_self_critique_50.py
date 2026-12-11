#!/usr/bin/env python3
"""Compute paired accuracy and critic-calibration metrics for the 50-row run."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "self_critique_paired_50rows.jsonl"


def counts(values):
    return {"correct": sum(v is True for v in values),
            "incorrect": sum(v is False for v in values),
            "unscorable": sum(v is None for v in values)}


def main():
    rows = [json.loads(line) for line in RESULTS.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if "arms" in r]
    summary = {"rows": len(rows), "baseline": counts([r["baseline"]["correct"] for r in rows]),
               "arms": {}, "paired_final": {}, "baseline_transitions": {}, "critic": {}}
    for arm in ("direct_revision", "self_critique"):
        summary["arms"][arm] = {
            "epochs": [counts([r["arms"][arm]["epochs"][i].get("refined_correct") for r in rows]) for i in range(2)],
            "final": counts([r["arms"][arm]["final_correct"] for r in rows]),
            "mean_calls": sum(r["arms"][arm]["calls"] for r in rows) / len(rows),
            "mean_tokens": sum(r["arms"][arm]["tokens"] for r in rows) / len(rows),
        }
    paired = {"both_correct": 0, "critique_only_correct": 0, "direct_only_correct": 0,
              "both_incorrect": 0, "unscorable": 0}
    transitions = {arm: {"fixed": 0, "regressed": 0, "same": 0, "unscorable": 0}
                   for arm in ("direct_revision", "self_critique")}
    for row in rows:
        baseline = row["baseline"]["correct"]
        direct = row["arms"]["direct_revision"]["final_correct"]
        critique = row["arms"]["self_critique"]["final_correct"]
        for arm, result in (("direct_revision", direct), ("self_critique", critique)):
            if baseline is None or result is None:
                key = "unscorable"
            elif baseline is False and result is True:
                key = "fixed"
            elif baseline is True and result is False:
                key = "regressed"
            else:
                key = "same"
            transitions[arm][key] += 1
        if direct is None or critique is None:
            paired["unscorable"] += 1
        elif direct and critique:
            paired["both_correct"] += 1
        elif critique:
            paired["critique_only_correct"] += 1
        elif direct:
            paired["direct_only_correct"] += 1
        else:
            paired["both_incorrect"] += 1
    summary["paired_final"] = paired
    summary["baseline_transitions"] = transitions

    decisions = [e for row in rows for e in row["arms"]["self_critique"]["epochs"] if e.get("critique")]
    evaluable = [e for e in decisions if e.get("input_correct") is not None]
    accept = [e for e in evaluable if e["critique"]["verdict"] == "accept"]
    revise = [e for e in evaluable if e["critique"]["verdict"] == "revise"]
    wrong_count = sum(e["input_correct"] is False for e in evaluable)
    summary["critic"] = {
        "evaluable_decisions": len(evaluable),
        "verdicts": {v: sum(e["critique"]["verdict"] == v for e in evaluable)
                     for v in ("accept", "revise", "uncertain")},
        "parse_errors": sum(e.get("critique_error") is not None
                             for row in rows for e in row["arms"]["self_critique"]["epochs"]),
        "coverage_non_uncertain": (len(accept) + len(revise)) / len(evaluable) if evaluable else None,
        "accept_precision": sum(e["input_correct"] is True for e in accept) / len(accept) if accept else None,
        "revise_precision": sum(e["input_correct"] is False for e in revise) / len(revise) if revise else None,
        "revise_recall_on_wrong_drafts": sum(e["input_correct"] is False for e in revise) / wrong_count if wrong_count else None,
    }
    path = RESULTS.with_suffix(".analysis.json")
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

