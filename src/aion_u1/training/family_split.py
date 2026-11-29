"""Create a capability-balanced, family-disjoint split of ALREADY approved SFT data.

This intentionally cannot grant approval or infer a license. It prevents
random prompt-only splitting of deterministic templates from masquerading
as out-of-family generalization evidence.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .data import TrainingDataError, read_jsonl, write_jsonl

EVAL_FAMILY = {
    "reasoning.logical": "alternating_sum",
    "instruction.structured_output": "aggregate_stats",
    "agent.tool_use": "file_metadata_tool",
}


def split_approved_by_family(
    rows: list[dict[str, Any]],
    evaluation: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if not rows:
        raise TrainingDataError("No approved data found")
    designated = dict(evaluation or EVAL_FAMILY)
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    groups: dict[str, set[str]] = {}
    train: list[dict] = []
    heldout: list[dict] = []
    for row in rows:
        identifier = row.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in seen_ids:
            raise TrainingDataError("Missing or duplicate SFT row ID")
        seen_ids.add(identifier)
        provenance = row.get("provenance")
        verified = row.get("verification")
        if not isinstance(provenance, dict) or not isinstance(verified, dict):
            raise TrainingDataError("Missing provenance or verification")
        if (verified.get("status") != "verified"
                or provenance.get("training_approved") is not True
                or provenance.get("license") in ("unreviewed", "unknown", None, "")):
            raise TrainingDataError("New data must be separately reviewed and approved")
        if provenance.get("generator") != "offline-v2":
            raise TrainingDataError("Family split only supports reviewed offline-v2 data")
        caps = row.get("capabilities")
        family = provenance.get("family")
        if not isinstance(caps, list) or len(caps) != 1 or not isinstance(family, str):
            raise TrainingDataError("Invalid capability/family")
        cap = caps[0]
        if cap not in designated:
            raise TrainingDataError("Unknown capability in split")
        messages = row.get("messages")
        if not isinstance(messages, list) or not messages or messages[0].get("role") != "user":
            raise TrainingDataError("Missing user messages")
        prompt = messages[0].get("content")
        if not isinstance(prompt, str) or not prompt or prompt in seen_prompts:
            raise TrainingDataError("Duplicate or missing training prompt")
        seen_prompts.add(prompt)
        groups.setdefault(cap, set()).add(family)
        (heldout if family == designated[cap] else train).append(row)
    for cap, family in designated.items():
        if len(groups.get(cap, set())) < 2 or family not in groups[cap]:
            raise TrainingDataError(f"Missing train/eval families for {cap}")

    train_groups = {(r["capabilities"][0], r["provenance"]["family"]) for r in train}
    eval_groups = {(r["capabilities"][0], r["provenance"]["family"]) for r in heldout}
    if not train or not heldout or train_groups & eval_groups:
        raise TrainingDataError("Invalid or overlapping family partition")
    train.sort(key=lambda r: r["id"])
    heldout.sort(key=lambda r: r["id"])
    return train, heldout, {
        "train_rows": len(train), "eval_rows": len(heldout),
        "train_families": sorted(f"{cap}/{family}" for cap, family in train_groups),
        "eval_families": sorted(f"{cap}/{family}" for cap, family in eval_groups),
        "family_overlap": 0,
        "training_approval": "checked; never auto-granted",
        "limitation": "Family-disjoint internal eval, not a broad independent capability benchmark.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--train-output", type=Path, required=True)
    parser.add_argument("--eval-output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    if len({args.input.resolve(), args.train_output.resolve(),
            args.eval_output.resolve(), args.report.resolve()}) != 4:
        parser.error("Input/output/report paths must be distinct")
    rows = read_jsonl(args.input)
    train, evaluation, report = split_approved_by_family(rows)
    write_jsonl(train, args.train_output)
    write_jsonl(evaluation, args.eval_output)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
