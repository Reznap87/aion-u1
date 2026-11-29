"""Teacher-independent, deterministic candidate generation (no network)."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import yaml

from .data import write_jsonl
from .ranking import rank_candidates
from .tasks import TaskBank, TaskSpec, TaskVerifier

VERSION = "offline-v1"


def build_examples(count: int = 100, seed: int = 42, *, include_code: bool = False):
    """Return a task bank and unapproved candidates. Count is per family."""
    if not 1 <= count <= 1000:
        raise ValueError("count must be between 1 and 1000")
    rng = random.Random(seed)
    tasks, rows = [], []

    def add(family, i, capability, prompt, answer, verifier):
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:24]
        task_id = f"{VERSION}.{family}.{digest}"
        task = TaskSpec(id=task_id, capability=capability, prompt=prompt,
                        verifier=verifier, teacher_aliases=[])
        tasks.append(task)
        rows.append({
            "id": f"candidate-{task_id}", "task_id": task_id,
            "case_id": task_id, "group_id": task_id,
            "prompt": prompt, "response": answer,
            "capabilities": [capability],
            "provenance": {
                "source": "algorithmic_generated", "generator": VERSION,
                "family": family, "seed": seed, "sample_index": i,
                "license": "unreviewed", "training_approved": False,
                "external_untrusted": False,
            },
            "verification": {"status": "pending", "score": 0.0,
                             "method": verifier.type},
        })

    # Sample without replacement so prompts remain unique within a run.
    values = rng.sample(range(1000, 100000), count)
    for i, n in enumerate(values):
        a, b = rng.randint(2, 19), rng.randint(-99, 99)
        answer = str(n * a + b)
        add("arithmetic", i, "reasoning.logical",
            f"Berechne ({n} * {a}) + ({b}). Antworte nur mit der ganzen Zahl.",
            answer, TaskVerifier(type="exact_match", values=[answer]))

        label = f"item-{n}"
        expected = {"id": label, "quantity": a, "active": b >= 0}
        add("json", i, "instruction.structured_output",
            f"Erzeuge ausschließlich JSON mit id={label}, quantity={a} "
            f"als Zahl und active={'true' if b >= 0 else 'false'} als Boolean.",
            json.dumps(expected, sort_keys=True),
            TaskVerifier(type="json_equals", expected=expected))

        # This checks tool selection and arguments, not actual execution.
        tool = "lookup_stock" if i % 2 == 0 else "lookup_price"
        intent = "Lagerbestand" if i % 2 == 0 else "Preis"
        expected = {"tool": tool, "arguments": {"sku": label}}
        add("tool-selection", i, "agent.tool_use",
            "Simulation: Tools lookup_stock(sku) für Bestand und "
            f"lookup_price(sku) für Preis. Ermittle {intent} für {label}. "
            "Gib nur JSON mit tool und arguments aus; führe nichts aus.",
            json.dumps(expected, sort_keys=True),
            TaskVerifier(type="json_equals", expected=expected))

        if include_code:
            answer = f"def transform(x):\n    return x * {a} + ({n})"
            checks = "\n".join(
                f"assert transform({x}) == {x * a + n}"
                for x in (-13, 0, 1, 7, 101)
            )
            add("python", i, "code.synthesis",
                f"Schreibe nur Python-Code: transform(x) soll x mit {a} "
                f"multiplizieren und {n} addieren.",
                answer, TaskVerifier(type="python_code",
                                     test_code="from solution import transform\n" + checks))

    bank = TaskBank(tasks=tasks)
    bank.task_map()  # Reject duplicate task IDs.
    return bank, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--count-per-family", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-code", action="store_true",
                        help="Requires a local Docker image python:3.12-slim")
    args = parser.parse_args(argv)
    bank, rows = build_examples(args.count_per_family, args.seed,
                                include_code=args.include_code)
    scored, best, _, report = rank_candidates(rows, bank)
    # No automatic approval and no partially successful export.
    if len(best) != len(rows) or report["errored_candidates"]:
        print(json.dumps(report, indent=2))
        return 1
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    (out / "tasks.yaml").write_text(
        yaml.safe_dump(bank.model_dump(mode="json", exclude_unset=True),
                       allow_unicode=True, sort_keys=False), encoding="utf-8")
    write_jsonl(rows, out / "candidates.jsonl")
    write_jsonl(scored, out / "scored.jsonl")
    write_jsonl(best, out / "best_pending_approval.jsonl")
    report.update({
        "generator": VERSION, "seed": args.seed,
        "external_api_calls": 0, "training_approved": 0,
        "capabilities": sorted({task.capability for task in bank.tasks}),
        "limitation": "Template pilot only; no independent holdout or live tool execution.",
    })
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n",
                                     encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
