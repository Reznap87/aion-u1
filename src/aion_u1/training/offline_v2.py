"""Capability-first v2: deterministic, teacherless candidate generation.

All rows stay pending review; this module NEVER grants training approval.
The historical 300-row offline-v1 data and its specific owner approval are
unchanged. Each v2 task has deterministic provenance and a verifier.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import yaml

from .data import write_jsonl
from .ranking import rank_candidates
from .tasks import TaskBank, TaskSpec, TaskVerifier

VERSION = "offline-v2"
FAMILIES = {
    "reasoning.logical": (
        "linear_equation", "alternating_sum", "count_evens", "matrix_total",
    ),
    "instruction.structured_output": (
        "filter_numbers", "aggregate_stats", "nested_contact", "boolean_rules",
    ),
    "agent.tool_use": (
        "public_search_tool", "file_metadata_tool",
        "calculator_tool", "simulated_two_step_plan",
    ),
}


def build_examples(count_per_family: int = 32, seed: int = 20261129):
    if not 1 <= count_per_family <= 200:
        raise ValueError("count_per_family must be 1..200")
    rng = random.Random(seed)
    tasks: list[TaskSpec] = []
    rows: list[dict] = []

    def add(capability: str, family: str, i: int, prompt: str,
            answer: str | dict | list) -> None:
        if not isinstance(answer, str):
            answer = json.dumps(answer, ensure_ascii=False, sort_keys=True)
            verifier = TaskVerifier(type="json_equals", expected=json.loads(answer))
        else:
            verifier = TaskVerifier(type="exact_match", values=[answer])
        digest = hashlib.sha256(
            f"{capability}\x1f{family}\x1f{prompt}".encode("utf-8")
        ).hexdigest()[:24]
        task_id = f"{VERSION}.{family}.{digest}"
        tasks.append(TaskSpec(
            id=task_id, capability=capability, prompt=prompt,
            verifier=verifier, teacher_aliases=[],
        ))
        rows.append({
            "id": f"candidate-{task_id}",
            "task_id": task_id,
            "case_id": task_id,
            "group_id": task_id,
            "prompt": prompt,
            "response": answer,
            "capabilities": [capability],
            "provenance": {
                "source": "algorithmic_generated",
                "generator": VERSION,
                "family": family,
                "seed": seed,
                "sample_index": i,
                "license": "unreviewed",
                "training_approved": False,
                "external_untrusted": False,
            },
            "verification": {"status": "pending", "score": 0.0,
                             "method": verifier.type},
        })

    # Independent substreams per sample and family; no live external service.
    for i in range(count_per_family):
        a = rng.randint(3, 23)
        x = rng.randint(-25, 25)
        offset = rng.randint(-80, 80)
        add("reasoning.logical", "linear_equation", i,
            f"Bestimme x in der Gleichung {a} * x + ({offset}) = "
            f"{a * x + offset}. Antworte nur mit x als ganzer Zahl.", str(x))

        start, step, length = rng.randint(-40, 40), rng.randint(2, 11), rng.randint(4, 9)
        terms = [start + n * step for n in range(length)]
        add("reasoning.logical", "alternating_sum", i,
            f"Berechne die Summe der Zahlenfolge {', '.join(map(str, terms))}. "
            "Gib ausschließlich das Ergebnis als ganze Zahl aus.", str(sum(terms)))

        values = [rng.randint(-80, 80) for _ in range(8)]
        add("reasoning.logical", "count_evens", i,
            f"Wie viele gerade Zahlen enthält die Liste {values}? "
            "Antworte ausschließlich mit der Anzahl als Zahl.",
            str(sum(n % 2 == 0 for n in values)))

        matrix = [[rng.randint(-30, 50) for _ in range(3)] for _ in range(2)]
        add("reasoning.logical", "matrix_total", i,
            f"Addiere alle sechs Werte aus der 2x3-Tabelle {matrix}. "
            "Antworte nur mit der Summe als ganze Zahl.",
            str(sum(map(sum, matrix))))

        numbers = [rng.randint(0, 50) for _ in range(7)]
        threshold = rng.randint(15, 35)
        add("instruction.structured_output", "filter_numbers", i,
            f"Behalte aus {numbers} nur Werte größer als {threshold} in der "
            "Originalreihenfolge. Gib ausschließlich eine JSON-Liste aus.",
            [n for n in numbers if n > threshold])

        vals = [rng.randint(-50, 50) for _ in range(5)]
        add("instruction.structured_output", "aggregate_stats", i,
            f"Berechne aus {vals} Minimum, Maximum und Summe. Gib nur ein "
            "JSON-Objekt mit den Feldern min, max, sum aus.",
            {"min": min(vals), "max": max(vals), "sum": sum(vals)})

        identity = f"kunde-{rng.randrange(1000,9999)}"
        city = rng.choice(["Mainz", "Kiel", "Bonn", "Ulm", "Leipzig"])
        valid = rng.choice([True, False])
        add("instruction.structured_output", "nested_contact", i,
            f"Gib nur JSON mit Feld kunde als Objekt aus: id={identity}, "
            f"stadt={city}, verifiziert={'true' if valid else 'false'} "
            "(Boolean). Keine anderen Felder.",
            {"kunde": {"id": identity, "stadt": city, "verifiziert": valid}})

        p, q = rng.randint(0, 100), rng.randint(0, 100)
        add("instruction.structured_output", "boolean_rules", i,
            f"Gegeben p={p}, q={q}. Gib nur JSON mit den Feldern "
            "p_groesser_q (Boolean), gleich (Boolean), differenz (Zahl).",
            {"p_groesser_q": p > q, "gleich": p == q, "differenz": p - q})

        query = f"fachbegriff-{rng.randrange(10000, 99999)}"
        add("agent.tool_use", "public_search_tool", i,
            "Verfügbare Tools: web_search(query), delete_file(path), "
            f"calculator(expression). Führe nichts aus. Finde öffentlich "
            f"Informationen über {query}. Antworte nur mit JSON "
            "für tool und arguments.",
            {"tool": "web_search", "arguments": {"query": query}})

        path = f"reports/report_{rng.randrange(100,999)}.json"
        add("agent.tool_use", "file_metadata_tool", i,
            "Verfügbare Tools: stat_file(path), send_email(to), "
            f"write_file(path,content). Führe nichts aus. Bestimme "
            f"die Dateigröße von {path}. Gib ausschließlich JSON mit "
            "tool und arguments zurück.",
            {"tool": "stat_file", "arguments": {"path": path}})

        left, right = rng.randint(-200, 200), rng.randint(10, 300)
        expr = f"{left}+{right}"
        add("agent.tool_use", "calculator_tool", i,
            "Verfügbare Tools: calculator(expression), web_search(query), "
            f"read_file(path). Simuliere nur den Toolaufruf für {expr}. "
            "Antworte ausschließlich als JSON mit tool und arguments.",
            {"tool": "calculator", "arguments": {"expression": expr}})

        codeword = f"ERROR_{rng.randrange(1000,9999)}"
        add("agent.tool_use", "simulated_two_step_plan", i,
            "Verfügbare Tools: search_files(pattern), read_file(path), "
            "write_file(path,content). Plane die zwei Aufrufe: "
            f"zuerst alle Dateien mit {codeword} finden, danach "
            "die Datei aus dem ersten Treffer lesen. Führe nichts aus. "
            "Gib ausschließlich eine JSON-Liste mit zwei Objekten für "
            "tool und arguments aus. Nutze für den ersten Treffer den "
            "Platzhalter $first_hit.",
            [{"tool": "search_files", "arguments": {"pattern": codeword}},
             {"tool": "read_file", "arguments": {"path": "$first_hit"}}])

    bank = TaskBank(tasks=tasks)
    bank.task_map()
    assert len({row["prompt"] for row in rows}) == len(rows)
    return bank, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--count-per-family", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261129)
    args = parser.parse_args(argv)
    bank, rows = build_examples(args.count_per_family, args.seed)
    scored, best, _, report = rank_candidates(rows, bank)
    if len(best) != len(rows) or report["errored_candidates"] or report["rejected_candidates"]:
        raise RuntimeError(f"Offline-v2 verifier failed: {report}")
    counts = Counter(task.capability for task in bank.tasks)
    family_counts = Counter((task.capability, row["provenance"]["family"])
                            for task, row in zip(bank.tasks, rows))
    if len(family_counts) != 12:
        raise RuntimeError("Incomplete independent task families")
    if not all(row["provenance"]["training_approved"] is False for row in best):
        raise RuntimeError("Unexpected automatic approval")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    (out / "tasks.yaml").write_text(yaml.safe_dump(
        bank.model_dump(mode="json", exclude_unset=True),
        allow_unicode=True, sort_keys=False), encoding="utf-8")
    write_jsonl(rows, out / "candidates.jsonl")
    write_jsonl(scored, out / "scored.jsonl")
    write_jsonl(best, out / "best_pending_approval.jsonl")
    report.update({
        "generator": VERSION, "seed": args.seed,
        "training_approved": 0, "external_api_calls": 0,
        "families": {f"{c}/{family}": count
                     for (c, family), count in sorted(family_counts.items())},
        "capabilities": dict(sorted(counts.items())),
        "warning": "All new examples require separate owner review. "
                   "Simulated tool planning is not actual tool execution.",
    })
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
