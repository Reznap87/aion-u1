"""Deterministic, teacher-free math curriculum. NEVER grants training approval.

Includes the arithmetic skills that regressed or failed in the uploaded
Qwen2.5-1.5B V2/V3 model reports, but never copies benchmark prompts.
All candidates are independently checked by deterministic exact verifiers.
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

VERSION = "math-curriculum-v1"
FAMILIES = (
    "percent_change",
    "quotient_integer",
    "digit_aggregation",
    "elapsed_minutes",
    "remainder_euclid",
    "rounding_tens",
    "inventory_balance",
    "set_common_count",
)
CAPABILITY = "reasoning.logical"


def build_examples(count_per_family: int = 48, seed: int = 20261130):
    if not 1 <= count_per_family <= 200:
        raise ValueError("count_per_family must be between 1 and 200")
    rng = random.Random(seed)
    tasks, rows = [], []

    def add(family: str, index: int, prompt: str, answer: str) -> None:
        digest = hashlib.sha256(
            (family + "\x1f" + prompt).encode("utf-8")
        ).hexdigest()[:24]
        identifier = f"{VERSION}.{family}.{digest}"
        verifier = TaskVerifier(type="exact_match", values=[answer])
        tasks.append(TaskSpec(
            id=identifier, capability=CAPABILITY, prompt=prompt,
            verifier=verifier, teacher_aliases=[],
        ))
        rows.append({
            "id": f"candidate-{identifier}",
            "task_id": identifier,
            "case_id": identifier,
            "group_id": identifier,
            "prompt": prompt,
            "response": answer,
            "capabilities": [CAPABILITY],
            "provenance": {
                "source": "algorithmic_generated",
                "generator": VERSION,
                "family": family,
                "seed": seed,
                "sample_index": index,
                "license": "unreviewed",
                "training_approved": False,
                "external_untrusted": False,
            },
            "verification": {
                "status": "pending", "score": 0.0,
                "method": "exact_match",
            },
        })

    for index in range(count_per_family):
        # Discount uses integer prices/outputs, not ambiguous rounding.
        original = 20 * (8 + index * 3 + rng.randint(0, 2))
        discount = rng.choice((5, 10, 15, 20, 25, 30, 40, 50))
        final = original * (100 - discount) // 100
        add("percent_change", index,
            f"Ein Produkt kostet {original} Euro. Nach {discount} Prozent "
            "Rabatt: Wie viel Euro sind zu zahlen? Gib nur die ganze Zahl aus.",
            str(final))

        divisor = rng.randint(2, 37)
        quotient = rng.randint(3, 250)
        add("quotient_integer", index,
            f"Teile {divisor * quotient} durch {divisor}. "
            "Antworte ausschließlich mit dem ganzzahligen Ergebnis.",
            str(quotient))

        value = rng.randint(1000, 999999)
        add("digit_aggregation", index,
            f"Bilde die Summe aller Ziffern der Zahl {value}. "
            "Gib ausschließlich die ganze Zahl aus.",
            str(sum(map(int, str(value)))))

        start_hour = rng.randint(0, 23)
        start_minute = rng.randint(0, 59)
        minutes = rng.randint(17, 229)
        result = (start_hour * 60 + start_minute + minutes) % 1440
        add("elapsed_minutes", index,
            f"Es ist {start_hour:02d}:{start_minute:02d} Uhr. "
            f"{minutes} Minuten später: Wie lautet die Uhrzeit? "
            "Nur HH:MM ausgeben.",
            f"{result // 60:02d}:{result % 60:02d}")

        divisor = rng.randint(3, 25)
        value = rng.randint(100, 1999)
        add("remainder_euclid", index,
            f"Bestimme den nicht-negativen Rest der Division "
            f"{value} durch {divisor}. Gib nur die Zahl aus.",
            str(value % divisor))

        value = rng.randint(100, 9999)
        if value % 10 == 5:
            value += 1  # no nearest-ten tie-breaking ambiguity
        add("rounding_tens", index,
            f"Runde die positive ganze Zahl {value} auf den nächsten "
            "Zehner. Gib ausschließlich das Ergebnis aus.",
            str(((value + 5) // 10) * 10))

        boxes = rng.randint(3, 30)
        units = rng.randint(5, 60)
        taken = rng.randint(1, boxes * units - 1)
        add("inventory_balance", index,
            f"Ein Lager hat {boxes} Pakete mit je {units} Teilen. "
            f"Nach Entnahme von {taken} Teilen: Wie viele bleiben? "
            "Antworte nur mit der ganzen Zahl.",
            str(boxes * units - taken))

        left = set(rng.sample(range(1, 61), rng.randint(5, 10)))
        right = set(rng.sample(range(1, 61), rng.randint(5, 10)))
        add("set_common_count", index,
            f"Gegeben die Mengen A={{{','.join(map(str, sorted(left)))}}} "
            f"und B={{{','.join(map(str, sorted(right)))}}}. "
            "Wie viele verschiedene Elemente kommen in beiden Mengen vor? "
            "Nur die Zahl ausgeben.",
            str(len(left & right)))

    bank = TaskBank(tasks=tasks)
    bank.task_map()
    if len(rows) != count_per_family * len(FAMILIES):
        raise RuntimeError("Unexpected number of math candidates")
    if len({row["prompt"] for row in rows}) != len(rows):
        raise RuntimeError("Duplicate math prompt")
    return bank, rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--count-per-family", type=int, default=48)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)
    bank, rows = build_examples(args.count_per_family, args.seed)
    scored, best, _, report = rank_candidates(rows, bank)
    if (len(best) != len(rows) or
            report["errored_candidates"] != 0 or
            report["rejected_candidates"] != 0 or
            report["verified_candidates"] != len(rows)):
        raise RuntimeError("Verifier failure, no export: " + str(report))
    if any(
        row.get("provenance", {}).get("training_approved") is not False
        for row in best
    ):
        raise RuntimeError("Unauthorized training approval")
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    (out / "tasks.yaml").write_text(
        yaml.safe_dump(
            bank.model_dump(mode="json", exclude_unset=True),
            allow_unicode=True, sort_keys=False,
        ), encoding="utf-8",
    )
    write_jsonl(rows, out / "candidates.jsonl")
    write_jsonl(scored, out / "scored.jsonl")
    write_jsonl(best, out / "best_pending_approval.jsonl")
    report.update({
        "generator": VERSION,
        "seed": args.seed,
        "external_api_calls": 0,
        "training_approved": 0,
        "capabilities": {CAPABILITY: len(rows)},
        "families": dict(sorted(Counter(
            row["provenance"]["family"] for row in rows
        ).items())),
        "warning": "Algorithmically verified only; new explicit owner approval "
                   "and independent family-disjoint evaluation required before training.",
    })
    (out / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
