"""Capability-first v2: independent family generator and diagnostic grading."""
import json
from pathlib import Path

import pytest

from aion_u1.training.offline_v2 import FAMILIES, build_examples, main
from aion_u1.training.ranking import rank_candidates
from aion_u1.training.eval_holdout import (
    grade, grade_dimensions, load_holdout, summarize, compare
)
from aion_u1.training.data import read_jsonl, select_canonical


ROOT = Path(__file__).resolve().parents[1]
HOLDOUT2 = ROOT / "evaluations/offline_v1/independent_holdout_v2.json"


def test_deterministic_v2_and_unapproved():
    bank, rows = build_examples(5, seed=20261129)
    bank2, rows2 = build_examples(5, seed=20261129)
    assert bank == bank2 and rows == rows2
    assert len(rows) == 60
    assert len({row["id"] for row in rows}) == len(rows)
    assert len({row["prompt"] for row in rows}) == len(rows)
    assert all(not task.teacher_aliases for task in bank.tasks)
    assert all(row["provenance"]["training_approved"] is False for row in rows)
    assert all(row["provenance"]["license"] == "unreviewed" for row in rows)
    assert {row["provenance"]["family"] for row in rows} == {
        family for families in FAMILIES.values() for family in families
    }
    _, best, _, report = rank_candidates(rows, bank)
    assert len(best) == 60
    assert report["verified_candidates"] == 60
    assert not report["rejected_candidates"]
    assert not report["errored_candidates"]
    assert select_canonical(best, require_approved=True) == []


def test_v2_export_and_no_holdout_overlap(tmp_path):
    output = tmp_path / "v2"
    assert main(["--output-dir", str(output), "--count-per-family", "2"]) == 0
    report = json.loads((output / "report.json").read_text())
    assert report["best_candidates"] == 24
    assert report["training_approved"] == 0
    assert report["external_api_calls"] == 0
    rows = read_jsonl(output / "best_pending_approval.jsonl")
    benchmark_cases = load_holdout(HOLDOUT2)
    assert len(benchmark_cases) == 18
    assert not set(row["prompt"] for row in rows) & set(c["prompt"] for c in benchmark_cases)
    train_families = {(c, f) for c, fam in FAMILIES.items() for f in fam}
    holdout_families = {(c["capability"], c["family"]) for c in benchmark_cases}
    assert not holdout_families & train_families
    with pytest.raises(FileExistsError):
        main(["--output-dir", str(output), "--count-per-family", "2"])


@pytest.mark.parametrize("count", [0, 201])
def test_invalid_counts(count):
    with pytest.raises(ValueError):
        build_examples(count)


def test_semantic_numeric_vs_format_distinction():
    case = {
        "kind": "exact", "expected": "78"
    }
    assert grade("78", case)
    assert grade_dimensions("78", case) == {
        "semantic_correct": True, "format_compliant": True
    }
    assert not grade("936 geteilt durch 12 ergibt 78", case)
    assert grade_dimensions("936 geteilt durch 12 ergibt 78", case) == {
        "semantic_correct": True, "format_compliant": False
    }
    assert grade_dimensions("Die Zahlen 936 und 78 sind gegeben.", case)["semantic_correct"] is False
    assert grade_dimensions("Antwort: 45", case)["semantic_correct"] is False


def test_semantic_json_vs_format_distinction():
    case = {"kind": "json", "expected": {"a": 2, "active": True}}
    strict = '{"a":2,"active":true}'
    assert grade(strict, case)
    assert grade_dimensions(strict, case) == {
        "semantic_correct": True, "format_compliant": True,
    }
    assert not grade("Hier ist JSON: " + strict, case)
    assert grade_dimensions("Hier ist JSON: " + strict, case) == {
        "semantic_correct": True, "format_compliant": False,
    }
    assert grade_dimensions('{"a":2,"active":1}', case)["semantic_correct"] is False
    assert grade_dimensions('{"a":3,"active":true}', case) == {
        "semantic_correct": False, "format_compliant": True,
    }


def test_extended_scores_do_not_change_strict_pass_rate():
    rows = [
        {"case_id": "one", "capability": "reasoning.logical", "passed": False,
         "semantic_correct": True, "format_compliant": False, "truncated": False},
        {"case_id": "two", "capability": "reasoning.logical", "passed": True,
         "semantic_correct": True, "format_compliant": True, "truncated": False},
    ]
    s = summarize(rows)
    assert s["passed"] == 1 and s["semantic_correct"] == 2
    assert s["format_compliant"] == 1
    assert compare([dict(rows[0], semantic_correct=False), rows[1]], rows)["semantic_wins"] == ["one"]
