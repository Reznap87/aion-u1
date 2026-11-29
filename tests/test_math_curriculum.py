"""Offline tests of the next, explicitly unapproved math curriculum."""
import json
from pathlib import Path

import pytest

from aion_u1.training.data import read_jsonl, select_canonical
from aion_u1.training.eval_holdout import grade, grade_dimensions, load_holdout
from aion_u1.training.math_curriculum import (
    FAMILIES, VERSION, build_examples, main,
)
from aion_u1.training.ranking import rank_candidates

ROOT = Path(__file__).resolve().parents[1]


def test_deterministic_unapproved_math_examples():
    bank, rows = build_examples(5, seed=20261130)
    bank2, rows2 = build_examples(5, seed=20261130)
    assert bank == bank2 and rows == rows2
    assert len(rows) == len(FAMILIES) * 5
    assert len({row["prompt"] for row in rows}) == len(rows)
    assert all(not task.teacher_aliases for task in bank.tasks)
    assert all(row["capabilities"] == ["reasoning.logical"] for row in rows)
    assert all(row["provenance"]["generator"] == VERSION for row in rows)
    assert all(not row["provenance"]["training_approved"] for row in rows)
    assert all(row["provenance"]["license"] == "unreviewed" for row in rows)
    _, verified, _, report = rank_candidates(rows, bank)
    assert len(verified) == len(rows)
    assert report["verified_candidates"] == len(rows)
    assert not report["rejected_candidates"] and not report["errored_candidates"]
    assert not select_canonical(verified, require_approved=True)


def test_full_384_candidate_batch_and_isolation():
    _, rows = build_examples()
    assert len(rows) == 384
    assert len({r["task_id"] for r in rows}) == 384
    for holdout_name in ("independent_holdout_v1.json", "independent_holdout_v2.json"):
        heldout = load_holdout(ROOT / "evaluations/offline_v1" / holdout_name)
        assert {row["prompt"] for row in rows}.isdisjoint(
            {case["prompt"] for case in heldout}
        )
        assert {(row["capabilities"][0], row["provenance"]["family"])
                for row in rows}.isdisjoint(
            {(case["capability"], case["family"]) for case in heldout}
        )


def test_export_is_pending_and_cannot_overwrite(tmp_path):
    out = tmp_path / "math"
    assert main(["--output-dir", str(out), "--count-per-family", "2"]) == 0
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["external_api_calls"] == 0
    assert report["training_approved"] == 0
    assert report["verified_candidates"] == 16
    assert len(read_jsonl(out / "best_pending_approval.jsonl")) == 16
    with pytest.raises(FileExistsError):
        main(["--output-dir", str(out), "--count-per-family", "2"])


@pytest.mark.parametrize("count", [0, -1, 201])
def test_bad_count(count):
    with pytest.raises(ValueError, match="count_per_family"):
        build_examples(count)


def test_correct_answer_in_final_sentence_counts_semantically_only():
    case = {"kind": "exact", "expected": "78"}
    answer = "Die ganze Zahl, die 936 geteilt durch 12 ergibt, ist 78."
    assert grade(answer, case) is False
    assert grade_dimensions(answer, case) == {
        "semantic_correct": True, "format_compliant": False,
    }
    assert grade_dimensions("Antwort: 78", case)["semantic_correct"]
    assert not grade_dimensions("Antwort: 45", case)["semantic_correct"]
    assert not grade_dimensions("Die Zahlen 936 und 78 sind gegeben.", case)["semantic_correct"]
    assert not grade_dimensions("78 ist eine Zahl unter 100.", case)["semantic_correct"]


def test_strict_scoring_unchanged_and_wrong_math_is_never_rescued():
    sample = {"kind": "exact", "expected": "40"}
    assert grade("40", sample)
    assert grade_dimensions("40", sample)["semantic_correct"]
    assert not grade("Das Ergebnis ist 40.", sample)
    assert grade_dimensions("Das Ergebnis ist 40.", sample)["semantic_correct"]
    assert not grade_dimensions("32", sample)["semantic_correct"]
    assert not grade_dimensions("Das Ergebnis ist 32.", sample)["semantic_correct"]
