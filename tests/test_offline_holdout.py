"""Pure offline unit tests for the independent holdout evaluator."""
from pathlib import Path

from aion_u1.training.eval_holdout import (
    EXPECTED_CAPABILITIES,
    compare,
    grade,
    load_holdout,
    summarize,
)
from aion_u1.training.offline import build_examples


SUITE = Path(__file__).resolve().parents[1] / "evaluations/offline_v1/independent_holdout_v1.json"


def test_holdout_has_distinct_unseen_families():
    cases = load_holdout(SUITE)
    assert len(cases) == 18
    assert {case["capability"] for case in cases} == EXPECTED_CAPABILITIES
    assert len({(case["capability"], case["family"]) for case in cases}) == 18
    _, train_rows = build_examples(100, 42)
    training_prompts = {row["prompt"] for row in train_rows}
    assert not any(case["prompt"] in training_prompts for case in cases)


def test_grade_exact_and_strict_json():
    cases = load_holdout(SUITE)
    numeric = next(case for case in cases if case["id"] == "holdout.math.division")
    assert grade(" 78 ", numeric)
    assert not grade("Das Ergebnis ist 78.", numeric)
    boolean = next(case for case in cases if case["id"] == "holdout.json.null")
    assert grade('{"stueckzahl":0,"bezahlt":false,"adresse":null}', boolean)
    assert not grade('{"stueckzahl":0,"bezahlt":0,"adresse":null}', boolean)
    assert not grade('Ich denke: {"stueckzahl":0,"bezahlt":false,"adresse":null}', boolean)


def test_comparison_tracks_regressions_without_invention():
    base = [
        {"case_id": "a", "capability": "reasoning.logical", "passed": True, "truncated": False},
        {"case_id": "b", "capability": "agent.tool_use", "passed": False, "truncated": True},
        {"case_id": "c", "capability": "instruction.structured_output", "passed": False, "truncated": False},
    ]
    adapter = [
        {"case_id": "a", "capability": "reasoning.logical", "passed": False, "truncated": False},
        {"case_id": "b", "capability": "agent.tool_use", "passed": True, "truncated": False},
        {"case_id": "c", "capability": "instruction.structured_output", "passed": False, "truncated": False},
    ]
    assert summarize(base)["passed"] == 1
    assert summarize(adapter)["passed"] == 1
    assert compare(base, adapter) == {
        "wins": ["b"],
        "regressions": ["a"],
        "both_correct": [],
        "both_wrong": ["c"],
    }
