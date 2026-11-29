"""A family partition must not silently license or approve data."""
import copy

import pytest

from aion_u1.training.data import TrainingDataError, select_canonical
from aion_u1.training.family_split import EVAL_FAMILY, split_approved_by_family
from aion_u1.training.offline_v2 import build_examples
from aion_u1.training.ranking import rank_candidates


def approved_rows():
    bank, candidates = build_examples(3)
    _, best, _, _ = rank_candidates(candidates, bank)
    rows = copy.deepcopy(best)
    for row in rows:
        row["provenance"]["license"] = "owner-reviewed-self-generated"
        row["provenance"]["training_approved"] = True
    return select_canonical(rows, require_approved=True)


def test_split_by_family_is_disjoint_and_balanced():
    rows = approved_rows()
    assert len(rows) == 36
    train, evaluation, stats = split_approved_by_family(rows)
    assert len(train) == 27
    assert len(evaluation) == 9
    assert stats["family_overlap"] == 0
    assert {
        (r["capabilities"][0], r["provenance"]["family"])
        for r in train
    }.isdisjoint({
        (r["capabilities"][0], r["provenance"]["family"])
        for r in evaluation
    })
    assert {r["capabilities"][0]:r["provenance"]["family"] for r in evaluation} == EVAL_FAMILY
    assert all(r["provenance"]["training_approved"] for r in train + evaluation)


def test_pending_cannot_be_split():
    rows = approved_rows()
    rows[0]["provenance"]["training_approved"] = False
    with pytest.raises(TrainingDataError, match="separately reviewed"):
        split_approved_by_family(rows)


def test_unknown_licenses_fail():
    rows = approved_rows()
    rows[0]["provenance"]["license"] = "unreviewed"
    with pytest.raises(TrainingDataError, match="separately reviewed"):
        split_approved_by_family(rows)


def test_duplicate_prompt_rejected():
    rows = approved_rows()
    rows[1]["messages"][0]["content"] = rows[0]["messages"][0]["content"]
    with pytest.raises(TrainingDataError, match="Duplicate"):
        split_approved_by_family(rows)


def test_missing_family_and_mixed_generator_rejected():
    rows = approved_rows()
    with pytest.raises(TrainingDataError):
        split_approved_by_family(rows, evaluation={
            "reasoning.logical": "nonexistent",
            "instruction.structured_output": EVAL_FAMILY["instruction.structured_output"],
            "agent.tool_use": EVAL_FAMILY["agent.tool_use"],
        })
    rows[0]["provenance"]["generator"] = "offline-v1"
    with pytest.raises(TrainingDataError, match="offline-v2"):
        split_approved_by_family(rows)
