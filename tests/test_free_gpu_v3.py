"""V3 owner approval is restricted to the exact 384 vetted offline-v2 rows."""
import copy
import json
from pathlib import Path

import pytest

from aion_u1.training.data import write_jsonl
from aion_u1.training.offline_v2 import build_examples
from aion_u1.training.ranking import rank_candidates
import importlib.util

# training/ is a script directory, not an installed Python package.
runner = Path(__file__).resolve().parents[1] / "training/run_free_gpu_v3.py"
spec = importlib.util.spec_from_file_location("aion_v3_runner", runner)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
verify_candidates = module.verify_candidates


def pending_source(tmp_path):
    bank, candidates = build_examples(32, seed=20261129)
    _, best, _, report = rank_candidates(candidates, bank)
    assert len(best) == 384
    source = tmp_path / "pending.jsonl"
    result = tmp_path / "report.json"
    write_jsonl(best, source)
    result.write_text(json.dumps({
        "verified_candidates": report["verified_candidates"],
        "external_api_calls": 0,
        "errored_candidates": 0,
        "rejected_candidates": 0,
    }), encoding="utf-8")
    return best, source, result


def test_v3_consent_scope_rejects_wrong_source(tmp_path):
    rows, source, report = pending_source(tmp_path)
    assert len(verify_candidates(source, report)) == 64

    invalid = copy.deepcopy(rows)
    invalid[0]["provenance"]["generator"] = "offline-v3"
    write_jsonl(invalid, source)
    with pytest.raises(ValueError, match="mismatched|unverified"):
        verify_candidates(source, report)


def test_v3_consent_scope_rejects_early_approval(tmp_path):
    rows, source, report = pending_source(tmp_path)
    rows[0]["provenance"]["training_approved"] = True
    write_jsonl(rows, source)
    with pytest.raises(ValueError, match="mismatched|unverified"):
        verify_candidates(source, report)


def test_v3_consent_scope_rejects_missing_and_wrong_seed(tmp_path):
    rows, source, report = pending_source(tmp_path)
    write_jsonl(rows[:-1], source)
    with pytest.raises(ValueError, match="number"):
        verify_candidates(source, report)

    rows[0]["provenance"]["seed"] = 20261130
    write_jsonl(rows, source)
    with pytest.raises(ValueError, match="mismatched|unverified"):
        verify_candidates(source, report)


def test_v3_consent_scope_rejects_bad_verification(tmp_path):
    rows, source, report = pending_source(tmp_path)
    rows[3]["verification"]["score"] = 0.0
    write_jsonl(rows, source)
    with pytest.raises(ValueError, match="mismatched|unverified"):
        verify_candidates(source, report)
