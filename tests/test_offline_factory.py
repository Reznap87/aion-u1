import json

import pytest

from aion_u1.training.data import read_jsonl, select_canonical
from aion_u1.training.offline import build_examples, main
from aion_u1.training.ranking import rank_candidates
from aion_u1.training.tasks import load_task_bank
from aion_u1.training.approve import main as approve


def test_deterministic_teacherless_candidates():
    bank, rows = build_examples(12, 7)
    other, repeated = build_examples(12, 7)
    assert bank == other
    assert rows == repeated
    assert len(rows) == 36
    assert len({r["id"] for r in rows}) == len(rows)
    assert all(not task.teacher_aliases for task in bank.tasks)
    assert all(r["provenance"]["source"] == "algorithmic_generated" for r in rows)
    assert all(not r["provenance"]["training_approved"] for r in rows)
    _, best, _, report = rank_candidates(rows, bank)
    assert report["verified_candidates"] == 36
    assert len(best) == 36
    assert select_canonical(best, require_approved=True) == []


def test_incorrect_candidate_rejected():
    bank, rows = build_examples(2)
    rows[0]["response"] = "not a number"
    _, best, _, report = rank_candidates(rows, bank)
    assert len(best) == 5
    assert report["rejected_candidates"] == 1


def test_offline_export_and_existing_approval(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    out = tmp_path / "pilot"
    assert main(["--output-dir", str(out), "--count-per-family", "3"]) == 0
    assert len(load_task_bank(out / "tasks.yaml").tasks) == 9
    report = json.loads((out / "report.json").read_text())
    assert report["external_api_calls"] == 0
    assert report["training_approved"] == 0
    pending = out / "best_pending_approval.jsonl"
    assert select_canonical(read_jsonl(pending), require_approved=True) == []
    approved = tmp_path / "approved.jsonl"
    assert approve(["--input", str(pending), "--output", str(approved),
                    "--license", "test-only", "--operator", "test",
                    "--confirm-all", "--block-pii"]) == 0
    assert len(select_canonical(read_jsonl(approved), require_approved=True)) == 9
    with pytest.raises(FileExistsError):
        main(["--output-dir", str(out), "--count-per-family", "3"])


def test_code_requires_verifier(tmp_path, monkeypatch):
    monkeypatch.setattr("aion_u1.training.tasks.shutil.which", lambda _: None)
    bank, rows = build_examples(2, include_code=True)
    assert sum(task.verifier.type == "python_code" for task in bank.tasks) == 2
    out = tmp_path / "code"
    assert main(["--output-dir", str(out), "--count-per-family", "2",
                 "--include-code"]) == 1
    assert not out.exists()


@pytest.mark.parametrize("count", [0, 1001])
def test_invalid_count(count):
    with pytest.raises(ValueError):
        build_examples(count)
