"""Offline-only promotion gate: compare two LoRA runs on the SAME holdout.

Both reports must contain per-case evidence from eval_holdout.py. A score
from a different test, decoding budget, or base model is never comparable.
Promotion requires an actual math improvement without JSON/tool regression.
This is intentionally NOT an automatic production deployment decision.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from .eval_holdout import EXPECTED_CAPABILITIES

MATH = "reasoning.logical"
NON_MATH = frozenset({"instruction.structured_output", "agent.tool_use"})
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")


def _require(condition: Any, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _read_report(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(report, dict), "Report must be a JSON object")
    _require(report.get("schema_version") == 1, "Unsupported report schema")
    _require(report.get("kind") == "offline_v1_base_vs_adapter_holdout",
             "Unexpected evaluation report type")
    return report


def _rows(report: dict[str, Any], role: str) -> dict[str, dict[str, Any]]:
    section = report.get(role)
    _require(isinstance(section, dict) and isinstance(section.get("results"), list),
             f"Missing {role} case results")
    rows = section["results"]
    _require(len(rows) >= 6, f"Insufficient {role} evidence")
    seen: dict[str, dict[str, Any]] = {}
    counts: Counter[str] = Counter()
    for row in rows:
        _require(isinstance(row, dict), "Invalid case row")
        cid = row.get("case_id")
        capability = row.get("capability")
        _require(isinstance(cid, str) and cid and cid not in seen,
                 "Duplicate/missing case identifier")
        _require(capability in EXPECTED_CAPABILITIES,
                 "Unexpected capability")
        _require(isinstance(row.get("family"), str) and row["family"],
                 "Missing case family")
        _require(isinstance(row.get("response"), str),
                 "Missing generated response")
        for field in ("passed", "truncated", "semantic_correct",
                      "format_compliant"):
            _require(type(row.get(field)) is bool,
                     f"Missing/invalid {field} in {cid}")
        _require(not row["passed"] or (row["semantic_correct"]
                 and row["format_compliant"] and not row["truncated"]),
                 f"Inconsistent scoring in {cid}")
        _require(not row["truncated"] or not row["semantic_correct"],
                 f"Truncated answer credited in {cid}")
        seen[cid] = row
        counts[capability] += 1
    _require(set(counts) == EXPECTED_CAPABILITIES and min(counts.values()) >= 3,
             "Incomplete three-capability coverage")
    summary = section.get("summary")
    _require(isinstance(summary, dict), "Missing summary")
    _require(type(summary.get("passed")) is int
             and summary["passed"] == sum(row["passed"] for row in rows)
             and type(summary.get("total")) is int
             and summary["total"] == len(rows), "Report summary mismatch")
    return seen


def _adapter_digest(report: dict[str, Any]) -> str:
    identity = report.get("adapter_identity")
    _require(isinstance(identity, dict), "Missing adapter identity")
    entry = identity.get("adapter")
    _require(isinstance(entry, dict), "Missing adapter fingerprint")
    digest = entry.get("sha256")
    _require(isinstance(digest, str) and SHA256_RE.fullmatch(digest),
             "Unpinned adapter fingerprint")
    return digest


def evaluate_upgrade(reference: dict[str, Any], candidate: dict[str, Any],
                     *, min_math_gain: int = 1) -> dict[str, Any]:
    _require(type(min_math_gain) is int and min_math_gain >= 1,
             "min_math_gain must be positive")
    for field in ("suite_sha256", "base_model", "base_identity",
                  "max_new_tokens", "decoding", "kind", "schema_version"):
        _require(reference.get(field) == candidate.get(field),
                 f"Not comparable: different {field}")
    digest = reference.get("suite_sha256")
    _require(isinstance(digest, str) and SHA256_RE.fullmatch(digest),
             "Holdout must have a pinned SHA-256")
    _require(isinstance(reference.get("base_model"), str)
             and bool(reference["base_model"]), "Missing base-model name")
    _require(type(reference.get("max_new_tokens")) is int
             and 1 <= reference["max_new_tokens"] <= 256,
             "Invalid comparable decoding token budget")
    _require(reference.get("decoding") ==
             "greedy / instruct chat template / attention mask",
             "Unknown/non-deterministic decoding policy")
    for label, report in (("Reference", reference), ("Candidate", candidate)):
        base_identity = report.get("base_identity")
        _require(isinstance(base_identity, dict)
                 and base_identity.get("adapter") is None
                 and isinstance(base_identity.get("base"), dict),
                 f"{label} baseline has no immutable model identity")
        base = base_identity["base"]
        if base.get("kind") == "hub":
            _require(base.get("repo_id") == report["base_model"]
                     and isinstance(base.get("revision"), str)
                     and re.fullmatch(r"[0-9a-f]{40}", base["revision"]),
                     f"{label} base revision is not immutable")
        elif base.get("kind") == "local":
            _require(isinstance(base.get("sha256"), str)
                     and SHA256_RE.fullmatch(base["sha256"]),
                     f"{label} local base is not immutable")
        else:
            raise ValueError(f"{label} base has no pinned revision")
        adapter_identity = report.get("adapter_identity")
        _require(isinstance(adapter_identity, dict)
                 and base == adapter_identity.get("base"),
                 f"{label} adapter uses a different base model")
    old_digest = _adapter_digest(reference)
    new_digest = _adapter_digest(candidate)
    _require(old_digest != new_digest, "Candidate adapter equals reference")
    old_base = _rows(reference, "base")
    new_base = _rows(candidate, "base")
    old_rows = _rows(reference, "adapter")
    new_rows = _rows(candidate, "adapter")
    _require(set(old_rows) == set(new_rows) == set(old_base) == set(new_base),
             "Different benchmark cases in reports")

    for case_id in old_rows:
        old, new = old_rows[case_id], new_rows[case_id]
        _require((old["capability"], old["family"]) ==
                 (new["capability"], new["family"]),
                 f"Case capability/family changed: {case_id}")
        old_b, new_b = old_base[case_id], new_base[case_id]
        _require((old_b["capability"], old_b["family"]) ==
                 (old["capability"], old["family"]),
                 f"Invalid baseline case: {case_id}")
        _require((new_b["capability"], new_b["family"]) ==
                 (old["capability"], old["family"]),
                 f"Invalid candidate baseline case: {case_id}")
        for field in ("passed", "semantic_correct", "format_compliant",
                      "truncated", "response"):
            _require(old_b[field] == new_b[field],
                     f"Baseline changed across evaluations: {case_id}/{field}")

    capabilities = {}
    math_gain = 0
    math_semantic_delta = 0
    violations = []
    for capability in sorted(EXPECTED_CAPABILITIES):
        ids = sorted(i for i, r in old_rows.items()
                     if r["capability"] == capability)
        before = sum(old_rows[i]["passed"] for i in ids)
        after = sum(new_rows[i]["passed"] for i in ids)
        before_sem = sum(old_rows[i]["semantic_correct"] for i in ids)
        after_sem = sum(new_rows[i]["semantic_correct"] for i in ids)
        regressions = [i for i in ids if old_rows[i]["passed"]
                       and not new_rows[i]["passed"]]
        semantic_regressions = [
            i for i in ids if old_rows[i]["semantic_correct"]
            and not new_rows[i]["semantic_correct"]
        ]
        capabilities[capability] = {
            "old_strict": before,
            "new_strict": after,
            "old_semantic": before_sem,
            "new_semantic": after_sem,
            "strict_wins": [i for i in ids if not old_rows[i]["passed"]
                            and new_rows[i]["passed"]],
            "strict_regressions": regressions,
            "semantic_regressions": semantic_regressions,
        }
        if capability == MATH:
            math_gain = after - before
            math_semantic_delta = after_sem - before_sem
            if regressions or semantic_regressions:
                violations.append("math: previously correct case regressed")
        elif regressions or semantic_regressions or after < before:
            violations.append(f"{capability}: JSON/tool regression")

    if math_gain < min_math_gain:
        violations.append(
            f"math strict improvement {math_gain} below {min_math_gain}"
        )
    if math_semantic_delta < 0:
        violations.append("math semantic accuracy declined")

    return {
        "schema_version": 1,
        "kind": "independent_holdout_adapter_promotion_gate",
        "suite_sha256": digest,
        "base_model": reference["base_model"],
        "reference_adapter_sha256": old_digest,
        "candidate_adapter_sha256": new_digest,
        "sample_count": len(old_rows),
        "decision": "pass" if not violations else "reject",
        "technical_gate_passed": not violations,
        "violations": violations,
        "per_capability": capabilities,
        "limitations": (
            "Passing this small, previously visible holdout is not evidence "
            "of broad generalization or production safety; a separate fresh "
            "blind suite, privacy review and owner release approval are needed."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--min-math-gain", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        if len({args.reference.resolve(), args.candidate.resolve(),
                args.output.resolve()}) != 3:
            raise ValueError("Input/output paths must differ")
        result = evaluate_upgrade(
            _read_report(args.reference), _read_report(args.candidate),
            min_math_gain=args.min_math_gain,
        )
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"Regression gate rejected untrusted evidence: {exc}", file=sys.stderr)
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["technical_gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
