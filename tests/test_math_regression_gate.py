"""Fail-closed promotion tests: no cross-suite or regressions."""
from __future__ import annotations

import copy
import math
import statistics
from collections import Counter
from pathlib import Path

import pytest

from aion_u1.training.eval_holdout import load_holdout, summarize
from aion_u1.training.math_curriculum import build_examples as build_math
from aion_u1.training.offline_v2 import build_examples as build_v2
from aion_u1.training.regression_gate import evaluate_upgrade

ROOT = Path(__file__).resolve().parents[1]
SUITE_PATH = ROOT / "evaluations/offline_v1/independent_holdout_v3.json"
DIGEST = "c" * 64
BASE = {
    "base": {
        "kind": "hub",
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    },
    "adapter": None,
}


def make_report(adapter_sha: str, passing=(), semantic_only=()):
    cases = load_holdout(SUITE_PATH)
    passed_set = set(passing)
    semantic_set = set(semantic_only)
    base_results = []
    adapter_results = []
    for case in cases:
        cap, cid = case["capability"], case["id"]
        base_results.append({
            "case_id": cid, "capability": cap, "family": case["family"],
            "passed": False, "semantic_correct": False,
            "format_compliant": False, "truncated": False,
            "response": "unanswered",
        })
        passed = cid in passed_set
        semantic_only_pass = cid in semantic_set
        adapter_results.append({
            "case_id": cid, "capability": cap, "family": case["family"],
            "passed": passed,
            "semantic_correct": passed or semantic_only_pass,
            "format_compliant": passed,
            "truncated": False,
            "response": "correct" if passed else "no",
        })
    return {
        "schema_version": 1,
        "kind": "offline_v1_base_vs_adapter_holdout",
        "suite_sha256": DIGEST,
        "base_model": BASE["base"]["repo_id"],
        "base_identity": copy.deepcopy(BASE),
        "adapter_identity": {
            "base": copy.deepcopy(BASE["base"]), "adapter": {"sha256": adapter_sha}
        },
        "max_new_tokens": 48, "decoding": "greedy / instruct chat template / attention mask",
        "base": {"results": base_results, "summary": summarize(base_results)},
        "adapter": {"results": adapter_results, "summary": summarize(adapter_results)},
    }


def cases_for(capability: str):
    return [row["id"] for row in load_holdout(SUITE_PATH)
            if row["capability"] == capability]


def test_holdout_v3_is_frozen_and_family_disjoint():
    cases = load_holdout(SUITE_PATH)
    assert len(cases) == 20
    caps = Counter(c["capability"] for c in cases)
    assert caps == {
        "reasoning.logical": 12,
        "instruction.structured_output": 4,
        "agent.tool_use": 4,
    }
    _, math_rows = build_math(48, seed=20261130)
    _, v2_rows = build_v2(32, seed=20261129)
    generated = math_rows + v2_rows
    frozen_prompts = {r["prompt"] for r in cases}
    frozen_families = {(r["capability"], r["family"]) for r in cases}
    assert not frozen_prompts & {r["prompt"] for r in generated}
    assert not frozen_families & {
        (r["capabilities"][0], r["provenance"]["family"]) for r in generated
    }
    for prev in ("independent_holdout_v1.json", "independent_holdout_v2.json"):
        earlier = load_holdout(SUITE_PATH.parent / prev)
        assert not frozen_prompts & {r["prompt"] for r in earlier}
        assert not frozen_families & {
            (r["capability"], r["family"]) for r in earlier
        }


def test_math_expected_answers_are_independently_checkable():
    cases = {row["family"]: row for row in load_holdout(SUITE_PATH)}
    assert int(cases["greatest_common_divisor"]["expected"]) == math.gcd(84, 126)
    assert int(cases["least_common_multiple"]["expected"]) == math.lcm(12, 18)
    assert int(cases["median_five"]["expected"]) == statistics.median([7, 2, 15, 11, 8])
    assert int(cases["right_triangle_area"]["expected"]) == 14 * 9 // 2
    assert int(cases["pair_combinations"]["expected"]) == math.comb(8, 2)
    assert int(cases["consecutive_integer_sum"]["expected"]) == sum(range(1, 20))
    assert int(cases["partition_ratio"]["expected"]) == 75 * 2 // 5
    assert int(cases["geometric_next_term"]["expected"]) == 18 * 3
    primes = sum(n > 1 and all(n % d for d in range(2, math.isqrt(n) + 1))
                 for n in range(11, 30))
    assert int(cases["primes_between"]["expected"]) == primes
    assert int(cases["speed_distance"]["expected"]) == 180 // 3 * 5
    assert int(cases["seconds_from_duration"]["expected"]) == 3600 + 25 * 60
    assert int(cases["divisor_count"]["expected"]) == sum(36 % n == 0 for n in range(1, 37))


def test_promotion_accepts_math_gain_without_other_regressions():
    math_cases = cases_for("reasoning.logical")
    json_cases = cases_for("instruction.structured_output")
    tool_cases = cases_for("agent.tool_use")
    old_pass = set(math_cases[:1] + json_cases[:3] + tool_cases)
    new_pass = old_pass | set(math_cases[1:3])
    old = make_report("a"*64, old_pass)
    new = make_report("b"*64, new_pass)
    report = evaluate_upgrade(old, new)
    assert report["technical_gate_passed"] is True
    assert report["decision"] == "pass"
    assert report["per_capability"]["reasoning.logical"]["new_strict"] == 3
    assert report["sample_count"] == 20


def test_promotion_blocks_math_stagnation_and_tool_regression():
    math_cases = cases_for("reasoning.logical")
    tool_cases = cases_for("agent.tool_use")
    old = make_report("a"*64, math_cases[:1] + tool_cases[:2])
    same = make_report("b"*64, math_cases[:1] + tool_cases[:2])
    assert evaluate_upgrade(old, same)["decision"] == "reject"
    regression = make_report("b"*64, math_cases[:3] + tool_cases[1:2])
    outcome = evaluate_upgrade(old, regression)
    assert outcome["decision"] == "reject"
    assert any("agent.tool_use" in msg for msg in outcome["violations"])


def test_promotion_blocks_semantic_regression_even_if_strict_math_rises():
    math_cases = cases_for("reasoning.logical")
    old = make_report("a"*64, math_cases[:1], semantic_only=math_cases[1:7])
    new = make_report("b"*64, math_cases[7:11])
    assert evaluate_upgrade(old, new)["decision"] == "reject"
    assert any("semantic" in reason for reason in evaluate_upgrade(old, new)["violations"])


@pytest.mark.parametrize("change", [
    "suite_sha256", "max_new_tokens", "base_model", "decoding",
])
def test_different_evaluation_conditions_are_not_comparable(change):
    old, new = make_report("a"*64), make_report("b"*64, cases_for("reasoning.logical")[:2])
    new[change] = "different"
    with pytest.raises(ValueError, match="Not comparable"):
        evaluate_upgrade(old, new)


def test_blocks_same_weights_different_cases_and_altered_baseline():
    old, new = make_report("a"*64), make_report("a"*64)
    with pytest.raises(ValueError, match="equals"):
        evaluate_upgrade(old, new)

    new = make_report("b"*64, cases_for("reasoning.logical")[:2])
    new["adapter"]["results"][0]["case_id"] = "tampered-id"
    with pytest.raises(ValueError, match="Different benchmark"):
        evaluate_upgrade(old, new)
    new = make_report("b"*64, cases_for("reasoning.logical")[:2])
    new["base"]["results"][0]["response"] = "different baseline"
    with pytest.raises(ValueError, match="Baseline changed"):
        evaluate_upgrade(old, new)


def test_truncated_or_nonfinite_reference_is_never_promotable():
    old = make_report("a"*64)
    new = make_report("b"*64, cases_for("reasoning.logical")[:2])
    new["adapter"]["results"][0]["truncated"] = True
    new["adapter"]["results"][0]["passed"] = True
    with pytest.raises(ValueError, match="Inconsistent scoring"):
        evaluate_upgrade(old, new)
