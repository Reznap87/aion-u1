"""Compare an immutable base model and its LoRA adapter on unseen task families.

This evaluates only three text capabilities and must never be interpreted
as a general AION index or proof of frontier-model capability.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EXPECTED_CAPABILITIES = frozenset({
    "reasoning.logical", "instruction.structured_output", "agent.tool_use"
})


def load_holdout(path: Path) -> list[dict[str, Any]]:
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("version") != 1:
        raise ValueError("Unknown holdout version")
    rows = document.get("cases")
    if not isinstance(rows, list) or len(rows) < 6:
        raise ValueError("Holdout is missing cases")
    ids: set[str] = set()
    families: set[tuple[str, str]] = set()
    counts: Counter[str] = Counter()
    for case in rows:
        if not isinstance(case, dict) or set(case) != {
            "id", "capability", "family", "kind", "prompt", "expected"
        }:
            raise ValueError("Invalid holdout schema")
        identifier, capability, family = (
            case["id"], case["capability"], case["family"]
        )
        if (not isinstance(identifier, str) or not identifier
                or identifier in ids):
            raise ValueError("Missing or duplicate holdout case ID")
        ids.add(identifier)
        if capability not in EXPECTED_CAPABILITIES:
            raise ValueError("Unsupported holdout capability")
        if not isinstance(family, str) or not family or (capability, family) in families:
            raise ValueError("Duplicate or missing holdout family")
        families.add((capability, family))
        if not isinstance(case["prompt"], str) or not case["prompt"].strip():
            raise ValueError("Invalid holdout prompt")
        if case["kind"] == "exact":
            if not isinstance(case["expected"], str) or not case["expected"]:
                raise ValueError("Exact expected value must be nonempty text")
        elif case["kind"] == "json":
            if not isinstance(case["expected"], (dict, list)):
                raise ValueError("JSON expected value must be object or list")
        else:
            raise ValueError("Unknown verifier kind")
        counts[capability] += 1
    if set(counts) != EXPECTED_CAPABILITIES or min(counts.values()) < 3:
        raise ValueError("Insufficient holdout coverage")
    return rows


def grade(answer: str, case: dict[str, Any]) -> bool:
    if case["kind"] == "exact":
        return answer.strip() == case["expected"]
    try:
        parsed = json.loads(answer.strip())
    except (ValueError, TypeError):
        return False
    # Canonical serialization distinguishes e.g. booleans from integers.
    canonical = lambda value: json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return canonical(parsed) == canonical(case["expected"])


def generate(model: Any, tokenizer: Any, prompt: str, tokens: int) -> dict[str, Any]:
    import torch

    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(chat, return_tensors="pt", add_special_tokens=False)
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    start = time.perf_counter()
    with torch.no_grad():
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=tokens,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    elapsed = round((time.perf_counter() - start) * 1000)
    produced = output[0, inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(produced, skip_special_tokens=True).strip()
    truncated = (
        produced.numel() >= tokens
        and (tokenizer.eos_token_id is None
             or produced[-1].item() != tokenizer.eos_token_id)
    )
    return {
        "response": answer,
        "generated_tokens": int(produced.numel()),
        "latency_ms": elapsed,
        "truncated": bool(truncated),
    }


def evaluate(model: Any, tokenizer: Any, cases: list[dict[str, Any]], tokens: int):
    model.eval()
    results = []
    for case in cases:
        output = generate(model, tokenizer, case["prompt"], tokens)
        results.append({
            "case_id": case["id"],
            "capability": case["capability"],
            "family": case["family"],
            "passed": not output["truncated"] and grade(output["response"], case),
            **output,
        })
    return results


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    passed: Counter[str] = Counter()
    for row in results:
        counts[row["capability"]] += 1
        passed[row["capability"]] += int(row["passed"])
    return {
        "passed": sum(passed.values()),
        "total": len(results),
        "accuracy": sum(passed.values()) / len(results),
        "truncated": sum(bool(row["truncated"]) for row in results),
        "per_capability": {
            capability: {
                "passed": passed[capability],
                "total": counts[capability],
                "accuracy": passed[capability] / counts[capability]
            }
            for capability in sorted(counts)
        },
    }


def compare(base: list[dict[str, Any]], adapter: list[dict[str, Any]]) -> dict[str, Any]:
    if [r["case_id"] for r in base] != [r["case_id"] for r in adapter]:
        raise ValueError("Different evaluation case sets")
    return {
        "wins": [a["case_id"] for b, a in zip(base, adapter)
                 if a["passed"] and not b["passed"]],
        "regressions": [a["case_id"] for b, a in zip(base, adapter)
                        if b["passed"] and not a["passed"]],
        "both_correct": [a["case_id"] for b, a in zip(base, adapter)
                         if b["passed"] and a["passed"]],
        "both_wrong": [a["case_id"] for b, a in zip(base, adapter)
                       if not b["passed"] and not a["passed"]],
    }


def main(argv: list[str] | None = None) -> int:
    from aion_u1.training.model_identity import model_identity
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    if not 1 <= args.max_new_tokens <= 256:
        parser.error("max-new-tokens must be between 1 and 256")
    if not args.adapter.is_dir() or not list(args.adapter.glob("adapter_model*.safetensors")):
        parser.error("Expected actual LoRA adapter with safetensors")
    cases = load_holdout(args.suite)
    base_identity = model_identity(args.base_model, args.revision, None)
    adapter_identity = model_identity(args.base_model, args.revision, str(args.adapter))
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    torch.set_num_threads(2)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable; refusing CPU fallback for GPU pilot")
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, revision=args.revision, trust_remote_code=False
    )
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, revision=args.revision, trust_remote_code=False,
        use_safetensors=True, torch_dtype="auto", attn_implementation="eager",
    )
    base = base.to(args.device)
    loaded_revision = getattr(base.config, "_commit_hash", None)
    if loaded_revision is not None and loaded_revision != args.revision:
        raise ValueError("Loaded base revision did not match pin")
    base_results = evaluate(base, tokenizer, cases, args.max_new_tokens)
    adapted = PeftModel.from_pretrained(base, str(args.adapter))
    if adapted.active_adapter is None:
        raise ValueError("Adapter did not load")
    adapter_results = evaluate(adapted, tokenizer, cases, args.max_new_tokens)
    if model_identity(args.base_model, args.revision, str(args.adapter)) != adapter_identity:
        raise ValueError("Adapter changed while evaluating")

    base_scores = summarize(base_results)
    adapter_scores = summarize(adapter_results)
    report = {
        "schema_version": 1,
        "kind": "offline_v1_base_vs_adapter_holdout",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "evaluation_commit": os.environ.get("GITHUB_SHA"),
        "suite": str(args.suite),
        "suite_sha256": hashlib.sha256(args.suite.read_bytes()).hexdigest(),
        "base_model": args.base_model,
        "base_identity": base_identity,
        "adapter_identity": adapter_identity,
        "max_new_tokens": args.max_new_tokens,
        "device": args.device,
        "decoding": "greedy / instruct chat template / attention mask",
        "base": {"summary": base_scores, "results": base_results},
        "adapter": {"summary": adapter_scores, "results": adapter_results},
        "comparison": compare(base_results, adapter_results),
        "limitations": [
            "18 cases across only three text capabilities",
            "Task families differ from template training families, but sample is small",
            "Simulated tool selection is not end-to-end tool use",
            "No frontier-model comparison and no AION overall index",
            "Train/eval split from the same templates is not independent",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "base": base_scores,
        "adapter": adapter_scores,
        "comparison": report["comparison"],
        "report": str(args.output),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
