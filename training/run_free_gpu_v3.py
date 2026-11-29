"""Prepare and train the 384 explicitly owner-approved offline-v2 examples.

The user's 2026-11-29 approval applies ONLY to deterministic offline-v2,
seed=20261129, count_per_family=32. This never enables paid teacher APIs.
GPU training is started ONLY from a user-chosen free Colab/Kaggle runtime.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from aion_u1.privacy import scan_row
from aion_u1.training.config import load_sft_config
from aion_u1.training.data import read_jsonl
from aion_u1.training.health import check_training_metrics, validate_adapter_statistics
from aion_u1.training.offline_v2 import FAMILIES
from aion_u1.training.run_helpers import gpu_preflight

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/offline_v2"
CONFIG = ROOT / "training/configs/sft_lora_offline_v2_qwen25_free_gpu_v3.yaml"
SUITES = {
    "v1": ROOT / "evaluations/offline_v1/independent_holdout_v1.json",
    "v2": ROOT / "evaluations/offline_v1/independent_holdout_v2.json",
}
APPROVAL = "AION-U1-self-generated-owner-approved-v2"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def command(*args: str) -> None:
    print("Running:", " ".join(args), flush=True)
    subprocess.run(list(args), cwd=ROOT, check=True, env={
        **os.environ, "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })


def verify_candidates(path: Path, report_path: Path) -> str:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows = read_jsonl(path)
    if report.get("verified_candidates") != 384 or report.get("external_api_calls") != 0:
        raise ValueError("This is not the approved 384-row offline-v2 source")
    if report.get("rejected_candidates") or report.get("errored_candidates"):
        raise ValueError("Offline source contains failed candidates")
    if len(rows) != 384 or len({row.get("id") for row in rows}) != 384:
        raise ValueError("Unexpected number of unique candidates")
    families = Counter()
    seen_prompts = set()
    for row in rows:
        provenance = row.get("provenance", {})
        if (
            provenance.get("generator") != "offline-v2"
            or provenance.get("source") != "algorithmic_generated"
            or provenance.get("seed") != 20261129
            or provenance.get("license") != "unreviewed"
            or provenance.get("training_approved") is not False
            or row.get("verification", {}).get("status") != "verified"
            or row.get("verification", {}).get("score") != 1.0
        ):
            raise ValueError("Unapproved, mismatched or unverified candidate")
        if scan_row(row):
            raise ValueError("Privacy findings in offline-v2 candidate")
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt or prompt in seen_prompts:
            raise ValueError("Duplicate or missing prompt")
        seen_prompts.add(prompt)
        caps = row.get("capabilities")
        if not isinstance(caps, list) or len(caps) != 1:
            raise ValueError("Invalid candidate capability")
        families[(caps[0], provenance.get("family"))] += 1

    required = {
        (cap, family): 32 for cap, these in FAMILIES.items() for family in these
    }
    if families != required:
        raise ValueError("Wrong capability/family coverage")
    from aion_u1.training.eval_holdout import load_holdout
    for name, suite in SUITES.items():
        cases = load_holdout(suite)
        if set(row["prompt"] for row in rows) & {case["prompt"] for case in cases}:
            raise ValueError(f"Leakage into independent {name} suite")
        if {(row["capabilities"][0], row["provenance"]["family"]) for row in rows} & {
            (case["capability"], case["family"]) for case in cases
        }:
            raise ValueError(f"Task-family leakage into independent {name} suite")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare() -> dict:
    if BUILD.exists():
        raise FileExistsError("Existing offline_v2 build: start a fresh runtime")
    cfg = load_sft_config(CONFIG)
    if (cfg.model.base_model != MODEL or cfg.model.revision != REVISION
            or cfg.model.dtype != "float32" or cfg.training.fp16
            or cfg.training.bf16 or not cfg.model.license_acknowledged
            or not cfg.data.require_training_approval):
        raise ValueError("Model/license/precision/approval safety gate failed")
    if cfg.run.resume_from_checkpoint is not None:
        raise ValueError("V3 must start from pinned base, not an unknown checkpoint")
    if "offline_v2" not in cfg.run.output_dir or "_v3" not in cfg.run.output_dir:
        raise ValueError("V3 must not overwrite older adapters")
    command(
        sys.executable, "-m", "aion_u1.training.offline_v2",
        "--output-dir", str(BUILD), "--count-per-family", "32",
        "--seed", "20261129",
    )
    source = BUILD / "best_pending_approval.jsonl"
    digest = verify_candidates(source, BUILD / "report.json")
    command(
        "aion-u1-approve-sft",
        "--input", str(source),
        "--output", str(BUILD / "approved.jsonl"),
        "--operator", "Reznap87",
        "--license", APPROVAL,
        "--confirm-all", "--block-pii",
    )
    command(
        "aion-u1-prepare-sft",
        "--input", str(BUILD / "approved.jsonl"),
        "--output", str(BUILD / "sft_canonical.jsonl"),
        "--require-approved",
    )
    command(
        sys.executable, "-m", "aion_u1.training.family_split",
        "--input", str(BUILD / "sft_canonical.jsonl"),
        "--train-output", str(BUILD / "sft_train.jsonl"),
        "--eval-output", str(BUILD / "sft_eval.jsonl"),
        "--report", str(BUILD / "family_split_report.json"),
    )
    train = read_jsonl(BUILD / "sft_train.jsonl")
    evaluation = read_jsonl(BUILD / "sft_eval.jsonl")
    if len(train) != 288 or len(evaluation) != 96:
        raise ValueError("Expected 288 training and 96 family-disjoint validation rows")
    for row in train + evaluation:
        prov = row["provenance"]
        if (
            prov.get("training_approved") is not True
            or prov.get("license") != APPROVAL
            or prov.get("generator") != "offline-v2"
            or row["verification"]["status"] != "verified"
            or scan_row(row)
        ):
            raise ValueError("Unapproved or unsafe canonical training row")
    command(
        "aion-u1-preflight",
        "--config", str(CONFIG),
        "--suite", "evaluations/capability_suite/benchmark_hard_v2.yaml",
        "--capabilities", "configs/capabilities.yaml",
    )
    summary = {
        "candidate_sha256": digest,
        "generator": "offline-v2",
        "seed": 20261129,
        "source_examples": 384,
        "training_examples": len(train),
        "validation_examples": len(evaluation),
        "approval_scope": APPROVAL,
        "paid_api_calls": 0,
        "training_started": False,
    }
    (BUILD / "approval_preflight.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    gpu = None if args.prepare_only else gpu_preflight()
    summary = prepare()
    print(json.dumps(summary, indent=2), flush=True)
    if args.prepare_only:
        return 0

    command(
        "aion-u1-train-sft", "--config", str(CONFIG),
        "--suite", "evaluations/capability_suite/benchmark_hard_v2.yaml",
    )
    cfg = load_sft_config(CONFIG)
    output = ROOT / cfg.run.output_dir
    manifest = json.loads((output / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise RuntimeError("LoRA run is not completed")
    check_training_metrics(manifest.get("metrics", {}))
    validate_adapter_statistics(manifest.get("adapter_health", {}))
    adapter = output / "final_model"
    if not list(adapter.glob("adapter_model*.safetensors")):
        raise RuntimeError("No successful safetensors LoRA artifact")
    results = {}
    for name, suite in SUITES.items():
        report_path = ROOT / f"reports/offline-v3-qwen25-holdout-{name}.json"
        command(
            sys.executable, "-m", "aion_u1.training.eval_holdout",
            "--suite", str(suite),
            "--base-model", MODEL, "--revision", REVISION,
            "--adapter", str(adapter),
            "--max-new-tokens", "48", "--device", "cuda",
            "--output", str(report_path),
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        results[name] = {
            "base": report["base"]["summary"],
            "v3_adapter": report["adapter"]["summary"],
            "comparison": report["comparison"],
        }
    print(json.dumps({
        "status": "completed_with_adapter_health",
        "gpu": gpu,
        "adapter_health": manifest["adapter_health"],
        "results": results,
        "limitations": "Small holdouts; V3 trains from base, not as a continuation of previous V2 adapter",
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
