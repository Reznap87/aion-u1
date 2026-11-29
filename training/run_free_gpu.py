"""Zero-paid-API, user-approved offline-v1 GPU pilot.

Runs only after an explicit CUDA precheck (except --prepare-only for CI).
The free-of-charge status is controlled by the Colab/Kaggle account/runtime,
not this script. Never use a paid notebook runtime without owner approval.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from aion_u1.privacy import scan_row
from aion_u1.training.config import load_sft_config
from aion_u1.training.data import read_jsonl
from aion_u1.training.health import validate_adapter_statistics, check_training_metrics

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "training/configs/sft_lora_offline_v1_qwen25_free_gpu.yaml"
BUILD = ROOT / "build/offline_v1"
SUITE = ROOT / "evaluations/offline_v1/independent_holdout_v1.json"
REPORT = ROOT / "reports/offline-v1-qwen25-free-gpu-holdout.json"
APPROVED_LICENSE = "AION-U1-self-generated-owner-approved-v1"
EXPECTED = Counter({
    "reasoning.logical": 100,
    "instruction.structured_output": 100,
    "agent.tool_use": 100,
})


def command(*args: str) -> None:
    print("Running:", " ".join(args), flush=True)
    subprocess.run(list(args), cwd=ROOT, check=True, env={
        **os.environ,
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })


def gpu_preflight() -> dict[str, object]:
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Free CUDA runtime not enabled. Stop: no CPU fallback.")
    props = torch.cuda.get_device_properties(0)
    memory_gib = props.total_memory / (1024 ** 3)
    if memory_gib < 13:
        raise RuntimeError(
            f"GPU memory {memory_gib:.1f} GiB is too small for this pilot"
        )
    return {"gpu": props.name, "memory_gib": round(memory_gib, 2)}


def verify_approved_input(path: Path) -> None:
    report = json.loads((BUILD / "report.json").read_text(encoding="utf-8"))
    rows = read_jsonl(path)
    if report["external_api_calls"] != 0 or report["verified_candidates"] != 300:
        raise RuntimeError("Generator output is not the reviewed 300-row pilot")
    if len(rows) != 300 or len({row["id"] for row in rows}) != 300:
        raise RuntimeError("Pilot candidate count or IDs changed")
    counts: Counter[str] = Counter()
    for row in rows:
        if (row.get("provenance", {}).get("source") != "algorithmic_generated"
                or row.get("provenance", {}).get("generator") != "offline-v1"
                or row.get("provenance", {}).get("seed") != 42
                or row.get("provenance", {}).get("license") != "unreviewed"
                or row.get("provenance", {}).get("training_approved") is not False):
            raise RuntimeError("Unreviewed source or approval state differs")
        if (row.get("verification") or {}).get("status") != "verified":
            raise RuntimeError("Unverified candidate encountered")
        if scan_row(row):
            raise RuntimeError("Potential PII or secret found in candidates")
        capability = row["capabilities"]
        if not isinstance(capability, list) or len(capability) != 1:
            raise RuntimeError("Invalid capability assignment")
        counts[capability[0]] += 1
    if counts != EXPECTED:
        raise RuntimeError(f"Unexpected capability counts: {counts}")


def prepare() -> None:
    if BUILD.exists():
        raise FileExistsError(
            f"{BUILD} already exists. Use a fresh notebook runtime."
        )
    cfg = load_sft_config(CONFIG)
    if cfg.model.base_model != "Qwen/Qwen2.5-1.5B-Instruct" or cfg.model.revision != (
        "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
    ):
        raise RuntimeError("Model pin changed; review required")
    if not cfg.data.require_training_approval or not cfg.model.license_acknowledged:
        raise RuntimeError("Approval and model license gates must remain enabled")
    if cfg.model.dtype != "float32" or cfg.training.fp16 or cfg.training.bf16:
        raise RuntimeError("Unsafe training precision: use float32/no mixed precision")
    command(
        sys.executable, "-m", "aion_u1.training.offline",
        "--output-dir", str(BUILD), "--count-per-family", "100", "--seed", "42",
    )
    pending = BUILD / "best_pending_approval.jsonl"
    verify_approved_input(pending)
    command(
        "aion-u1-approve-sft", "--input", str(pending),
        "--output", str(BUILD / "approved.jsonl"),
        "--license", APPROVED_LICENSE,
        "--operator", "Reznap87",
        "--confirm-all", "--block-pii",
    )
    command(
        "aion-u1-prepare-sft", "--input", str(BUILD / "approved.jsonl"),
        "--output", str(BUILD / "sft_canonical.jsonl"),
        "--train-output", str(BUILD / "sft_train.jsonl"),
        "--eval-output", str(BUILD / "sft_eval.jsonl"),
        "--eval-fraction", "0.1", "--seed", "314159", "--require-approved",
    )
    train = read_jsonl(BUILD / "sft_train.jsonl")
    evaluation = read_jsonl(BUILD / "sft_eval.jsonl")
    if len(train) + len(evaluation) != 300:
        raise RuntimeError("Prepared train/eval split lost data")
    if not all(row.get("provenance", {}).get("training_approved") for row in train + evaluation):
        raise RuntimeError("Unapproved row in train/eval split")
    if not SUITE.is_file():
        raise RuntimeError("Independent holdout suite is missing")
    command(
        "aion-u1-preflight", "--config", str(CONFIG),
        "--suite", "evaluations/capability_suite/benchmark_hard_v2.yaml",
        "--capabilities", "configs/capabilities.yaml",
    )
    print(json.dumps({
        "approved_rows": 300,
        "train_rows": len(train),
        "eval_rows": len(evaluation),
        "source": "algorithmic_generated/offline-v1",
        "paid_teacher_calls": 0,
        "holdout": str(SUITE),
        "warning": "Random train/eval split is not a generalization benchmark",
    }, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare-only", action="store_true",
        help="CI preflight without using GPU or downloading model weights",
    )
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    gpu_info = None if args.prepare_only else gpu_preflight()
    prepare()
    if args.prepare_only:
        print("Preparation and offline preflight passed; training not started")
        return 0
    assert gpu_info is not None
    print(json.dumps(gpu_info), flush=True)
    command(
        "aion-u1-train-sft", "--config", str(CONFIG),
        "--suite", "evaluations/capability_suite/benchmark_hard_v2.yaml",
    )
    cfg = load_sft_config(CONFIG)
    path = ROOT / cfg.run.output_dir
    manifest = json.loads((path / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise RuntimeError("LoRA training did not complete")
    if not isinstance(manifest.get("metrics"), dict):
        raise RuntimeError("Completed manifest lacks valid training metrics")
    check_training_metrics(manifest["metrics"])
    health = manifest.get("adapter_health")
    if not isinstance(health, dict):
        raise RuntimeError("Adapter weight health evidence is missing")
    validate_adapter_statistics(health)
    adapter = path / "final_model"
    if not list(adapter.glob("adapter_model*.safetensors")):
        raise RuntimeError("LoRA safetensors adapter not found")
    command(
        sys.executable, "-m", "aion_u1.training.eval_holdout",
        "--suite", str(SUITE),
        "--base-model", cfg.model.base_model,
        "--revision", cfg.model.revision,
        "--adapter", str(adapter),
        "--max-new-tokens", "48",
        "--device", "cuda",
        "--output", str(REPORT),
    )
    scores = json.loads(REPORT.read_text(encoding="utf-8"))
    print(json.dumps({
        "status": "training_and_holdout_completed",
        "model": cfg.model.base_model,
        "gpu": gpu_info,
        "adapter_health": health,
        "baseline": scores["base"]["summary"],
        "adapter": scores["adapter"]["summary"],
        "differences": scores["comparison"],
        "model_artifacts": str(path),
        "evaluation_report": str(REPORT),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
