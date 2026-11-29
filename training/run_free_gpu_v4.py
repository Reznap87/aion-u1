"""V4 math/replay experiment, authorized 29 November 2026.

Use exactly 384 approved math-curriculum-v1 examples (seed 20261130,
48 per family) plus the already approved offline-v2 corpus. No teacher API.
Training is a new FP32 LoRA from the pinned base, not a resumed adapter.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile
from collections import Counter
from pathlib import Path

import run_free_gpu_v3 as v3
from aion_u1.privacy import scan_row
from aion_u1.training.config import load_sft_config
from aion_u1.training.data import read_jsonl, write_jsonl, select_canonical
from aion_u1.training.eval_holdout import load_holdout
from aion_u1.training.health import check_training_metrics, validate_adapter_statistics
from aion_u1.training.math_curriculum import FAMILIES, VERSION, build_examples
from aion_u1.training.ranking import rank_candidates
from aion_u1.training.regression_gate import evaluate_upgrade
from aion_u1.training.run_helpers import gpu_preflight

ROOT = v3.ROOT
BUILD = ROOT / "build/math_v4"
CONFIG = ROOT / "training/configs/sft_lora_math_replay_qwen25_free_gpu_v4.yaml"
SUITES = {name: ROOT / f"evaluations/offline_v1/independent_holdout_{name}.json"
          for name in ("v1", "v2", "v3")}
APPROVAL = "AION-U1-self-generated-owner-approved-math-v1"
HOLD_FAMILIES = {"elapsed_minutes", "set_common_count"}
OUTPUT = ROOT / "artifacts/sft/math_replay_qwen25_free_gpu_v4"
REFERENCE = ROOT / "build/v3_reference_adapter"
REFERENCE_SHA256 = "451f02cddc8bf474d5f08179e357b65f50e7cd6ed30c80d933f938c3acbd3e89"


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_math(rows: list[dict]) -> None:
    bank, source = build_examples(48, 20261130)
    _, expected, _, report = rank_candidates(source, bank)
    if report["verified_candidates"] != 384 or len(expected) != 384:
        raise ValueError("Reference curriculum verification failed")
    def key(row):
        return row["id"]
    if len(rows) != 384 or sorted(rows, key=key) != sorted(expected, key=key):
        raise ValueError("Math candidates differ from exact authorized generator")
    if Counter(r["provenance"]["family"] for r in rows) != {
        name: 48 for name in FAMILIES
    }:
        raise ValueError("Wrong math family coverage")
    for row in rows:
        if (row["provenance"]["training_approved"] is not False
                or row["provenance"]["license"] != "unreviewed"
                or row["verification"]["status"] != "verified"
                or row["verification"]["score"] != 1.0
                or scan_row(row)):
            raise ValueError("Unsafe or already approved math candidate")


def combine(replay_train, replay_eval, math_rows):
    all_rows = replay_train + replay_eval + math_rows
    if (len(replay_train), len(replay_eval), len(math_rows)) != (288, 96, 384):
        raise ValueError("Wrong source counts")
    for row in all_rows:
        p = row["provenance"]
        scope = {"offline-v2": v3.APPROVAL, VERSION: APPROVAL}.get(p.get("generator"))
        if (not scope or p.get("license") != scope
                or p.get("training_approved") is not True
                or row["verification"]["status"] != "verified"
                or row["verification"]["score"] != 1.0 or scan_row(row)):
            raise ValueError("Unapproved or unverified canonical data")
    train = replay_train + [r for r in math_rows if r["provenance"]["family"] not in HOLD_FAMILIES]
    valid = replay_eval + [r for r in math_rows if r["provenance"]["family"] in HOLD_FAMILIES]
    def family(r):
        return (r["capabilities"][0], r["provenance"]["family"])
    def prompt(r):
        return r["messages"][0]["content"]
    prompts = [prompt(r) for r in all_rows]
    if (len(set(prompts)) != 768 or len({r["id"] for r in all_rows}) != 768
            or {family(r) for r in train} & {family(r) for r in valid}
            or (len(train), len(valid)) != (576, 192)):
        raise ValueError("Duplicates or family leakage in combined split")
    for suite in SUITES.values():
        cases = load_holdout(suite)
        if set(prompts) & {c["prompt"] for c in cases}:
            raise ValueError("Exact benchmark prompt leakage")
        if {family(r) for r in all_rows} & {(c["capability"], c["family"]) for c in cases}:
            raise ValueError("Benchmark family-label overlap")
    return sorted(train, key=lambda r:r["id"]), sorted(valid, key=lambda r:r["id"])


def prepare():
    cfg = load_sft_config(CONFIG)
    if (cfg.model.base_model != v3.MODEL or cfg.model.revision != v3.REVISION
            or cfg.model.dtype != "float32" or cfg.training.fp16 or cfg.training.bf16
            or not cfg.model.license_acknowledged or not cfg.data.require_training_approval
            or cfg.run.resume_from_checkpoint is not None
            or (ROOT / cfg.run.output_dir) != OUTPUT):
        raise ValueError("V4 configuration safety gate failed")
    if BUILD.exists():
        raise FileExistsError("Start with a fresh runtime, do not overwrite V4 data")
    v3.prepare()
    pending = BUILD / "math_source"
    v3.command(sys.executable, "-m", "aion_u1.training.math_curriculum",
               "--output-dir", str(pending), "--count-per-family", "48",
               "--seed", "20261130")
    source = pending / "best_pending_approval.jsonl"
    verify_math(read_jsonl(source))
    v3.command("aion-u1-approve-sft", "--input", str(source),
               "--output", str(BUILD/"math_approved.jsonl"),
               "--operator", "Reznap87", "--license", APPROVAL,
               "--confirm-all", "--block-pii")
    math_rows = select_canonical(read_jsonl(BUILD/"math_approved.jsonl"), require_approved=True)
    train, valid = combine(read_jsonl(v3.BUILD/"sft_train.jsonl"),
                           read_jsonl(v3.BUILD/"sft_eval.jsonl"), math_rows)
    write_jsonl(train, BUILD/"sft_train.jsonl")
    write_jsonl(valid, BUILD/"sft_eval.jsonl")
    v3.command("aion-u1-preflight", "--config", str(CONFIG),
               "--suite", "evaluations/capability_suite/benchmark_hard_v2.yaml",
               "--capabilities", "configs/capabilities.yaml")
    report = {
        "math_approved": 384, "replay_approved": 384,
        "train": len(train), "validation": len(valid),
        "train_capabilities": dict(Counter(r["capabilities"][0] for r in train)),
        "validation_capabilities": dict(Counter(r["capabilities"][0] for r in valid)),
        "family_overlap": 0, "math_source_sha256": digest_file(source),
        "train_sha256": digest_file(BUILD/"sft_train.jsonl"),
        "eval_sha256": digest_file(BUILD/"sft_eval.jsonl"),
        "paid_api_calls": 0,
        "training_started": False,
    }
    (BUILD/"preflight.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def import_reference(zip_path: Path):
    if digest_file(zip_path) != REFERENCE_SHA256:
        raise ValueError("Expected original V3 result ZIP with documented SHA-256; do not repackage")
    prefix = "artifacts/sft/offline_v2_qwen25_free_gpu_v3/final_model/"
    allowed = {"adapter_config.json", "adapter_model.safetensors"}
    REFERENCE.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(zip_path) as archive:
        for name in sorted(allowed):
            info = archive.getinfo(prefix + name)
            if info.file_size > 200 * 1024 * 1024:
                raise ValueError("Unexpected reference adapter size")
            (REFERENCE/name).write_bytes(archive.read(info))
    config = json.loads((REFERENCE/"adapter_config.json").read_text(encoding="utf-8"))
    if config.get("base_model_name_or_path") != v3.MODEL:
        raise ValueError("Reference adapter base mismatch")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--reference-zip", type=Path)
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    if not args.prepare_only:
        if args.reference_zip is None:
            parser.error("--reference-zip is required for matched V3/V4 evaluation")
        gpu_preflight()
        import_reference(args.reference_zip)
    prepare()
    if args.prepare_only:
        return 0
    v3.command("aion-u1-train-sft", "--config", str(CONFIG),
               "--suite", "evaluations/capability_suite/benchmark_hard_v2.yaml")
    manifest = json.loads((OUTPUT/"run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "completed":
        raise RuntimeError("Training did not complete")
    check_training_metrics(manifest.get("metrics", {}))
    validate_adapter_statistics(manifest.get("adapter_health", {}))
    if not (OUTPUT/"final_model/adapter_model.safetensors").is_file():
        raise RuntimeError("Missing V4 safetensors")
    reports = ROOT/"reports/math_v4"
    reports.mkdir(parents=True, exist_ok=True)
    for name, suite in SUITES.items():
        for label, adapter in (("reference", REFERENCE), ("candidate", OUTPUT/"final_model")):
            v3.command(sys.executable, "-m", "aion_u1.training.eval_holdout",
                       "--suite", str(suite), "--base-model", v3.MODEL,
                       "--revision", v3.REVISION, "--adapter", str(adapter),
                       "--max-new-tokens", "48", "--device", "cuda",
                       "--output", str(reports/f"{name}-{label}.json"))
    outcomes = {}
    for name in SUITES:
        reference = json.loads((reports/f"{name}-reference.json").read_text())
        candidate = json.loads((reports/f"{name}-candidate.json").read_text())
        try:
            gate = evaluate_upgrade(reference, candidate)
        except ValueError as exc:
            gate = {"decision": "reject", "violations": [str(exc)],
                    "technical_gate_passed": False}
        outcomes[name] = gate
    # A new-suite improvement is necessary, but do not require math gains
    # on every old small suite. No lost correct answers on ANY suite.
    ready = outcomes["v3"]["technical_gate_passed"]
    for gate in outcomes.values():
        if "per_capability" not in gate:
            ready = False
        for cap in gate.get("per_capability", {}).values():
            if cap["strict_regressions"] or cap["semantic_regressions"]:
                ready = False
    result = {"technical_progress": bool(ready), "production_approved": False,
              "gates": outcomes, "note": "Research experiment; no automatic deployment"}
    (reports/"decision.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
