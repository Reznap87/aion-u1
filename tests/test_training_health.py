import math

import pytest

from aion_u1.training.data import TrainingDataError
from aion_u1.training.health import (
    check_training_metrics, inspect_live_lora, validate_adapter_statistics
)


@pytest.mark.parametrize("metric", ["loss", "train_loss", "eval_loss", "grad_norm"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_metric_fails_closed(metric, value):
    with pytest.raises(TrainingDataError, match="Nicht-finite"):
        check_training_metrics({metric: value})


def test_finite_logs_and_unrelated_metadata_pass():
    check_training_metrics({"loss": 1.2, "grad_norm": 0.8, "epoch": 1.0})
    check_training_metrics({"eval_loss": 0.4, "other": "not-a-number"})


@pytest.mark.parametrize("stats", [
    {"lora_b_tensors": 0, "lora_b_nonzero_tensors": 0, "nonfinite_tensors": 0},
    {"lora_b_tensors": 196, "lora_b_nonzero_tensors": 0, "nonfinite_tensors": 0},
    {"lora_b_tensors": 3, "lora_b_nonzero_tensors": 1, "nonfinite_tensors": 1},
    {"lora_b_tensors": 3, "lora_b_nonzero_tensors": 4, "nonfinite_tensors": 0},
])
def test_corrupt_or_unchanged_adapter_never_accepted(stats):
    with pytest.raises(TrainingDataError):
        validate_adapter_statistics(stats)


def test_updated_adapter_accepted():
    validate_adapter_statistics({
        "lora_b_tensors": 196,
        "lora_b_nonzero_tensors": 196,
        "nonfinite_tensors": 0,
    })


class _Value:
    def __init__(self, values):
        self.values = values
    def detach(self):
        return self


class _Scalar:
    def __init__(self, value):
        self.value = value
    def item(self):
        return self.value


class _Torch:
    @staticmethod
    def isfinite(tensor):
        return type("T", (), {"all": lambda self: _Scalar(
            all(math.isfinite(value) for value in tensor.values)
        )})()

    @staticmethod
    def count_nonzero(tensor):
        return _Scalar(sum(value != 0 for value in tensor.values))


class _Model:
    def __init__(self, b, a=(1.0,)):
        self.b, self.a = b, a
    def named_parameters(self):
        yield "base_model.model.lora_A.default.weight", _Value(self.a)
        yield "base_model.model.lora_B.default.weight", _Value(self.b)


def test_actual_lora_weights_must_change():
    with pytest.raises(TrainingDataError, match="Sämtliche"):
        inspect_live_lora(_Model((0.0, 0.0)), _Torch)
    health = inspect_live_lora(_Model((0.0, 0.25)), _Torch)
    assert health["lora_b_nonzero_tensors"] == 1
    assert health["lora_b_tensors"] == 1
    assert health["nonfinite_tensors"] == 0


def test_nonfinite_tensor_rejected():
    with pytest.raises(TrainingDataError, match="NaN/Inf"):
        inspect_live_lora(_Model((float("nan"), 0.0)), _Torch)


def test_free_gpu_config_blocks_the_previous_fp16_failure():
    from pathlib import Path
    from aion_u1.training.config import load_sft_config
    root = Path(__file__).resolve().parents[1]
    cfg = load_sft_config(root / "training/configs/sft_lora_offline_v1_qwen25_free_gpu.yaml")
    assert cfg.model.dtype == "float32"
    assert not cfg.training.fp16
    assert not cfg.training.bf16
    assert "v2" in cfg.run.output_dir
