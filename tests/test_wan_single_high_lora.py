from types import SimpleNamespace
from unittest.mock import Mock

import torch

from musubi_tuner.wan_generate_video import load_dit_models


def _args(**overrides):
    values = {
        "load_boundary_latents": None,
        "dit_high_noise": None,
        "lazy_loading": False,
        "dit": "models/high.safetensors",
        "lora_weight": None,
        "lora_multiplier": None,
        "lora_weight_high_noise": ["output/high.safetensors"],
        "lora_multiplier_high_noise": [0.8],
        "offload_inactive_dit": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_single_high_dit_uses_high_lora(monkeypatch):
    loader = Mock(return_value=object())
    monkeypatch.setattr("musubi_tuner.wan_generate_video.load_dit_model", loader)
    args = _args()

    models = load_dit_models(args, object(), torch.device("cpu"), torch.bfloat16)

    assert len(models) == 1
    assert loader.call_args.args[1:4] == ("models/high.safetensors", ["output/high.safetensors"], [0.8])


def test_low_boundary_pass_does_not_apply_high_lora(tmp_path, monkeypatch):
    boundary = tmp_path / "boundary.pt"
    boundary.touch()
    loader = Mock(return_value=object())
    monkeypatch.setattr("musubi_tuner.wan_generate_video.load_dit_model", loader)
    args = _args(
        load_boundary_latents=str(boundary),
        dit="models/low.safetensors",
        lora_weight=["output/low.safetensors"],
        lora_multiplier=[1.25],
    )

    models = load_dit_models(args, object(), torch.device("cpu"), torch.bfloat16)

    assert len(models) == 1
    assert loader.call_args.args[1:4] == ("models/low.safetensors", ["output/low.safetensors"], [1.25])
