import pytest
import torch
import torch.nn as nn

from musubi_tuner.modules.quantized_checkpoint_utils import (
    quantize_activation,
    dequantize_activation,
    create_fp8_checkpoint_wrapper,
    create_fp8_cpu_offloading_wrapper,
)
from musubi_tuner.training.parser_common import setup_parser_common


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("fp8_dtype_str", ["e4m3", "e5m2"])
def test_quantize_dequantize_roundtrip(dtype, fp8_dtype_str):
    torch.manual_seed(42)
    x = torch.randn(4, 32, 64, dtype=dtype)
    fp8_dtype = torch.float8_e4m3fn if fp8_dtype_str == "e4m3" else torch.float8_e5m2

    fp8_tensor, scale = quantize_activation(x, fp8_dtype)
    assert fp8_tensor.dtype == fp8_dtype
    assert scale.dtype == torch.float32

    reconstructed = dequantize_activation(fp8_tensor, scale, dtype)
    assert reconstructed.dtype == dtype
    assert reconstructed.shape == x.shape

    # Check relative error
    rel_error = (x.float() - reconstructed.float()).abs() / (x.abs().float() + 1e-6)
    # Mean relative error should be small (< 10% for e4m3, < 20% for e5m2)
    assert rel_error.mean().item() < 0.20


@pytest.mark.parametrize("fp8_dtype_str", ["e4m3", "e5m2"])
def test_fp8_checkpoint_wrapper_backward(fp8_dtype_str):
    torch.manual_seed(42)

    class SimpleBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(32, 32, bias=False)

        def _forward(self, x, extra_tensor, non_tensor_arg):
            assert isinstance(non_tensor_arg, str)
            return self.linear(x) + extra_tensor

    model = SimpleBlock()
    x = torch.randn(4, 32, requires_grad=True)
    extra = torch.randn(4, 32, requires_grad=True)

    wrapped_forward = create_fp8_checkpoint_wrapper(model._forward, fp8_dtype_str)
    out = wrapped_forward(x, extra, "test_string")

    loss = out.sum()
    loss.backward()

    assert x.grad is not None
    assert extra.grad is not None
    assert model.linear.weight.grad is not None
    assert not torch.isnan(x.grad).any()
    assert not torch.isnan(model.linear.weight.grad).any()


@pytest.mark.parametrize("fp8_dtype_str", ["e4m3", "e5m2"])
def test_fp8_cpu_offloading_wrapper_backward(fp8_dtype_str):
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class SimpleBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(32, 32, bias=False)

        def _forward(self, x, extra_tensor, non_tensor_arg):
            assert isinstance(non_tensor_arg, int)
            return self.linear(x) + extra_tensor + non_tensor_arg

    model = SimpleBlock().to(device)
    x = torch.randn(4, 32, device=device, requires_grad=True)
    extra = torch.randn(4, 32, device=device, requires_grad=True)

    wrapped_forward = create_fp8_cpu_offloading_wrapper(model._forward, device, fp8_dtype_str)
    out = wrapped_forward(x, extra, 42)

    loss = out.sum()
    loss.backward()

    assert x.grad is not None
    assert extra.grad is not None
    assert model.linear.weight.grad is not None
    assert not torch.isnan(x.grad).any()
    assert not torch.isnan(model.linear.weight.grad).any()


def test_parser_activation_checkpointing_fp8_args():
    parser = setup_parser_common()
    args = parser.parse_args(
        [
            "--dataset_config",
            "x.toml",
            "--dit",
            "x.safetensors",
            "--gradient_checkpointing",
            "--activation_checkpointing_fp8",
            "--activation_checkpointing_fp8_dtype",
            "e5m2",
        ]
    )
    assert args.activation_checkpointing_fp8 is True
    assert args.activation_checkpointing_fp8_dtype == "e5m2"


def test_split_attn_head_chunked_matches_unsplit():
    from musubi_tuner.wan.modules.attention import flash_attention

    torch.manual_seed(42)
    b, l, num_heads, head_dim = 1, 64, 40, 128
    q = torch.randn(b, l, num_heads, head_dim, dtype=torch.bfloat16)
    k = torch.randn(b, l, num_heads, head_dim, dtype=torch.bfloat16)
    v = torch.randn(b, l, num_heads, head_dim, dtype=torch.bfloat16)

    out_unsplit = flash_attention([q.clone(), k.clone(), v.clone()], split_attn=False, attn_mode="sdpa")
    out_split = flash_attention([q.clone(), k.clone(), v.clone()], split_attn=True, attn_mode="sdpa")

    assert out_split.shape == out_unsplit.shape
    assert torch.allclose(out_split, out_unsplit, atol=1e-3, rtol=1e-3)


def test_fast_fp8_linear_forward_patch():
    from musubi_tuner.modules.fp8_optimization_utils import fp8_linear_forward_patch

    torch.manual_seed(42)
    in_features, out_features, block_size = 512, 1024, 64
    linear = nn.Linear(in_features, out_features, bias=True, dtype=torch.bfloat16)

    # Mock block-wise FP8 attributes on the Linear layer
    num_blocks = in_features // block_size
    linear.weight = nn.Parameter(linear.weight.to(torch.float8_e4m3fn), requires_grad=False)
    linear.scale_weight = torch.ones(out_features, num_blocks, 1, dtype=torch.bfloat16)

    x = torch.randn(2, 32, in_features, dtype=torch.bfloat16)
    out = fp8_linear_forward_patch(linear, x)

    assert out.shape == (2, 32, out_features)
    assert out.dtype == torch.bfloat16
    assert not torch.isnan(out).any()


def test_fast_rope_apply_inplace():
    from musubi_tuner.wan.modules.model import rope_apply_inplace_cached

    torch.manual_seed(42)
    b, s, n, d = 1, 64, 40, 64
    x = torch.randn(b, s, n, d * 2, dtype=torch.bfloat16)
    grid_sizes = torch.tensor([[4, 4, 4]], dtype=torch.long)
    freqs = torch.polar(torch.ones(s, 1, d), torch.randn(s, 1, d))

    out = rope_apply_inplace_cached(x, grid_sizes, [freqs])
    assert out.shape == (b, s, n, d * 2)
    assert out.dtype == torch.bfloat16
    assert not torch.isnan(out).any()


def test_wan_rmsnorm():
    from musubi_tuner.wan.modules.model import WanRMSNorm

    torch.manual_seed(42)
    dim = 5120
    norm = WanRMSNorm(dim=dim, eps=1e-6)
    x = torch.randn(1, 32, dim, dtype=torch.bfloat16)

    out = norm(x)
    assert out.shape == x.shape
    assert out.dtype == torch.bfloat16
    assert not torch.isnan(out).any()
