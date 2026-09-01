"""Quantized activation checkpointing utilities.

Reduces activation memory at gradient checkpoint boundaries by quantizing
saved tensors to FP8 (E4M3 or E5M2) before stashing, then dequantizing on
backward recomputation. Approximately halves the memory of stashed activations
with negligible quality impact for frozen-base LoRA training.
"""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch.utils.checkpoint import checkpoint

import logging

logger = logging.getLogger(__name__)

# Supported FP8 dtype strings → torch dtype
_FP8_DTYPES: dict[str, torch.dtype] = {
    "e4m3": torch.float8_e4m3fn,
    "e5m2": torch.float8_e5m2,
}


def _get_fp8_dtype(dtype_str: str) -> torch.dtype:
    """Resolve dtype string to torch.dtype.

    Args:
        dtype_str: One of 'e4m3' or 'e5m2'.

    Returns:
        Corresponding torch FP8 dtype.

    Raises:
        ValueError: If dtype_str is not a supported format.
    """
    if dtype_str not in _FP8_DTYPES:
        raise ValueError(f"Unsupported FP8 dtype: {dtype_str!r}. Choose from {list(_FP8_DTYPES)}")
    return _FP8_DTYPES[dtype_str]


class QuantizeActivationFP8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor, fp8_dtype: torch.dtype):
        ctx.orig_dtype = tensor.dtype
        with torch.no_grad():
            amax = tensor.abs().float().max().clamp(min=1e-12)
            if fp8_dtype == torch.float8_e4m3fn:
                fp8_max = 448.0
            else:
                fp8_max = 57344.0
            
            scale = amax / fp8_max
            fp8_tensor = (tensor.float() / scale.clamp(min=1e-12)).to(fp8_dtype)
            scale_f32 = scale.to(torch.float32)
            
        ctx.save_for_backward(scale_f32)
        return fp8_tensor, scale_f32

    @staticmethod
    def backward(ctx, grad_fp8_tensor, grad_scale_f32):
        scale_f32, = ctx.saved_tensors
        grad_tensor = None
        if ctx.needs_input_grad[0]:
            grad_tensor = grad_fp8_tensor.float() / scale_f32
            grad_tensor = grad_tensor.to(ctx.orig_dtype)
        return grad_tensor, None


def quantize_activation(tensor: torch.Tensor, fp8_dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor quantization of a float tensor to FP8.

    Args:
        tensor: Input tensor in bf16/fp16/fp32.
        fp8_dtype: Target FP8 dtype (torch.float8_e4m3fn or torch.float8_e5m2).

    Returns:
        Tuple of (fp8_tensor, scale) where scale is a scalar float32 tensor.
        Reconstruct original with: fp8_tensor.to(orig_dtype) * scale
    """
    return QuantizeActivationFP8.apply(tensor, fp8_dtype)


def dequantize_activation(fp8_tensor: torch.Tensor, scale: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Reconstruct a float tensor from its FP8 quantized form.

    Args:
        fp8_tensor: FP8-quantized tensor.
        scale: Per-tensor scale factor returned by quantize_activation.
        target_dtype: Output dtype (should match the original tensor dtype).

    Returns:
        Dequantized tensor in target_dtype.
    """
    return fp8_tensor.to(torch.float32).mul_(scale).to(target_dtype)


def _is_quantizable(t: Any) -> bool:
    """Return True if t is a float tensor that can be quantized."""
    return isinstance(t, torch.Tensor) and t.is_floating_point() and t.dtype in (
        torch.float16, torch.bfloat16, torch.float32
    )


def create_fp8_checkpoint_wrapper(func: Callable, fp8_dtype_str: str) -> Callable:
    """Wrap a forward function so that torch.utils.checkpoint stashes its
    inputs in FP8 instead of full precision.

    The returned function:
    1. Quantizes all float tensor inputs to FP8 before entering the checkpoint.
    2. Dequantizes them back to original dtype before calling the original func.

    Because torch.utils.checkpoint saves the *inputs* to the wrapped function,
    the saved activations will be the smaller FP8 tensors + scales.

    Args:
        func: The original forward function (e.g. WanAttentionBlock._forward).
        fp8_dtype_str: 'e4m3' or 'e5m2'.

    Returns:
        A wrapped function with the same signature as func.
    """
    fp8_dtype = _get_fp8_dtype(fp8_dtype_str)

    def wrapper(*args: Any) -> Any:
        # Separate tensors from non-tensors and track original dtypes
        quantized_args: list[Any] = []
        scale_map: dict[int, tuple[torch.Tensor, torch.dtype]] = {}  # idx → (scale, orig_dtype)

        for i, arg in enumerate(args):
            if _is_quantizable(arg):
                orig_dtype = arg.dtype
                fp8_t, scale = quantize_activation(arg, fp8_dtype)
                quantized_args.append(fp8_t)
                scale_map[i] = (scale, orig_dtype)
            else:
                quantized_args.append(arg)

        # Inner function: dequantize inputs and run the original func.
        # This is what torch.utils.checkpoint will stash + rerun on backward.
        def inner(*q_args: Any) -> Any:
            restored = list(q_args)
            for idx, (scale, orig_dtype) in scale_map.items():
                restored[idx] = dequantize_activation(q_args[idx], scale, orig_dtype)
            return func(*restored)

        # Checkpoint saves q_args (fp8 tensors + scales as extra args).
        # Pass scales as extra positional args so checkpoint stashes them too.
        scales_list = [scale_map[i][0] for i in sorted(scale_map)]
        all_checkpoint_args = tuple(quantized_args) + tuple(scales_list)

        # Reconstruct inner to accept the flat (q_args..., scales...) signature
        n_main = len(quantized_args)

        def inner_flat(*all_args: Any) -> Any:
            q_args = all_args[:n_main]
            extra_scales = list(all_args[n_main:])
            restored = list(q_args)
            for k, idx in enumerate(sorted(scale_map)):
                _, orig_dtype = scale_map[idx]
                restored[idx] = dequantize_activation(q_args[idx], extra_scales[k], orig_dtype)
            return func(*restored)

        return checkpoint(inner_flat, *all_checkpoint_args, use_reentrant=False)

    return wrapper


def create_fp8_cpu_offloading_wrapper(func: Callable, device: torch.device, fp8_dtype_str: str) -> Callable:
    """Combine FP8 quantization with CPU offloading for maximum activation savings.

    Quantizes inputs to FP8, moves them to CPU for storage, then on backward
    recomputation moves them back to GPU and dequantizes before running func.
    Halves both CPU RAM and CPU↔GPU transfer bandwidth vs. standard cpu offloading.

    Args:
        func: The original forward function.
        device: GPU device to restore activations to during recomputation.
        fp8_dtype_str: 'e4m3' or 'e5m2'.

    Returns:
        A wrapped function compatible with torch.utils.checkpoint.
    """
    fp8_dtype = _get_fp8_dtype(fp8_dtype_str)

    def wrapper(*args: Any) -> Any:
        quantized_cpu: list[Any] = []
        scale_map: dict[int, tuple[torch.Tensor, torch.dtype]] = {}

        for i, arg in enumerate(args):
            if _is_quantizable(arg):
                orig_dtype = arg.dtype
                fp8_t, scale = quantize_activation(arg, fp8_dtype)
                # Move both to CPU for storage
                quantized_cpu.append(fp8_t.to("cpu", non_blocking=True))
                scale_map[i] = (scale.to("cpu", non_blocking=True), orig_dtype)
            else:
                # For non-float tensors, still move to CPU if they're tensors
                if isinstance(arg, torch.Tensor):
                    quantized_cpu.append(arg.to("cpu", non_blocking=True))
                else:
                    quantized_cpu.append(arg)

        scales_cpu = [scale_map[i][0] for i in sorted(scale_map)]
        n_main = len(quantized_cpu)

        def inner_flat(*all_args: Any) -> Any:
            q_args = all_args[:n_main]
            extra_scales = list(all_args[n_main:])
            restored = []
            for j, arg in enumerate(q_args):
                if j in scale_map:
                    _, orig_dtype = scale_map[j]
                    gpu_fp8 = arg.to(device, non_blocking=True)
                    gpu_scale = extra_scales[list(sorted(scale_map)).index(j)].to(device, non_blocking=True)
                    restored.append(dequantize_activation(gpu_fp8, gpu_scale, orig_dtype))
                elif isinstance(arg, torch.Tensor):
                    restored.append(arg.to(device, non_blocking=True))
                else:
                    restored.append(arg)
            return func(*restored)

        return checkpoint(inner_flat, *tuple(quantized_cpu), *tuple(scales_cpu), use_reentrant=False)

    return wrapper

import contextlib

@contextlib.contextmanager
def fp8_cpu_offload_saved_tensors(fp8_dtype_str="e4m3", device=None):
    fp8_dtype = _get_fp8_dtype(fp8_dtype_str)
    
    def pack_hook(tensor):
        if tensor.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            return tensor.cpu()
            
        with torch.no_grad():
            amax = tensor.abs().float().max().clamp(min=1e-12)
            fp8_max = 448.0 if fp8_dtype == torch.float8_e4m3fn else 57344.0
            scale = amax / fp8_max
            fp8_tensor = (tensor.float() / scale.clamp(min=1e-12)).to(fp8_dtype)
            
            # Offload to CPU Pinned memory
            fp8_cpu = torch.empty_like(fp8_tensor, device='cpu', pin_memory=True)
            fp8_cpu.copy_(fp8_tensor, non_blocking=True)
            scale_cpu = scale.cpu()
            
        return (fp8_cpu, scale_cpu, tensor.dtype)
        
    def unpack_hook(packed):
        if not isinstance(packed, tuple) or len(packed) != 3:
            return packed.to(device, non_blocking=True) if hasattr(packed, "to") else packed
            
        fp8_cpu, scale_cpu, orig_t_dtype = packed
        
        with torch.no_grad():
            fp8_gpu = fp8_cpu.to(device, non_blocking=True)
            scale_gpu = scale_cpu.to(device, non_blocking=True)
            dequantized = (fp8_gpu.float() * scale_gpu).to(orig_t_dtype)
            
        return dequantized
        
    with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
        yield
