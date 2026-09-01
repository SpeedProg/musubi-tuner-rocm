# ROCm Bug Workarounds Changelog

This document tracks all code changes related to fixing ROCm stability bugs in the `musubi_tuner` codebase. By correlating these versions with the output logs generated via `--log_version`, we can deterministically trace the effects of every fix.

## v1.0
- **Change**: Initial implementation of explicit `expand_as().contiguous()` in `WanRMSNorm` to bypass the 3D implicit broadcast memory corruption (which caused scaling explosions to `1.15e6`).
- **Effect**: Successfully stabilized `RMSNorm` outputs (`abs_max=44.75`), but revealed identical memory corruption bugs downstream in `rope_apply_cached`.

## v1.1
- **Change**: Added explicit `expand_as().contiguous()` to `rope_apply` and `rope_apply_cached` to fix implicit broadcast bugs.
- **Effect**: Caused non-deterministic `NaN`s in BOTH `RMSNorm` and `RoPE` due to a newly discovered race condition in ROCm 7.14's `contiguous()` memory allocator when handling zero-stride tensors.

## v1.2
- **Change**: 
  1. Rewrote `WanRMSNorm` to completely avoid 3D broadcasts by flattening tensors to 2D `[B*L, C]` before math operations.
  2. Modified `rope_apply` and `rope_apply_cached` to use `.repeat()` instead of `.expand_as().contiguous()`, which forces PyTorch to execute a robust memory tiling kernel instead of relying on broken contiguous strides.
- **Effect**: Fixes `contiguous()` race condition, but inadvertently re-introduced `NaN`s in `WanRMSNorm` by reverting the magnitude calculation back to `.mean(dim=-1)` (which triggers ROCm's accumulation reduction bug for large float32 squares).

## v1.3
- **Change**: 
  1. Restored `torch.linalg.vector_norm(x_2d, dim=-1)` in `WanRMSNorm` while retaining the 2D flattened layout.
  2. Added absolute random seeding (`torch.manual_seed(42)`, `numpy`, `random`) to `diagnose_trainer.py` to ensure diffusion noise and dataset augmentations are perfectly deterministic across runs.
- **Status**: Ready to be tested. Both the PyTorch reduction bug (fixed via `linalg.vector_norm`) and the 3D stride/contiguous memory bugs (fixed via 2D flattening and `.repeat()`) should be entirely bypassed.

## v1.4
- **Change**: Added `.contiguous()` to the outputs of all `torch.addcmul(...).to(org_dtype)` operations in `WanAttentionBlock._forward` (e.g. `sa_input`, `ffn_input`).
- **Effect**: Bypasses a MIOpen forward-backward GEMM memory corruption bug. When `requires_grad=True` is enabled, MIOpen miscalculates workspace offsets for `bfloat16` tensors with unusual strides (like those returned by `addcmul`). This caused `sa.q` to produce `NaN` and poison the CUDA context for all subsequent operations. Explicit contiguity fixes the alignment.

## v1.5
- **Change**: Added `.contiguous()` to the `flatten(2)` outputs of `flash_attention` before they are passed into the out projection `self.o(x)`.
- **Effect**: Fixes identical MIOpen alignment bugs where `flatten(2)` on `flash_attention` views produced non-contiguous strides, causing `sa.o` to output `NaN`.

## v1.6 (Current — NaN Resolution)
- **Change**: 
  1. Restored the native, mathematically robust PyTorch implementation of `WanRMSNorm` (uses `F.rms_norm` when available, falls back to `pow(2).mean(dim=-1)` in float32). This replaced the custom 2D-flattened / `vector_norm` workarounds from v1.2–v1.3.
  2. Added `.contiguous()` to the outputs of `self.q(x)`, `self.k(x)`, `self.v(x)` in `WanSelfAttention`.
- **Effect**: Final NaN resolution. The `.contiguous()` calls on q/k/v projections fix the same class of MIOpen stride-alignment bugs addressed in v1.4–v1.5 for `addcmul` and `flatten(2)` outputs. Combined with the cumulative fixes from v1.4–v1.5, all known NaN-producing code paths in the forward and backward passes are now patched. The native `F.rms_norm` kernel handles internal float32 accumulation and broadcasting correctly, making the custom workarounds from v1.0–v1.3 unnecessary.

## v1.7 (Current — OOM Resolution)
- **Change**: Removed `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` from the Docker runtime environment in the `Makefile` (replaced with `garbage_collection_threshold:0.8`).
- **Effect**: Fixes out-of-memory (OOM) errors during training. The `expandable_segments` allocator on ROCm caused excessive VRAM fragmentation / retention, leading to OOM crashes. This is a **separate issue from the NaN bugs** — it does not affect numerical correctness, only memory management. Note: the Dockerfiles still contain the old `expandable_segments:True` ENV directive, but it is overridden at runtime by the Makefile's `-e` flag.

## v1.8 (Complete Contiguity Alignment)
- **Change**: 
  1. Added `.contiguous()` to `q, k, v` linear projections in `WanCrossAttention.forward`.
  2. Added `.contiguous()` to sliced context tensors (`context[:, :257]`, `context[:, 257:]`) and `q, k, v, k_img, v_img` projections in `WanI2VCrossAttention.forward`.
  3. Added `.contiguous()` to modulation `torch.addcmul(...)` outputs in `Head.forward`.
- **Effect**: Comprehensive stride protection across all model architectures (T2V, I2V, and output Head), ensuring all inputs to MIOpen/hipBLASLt GEMM operations meet contiguous memory layout requirements on ROCm.
