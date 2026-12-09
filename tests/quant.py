import enum
from typing import Tuple

import torch


# ---------------------------------------------------------------------------
# Byte layouts of the FP8 KV cache formats.
#
# This module is the host-side mirror of the kernel contract; keep it in sync with
# csrc/gfx93/decode/sparse_fp8/kv_format_rope_fp8.h.
# ---------------------------------------------------------------------------
ROPE_FP8_NOPE_BYTES = 512
ROPE_FP8_NOPE_SCALE_OFF = 512
ROPE_FP8_NOPE_SCALES = 4
ROPE_FP8_NOPE_SCALE_TILE = 128
ROPE_FP8_ROPE_DIM = 64
ROPE_FP8_ROPE_BYTES = 64
ROPE_FP8_ROPE_OFF = 528
ROPE_FP8_ROPE_SCALE_OFF = 592
ROPE_FP8_ROPE_SCALES = 1
ROPE_FP8_ROPE_SCALE_BYTES = 4
ROPE_FP8_USED_BYTES = ROPE_FP8_ROPE_SCALE_OFF + ROPE_FP8_ROPE_SCALES * ROPE_FP8_ROPE_SCALE_BYTES  # 596
ROPE_FP8_PADDING_BYTES = 12
ROPE_FP8_BYTES_PER_TOKEN = ROPE_FP8_USED_BYTES + ROPE_FP8_PADDING_BYTES  # 608


def _check_rope_fp8_layout() -> None:
    """Mirror the static_asserts in kv_format_rope_fp8.h (fail early on drift)."""
    assert ROPE_FP8_NOPE_BYTES == ROPE_FP8_NOPE_SCALE_OFF
    assert ROPE_FP8_ROPE_SCALE_OFF == ROPE_FP8_ROPE_OFF + ROPE_FP8_ROPE_BYTES
    assert ROPE_FP8_ROPE_OFF % 16 == 0
    assert ROPE_FP8_ROPE_SCALE_OFF % 4 == 0
    assert ROPE_FP8_ROPE_SCALES == 1 and ROPE_FP8_ROPE_SCALE_BYTES == 4
    assert ROPE_FP8_ROPE_BYTES == ROPE_FP8_ROPE_DIM
    assert ROPE_FP8_USED_BYTES == ROPE_FP8_ROPE_SCALE_OFF + ROPE_FP8_ROPE_SCALES * ROPE_FP8_ROPE_SCALE_BYTES
    assert ROPE_FP8_USED_BYTES + ROPE_FP8_PADDING_BYTES == ROPE_FP8_BYTES_PER_TOKEN
    assert ROPE_FP8_BYTES_PER_TOKEN % 16 == 0
    # This 576-dim format uses 596 B; the 16 B aligned row is 608 B. (The often-quoted
    # 528 B lower bound only applies to a d_qk=512 layout: 512 e4m3 + 4 x fp32 scale,
    # no RoPE. This repo always carries the extra 64 RoPE dims on top of that.)
    assert ROPE_FP8_USED_BYTES == 596 and ROPE_FP8_BYTES_PER_TOKEN == 608


_check_rope_fp8_layout()


# ModelType::MODEL1_ROPE_FP8 (512-dim MODEL1 family, the "528 B/token" format): the
# new part is only the plain fp32 RoPE scale.
MODEL1_ROPE_FP8_NOPE_BYTES = 448
MODEL1_ROPE_FP8_NO_PE_SCALES = 7
MODEL1_ROPE_FP8_NO_PE_SCALE_TILE = 64
MODEL1_ROPE_FP8_ROPE_DIM = 64
MODEL1_ROPE_FP8_ROPE_BYTES = 64
MODEL1_ROPE_FP8_ROPE_OFF = 448
MODEL1_ROPE_FP8_DATA_BYTES = MODEL1_ROPE_FP8_ROPE_OFF + MODEL1_ROPE_FP8_ROPE_BYTES  # 512
MODEL1_ROPE_FP8_SCALE_ROW_BYTES = 16
MODEL1_ROPE_FP8_ROPE_SCALE_OFF = 8          # within the scale row, 4-byte aligned
MODEL1_ROPE_FP8_ROPE_SCALE_BYTES = 4
MODEL1_ROPE_FP8_BYTES_PER_TOKEN = (
    MODEL1_ROPE_FP8_DATA_BYTES + MODEL1_ROPE_FP8_SCALE_ROW_BYTES)  # 528


def _check_model1_rope_fp8_layout() -> None:
    """Mirror the static_asserts of model1_rope_fp8 in kv_format_rope_fp8.h."""
    assert MODEL1_ROPE_FP8_ROPE_OFF % 16 == 0
    assert MODEL1_ROPE_FP8_DATA_BYTES == (
        MODEL1_ROPE_FP8_NOPE_BYTES + MODEL1_ROPE_FP8_ROPE_BYTES)
    assert MODEL1_ROPE_FP8_NO_PE_SCALES * MODEL1_ROPE_FP8_NO_PE_SCALE_TILE == (
        MODEL1_ROPE_FP8_NOPE_BYTES)
    assert MODEL1_ROPE_FP8_ROPE_SCALE_OFF % 4 == 0
    assert MODEL1_ROPE_FP8_ROPE_SCALE_OFF + MODEL1_ROPE_FP8_ROPE_SCALE_BYTES <= (
        MODEL1_ROPE_FP8_SCALE_ROW_BYTES)
    # The 7 e8m0 NoPE scales must not overlap the fp32 RoPE scale in the 16 B scale row.
    assert MODEL1_ROPE_FP8_NO_PE_SCALES <= MODEL1_ROPE_FP8_ROPE_SCALE_OFF
    assert MODEL1_ROPE_FP8_BYTES_PER_TOKEN == 528
    assert MODEL1_ROPE_FP8_BYTES_PER_TOKEN % 16 == 0
    # Four row widths must stay distinct so the host can identify the format by shape.
    assert len({MODEL1_ROPE_FP8_BYTES_PER_TOKEN, ROPE_FP8_BYTES_PER_TOKEN, 656, 584}) == 4


_check_model1_rope_fp8_layout()


# ModelType::MODEL1_ROPE_E8M0 (512-dim, the "520 B/token" V4.1-route variant): 
#   data  region: [0, 448) NoPE e4m3 | [448, 512) RoPE e4m3                (512 B)
#   scale region: [0, 7) 7 x e8m0 NoPE scale (MODEL1's existing scheme)
#                 [7] 1 x e8m0 RoPE scale (covers all 64 RoPE dims)       (8 B)
#   bytes/token = 512 + 8 = 520
# The RoPE scale is quantized with _cast_scale_inv_to_ue8m0 (power of two, floor 1e-4),
# so it is coarser than the fp32 variant but 8 B/token cheaper. The e8m0 NoPE scales are
# MODEL1's pre-existing behaviour; only the new RoPE byte uses e8m0 here.
MODEL1_ROPE_E8M0_NOPE_BYTES = 448
MODEL1_ROPE_E8M0_NO_PE_SCALES = 7
MODEL1_ROPE_E8M0_NO_PE_SCALE_TILE = 64
MODEL1_ROPE_E8M0_ROPE_DIM = 64
MODEL1_ROPE_E8M0_ROPE_BYTES = 64
MODEL1_ROPE_E8M0_ROPE_OFF = 448
MODEL1_ROPE_E8M0_DATA_BYTES = MODEL1_ROPE_E8M0_ROPE_OFF + MODEL1_ROPE_E8M0_ROPE_BYTES  # 512
MODEL1_ROPE_E8M0_SCALE_ROW_BYTES = 8
MODEL1_ROPE_E8M0_ROPE_SCALE_OFF = 7          # the byte right after the 7 NoPE scales
MODEL1_ROPE_E8M0_ROPE_SCALE_BYTES = 1        # e8m0
MODEL1_ROPE_E8M0_BYTES_PER_TOKEN = (
    MODEL1_ROPE_E8M0_DATA_BYTES + MODEL1_ROPE_E8M0_SCALE_ROW_BYTES)  # 520


def _check_model1_rope_e8m0_layout() -> None:
    """Mirror the static_asserts of model1_rope_e8m0 in kv_format_rope_fp8.h."""
    assert MODEL1_ROPE_E8M0_ROPE_OFF % 16 == 0
    assert MODEL1_ROPE_E8M0_DATA_BYTES == (
        MODEL1_ROPE_E8M0_NOPE_BYTES + MODEL1_ROPE_E8M0_ROPE_BYTES)
    assert MODEL1_ROPE_E8M0_NO_PE_SCALES * MODEL1_ROPE_E8M0_NO_PE_SCALE_TILE == (
        MODEL1_ROPE_E8M0_NOPE_BYTES)
    # The RoPE e8m0 byte is exactly the byte after the 7 NoPE e8m0 scales; no padding.
    assert MODEL1_ROPE_E8M0_ROPE_SCALE_OFF == MODEL1_ROPE_E8M0_NO_PE_SCALES
    assert MODEL1_ROPE_E8M0_ROPE_SCALE_OFF + MODEL1_ROPE_E8M0_ROPE_SCALE_BYTES == (
        MODEL1_ROPE_E8M0_SCALE_ROW_BYTES)
    assert MODEL1_ROPE_E8M0_BYTES_PER_TOKEN == 520
    assert MODEL1_ROPE_E8M0_BYTES_PER_TOKEN % 8 == 0
    # All row widths must stay distinct: 656 / 608 / 584 / 528 / 520.
    assert len({MODEL1_ROPE_E8M0_BYTES_PER_TOKEN, MODEL1_ROPE_FP8_BYTES_PER_TOKEN,
                ROPE_FP8_BYTES_PER_TOKEN, 656, 584}) == 5


_check_model1_rope_e8m0_layout()


def _cast_scale_inv_to_ue8m0(scales_inv: torch.Tensor, out_dtype = torch.float32) -> torch.Tensor:
    # NoPE (V32 / MODEL1 / the two 512-dim variants) keeps the historical power-of-two
    # fp32 scale. The RoPE scale of MODEL1_ROPE_E8M0 also uses this (then encoded to an
    # e8m0 byte); the RoPE scale of V32_ROPE_FP8 MODEL1_ROPE_FP8 is a plain fp32 and
    # must NOT go through this.
    return torch.pow(2, torch.clamp_min(scales_inv, 1e-4).log2().ceil()).to(out_dtype)


def _dequant_product_to_bf16(values: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    Emulate how the decode kernel turns a quantized value back into bf16.

    `dequant_fp8_to_bf16()` in csrc/gfx93/decode/sparse_fp8/splitkv_mla.cuh multiplies in
    fp32 and then converts with
    `cutlass::NumericConverter<Element, float, cutlass::FloatRoundStyle::round_toward_zero>`,
    i.e. it **truncates toward zero** instead of rounding to nearest. A bf16 is the top 16
    bits of the fp32, so clearing the low 16 mantissa bits before the (then exact) bf16 cast
    reproduces that rounding bit for bit. A plain `.to(torch.bfloat16)` would apply
    round-to-nearest and make the reference disagree with the kernel by up to one bf16 ulp on
    every dequantized element -- that showed up as a ~100x larger `lse` error in
    docs/rope_fp8/02-verify.md section 9.4.
    """
    prod = (values.float() * scale.float()).contiguous()
    return (prod.view(torch.int32) & ~0xFFFF).view(torch.float32).to(torch.bfloat16)


class FP8KVCacheLayout(enum.Enum):
    V32_FP8Sparse = 1
    MODEL1_FP8Sparse = 2
    # ModelType::V32_ROPE_FP8: the 64 RoPE dims are e4m3 with one fp32 scale covering
    # the whole segment (608 B / token, see the ROPE_FP8_* constants above).
    V32_ROPE_FP8 = 3
    # ModelType::MODEL1_ROPE_FP8: MODEL1's block-major 512-dim layout with the RoPE
    # segment as e4m3 + one fp32 scale (528 B / token, see MODEL1_ROPE_FP8_* above).
    MODEL1_ROPE_FP8 = 4
    # ModelType::MODEL1_ROPE_E8M0: same data region as MODEL1_ROPE_FP8, but the RoPE
    # scale is an e8m0 byte like MODEL1's NoPE scales (520 B / token, V4.1 route).
    MODEL1_ROPE_E8M0 = 5

    def get_meta(self) -> Tuple[int, int, int, int, int]:
        # Return: (d, d_nope, d_rope, tile_size, num_tiles)
        # For V32_ROPE_FP8, (tile_size, num_tiles) describe the NoPE part only; the
        # RoPE part is one 64-dim segment with a single fp32 scale (ROPE_FP8_ROPE_SCALES).
        # For the 512-dim variants the same applies, with MODEL1's per-64-dim e8m0 NoPE
        # tiles; the RoPE scale is fp32 (MODEL1_ROPE_FP8) or e8m0 (MODEL1_ROPE_E8M0).
        return {
            FP8KVCacheLayout.V32_FP8Sparse: (576, 512, 64, 128, 4),
            FP8KVCacheLayout.MODEL1_FP8Sparse: (512, 448, 64, 64, 7),
            FP8KVCacheLayout.V32_ROPE_FP8: (576, 512, 64, 128, 4),
            FP8KVCacheLayout.MODEL1_ROPE_FP8: (512, 448, 64, 64, 7),
            FP8KVCacheLayout.MODEL1_ROPE_E8M0: (512, 448, 64, 64, 7),
        }[self]

    def get_bytes_per_token(self) -> int:
        """
        Size of one FP8 KV cache token row in bytes (the K input is bf16, so the RoPE
        part of V32/MODEL1 takes 2 bytes per dim).
        """
        return {
            FP8KVCacheLayout.V32_FP8Sparse: 656,     # 512 + 4*4 + 64*2
            FP8KVCacheLayout.MODEL1_FP8Sparse: 584,  # 448 + 64*2 + 7 + 1
            FP8KVCacheLayout.V32_ROPE_FP8: ROPE_FP8_BYTES_PER_TOKEN,
            FP8KVCacheLayout.MODEL1_ROPE_FP8: MODEL1_ROPE_FP8_BYTES_PER_TOKEN,
            FP8KVCacheLayout.MODEL1_ROPE_E8M0: MODEL1_ROPE_E8M0_BYTES_PER_TOKEN,
        }[self]

    @property
    def rope_quantized(self) -> bool:
        """Whether the 64 RoPE dims are stored as e4m3 (all three RoPE-FP8 layouts)."""
        return self in (FP8KVCacheLayout.V32_ROPE_FP8,
                        FP8KVCacheLayout.MODEL1_ROPE_FP8,
                        FP8KVCacheLayout.MODEL1_ROPE_E8M0)

def quantize_k_cache(
    input_k_cache: torch.Tensor,    # (num_blocks, block_size, h_k, d)
    kvcache_layout: FP8KVCacheLayout,
) -> torch.Tensor:
    """
    Quantize the k-cache
    For more detail about the layout of K/V, please refer to comments in stage3_interface.py
    """
    d, d_nope, d_rope, tile_size, num_tiles = kvcache_layout.get_meta()
    assert input_k_cache.shape[-1] == d
    num_blocks, block_size, h_k, _ = input_k_cache.shape
    assert h_k == 1
    input_k_cache = input_k_cache.squeeze(2)    # [num_blocks, block_size, d]
    input_elem_size = input_k_cache.element_size()

    if kvcache_layout == FP8KVCacheLayout.V32_FP8Sparse:
        bytes_per_token = d_nope + num_tiles*4 + input_elem_size*d_rope
        result = torch.empty((num_blocks, block_size+1, bytes_per_token), dtype=torch.float8_e4m3fn, device=input_k_cache.device)[:, :block_size, :]
        result_k_nope_part = result[..., :d_nope]
        result_k_scale_factor = result[..., d_nope: d_nope + num_tiles*4].view(torch.float32)
        result_k_rope_part = result[..., d_nope + num_tiles*4:].view(input_k_cache.dtype)
        result_k_rope_part[:] = input_k_cache[..., d_nope:]

        for tile_idx in range(0, num_tiles):
            cur_scale_factors_inv = torch.abs(input_k_cache[..., tile_idx*tile_size:(tile_idx+1)*tile_size]).max(dim=-1).values.float() / 448.0 # [num_blocks, block_size]
            cur_scale_factors_inv = _cast_scale_inv_to_ue8m0(cur_scale_factors_inv)
            result_k_scale_factor[:, :, tile_idx] = cur_scale_factors_inv

            cur_scale_factors_inv.unsqueeze_(-1)    # [num_blocks, block_size, 1]
            cur_quantized_nope = (input_k_cache[..., tile_idx*tile_size:(tile_idx+1)*tile_size].float() / cur_scale_factors_inv.float()).to(torch.float8_e4m3fn)
            result_k_nope_part[..., tile_idx*tile_size:(tile_idx+1)*tile_size] = cur_quantized_nope
        
        result = result.view(num_blocks, block_size, 1, -1)
        return result
    
    elif kvcache_layout == FP8KVCacheLayout.MODEL1_FP8Sparse:
        bytes_per_token = d_nope + 2*d_rope + num_tiles + 1
        size_per_block_padded = (block_size*bytes_per_token + 576-1) // 576 * 576
        result = torch.empty((num_blocks, size_per_block_padded), dtype=torch.float8_e4m3fn, device=input_k_cache.device)[:, :block_size*bytes_per_token]
        result_k_nope_rope_part = result[:, :block_size*(d_nope+2*d_rope)].view(num_blocks, block_size, d_nope + 2*d_rope)
        result_k_nope = result_k_nope_rope_part[:, :, :d_nope]  # [num_blocks, block_size, d_nope]
        result_k_rope = result_k_nope_rope_part[:, :, d_nope:].view(input_k_cache.dtype)  # [num_blocks, block_size, d_rope]
        result_k_scale_factor = result[:, block_size*(d_nope+2*d_rope):].view(num_blocks, block_size, 8)[:, :, :7].view(torch.float8_e8m0fnu)   # [num_blocks, block_size, num_tiles]

        result_k_rope[:] = input_k_cache[..., d_nope:]
        for tile_idx in range(0, num_tiles):
            cur_scale_factors_inv = torch.abs(input_k_cache[..., tile_idx*tile_size:(tile_idx+1)*tile_size]).max(dim=-1).values.float() / 448.0 # [num_blocks, block_size]
            cur_scale_factors_inv = _cast_scale_inv_to_ue8m0(cur_scale_factors_inv)
            result_k_scale_factor[:, :, tile_idx] = cur_scale_factors_inv.to(torch.float8_e8m0fnu)

            cur_scale_factors_inv = cur_scale_factors_inv.view(num_blocks, block_size, 1)
            cur_quantized_nope = (input_k_cache[..., tile_idx*tile_size:(tile_idx+1)*tile_size].float() / cur_scale_factors_inv.float()).to(torch.float8_e4m3fn)
            result_k_nope[:, :, tile_idx*tile_size:(tile_idx+1)*tile_size] = cur_quantized_nope
        
        result = result.view(num_blocks, block_size, 1, -1)
        return result

    elif kvcache_layout == FP8KVCacheLayout.MODEL1_ROPE_FP8:
        # ModelType::MODEL1_ROPE_FP8 (see the MODEL1_ROPE_FP8_* constants above): the
        # MODEL1 block-major layout (whole page data first, then whole page scale rows)
        # with the bf16 RoPE replaced by e4m3 + ONE fp32 scale. NoPE keeps MODEL1's
        # existing quantization (7 x e8m0, one per 64 dims) -- that e8m0 use is NOT new.
        bytes_per_token = MODEL1_ROPE_FP8_BYTES_PER_TOKEN
        size_per_block_padded = (block_size*bytes_per_token + 576-1) // 576 * 576
        result_bytes = torch.zeros(
            (num_blocks, size_per_block_padded), dtype=torch.uint8, device=input_k_cache.device
        )[:, :block_size*bytes_per_token]
        result = result_bytes.view(torch.float8_e4m3fn)
        result_k_data = result[:, :block_size*MODEL1_ROPE_FP8_DATA_BYTES].view(
            num_blocks, block_size, MODEL1_ROPE_FP8_DATA_BYTES)
        result_k_scale_row = result_bytes[:, block_size*MODEL1_ROPE_FP8_DATA_BYTES:].view(
            num_blocks, block_size, MODEL1_ROPE_FP8_SCALE_ROW_BYTES)
        result_k_nope = result_k_data[:, :, :MODEL1_ROPE_FP8_NOPE_BYTES]
        result_k_rope = result_k_data[:, :, MODEL1_ROPE_FP8_ROPE_OFF:]
        result_k_nope_scale = result_k_scale_row[
            :, :, :MODEL1_ROPE_FP8_NO_PE_SCALES
        ].view(torch.float8_e8m0fnu)
        result_k_rope_scale = result_k_scale_row[
            :, :, MODEL1_ROPE_FP8_ROPE_SCALE_OFF:
            MODEL1_ROPE_FP8_ROPE_SCALE_OFF + MODEL1_ROPE_FP8_ROPE_SCALE_BYTES
        ].view(torch.float32)

        # NoPE: identical per-64-dim e8m0 quantization to the existing MODEL1 branch.
        for tile_idx in range(0, num_tiles):
            cur_scale_factors_inv = torch.abs(input_k_cache[..., tile_idx*tile_size:(tile_idx+1)*tile_size]).max(dim=-1).values.float() / 448.0 # [num_blocks, block_size]
            cur_scale_factors_inv = _cast_scale_inv_to_ue8m0(cur_scale_factors_inv)
            result_k_nope_scale[:, :, tile_idx] = cur_scale_factors_inv.to(torch.float8_e8m0fnu)

            cur_scale_factors_inv = cur_scale_factors_inv.view(num_blocks, block_size, 1)
            cur_quantized_nope = (input_k_cache[..., tile_idx*tile_size:(tile_idx+1)*tile_size].float() / cur_scale_factors_inv.float()).to(torch.float8_e4m3fn)
            result_k_nope[:, :, tile_idx*tile_size:(tile_idx+1)*tile_size] = cur_quantized_nope

        # RoPE: one plain fp32 scale for all 64 dims (same math as V32_ROPE_FP8).
        cur_rope = input_k_cache[..., d_nope:]
        cur_rope_scale = torch.abs(cur_rope).max(dim=-1).values.float() / 448.0
        result_k_rope_scale[:, :, 0] = cur_rope_scale
        # All-zero token: scale == 0, keep the quantized bytes 0 (0 * 0 == 0, no NaN).
        cur_rope_divisor = torch.where(cur_rope_scale > 0, cur_rope_scale, torch.ones_like(cur_rope_scale))
        result_k_rope[:] = (cur_rope.float() / cur_rope_divisor.unsqueeze(-1)).to(torch.float8_e4m3fn)

        result = result.view(num_blocks, block_size, 1, -1)
        return result

    elif kvcache_layout == FP8KVCacheLayout.MODEL1_ROPE_E8M0:
        # ModelType::MODEL1_ROPE_E8M0 (see the MODEL1_ROPE_E8M0_* constants above): the
        # same block-major data region as MODEL1_ROPE_FP8, but the scale row is 8 B and
        # the RoPE scale uses MODEL1's e8m0 encoding (power-of-two, 1 byte) instead of a
        # 4-byte fp32. NoPE is MODEL1's existing 7 x e8m0 per-64-dim scheme.
        bytes_per_token = MODEL1_ROPE_E8M0_BYTES_PER_TOKEN
        size_per_block_padded = (block_size*bytes_per_token + 576-1) // 576 * 576
        result_bytes = torch.zeros(
            (num_blocks, size_per_block_padded), dtype=torch.uint8, device=input_k_cache.device
        )[:, :block_size*bytes_per_token]
        result = result_bytes.view(torch.float8_e4m3fn)
        result_k_data = result[:, :block_size*MODEL1_ROPE_E8M0_DATA_BYTES].view(
            num_blocks, block_size, MODEL1_ROPE_E8M0_DATA_BYTES)
        result_k_scale_row = result_bytes[:, block_size*MODEL1_ROPE_E8M0_DATA_BYTES:].view(
            num_blocks, block_size, MODEL1_ROPE_E8M0_SCALE_ROW_BYTES).view(torch.float8_e8m0fnu)
        result_k_nope = result_k_data[:, :, :MODEL1_ROPE_E8M0_NOPE_BYTES]
        result_k_rope = result_k_data[:, :, MODEL1_ROPE_E8M0_ROPE_OFF:]
        result_k_nope_scale = result_k_scale_row[:, :, :MODEL1_ROPE_E8M0_NO_PE_SCALES]
        result_k_rope_scale = result_k_scale_row[:, :, MODEL1_ROPE_E8M0_ROPE_SCALE_OFF]

        # NoPE: identical per-64-dim e8m0 quantization to the existing MODEL1 branch.
        for tile_idx in range(0, num_tiles):
            cur_scale_factors_inv = torch.abs(input_k_cache[..., tile_idx*tile_size:(tile_idx+1)*tile_size]).max(dim=-1).values.float() / 448.0 # [num_blocks, block_size]
            cur_scale_factors_inv = _cast_scale_inv_to_ue8m0(cur_scale_factors_inv)
            result_k_nope_scale[:, :, tile_idx] = cur_scale_factors_inv.to(torch.float8_e8m0fnu)

            cur_scale_factors_inv = cur_scale_factors_inv.view(num_blocks, block_size, 1)
            cur_quantized_nope = (input_k_cache[..., tile_idx*tile_size:(tile_idx+1)*tile_size].float() / cur_scale_factors_inv.float()).to(torch.float8_e4m3fn)
            result_k_nope[:, :, tile_idx*tile_size:(tile_idx+1)*tile_size] = cur_quantized_nope

        # RoPE: ONE e8m0 scale for all 64 dims, same encoding as the NoPE scales. It is a
        # power of two, so its per-element error still fits the e4m3 3-bit-mantissa bound.
        cur_rope = input_k_cache[..., d_nope:]
        cur_rope_scale = _cast_scale_inv_to_ue8m0(
            torch.abs(cur_rope).max(dim=-1).values.float() / 448.0)  # >= 2 ** -13, always > 0
        result_k_rope_scale[:] = cur_rope_scale.to(torch.float8_e8m0fnu)
        result_k_rope[:] = (cur_rope.float() / cur_rope_scale.unsqueeze(-1).float()).to(torch.float8_e4m3fn)

        result = result.view(num_blocks, block_size, 1, -1)
        return result

    elif kvcache_layout == FP8KVCacheLayout.V32_ROPE_FP8:
        # ModelType::V32_ROPE_FP8 (see the ROPE_FP8_* constants above): NoPE data and
        # its per-128 fp32 scales are produced with exactly the same math as the V32
        # branch, so [0, ROPE_FP8_ROPE_OFF) is byte-identical to V32; the 64 RoPE dims
        # become e4m3 with ONE fp32 scale covering the whole segment (channel/block-wise).
        # The row is zero-filled up-front, which also writes the [596, 608) padding.
        result_bytes = torch.zeros(
            (num_blocks, block_size, ROPE_FP8_BYTES_PER_TOKEN),
            dtype=torch.uint8,
            device=input_k_cache.device,
        )
        result = result_bytes.view(torch.float8_e4m3fn)
        result_k_nope_part = result[..., :ROPE_FP8_NOPE_BYTES]
        result_k_scale_factor = result_bytes[
            ..., ROPE_FP8_NOPE_SCALE_OFF:ROPE_FP8_NOPE_SCALE_OFF + ROPE_FP8_NOPE_SCALES * 4
        ].view(torch.float32)
        result_k_rope_part = result[..., ROPE_FP8_ROPE_OFF:ROPE_FP8_ROPE_OFF + ROPE_FP8_ROPE_BYTES]
        result_k_rope_scale_factor = result_bytes[
            ..., ROPE_FP8_ROPE_SCALE_OFF:ROPE_FP8_ROPE_SCALE_OFF
            + ROPE_FP8_ROPE_SCALES * ROPE_FP8_ROPE_SCALE_BYTES
        ].view(torch.float32)

        for tile_idx in range(0, num_tiles):
            cur_scale_factors_inv = torch.abs(input_k_cache[..., tile_idx*tile_size:(tile_idx+1)*tile_size]).max(dim=-1).values.float() / 448.0 # [num_blocks, block_size]
            cur_scale_factors_inv = _cast_scale_inv_to_ue8m0(cur_scale_factors_inv)
            result_k_scale_factor[..., tile_idx] = cur_scale_factors_inv

            cur_quantized_nope = (input_k_cache[..., tile_idx*tile_size:(tile_idx+1)*tile_size].float() / cur_scale_factors_inv.unsqueeze(-1).float()).to(torch.float8_e4m3fn)
            result_k_nope_part[..., tile_idx*tile_size:(tile_idx+1)*tile_size] = cur_quantized_nope

        # RoPE: one plain fp32 scale for all 64 dims (NOT a power of two, NOT ue8m0).
        cur_rope = input_k_cache[..., d_nope:]    # [num_blocks, block_size, ROPE_FP8_ROPE_DIM]
        cur_rope_scale = torch.abs(cur_rope).max(dim=-1).values.float() / 448.0  # [num_blocks, block_size]
        result_k_rope_scale_factor[..., 0] = cur_rope_scale
        # An all-zero token has scale == 0; dividing by it would give NaN and the kernel's
        # `q * scale` would then be NaN. Quantize such a token as 0 instead (0 * 0 == 0).
        cur_rope_divisor = torch.where(cur_rope_scale > 0, cur_rope_scale, torch.ones_like(cur_rope_scale))
        cur_quantized_rope = (cur_rope.float() / cur_rope_divisor.unsqueeze(-1)).to(torch.float8_e4m3fn)
        result_k_rope_part[:] = cur_quantized_rope

        result = result.view(num_blocks, block_size, 1, -1)
        return result

    else:
        raise NotImplementedError(f"Unsupported kvcache_layout: {kvcache_layout}")
    

def dequantize_k_cache(
    quant_k_cache: torch.Tensor,    # (num_blocks, block_size, 1, bytes_per_token)
    kvcache_layout: FP8KVCacheLayout,
) -> torch.Tensor:
    """
    De-quantize the k-cache
    """
    d, d_nope, d_rope, tile_size, num_tiles = kvcache_layout.get_meta()
    num_blocks, block_size, h_k, _ = quant_k_cache.shape
    assert h_k == 1
    result = torch.empty((num_blocks, block_size, d), dtype=torch.bfloat16, device=quant_k_cache.device)

    if kvcache_layout == FP8KVCacheLayout.V32_FP8Sparse:
        quant_k_cache = quant_k_cache.view(num_blocks, block_size, -1)

        input_nope = quant_k_cache[..., :d_nope]
        input_scale = quant_k_cache[..., d_nope:d_nope + num_tiles*4].view(torch.float32)
        input_rope = quant_k_cache[..., d_nope + num_tiles*4:].view(torch.bfloat16)
        result[..., d_nope:] = input_rope

        for tile_idx in range(0, num_tiles):
            cur_nope = input_nope[..., tile_idx*tile_size:(tile_idx+1)*tile_size].to(torch.float32)
            cur_scales = input_scale[..., tile_idx].unsqueeze(-1)
            result[..., tile_idx*tile_size:(tile_idx+1)*tile_size] = cur_nope * cur_scales

    elif kvcache_layout == FP8KVCacheLayout.MODEL1_FP8Sparse:
        quant_k_cache = quant_k_cache.view(num_blocks, -1)  # [num_blocks, ...]  
        input_nope_rope = quant_k_cache[:, :block_size*(d_nope+2*d_rope)].view(num_blocks, block_size, d_nope + 2*d_rope)
        input_nope = input_nope_rope[:, :, :d_nope]
        input_rope = input_nope_rope[:, :, d_nope:].view(torch.bfloat16)
        input_scale = quant_k_cache[:, block_size*(d_nope+2*d_rope):].view(num_blocks, block_size, 8)[:, :, :7].view(torch.float8_e8m0fnu)   # [num_blocks, block_size, num_tiles]

        result[..., d_nope:] = input_rope
        for tile_idx in range(0, num_tiles):
            cur_nope = input_nope[..., tile_idx*tile_size:(tile_idx+1)*tile_size].to(torch.bfloat16)
            cur_scales = input_scale[:, :, tile_idx].to(torch.bfloat16).unsqueeze(-1)
            result[..., tile_idx*tile_size: (tile_idx+1)*tile_size] = cur_nope * cur_scales

    elif kvcache_layout == FP8KVCacheLayout.MODEL1_ROPE_FP8:
        # Mirror of the block-major quantize branch above: within each block, all token
        # data comes first, then all 16 B token scale rows.
        quant_k_cache = quant_k_cache.view(num_blocks, -1)  # [num_blocks, ...]
        input_data = quant_k_cache[:, :block_size*MODEL1_ROPE_FP8_DATA_BYTES].view(
            num_blocks, block_size, MODEL1_ROPE_FP8_DATA_BYTES)
        input_scale_row = quant_k_cache[:, block_size*MODEL1_ROPE_FP8_DATA_BYTES:].view(
            num_blocks, block_size, MODEL1_ROPE_FP8_SCALE_ROW_BYTES)
        input_nope = input_data[:, :, :MODEL1_ROPE_FP8_NOPE_BYTES]
        input_rope = input_data[:, :, MODEL1_ROPE_FP8_ROPE_OFF:]
        input_nope_scale = input_scale_row[
            :, :, :MODEL1_ROPE_FP8_NO_PE_SCALES
        ].view(torch.float8_e8m0fnu)   # [num_blocks, block_size, num_tiles]
        input_rope_scale = input_scale_row[
            :, :, MODEL1_ROPE_FP8_ROPE_SCALE_OFF:
            MODEL1_ROPE_FP8_ROPE_SCALE_OFF + MODEL1_ROPE_FP8_ROPE_SCALE_BYTES
        ].view(torch.float32)          # [num_blocks, block_size, 1]

        for tile_idx in range(0, num_tiles):
            cur_nope = input_nope[:, :, tile_idx*tile_size:(tile_idx+1)*tile_size].to(torch.bfloat16)
            cur_scales = input_nope_scale[:, :, tile_idx].to(torch.bfloat16).unsqueeze(-1)
            result[:, :, tile_idx*tile_size: (tile_idx+1)*tile_size] = cur_nope * cur_scales

        # RoPE dequantization: multiply by the per-token fp32 scale, then round the way the
        # kernel does (toward zero to bf16, see _dequant_product_to_bf16).
        result[:, :, d_nope:] = _dequant_product_to_bf16(input_rope, input_rope_scale)

    elif kvcache_layout == FP8KVCacheLayout.MODEL1_ROPE_E8M0:
        # Mirror of the block-major quantize branch above: within each block, all token
        # data comes first, then all 8 B token scale rows ([0,7) e8m0 NoPE, [7] e8m0 RoPE).
        quant_k_cache = quant_k_cache.view(num_blocks, -1)  # [num_blocks, ...]
        input_data = quant_k_cache[:, :block_size*MODEL1_ROPE_E8M0_DATA_BYTES].view(
            num_blocks, block_size, MODEL1_ROPE_E8M0_DATA_BYTES)
        input_scale_row = quant_k_cache[
            :, block_size*MODEL1_ROPE_E8M0_DATA_BYTES:
        ].view(num_blocks, block_size, MODEL1_ROPE_E8M0_SCALE_ROW_BYTES).view(torch.float8_e8m0fnu)
        input_nope = input_data[:, :, :MODEL1_ROPE_E8M0_NOPE_BYTES]
        input_rope = input_data[:, :, MODEL1_ROPE_E8M0_ROPE_OFF:]
        input_nope_scale = input_scale_row[:, :, :MODEL1_ROPE_E8M0_NO_PE_SCALES]
        input_rope_scale = input_scale_row[
            :, :, MODEL1_ROPE_E8M0_ROPE_SCALE_OFF:
            MODEL1_ROPE_E8M0_ROPE_SCALE_OFF + MODEL1_ROPE_E8M0_ROPE_SCALE_BYTES
        ].to(torch.bfloat16).to(torch.float32)   # exact: e8m0 is a power of two

        for tile_idx in range(0, num_tiles):
            cur_nope = input_nope[:, :, tile_idx*tile_size:(tile_idx+1)*tile_size].to(torch.bfloat16)
            cur_scales = input_nope_scale[:, :, tile_idx].to(torch.bfloat16).unsqueeze(-1)
            result[:, :, tile_idx*tile_size: (tile_idx+1)*tile_size] = cur_nope * cur_scales

        # RoPE dequantization: multiply by the e8m0-decoded scale, then round toward zero.
        result[:, :, d_nope:] = _dequant_product_to_bf16(input_rope, input_rope_scale)

    elif kvcache_layout == FP8KVCacheLayout.V32_ROPE_FP8:
        # Mirror of the quantize branch above; read the bytes with the exact offsets
        # the gfx938 decode kernel hard-codes (kv_format_rope_fp8.h).
        quant_k_cache = quant_k_cache.reshape(num_blocks, block_size, ROPE_FP8_BYTES_PER_TOKEN)
        quant_bytes = quant_k_cache.view(torch.uint8)

        input_nope = quant_k_cache[..., :ROPE_FP8_NOPE_BYTES]
        input_scale = quant_bytes[
            ..., ROPE_FP8_NOPE_SCALE_OFF:ROPE_FP8_NOPE_SCALE_OFF + ROPE_FP8_NOPE_SCALES * 4
        ].view(torch.float32)
        input_rope = quant_k_cache[..., ROPE_FP8_ROPE_OFF:ROPE_FP8_ROPE_OFF + ROPE_FP8_ROPE_BYTES]
        input_rope_scale = quant_bytes[
            ..., ROPE_FP8_ROPE_SCALE_OFF:ROPE_FP8_ROPE_SCALE_OFF
            + ROPE_FP8_ROPE_SCALES * ROPE_FP8_ROPE_SCALE_BYTES
        ].view(torch.float32)   # [num_blocks, block_size, 1] fp32, one scale for all 64 dims
        # [ROPE_FP8_USED_BYTES, ROPE_FP8_BYTES_PER_TOKEN) is padding and is ignored.

        for tile_idx in range(0, num_tiles):
            cur_nope = input_nope[..., tile_idx*tile_size:(tile_idx+1)*tile_size].to(torch.float32)
            cur_scales = input_scale[..., tile_idx].unsqueeze(-1)
            result[..., tile_idx*tile_size:(tile_idx+1)*tile_size] = cur_nope * cur_scales

        # RoPE dequantization: multiply by the per-token fp32 scale, then round toward zero
        # (same convention as the kernel's dequant_fp8_to_bf16).
        result[..., d_nope:] = _dequant_product_to_bf16(input_rope, input_rope_scale)

    else:
        raise NotImplementedError(f"Unsupported kvcache_layout: {kvcache_layout}")
    
    result = result.view(num_blocks, block_size, 1, d)
    return result


def abs_indices2indices_in_kvcache(
    abs_indices: torch.Tensor,  # [b, s_q, topk]
    block_table: torch.Tensor,  # [b, /]
    block_size: int,
) -> torch.Tensor:
    """
    Convert abs_indices (logical index, ranging from 0 to s_k-1) to index expected by the sparse attn kernel
    Equivalent to:
    
    b, s_q, topk = abs_indices.shape
    indices_in_kvcache = torch.empty_like(abs_indices)
    for i in range(b):
        cur_abs_indices = abs_indices[i, :, :].clone()  # [s_q, topk]
        invalid_mask = cur_abs_indices == -1
        cur_abs_indices[invalid_mask] = 0
        cur_indices_in_kvcache = block_table[i].index_select(0, cur_abs_indices.flatten()//block_size).view(s_q, topk)*block_size + cur_abs_indices%block_size
        cur_indices_in_kvcache[invalid_mask] = -1
        indices_in_kvcache[i] = cur_indices_in_kvcache
    return indices_in_kvcache

    """
    b, s_q, topk = abs_indices.shape
    _, max_blocks_per_seq = block_table.shape

    abs_indices = abs_indices.clone()
    invalid_mask = abs_indices == -1
    abs_indices[invalid_mask] = 0

    real_block_idxs = block_table.view(-1).index_select(0, (abs_indices//block_size + torch.arange(0, b).view(b, 1, 1)*max_blocks_per_seq).view(-1))
    indices_in_kvcache = real_block_idxs.view(b, s_q, topk)*block_size + abs_indices%block_size
    indices_in_kvcache[invalid_mask] = -1

    return indices_in_kvcache
