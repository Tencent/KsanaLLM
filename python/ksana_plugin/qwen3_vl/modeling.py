# Copyright 2025 The Qwen Team and The HuggingFace Inc. team.
# Copyright 2026 Tencent Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from transformers.models.qwen3_vl.modeling_qwen3_vl (transformers 5.3.0).
# Only the Vision Encoder part is copied here.
#
# Optimizations over the upstream HuggingFace implementation:
#   1. Pre-compute max_seqlen as int ONCE before the layer loop, avoiding
#      a per-layer cudaStreamSynchronize caused by implicit GPU tensor → int
#      conversion inside flash_attn_varlen_func.
#      (27 layers × ~1.2ms sync = ~33ms saved on Qwen3-VL-32B)
#   2. torch.compile RoPE: fused Triton kernel via inductor, replacing multiple per-layer PyTorch ops.
#   3. Contiguous QKV split: .contiguous() ensures FA uses aligned memory copies.
#   4. Pre-cast cos/sin to model dtype once, avoiding per-layer implicit casts.

from collections.abc import Callable
from dataclasses import dataclass
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.activations import ACT2FN
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs

try:
    from transformers.utils.generic import is_flash_attention_requested
except ImportError:
    # Fallback for transformers < 5.x.
    def is_flash_attention_requested(config):
        attn_impl = getattr(config, "_attn_implementation", None)
        return attn_impl in ("flash_attention_2", "flash_attention_3")


from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig


if os.environ.get("KLLM_DISABLE_SGL_ATTN", "0") == "1":
    _HAS_VIT_FA3 = False
    print("[I] sgl_kernel FA3 disabled via KLLM_DISABLE_SGL_ATTN=1.")
else:
    try:
        from sgl_kernel.flash_attn import flash_attn_varlen_func as _vit_fa3_varlen

        _HAS_VIT_FA3 = True
        print("[I] sgl_kernel FA3 available.")
    except ImportError:
        _HAS_VIT_FA3 = False
        print("[I] sgl_kernel not found, will use transformers attention dispatch.")


# ---------------------------------------------------------------------------
# Opt-in ViT micro-optimisations (KSAN-237).
#
# Every switch below is independent and defaults to off; with all switches off
# the data path is unchanged bit-for-bit.  Naming: KSANA_VIT_OPT_<NAME>=1.
# ---------------------------------------------------------------------------
def _env_opt_int(name: str, default: int, allowed: tuple[int, ...]) -> int:
    """Read an integer opt-in switch without ever failing the plugin import.

    A typo in the deployment environment must not take the whole plugin (and
    with it every request) down, so an unparsable or out-of-range value warns
    and falls back to the default instead of raising.
    """
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        print(f"[W] {name}={raw!r} is not an integer; using {default}.")
        return default
    if value not in allowed:
        print(f"[W] {name}={value} is not one of {allowed}; using {default}.")
        return default
    return value


_VIT_OPT_PATCH_LINEAR = os.environ.get("KSANA_VIT_OPT_PATCH_LINEAR", "0") == "1"
# QKV split: 0 = three per-slice .contiguous() (baseline), 1 = one
# (3, seq, dim) transpose-copy, 2 = zero copy (strided slices straight into
# RoPE / FA3).
_VIT_OPT_QKV_SPLIT = _env_opt_int(
    "KSANA_VIT_OPT_QKV_SPLIT", default=0, allowed=(0, 1, 2)
)
_VIT_OPT_POS_EMBED_FUSED = os.environ.get("KSANA_VIT_OPT_POS_EMBED_FUSED", "0") == "1"
_VIT_OPT_VARLEN_ONCE = os.environ.get("KSANA_VIT_OPT_VARLEN_ONCE", "0") == "1"

if _VIT_OPT_PATCH_LINEAR or _VIT_OPT_QKV_SPLIT or _VIT_OPT_POS_EMBED_FUSED or _VIT_OPT_VARLEN_ONCE:
    print(
        "[I] ViT opt switches: "
        f"PATCH_LINEAR={int(_VIT_OPT_PATCH_LINEAR)} "
        f"QKV_SPLIT={_VIT_OPT_QKV_SPLIT} "
        f"POS_EMBED_FUSED={int(_VIT_OPT_POS_EMBED_FUSED)} "
        f"VARLEN_ONCE={int(_VIT_OPT_VARLEN_ONCE)}"
    )

if _VIT_OPT_POS_EMBED_FUSED:
    try:
        import triton
        import triton.language as tl

        _HAS_TRITON = True
    except ImportError:
        _HAS_TRITON = False
        print(
            "[W] KSANA_VIT_OPT_POS_EMBED_FUSED=1 but triton is unavailable; "
            "falling back to the torch position-embedding loop."
        )
else:
    _HAS_TRITON = False


if _HAS_TRITON:
    # Ported from vLLM 0.28 `vllm/model_executor/models/qwen3_vl.py`
    # (Apache-2.0), lines 176-291: fused bilinear position-embedding
    # interpolation with the spatial-merge reorder baked into the index math.
    # The argument names are snake_case to satisfy this repo's pylint config;
    # upstream uses uppercase (H, W, NUM_GRID, ...) for the same parameters.

    @triton.jit
    def _bilinear_pos_embed_kernel(
        embed_ptr,
        output_ptr,
        height,
        width,
        height_scale,
        width_scale,
        num_grid: tl.constexpr,
        m_size: tl.constexpr,
        hidden_dim: tl.constexpr,
        block_d: tl.constexpr,
    ):
        pid = tl.program_id(0)
        total_spatial = height * width
        spatial_idx = pid % total_spatial

        num_blocks_w = width // m_size
        block_idx = spatial_idx // (m_size * m_size)
        local_idx = spatial_idx % (m_size * m_size)
        br = block_idx // num_blocks_w
        bc = block_idx % num_blocks_w
        lr = local_idx // m_size
        lc = local_idx % m_size
        row = br * m_size + lr
        col = bc * m_size + lc

        h_frac = row.to(tl.float32) * height_scale
        w_frac = col.to(tl.float32) * width_scale

        hf = tl.math.floor(h_frac).to(tl.int32)
        wf = tl.math.floor(w_frac).to(tl.int32)
        hc = tl.minimum(hf + 1, num_grid - 1)
        wc = tl.minimum(wf + 1, num_grid - 1)

        dh = h_frac - hf.to(tl.float32)
        dw = w_frac - wf.to(tl.float32)
        w11 = dh * dw
        w10 = dh - w11
        w01 = dw - w11
        w00 = 1.0 - dh - w01

        off00 = (hf * num_grid + wf) * hidden_dim
        off01 = (hf * num_grid + wc) * hidden_dim
        off10 = (hc * num_grid + wf) * hidden_dim
        off11 = (hc * num_grid + wc) * hidden_dim
        out_off = pid * hidden_dim

        # Cast weights to output dtype so the multiply-accumulate stays in the
        # same precision as the native PyTorch implementation.
        out_dtype = output_ptr.dtype.element_ty
        w00_c = w00.to(out_dtype)
        w01_c = w01.to(out_dtype)
        w10_c = w10.to(out_dtype)
        w11_c = w11.to(out_dtype)

        for d in tl.range(0, hidden_dim, block_d):
            cols = d + tl.arange(0, block_d)
            mask = cols < hidden_dim

            e00 = tl.load(embed_ptr + off00 + cols, mask=mask)
            e01 = tl.load(embed_ptr + off01 + cols, mask=mask)
            e10 = tl.load(embed_ptr + off10 + cols, mask=mask)
            e11 = tl.load(embed_ptr + off11 + cols, mask=mask)

            val = w00_c * e00 + w01_c * e01 + w10_c * e10 + w11_c * e11

            tl.store(output_ptr + out_off + cols, val, mask=mask)

    def _triton_pos_embed_interpolate(
        embed_weight: torch.Tensor,
        t: int,
        h: int,
        w: int,
        num_grid_per_side: int,
        m_size: int,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """One fused launch for one (t, h, w) image; returns (t*h*w, hidden)."""
        assert h % m_size == 0 and w % m_size == 0, (
            f"h={h} and w={w} must be divisible by m_size={m_size}"
        )
        hidden_dim = embed_weight.shape[1]
        total_out = t * h * w
        output = torch.empty(
            total_out, hidden_dim, device=embed_weight.device, dtype=dtype
        )

        height_scale = float(num_grid_per_side - 1) / float(h - 1) if h > 1 else 0.0
        width_scale = float(num_grid_per_side - 1) / float(w - 1) if w > 1 else 0.0
        block_d = triton.next_power_of_2(hidden_dim)

        _bilinear_pos_embed_kernel[(total_out,)](
            embed_weight,
            output,
            h,
            w,
            height_scale,
            width_scale,
            num_grid_per_side,
            m_size,
            hidden_dim,
            block_d,
        )
        return output


# flash_attn_interface (FA3) private entry points, resolved lazily.  The public
# flash_attn_varlen_func wrapper does not expose `scheduler_metadata`, so the
# VARLEN_ONCE path calls `_flash_attn_forward` directly.
_FA3_RAW = None  # None = not probed yet, False = unavailable


def _get_fa3_raw():
    global _FA3_RAW
    if _FA3_RAW is None:
        try:
            import flash_attn_interface as _fi

            if hasattr(_fi, "_flash_attn_forward") and hasattr(
                _fi, "flash_attn_3_cuda"
            ):
                _FA3_RAW = _fi
            else:
                _FA3_RAW = False
        except ImportError:
            _FA3_RAW = False
    return _FA3_RAW or None


def _build_fa3_scheduler_metadata(
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
):
    """Precompute the FA3 tile-scheduling metadata once per image.

    flash_attn_varlen_func recomputes it inside every layer (the
    `prepare_varlen_num_blocks_kernel`, grid(1,1,1), ~1.5 us each).  The
    metadata only depends on the per-sequence lengths, so one call per image
    can be reused by all layers.
    """
    fi = _get_fa3_raw()
    if fi is None:
        return None
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int32)
    try:
        return fi.flash_attn_3_cuda.get_scheduler_metadata(
            int(lengths.numel()),
            int(max_seqlen),
            int(max_seqlen),
            int(num_heads),
            int(num_heads),
            int(head_dim),
            int(head_dim),
            dtype,
            lengths,
            cu_seqlens,
            cu_seqlens,
            None,  # cu_seqlens_k_new
            None,  # seqused_q
            None,  # leftpad_k
            None,  # page_size
            0,  # max_seqlen_k_new
            False,  # is_causal
            -1,  # window_size_left
            -1,  # window_size_right
            0,  # attention_chunk
            False,  # has_softcap
            1,  # num_splits (FlashAttnVarlenFunc default)
            None,  # pack_gqa
            0,  # sm_margin
        )
    except (AttributeError, TypeError, RuntimeError) as exc:  # pragma: no cover
        # FA3 builds differ: an older binding may lack get_scheduler_metadata
        # (AttributeError), a newer/older one may reject this argument list
        # (TypeError), and the call itself may fail at runtime (RuntimeError).
        print(
            f"[W] FA3 scheduler metadata unavailable ({exc}); "
            "falling back to per-layer preparation."
        )
        return None


def _ensure_fa_last_dim_stride_one(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Give FA3 q/k/v with stride(-1) == 1, the only layout it accepts.

    The KSANA_VIT_OPT_QKV_SPLIT=2 slices already satisfy this (their row stride
    is 3 * num_heads * head_dim, which FA handles), so on the fast path this is
    a no-op.  It only forces a copy if a future refactor hands FA a transposed
    view, which would otherwise be read as interleaved memory.
    """
    return tuple(t if t.stride(-1) == 1 else t.contiguous() for t in (q, k, v))


def _vit_fa3_varlen_precomputed(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    scaling: float,
    scheduler_metadata: torch.Tensor,
) -> torch.Tensor:
    """Same FA3 call the transformers dispatch makes, with reused metadata."""
    fi = _get_fa3_raw()
    q, k, v = _ensure_fa_last_dim_stride_one(q, k, v)
    out, _softmax_lse, *_rest = fi._flash_attn_forward(
        q,
        k,
        v,
        None,  # k_new
        None,  # v_new
        None,  # qv
        None,  # out
        cu_seqlens,  # cu_seqlens_q
        cu_seqlens,  # cu_seqlens_k
        None,  # cu_seqlens_k_new
        None,  # seqused_q
        None,  # seqused_k
        max_seqlen,  # max_seqlen_q
        max_seqlen,  # max_seqlen_k
        None,  # page_table
        None,  # kv_batch_idx
        None,  # leftpad_k
        None,  # rotary_cos
        None,  # rotary_sin
        None,  # seqlens_rotary
        None,  # q_descale
        None,  # k_descale
        None,  # v_descale
        scaling,
        False,  # causal
        scheduler_metadata=scheduler_metadata,
        num_splits=1,
    )
    return out


@dataclass
class BaseModelOutputWithDeepstackFeatures(BaseModelOutputWithPooling):
    deepstack_features: list[torch.FloatTensor] | None = None


class Qwen3VLVisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))


class Qwen3VLVisionPatchEmbed(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(
            self.in_channels,
            self.embed_dim,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=True,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        if _VIT_OPT_PATCH_LINEAR:
            # kernel_size == stride and no padding, so the Conv3d is a plain
            # GEMM over the flattened patch vector [N, C*T*P*P].  cuDNN's
            # implicit-GEMM path is ~20x slower for this shape.
            return F.linear(
                hidden_states.to(dtype=target_dtype),
                self.proj.weight.view(self.embed_dim, -1),
                self.proj.bias,
            )
        hidden_states = hidden_states.view(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(
            -1, self.embed_dim
        )
        return hidden_states


class Qwen3VLVisionRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seqlen: int) -> torch.Tensor:
        seq = torch.arange(
            seqlen, device=self.inv_freq.device, dtype=self.inv_freq.dtype
        )
        freqs = torch.outer(seq, self.inv_freq)
        return freqs


class Qwen3VLVisionPatchMerger(nn.Module):
    def __init__(self, config: Qwen3VLVisionConfig, use_postshuffle_norm=False) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(
            self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6
        )
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(
            x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x
        ).view(-1, self.hidden_size)
        x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return x


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


@torch.compile(dynamic=True)
def apply_rotary_pos_emb_vision(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    orig_q_dtype = q.dtype
    orig_k_dtype = k.dtype
    q, k = q.float(), k.float()
    cos, sin = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
        query.dtype
    )
    attn_weights = nn.functional.dropout(
        attn_weights, p=dropout, training=module.training
    )
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


class Qwen3VLVisionAttention(nn.Module):
    def __init__(self, config: Qwen3VLVisionConfig) -> None:
        super().__init__()
        self.dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.num_key_value_groups = 1
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim**-0.5
        self.config = config
        self.attention_dropout = 0.0
        self.is_causal = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        max_seqlen: int | None = None,  # pre-computed, avoids per-layer sync
        fa_scheduler_metadata: torch.Tensor | None = None,  # pre-computed FA3 metadata
        **kwargs,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]

        if _VIT_OPT_QKV_SPLIT == 2:
            # Zero copy: every slice has stride(-1) == 1, which is all FA3
            # requires (its Python wrapper only forces a copy when the last
            # dim is not contiguous), and RoPE reads the strided view
            # directly.  The qkv GEMM output is the only buffer touched.
            qkv = self.qkv(hidden_states).view(
                seq_length, 3, self.num_heads, self.head_dim
            )
            query_states = qkv[:, 0]
            key_states = qkv[:, 1]
            value_states = qkv[:, 2]
        elif _VIT_OPT_QKV_SPLIT == 1:
            # One (3, seq, dim) transpose-copy instead of three slice copies.
            qkv = (
                self.qkv(hidden_states)
                .view(seq_length, 3, self.dim)
                .transpose(0, 1)
                .contiguous()
            )
            query_states = qkv[0].view(seq_length, self.num_heads, self.head_dim)
            key_states = qkv[1].view(seq_length, self.num_heads, self.head_dim)
            value_states = qkv[2].view(seq_length, self.num_heads, self.head_dim)
        else:
            # Contiguous split ensures FA uses aligned memory (CatArrayBatchedCopy).
            qkv = self.qkv(hidden_states).reshape(
                seq_length, 3, self.num_heads, self.head_dim
            )
            query_states = qkv[:, 0].contiguous()
            key_states = qkv[:, 1].contiguous()
            value_states = qkv[:, 2].contiguous()

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_vision(
            query_states, key_states, cos, sin
        )

        if _HAS_VIT_FA3:
            # sgl_kernel FA3: bypass transformers dispatch, q/k/v are [seq_len, num_heads, head_dim].
            if max_seqlen is None:
                max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
            query_states, key_states, value_states = _ensure_fa_last_dim_stride_one(
                query_states, key_states, value_states
            )

            attn_output = _vit_fa3_varlen(
                query_states,
                key_states,
                value_states,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                causal=False,
            )
        elif is_flash_attention_requested(self.config):
            # transformers FA3/FA2 dispatch.
            if max_seqlen is None:
                max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())

            if (
                fa_scheduler_metadata is not None
                and getattr(self.config, "_attn_implementation", None)
                == "flash_attention_3"
                and _get_fa3_raw() is not None
            ):
                # Identical to the transformers FA3 dispatch below, except the
                # per-image scheduler metadata is reused instead of being
                # rebuilt by prepare_varlen_num_blocks_kernel every layer.
                # `_flash_attn_forward` is private, so its argument list varies
                # between flash-attn builds; on any such failure fall through to
                # the public transformers dispatch instead of failing the run.
                try:
                    attn_output = _vit_fa3_varlen_precomputed(
                        query_states,
                        key_states,
                        value_states,
                        cu_seqlens,
                        max_seqlen,
                        self.scaling,
                        fa_scheduler_metadata,
                    )
                except (AttributeError, TypeError, RuntimeError) as exc:
                    global _FA3_RAW
                    _FA3_RAW = False
                    print(
                        f"[W] FA3 precomputed-metadata path unavailable ({exc}); "
                        "using the transformers attention dispatch."
                    )
                else:
                    attn_output = attn_output.reshape(seq_length, -1).contiguous()
                    return self.proj(attn_output)

            query_states = query_states.transpose(0, 1).unsqueeze(0)
            key_states = key_states.transpose(0, 1).unsqueeze(0)
            value_states = value_states.transpose(0, 1).unsqueeze(0)

            attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, eager_attention_forward
            )
            attn_output, _ = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask=None,
                scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                is_causal=False,
                **kwargs,
            )
        else:
            # SDPA/eager: split by cu_seqlens.
            query_states = query_states.transpose(0, 1).unsqueeze(0)
            key_states = key_states.transpose(0, 1).unsqueeze(0)
            value_states = value_states.transpose(0, 1).unsqueeze(0)

            attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
                self.config._attn_implementation, eager_attention_forward
            )
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            splits = [
                torch.split(tensor, lengths.tolist(), dim=2)
                for tensor in (query_states, key_states, value_states)
            ]
            attn_outputs = [
                attention_interface(
                    self,
                    q,
                    k,
                    v,
                    attention_mask=None,
                    scaling=self.scaling,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    is_causal=False,
                    **kwargs,
                )[0]
                for q, k, v in zip(*splits)
            ]
            attn_output = torch.cat(attn_outputs, dim=1)

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        attn_output = self.proj(attn_output)
        return attn_output


class Qwen3VLVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config, attn_implementation: str = "sdpa") -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3VLVisionAttention(config=config)
        self.mlp = Qwen3VLVisionMLP(config=config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        max_seqlen: int | None = None,  # passed through to attention
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            rotary_pos_emb=rotary_pos_emb,
            position_embeddings=position_embeddings,
            max_seqlen=max_seqlen,
            **kwargs,
        )
        hidden_states = hidden_states + self.mlp(self.norm2(hidden_states))
        return hidden_states


class KsanaQwen3VLVisionModel(PreTrainedModel):
    """Qwen3-VL Vision Encoder (adapted from HuggingFace transformers).

    Key optimization: ``max_seqlen`` is computed once as a Python int before
    the layer loop, eliminating per-layer ``cudaStreamSynchronize`` overhead.
    Weight names are identical to the upstream model.
    """

    config_class = Qwen3VLVisionConfig
    _supports_flash_attn = True  # for FA3 path (_flash_attn_3_can_dispatch)
    _supports_flash_attn_2 = True
    _supports_flash_attn_3 = True
    _supports_sdpa = True

    def __init__(self, config: Qwen3VLVisionConfig, *inputs, **kwargs) -> None:
        super().__init__(config, *inputs, **kwargs)
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size
        self.spatial_merge_unit = self.spatial_merge_size * self.spatial_merge_size

        self.patch_embed = Qwen3VLVisionPatchEmbed(config=config)
        self.pos_embed = nn.Embedding(
            config.num_position_embeddings, config.hidden_size
        )
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)

        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(head_dim // 2)

        self.blocks = nn.ModuleList(
            [Qwen3VLVisionBlock(config) for _ in range(config.depth)]
        )
        self.merger = Qwen3VLVisionPatchMerger(
            config=config, use_postshuffle_norm=False
        )

        self.deepstack_visual_indexes = config.deepstack_visual_indexes
        self.deepstack_merger_list = nn.ModuleList(
            [
                Qwen3VLVisionPatchMerger(config=config, use_postshuffle_norm=True)
                for _ in range(len(config.deepstack_visual_indexes))
            ]
        )

        self.gradient_checkpointing = False

        # Dedicated CUDA stream for async D2H copy of deepstack features,
        # overlapping transfers with subsequent layer computation.
        self._copy_stream: torch.cuda.Stream | None = None

        self.post_init()

    # ---- Position embedding helpers ----

    def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
        merge_size = self.spatial_merge_size
        grid_thw_list = grid_thw.tolist()

        max_hw = max(max(h, w) for _, h, w in grid_thw_list)
        freq_table = self.rotary_pos_emb(max_hw)
        device = freq_table.device

        total_tokens = sum(t * h * w for t, h, w in grid_thw_list)
        pos_ids = torch.empty((total_tokens, 2), dtype=torch.long, device=device)

        offset = 0
        for num_frames, height, width in grid_thw_list:
            merged_h, merged_w = height // merge_size, width // merge_size

            block_rows = torch.arange(merged_h, device=device)
            block_cols = torch.arange(merged_w, device=device)
            intra_row = torch.arange(merge_size, device=device)
            intra_col = torch.arange(merge_size, device=device)

            row_idx = (
                block_rows[:, None, None, None] * merge_size
                + intra_row[None, None, :, None]
            )
            col_idx = (
                block_cols[None, :, None, None] * merge_size
                + intra_col[None, None, None, :]
            )

            row_idx = row_idx.expand(
                merged_h, merged_w, merge_size, merge_size
            ).reshape(-1)
            col_idx = col_idx.expand(
                merged_h, merged_w, merge_size, merge_size
            ).reshape(-1)

            coords = torch.stack((row_idx, col_idx), dim=-1)
            if num_frames > 1:
                coords = coords.repeat(num_frames, 1)

            num_tokens = coords.shape[0]
            pos_ids[offset : offset + num_tokens] = coords
            offset += num_tokens

        embeddings = freq_table[pos_ids]
        embeddings = embeddings.flatten(1)
        return embeddings

    def _fast_pos_embed_interpolate_triton(self, grid_thw):
        """One fused Triton launch per image (O3); same layout as the torch path."""
        grid_thw_list = grid_thw.tolist()
        side = self.num_grid_per_side
        merge_size = self.spatial_merge_size
        weight = self.pos_embed.weight
        dtype = weight.dtype

        outputs = [
            _triton_pos_embed_interpolate(
                weight, int(t), int(h), int(w), side, merge_size, dtype
            )
            for t, h, w in grid_thw_list
        ]
        return torch.cat(outputs, dim=0)

    def fast_pos_embed_interpolate(self, grid_thw):
        """Bilinear interpolation of position embeddings on GPU (avoids CPU/H2D overhead)."""
        if _HAS_TRITON:
            return self._fast_pos_embed_interpolate_triton(grid_thw)
        grid_thw_list = grid_thw.tolist()
        side = self.num_grid_per_side
        merge_size = self.spatial_merge_size
        hidden_dim = self.pos_embed.embedding_dim
        device = self.pos_embed.weight.device
        dtype = self.pos_embed.weight.dtype

        outputs = []
        for t, h, w in grid_thw_list:
            t, h, w = int(t), int(h), int(w)

            h_idxs = torch.linspace(0, side - 1, h, dtype=torch.float32, device=device)
            w_idxs = torch.linspace(0, side - 1, w, dtype=torch.float32, device=device)

            h_floor = h_idxs.to(torch.long)
            w_floor = w_idxs.to(torch.long)
            h_ceil = torch.clamp(h_floor + 1, max=side - 1)
            w_ceil = torch.clamp(w_floor + 1, max=side - 1)

            dh = h_idxs - h_floor
            dw = w_idxs - w_floor

            # Meshgrid for bilinear interpolation.
            dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
            h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
            h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")

            # Bilinear weights.
            w11 = dh_grid * dw_grid
            w10 = dh_grid - w11
            w01 = dw_grid - w11
            w00 = 1 - dh_grid - w01

            # Flatten indices and weights for embedding lookup.
            h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
            w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
            indices = (h_grid * side + w_grid).reshape(4, -1)
            weights = (
                torch.stack([w00, w01, w10, w11], dim=0)
                .reshape(4, -1, 1)
                .to(dtype=dtype)
            )

            # Weighted sum of embeddings.
            embeds = self.pos_embed(indices)
            embeds *= weights
            combined = embeds.sum(dim=0)

            # Reorganize by spatial_merge_size and tile over temporal dim.
            combined = (
                combined.reshape(
                    h // merge_size, merge_size, w // merge_size, merge_size, hidden_dim
                )
                .permute(0, 2, 1, 3, 4)
                .reshape(1, -1, hidden_dim)
            )
            repeated = combined.expand(t, -1, -1).reshape(-1, hidden_dim)
            outputs.append(repeated)

        return torch.cat(outputs, dim=0)

    # ---- Forward ----

    def forward(
        self,
        hidden_states: torch.Tensor,
        grid_thw: torch.Tensor,
        on_deepstack_ready=None,
        **kwargs,
    ) -> BaseModelOutputWithDeepstackFeatures:
        hidden_states = self.patch_embed(hidden_states)

        pos_embeds = self.fast_pos_embed_interpolate(grid_thw)
        hidden_states = hidden_states + pos_embeds

        rotary_pos_emb = self.rot_pos_emb(grid_thw)

        seq_len, _ = hidden_states.size()
        hidden_states = hidden_states.reshape(seq_len, -1)
        rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        # Pre-cast cos/sin to model dtype once, avoiding per-layer implicit casts.
        position_embeddings = (
            emb.cos().to(hidden_states.dtype),
            emb.sin().to(hidden_states.dtype),
        )

        cu_seqlens = torch.repeat_interleave(
            grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
        ).cumsum(
            dim=0,
            dtype=torch.int32,
        )
        cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

        # Pre-compute max_seqlen once as Python int to avoid per-layer GPU sync.
        max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())

        # O4: pre-compute the FA3 tile-scheduling metadata once per image and
        # reuse it in every layer (otherwise prepare_varlen_num_blocks_kernel
        # runs once per layer).  Only the transformers FA3 dispatch path can
        # consume it; the sgl_kernel wrapper does not expose scheduler_metadata.
        fa_scheduler_metadata = None
        if (
            _VIT_OPT_VARLEN_ONCE
            and not _HAS_VIT_FA3
            and getattr(self.config, "_attn_implementation", None)
            == "flash_attention_3"
        ):
            fa_scheduler_metadata = _build_fa3_scheduler_metadata(
                cu_seqlens,
                max_seqlen,
                self.config.num_heads,
                self.config.hidden_size // self.config.num_heads,
                hidden_states.dtype,
            )

        # Async D2H for deepstack features on a dedicated stream,
        # overlapping transfers with subsequent layer computation.
        if self.deepstack_visual_indexes:
            if self._copy_stream is None:
                self._copy_stream = torch.cuda.Stream(device=hidden_states.device)
            copy_stream = self._copy_stream
            compute_stream = torch.cuda.current_stream()
        else:
            copy_stream = None
            compute_stream = None

        deepstack_feature_lists = []
        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                max_seqlen=max_seqlen,
                fa_scheduler_metadata=fa_scheduler_metadata,
            )
            if layer_num in self.deepstack_visual_indexes:
                ds_idx = self.deepstack_visual_indexes.index(layer_num)
                deepstack_feature = self.deepstack_merger_list[ds_idx](hidden_states)
                # Async D2H on separate stream to avoid blocking layer compute.
                with torch.cuda.stream(copy_stream):
                    copy_stream.wait_stream(compute_stream)
                    cpu_feature = deepstack_feature.to("cpu", non_blocking=True)
                deepstack_feature_lists.append(cpu_feature)

                if on_deepstack_ready is not None:
                    copy_stream.synchronize()
                    on_deepstack_ready(ds_idx, cpu_feature)

        if copy_stream is not None and on_deepstack_ready is None:
            copy_stream.synchronize()

        merged_hidden_states = self.merger(hidden_states)

        return BaseModelOutputWithDeepstackFeatures(
            last_hidden_state=hidden_states,
            pooler_output=merged_hidden_states,
            deepstack_features=deepstack_feature_lists,
        )
