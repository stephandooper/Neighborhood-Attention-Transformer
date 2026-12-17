"""Neighborhood attention with relative position bias or 2D RoPE.

This source code is licensed under the license found in the LICENSE file
in the root directory of this source tree.
"""

from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from .rope import RotaryEmbedding2D


# A forward pass may specialize on different geometries in the same model,
# and both inference and training use this compiled attention function.
_compiled_flex_attention = torch.compile(
    flex_attention, fullgraph=True, recompile_limit=64, isolate_recompiles=True
)
_compiled_create_block_mask = torch.compile(
    create_block_mask, fullgraph=True, recompile_limit=64, isolate_recompiles=True
)


class NeighborhoodAttention(nn.Module):
    """Apply local or dilated attention to BHWC features.

    FlexAttention supports training on CUDA and inference on CPU.
    """

    def __init__(
        self,
        dim,
        num_heads,
        kernel_size=7,
        dilation=None,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        pos_encoding="rpb",
        attention_backend="flex",
    ):
        super().__init__()
        if num_heads <= 0 or dim % num_heads:
            raise ValueError("dim must be divisible by a positive num_heads")
        if pos_encoding not in {"rpb", "rope_axial", "rope_mixed"}:
            raise ValueError(f"Unknown pos_encoding {pos_encoding!r}")
        if attention_backend not in {"flex", "natten"}:
            raise ValueError(f"Unknown attention_backend {attention_backend!r}")
        if pos_encoding == "rpb" and attention_backend == "natten":
            raise ValueError(
                "The RPB position encoding requires the FlexAttention backend"
            )
        if attn_drop != 0.0:
            raise ValueError(
                "Neighborhood attention does not support attention-probability dropout"
            )

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = qk_scale or self.head_dim**-0.5
        self.attention_backend = attention_backend
        self.kernel_size = _spatial_pair(kernel_size, "kernel_size", minimum=2)
        # Older NAT implementations used a string to request shape-dependent dilation.
        self.dilation = (
            None
            if isinstance(dilation, str)
            else _spatial_pair(
                1 if dilation is None else dilation, "dilation", minimum=1
            )
        )
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        if pos_encoding == "rpb":
            kernel_height, kernel_width = self.kernel_size
            self.rpb = nn.Parameter(
                torch.empty(num_heads, 2 * kernel_height - 1, 2 * kernel_width - 1)
            )
            nn.init.trunc_normal_(self.rpb, std=0.02)
            self.rope = None
        else:
            self.register_parameter("rpb", None)
            self.rope = RotaryEmbedding2D(self.head_dim, num_heads, pos_encoding)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        batch, height, width, channels = x.shape
        kernel_height, kernel_width = self.kernel_size
        dilation = self.dilation
        if dilation is None:
            step = max(min(height // kernel_height, width // kernel_width), 1)
            dilation = (step, step)

        # Legacy NATTEN pads the input before QKV projection and crops before
        # output projection. Padded positions participate in attention.
        padded_height = max(height, kernel_height * dilation[0])
        padded_width = max(width, kernel_width * dilation[1])
        if (padded_height, padded_width) != (height, width):
            x = F.pad(x, (0, 0, 0, padded_width - width, 0, padded_height - height))

        qkv = self.qkv(x).reshape(
            batch, padded_height * padded_width, 3, self.num_heads, self.head_dim
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if self.rope is not None:
            q, k = self.rope(q, k, padded_height, padded_width)
        if self.attention_backend == "natten":
            x = self._forward_natten(q, k, v, padded_height, padded_width, dilation)
        else:
            x = self._forward_flex(q, k, v, padded_height, padded_width, dilation)
            x = x.transpose(1, 2)
        x = x.reshape(batch, padded_height, padded_width, channels)
        return self.proj_drop(self.proj(x[:, :height, :width]))

    def _forward_flex(self, q, k, v, height, width, dilation):
        block_mask = _get_block_mask(
            height, width, self.kernel_size, dilation, q.device
        )
        score_mod = None
        if self.rpb is not None:
            score_mod = _make_rpb_score_mod(self.rpb, width, self.kernel_size, dilation)
        run_attention = _compiled_flex_attention if q.is_cuda else flex_attention
        return run_attention(
            q, k, v, block_mask=block_mask, score_mod=score_mod, scale=self.scale
        )

    def _forward_natten(self, q, k, v, height, width, dilation):
        from natten import na2d

        shape = (q.shape[0], height, width, self.num_heads, self.head_dim)
        q, k, v = (
            tensor.transpose(1, 2).reshape(shape).contiguous() for tensor in (q, k, v)
        )
        return na2d(
            q,
            k,
            v,
            kernel_size=self.kernel_size,
            dilation=dilation,
            scale=self.scale,
            backend="cutlass-fna",
        )


def _spatial_pair(value, name, minimum):
    if isinstance(value, int):
        value = (value, value)
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 2
        or any(not isinstance(axis, int) or axis < minimum for axis in value)
    ):
        raise ValueError(f"{name} must be an integer or pair of integers >= {minimum}")
    return tuple(value)


def _in_axis_neighborhood(query, key, size, kernel, dilation):
    # Work in the query's dilation lane. Near an edge, shift the whole window
    # in that lane so each query still sees exactly `kernel` keys along the axis.
    lane = query % dilation
    lane_size = (size - 1 - lane) // dilation + 1
    center = query // dilation
    start = torch.minimum((center - kernel // 2).clamp_min(0), lane_size - kernel)
    key_in_lane = key // dilation
    return (
        (key % dilation == lane)
        & (key_in_lane >= start)
        & (key_in_lane < start + kernel)
    )


@lru_cache(maxsize=32)
def _build_block_mask(height, width, kernel_size, dilation, device):
    kernel_height, kernel_width = kernel_size
    dilation_y, dilation_x = dilation
    tokens = height * width

    def mask_mod(batch, head, query, key):
        rows_match = _in_axis_neighborhood(
            query // width, key // width, height, kernel_height, dilation_y
        )
        columns_match = _in_axis_neighborhood(
            query % width, key % width, width, kernel_width, dilation_x
        )
        return (query < tokens) & (key < tokens) & rows_match & columns_match

    # Share one mask across batches and heads. Compile CUDA mask construction
    # as well so PyTorch can fuse mask evaluation with block reduction.
    build_mask = (
        _compiled_create_block_mask if device.type == "cuda" else create_block_mask
    )
    return build_mask(mask_mod, None, None, tokens, tokens, device=device)


@torch.compiler.disable(recursive=False)
def _get_block_mask(height, width, kernel_size, dilation, device):
    return _build_block_mask(height, width, kernel_size, dilation, device)


def _make_rpb_score_mod(rpb, width, kernel_size, dilation):
    kernel_height, kernel_width = kernel_size
    dilation_y, dilation_x = dilation

    def score_mod(score, batch, head, query, key):
        y = (key // width - query // width) // dilation_y + kernel_height - 1
        x = (key % width - query % width) // dilation_x + kernel_width - 1
        # FlexAttention may evaluate masked pairs inside a partially used tile.
        y = y.clamp(0, 2 * kernel_height - 2)
        x = x.clamp(0, 2 * kernel_width - 2)
        return score + rpb[head, y, x]

    return score_mod
