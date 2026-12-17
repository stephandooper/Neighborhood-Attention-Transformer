"""Fixed axial and learned mixed rotary position embeddings for 2D grids.

This source code is licensed under the license found in the LICENSE file
in the root directory of this source tree.
"""

from functools import lru_cache
import math

import torch
from torch import nn


class RotaryEmbedding2D(nn.Module):
    def __init__(self, head_dim, num_heads, mode):
        super().__init__()
        if head_dim <= 0 or head_dim % 4:
            raise ValueError("2D RoPE requires a head dimension divisible by four")
        self.mode = mode
        self.head_dim = head_dim
        if mode == "rope_mixed":
            magnitudes = _inverse_frequencies(head_dim, theta=10.0)
            angles = torch.rand(num_heads, 1, dtype=torch.float32) * (2 * math.pi)
            cos = angles.cos() * magnitudes
            sin = angles.sin() * magnitudes
            # Start each head with two perpendicular directions. Training can
            # then change both coordinates of every frequency independently.
            y_frequencies = torch.cat((sin, cos), dim=-1)
            x_frequencies = torch.cat((cos, -sin), dim=-1)
            self.frequencies = nn.Parameter(torch.stack((y_frequencies, x_frequencies), dim=1))
        elif mode != "rope_axial":
            raise ValueError(f"Unknown 2D RoPE mode {mode!r}")

    def forward(self, query, key, height, width):
        if self.mode == "rope_axial":
            if torch.compiler.is_compiling():
                cos, sin = _axial_cos_sin_uncached(height, width, self.head_dim, query.device)
            else:
                cos, sin = _axial_cos_sin(height, width, self.head_dim, query.device)
        else:
            rows, columns = _coordinates(height, width, query.device)
            y_frequencies, x_frequencies = self.frequencies.float().unbind(dim=1)
            phase = rows[:, None] * y_frequencies[:, None, :] + (
                columns[:, None] * x_frequencies[:, None, :]
            )
            cos, sin = phase.cos(), phase.sin()

        return _rotate_pairs(query, cos, sin), _rotate_pairs(key, cos, sin)


def _inverse_frequencies(head_dim, theta, device=None):
    exponents = torch.arange(0, head_dim, 4, device=device, dtype=torch.float32) / head_dim
    return theta ** -exponents


def _coordinates(height, width, device):
    positions = torch.arange(height * width, device=device)
    return (positions // width).float(), (positions % width).float()


@lru_cache(maxsize=32)
def _axial_cos_sin(height, width, head_dim, device):
    return _axial_cos_sin_uncached(height, width, head_dim, device)


def _axial_cos_sin_uncached(height, width, head_dim, device):
    # Training can reuse a table that was first requested during inference.
    with torch.inference_mode(False):
        rows, columns = _coordinates(height, width, device)
        frequencies = _inverse_frequencies(head_dim, theta=100.0, device=device)
        phase = torch.cat((rows[:, None] * frequencies, columns[:, None] * frequencies), dim=-1)
        return phase.cos(), phase.sin()


def _rotate_pairs(tensor, cos, sin):
    even = tensor[..., 0::2].float()
    odd = tensor[..., 1::2].float()
    rotated_even = even * cos - odd * sin
    rotated_odd = odd * cos + even * sin
    return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2).to(tensor.dtype)
