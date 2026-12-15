"""Common attention and feed-forward building blocks.

This source code is licensed under the license found in the LICENSE file
in the root directory of this source tree.
"""
import torch
import torch.nn as nn
from timm.layers import DropPath, trunc_normal_

from .attention import NeighborhoodAttention


class Mlp(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class NATLayer(nn.Module):
    __constants__ = ["layer_scale"]

    def __init__(
        self,
        dim,
        num_heads,
        kernel_size=7,
        dilation=None,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        layer_scale=None,
        pos_encoding="rpb",
        attention_backend="flex",
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio

        self.norm1 = norm_layer(dim)
        self.attn = NeighborhoodAttention(
            dim,
            kernel_size=kernel_size,
            dilation=dilation,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            pos_encoding=pos_encoding,
            attention_backend=attention_backend,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=act_layer,
            drop=drop,
        )
        self.layer_scale = False
        if layer_scale is not None and type(layer_scale) in [int, float]:
            self.layer_scale = True
            self.gamma1 = nn.Parameter(
                layer_scale * torch.ones(dim), requires_grad=True
            )
            self.gamma2 = nn.Parameter(
                layer_scale * torch.ones(dim), requires_grad=True
            )

    def forward(self, x):
        if not self.layer_scale:
            shortcut = x
            x = self.norm1(x)
            x = self.attn(x)
            x = shortcut + self.drop_path(x)
            x = x + self.drop_path(self.mlp(self.norm2(x)))
            return x
        shortcut = x
        x = self.norm1(x)
        x = self.attn(x)
        x = shortcut + self.drop_path(self.gamma1 * x)
        x = x + self.drop_path(self.gamma2 * self.mlp(self.norm2(x)))
        return x


def make_blocks(layer, dim, depth, num_heads, kernel_size, dilations, mlp_ratio,
                qkv_bias, qk_scale, drop, attn_drop, drop_path, norm_layer,
                default_dilation, **extra):
    return nn.ModuleList([
        layer(dim=dim, num_heads=num_heads, kernel_size=kernel_size,
              dilation=default_dilation if dilations is None else dilations[i],
              mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
              drop=drop, attn_drop=attn_drop,
              drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
              norm_layer=norm_layer, **extra)
        for i in range(depth)
    ])


class Stage(nn.Module):
    def run_blocks(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def build_stages(stage_type, embed_dim, depths, num_heads, kernel_size, dilations,
                 mlp_ratio, qkv_bias, qk_scale, drop_rate, attn_drop_rate,
                 drop_path_rate, norm_layer, downsample, **extra):
    dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
    return nn.ModuleList([
        stage_type(dim=int(embed_dim * 2**i), depth=depths[i],
                   num_heads=num_heads[i], kernel_size=kernel_size,
                   dilations=None if dilations is None else dilations[i],
                   mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                   drop=drop_rate, attn_drop=attn_drop_rate,
                   drop_path=dpr[sum(depths[:i]):sum(depths[:i + 1])],
                   norm_layer=norm_layer,
                   downsample=downsample if i < len(depths) - 1 else None,
                   **extra)
        for i in range(len(depths))
    ])


class ClassifierMixin:
    def _init_classifier(self, norm_layer, num_classes):
        self.norm = norm_layer(self.num_features)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.head = (nn.Linear(self.num_features, num_classes)
                     if num_classes > 0 else nn.Identity())
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay_keywords(self):
        return {"rpb", "rope.frequencies"}

    @torch.jit.ignore
    def no_weight_decay(self):
        keywords = self.no_weight_decay_keywords()
        return {
            name for name, _ in self.named_parameters()
            if any(name == keyword or name.endswith(f".{keyword}") for keyword in keywords)
        }

    def _pool_features(self, x):
        x = self.norm(x).flatten(1, 2)
        x = self.avgpool(x.transpose(1, 2))
        return torch.flatten(x, 1)


def load_pretrained(model, pretrained, urls, key):
    if pretrained:
        if getattr(model, "pos_encoding", "rpb") != "rpb":
            raise ValueError("The published pretrained checkpoints require pos_encoding='rpb'")
        checkpoint = torch.hub.load_state_dict_from_url(url=urls[key], map_location="cpu")
        model.load_state_dict(checkpoint)
    return model
