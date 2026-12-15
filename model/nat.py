"""Convolutional-tokenized NAT classifier and stage assembly.

This source code is licensed under the license found in the LICENSE file
in the root directory of this source tree.
"""
import torch.nn as nn
from .core import NATLayer, make_blocks, Stage, build_stages, ClassifierMixin


class ConvTokenizer(nn.Module):
    def __init__(self, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(
                in_chans,
                embed_dim // 2,
                kernel_size=(3, 3),
                stride=(2, 2),
                padding=(1, 1),
            ),
            nn.Conv2d(
                embed_dim // 2,
                embed_dim,
                kernel_size=(3, 3),
                stride=(2, 2),
                padding=(1, 1),
            ),
        )
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        x = self.proj(x).permute(0, 2, 3, 1)
        if self.norm is not None:
            x = self.norm(x)
        return x


class ConvDownsampler(nn.Module):
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.reduction = nn.Conv2d(
            dim, 2 * dim, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False
        )
        self.norm = norm_layer(2 * dim)

    def forward(self, x):
        x = self.reduction(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        x = self.norm(x)
        return x


class NATBlock(Stage):
    def __init__(
        self,
        dim,
        depth,
        num_heads,
        kernel_size,
        dilations=None,
        downsample=True,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        norm_layer=nn.LayerNorm,
        layer_scale=None,
        pos_encoding="rpb",
        attention_backend="flex",
    ):
        super().__init__()
        self.dim = dim
        self.depth = depth

        self.blocks = make_blocks(NATLayer, dim, depth, num_heads, kernel_size,
                                  dilations, mlp_ratio, qkv_bias, qk_scale, drop,
                                  attn_drop, drop_path, norm_layer, None,
                                  layer_scale=layer_scale, pos_encoding=pos_encoding,
                                  attention_backend=attention_backend)

        self.downsample = (
            None if not downsample else ConvDownsampler(dim=dim, norm_layer=norm_layer)
        )

    def forward(self, x):
        x = self.run_blocks(x)
        if self.downsample is None:
            return x
        return self.downsample(x)


class NAT(ClassifierMixin, nn.Module):
    def __init__(
        self,
        embed_dim,
        mlp_ratio,
        depths,
        num_heads,
        drop_path_rate=0.2,
        in_chans=3,
        kernel_size=7,
        dilations=None,
        num_classes=1000,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        norm_layer=nn.LayerNorm,
        layer_scale=None,
        pos_encoding="rpb",
        attention_backend="flex",
        **kwargs
    ):
        super().__init__()

        self.num_classes = num_classes
        self.num_levels = len(depths)
        self.embed_dim = embed_dim
        self.num_features = int(embed_dim * 2 ** (self.num_levels - 1))
        self.mlp_ratio = mlp_ratio
        self.pos_encoding = pos_encoding

        self.patch_embed = ConvTokenizer(
            in_chans=in_chans, embed_dim=embed_dim, norm_layer=norm_layer
        )

        self.pos_drop = nn.Dropout(p=drop_rate)

        self.levels = build_stages(
            NATBlock, embed_dim, depths, num_heads, kernel_size, dilations,
            mlp_ratio, qkv_bias, qk_scale, drop_rate, attn_drop_rate,
            drop_path_rate, norm_layer, True, layer_scale=layer_scale,
            pos_encoding=pos_encoding, attention_backend=attention_backend)
        self._init_classifier(norm_layer, num_classes)

    def forward_features(self, x):
        x = self.patch_embed(x)
        x = self.pos_drop(x)

        for level in self.levels:
            x = level(x)

        return self._pool_features(x)

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x




class DiNAT(NAT):
    """
    DiNAT is NAT with dilations.
    It's that simple!
    """

    pass
