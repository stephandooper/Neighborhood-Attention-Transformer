"""Framework-independent dense feature backbones.

Checkpoint loading is supplied by the calling framework adapter.

This source code is licensed under the license found in the LICENSE file
in the root directory of this source tree.
"""
import torch.nn as nn
from .nat import ConvTokenizer, NATBlock as _NATBlock
from .core import build_stages
from .dinats import PatchMerging, PatchEmbed, BasicLayer as _BasicLayer


def register_output_norms(model, norm_layer):
    for index in model.out_indices:
        model.add_module(f"norm{index}", norm_layer(model.num_features[index]))


def output_feature(model, index, x):
    return getattr(model, f"norm{index}")(x).permute(0, 3, 1, 2).contiguous()


class NATBlock(_NATBlock):
    def forward(self, x):
        x = self.run_blocks(x)
        if self.downsample is None:
            return x, x
        return self.downsample(x), x


class BasicLayer(_BasicLayer):
    def forward(self, x):
        x = self.run_blocks(x)
        if self.downsample is not None:
            return x, self.downsample(x)
        return x, x


class NAT(nn.Module):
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
        out_indices=(0, 1, 2, 3),
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        norm_layer=nn.LayerNorm,
        frozen_stages=-1,
        layer_scale=None,
        pos_encoding="rpb",
        attention_backend="flex",
        **kwargs,
    ):
        super().__init__()
        self.num_levels = len(depths)
        self.embed_dim = embed_dim
        self.num_features = [int(embed_dim * 2**i) for i in range(self.num_levels)]
        self.mlp_ratio = mlp_ratio

        self.patch_embed = ConvTokenizer(
            in_chans=in_chans, embed_dim=embed_dim, norm_layer=norm_layer
        )

        self.pos_drop = nn.Dropout(p=drop_rate)

        self.levels = build_stages(
            NATBlock, embed_dim, depths, num_heads, kernel_size, dilations,
            mlp_ratio, qkv_bias, qk_scale, drop_rate, attn_drop_rate,
            drop_path_rate, norm_layer, True, layer_scale=layer_scale,
            pos_encoding=pos_encoding, attention_backend=attention_backend)
        self.out_indices = out_indices
        register_output_norms(self, norm_layer)

        self.frozen_stages = frozen_stages

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            self.patch_embed.eval()
            for param in self.patch_embed.parameters():
                param.requires_grad = False

        if self.frozen_stages >= 2:
            for i in range(0, self.frozen_stages - 1):
                m = self.network[i]
                m.eval()
                for param in m.parameters():
                    param.requires_grad = False

    def train(self, mode=True):
        super(NAT, self).train(mode)
        self._freeze_stages()

    def forward_embeddings(self, x):
        x = self.patch_embed(x)
        return x

    def forward_tokens(self, x):
        outs = []
        for idx, level in enumerate(self.levels):
            x, xo = level(x)
            if idx in self.out_indices:
                outs.append(output_feature(self, idx, xo))
        return outs

    def forward(self, x):
        x = self.forward_embeddings(x)
        return self.forward_tokens(x)

    def forward_features(self, x):
        x = self.forward_embeddings(x)
        return self.forward_tokens(x)


class DiNAT_s(nn.Module):
    def __init__(
        self,
        pretrain_img_size=224,
        patch_size=4,
        in_chans=3,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        kernel_size=7,
        dilations=None,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.2,
        norm_layer=nn.LayerNorm,
        patch_norm=True,
        out_indices=(0, 1, 2, 3),
        frozen_stages=-1,
        pos_encoding="rpb",
        attention_backend="flex",
    ):
        super().__init__()

        self.pretrain_img_size = pretrain_img_size
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.out_indices = out_indices
        self.frozen_stages = frozen_stages

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed(
            patch_size=patch_size,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None,
        )

        self.pos_drop = nn.Dropout(p=drop_rate)

        self.layers = build_stages(
            BasicLayer, embed_dim, depths, num_heads, kernel_size, dilations,
            mlp_ratio, qkv_bias, qk_scale, drop_rate, attn_drop_rate,
            drop_path_rate, norm_layer, PatchMerging,
            pos_encoding=pos_encoding, attention_backend=attention_backend)
        self.num_features = [int(embed_dim * 2**i) for i in range(self.num_layers)]
        register_output_norms(self, norm_layer)

        self._freeze_stages()

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            self.patch_embed.eval()
            for param in self.patch_embed.parameters():
                param.requires_grad = False

        if self.frozen_stages >= 1 and self.ape:
            self.absolute_pos_embed.requires_grad = False

        if self.frozen_stages >= 2:
            self.pos_drop.eval()
            for i in range(0, self.frozen_stages - 1):
                m = self.layers[i]
                m.eval()
                for param in m.parameters():
                    param.requires_grad = False

    def forward(self, x):
        """Forward function."""
        x = self.patch_embed(x)
        x = self.pos_drop(x)

        outs = []
        for i in range(self.num_layers):
            layer = self.layers[i]
            x_out, x = layer(x)

            if i in self.out_indices:
                outs.append(output_feature(self, i, x_out))

        return tuple(outs)

    def train(self, mode=True):
        """Convert the model into training mode while keep layers freezed."""
        super().train(mode)
        self._freeze_stages()
