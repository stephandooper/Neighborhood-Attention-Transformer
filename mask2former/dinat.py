"""
Dilated Neighborhood Attention Transformer.
https://arxiv.org/abs/2209.15001

This source code is licensed under the license found in the
LICENSE file in the root directory of this source tree.
"""
import torch.nn as nn
from detectron2.modeling import BACKBONE_REGISTRY, Backbone, ShapeSpec
from model.feature_backbones import NAT as _DenseNAT


class DiNAT(_DenseNAT):
    def __init__(
        self, in_chans=3, embed_dim=96, depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24], kernel_size=7, dilations=None,
        mlp_ratio=4.0, qkv_bias=True, qk_scale=None, drop_rate=0.0,
        attn_drop_rate=0.0, drop_path_rate=0.2, norm_layer=nn.LayerNorm,
        out_indices=(0, 1, 2, 3), frozen_stages=-1,
    ):
        # The original Detectron2 backbone requires a dilation list per stage.
        if depths and dilations is None:
            raise TypeError("DiNAT requires a dilation schedule for each stage")
        super().__init__(
            embed_dim=embed_dim, mlp_ratio=mlp_ratio, depths=depths,
            num_heads=num_heads, drop_path_rate=drop_path_rate, in_chans=in_chans,
            kernel_size=kernel_size, dilations=dilations, out_indices=out_indices,
            qkv_bias=qkv_bias, qk_scale=qk_scale, drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate, norm_layer=norm_layer,
            frozen_stages=frozen_stages,
        )
        # The Detectron2 implementation never created or applied pos_drop.
        del self.pos_drop
        self._freeze_stages()

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            self.patch_embed.eval()
            for param in self.patch_embed.parameters():
                param.requires_grad = False
        if self.frozen_stages >= 2:
            self.pos_drop.eval()
            for i in range(self.frozen_stages - 1):
                level = self.levels[i]
                level.eval()
                for param in level.parameters():
                    param.requires_grad = False

    def init_weights(self, pretrained=None):
        pass

    def forward(self, x):
        features = self.forward_tokens(self.forward_embeddings(x))
        indices = (i for i in range(self.num_levels) if i in self.out_indices)
        return {f"res{i + 2}": feature for i, feature in zip(indices, features)}


@BACKBONE_REGISTRY.register()
class D2DiNAT(DiNAT, Backbone):
    def __init__(self, cfg, input_shape):
        embed_dim = cfg.MODEL.DINAT.EMBED_DIM
        depths = cfg.MODEL.DINAT.DEPTHS
        num_heads = cfg.MODEL.DINAT.NUM_HEADS
        kernel_size = cfg.MODEL.DINAT.KERNEL_SIZE
        dilations = cfg.MODEL.DINAT.DILATIONS
        mlp_ratio = cfg.MODEL.DINAT.MLP_RATIO
        qkv_bias = cfg.MODEL.DINAT.QKV_BIAS
        qk_scale = cfg.MODEL.DINAT.QK_SCALE
        drop_rate = cfg.MODEL.DINAT.DROP_RATE
        attn_drop_rate = cfg.MODEL.DINAT.ATTN_DROP_RATE
        drop_path_rate = cfg.MODEL.DINAT.DROP_PATH_RATE
        norm_layer = nn.LayerNorm

        super().__init__(
            in_chans=3,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            kernel_size=kernel_size,
            dilations=dilations,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            norm_layer=norm_layer,
        )

        self._out_features = cfg.MODEL.DINAT.OUT_FEATURES

        self._out_feature_strides = {
            "res2": 4,
            "res3": 8,
            "res4": 16,
            "res5": 32,
        }
        self._out_feature_channels = {
            "res2": self.num_features[0],
            "res3": self.num_features[1],
            "res4": self.num_features[2],
            "res5": self.num_features[3],
        }

    def forward(self, x):
        """
        Args:
            x: Tensor of shape (N,C,H,W). H, W must be a multiple of ``self.size_divisibility``.
        Returns:
            dict[str->Tensor]: names and the corresponding features
        """
        assert (
            x.dim() == 4
        ), f"DiNAT takes an input of shape (N, C, H, W). Got {x.shape} instead!"
        outputs = {}
        y = super().forward(x)
        for k in y.keys():
            if k in self._out_features:
                outputs[k] = y[k]
        return outputs

    def output_shape(self):
        return {
            name: ShapeSpec(
                channels=self._out_feature_channels[name],
                stride=self._out_feature_strides[name],
            )
            for name in self._out_features
        }

    @property
    def size_divisibility(self):
        return 32
