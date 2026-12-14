"""Expose the shared feature backbones to MMCV's initialization lifecycle."""

from copy import deepcopy

from mmcv.runner import BaseModule

from ..feature_backbones import NAT as FeatureNAT
from ..feature_backbones import DiNAT_s as FeatureDiNAT_s


# The feature backbones call BaseModule through super() without wrapping their layers.
class NAT(FeatureNAT, BaseModule):
    def __init__(self, *args, init_cfg=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.init_cfg = deepcopy(init_cfg)


class DiNAT(NAT):
    """NAT with a per-block dilation schedule."""


class DiNAT_s(FeatureDiNAT_s, BaseModule):
    def __init__(self, *args, init_cfg=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.init_cfg = deepcopy(init_cfg)


def register_backbones(registry):
    for backbone in (NAT, DiNAT, DiNAT_s):
        registry.register_module(module=backbone)
