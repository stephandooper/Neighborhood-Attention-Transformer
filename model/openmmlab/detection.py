"""Register the shared backbones with MMDetection."""

from mmdet.models.builder import BACKBONES

from .backbones import register_backbones

register_backbones(BACKBONES)
