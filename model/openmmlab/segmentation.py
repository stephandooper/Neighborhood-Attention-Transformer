"""Register the shared backbones with MMSegmentation."""

from mmseg.models.builder import BACKBONES

from .backbones import register_backbones

register_backbones(BACKBONES)
