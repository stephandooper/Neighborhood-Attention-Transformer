"""
Dilated Neighborhood Attention Transformer.
https://arxiv.org/abs/2209.15001

DiNAT_s -- our alternative model.

This source code is licensed under the license found in the
LICENSE file in the root directory of this source tree.
"""
from timm.models.registry import register_model
from model.core import load_pretrained
from model.dinats import DiNAT_s

model_urls = {
    # ImageNet-1K
    "dinat_s_tiny_1k": "https://shi-labs.com/projects/dinat/checkpoints/imagenet1k/dinat_s_tiny_in1k_224.pth",
    "dinat_s_small_1k": "https://shi-labs.com/projects/dinat/checkpoints/imagenet1k/dinat_s_small_in1k_224.pth",
    "dinat_s_base_1k": "https://shi-labs.com/projects/dinat/checkpoints/imagenet1k/dinat_s_base_in1k_224.pth",
    "dinat_s_large_1k": "https://shi-labs.com/projects/dinat/checkpoints/imagenet1k/dinat_s_large_in1k_224.pth",
    "dinat_s_large_1k_384": "https://shi-labs.com/projects/dinat/checkpoints/imagenet1k/dinat_s_large_in1k_384.pth",
    # ImageNet-22K
    "dinat_s_large_21k": "https://shi-labs.com/projects/dinat/checkpoints/imagenet22k/dinat_s_large_in22k_224.pth",
}


@register_model
def dinat_s_tiny(pretrained=False, **kwargs):
    model = DiNAT_s(
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        embed_dim=96,
        mlp_ratio=4,
        drop_path_rate=0.2,
        kernel_size=7,
        dilations=[
            [1, 8],
            [1, 4],
            [1, 2, 1, 2, 1, 2],
            [1, 1],
        ],
        **kwargs
    )
    return load_pretrained(model, pretrained, model_urls, "dinat_s_tiny_1k")


@register_model
def dinat_s_small(pretrained=False, **kwargs):
    model = DiNAT_s(
        depths=[2, 2, 18, 2],
        num_heads=[3, 6, 12, 24],
        embed_dim=96,
        mlp_ratio=4,
        drop_path_rate=0.3,
        kernel_size=7,
        dilations=[
            [1, 8],
            [1, 4],
            [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
            [1, 1],
        ],
        **kwargs
    )
    return load_pretrained(model, pretrained, model_urls, "dinat_s_small_1k")


@register_model
def dinat_s_base(pretrained=False, **kwargs):
    model = DiNAT_s(
        depths=[2, 2, 18, 2],
        num_heads=[4, 8, 16, 32],
        embed_dim=128,
        mlp_ratio=4,
        drop_path_rate=0.5,
        kernel_size=7,
        dilations=[
            [1, 8],
            [1, 4],
            [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
            [1, 1],
        ],
        **kwargs
    )
    return load_pretrained(model, pretrained, model_urls, "dinat_s_base_1k")


@register_model
def dinat_s_large(pretrained=False, **kwargs):
    model = DiNAT_s(
        depths=[2, 2, 18, 2],
        num_heads=[6, 12, 24, 48],
        embed_dim=192,
        mlp_ratio=4,
        drop_path_rate=0.35,
        kernel_size=7,
        dilations=[
            [1, 8],
            [1, 4],
            [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
            [1, 1],
        ],
        **kwargs
    )
    return load_pretrained(model, pretrained, model_urls, "dinat_s_large_1k")


@register_model
def dinat_s_large_384(pretrained=False, **kwargs):
    model = DiNAT_s(
        depths=[2, 2, 18, 2],
        num_heads=[6, 12, 24, 48],
        embed_dim=192,
        mlp_ratio=4,
        drop_path_rate=0.35,
        kernel_size=7,
        dilations=[
            [1, 13],
            [1, 6],
            [1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3],
            [1, 1],
        ],
        **kwargs
    )
    return load_pretrained(model, pretrained, model_urls, "dinat_s_large_1k_384")


@register_model
def dinat_s_large_21k(pretrained=False, **kwargs):
    model = DiNAT_s(
        depths=[2, 2, 18, 2],
        num_heads=[6, 12, 24, 48],
        embed_dim=192,
        mlp_ratio=4,
        drop_path_rate=0.2,
        kernel_size=7,
        dilations=[
            [1, 8],
            [1, 4],
            [1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2],
            [1, 1],
        ],
        **kwargs
    )
    return load_pretrained(model, pretrained, model_urls, "dinat_s_large_21k")
