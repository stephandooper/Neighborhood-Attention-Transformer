# Semantic Segmentation

## Requirements
Python 3.8 is strongly recommended.
PyTorch version `1.11` is strongly recommended.
For ease of use, you can just set up a new environment and run the following:
```shell
pip3 install -r requirements-base.txt # Installs torch
pip3 install -r requirements.txt # Installs NATTEN, MMCV, MMSEG, and fvcore
```
This will install the recommended torch and torchvision, 
our PyTorch extension ([NATTEN](https://github.com/SHI-Labs/NATTEN)), 
MMCV, 
and all other dependencies.

Similar to and because of [classification](../classification/README.md), semantic segmentation also depends on `timm`, 
and `fvcore`. Semantic Segmentation experiments were conducted with [mmsegmentation](https://github.com/open-mmlab/mmsegmentation/).
Additionally, they depend on our extension, [NATTEN](https://github.com/SHI-Labs/NATTEN), which you can install 
[by referring to our website](https://www.shi-labs.com/natten/). 
The following are the recommended versions of these libraries and are strongly encouraged for reproducibility and speed:
```shell
torch==1.11.0+cu113
torchvision==0.12.0+cu113

mmcv-full==1.4.8 # Wheels: https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html

natten==0.14.2+torch111cu113 # Wheels: http://www.shi-labs.com/natten/wheels/cu113/torch1.11/index.html

mmsegmentation==0.20.2
timm==0.5.0
fvcore==0.1.5.post20220305
```

From the repository root, run `export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"`
in the same shell before changing into `segmentation/` to run the task commands.

## Training and checkpoints

The model pages below list the training commands and configs used for ADE20K.
Run those commands from `segmentation/`.

The training configs set `model.backbone.init_cfg.checkpoint` to an ImageNet
classification checkpoint. MMCV loads matching weights
into the backbone, and the segmentor initializes its own decode heads. To use
a local classification checkpoint, pass
`--cfg-options model.backbone.init_cfg.checkpoint=/path/to/imagenet-checkpoint.pth`
to the training command. Use `--resume-from` with a segmentation training
checkpoint to resume training, or pass a trained segmentation checkpoint to
`dist_test.sh` for evaluation.

## Models

* [Neighborhood Attention Transformer (NAT)](NAT.md)

* [Dilated Neighborhood Attention Transformer (DiNAT)](DiNAT.md)
