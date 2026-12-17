# Image Classification

## Training and validation

Use the [locked CUDA environment](../README.md#cuda-environment-with-uv) and run these commands from the repository root. The default ImageNet reader expects class folders inside `train/` and `val/` or `validation/`.

```bash
python -m classification.train -c classification/configs/rpb/nat_tiny.yml /path/to/ImageNet1k
bash classification/dist_train.sh 2 -c classification/configs/rpb/nat_tiny.yml /path/to/ImageNet1k
python -m classification.validate --model nat_tiny --pretrained /path/to/ImageNet1k
```

### Local ImageNet Parquet shards

Use `--dataset parquet` when the dataset directory contains the downloaded shards
directly. The default split names select `train-*.parquet` and
`validation-*.parquet` in that directory. The files need `image` and integer
`label` columns. The ImageNet Hugging Face shards use this format. Override the
names with `--train-split`, `--val-split`, or validation's `--split` if needed.

To check the shards before training, run these optional commands from the
repository root. Replace the path with your dataset directory:

```bash
python -c "from classification.parquet_dataset import ParquetImageDataset; d = ParquetImageDataset('/path/to/shards', 'train'); image, label = d[0]; print('train', len(d), image.size, label)"
python -c "from classification.parquet_dataset import ParquetImageDataset; d = ParquetImageDataset('/path/to/shards', 'validation'); image, label = d[0]; print('validation', len(d), image.size, label)"
```

Each command prints the split name, number of samples, first image dimensions,
and its label. The first run prepares the split's cache and can take time and
disk space. Training and validation also prepare the cache automatically if
needed.

Once the dataset is ready, run training or validation:

```bash
python -m classification.train -c classification/configs/rpb/nat_tiny.yml --dataset parquet /path/to/shards
bash classification/dist_train.sh 2 -c classification/configs/rpb/nat_tiny.yml --dataset parquet /path/to/shards
python -m classification.validate --model nat_tiny --checkpoint /path/to/checkpoint.pth --dataset parquet /path/to/shards
```

Hugging Face Datasets prepares a local Arrow cache from the Parquet files on
first use. Allow additional disk space for the prepared cache and time for this
initial step. Set `HF_DATASETS_CACHE=/path/to/cache` before running to choose its
location. Subsequent runs reuse the cache. Images are decoded as samples are read,
and the training sampler shuffles their indices each epoch. Distributed training
uses the existing distributed sampler.

The official ImageNet-1k dataset has separate train, validation and test splits.
Train on the training shards and measure accuracy using the labeled validation
shards. The official test labels are hidden, and the Hugging Face test split uses
`-1` for its labels, so it cannot be used for accuracy evaluation here. The
Parquet reader reports an error if it encounters an unlabeled sample. ImageNet
class IDs in the shards must match the model's output order, particularly when
evaluating an existing checkpoint.

`--count-flops` requires `fvcore` and the legacy `natten.flops` handler. The pinned modern NATTEN release does not provide that handler.

### RoPE training

RoPE presets are available for NAT, DiNAT, DiNAT-S, and isotropic NAT/DiNAT. They use the NATTEN `cutlass-fna` backend and enable model compilation by default. Available attention backends are `flex`, `cutlass-fna`, `hopper-fna`, `blackwell-fna`, and `natten-auto` (NATTEN automatic selection). RPB requires `flex`. In older configs, change `attention_backend: natten` to `attention_backend: cutlass-fna`. Use `--attention-backend flex` or `--no-compile` to override these settings. RPB presets default to FlexAttention; whole-model compilation is opt-in with `--compile`. Global-attention ViT-RPB has RPB presets only. Compilation cannot be combined with `--torchscript`.

```bash
python -m classification.train -c classification/configs/rope_axial/nat_tiny.yml --dataset parquet /path/to/shards
python -m classification.train -c classification/configs/rope_mixed/nat_tiny.yml --attention-backend flex --no-compile --dataset parquet /path/to/shards
```

For two GPUs with W&B logging:

```bash
torchrun --standalone --nproc-per-node=8 --module classification.train \
  -c classification/configs/rope_axial/nat_tiny.yml \
  --dataset parquet /data/imagenet/data/ \
  --log-wandb --project nat-imagenet
```

If standalone rendezvous hits a TCPStore hostname timeout in the same container, use static loopback rendezvous for workers sharing a network namespace. Choose a free port for each concurrent job; NCCL still handles gradient synchronization.

```bash
torchrun \
  --nnodes=1 --nproc-per-node=8 \
  --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29517 \
  --module classification.train \
  -c classification/configs/rope_axial/nat_tiny.yml \
  --dataset parquet /data/imagenet/data/ \
  --log-wandb --project nat-imagenet
```

Both RoPE variants accept streamed batches of complete images: the positional grid is computed per image. The Parquet loader uses an indexed cache. Incremental tiles and causal attention are not supported.

## Models

* [Neighborhood Attention Transformer (NAT)](NAT.md)

* [Dilated Neighborhood Attention Transformer (DiNAT)](DiNAT.md)

