#!/usr/bin/env bash
# Copyright Ross Wightman (https://github.com/rwightman)

if [ "$#" -eq 0 ]; then
    echo "Usage: bash classification/dist_train.sh <num_gpus> [training args...]" >&2
    exit 2
fi

NUM_PROC="$1"
shift
exec torchrun --standalone --nproc-per-node="$NUM_PROC" --module classification.train "$@"
