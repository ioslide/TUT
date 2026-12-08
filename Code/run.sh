#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
METHODS="${METHODS:-TUT}"
ORDERS="${ORDERS:-0}"
ROUNDS="${ROUNDS:-15}"
BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-4}"
NUM_EX="${NUM_EX:-5000}"
DATA_DIR="${DATA_DIR:-./data}"
SEED="${SEED:-0}"

export CUDA_VISIBLE_DEVICES

for method in ${METHODS}; do
    for order in ${ORDERS}; do
        "${PYTHON_BIN}" L-CS.py \
            -acfg "configs/adapter/imagenet/${method}.yaml" \
            -dcfg configs/dataset/imagenet.yaml \
            -ocfg "configs/order/imagenet/${order}.yaml" \
            -mcfg configs/models/resnet50.yaml \
            DATA_DIR "${DATA_DIR}" \
            SEED "${SEED}" \
            TEST.ROUNDS "${ROUNDS}" \
            TEST.BATCH_SIZE "${BATCH_SIZE}" \
            TEST.NUM_WORKERS "${NUM_WORKERS}" \
            CORRUPTION.NUM_EX "${NUM_EX}"
    done
done
