#!/bin/bash
# gijs/avqa-processed
OUT_DIR=exp/model_hf_new
MODEL_NP=/workspace_yuekai/HF/Qwen2-Audio-7B-Instruct
HF_DATASET_PATH=/workspace_yuekai/HF/avqa-processed

# GPU_NUM=$(nvidia-smi -L | wc -l)
GPU_NUM=8
NODE_NUM=1
NODE_RANK=0
MASTER_ADDR="127.0.0.1"
MASTER_PORT=32778

# export DEBUG_MODE=true
# export LOG_PATH=grpo_hf.log

torchrun --nproc_per_node=${GPU_NUM} \
    --nnodes=${NODE_NUM} \
    --node-rank=${NODE_RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    src/train.py \
    --config_path conf/ds_zero3.json \
    --model_name_or_path ${MODEL_NP} \
    --out_dir ${OUT_DIR} \
    --hf_dataset_path ${HF_DATASET_PATH} \
    --use_wandb true || exit 1
