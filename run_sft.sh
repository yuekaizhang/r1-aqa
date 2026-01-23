#!/bin/bash

OUT_DIR=exp/sft_model
MODEL_NP=/workspace_yuekai/HF/Qwen2-Audio-7B-Instruct
HF_DATASET_PATH=/workspace_yuekai/HF/avqa-processed
SFT_JSON_PATH=/workspace_yuekai/asr/r1-aqa/avqa_new.json

GPU_NUM=8
NODE_NUM=1
NODE_RANK=0
MASTER_ADDR="127.0.0.1"
MASTER_PORT=32779

torchrun --nproc_per_node=${GPU_NUM} \
    --nnodes=${NODE_NUM} \
    --node-rank=${NODE_RANK} \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    src/train_sft.py \
    --config_path conf/ds_zero3.json \
    --model_name_or_path ${MODEL_NP} \
    --out_dir ${OUT_DIR} \
    --hf_dataset_path ${HF_DATASET_PATH} \
    --sft_json_path ${SFT_JSON_PATH} \
    --learning_rate 1e-6 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --use_wandb false || exit 1
