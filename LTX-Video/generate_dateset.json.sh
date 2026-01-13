#!/bin/bash

PROMPT_FILE="/home/gilio/LTX-Video/make_prompt/recovery_queue.json"
SAVE_DIR="/mnt/new_groups/azencot_group/LTX-video/video/"
PIPELINE_CONFIG="configs/ltxv-13b-0.9.7-distilled.yaml"
HEIGHT=704
WIDTH=1216
FRAMES=75


START_ID=14723
END_ID=18244

mkdir -p "$SAVE_DIR"

echo ">>> Starting Batch Inference"
echo "    JSON File: $PROMPT_FILE"
echo "    Range: ID $START_ID to $END_ID"
echo "    Output Dir: $SAVE_DIR"


python /home/gilio/LTX-Video/inference_last.py \
    --json_file "$PROMPT_FILE" \
    --start_id "$START_ID" \
    --end_id "$END_ID" \
    --pipeline_config "$PIPELINE_CONFIG" \
    --height "$HEIGHT" \
    --width "$WIDTH" \
    --num_frames "$FRAMES" \
    --num_inference_steps 8 \
    --image_cond_noise_scale 0.15 \
    --output_path "$SAVE_DIR"

echo ">>> Batch Inference Complete."