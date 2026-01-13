#!/bin/bash

PROMPT_FILE="/home/gilio/LTX-Video/make_prompt/master_index.json"
SAVE_DIR="/mnt/new_groups/azencot_group/LTX-video/video/"
PIPELINE_CONFIG="configs/ltxv-13b-0.9.7-distilled.yaml"
HEIGHT=704
WIDTH=1216
FRAMES=75

START_ID=18001
END_ID=19000

mkdir -p "$SAVE_DIR"

total=$(jq length "$PROMPT_FILE")
echo "?? Total prompts in JSON: $total"
mkdir -p "$SAVE_DIR"

total=$(jq length "$PROMPT_FILE")
echo "Total prompts in JSON: $total"

for ((i=0; i<total; i++)); do
  id=$(jq -r ".[$i].id" "$PROMPT_FILE")
  if (( id < START_ID || id > END_ID )); then
    continue
  fi

  prompt=$(jq -r ".[$i].prompt" "$PROMPT_FILE")
  

  seed=$(jq -r ".[$i].seed" "$PROMPT_FILE")

  if [[ -z "$prompt" || "$prompt" == "null" || -z "$id" || "$id" == "null" ]]; then
    echo " [SKIP] Invalid prompt or id at index $i"
    continue
  fi

  echo ">>> [ID=$id] Generating with SEED=$seed"
  echo "    Prompt: \"$prompt\""

  python inference.py \
    --prompt "$prompt" \
    --id "$id" \
    --pipeline_config "$PIPELINE_CONFIG" \
    --height $HEIGHT \
    --width $WIDTH \
    --num_frames $FRAMES \
    --num_inference_steps 8 \
    --seed $seed \
    --image_cond_noise_scale 0.15 \
    --output_path "$SAVE_DIR" 
done