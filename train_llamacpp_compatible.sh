#!/bin/bash
#
# Training script for llama.cpp-compatible nanoVLM
#
# This trains a simplified version of nanoVLM that works with llama.cpp
# by using single <image> token instead of complex grid position tokens.
#

# Step 1: Backup original files
echo "Backing up original config files..."
cp models/config.py models/config_original.py.bak
cp data/processors.py data/processors_original.py.bak

# Step 2: Use llama.cpp-compatible configs
echo "Using llama.cpp-compatible configs..."
cp models/config_llamacpp.py models/config.py
cp data/processors_llamacpp.py data/processors.py

# Step 3: Train the model
echo "Starting training..."
python train.py \
  --vlm_config models/config.py \
  --train_config models/config.py \
  --resume_from_vlm_checkpoint false \
  --max_training_steps 50000 \
  --batch_size 4 \
  --gradient_accumulation_steps 4 \
  --eval_interval 1000 \
  --wandb_entity "your-entity" \
  --log_wandb true

# Step 4: Restore original configs
echo "Restoring original config files..."
mv models/config_original.py.bak models/config.py
mv data/processors_original.py.bak data/processors.py

echo "Training complete!"
echo "Check checkpoints/ for the llama.cpp-compatible model"

