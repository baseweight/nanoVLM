#!/bin/bash
set -e

###############################################################################
# RunPod H200 Setup Script for nanoVLM Fine-tuning
#
# This script sets up a fresh RunPod instance with everything needed to
# fine-tune nanoVLM for llama.cpp compatibility.
#
# Usage:
#   1. Start RunPod H200 instance
#   2. Upload this script or clone the repo
#   3. Run: bash runpod_setup.sh
#   4. Follow prompts for HuggingFace and Wandb login
#   5. Script automatically starts fine-tuning
###############################################################################

echo "=================================================="
echo "RunPod H200 Setup for nanoVLM Fine-tuning"
echo "=================================================="
echo ""

# Check GPU
if ! nvidia-smi &> /dev/null; then
    echo "ERROR: nvidia-smi not found! Are you on a GPU instance?"
    exit 1
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
GPU_MEMORY=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1)
echo "Detected GPU: ${GPU_NAME} (${GPU_MEMORY} MB)"
echo ""

###############################################################################
# Step 1: Clone repository
###############################################################################
echo "[Step 1/5] Cloning nanoVLM repository..."

if [ ! -d "nanoVLM" ]; then
    echo "  Cloning from GitHub..."
    git clone https://github.com/huggingface/nanoVLM.git
    cd nanoVLM
else
    echo "  Repository already exists, updating..."
    cd nanoVLM
    git pull origin main
fi

echo "  ✓ Repository ready"
echo ""

###############################################################################
# Step 2: Install dependencies
###############################################################################
echo "[Step 2/5] Installing dependencies..."

echo "  Upgrading pip..."
pip install --upgrade pip -q

echo "  Installing PyTorch dependencies..."
pip install torch torchvision numpy -q

echo "  Installing HuggingFace libraries..."
pip install datasets huggingface-hub transformers safetensors -q

echo "  Installing utilities..."
pip install pillow einops -q

echo "  Installing Wandb for experiment tracking..."
pip install wandb -q

echo "  ✓ All dependencies installed"
echo ""

###############################################################################
# Step 3: Login to HuggingFace (REQUIRED)
###############################################################################
echo "[Step 3/5] HuggingFace Authentication (REQUIRED)"
echo ""
echo "You need a HuggingFace account to:"
echo "  - Download the base nanoVLM-230M model"
echo "  - Upload your fine-tuned model"
echo ""
echo "Get your token from: https://huggingface.co/settings/tokens"
echo "  (Make sure it has 'write' permissions)"
echo ""

# Check if already logged in
if huggingface-cli whoami &> /dev/null 2>&1; then
    HF_USER=$(huggingface-cli whoami 2>/dev/null | head -n 1)
    echo "Already logged into HuggingFace as: ${HF_USER}"
    read -p "Continue with this account? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Please login with your preferred account:"
        huggingface-cli login
    fi
else
    echo "Please login to HuggingFace:"
    huggingface-cli login
fi

# Verify login
if ! huggingface-cli whoami &> /dev/null 2>&1; then
    echo "ERROR: HuggingFace login failed!"
    exit 1
fi

HF_USER=$(huggingface-cli whoami 2>/dev/null | head -n 1)
echo "  ✓ Logged in as: ${HF_USER}"
echo ""

###############################################################################
# Step 4: Login to Wandb (for experiment tracking)
###############################################################################
echo "[Step 4/5] Wandb Authentication (for tracking)"
echo ""
echo "Wandb will track your training progress, loss curves, and metrics."
echo "Free tier includes unlimited personal projects!"
echo ""
echo "Get your API key from: https://wandb.ai/authorize"
echo ""

# Check if already logged in
if wandb status &> /dev/null && ! wandb status 2>&1 | grep -q "not logged in"; then
    WANDB_USER=$(wandb status 2>&1 | grep "Logged in as" | sed 's/.*as //')
    echo "Already logged into Wandb as: ${WANDB_USER}"
    read -p "Continue with this account? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Please login with your preferred account:"
        wandb login
    fi
else
    echo "Please login to Wandb:"
    wandb login
fi

# Verify login
if wandb status &> /dev/null && ! wandb status 2>&1 | grep -q "not logged in"; then
    echo "  ✓ Logged into Wandb"
else
    echo "  ⚠️  Wandb login skipped - will run without tracking"
    export WANDB_MODE=offline
fi
echo ""

###############################################################################
# Step 5: Configure fine-tuning
###############################################################################
echo "[Step 5/5] Configuration"
echo ""

# Get model name
echo "Choose a name for your fine-tuned model."
echo "It will be uploaded to: ${HF_USER}/[model-name]"
echo ""
read -p "Model name [default: nanoVLM-230M-llamacpp]: " MODEL_NAME
MODEL_NAME=${MODEL_NAME:-nanoVLM-230M-llamacpp}
export HF_MODEL_NAME="${MODEL_NAME}"

echo ""
echo "Configuration summary:"
echo "  HuggingFace: ${HF_USER}"
echo "  Model name: ${MODEL_NAME}"
echo "  Upload to: ${HF_USER}/${MODEL_NAME}"
echo "  Wandb: $([ -z "$WANDB_MODE" ] && echo "enabled" || echo "offline")"
echo ""

read -p "Start fine-tuning now? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Setup complete! Run ./finetune_for_llamacpp.sh when ready."
    exit 0
fi

###############################################################################
# Launch fine-tuning
###############################################################################
echo ""
echo "=================================================="
echo "Starting Fine-tuning Pipeline"
echo "=================================================="
echo ""
echo "This will take approximately 3-4 hours on H200."
echo "You can monitor progress in:"
if [ -z "$WANDB_MODE" ]; then
    echo "  - Wandb dashboard (link will appear below)"
fi
echo "  - training.log (in real-time: tail -f training.log)"
echo ""
echo "Press Ctrl+C to abort (you have 5 seconds)..."
sleep 5

# Make script executable
chmod +x finetune_for_llamacpp.sh

# Run fine-tuning
./finetune_for_llamacpp.sh

echo ""
echo "=================================================="
echo "Setup and Fine-tuning Complete!"
echo "=================================================="
echo ""
echo "Your model has been uploaded to:"
echo "  https://huggingface.co/${HF_USER}/${MODEL_NAME}"
echo ""
echo "GGUF files are ready to use in llama.cpp!"
echo ""
