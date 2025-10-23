# Fine-tuning nanoVLM for llama.cpp - Quick Guide

## Overview

This guide uses the automated `finetune_for_llamacpp.sh` script that handles everything:
1. ✅ Swaps to llama.cpp-compatible configs (1 token instead of 66)
2. ✅ Fine-tunes from nanoVLM-230M checkpoint
3. ✅ Tests the model with generate.py
4. ✅ Exports to GGUF format
5. ✅ Uploads to HuggingFace

**Estimated time on H200: 3-4 hours**

---

## Prerequisites

1. **HuggingFace account** with write access
2. **GPU with 16GB+ VRAM** (H100/H200 recommended)
3. **50GB+ free disk space**
4. **Python 3.8+** with PyTorch + CUDA

---

## Quick Start

### 1. Login to HuggingFace

```bash
huggingface-cli login
# Paste your token (get from https://huggingface.co/settings/tokens)
```

### 2. (Optional) Login to Weights & Biases

```bash
wandb login
# Or disable: export WANDB_MODE=offline
```

### 3. Configure and Run

```bash
cd /path/to/nanoVLM

# Set your HuggingFace username (auto-detected if not set)
export HF_USERNAME="your-username"

# Set model name (will be uploaded as username/model-name)
export HF_MODEL_NAME="nanoVLM-230M-llamacpp"

# Run the complete pipeline
./finetune_for_llamacpp.sh
```

### 4. Monitor Progress

The script will output progress at each step:
- `[Step 1/6]` - Setting up configs
- `[Step 2/6]` - Creating training config
- `[Step 3/6]` - **Fine-tuning (2-3 hours)**
- `[Step 4/6]` - Testing model
- `[Step 5/6]` - Exporting to GGUF
- `[Step 6/6]` - Uploading to HuggingFace

---

## Customization

### Change Training Parameters

Edit these environment variables before running:

```bash
# Training hyperparameters
export BATCH_SIZE=4                # Increase if you have more VRAM
export GRAD_ACCUM_STEPS=4         # Effective batch = BATCH_SIZE × GRAD_ACCUM_STEPS
export MAX_STEPS=10000            # Number of training steps
export LEARNING_RATE_MP=0.00512   # Projector learning rate
export LEARNING_RATE_VISION=5e-5  # Vision encoder learning rate
export LEARNING_RATE_LM=5e-5      # Language model learning rate

# Run script
./finetune_for_llamacpp.sh
```

### Use a Different Dataset

```bash
# Use specific dataset from The Cauldron
export DATASET_PATH="HuggingFaceM4/the_cauldron"
export DATASET_NAME="llava,sharegpt4v"  # Comma-separated

# Or use a different dataset entirely
export DATASET_PATH="your-org/your-dataset"
export DATASET_NAME="default"

./finetune_for_llamacpp.sh
```

### Change Test Image

```bash
export TEST_IMAGE="/path/to/your/test/image.jpg"
./finetune_for_llamacpp.sh
```

### Disable Wandb Logging

```bash
export WANDB_MODE=offline
./finetune_for_llamacpp.sh
```

---

## What the Script Does

### Step 1: Config Swap
- Backs up `models/config.py` and `data/processors.py`
- Copies `models/config_llamacpp.py` → `models/config.py`
- Copies `data/processors_llamacpp.py` → `data/processors.py`
- Result: Vocab changes from 49218 to 49153 (66 → 1 special token)

### Step 2: Training Setup
- Downloads base model `lusxvr/nanoVLM-230M-8k`
- Creates fine-tuning config with optimized hyperparameters
- Sets up checkpoint directory

### Step 3: Fine-tuning
- Loads pretrained weights
- Re-initializes token embeddings for new vocab size
- Fine-tunes on VQA dataset for ~10K steps
- Saves checkpoints to `checkpoints_llamacpp/`

### Step 4: Validation
- Loads best checkpoint
- Runs generate.py with test image
- Checks if output is reasonable (not repetitive garbage)
- Fails if model produces "Champions Champions..." style output

### Step 5: GGUF Export
- Exports language model to F16 GGUF
- Exports vision projector to F16 GGUF
- Saves to `gguf_llamacpp_final/`

### Step 6: Upload
- Creates HuggingFace repo (if doesn't exist)
- Uploads PyTorch checkpoint
- Uploads GGUF files
- Creates/updates README with usage instructions

---

## Output Files

After completion, you'll have:

```
checkpoints_llamacpp/
├── base_model/           # Downloaded base model
├── checkpoint_XXXX/      # Training checkpoints
└── best_model/           # Best checkpoint (used for export)

gguf_llamacpp_final/
├── nanovlm-f16.gguf          # Language model (GGUF F16)
└── nanovlm-mmproj-f16.gguf   # Vision projector (GGUF F16)

training.log              # Full training log
gguf_export.log          # GGUF export log
```

---

## Testing the GGUF Files

### Download from HuggingFace

```bash
huggingface-cli download your-username/nanoVLM-230M-llamacpp \
  --local-dir ./downloaded_model
```

### Test in llama.cpp

```bash
cd /path/to/llama.cpp

./build/bin/llama-mtmd-cli \
  -m /path/to/downloaded_model/nanovlm-f16.gguf \
  --mmproj /path/to/downloaded_model/nanovlm-mmproj-f16.gguf \
  --image test.jpg \
  -p "What is in this image?" \
  --chat-template vicuna
```

### Expected Output

```
System info: ...
Image loaded: 512x512
Processing image...
Generated 64 image tokens (pixel shuffle: 1024 → 64)

What is in this image?
This is a photograph of a cat sitting on the ground. The cat appears to be...
```

**If you see repetitive output like "Champions Champions...", the fine-tuning didn't work.**

---

## Troubleshooting

### Out of Memory (OOM)

Reduce batch size:
```bash
export BATCH_SIZE=2
export GRAD_ACCUM_STEPS=8  # Keep effective batch size = 16
./finetune_for_llamacpp.sh
```

### Training Taking Too Long

Reduce max steps:
```bash
export MAX_STEPS=5000
./finetune_for_llamacpp.sh
```

### Model Produces Garbage After Fine-tuning

The model needs more training steps or better data. Try:
```bash
export MAX_STEPS=20000
export DATASET_NAME="llava,sharegpt4v,textvqa"  # More diverse data
./finetune_for_llamacpp.sh
```

### GGUF Export Fails

Check that `export_gguf.py` exists and is compatible:
```bash
python export_gguf.py --help
```

### Upload Fails

Check HuggingFace login:
```bash
huggingface-cli whoami
huggingface-cli login --token YOUR_TOKEN
```

---

## Manual Steps (If Script Fails)

If the automated script fails at any step, you can run them manually:

### 1. Swap Configs
```bash
cp models/config_llamacpp.py models/config.py
cp data/processors_llamacpp.py data/processors.py
```

### 2. Download Base Model
```python
from models.vision_language_model import VisionLanguageModel
model = VisionLanguageModel.from_pretrained('lusxvr/nanoVLM-230M-8k')
model.save_pretrained('checkpoints_llamacpp/base_model')
```

### 3. Fine-tune
```bash
python train.py
```

### 4. Test
```bash
python generate.py --checkpoint checkpoints_llamacpp/best_model
```

### 5. Export
```bash
python export_gguf.py \
  --model_path checkpoints_llamacpp/best_model \
  --output_dir gguf_llamacpp_final \
  --ftype f16
```

### 6. Upload
```python
from models.vision_language_model import VisionLanguageModel
model = VisionLanguageModel.from_pretrained('checkpoints_llamacpp/best_model')
model.push_to_hub('your-username/nanoVLM-230M-llamacpp')
```

---

## Time Estimates

| Hardware | Fine-tuning (10K steps) | GGUF Export | Total |
|----------|-------------------------|-------------|-------|
| **H200** | 2-3 hours | 5-10 min | **2.5-3.5 hours** |
| **H100** | 2.5-4 hours | 5-10 min | **3-4.5 hours** |
| **A100 (40GB)** | 3-5 hours | 5-10 min | **3.5-5.5 hours** |
| **RTX 4090** | 4-6 hours | 10-15 min | **4.5-6.5 hours** |

**Fits in 6-hour window on H200/H100!** ✅

---

## Expected Results

After fine-tuning with simplified tokens:

### Before (Original nanoVLM in llama.cpp):
```
Input: <image> "What is this?"
Output: "Champions Champions Champions Champions..."
```

### After (Fine-tuned for llama.cpp):
```
Input: <image> "What is this?"
Output: "This is a photograph of a brown and white cat sitting on the ground..."
```

---

## Next Steps

1. **Test thoroughly** with various images
2. **Quantize** for smaller sizes:
   ```bash
   ./llama-quantize nanovlm-f16.gguf nanovlm-q4_k_m.gguf Q4_K_M
   ```
3. **Deploy** to mobile/edge devices
4. **Share** your results with the community!

---

## Support

If you encounter issues:
1. Check `training.log` and `gguf_export.log`
2. Open an issue at https://github.com/huggingface/nanoVLM/issues
3. Reference this guide and include error messages

---

**Happy fine-tuning!** 🚀
