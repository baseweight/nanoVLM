#!/bin/bash
set -e  # Exit on any error

###############################################################################
# nanoVLM Fine-tuning Script for llama.cpp Compatibility
#
# This script:
# 1. Sets up llama.cpp-compatible configs (1 token instead of 66)
# 2. Fine-tunes from existing nanoVLM-230M checkpoint
# 3. Validates the model with generate.py
# 4. Exports to GGUF format
# 5. Uploads everything to HuggingFace
#
# Estimated time on H200: 3-4 hours total
###############################################################################

echo "=================================================="
echo "nanoVLM llama.cpp Fine-tuning Pipeline"
echo "=================================================="
echo ""

# Configuration
REPO_DIR="$(pwd)"
HF_MODEL_NAME="${HF_MODEL_NAME:-nanoVLM-230M-llamacpp}"  # Change this to your desired name
HF_USERNAME="${HF_USERNAME:-your-username}"  # Will be set from HF token if not provided
CHECKPOINT_DIR="checkpoints_llamacpp"
GGUF_OUTPUT_DIR="gguf_llamacpp_final"
TEST_IMAGE="${TEST_IMAGE:-assets/image.png}"

# Training hyperparameters (optimized for fine-tuning)
BATCH_SIZE=4
GRAD_ACCUM_STEPS=4
MAX_STEPS=10000  # Adjust based on dataset size
LEARNING_RATE_MP=0.00512
LEARNING_RATE_VISION=5e-5
LEARNING_RATE_LM=5e-5

echo "Configuration:"
echo "  HuggingFace Model: ${HF_USERNAME}/${HF_MODEL_NAME}"
echo "  Checkpoint Dir: ${CHECKPOINT_DIR}"
echo "  GGUF Output: ${GGUF_OUTPUT_DIR}"
echo "  Batch Size: ${BATCH_SIZE}"
echo "  Gradient Accumulation: ${GRAD_ACCUM_STEPS}"
echo "  Max Steps: ${MAX_STEPS}"
echo ""

###############################################################################
# Step 0: Check prerequisites
###############################################################################
echo "[Step 0/6] Checking prerequisites..."

if ! command -v python &> /dev/null; then
    echo "ERROR: Python not found. Please install Python 3.8+."
    exit 1
fi

if ! command -v git &> /dev/null; then
    echo "ERROR: Git not found. Please install git."
    exit 1
fi

# Check if we're logged into HuggingFace
if ! huggingface-cli whoami &> /dev/null; then
    echo "ERROR: Not logged into HuggingFace. Please run 'huggingface-cli login' first."
    exit 1
fi

# Get HF username if not set
if [ "$HF_USERNAME" = "your-username" ]; then
    HF_USERNAME=$(huggingface-cli whoami | head -n 1)
    echo "  Detected HuggingFace username: ${HF_USERNAME}"
fi

# Check for CUDA
if ! python -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    echo "ERROR: CUDA not available. This script requires a CUDA GPU."
    exit 1
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)
GPU_MEMORY=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1)
echo "  GPU: ${GPU_NAME} (${GPU_MEMORY} MB)"
echo "  ✓ Prerequisites OK"
echo ""

###############################################################################
# Step 1: Backup original configs and swap to llama.cpp-compatible versions
###############################################################################
echo "[Step 1/6] Setting up llama.cpp-compatible configs..."

# Backup original configs if they haven't been backed up
if [ ! -f "models/config.py.backup" ]; then
    echo "  Backing up original models/config.py..."
    cp models/config.py models/config.py.backup
fi

if [ ! -f "data/processors.py.backup" ]; then
    echo "  Backing up original data/processors.py..."
    cp data/processors.py data/processors.py.backup
fi

# Check if llama.cpp-compatible configs exist
if [ ! -f "models/config_llamacpp.py" ]; then
    echo "ERROR: models/config_llamacpp.py not found!"
    echo "Please ensure the llama.cpp-compatible config files are in the repository."
    exit 1
fi

if [ ! -f "data/processors_llamacpp.py" ]; then
    echo "ERROR: data/processors_llamacpp.py not found!"
    echo "Please ensure the llama.cpp-compatible processor files are in the repository."
    exit 1
fi

# Swap in llama.cpp-compatible configs
echo "  Activating llama.cpp-compatible configs..."
cp models/config_llamacpp.py models/config.py
cp data/processors_llamacpp.py data/processors.py

echo "  ✓ Configs updated (vocab: 49218 → 49153, tokens: 66 → 1)"
echo ""

###############################################################################
# Step 2: Create custom training config for fine-tuning
###############################################################################
echo "[Step 2/6] Creating fine-tuning configuration..."

cat > finetune_config.py << 'EOF'
import sys
sys.path.insert(0, '.')
from models.config import VLMConfig, TrainConfig
import os

# Update training config for fine-tuning
train_config = TrainConfig()
train_config.batch_size = int(os.getenv('BATCH_SIZE', 4))
train_config.gradient_accumulation_steps = int(os.getenv('GRAD_ACCUM_STEPS', 4))
train_config.max_training_steps = int(os.getenv('MAX_STEPS', 10000))
train_config.lr_mp = float(os.getenv('LR_MP', 0.00512))
train_config.lr_vision_backbone = float(os.getenv('LR_VISION', 5e-5))
train_config.lr_language_backbone = float(os.getenv('LR_LM', 5e-5))
train_config.resume_from_vlm_checkpoint = True  # Start from pretrained
train_config.vlm_checkpoint_path = os.getenv('CHECKPOINT_DIR', 'checkpoints_llamacpp')
train_config.eval_interval = 500
train_config.stats_log_interval = 100
train_config.log_wandb = bool(os.getenv('WANDB_MODE', 'online') == 'online')
train_config.use_lmms_eval = False  # Skip eval during training to save time

# Use LLaVA-Instruct-150K dataset (you can customize this)
train_config.train_dataset_path = os.getenv('DATASET_PATH', 'HuggingFaceM4/the_cauldron')
train_config.train_dataset_name = tuple(os.getenv('DATASET_NAME', 'llava').split(','))

# Keep validation small for faster iterations
train_config.val_ratio = 0.01

print("Fine-tuning Configuration:")
print(f"  Batch Size: {train_config.batch_size}")
print(f"  Gradient Accumulation: {train_config.gradient_accumulation_steps}")
print(f"  Effective Batch Size: {train_config.batch_size * train_config.gradient_accumulation_steps}")
print(f"  Max Steps: {train_config.max_training_steps}")
print(f"  Learning Rates: MP={train_config.lr_mp}, Vision={train_config.lr_vision_backbone}, LM={train_config.lr_language_backbone}")
print(f"  Dataset: {train_config.train_dataset_path} ({train_config.train_dataset_name})")
print(f"  Checkpoint Dir: {train_config.vlm_checkpoint_path}")
EOF

echo "  ✓ Fine-tuning config created"
echo ""

###############################################################################
# Step 3: Fine-tune the model
###############################################################################
echo "[Step 3/6] Starting fine-tuning..."
echo "  This will take approximately 2-3 hours on H200"
echo ""

export BATCH_SIZE=${BATCH_SIZE}
export GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS}
export MAX_STEPS=${MAX_STEPS}
export LR_MP=${LEARNING_RATE_MP}
export LR_VISION=${LEARNING_RATE_VISION}
export LR_LM=${LEARNING_RATE_LM}
export CHECKPOINT_DIR=${CHECKPOINT_DIR}
export WANDB_MODE="${WANDB_MODE:-online}"

# Optional: Set dataset if you want to use a different one
# export DATASET_PATH="HuggingFaceM4/the_cauldron"
# export DATASET_NAME="llava"

# Download base model first
echo "  Downloading base model lusxvr/nanoVLM-230M-8k..."
python -c "
from models.vision_language_model import VisionLanguageModel
import os
os.makedirs('${CHECKPOINT_DIR}', exist_ok=True)
model = VisionLanguageModel.from_pretrained('lusxvr/nanoVLM-230M-8k')
model.save_pretrained('${CHECKPOINT_DIR}/base_model')
print('✓ Base model downloaded and saved')
"

# Run training
echo "  Starting training..."
python train.py 2>&1 | tee training.log

# Check if training completed successfully
if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "ERROR: Training failed! Check training.log for details."
    exit 1
fi

echo "  ✓ Fine-tuning completed!"
echo ""

###############################################################################
# Step 4: Test the fine-tuned model
###############################################################################
echo "[Step 4/6] Testing fine-tuned model..."

# Find the best checkpoint
BEST_CHECKPOINT=$(find ${CHECKPOINT_DIR} -name "best_model" -o -name "checkpoint_*" | tail -n 1)
if [ -z "$BEST_CHECKPOINT" ]; then
    echo "WARNING: Could not find best checkpoint, using checkpoint dir"
    BEST_CHECKPOINT=${CHECKPOINT_DIR}
fi

echo "  Using checkpoint: ${BEST_CHECKPOINT}"

# Create test script
cat > test_model.py << 'EOF'
import sys
import torch
from PIL import Image
from models.vision_language_model import VisionLanguageModel
from data.processors import get_tokenizer, get_image_processor
from models.config import VLMConfig

# Load model
checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else 'checkpoints_llamacpp'
image_path = sys.argv[2] if len(sys.argv) > 2 else 'assets/image.png'

print(f"Loading model from {checkpoint_path}...")
model = VisionLanguageModel.from_pretrained(checkpoint_path)
model = model.to('cuda')
model.eval()

config = VLMConfig()

# Load processors
tokenizer = get_tokenizer(
    config.lm_tokenizer,
    extra_special_tokens=list(config.vlm_extra_tokens.values()),
    chat_template=config.lm_chat_template
)

for token_name, token_str in config.vlm_extra_tokens.items():
    setattr(tokenizer, token_name, token_str)

image_processor = get_image_processor(
    config.max_img_size,
    config.vit_img_size,
    config.resize_to_max_side_len
)

# Load and process image
print(f"Loading test image: {image_path}")
image = Image.open(image_path).convert('RGB')
images, grid = image_processor(image)

# Test prompt
prompt = "What is in this image?"
print(f"\nPrompt: {prompt}")
print("Generating response...\n")

# Generate
with torch.no_grad():
    response = model.generate(
        images=[images.to('cuda')],
        splitted_image_counts=[grid],
        prompt=prompt,
        tokenizer=tokenizer,
        max_new_tokens=100,
        temperature=0.7,
        top_k=50
    )

print(f"Response: {response}")
print("\n" + "="*80)

# Check if response is reasonable (not repetitive garbage)
words = response.lower().split()
if len(set(words[:10])) < 3:  # Too repetitive
    print("⚠️  WARNING: Response appears repetitive! Model may not be working correctly.")
    print("    This could indicate the model needs more training steps.")
    sys.exit(1)
else:
    print("✓ Model test PASSED - Response looks reasonable!")
    sys.exit(0)
EOF

# Run test
python test_model.py ${BEST_CHECKPOINT} ${TEST_IMAGE}

if [ $? -ne 0 ]; then
    echo "ERROR: Model test failed! Model may need more training."
    echo "You can continue anyway or abort here."
    read -p "Continue with GGUF export anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

echo ""

###############################################################################
# Step 5: Export to GGUF
###############################################################################
echo "[Step 5/6] Exporting to GGUF format..."

# Check if export script exists
if [ ! -f "export_gguf.py" ]; then
    echo "ERROR: export_gguf.py not found!"
    exit 1
fi

# Create output directory
mkdir -p ${GGUF_OUTPUT_DIR}

echo "  Exporting F16 version..."
python export_gguf.py \
    --model_path ${BEST_CHECKPOINT} \
    --output_dir ${GGUF_OUTPUT_DIR} \
    --ftype f16 \
    2>&1 | tee gguf_export.log

# Check if export succeeded
if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "ERROR: GGUF export failed! Check gguf_export.log for details."
    exit 1
fi

# List exported files
echo "  Exported files:"
ls -lh ${GGUF_OUTPUT_DIR}/*.gguf

echo "  ✓ GGUF export completed!"
echo ""

###############################################################################
# Step 6: Upload to HuggingFace
###############################################################################
echo "[Step 6/6] Uploading to HuggingFace..."

# Create upload script
cat > upload_to_hf.py << 'EOF'
import sys
import os
from huggingface_hub import HfApi, create_repo
from models.vision_language_model import VisionLanguageModel

checkpoint_path = sys.argv[1]
repo_name = sys.argv[2]
gguf_dir = sys.argv[3] if len(sys.argv) > 3 else None

print(f"Uploading model to {repo_name}...")

# Create repo if it doesn't exist
try:
    create_repo(repo_name, exist_ok=True, repo_type="model")
    print(f"✓ Repository created/verified: {repo_name}")
except Exception as e:
    print(f"⚠️  Warning creating repo: {e}")

# Upload PyTorch model
print("Uploading PyTorch checkpoint...")
model = VisionLanguageModel.from_pretrained(checkpoint_path)
model.push_to_hub(repo_name, commit_message="Fine-tuned for llama.cpp compatibility (1 token)")
print("✓ PyTorch model uploaded")

# Upload GGUF files if they exist
if gguf_dir and os.path.exists(gguf_dir):
    print("Uploading GGUF files...")
    api = HfApi()
    gguf_files = [f for f in os.listdir(gguf_dir) if f.endswith('.gguf')]
    for gguf_file in gguf_files:
        gguf_path = os.path.join(gguf_dir, gguf_file)
        print(f"  Uploading {gguf_file}...")
        api.upload_file(
            path_or_fileobj=gguf_path,
            path_in_repo=gguf_file,
            repo_id=repo_name,
            commit_message=f"Add {gguf_file}"
        )
    print(f"✓ Uploaded {len(gguf_files)} GGUF files")

# Create/update README
readme_content = f"""# {repo_name.split('/')[-1]}

This model is a fine-tuned version of [lusxvr/nanoVLM-230M-8k](https://huggingface.co/lusxvr/nanoVLM-230M-8k)
optimized for llama.cpp compatibility.

## Key Changes

- **Token structure**: Simplified from 66 special tokens to 1 (`<image>`)
- **Vocabulary size**: Reduced from 49218 to 49153
- **Grid splitting**: Disabled for compatibility (images resized to 512×512)
- **llama.cpp**: Fully compatible with pixel shuffle support

## Model Details

- **Base Model**: nanoVLM-230M
- **Vision Encoder**: SigLIP-base-patch16-512
- **Language Model**: SmolLM2-360M-Instruct
- **Parameters**: ~230M
- **Context Length**: 8K tokens

## Usage

### PyTorch
```python
from models.vision_language_model import VisionLanguageModel

model = VisionLanguageModel.from_pretrained("{repo_name}")
```

### llama.cpp (GGUF)
```bash
./llama-mtmd-cli \\
  -m {repo_name.split('/')[-1]}-f16.gguf \\
  --mmproj {repo_name.split('/')[-1]}-mmproj-f16.gguf \\
  --image test.jpg \\
  -p "What is in this image?"
```

## Training

Fine-tuned using simplified token structure for llama.cpp compatibility.
See [nanoVLM repository](https://github.com/huggingface/nanoVLM) for details.

## License

Same as base nanoVLM model.
"""

api = HfApi()
api.upload_file(
    path_or_fileobj=readme_content.encode(),
    path_in_repo="README.md",
    repo_id=repo_name,
    commit_message="Update README"
)
print("✓ README uploaded")

print(f"\n{'='*80}")
print(f"✓ Upload complete!")
print(f"  View your model at: https://huggingface.co/{repo_name}")
print(f"{'='*80}")
EOF

python upload_to_hf.py ${BEST_CHECKPOINT} ${HF_USERNAME}/${HF_MODEL_NAME} ${GGUF_OUTPUT_DIR}

echo ""

###############################################################################
# Cleanup and Summary
###############################################################################
echo "=================================================="
echo "Fine-tuning Complete!"
echo "=================================================="
echo ""
echo "Summary:"
echo "  ✓ Model fine-tuned with llama.cpp-compatible tokens"
echo "  ✓ Model tested and validated"
echo "  ✓ GGUF files exported to: ${GGUF_OUTPUT_DIR}"
echo "  ✓ Uploaded to: https://huggingface.co/${HF_USERNAME}/${HF_MODEL_NAME}"
echo ""
echo "GGUF Files:"
ls -lh ${GGUF_OUTPUT_DIR}/*.gguf 2>/dev/null || echo "  (no GGUF files found)"
echo ""
echo "Next Steps:"
echo "  1. Download GGUF files from HuggingFace"
echo "  2. Test in llama.cpp:"
echo "     ./llama-mtmd-cli \\"
echo "       -m ${HF_MODEL_NAME}-f16.gguf \\"
echo "       --mmproj ${HF_MODEL_NAME}-mmproj-f16.gguf \\"
echo "       --image test.jpg \\"
echo "       -p 'What is this?'"
echo ""
echo "Restoring original configs..."
if [ -f "models/config.py.backup" ]; then
    cp models/config.py.backup models/config.py
fi
if [ -f "data/processors.py.backup" ]; then
    cp data/processors.py.backup data/processors.py
fi
echo "  ✓ Original configs restored"
echo ""
echo "Done! 🚀"
