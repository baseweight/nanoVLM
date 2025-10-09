# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**nanoVLM** is a minimal Vision-Language Model implementation in pure PyTorch (~750 lines of core code). It combines a Vision Transformer encoder (SigLIP-B/16) with a causal language model decoder (SmolLM2) via a modality projection layer. The goal is educational simplicity and readability, similar to Andrej Karpathy's nanoGPT.

**Key Architecture:**
- Vision Encoder: `models/vision_transformer.py` (~150 lines) - ViT-based image encoder
- Language Decoder: `models/language_model.py` (~250 lines) - Causal LM with rotary embeddings
- Modality Projector: `models/modality_projector.py` (~50 lines) - Projects vision features to language space via pixel shuffle
- VLM Integration: `models/vision_language_model.py` (~100 lines) - Combines all components
- Training Loop: `train.py` (~200 lines) - Simple training logic with DDP support

**Core Philosophy:**
- Pure PyTorch implementation (no `transformers.Trainer`, `accelerate`, or `deepspeed`)
- Dependencies like these will NOT be accepted in contributions
- Readability and educational value over optimization

## Common Commands

### Environment Setup
```bash
# Using uv (recommended)
uv init --bare --python 3.12
uv sync --python 3.12
source .venv/bin/activate
uv add torch numpy torchvision pillow datasets huggingface-hub transformers wandb

# Using pip
pip install torch numpy torchvision pillow datasets huggingface-hub transformers wandb

# For evaluation (install from source)
uv pip install git+https://github.com/EvolvingLMMs-Lab/lmms-eval.git
```

### Training
```bash
# Login to services
wandb login --relogin
huggingface-cli login

# Single GPU training
python train.py

# Multi-GPU training with torchrun (DDP)
torchrun --nproc_per_node=<num_gpus> train.py

# Multi-node training (SLURM)
srun torchrun --nproc_per_node=$SLURM_GPUS_PER_NODE \
    --nnodes=$SLURM_NNODES \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    train.py

# Resume from checkpoint
python train.py --resume_from_vlm_checkpoint True --vlm_checkpoint_path /path/to/checkpoint

# Custom learning rates
python train.py --lr_mp 0.005 --lr_vision_backbone 0.0001 --lr_language_backbone 0.0001

# Custom dataset path
python train.py --train_dataset_path /path/to/dataset
```

### Inference/Generation
```bash
# Use pretrained model from Hub
python generate.py

# Use local checkpoint
python generate.py --checkpoint /path/to/checkpoint
```

### Evaluation
```bash
# Run lmms-eval on a model
python evaluation.py --model lusxvr/nanoVLM-450M --tasks mmstar,mme

# Evaluate with batch size
python evaluation.py --model /path/to/checkpoint --tasks mmstar,mmmu,ocrbench --batch_size 128
```

### Testing
```bash
# Run tests (pytest assumed, though not in dependencies)
pytest tests/

# Test specific file
pytest tests/test_vision_language_model.py
```

### VRAM Benchmarking
```bash
# Measure VRAM for specific batch sizes
python eval/measure_vram.py --batch_sizes "1 2 4 8"

# With specific checkpoint
python eval/measure_vram.py --vlm_checkpoint_path /path/to/checkpoint --batch_sizes "16 32 64"
```

### ONNX Export and Inference
```bash
# Install ONNX Runtime (CPU version)
pip install onnxruntime

# Or GPU version
pip install onnxruntime-gpu

# Export model to ONNX format
python export_onnx.py --checkpoint lusxvr/nanoVLM-450M --output_dir onnx_models

# Run inference with ONNX models (CPU)
python inference_onnx.py --onnx_dir onnx_models --image assets/image.png --prompt "What is this?"

# Run inference with ONNX models (GPU)
python inference_onnx.py --onnx_dir onnx_models --image assets/image.png --prompt "What is this?" --device cuda

# Customize generation parameters
python inference_onnx.py --onnx_dir onnx_models --image assets/image.png --prompt "What is this?" \
    --max_new_tokens 100 --temperature 0.8 --top_k 50 --top_p 0.9

# Use greedy decoding
python inference_onnx.py --onnx_dir onnx_models --image assets/image.png --prompt "Describe this image" --greedy
```

## Configuration System

Configuration is managed through dataclasses in `models/config.py`:

**VLMConfig** - Model architecture settings:
- Vision encoder settings (ViT dimensions, patch size, image size, backbone model)
- Language model settings (LM dimensions, vocab size, backbone model, tokenizer)
- Modality projection settings (pixel shuffle factor, image token length)
- Image splitting configuration (max image size, resize behavior)
- Extra special tokens for multi-image support (grid position tokens)
- Checkpoint and Hub settings

**TrainConfig** - Training hyperparameters:
- Learning rates for each component (MP, vision backbone, language backbone)
- Batch size, gradient accumulation, max grad norm
- Training steps, evaluation intervals, logging intervals
- Dataset path and filtering ratings
- W&B logging and lmms-eval integration settings
- Multi-image and sequence packing settings

**To modify training:** Either edit `models/config.py` directly or pass command-line arguments to `train.py`.

## Data Pipeline

The data pipeline supports multi-image VQA datasets with flexible preprocessing:

1. **Dataset Loading** (`data/datasets.py`):
   - `VQADataset`: Base dataset for visual question answering
   - Supports quality filtering via rating thresholds (relevance, image correspondence, visual dependency, formatting)
   - Handles multi-turn conversations with images

2. **Image Processing** (`data/processors.py`, `data/custom_transforms.py`):
   - `DynamicResize`: Resizes images to max dimension while maintaining aspect ratio
   - `SplitImage`: Splits large images into grid patches for higher resolution
   - `GlobalAndSplitImages`: Creates both global and split image views
   - Image processor configured via `get_image_processor(max_img_size, splitted_image_size, resize_to_max_side_len)`

3. **Advanced Packing** (`data/advanced_datasets.py`):
   - `ConstantLengthDataset`: Packs multiple examples into fixed-length sequences (knapsack packing)
   - Optimizes GPU utilization by combining shorter examples
   - Configured via `max_sample_length`, `max_images_per_example`, `max_images_per_knapsack`

4. **Collation** (`data/collators.py`):
   - `VQACollator`: Pads sequences and creates attention masks
   - Handles variable-length image lists per batch

5. **Special Tokens for Multi-Image**:
   - `<|image|>`: Standard image token (repeated `mp_image_token_length` times)
   - `<|global_image|>`: Global view of split images
   - `<row_X_col_Y>`: Grid position tokens for image splits (up to 8x8 grid)

## Model Architecture Details

**Image Token Insertion:**
The VLM replaces special `<|image|>` tokens in the input with vision embeddings:
1. Text is tokenized with image placeholders
2. Vision encoder processes images → [num_images, vit_seq_len, vit_hidden_dim]
3. Modality projector applies pixel shuffle + linear projection → [num_images, mp_image_token_length, lm_hidden_dim]
4. `_replace_img_tokens_with_embd()` swaps placeholders with vision embeddings
5. Combined embeddings fed to language decoder

**Generation with KV Cache:**
- Prefill phase: Process all input tokens (text + image embeddings) in one forward pass
- Decode phase: Autoregressive generation with KV cache, only processing new tokens
- Supports top-k, top-p sampling and temperature control
- Post-processing to handle EOS tokens

**Saving/Loading:**
- `save_pretrained(save_directory)`: Saves config.json and model.safetensors
- `from_pretrained(repo_id_or_path)`: Loads from local path or HF Hub
- `push_to_hub(repo_id)`: Uploads model to HF Hub with auto-generated model card

## Distributed Training (DDP)

Training supports PyTorch DDP (DistributedDataParallel):

**Initialization:**
- Detects distributed environment via `RANK`, `WORLD_SIZE`, `LOCAL_RANK` env vars
- Uses NCCL backend with configurable timeout (default 30 min)
- CPU process group created for all_gather operations without GPU allocations

**Key DDP Patterns:**
- Model wrapped with `DistributedDataParallel` after moving to device
- Dataset sharded across ranks manually (since using ConstantLengthDataset instead of DistributedSampler)
- Validation uses `DistributedSampler`
- Gradient synchronization skipped during accumulation steps (via `model.no_sync()`)
- Collective operations: `dist_gather()`, `dist_mean_scalar()` for metrics aggregation
- Only rank 0 logs to W&B and saves checkpoints

**Gradient Accumulation with DDP:**
When `gradient_accumulation_steps > 1`, gradients are only synchronized on the final accumulation step to reduce communication overhead. Use `model.no_sync()` context manager on intermediate steps.

## Evaluation Integration

**lmms-eval Integration:**
- Wrapper at `eval/lmms_eval_wrapper.py` adapts nanoVLM for lmms-eval framework
- Evaluation runs asynchronously via SLURM jobs during training (see `eval.slurm`)
- Results saved to `eval_results/<run_name>/step_<N>.json`
- Training loop automatically detects and logs new results to W&B
- Supports tasks: mmstar, mmmu, ocrbench, textvqa, docvqa, scienceqa, mme, infovqa

**Programmatic Evaluation:**
```python
from evaluation import cli_evaluate
import argparse

args = argparse.Namespace(
    model='lusxvr/nanoVLM-450M',  # or checkpoint path
    tasks='mmstar,mmmu,ocrbench',
    batch_size=128
)
results = cli_evaluate(args)
```

## Important Implementation Notes

**Learning Rate Schedules:**
- Cosine decay with linear warmup (3% of total steps)
- Separate LR schedules for MP, vision backbone, and language backbone
- Set LR to 0 to freeze a component (e.g., `--lr_vision_backbone 0`)

**Optimizer Groups:**
Each component (MP, vision encoder, language decoder) has its own parameter group with independent learning rates. This is critical because:
- MP is randomly initialized (needs higher LR)
- Vision/language backbones are pretrained (need lower LR or freezing)

**Mixed Precision:**
- Automatic mixed precision (AMP) used with bfloat16 (CUDA/CPU) or float16 (MPS)
- Applied via `torch.autocast()` context manager

**Compilation:**
- Optional `torch.compile()` support via `--compile True`
- Note: Compilation may not work well with dynamic shapes from packing

**Environment Variables:**
- `TOKENIZERS_PARALLELISM=false`: Prevents tokenizer warnings
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: Helps with memory fragmentation

## Troubleshooting

**Breaking Changes:**
- Sep 9, 2025: Added image splitting and multi-node training. Older scripts may not work.
- Jun 4, 2025: Refactored image/text embedding combination for smarter packing. New models (450M) incompatible with old models (222M). Use v0.1 release for old 222M model.

**Common Issues:**
- OOM errors: Reduce batch size or use `eval/measure_vram.py` to find optimal batch size
- SLURM evaluation jobs: Modify `eval.slurm` to match your cluster configuration
- Distributed training: Ensure `MASTER_ADDR` and `MASTER_PORT` are set in multi-node setups
- Dataset loading: If dataset configs fail to load, check dataset path and verify with `datasets.load_dataset()`

**VRAM Requirements (nanoVLM-222M baseline):**
- Minimum: ~4.5 GB (batch size 1)
- Batch size 16: ~8 GB
- Batch size 64: ~21 GB
- Batch size 128: ~39 GB

For custom model sizes, use `eval/measure_vram.py` to determine requirements.

## ONNX Export and Deployment

nanoVLM can be exported to ONNX format for deployment with ONNX Runtime, which can provide faster inference on CPUs and compatibility with various deployment platforms.

**Architecture:**
The model is exported as four separate ONNX models:
1. **vision_encoder.onnx**: Processes images → vision features
2. **modality_projector.onnx**: Projects vision features → language space embeddings
3. **language_decoder_prefill.onnx**: Processes full sequence → hidden states + initial KV cache
4. **language_decoder_decode.onnx**: Autoregressive decoding with KV cache (single token at a time)

**Export Process (`export_onnx.py`):**
- Creates wrapper classes for clean ONNX export
- Handles KV cache flattening (converts list of dicts to tuple of tensors)
- Exports with dynamic axes for batch size and sequence length
- Saves model config as JSON for inference

**ONNX Inference (`inference_onnx.py`):**
- Loads all ONNX models using ONNX Runtime sessions
- Implements full inference pipeline:
  1. Image preprocessing with the same transforms as training
  2. Vision encoding → modality projection → image embeddings
  3. Text tokenization with image token placeholders
  4. Token embeddings loaded from original checkpoint
  5. Replace image tokens with image embeddings
  6. Prefill phase: Process all tokens, get initial KV cache
  7. Decode phase: Autoregressive generation with KV cache reuse
- Supports top-k, top-p sampling and greedy decoding
- Can run on CPU or CUDA (with onnxruntime-gpu)

**KV Cache Handling:**
- KV cache is flattened from `list[dict{'key': tensor, 'value': tensor}]` to a tuple of tensors
- Prefill outputs: `(hidden_states, k0, v0, k1, v1, ..., kN, vN)` for N blocks
- Decode inputs/outputs: Same flattened format for efficient caching
- Each key/value has shape `[batch_size, n_kv_heads, seq_len, head_dim]`

**Performance Notes:**
- ONNX Runtime can provide faster CPU inference compared to PyTorch
- GPU inference requires `onnxruntime-gpu` package
- Model is exported with opset version 17 by default
- Dynamic axes enable variable batch sizes and sequence lengths

**Limitations:**
- Currently supports single image inference (no multi-image or image splitting yet)
- Requires loading token embeddings from original checkpoint
- Image preprocessing uses first output from processor (global view only)

## ExecuTorch Export

nanoVLM can be exported to ExecuTorch format (torch.export .pt2 files) for on-device inference. ExecuTorch is PyTorch's solution for efficient on-device AI.

**Export Commands:**
```bash
# Export to ExecuTorch format (.pte)
python export_executorch.py --checkpoint lusxvr/nanoVLM --output_dir executorch_models

# Export with int8 quantization (recommended - 4x smaller)
python export_executorch.py --checkpoint lusxvr/nanoVLM --output_dir executorch_models_quantized --quantize

# Or use the simpler export script (no quantization)
python export_executorch_simple.py --checkpoint lusxvr/nanoVLM --output_dir executorch_models
```

**Exported Components:**
1. **vision_encoder.pt2**: Encodes images to vision features
2. **modality_projector.pt2**: Projects vision features to language embedding space
3. **language_decoder_prefill.pt2**: Prefill phase - processes full sequence with KV cache initialization
4. **language_decoder_decode.pt2**: Decode phase - autoregressive generation with KV cache reuse
5. **config.json**: Model configuration
6. **embeddings.pt**: Token embeddings for text generation

**Key Implementation Details:**
- Uses `torch.export.export()` with `strict=False` for export compatibility
- Position IDs passed as tensor inputs rather than computed with `torch.arange` (required for tracing)
- RoPE dynamic scaling removed to avoid data-dependent control flow
- KV cache handled as list of dicts with key/value tensors
- Models work correctly for sequences up to `lm_max_position_embeddings` (8192 tokens)
- Quantization applied before export using `torchao.quantization.quantize_()` with `int8_weight_only()`
- SDPA mask combining: Manual combination of causal + padding masks to avoid ExecuTorch decomposition issues

**ExecuTorch .pte Conversion:**
Successfully converts to optimized `.pte` format for on-device deployment. The SDPA issue is resolved by combining causal and padding masks before calling `scaled_dot_product_attention` with `is_causal=False`, ensuring compatibility with ExecuTorch's decomposition passes.

**Loading Exported Models:**
```python
# For .pt2 files (torch.export format)
import torch
vision_program = torch.export.load("executorch_models/vision_encoder.pt2")
vision_module = vision_program.module()
output = vision_module(image_tensor)

# For .pte files (ExecuTorch optimized format)
# Use ExecuTorch runtime for on-device deployment
# See: https://pytorch.org/executorch/stable/running-a-model.html
```

**File Sizes:**

*Unquantized (fp32):*
- vision_encoder.pte: ~330MB
- modality_projector.pte: ~46MB
- language_decoder_prefill.pte: ~1.2GB
- language_decoder_decode.pte: ~1.2GB
- **Total: ~2.8GB**

*Quantized (int8 weight-only):*
- vision_encoder.pte: ~88MB (3.75x smaller)
- modality_projector.pte: ~12MB (3.8x smaller)
- language_decoder_prefill.pte: ~302MB (4x smaller)
- language_decoder_decode.pte: ~302MB (4x smaller)
- **Total: ~704MB (4x smaller)**

**Quantization:**
Uses `torchao` int8 weight-only quantization, which quantizes Linear layer weights to int8 while keeping activations in fp32. This is export-compatible and provides ~4x size reduction with minimal accuracy loss.
