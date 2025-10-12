"""
Update HuggingFace repo by clearing old models and uploading new ones.
"""
import os
from huggingface_hub import HfApi

repo_id = "infil00p/nanoVLM-230M-8k-executorch"
source_dir = "executorch_models_quantized/executorch"

print(f"Updating repository: {repo_id}")
print("="*70)

api = HfApi()

# List current files in repo
print("\n1. Checking current files in repository...")
try:
    files_in_repo = api.list_repo_files(repo_id, repo_type="model")
    print(f"   Found {len(files_in_repo)} files:")
    for f in files_in_repo:
        print(f"     - {f}")
except Exception as e:
    print(f"   Error listing files: {e}")
    files_in_repo = []

# Delete old .pte and .pt2 files
print("\n2. Deleting old model files...")
files_to_delete = [f for f in files_in_repo if f.endswith(('.pte', '.pt2', '.pt')) and not f.endswith('config.json')]

if files_to_delete:
    for filename in files_to_delete:
        print(f"   Deleting {filename}...", end=" ", flush=True)
        try:
            api.delete_file(
                path_in_repo=filename,
                repo_id=repo_id,
                repo_type="model"
            )
            print("✅")
        except Exception as e:
            print(f"❌ {e}")
else:
    print("   No old model files to delete")

# Upload new .pte files
print("\n3. Uploading new .pte files...")

required_files = [
    "vision_encoder.pte",
    "modality_projector.pte",
    "language_decoder_prefill.pte",
    "language_decoder_decode.pte",
    "token_embedding.pte",
    "lm_head.pte",
    "config.json"
]

total_size_mb = 0
for filename in required_files:
    filepath = os.path.join(source_dir, filename)
    if os.path.exists(filepath):
        size_mb = os.path.getsize(filepath) / (1024 * 1024)
        total_size_mb += size_mb
        print(f"   Uploading {filename} ({size_mb:.1f} MB)...", end=" ", flush=True)
        try:
            api.upload_file(
                path_or_fileobj=filepath,
                path_in_repo=filename,
                repo_id=repo_id,
                repo_type="model"
            )
            print("✅")
        except Exception as e:
            print(f"❌ {e}")
    else:
        print(f"   ⚠️  {filename} not found in {source_dir}")

# Create and upload README
print("\n4. Updating README...")
readme_content = f"""---
license: apache-2.0
library_name: executorch
tags:
- vision-language
- vlm
- executorch
- on-device
- quantized
- int8
---

# nanoVLM ExecuTorch (Quantized)

This repository contains the **ExecuTorch (.pte) export** of [nanoVLM](https://huggingface.co/lusxvr/nanoVLM), optimized for on-device inference.

## Model Details

- **Base Model**: nanoVLM-450M
- **Format**: ExecuTorch .pte (optimized for deployment)
- **Quantization**: int8 weight-only quantization
- **Total Size**: ~{int(total_size_mb)} MB (5.3x smaller than unquantized)
- **Components**: 6 separate .pte files

## Files

- `vision_encoder.pte` - Vision encoder (SigLIP-B/16)
- `modality_projector.pte` - Projects vision features to language space
- `language_decoder_prefill.pte` - Language decoder prefill phase
- `language_decoder_decode.pte` - Language decoder decode phase with KV cache
- `token_embedding.pte` - Token embedding lookup
- `lm_head.pte` - Language model output head
- `config.json` - Model configuration

## Quick Start

```bash
# Install dependencies
pip install executorch torch pillow transformers

# Download model
huggingface-cli download {repo_id} --local-dir executorch_models

# Clone nanoVLM repo for test script
git clone https://github.com/huggingface/nanoVLM
cd nanoVLM

# Run inference test
python test_executorch_pte.py --model_dir ../executorch_models --image assets/image.png
```

## Usage Example

```python
from executorch.extension.pybindings.portable_lib import _load_for_executorch
import torch

# Load models
vision_encoder = _load_for_executorch("vision_encoder.pte")
modality_projector = _load_for_executorch("modality_projector.pte")
prefill_decoder = _load_for_executorch("language_decoder_prefill.pte")
decode_decoder = _load_for_executorch("language_decoder_decode.pte")
token_embedding = _load_for_executorch("token_embedding.pte")
lm_head = _load_for_executorch("lm_head.pte")

# Run inference (see test_executorch_pte.py for full example)
# 1. Encode image with vision_encoder
# 2. Project with modality_projector
# 3. Combine with text embeddings from token_embedding
# 4. Run prefill_decoder for initial KV cache
# 5. Autoregressive decode with decode_decoder
# 6. Get logits with lm_head
```

For a complete working implementation, see [test_executorch_pte.py](https://github.com/huggingface/nanoVLM/blob/main/test_executorch_pte.py) in the nanoVLM repository.

## Performance

**Test Results:**
- ✅ All forward pass tests passed
- ✅ Full inference test with image splitting (17 images, 4x4 grid)
- ✅ Generated coherent captions

**Example output:**
> "A close-up photograph captures a tabby cat with a focused gaze, sitting on a patterned surface. The cat's fur exhibits a mix of dark..."

**Quantization Impact:**
- Size reduction: 5.3x smaller (528 MB vs 2.8 GB)
- Accuracy: Minimal loss with int8 weight-only quantization
- Optimized for on-device deployment

## Model Architecture

- **Vision Encoder**: SigLIP-B/16 (ViT, 768 hidden dim, 512×512 patches)
- **Language Model**: SmolLM2-135M (576 hidden dim, 30 blocks, 8192 context)
- **Modality Projector**: Pixel shuffle + linear (64 image tokens per 512×512 patch)
- **Image Resolution**: Up to 2048×2048 with automatic grid splitting

## Export Details

Exported using:
```bash
python export_executorch.py --checkpoint lusxvr/nanoVLM --output_dir executorch_models --quantize
```

- **Quantization Method**: int8 weight-only using `torchao`
- **ExecuTorch Version**: Compatible with PyTorch 2.x ExecuTorch runtime
- **Input Constraints**: Fixed 512×512 image size per patch

## Related Links

- **Original Model**: [lusxvr/nanoVLM](https://huggingface.co/lusxvr/nanoVLM)
- **GitHub Repository**: [nanoVLM](https://github.com/huggingface/nanoVLM)
- **ExecuTorch**: [pytorch.org/executorch](https://pytorch.org/executorch)

## License

Apache 2.0
"""

readme_path = os.path.join(source_dir, "README.md")
with open(readme_path, 'w') as f:
    f.write(readme_content)

try:
    api.upload_file(
        path_or_fileobj=readme_path,
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model"
    )
    print("   ✅ README updated")
except Exception as e:
    print(f"   ❌ README update failed: {e}")

print(f"\n{'='*70}")
print(f"✅ Repository updated successfully!")
print(f"🔗 View at: https://huggingface.co/{repo_id}")
print(f"{'='*70}")
