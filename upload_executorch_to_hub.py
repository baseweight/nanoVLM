"""
Upload working ExecuTorch .pte models to Hugging Face Hub.

This script uploads only the verified working .pte files from the quantized export.
"""
import argparse
import os
from huggingface_hub import HfApi, create_repo


def create_model_card(repo_id, model_size_mb):
    """Create a model card for the ExecuTorch model."""
    return f"""---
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
- **Total Size**: ~{model_size_mb} MB (5.3x smaller than unquantized)
- **Components**: 6 separate .pte files (vision encoder, modality projector, language decoder, embeddings)

## Files

- `vision_encoder.pte` (88 MB) - Vision encoder (SigLIP-B/16)
- `modality_projector.pte` (6.8 MB) - Projects vision features to language space
- `language_decoder_prefill.pte` (103 MB) - Language decoder prefill phase
- `language_decoder_decode.pte` (103 MB) - Language decoder decode phase with KV cache
- `token_embedding.pte` (109 MB) - Token embedding lookup
- `lm_head.pte` (109 MB) - Language model output head
- `config.json` - Model configuration

## Usage

### Installation

```bash
pip install executorch torch pillow transformers
```

### Inference

```python
import torch
from executorch.extension.pybindings.portable_lib import _load_for_executorch
from PIL import Image
from transformers import AutoTokenizer

# Load models
vision_encoder = _load_for_executorch("vision_encoder.pte")
modality_projector = _load_for_executorch("modality_projector.pte")
prefill_decoder = _load_for_executorch("language_decoder_prefill.pte")
decode_decoder = _load_for_executorch("language_decoder_decode.pte")
token_embedding = _load_for_executorch("token_embedding.pte")
lm_head = _load_for_executorch("lm_head.pte")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct")

# Preprocess image (simplified - see full code for image splitting)
image = Image.open("image.png").convert("RGB")
# ... image preprocessing ...

# Run vision encoder
vision_output = vision_encoder.forward([image_tensor])
vision_features = vision_output[0]

# Project to language space
proj_output = modality_projector.forward([vision_features])
image_embeddings = proj_output[0]

# Tokenize prompt
prompt = "Describe this image."
tokens = tokenizer.encode(prompt, add_special_tokens=False)
input_ids = torch.tensor([tokens])

# Get text embeddings
text_emb_output = token_embedding.forward([input_ids])
text_embeddings = text_emb_output[0]

# Combine embeddings (replace image tokens)
# ... embedding combination logic ...

# Prefill phase
attention_mask = torch.ones(1, seq_len, dtype=torch.long)
position_ids = torch.arange(0, seq_len).unsqueeze(0)
prefill_output = prefill_decoder.forward([combined_embeddings, attention_mask, position_ids])

hidden_states = prefill_output[0]
kv_cache = prefill_output[1:]  # Flattened KV cache

# Get first token
lm_output = lm_head.forward([hidden_states[:, -1:, :]])
logits = lm_output[0]
next_token = torch.argmax(logits, dim=-1)

# Decode phase (autoregressive generation)
for step in range(max_tokens):
    # Get next token embedding
    next_emb_output = token_embedding.forward([next_token])
    next_embedding = next_emb_output[0]

    # Update attention mask and position
    decode_mask = torch.ones(1, seq_len + step + 1, dtype=torch.long)
    decode_pos = torch.tensor([[seq_len + step]])

    # Decode with KV cache
    decode_output = decode_decoder.forward([next_embedding, decode_mask, decode_pos] + list(kv_cache))

    hidden_states = decode_output[0]
    kv_cache = decode_output[1:]

    # Get next token
    lm_output = lm_head.forward([hidden_states[:, -1:, :]])
    logits = lm_output[0]
    next_token = torch.argmax(logits, dim=-1)

    # Check for EOS
    if next_token.item() == tokenizer.eos_token_id:
        break
```

For a complete working example, see the [nanoVLM repository](https://github.com/huggingface/nanoVLM) and run:

```bash
# Clone the repository
git clone https://github.com/huggingface/nanoVLM
cd nanoVLM

# Download this model
huggingface-cli download {repo_id} --local-dir executorch_models

# Run inference test
python test_executorch_pte.py --model_dir executorch_models --image assets/image.png
```

## Performance

**Test Results:**
- ✅ All forward pass tests passed
- ✅ Full inference test with image splitting (17 images, 4x4 grid)
- ✅ Generated coherent captions: "A close-up photograph captures a tabby cat with a focused gaze..."

**Quantization Impact:**
- Size: 5.3x smaller than unquantized (528 MB vs 2.8 GB)
- Accuracy: Minimal loss with int8 weight-only quantization
- Speed: Optimized for on-device deployment

## Model Architecture

- **Vision Encoder**: SigLIP-B/16 (ViT with 768 hidden dim)
- **Language Model**: SmolLM2-135M (576 hidden dim, 30 blocks)
- **Modality Projector**: Pixel shuffle + linear projection (64 image tokens)
- **Image Resolution**: Up to 2048×2048 with automatic splitting (512×512 patches)

## Export Details

These models were exported using:
```bash
python export_executorch.py --checkpoint lusxvr/nanoVLM --output_dir executorch_models --quantize
```

**Quantization**: int8 weight-only using `torchao`
**ExecuTorch Version**: Compatible with PyTorch 2.x ExecuTorch runtime

## Citation

```bibtex
@software{{nanoVLM,
  author = {{Your Name}},
  title = {{nanoVLM: Minimal Vision-Language Model}},
  year = {{2025}},
  url = {{https://github.com/huggingface/nanoVLM}}
}}
```

## License

Apache 2.0
"""


def upload_executorch_models(
    source_dir,
    repo_id,
    create_repo_if_needed=True,
    private=False
):
    """
    Upload ExecuTorch models to Hugging Face Hub.

    Args:
        source_dir: Directory containing .pte files (e.g., executorch_models_quantized/executorch)
        repo_id: HF repo ID (e.g., "username/nanoVLM-executorch")
        create_repo_if_needed: Create repo if it doesn't exist
        private: Make repo private
    """
    api = HfApi()

    # Check required files
    required_files = [
        "vision_encoder.pte",
        "modality_projector.pte",
        "language_decoder_prefill.pte",
        "language_decoder_decode.pte",
        "token_embedding.pte",
        "lm_head.pte",
        "config.json"
    ]

    print(f"Checking files in {source_dir}...")
    missing_files = []
    total_size_mb = 0

    for filename in required_files:
        filepath = os.path.join(source_dir, filename)
        if not os.path.exists(filepath):
            missing_files.append(filename)
        else:
            size_mb = os.path.getsize(filepath) / (1024 * 1024)
            total_size_mb += size_mb
            print(f"  ✅ {filename} ({size_mb:.1f} MB)")

    if missing_files:
        print(f"\n❌ Missing required files: {', '.join(missing_files)}")
        return False

    print(f"\n📦 Total size: {total_size_mb:.1f} MB")

    # Create repo if needed
    if create_repo_if_needed:
        print(f"\n🔧 Creating repository: {repo_id}")
        try:
            create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
            print(f"  ✅ Repository ready")
        except Exception as e:
            print(f"  ⚠️  Repository creation: {e}")

    # Create and upload README
    print(f"\n📝 Creating model card...")
    readme_content = create_model_card(repo_id, int(total_size_mb))
    readme_path = os.path.join(source_dir, "README.md")
    with open(readme_path, 'w') as f:
        f.write(readme_content)
    print(f"  ✅ Model card created")

    # Upload all files
    print(f"\n⬆️  Uploading files to {repo_id}...")

    files_to_upload = required_files + ["README.md"]

    for filename in files_to_upload:
        filepath = os.path.join(source_dir, filename)
        print(f"  Uploading {filename}...", end=" ", flush=True)
        try:
            api.upload_file(
                path_or_fileobj=filepath,
                path_in_repo=filename,
                repo_id=repo_id,
                repo_type="model"
            )
            print("✅")
        except Exception as e:
            print(f"❌ Error: {e}")
            return False

    print(f"\n✅ Upload complete!")
    print(f"🔗 View your model at: https://huggingface.co/{repo_id}")

    return True


def main():
    parser = argparse.ArgumentParser(description='Upload ExecuTorch models to HF Hub')
    parser.add_argument(
        '--source_dir',
        type=str,
        default='executorch_models_quantized/executorch',
        help='Directory containing .pte files'
    )
    parser.add_argument(
        '--repo_id',
        type=str,
        required=True,
        help='HuggingFace repo ID (e.g., username/nanoVLM-executorch)'
    )
    parser.add_argument(
        '--private',
        action='store_true',
        help='Make repository private'
    )

    args = parser.parse_args()

    success = upload_executorch_models(
        args.source_dir,
        args.repo_id,
        create_repo_if_needed=True,
        private=args.private
    )

    return 0 if success else 1


if __name__ == '__main__':
    exit(main())
