# GGUF Export for NanoVLM

This guide explains how to export NanoVLM to GGUF format for use with llama.cpp and other GGUF-compatible inference engines.

## Overview

GGUF (GGML Universal File) is a binary format designed for efficient model storage and inference. For vision-language models, we export two separate files:

1. **Language Model GGUF** (`nanovlm-f16.gguf`): Contains the language decoder, embeddings, and LM head
2. **Vision Encoder GGUF** (`nanovlm-mmproj-f16.gguf`): Contains the vision encoder (SigLIP) and modality projector

## Prerequisites

Install the required dependencies:

```bash
pip install gguf torch numpy safetensors
```

## Usage

### Basic Export

Export a model from Hugging Face or local directory:

```bash
python export_gguf.py \
    --model_path lusxvr/nanoVLM-222M \
    --output_dir ./gguf_models \
    --model_name nanovlm \
    --ftype f16
```

### Arguments

- `--model_path`: Path to NanoVLM model directory or Hugging Face repo ID (required)
- `--output_dir`: Output directory for GGUF files (default: `./gguf_models`)
- `--model_name`: Base name for output files (default: `nanovlm`)
- `--ftype`: Output data type, `f32` or `f16` (default: `f16`)
- `--export_lm`: Export language model (default: True)
- `--export_vision`: Export vision encoder (default: True)

### Export from Local Model

```bash
python export_gguf.py \
    --model_path ./checkpoints/my_model \
    --output_dir ./gguf_output
```

### Export Only Vision Encoder

```bash
python export_gguf.py \
    --model_path lusxvr/nanoVLM-222M \
    --export_vision \
    --export_lm=False
```

## Output Files

After export, you'll have:

```
gguf_models/
├── nanovlm-f16.gguf           # Language model (~270 MB)
└── nanovlm-mmproj-f16.gguf    # Vision encoder + projector (~170 MB)
```

## Using with llama.cpp

### 1. Install llama.cpp

```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make
```

### 2. Copy GGUF files

```bash
cp gguf_models/nanovlm-f16.gguf llama.cpp/models/
cp gguf_models/nanovlm-mmproj-f16.gguf llama.cpp/models/
```

### 3. Run inference

**Command-line interface:**

```bash
cd llama.cpp

# Single image inference
./llama-cli \
    -m models/nanovlm-f16.gguf \
    --mmproj models/nanovlm-mmproj-f16.gguf \
    --image path/to/image.jpg \
    -p "Describe this image in detail."

# Interactive mode
./llama-cli \
    -m models/nanovlm-f16.gguf \
    --mmproj models/nanovlm-mmproj-f16.gguf \
    -i \
    --image path/to/image.jpg
```

**Server mode:**

```bash
# Start server
./llama-server \
    -m models/nanovlm-f16.gguf \
    --mmproj models/nanovlm-mmproj-f16.gguf \
    --port 8080

# Query via API
curl http://localhost:8080/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {"type": "image_url", "image_url": {"url": "path/to/image.jpg"}}
                ]
            }
        ]
    }'
```

## Quantization

To further reduce model size, use llama.cpp's quantization tools:

```bash
cd llama.cpp

# Quantize to 4-bit (Q4_K_M)
./llama-quantize \
    models/nanovlm-f16.gguf \
    models/nanovlm-Q4_K_M.gguf \
    Q4_K_M

# Quantize to 8-bit (Q8_0)
./llama-quantize \
    models/nanovlm-f16.gguf \
    models/nanovlm-Q8_0.gguf \
    Q8_0
```

**Quantization options:**
- `Q4_K_M`: 4-bit quantization, good balance (~75 MB)
- `Q5_K_M`: 5-bit quantization, better quality (~90 MB)
- `Q8_0`: 8-bit quantization, high quality (~135 MB)
- `Q2_K`: 2-bit quantization, smallest size (~40 MB)

**Note:** The vision encoder (mmproj) file doesn't need quantization as it's only used during prefill.

## Architecture Details

### NanoVLM Model Structure

```
Input Image (512x512)
    ↓
Vision Encoder (SigLIP-B/16)
    ├─ Patch Embeddings (16x16 patches)
    ├─ 12 ViT Blocks
    └─ Output: 1024 tokens × 768 dim
    ↓
Modality Projector
    ├─ Pixel Shuffle (4x spatial reduction)
    └─ Linear Projection (768 → 960 dim)
    ↓
    64 image tokens × 960 dim
    ↓
Language Decoder (SmolLM2-360M)
    ├─ Token Embeddings (49218 vocab)
    ├─ 32 Transformer Blocks (GQA: 15 heads, 5 KV heads)
    └─ LM Head
    ↓
Output Logits
```

### Tensor Mapping

The export script maps NanoVLM tensors to llama.cpp naming conventions:

**Language Model:**
- `decoder.token_embedding.weight` → `token_embd.weight`
- `decoder.blocks.{i}.attention.*` → `blk.{i}.attn_*`
- `decoder.blocks.{i}.mlp.*` → `blk.{i}.ffn_*`
- `decoder.head.weight` → `output.weight`

**Vision Encoder:**
- `vision_encoder.blocks.{i}.*` → `v.blk.{i}.*`
- `MP.proj.*` → `mm.proj.*`

## Troubleshooting

### Missing gguf library

```bash
pip install gguf
```

### Out of Memory

Use CPU offloading or export with `--ftype f16`:

```bash
python export_gguf.py --model_path lusxvr/nanoVLM-222M --ftype f16
```

### Incompatible with llama.cpp

Make sure you're using the latest version of llama.cpp with multimodal support:

```bash
cd llama.cpp
git pull
make clean
make
```

### Token IDs Don't Match

The export script uses NanoVLM's tokenizer. Make sure special tokens (image tokens, grid position tokens) are properly handled.

## Performance Tips

1. **Use Quantization**: Q4_K_M provides good quality at ~1/4 the size
2. **GPU Acceleration**: Use `-ngl` flag to offload layers to GPU
   ```bash
   ./llama-cli -m model.gguf --mmproj mmproj.gguf -ngl 32 --image img.jpg
   ```
3. **Batch Processing**: Use server mode for multiple requests
4. **Context Size**: Adjust `-c` flag based on your needs (default: 8192)

## Known Limitations

1. **Tokenizer Export**: The current version doesn't export the full tokenizer vocabulary to GGUF. You may need to use llama.cpp's tokenizer or implement full vocab export.
2. **Special Tokens**: Image tokens and grid position tokens need special handling in llama.cpp.
3. **KV Cache**: The export assumes standard KV cache format. Stateful execution may require additional configuration.

## References

- [llama.cpp Documentation](https://github.com/ggerganov/llama.cpp)
- [GGUF Specification](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md)
- [gguf-py Documentation](https://github.com/ggerganov/llama.cpp/tree/master/gguf-py)
- [NanoVLM Repository](https://github.com/huggingface/nanoVLM)

## Contributing

If you find issues or have improvements for the export script, please open an issue or pull request on the NanoVLM repository.
