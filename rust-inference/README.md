# nanoVLM ExecuTorch Rust Inference

Rust implementation of nanoVLM inference using ExecuTorch .pte models.

## Prerequisites

### 1. Build ExecuTorch C++ Library

The `executorch` Rust crate requires the ExecuTorch C++ library to be built first.

```bash
# Clone ExecuTorch
git clone https://github.com/pytorch/executorch.git
cd executorch

# Install dependencies
./install_requirements.sh

# Build the runtime
mkdir -p cmake-out && cd cmake-out
cmake -DEXECUTORCH_BUILD_EXTENSION_DATA_LOADER=ON \
      -DEXECUTORCH_BUILD_EXTENSION_MODULE=ON \
      ..
make -j$(nproc)
cd ..

# Set environment variable for the Rust build
export EXECUTORCH_INSTALL_PREFIX=$(pwd)/cmake-out
```

### 2. Download Models

Download the ExecuTorch models from HuggingFace:

```bash
huggingface-cli download infil00p/nanoVLM-230M-8k-executorch --local-dir executorch_models
```

Or use the locally exported models:

```bash
ln -s ../executorch_models_quantized/executorch executorch_models
```

## Building

```bash
cd rust-inference
cargo build --release
```

## Usage

```bash
# Basic inference
cargo run --release -- \
    --model-dir executorch_models \
    --image ../assets/image.png \
    --prompt "Describe this image in detail."

# Generate more tokens
cargo run --release -- \
    --model-dir executorch_models \
    --image ../assets/image.png \
    --max-new-tokens 100

# Use greedy decoding
cargo run --release -- \
    --model-dir executorch_models \
    --image ../assets/image.png \
    --greedy
```

## Arguments

- `--model-dir` - Directory containing .pte files (default: `executorch_models`)
- `--image` - Path to input image (required)
- `--prompt` - Text prompt (default: "Describe this image in detail.")
- `--max-new-tokens` - Maximum tokens to generate (default: 50)
- `--greedy` - Use greedy decoding instead of sampling

## How It Works

1. **Load Models**: Loads 6 ExecuTorch .pte files:
   - `vision_encoder.pte` - Encodes images to features
   - `modality_projector.pte` - Projects vision features to language space
   - `language_decoder_prefill.pte` - Processes full sequence + initializes KV cache
   - `language_decoder_decode.pte` - Autoregressive generation with KV cache
   - `token_embedding.pte` - Token embedding lookup
   - `lm_head.pte` - Projects hidden states to vocabulary logits

2. **Preprocess Image**:
   - Resizes to 512×512
   - Converts to RGB
   - Normalizes to [0, 1]
   - Converts to CHW format (channels, height, width)

3. **Encode Image**:
   - Vision encoder: Image → Vision features
   - Modality projector: Vision features → Image embeddings

4. **Tokenize Prompt**:
   - Adds image tokens to prompt
   - Tokenizes with HuggingFace tokenizer

5. **Prefill Phase**:
   - Combines image and text embeddings
   - Runs through decoder to get initial KV cache

6. **Generate Tokens**:
   - Autoregressive generation loop
   - Uses KV cache for efficiency
   - Samples or uses greedy decoding
   - Stops at EOS token or max length

## Implementation Notes

### Current Limitations

1. **Single Image Only**: Currently supports one image per prompt (no multi-image or image splitting yet)

2. **Simplified Embedding Combination**: The code needs proper logic to replace image token embeddings with actual image embeddings from the vision encoder

3. **No Image Splitting**: High-resolution images (>512×512) are resized rather than split into grid patches

### TODO

- [ ] Implement proper image token replacement in combined embeddings
- [ ] Add support for image splitting (grid patches for high-resolution images)
- [ ] Add multi-image support
- [ ] Implement sampling with temperature/top-k/top-p
- [ ] Better error handling and validation
- [ ] Benchmarking and performance optimization

## Comparison with Python

| Feature | Python (test_executorch_pte.py) | Rust |
|---------|--------------------------------|------|
| ExecuTorch Runtime | ✅ `_load_for_executorch` | ✅ `Module::from_file_path` |
| Image Preprocessing | ✅ PIL + transforms | ✅ `image` crate |
| Tokenization | ✅ HuggingFace | ✅ `tokenizers` crate |
| KV Cache | ✅ Full support | ✅ Full support |
| Image Splitting | ✅ Up to 8×8 grid | ❌ Not yet implemented |
| Multi-image | ✅ Supported | ❌ Not yet implemented |

## Dependencies

- `executorch = "0.7.2"` - ExecuTorch Rust bindings
- `image = "0.25"` - Image loading and processing
- `tokenizers = "0.20"` - HuggingFace tokenizers
- `serde/serde_json` - Config parsing
- `clap` - CLI argument parsing
- `anyhow` - Error handling

## License

Apache 2.0 (same as nanoVLM)
