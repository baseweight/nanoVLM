# GGUF Export Quick Start Guide

Export NanoVLM to GGUF format for llama.cpp in 3 simple steps.

## Quick Start

### 1. Install Dependencies

```bash
pip install gguf torch numpy safetensors
```

### 2. Export Model

```bash
# Export from Hugging Face
python export_gguf.py \
    --model_path lusxvr/nanoVLM-222M \
    --output_dir ./gguf_models \
    --ftype f16

# Or use the example script
./example_gguf_export.sh
```

This creates:
- `gguf_models/nanovlm-f16.gguf` (~270 MB) - Language model
- `gguf_models/nanovlm-mmproj-f16.gguf` (~170 MB) - Vision encoder

### 3. Use with llama.cpp

```bash
# Clone and build llama.cpp
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make

# Copy models
cp ../gguf_models/*.gguf models/

# Run inference
./llama-cli \
    -m models/nanovlm-f16.gguf \
    --mmproj models/nanovlm-mmproj-f16.gguf \
    --image path/to/image.jpg \
    -p "What's in this image?"
```

## Test Installation

```bash
# Test dependencies
python test_gguf_export.py --skip_export

# Full test (will download model from HF)
python test_gguf_export.py
```

## Quantization (Optional)

Reduce model size further:

```bash
cd llama.cpp

# 4-bit quantization (~75 MB)
./llama-quantize \
    models/nanovlm-f16.gguf \
    models/nanovlm-Q4_K_M.gguf \
    Q4_K_M
```

## Common Issues

**Missing gguf library:**
```bash
pip install gguf
```

**llama.cpp doesn't support vision:**
```bash
# Update to latest version
cd llama.cpp
git pull
make clean && make
```

## Files Overview

- `export_gguf.py` - Main export script
- `example_gguf_export.sh` - Example usage script
- `test_gguf_export.py` - Test and validation script
- `GGUF_EXPORT_README.md` - Detailed documentation
- `GGUF_QUICKSTART.md` - This file

## Advanced Usage

See `GGUF_EXPORT_README.md` for:
- Server mode deployment
- Custom quantization options
- Performance tuning
- Troubleshooting guide
- Architecture details

## Support

For issues or questions:
- GitHub: https://github.com/huggingface/nanoVLM
- llama.cpp docs: https://github.com/ggerganov/llama.cpp
