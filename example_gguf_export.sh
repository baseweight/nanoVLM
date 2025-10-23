#!/bin/bash
# Example script for exporting NanoVLM to GGUF format

set -e  # Exit on error

echo "========================================"
echo "NanoVLM GGUF Export Example"
echo "========================================"
echo ""

# Configuration
MODEL_PATH="lusxvr/nanoVLM-222M"
OUTPUT_DIR="./gguf_models"
MODEL_NAME="nanovlm"

# Check if gguf library is installed
echo "Checking dependencies..."
python -c "import gguf" 2>/dev/null || {
    echo "Error: gguf library not found. Installing..."
    pip install gguf
}

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Export to F16 (recommended for most use cases)
echo ""
echo "Exporting model to GGUF (F16 format)..."
python export_gguf.py \
    --model_path "$MODEL_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --model_name "$MODEL_NAME" \
    --ftype f16

echo ""
echo "========================================"
echo "Export Complete!"
echo "========================================"
echo ""
echo "Output files:"
ls -lh "$OUTPUT_DIR"

echo ""
echo "Next steps:"
echo "1. Install llama.cpp: git clone https://github.com/ggerganov/llama.cpp && cd llama.cpp && make"
echo "2. Copy GGUF files to llama.cpp/models/"
echo "3. Run inference:"
echo "   ./llama-cli -m models/$MODEL_NAME-f16.gguf --mmproj models/$MODEL_NAME-mmproj-f16.gguf --image image.jpg -p \"Describe this image.\""
echo ""
echo "For quantization (optional):"
echo "   cd llama.cpp"
echo "   ./llama-quantize models/$MODEL_NAME-f16.gguf models/$MODEL_NAME-Q4_K_M.gguf Q4_K_M"
