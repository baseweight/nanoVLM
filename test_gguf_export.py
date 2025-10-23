"""
Test script for GGUF export functionality.

This script validates that the GGUF export works correctly and provides
diagnostic information about the exported model.
"""

import os
import sys
import argparse
from pathlib import Path

def check_dependencies():
    """Check if all required dependencies are installed."""
    print("Checking dependencies...")

    missing_deps = []

    try:
        import torch
        print(f"  ✓ PyTorch {torch.__version__}")
    except ImportError:
        missing_deps.append("torch")

    try:
        import numpy
        print(f"  ✓ NumPy {numpy.__version__}")
    except ImportError:
        missing_deps.append("numpy")

    try:
        import gguf
        print(f"  ✓ gguf")
    except ImportError:
        missing_deps.append("gguf")

    try:
        from safetensors.torch import load_model
        print(f"  ✓ safetensors")
    except ImportError:
        missing_deps.append("safetensors")

    if missing_deps:
        print(f"\nError: Missing dependencies: {', '.join(missing_deps)}")
        print("Install with: pip install " + " ".join(missing_deps))
        return False

    print("  All dependencies installed!\n")
    return True


def inspect_gguf_file(gguf_path):
    """Inspect a GGUF file and print metadata."""
    try:
        from gguf import GGUFReader
    except ImportError:
        print("Cannot inspect GGUF file without gguf library")
        return

    if not os.path.exists(gguf_path):
        print(f"File not found: {gguf_path}")
        return

    print(f"\nInspecting {os.path.basename(gguf_path)}:")
    print("="*60)

    reader = GGUFReader(gguf_path)

    # Print metadata
    print("\nMetadata:")
    for field in reader.fields:
        if hasattr(field, 'name') and hasattr(field, 'value'):
            print(f"  {field.name}: {field.value}")

    # Print tensors
    print(f"\nTensors: {len(reader.tensors)} total")
    print("\nFirst 10 tensors:")
    for i, tensor in enumerate(reader.tensors[:10]):
        if hasattr(tensor, 'name') and hasattr(tensor, 'shape'):
            print(f"  {tensor.name}: {tensor.shape}")

    if len(reader.tensors) > 10:
        print(f"  ... and {len(reader.tensors) - 10} more tensors")

    # Calculate file size
    file_size = os.path.getsize(gguf_path) / (1024 * 1024)
    print(f"\nFile size: {file_size:.2f} MB")
    print("="*60)


def test_export(model_path, output_dir):
    """Test the GGUF export process."""
    print(f"\nTesting GGUF export...")
    print(f"  Model: {model_path}")
    print(f"  Output: {output_dir}\n")

    # Import here to catch import errors
    try:
        from export_gguf import export_language_model_gguf, export_vision_encoder_gguf
        from models.vision_language_model import VisionLanguageModel
    except ImportError as e:
        print(f"Error importing modules: {e}")
        return False

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load model
    print("Loading model...")
    try:
        model = VisionLanguageModel.from_pretrained(model_path)
        model.eval()
        print("  ✓ Model loaded successfully")
    except Exception as e:
        print(f"  ✗ Error loading model: {e}")
        return False

    # Print model info
    cfg = model.cfg
    print(f"\nModel configuration:")
    print(f"  Vision encoder: {cfg.vit_n_blocks} blocks, {cfg.vit_hidden_dim} dim")
    print(f"  Language model: {cfg.lm_n_blocks} blocks, {cfg.lm_hidden_dim} dim")
    print(f"  Vocabulary size: {cfg.lm_vocab_size}")
    print(f"  Max sequence length: {cfg.lm_max_length}")

    # Export language model
    print("\nExporting language model...")
    lm_output_path = os.path.join(output_dir, "nanovlm-test-f32.gguf")
    try:
        export_language_model_gguf(model, lm_output_path, ftype="f32")
        print("  ✓ Language model exported")
    except Exception as e:
        print(f"  ✗ Error exporting language model: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Export vision encoder
    print("\nExporting vision encoder...")
    vision_output_path = os.path.join(output_dir, "nanovlm-test-mmproj-f32.gguf")
    try:
        export_vision_encoder_gguf(model, vision_output_path, ftype="f32")
        print("  ✓ Vision encoder exported")
    except Exception as e:
        print(f"  ✗ Error exporting vision encoder: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Inspect exported files
    inspect_gguf_file(lm_output_path)
    inspect_gguf_file(vision_output_path)

    return True


def main():
    parser = argparse.ArgumentParser(
        description="Test GGUF export functionality for NanoVLM"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="lusxvr/nanoVLM-222M",
        help="Path to NanoVLM model or HuggingFace repo ID"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./test_gguf_output",
        help="Output directory for test files"
    )
    parser.add_argument(
        "--skip_export",
        action="store_true",
        help="Skip export and only check dependencies"
    )

    args = parser.parse_args()

    print("="*60)
    print("NanoVLM GGUF Export Test")
    print("="*60)

    # Check dependencies
    if not check_dependencies():
        sys.exit(1)

    if args.skip_export:
        print("Skipping export test (--skip_export flag set)")
        sys.exit(0)

    # Test export
    success = test_export(args.model_path, args.output_dir)

    print("\n" + "="*60)
    if success:
        print("✓ All tests passed!")
        print("="*60)
        print(f"\nTest files created in: {args.output_dir}")
        print("\nTo use with llama.cpp:")
        print("  1. Copy GGUF files to llama.cpp/models/")
        print("  2. Run: ./llama-cli -m models/nanovlm-test-f32.gguf \\")
        print("             --mmproj models/nanovlm-test-mmproj-f32.gguf \\")
        print("             --image image.jpg -p \"Describe this image.\"")
        sys.exit(0)
    else:
        print("✗ Tests failed")
        print("="*60)
        sys.exit(1)


if __name__ == "__main__":
    main()
