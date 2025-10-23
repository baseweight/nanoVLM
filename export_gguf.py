"""
GGUF Export Script for NanoVLM

This script exports NanoVLM to GGUF format compatible with llama.cpp.
It creates two separate files:
1. Language model GGUF file (main model)
2. Vision encoder mmproj GGUF file (multimodal projector)

Usage:
    python export_gguf.py --model_path <path_to_model> --output_dir <output_directory>
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import torch
import numpy as np

try:
    from gguf import GGUFWriter, GGMLQuantizationType
except ImportError:
    print("Error: gguf library not found. Please install it:")
    print("  pip install gguf")
    sys.exit(1)

from models.vision_language_model import VisionLanguageModel
from models.config import VLMConfig


def get_tensor_name_map():
    """Map NanoVLM tensor names to GGUF/llama.cpp naming convention."""
    return {
        # Token embeddings
        "decoder.token_embedding.weight": "token_embd.weight",
        "decoder.embed_tokens.weight": "token_embd.weight",

        # Output head (LM head)
        "decoder.head.weight": "output.weight",
        "decoder.lm_head.weight": "output.weight",

        # Language model blocks - norms
        "decoder.blocks.{}.norm1.weight": "blk.{}.attn_norm.weight",
        "decoder.blocks.{}.norm2.weight": "blk.{}.ffn_norm.weight",
        "decoder.blocks.{}.attn_norm.weight": "blk.{}.attn_norm.weight",
        "decoder.blocks.{}.ffn_norm.weight": "blk.{}.ffn_norm.weight",

        # Attention weights (supports both naming conventions)
        "decoder.blocks.{}.attn.q_proj.weight": "blk.{}.attn_q.weight",
        "decoder.blocks.{}.attn.k_proj.weight": "blk.{}.attn_k.weight",
        "decoder.blocks.{}.attn.v_proj.weight": "blk.{}.attn_v.weight",
        "decoder.blocks.{}.attn.out_proj.weight": "blk.{}.attn_output.weight",
        "decoder.blocks.{}.attention.wq.weight": "blk.{}.attn_q.weight",
        "decoder.blocks.{}.attention.wk.weight": "blk.{}.attn_k.weight",
        "decoder.blocks.{}.attention.wv.weight": "blk.{}.attn_v.weight",
        "decoder.blocks.{}.attention.wo.weight": "blk.{}.attn_output.weight",

        # FFN weights (supports both naming conventions)
        "decoder.blocks.{}.mlp.gate_proj.weight": "blk.{}.ffn_gate.weight",
        "decoder.blocks.{}.mlp.down_proj.weight": "blk.{}.ffn_down.weight",
        "decoder.blocks.{}.mlp.up_proj.weight": "blk.{}.ffn_up.weight",
        "decoder.blocks.{}.mlp.fc1.weight": "blk.{}.ffn_gate.weight",
        "decoder.blocks.{}.mlp.fc2.weight": "blk.{}.ffn_down.weight",
        "decoder.blocks.{}.mlp.fc3.weight": "blk.{}.ffn_up.weight",

        # Final norm
        "decoder.norm.weight": "output_norm.weight",
    }


def get_vision_tensor_name_map():
    """Map vision encoder tensor names to mmproj GGUF naming convention."""
    return {
        # Patch embeddings (supports multiple naming conventions)
        "vision_encoder.patch_embedding.projection.weight": "v.patch_embd.weight",
        "vision_encoder.patch_embedding.projection.bias": "v.patch_embd.bias",
        "vision_encoder.patch_embedding.conv.weight": "v.patch_embd.weight",
        "vision_encoder.patch_embedding.conv.bias": "v.patch_embd.bias",

        # Position embeddings
        "vision_encoder.patch_embedding.pos_embd.weight": "v.position_embd.weight",
        "vision_encoder.patch_embedding.position_embedding": "v.position_embd.weight",

        # Vision transformer blocks - norms
        "vision_encoder.blocks.{}.ln1.weight": "v.blk.{}.attn_norm.weight",
        "vision_encoder.blocks.{}.ln1.bias": "v.blk.{}.attn_norm.bias",
        "vision_encoder.blocks.{}.ln2.weight": "v.blk.{}.ffn_norm.weight",
        "vision_encoder.blocks.{}.ln2.bias": "v.blk.{}.ffn_norm.bias",
        "vision_encoder.blocks.{}.attn_norm.weight": "v.blk.{}.attn_norm.weight",
        "vision_encoder.blocks.{}.attn_norm.bias": "v.blk.{}.attn_norm.bias",
        "vision_encoder.blocks.{}.ffn_norm.weight": "v.blk.{}.ffn_norm.weight",
        "vision_encoder.blocks.{}.ffn_norm.bias": "v.blk.{}.ffn_norm.bias",

        # Attention
        "vision_encoder.blocks.{}.attn.qkv_proj.weight": "v.blk.{}.attn_qkv.weight",
        "vision_encoder.blocks.{}.attn.qkv_proj.bias": "v.blk.{}.attn_qkv.bias",
        "vision_encoder.blocks.{}.attn.out_proj.weight": "v.blk.{}.attn_out.weight",
        "vision_encoder.blocks.{}.attn.out_proj.bias": "v.blk.{}.attn_out.bias",
        "vision_encoder.blocks.{}.attention.qkv.weight": "v.blk.{}.attn_qkv.weight",
        "vision_encoder.blocks.{}.attention.qkv.bias": "v.blk.{}.attn_qkv.bias",
        "vision_encoder.blocks.{}.attention.proj.weight": "v.blk.{}.attn_out.weight",
        "vision_encoder.blocks.{}.attention.proj.bias": "v.blk.{}.attn_out.bias",

        # MLP
        "vision_encoder.blocks.{}.mlp.fc1.weight": "v.blk.{}.ffn_up.weight",
        "vision_encoder.blocks.{}.mlp.fc1.bias": "v.blk.{}.ffn_up.bias",
        "vision_encoder.blocks.{}.mlp.fc2.weight": "v.blk.{}.ffn_down.weight",
        "vision_encoder.blocks.{}.mlp.fc2.bias": "v.blk.{}.ffn_down.bias",

        # Post-layernorm (final layer norm after all blocks)
        "vision_encoder.post_ln.weight": "v.post_ln.weight",
        "vision_encoder.post_ln.bias": "v.post_ln.bias",
        "vision_encoder.ln_post.weight": "v.post_ln.weight",
        "vision_encoder.ln_post.bias": "v.post_ln.bias",
        "vision_encoder.layer_norm.weight": "v.post_ln.weight",
        "vision_encoder.layer_norm.bias": "v.post_ln.bias",

        # Modality projector (rename to match llama.cpp MLP format)
        # nanoVLM has a single linear layer, map it to mm.0 (first layer of MLP)
        "MP.proj.weight": "mm.0.weight",
        "MP.proj.bias": "mm.0.bias",
    }


def export_language_model_gguf(model: VisionLanguageModel, output_path: str, ftype: str = "f32"):
    """
    Export the language model component to GGUF format.

    Args:
        model: The NanoVLM model
        output_path: Path to save the GGUF file
        ftype: Data type for export ('f32' or 'f16')
    """
    print(f"Exporting language model to {output_path}")

    cfg = model.cfg

    # Determine output type
    if ftype == "f16":
        output_dtype = GGMLQuantizationType.F16
    else:
        output_dtype = GGMLQuantizationType.F32

    # Create GGUF writer (use "llama" architecture since SmolLM2 is LLaMA-based)
    gguf_writer = GGUFWriter(output_path, "llama")

    # Add metadata
    gguf_writer.add_name("NanoVLM")
    gguf_writer.add_description("NanoVLM Language Model - Efficient Vision-Language Model")
    gguf_writer.add_author("Hugging Face")
    gguf_writer.add_url("https://github.com/huggingface/nanoVLM")
    gguf_writer.add_license("MIT")

    # Add architecture metadata
    gguf_writer.add_file_type(output_dtype)
    gguf_writer.add_block_count(cfg.lm_n_blocks)
    gguf_writer.add_context_length(cfg.lm_max_length)
    gguf_writer.add_embedding_length(cfg.lm_hidden_dim)
    gguf_writer.add_feed_forward_length(cfg.lm_inter_dim)
    gguf_writer.add_head_count(cfg.lm_n_heads)
    gguf_writer.add_head_count_kv(cfg.lm_n_kv_heads)
    gguf_writer.add_layer_norm_rms_eps(cfg.lm_rms_eps)
    gguf_writer.add_rope_freq_base(cfg.lm_re_base)

    # Add tokenizer metadata
    gguf_writer.add_vocab_size(cfg.lm_vocab_size)
    gguf_writer.add_bos_token_id(model.tokenizer.bos_token_id or 0)
    gguf_writer.add_eos_token_id(model.tokenizer.eos_token_id or 0)
    gguf_writer.add_pad_token_id(model.tokenizer.pad_token_id or 0)
    
    # Add tokenizer model type (SmolLM2 uses GPT-2 BPE tokenizer)
    gguf_writer.add_string("tokenizer.ggml.model", "gpt2")
    
    # Add pre-tokenizer type (SmolLM2 uses SmolLM pre-tokenizer)
    gguf_writer.add_string("tokenizer.ggml.pre", "smollm")
    
    # Add tokenizer tokens
    print("  Adding tokenizer vocabulary...")
    tokens = []
    scores = []
    toktypes = []
    
    # Get vocabulary from tokenizer
    vocab = model.tokenizer.get_vocab()
    vocab_items = sorted(vocab.items(), key=lambda x: x[1])  # Sort by token ID
    
    for token, token_id in vocab_items:
        tokens.append(token)
        scores.append(0.0)  # GPT-2 style tokenizer doesn't use scores
        toktypes.append(1)  # LLAMA_TOKEN_TYPE_NORMAL
    
    gguf_writer.add_token_list(tokens)
    gguf_writer.add_token_scores(scores)
    gguf_writer.add_token_types(toktypes)
    
    # Add BPE merges (required for GPT-2 tokenizer)
    print("  Adding BPE merges...")
    try:
        merges = []
        
        # Try to get merges from the tokenizer
        # For Hugging Face GPT-2 tokenizer, merges are stored in the backend
        if hasattr(model.tokenizer, 'backend_tokenizer'):
            # Fast tokenizer backend
            backend = model.tokenizer.backend_tokenizer
            if hasattr(backend.model, 'get_vocab'):
                # Get the vocab to extract merge information
                vocab_dict = backend.model.get_vocab()
        
        # Alternative: Read from tokenizer's saved files
        import json
        import os
        from pathlib import Path
        
        # Try to find the merges.txt file
        tokenizer_path = cfg.lm_tokenizer
        if os.path.isdir(tokenizer_path):
            merges_file = os.path.join(tokenizer_path, "merges.txt")
        else:
            # It's a HuggingFace model ID, try to get it from cache
            from transformers.utils import cached_file
            try:
                merges_file = cached_file(tokenizer_path, "merges.txt")
            except:
                merges_file = None
        
        if merges_file and os.path.exists(merges_file):
            print(f"    Reading merges from {merges_file}")
            with open(merges_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                # Skip the header line (#version: ...)
                for line in lines[1:]:
                    line = line.strip()
                    if line:
                        merges.append(line)
            
            if merges:
                gguf_writer.add_token_merges(merges)
                print(f"    Added {len(merges)} BPE merges")
        else:
            print("  Warning: Could not find merges.txt file")
            print("  Attempting to extract from tokenizer model...")
            
            # Last resort: try to get from the tokenizer's internal state
            if hasattr(model.tokenizer, 'get_vocab'):
                try:
                    # For some tokenizers, merges can be extracted this way
                    vocab_file = cached_file(cfg.lm_tokenizer, "vocab.json")
                    merges_file = cached_file(cfg.lm_tokenizer, "merges.txt")
                    
                    if merges_file:
                        with open(merges_file, 'r', encoding='utf-8') as f:
                            lines = f.readlines()
                            for line in lines[1:]:  # Skip header
                                line = line.strip()
                                if line:
                                    merges.append(line)
                        
                        if merges:
                            gguf_writer.add_token_merges(merges)
                            print(f"    Added {len(merges)} BPE merges from cached file")
                except Exception as e:
                    print(f"  Warning: Could not extract BPE merges: {e}")
                    print("  The model may not tokenize correctly without merges!")
                    print("  Consider exporting the tokenizer files manually or using convert_hf_to_gguf.py")
    except Exception as e:
        print(f"  Warning: Error while processing BPE merges: {e}")
        print("  The model may not work correctly without proper tokenizer merges")

    # Add custom VLM metadata
    gguf_writer.add_string("vlm.image_token_id", str(model.tokenizer.image_token_id))
    gguf_writer.add_uint32("vlm.image_embedding_length", cfg.mp_image_token_length)
    gguf_writer.add_uint32("vlm.vision_hidden_dim", cfg.vit_hidden_dim)
    gguf_writer.add_bool("vlm.use_vision", True)

    # Get tensor name mapping
    name_map = get_tensor_name_map()

    # Export tensors
    state_dict = model.state_dict()

    print("Exporting tensors...")
    tensor_count = 0

    for name, tensor in state_dict.items():
        # Only export language model tensors
        if not name.startswith("decoder."):
            continue

        # Map tensor name
        mapped_name = None
        if name in name_map:
            mapped_name = name_map[name]
        else:
            # Check for block-specific tensors
            for pattern, template in name_map.items():
                if "{}" in pattern:
                    # Extract block number
                    pattern_parts = pattern.split("{}")
                    if len(pattern_parts) == 2:
                        prefix, suffix = pattern_parts
                        if name.startswith(prefix) and name.endswith(suffix):
                            block_num_str = name[len(prefix):-len(suffix)]
                            if block_num_str.isdigit():
                                mapped_name = template.format(block_num_str)
                                break

        if mapped_name is None:
            print(f"Warning: No mapping found for tensor {name}, skipping")
            continue

        # Convert tensor to numpy
        tensor_np = tensor.cpu().numpy()

        # Convert to target dtype
        # Keep certain tensors as F32 for GGML compatibility
        # GGML has strict type requirements for binary operations (add, mul, etc.)
        needs_f32 = ("norm" in mapped_name or 
                     "position_embd" in mapped_name or 
                     "patch_embd" in mapped_name or
                     "post_ln" in mapped_name)
        
        if ftype == "f16" and not needs_f32:
            tensor_np = tensor_np.astype(np.float16)
        else:
            tensor_np = tensor_np.astype(np.float32)

        # Add tensor to GGUF
        gguf_writer.add_tensor(mapped_name, tensor_np)
        tensor_count += 1

        if tensor_count % 10 == 0:
            print(f"  Exported {tensor_count} tensors...")

    # Write to file
    print(f"Writing GGUF file with {tensor_count} tensors...")
    gguf_writer.write_header_to_file()
    gguf_writer.write_kv_data_to_file()
    gguf_writer.write_tensors_to_file()
    gguf_writer.close()

    print(f"✓ Language model exported successfully to {output_path}")
    print(f"  Total tensors: {tensor_count}")
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  File size: {file_size_mb:.2f} MB")


def export_vision_encoder_gguf(model: VisionLanguageModel, output_path: str, ftype: str = "f32"):
    """
    Export the vision encoder and modality projector to mmproj GGUF format.

    Args:
        model: The NanoVLM model
        output_path: Path to save the mmproj GGUF file
        ftype: Data type for export ('f32' or 'f16')
    """
    print(f"\nExporting vision encoder to {output_path}")

    cfg = model.cfg

    # Determine output type
    if ftype == "f16":
        output_dtype = GGMLQuantizationType.F16
    else:
        output_dtype = GGMLQuantizationType.F32

    # Create GGUF writer for mmproj (use "clip" architecture for vision models)
    gguf_writer = GGUFWriter(output_path, "clip")

    # Add metadata
    gguf_writer.add_name("NanoVLM Vision Encoder")
    gguf_writer.add_description("NanoVLM Vision Encoder (SigLIP) and Modality Projector")
    gguf_writer.add_author("Hugging Face")
    gguf_writer.add_file_type(output_dtype)

    # Add CLIP modality flags (required by llama.cpp)
    gguf_writer.add_bool("clip.has_vision_encoder", True)
    gguf_writer.add_bool("clip.has_audio_encoder", False)
    
    # Add projector type and scale factor for nanoVLM's pixel shuffle
    # nanoVLM uses MLP projector with pixel shuffle preprocessing
    gguf_writer.add_string("clip.projector_type", "mlp")
    gguf_writer.add_uint32("clip.vision.projector.scale_factor", cfg.mp_pixel_shuffle_factor)

    # Add CLIP vision encoder metadata (required by llama.cpp)
    gguf_writer.add_uint32("clip.vision.embedding_length", cfg.vit_hidden_dim)
    gguf_writer.add_uint32("clip.vision.feed_forward_length", cfg.vit_inter_dim)
    gguf_writer.add_uint32("clip.vision.block_count", cfg.vit_n_blocks)
    gguf_writer.add_uint32("clip.vision.projection_dim", cfg.lm_hidden_dim)
    gguf_writer.add_uint32("clip.vision.attention.head_count", cfg.vit_n_heads)
    gguf_writer.add_float32("clip.vision.attention.layer_norm_epsilon", cfg.vit_ln_eps)
    
    # Image preprocessing parameters
    gguf_writer.add_uint32("clip.vision.image_size", cfg.vit_img_size)
    gguf_writer.add_uint32("clip.vision.patch_size", cfg.vit_patch_size)
    
    # Image normalization (SigLIP uses specific normalization)
    # SigLIP uses 0.5 for both mean and std
    gguf_writer.add_array("clip.vision.image_mean", [0.5, 0.5, 0.5])
    gguf_writer.add_array("clip.vision.image_std", [0.5, 0.5, 0.5])
    
    # Add custom nanoVLM metadata for reference
    gguf_writer.add_string("vision.type", "siglip")
    gguf_writer.add_uint32("vision.output_tokens", cfg.mp_image_token_length)
    gguf_writer.add_uint32("vision.pixel_shuffle_factor", cfg.mp_pixel_shuffle_factor)

    # Get tensor name mapping
    name_map = get_vision_tensor_name_map()

    # Export tensors
    state_dict = model.state_dict()

    print("Exporting vision tensors...")
    tensor_count = 0

    for name, tensor in state_dict.items():
        # Only export vision encoder and projector tensors
        if not (name.startswith("vision_encoder.") or name.startswith("MP.")):
            continue

        # Map tensor name
        mapped_name = None
        if name in name_map:
            mapped_name = name_map[name]
        else:
            # Check for block-specific tensors
            for pattern, template in name_map.items():
                if "{}" in pattern:
                    pattern_parts = pattern.split("{}")
                    if len(pattern_parts) == 2:
                        prefix, suffix = pattern_parts
                        if name.startswith(prefix) and name.endswith(suffix):
                            block_num_str = name[len(prefix):-len(suffix)]
                            if block_num_str.isdigit():
                                mapped_name = template.format(block_num_str)
                                break

        if mapped_name is None:
            print(f"Warning: No mapping found for tensor {name}, skipping")
            continue

        # Convert tensor to numpy
        tensor_np = tensor.cpu().numpy()

        # Convert to target dtype
        # Keep certain tensors as F32 for GGML compatibility
        # GGML has strict type requirements for binary operations (add, mul, etc.)
        needs_f32 = ("norm" in mapped_name or 
                     "position_embd" in mapped_name or 
                     "patch_embd" in mapped_name or
                     "post_ln" in mapped_name)
        
        if ftype == "f16" and not needs_f32:
            tensor_np = tensor_np.astype(np.float16)
        else:
            tensor_np = tensor_np.astype(np.float32)

        # Handle fused QKV tensors - split them into separate Q, K, V tensors
        if "attn_qkv" in mapped_name:
            # Split QKV tensor into Q, K, V
            # Shape: [3*hidden_dim, hidden_dim] for weight, [3*hidden_dim] for bias
            if "weight" in mapped_name:
                # Weight tensor: [3*hidden_dim, hidden_dim]
                q, k, v = np.split(tensor_np, 3, axis=0)
                
                base_name = mapped_name.replace("attn_qkv.weight", "attn_{}.weight")
                gguf_writer.add_tensor(base_name.replace("{}", "q"), q)
                gguf_writer.add_tensor(base_name.replace("{}", "k"), k)
                gguf_writer.add_tensor(base_name.replace("{}", "v"), v)
                tensor_count += 3
            else:
                # Bias tensor: [3*hidden_dim]
                q, k, v = np.split(tensor_np, 3, axis=0)
                
                base_name = mapped_name.replace("attn_qkv.bias", "attn_{}.bias")
                gguf_writer.add_tensor(base_name.replace("{}", "q"), q)
                gguf_writer.add_tensor(base_name.replace("{}", "k"), k)
                gguf_writer.add_tensor(base_name.replace("{}", "v"), v)
                tensor_count += 3
        else:
            # Add tensor to GGUF normally
            gguf_writer.add_tensor(mapped_name, tensor_np)
            tensor_count += 1

        if tensor_count % 10 == 0:
            print(f"  Exported {tensor_count} tensors...")

    # Write to file
    print(f"Writing mmproj GGUF file with {tensor_count} tensors...")
    gguf_writer.write_header_to_file()
    gguf_writer.write_kv_data_to_file()
    gguf_writer.write_tensors_to_file()
    gguf_writer.close()

    print(f"✓ Vision encoder exported successfully to {output_path}")
    print(f"  Total tensors: {tensor_count}")
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  File size: {file_size_mb:.2f} MB")


def main():
    parser = argparse.ArgumentParser(
        description="Export NanoVLM to GGUF format for llama.cpp"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to NanoVLM model directory or Hugging Face repo ID"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./gguf_models",
        help="Output directory for GGUF files"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="nanovlm",
        help="Base name for output files"
    )
    parser.add_argument(
        "--ftype",
        type=str,
        choices=["f32", "f16"],
        default="f16",
        help="Output data type (f32 or f16)"
    )
    parser.add_argument(
        "--export_lm",
        action="store_true",
        default=True,
        help="Export language model"
    )
    parser.add_argument(
        "--export_vision",
        action="store_true",
        default=True,
        help="Export vision encoder (mmproj)"
    )

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    print(f"Loading NanoVLM from {args.model_path}...")
    model = VisionLanguageModel.from_pretrained(args.model_path)
    model.eval()

    cfg = model.cfg

    print(f"Model loaded successfully")
    print(f"  Vision encoder: {cfg.vit_n_blocks} blocks, {cfg.vit_hidden_dim} hidden dim")
    print(f"  Language model: {cfg.lm_n_blocks} blocks, {cfg.lm_hidden_dim} hidden dim")
    print(f"  Vocabulary size: {cfg.lm_vocab_size}")

    # Export language model
    if args.export_lm:
        lm_output_path = os.path.join(
            args.output_dir,
            f"{args.model_name}-{args.ftype}.gguf"
        )
        export_language_model_gguf(model, lm_output_path, args.ftype)

    # Export vision encoder
    if args.export_vision:
        vision_output_path = os.path.join(
            args.output_dir,
            f"{args.model_name}-mmproj-{args.ftype}.gguf"
        )
        export_vision_encoder_gguf(model, vision_output_path, args.ftype)

    print("\n" + "="*60)
    print("Export complete!")
    print("="*60)
    print("\nTo use with llama.cpp:")
    print(f"  1. Copy {args.model_name}-{args.ftype}.gguf to llama.cpp/models/")
    print(f"  2. Copy {args.model_name}-mmproj-{args.ftype}.gguf to llama.cpp/models/")
    print(f"  3. Run: ./llama-cli -m models/{args.model_name}-{args.ftype}.gguf \\")
    print(f"           --mmproj models/{args.model_name}-mmproj-{args.ftype}.gguf \\")
    print(f"           --image path/to/image.jpg \\")
    print(f"           -p \"Describe this image.\"")
    print("\nNote: You may need to quantize the model further using llama.cpp's quantization tools.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nError during export: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
