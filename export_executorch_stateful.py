"""
Export nanoVLM to ExecuTorch format with STATEFUL KV cache.

This uses register_buffer() to make KV cache internal state, matching ExecuTorch's official LLM pattern.
The decoder takes only (embeddings, position_ids) and returns only (hidden_states).

Usage:
    python export_executorch_stateful.py --checkpoint lusxvr/nanoVLM --output_dir executorch_models_stateful
"""

import argparse
import os
import torch
from torch.export import Dim
from torch.nn.attention import SDPBackend
from models.vision_language_model import VisionLanguageModel


class StatefulDecoder(torch.nn.Module):
    """
    Decoder wrapper with KV cache as internal state (using register_buffer).

    This matches ExecuTorch's official LLM pattern where KV cache is managed internally.
    Inspired by: /home/bowserj/executorch/examples/models/llama/attention.py
    """
    def __init__(self, decoder, config, max_seq_len=None):
        super().__init__()
        self.decoder = decoder
        self.n_blocks = config.lm_n_blocks
        self.n_kv_heads = config.lm_n_kv_heads
        self.head_dim = config.lm_hidden_dim // config.lm_n_heads
        # Allow overriding max_seq_len to reduce KV cache buffer size
        self.max_seq_len = max_seq_len if max_seq_len is not None else config.lm_max_position_embeddings

        # Register KV cache buffers for each layer
        # These persist across forward() calls!
        for i in range(self.n_blocks):
            k_shape = (1, self.n_kv_heads, self.max_seq_len, self.head_dim)
            v_shape = (1, self.n_kv_heads, self.max_seq_len, self.head_dim)

            self.register_buffer(f"k_cache_{i}", torch.zeros(k_shape))
            self.register_buffer(f"v_cache_{i}", torch.zeros(v_shape))

    def forward(self, embeddings: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with internal KV cache management.

        Args:
            embeddings: [batch_size, seq_len, hidden_dim]
            position_ids: [batch_size, seq_len] - position indices

        Returns:
            hidden_states: [batch_size, seq_len, hidden_dim]
        """
        # Build KV cache list from buffers
        # Pass the full accumulated cache to the decoder
        kv_cache = []
        for i in range(self.n_blocks):
            k_buf = getattr(self, f"k_cache_{i}")
            v_buf = getattr(self, f"v_cache_{i}")
            # Pass full buffers - decoder will handle indexing
            kv_cache.append({'key': k_buf, 'value': v_buf})

        # Run decoder - it will use existing KV cache and extend it
        hidden_states, new_kv_cache = self.decoder(
            embeddings,
            attention_mask=None,
            kv_cache=kv_cache,
            position_ids=position_ids
        )

        # Update buffers with new cache using index_put (export-compatible)
        # Use position_ids directly as indices
        for i in range(self.n_blocks):
            if new_kv_cache[i] is not None:
                new_k = new_kv_cache[i]['key']
                new_v = new_kv_cache[i]['value']

                k_buf = getattr(self, f"k_cache_{i}")
                v_buf = getattr(self, f"v_cache_{i}")

                # Use index_put_ with position_ids as the index
                # This updates cache[:, :, position_ids, :] = new_values
                torch.ops.aten.index_put_(
                    k_buf,
                    [None, None, position_ids.reshape(-1), None],
                    new_k,
                    accumulate=False
                )
                torch.ops.aten.index_put_(
                    v_buf,
                    [None, None, position_ids.reshape(-1), None],
                    new_v,
                    accumulate=False
                )

        return hidden_states


def export_to_executorch(checkpoint_path: str, output_dir: str, quantize: bool = False, max_seq_len: int = None):
    """
    Export nanoVLM to ExecuTorch format with stateful KV cache.

    Args:
        checkpoint_path: Path to model checkpoint or HF repo
        output_dir: Directory to save ExecuTorch model
        quantize: Whether to apply int8 quantization
        max_seq_len: Maximum sequence length for KV cache buffers (default: use model config)
    """
    print(f"Loading model from {checkpoint_path}...")
    vlm_model = VisionLanguageModel.from_pretrained(checkpoint_path)
    vlm_model.eval()

    cfg = vlm_model.cfg
    os.makedirs(output_dir, exist_ok=True)

    # Export embeddings and LM head BEFORE quantization
    print("\nExporting embedding layers (before quantization)...")

    # Token embedding
    class TokenEmbeddingModule(torch.nn.Module):
        def __init__(self, embedding):
            super().__init__()
            self.embedding = embedding

        def forward(self, input_ids):
            return self.embedding(input_ids)

    token_embedding_module = TokenEmbeddingModule(vlm_model.decoder.token_embedding)
    token_embedding_module.eval()

    example_input_ids = torch.randint(0, cfg.lm_vocab_size, (1, 128), dtype=torch.long)
    seq_len_dim = Dim("seq_len", min=1, max=cfg.lm_max_position_embeddings)

    token_embedding_program = torch.export.export(
        token_embedding_module,
        (example_input_ids,),
        dynamic_shapes={"input_ids": {1: seq_len_dim}},
        strict=False
    )
    print("   ✅ Token embedding exported")

    # LM head
    class LMHeadModule(torch.nn.Module):
        def __init__(self, lm_head):
            super().__init__()
            self.lm_head = lm_head

        def forward(self, hidden_states):
            return self.lm_head(hidden_states)

    lm_head_module = LMHeadModule(vlm_model.decoder.head)
    lm_head_module.eval()

    example_hidden = torch.randn(1, 128, cfg.lm_hidden_dim)
    lm_head_seq_dim = Dim("lm_head_seq", min=1, max=cfg.lm_max_position_embeddings)

    lm_head_program = torch.export.export(
        lm_head_module,
        (example_hidden,),
        dynamic_shapes={"hidden_states": {1: lm_head_seq_dim}},
        strict=False
    )
    print("   ✅ LM head exported")

    # Apply quantization if requested
    if quantize:
        print("Applying int8 weight-only quantization...")
        try:
            from torchao.quantization import quantize_, int8_weight_only

            quantize_(vlm_model.vision_encoder, int8_weight_only())
            quantize_(vlm_model.MP, int8_weight_only())
            quantize_(vlm_model.decoder, int8_weight_only())
            print("✅ Model quantized (int8 weight-only)")
        except ImportError:
            print("⚠️  torchao not installed, skipping quantization")
            quantize = False

    print("\nExporting with torch.export...")

    # Vision encoder
    print("\n1. Vision encoding signature...")
    img_size = cfg.vit_img_size
    example_image = torch.randn(1, 3, img_size, img_size)

    class VisionEncoderModule(torch.nn.Module):
        def __init__(self, encoder):
            super().__init__()
            self.encoder = encoder

        def forward(self, images):
            return self.encoder(images)

    vision_module = VisionEncoderModule(vlm_model.vision_encoder)
    with torch.nn.attention.sdpa_kernel([SDPBackend.MATH]), torch.no_grad():
        vision_program = torch.export.export(
            vision_module,
            (example_image,),
            strict=False
        )
    print(f"   ✅ Vision encoding exported")

    # Modality projection
    print("\n2. Modality projection signature...")
    num_patches = (cfg.vit_img_size // cfg.vit_patch_size) ** 2
    example_vision_features = torch.randn(1, num_patches, cfg.vit_hidden_dim)

    class ProjectionModule(torch.nn.Module):
        def __init__(self, projector):
            super().__init__()
            self.projector = projector

        def forward(self, features):
            return self.projector(features)

    projection_module = ProjectionModule(vlm_model.MP)
    projection_program = torch.export.export(
        projection_module,
        (example_vision_features,),
        strict=False
    )
    print(f"   ✅ Modality projection exported")

    # Create stateful decoder wrapper
    print("\n3. Creating stateful decoder (with internal KV cache)...")
    if max_seq_len:
        print(f"   Using custom max_seq_len={max_seq_len} (reduces KV cache buffer size)")
    stateful_decoder = StatefulDecoder(vlm_model.decoder, cfg, max_seq_len=max_seq_len)
    stateful_decoder.eval()

    # Calculate and print KV cache size
    actual_max_seq = max_seq_len if max_seq_len else cfg.lm_max_position_embeddings
    kv_size_bytes = cfg.lm_n_blocks * 2 * cfg.lm_n_kv_heads * actual_max_seq * (cfg.lm_hidden_dim // cfg.lm_n_heads) * 4
    print(f"   KV cache buffer size: {kv_size_bytes / (1024**3):.3f} GB ({kv_size_bytes / (1024**2):.0f} MB)")

    # Export with dynamic sequence length
    seq_dim = Dim("seq_len", min=1, max=cfg.lm_max_position_embeddings)

    # Prefill example
    print("   Exporting prefill signature (seq_len > 1)...")
    prefill_embeddings = torch.randn(1, 128, cfg.lm_hidden_dim)
    prefill_position_ids = torch.arange(0, 128, dtype=torch.long).unsqueeze(0)

    prefill_dynamic_shapes = {
        "embeddings": {1: seq_dim},
        "position_ids": {1: seq_dim}
    }

    with torch.nn.attention.sdpa_kernel([SDPBackend.MATH]), torch.no_grad():
        decode_program = torch.export.export(
            stateful_decoder,
            (prefill_embeddings, prefill_position_ids),
            dynamic_shapes=prefill_dynamic_shapes,
            strict=False
        )
    print(f"   ✅ Stateful decoder exported (handles both prefill and decode)")
    print(f"      - Input: (embeddings, position_ids)")
    print(f"      - Output: (hidden_states) only")
    print(f"      - KV cache managed internally as buffers")

    # Save .pt2 files
    print("\nSaving torch.export .pt2 files...")
    torch.export.save(vision_program, os.path.join(output_dir, "vision_encoder.pt2"))
    torch.export.save(projection_program, os.path.join(output_dir, "modality_projector.pt2"))
    torch.export.save(decode_program, os.path.join(output_dir, "language_decoder.pt2"))
    torch.export.save(token_embedding_program, os.path.join(output_dir, "token_embedding.pt2"))
    torch.export.save(lm_head_program, os.path.join(output_dir, "lm_head.pt2"))
    print("   ✅ Saved .pt2 files")

    # Convert to ExecuTorch
    print("\nConverting to ExecuTorch format...")

    try:
        from executorch.exir import to_edge

        print("   Converting to edge dialect...")
        vision_edge = to_edge(vision_program)
        projection_edge = to_edge(projection_program)
        decode_edge = to_edge(decode_program)
        token_embedding_edge = to_edge(token_embedding_program)
        lm_head_edge = to_edge(lm_head_program)
        print("   ✅ Converted to edge dialect")

        # Convert to ExecuTorch
        vision_et = vision_edge.to_executorch()
        projection_et = projection_edge.to_executorch()
        decode_et = decode_edge.to_executorch()
        token_embedding_et = token_embedding_edge.to_executorch()
        lm_head_et = lm_head_edge.to_executorch()
        print("   ✅ Converted to ExecuTorch format")

        # Save models
        with open(os.path.join(output_dir, "vision_encoder.pte"), "wb") as f:
            f.write(vision_et.buffer)
        with open(os.path.join(output_dir, "modality_projector.pte"), "wb") as f:
            f.write(projection_et.buffer)
        with open(os.path.join(output_dir, "language_decoder.pte"), "wb") as f:
            f.write(decode_et.buffer)
        with open(os.path.join(output_dir, "token_embedding.pte"), "wb") as f:
            f.write(token_embedding_et.buffer)
        with open(os.path.join(output_dir, "lm_head.pte"), "wb") as f:
            f.write(lm_head_et.buffer)

        print(f"\n✅ ExecuTorch models saved to {output_dir}:")
        print(f"   - vision_encoder.pte")
        print(f"   - modality_projector.pte")
        print(f"   - language_decoder.pte (STATEFUL - single model for prefill & decode)")
        print(f"   - token_embedding.pte")
        print(f"   - lm_head.pte")

    except Exception as e:
        print(f"\n⚠️  ExecuTorch conversion failed: {type(e).__name__}: {str(e)[:200]}")
        print("   Exported programs saved as .pt2 files instead")

    # Save config
    import json
    from dataclasses import asdict
    config_path = os.path.join(output_dir, "config.json")
    with open(config_path, 'w') as f:
        json.dump(asdict(cfg), f, indent=2)
    print(f"   - config.json")


def main():
    parser = argparse.ArgumentParser(description='Export nanoVLM to ExecuTorch with stateful KV cache')
    parser.add_argument(
        '--checkpoint',
        type=str,
        default='lusxvr/nanoVLM',
        help='Model checkpoint path or HuggingFace repo'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='executorch_models_stateful',
        help='Output directory for ExecuTorch models'
    )
    parser.add_argument(
        '--quantize',
        action='store_true',
        help='Apply int8 quantization to reduce model size'
    )
    parser.add_argument(
        '--max-seq-len',
        type=int,
        default=None,
        help='Maximum sequence length for KV cache (default: use model config, typically 8192). Use 2048 to reduce memory (270MB vs 1GB)'
    )

    args = parser.parse_args()

    export_to_executorch(args.checkpoint, args.output_dir, quantize=args.quantize, max_seq_len=args.max_seq_len)


if __name__ == '__main__':
    main()
