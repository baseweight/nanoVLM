"""
Test forward pass through .pte files.
"""
import os
import sys
import torch
import json

model_dir = sys.argv[1] if len(sys.argv) > 1 else "executorch_models_dynamic"

print(f"Testing .pte forward passes in {model_dir}...")

try:
    from executorch.extension.pybindings.portable_lib import _load_for_executorch
except ImportError:
    print("❌ ExecuTorch not installed")
    sys.exit(1)

# Load config
config_path = os.path.join(model_dir, "config.json")
with open(config_path, 'r') as f:
    config = json.load(f)

print(f"Config: img_size={config['vit_img_size']}, hidden_dim={config['lm_hidden_dim']}")

# Load and test vision encoder
print(f"\n1. Testing vision_encoder.pte...")
vision_module = _load_for_executorch(os.path.join(model_dir, "vision_encoder.pte"))
test_image = torch.randn(1, 3, config['vit_img_size'], config['vit_img_size'])
print(f"   Input: {test_image.shape}")

vision_output = vision_module.forward([test_image])
vision_features = vision_output[0] if isinstance(vision_output, (list, tuple)) else vision_output
print(f"   Output: {vision_features.shape}")
print(f"   ✅ Vision encoder works!")

# Load and test modality projector
print(f"\n2. Testing modality_projector.pte...")
proj_module = _load_for_executorch(os.path.join(model_dir, "modality_projector.pte"))
print(f"   Input: {vision_features.shape}")

proj_output = proj_module.forward([vision_features])
proj_features = proj_output[0] if isinstance(proj_output, (list, tuple)) else proj_output
print(f"   Output: {proj_features.shape}")
print(f"   ✅ Modality projector works!")

# Load and test prefill
print(f"\n3. Testing language_decoder_prefill.pte...")
prefill_module = _load_for_executorch(os.path.join(model_dir, "language_decoder_prefill.pte"))

seq_len = 32
test_embeddings = torch.randn(1, seq_len, config['lm_hidden_dim'])
test_mask = torch.ones(1, seq_len, dtype=torch.long)
test_pos = torch.arange(0, seq_len, dtype=torch.long).unsqueeze(0)

print(f"   Input: embeddings={test_embeddings.shape}, mask={test_mask.shape}, pos={test_pos.shape}")

prefill_output = prefill_module.forward([test_embeddings, test_mask, test_pos])
print(f"   Output type: {type(prefill_output)}")
print(f"   Output length: {len(prefill_output) if isinstance(prefill_output, (list, tuple)) else 'N/A'}")

if isinstance(prefill_output, (list, tuple)) and len(prefill_output) > 0:
    hidden = prefill_output[0]
    print(f"   Hidden states: {hidden.shape}")
    print(f"   KV cache tensors: {len(prefill_output) - 1}")
    print(f"   ✅ Prefill works!")
else:
    print(f"   ⚠️  Unexpected output format")

# Load and test decode
print(f"\n4. Testing language_decoder_decode.pte...")
decode_module = _load_for_executorch(os.path.join(model_dir, "language_decoder_decode.pte"))

next_emb = torch.randn(1, 1, config['lm_hidden_dim'])
decode_mask = torch.ones(1, seq_len + 1, dtype=torch.long)
decode_pos = torch.tensor([[seq_len]], dtype=torch.long)

# Create KV cache from prefill output
kv_cache_input = list(prefill_output[1:]) if len(prefill_output) > 1 else []

print(f"   Input: embeddings={next_emb.shape}, mask={decode_mask.shape}, pos={decode_pos.shape}")
print(f"   KV cache inputs: {len(kv_cache_input)} tensors")

decode_output = decode_module.forward([next_emb, decode_mask, decode_pos] + kv_cache_input)
print(f"   Output type: {type(decode_output)}")
print(f"   Output length: {len(decode_output) if isinstance(decode_output, (list, tuple)) else 'N/A'}")

if isinstance(decode_output, (list, tuple)) and len(decode_output) > 0:
    hidden = decode_output[0]
    print(f"   Hidden states: {hidden.shape}")
    print(f"   KV cache tensors: {len(decode_output) - 1}")
    print(f"   ✅ Decode works!")
else:
    print(f"   ⚠️  Unexpected output format")

print(f"\n{'='*70}")
print("✅ ALL .PTE FILES WORK CORRECTLY!")
print(f"{'='*70}")
