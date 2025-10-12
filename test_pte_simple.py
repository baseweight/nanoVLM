"""
Simple test to verify .pte files can be loaded.
"""
import os
import sys

model_dir = sys.argv[1] if len(sys.argv) > 1 else "executorch_models_dynamic"

print(f"Testing .pte files in {model_dir}...")

try:
    from executorch.extension.pybindings.portable_lib import _load_for_executorch
except ImportError:
    print("❌ ExecuTorch not installed. Install with: pip install executorch")
    sys.exit(1)

files = [
    "vision_encoder.pte",
    "modality_projector.pte",
    "language_decoder_prefill.pte",
    "language_decoder_decode.pte"
]

for filename in files:
    filepath = os.path.join(model_dir, filename)
    if not os.path.exists(filepath):
        print(f"⚠️  {filename}: NOT FOUND")
        continue

    print(f"\nLoading {filename}...", flush=True)
    try:
        module = _load_for_executorch(filepath)
        print(f"✅ {filename}: Loaded successfully")
    except Exception as e:
        print(f"❌ {filename}: Failed to load - {type(e).__name__}: {str(e)[:100]}")

print("\nDone!")
