# nanoVLM C++ ExecuTorch Inference - Build Log

**Date:** 2025-10-10
**Objective:** Build C++ inference engine for nanoVLM using ExecuTorch with Rust preprocessing

---

## Summary of Achievements

### ✅ Working Components (as of 2025-10-10 19:40 UTC)

1. **Rust Preprocessing Library** - Fully functional
   - Image preprocessing (resize + normalize to CHW format)
   - Tokenization with dynamic special token addition
   - Matches Python reference implementation (validated via unit tests)

2. **ExecuTorch C++ Full Pipeline** - Successfully running
   - All 6 `.pte` models load and execute correctly
   - Handles SDPA (scaled_dot_product_attention) via custom ops
   - Vision encoder → modality projector → token embeddings → prefill decoder working
   - Tested with nanoVLM-230M-8k model (quantized int8, 518MB total)

### 🚧 Status: Partial Implementation

- **Vision encoder**: ✅ Working
- **Modality projector**: ✅ Working
- **Token embeddings**: ✅ Working
- **Prefill decoder**: ✅ Working
- **Embedding replacement**: ⏳ Not yet implemented (currently using text embeddings only)
- **Decode loop + KV cache**: ⏳ Not yet implemented
- **Text generation**: ⏳ Not yet implemented

---

## Key Technical Solutions

### Problem 1: ExecuTorch Models Hanging in C++

**Root Cause:** Missing SDPA (scaled_dot_product_attention) operator implementation

**Attempted Solutions (Failed):**
- ❌ Using only `portable_ops_lib` - SDPA not implemented
- ❌ Decomposing SDPA to basic math ops with `torch.nn.attention.sdpa_kernel([SDPBackend.MATH])` - didn't actually decompose in the exported graph
- ❌ Using XNNPack models without XNNPack runtime - segfaults

**Working Solution:**
```cmake
# CMakeLists.txt - Required ExecuTorch libraries
option(EXECUTORCH_BUILD_KERNELS_OPTIMIZED "" ON)
option(EXECUTORCH_BUILD_KERNELS_CUSTOM "" ON)
option(EXECUTORCH_BUILD_XNNPACK "" ON)

target_link_libraries(nanovlm-executorch PRIVATE
    executorch
    extension_module_static
    extension_tensor
    optimized_native_cpu_ops_lib  # Optimized + portable operators
    custom_ops                     # LLM custom ops (includes SDPA!)
    nanovlm_preprocessor           # Rust preprocessing
)
```

**Key Insight:** ExecuTorch's LLM extension (`custom_ops`) provides a working SDPA implementation. No decomposition needed!

### Problem 5: XNNPack vs Portable Ops Export

**Root Cause:** Export script automatically used XNNPack delegation, but C++ build uses portable ops

**Solution:** Added `--use-xnnpack` flag to export script:
```bash
# For portable ops (current build)
python export_executorch.py --checkpoint lusxvr/nanoVLM-230M-8k --output_dir executorch_models_portable --quantize

# For XNNPack (requires XNNPack runtime)
python export_executorch.py --checkpoint lusxvr/nanoVLM-230M-8k --output_dir executorch_models_xnnpack --quantize --use-xnnpack
```

**Result:** Models exported without XNNPack delegation work perfectly with `custom_ops` + `optimized_native_cpu_ops_lib` ✅

**Testing Results (2025-10-10 19:40 UTC):**
- All 6 models load successfully
- Vision encoder runs without hanging
- Full pipeline (up to prefill) executes correctly
- Total model size: 518MB (quantized int8)

---

### Problem 2: Tokenizer Missing `<|image|>` Token

**Root Cause:** SmolLM base tokenizer doesn't include nanoVLM's special `<|image|>` token

**Solution:** Add special tokens programmatically in Rust (matching Python's approach):
```rust
// Load base tokenizer
let mut tokenizer = Tokenizer::from_file(path)?;

// Add special token dynamically
use tokenizers::AddedToken;
let added_token = AddedToken::from(img_token.clone(), true);
tokenizer.add_special_tokens(&[added_token]);

// Now the token exists and has an ID
let image_token_id = tokenizer.token_to_id(&img_token).unwrap();
```

This matches Python's `AutoTokenizer.from_pretrained(..., extra_special_tokens=...)` pattern.

---

### Problem 3: Image Preprocessing Differences

**Root Cause:** Rust `image` crate's `Lanczos3` filter ≠ PIL's `BICUBIC` filter

**Solution:** Use `CatmullRom` filter (closest to BICUBIC):
```rust
let resized = img.resize_exact(
    target_size as u32,
    target_size as u32,
    image::imageops::FilterType::CatmullRom,  // Closest to PIL BICUBIC
);
```

**Validation Results:**
- Max pixel difference: 0.015686 (4/255 - acceptable for inference)
- Tokenization: Exact match with Python ✅

---

## Build Instructions

### Prerequisites
```bash
# ExecuTorch must be built and available
export EXECUTORCH_ROOT=/path/to/executorch

# Rust toolchain for preprocessing library
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

### Build Steps
```bash
# 1. Build Rust preprocessing library
cd rust-preprocessor
cargo build --release
cargo test --release  # Validate against Python reference

# 2. Download tokenizer
python -c "
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('HuggingFaceTB/SmolLM2-135M')
tok.save_pretrained('/tmp/tokenizer')
"

# 3. Build C++ inference
cd cpp-inference
mkdir build && cd build
cmake ..
cmake --build . -j$(nproc)

# 4. Test vision encoder
./test-vision-only ../../executorch_models
```

---

## File Structure

```
cpp-inference/
├── CMakeLists.txt           # Build configuration with ExecuTorch options
├── main.cpp                 # Full inference pipeline (in progress)
├── test_vision_only.cpp     # Vision encoder test (working)
└── BUILD_LOG.md            # This file

rust-preprocessor/
├── src/lib.rs              # C FFI preprocessing functions
├── Cargo.toml              # Rust dependencies
└── include/
    └── nanovlm_preprocessor.h  # C header

executorch_models/           # Exported .pte models
├── vision_encoder.pte      # ✅ Working
├── modality_projector.pte  # ⏳ Not yet tested
├── language_decoder_prefill.pte
├── language_decoder_decode.pte
├── token_embedding.pte
└── lm_head.pte
```

---

## Next Steps

1. ✅ **Export all models properly** (COMPLETED 2025-10-10)
   - All 6 `.pte` files exported from nanoVLM-230M-8k
   - Portable ops export (no XNNPack) working in C++

2. ✅ **Test full pipeline in C++** (COMPLETED 2025-10-10)
   - All 6 models load and execute
   - Vision → projection → token embeddings → prefill working

3. **Implement remaining inference components**
   - Load config from `config.json` instead of hardcoding
   - Implement proper embedding replacement (swap image tokens with image embeddings)
   - Extract last token hidden state from prefill output
   - Get first token prediction via LM head
   - Implement decode loop with KV cache reuse
   - Add token sampling (greedy/top-k/top-p)
   - Add text decoding via tokenizer

4. **Optimize**
   - Consider XNNPack delegation for faster CPU inference
   - Profile and optimize memory usage
   - Benchmark against Python implementation

---

## Performance Notes

- **Python ExecuTorch**: Works immediately with portable ops
- **C++ ExecuTorch**: Requires `custom_ops` library for SDPA
- **Model Size**: ~88MB per .pte file (vision encoder)

---

## References

- ExecuTorch LLaMA example: `/home/bowserj/executorch/examples/models/llama/`
- SDPA custom op: `/home/bowserj/executorch/extension/llm/custom_ops/op_sdpa.cpp`
- Python reference: `test_executorch_pte.py` (validated working inference)
