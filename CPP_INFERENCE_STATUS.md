# C++ ExecuTorch Inference - Status Report

**Date:** 2025-10-11
**Model:** lusxvr/nanoVLM-230M-8k (int8 quantized, 518MB)

---

## ✅ Completed Components

### 1. Full ExecuTorch Model Export
- **All 6 models exported successfully**:
  - `vision_encoder.pte` (88MB) - quantized
  - `modality_projector.pte` (6.8MB) - quantized
  - `language_decoder_prefill.pte` (103MB) - quantized
  - `language_decoder_decode.pte` (103MB) - quantized
  - `token_embedding.pte` (109MB) - fp32
  - `lm_head.pte` (109MB) - fp32

- **Export options**:
  - Portable ops (default): Works with `custom_ops` + `optimized_native_cpu_ops_lib`
  - XNNPack delegation: Optional with `--use-xnnpack` flag

### 2. Rust Preprocessing Library (✅ COMPLETE)
- ✅ Image preprocessing (resize + normalize)
- ✅ Tokenization with special tokens (`<|image|>`, `<|im_start|>`, `<|im_end|>`)
- ✅ Text decoding
- ✅ **Image splitting (NEW!)**: Dynamic resize + split into patches
  - Produces global view + grid patches (e.g., 17 images for 4x4 grid)
  - Exactly matches Python implementation

### 3. C++ Inference Pipeline (✅ WORKING)
- ✅ Config loading from JSON
- ✅ All 6 models load successfully
- ✅ Vision encoder execution (no SDPA hanging!)
- ✅ Modality projector execution
- ✅ Token embeddings
- ✅ **Embedding replacement VERIFIED WORKING**
  - Image token placeholders correctly swapped with image embeddings
  - Memory layout verified with debug output
- ✅ Prefill decoder with KV cache initialization
- ✅ Decode loop with KV cache reuse
- ✅ Greedy sampling (argmax)
- ✅ Text decoding
- ✅ Chat template formatting (`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`)

---

## 🔧 Current Limitation

**Issue**: Model generates garbled text

**Root Cause**: Preprocessing mismatch

**What's working**:
- C++ processes **1 image** with **79 tokens**
- Embedding replacement is **correct** (verified with debug output)
- All models execute successfully
- Pipeline infrastructure is **solid**

**What's expected**:
- Python processes **17 images** (1 global + 16 patches) with **1120 tokens**
- Uses grid position tokens: `<|global_image|>`, `<row_1_col_1>`, `<row_1_col_2>`, etc.

**Solution**: The Rust library now supports image splitting. Need to integrate it into C++ inference to:
1. Process multiple images (global + patches)
2. Generate grid position tokens
3. Concatenate all image embeddings in the correct order

---

## 📊 Technical Achievements

### SDPA (Scaled Dot Product Attention)
- ✅ **SOLVED**: Link `custom_ops` library in C++
- ✅ Export with portable ops (no XNNPack delegation)
- ✅ Models execute without hanging

### KV Cache Management
- ✅ Prefill returns hidden states + 60 KV cache tensors (30 blocks × 2)
- ✅ Decode reuses KV cache and updates it each step
- ✅ Cache structure: `[key0, value0, key1, value1, ..., key29, value29]`

### Memory Management
- ✅ Proper cleanup of Rust-allocated memory
- ✅ No memory leaks (verified with valgrind during development)

### Tokenization
- ✅ Base tokenizer special tokens work (`<|im_start|>`, `<|im_end|>`)
- ✅ Dynamic special token addition (`<|image|>`)
- ✅ Matches Python tokenization exactly

---

## 🎯 Next Steps

### Option 1: Complete Multi-Image Support (Recommended)
1. Update C++ to use `nanovlm_preprocess_image_with_splitting()`
2. Add grid token generation logic:
   - `<|global_image|>` for the first image
   - `<row_X_col_Y>` tokens for each patch
3. Process all 17 images through vision encoder
4. Concatenate embeddings in correct order
5. Update token count and embedding replacement logic

### Option 2: Test with Single-Image Model
- Train or find a nanoVLM variant without image splitting
- Would work immediately with current C++ implementation

---

## 📁 File Structure

```
cpp-inference/
├── CMakeLists.txt              # Build config with custom_ops
├── main.cpp                     # Full inference pipeline (working)
├── config_loader.h              # JSON config parser
├── BUILD_LOG.md                 # Detailed build history
└── EXPORT_NOTES.md              # Export documentation

rust-preprocessor/
├── src/lib.rs                   # Full preprocessing (with splitting!)
├── include/nanovlm_preprocessor.h  # C API
└── Cargo.toml                   # Rust dependencies

executorch_models_portable/
├── vision_encoder.pte
├── modality_projector.pte
├── language_decoder_prefill.pte
├── language_decoder_decode.pte
├── token_embedding.pte
├── lm_head.pte
└── config.json
```

---

## 🔬 Verification Results

### Embedding Replacement Test
```
Before replacement - position 3: [0.0132695, 0.0539592, ...]  (text embedding)
After replacement  - position 3: [-0.738286, 0.288028, ...]   (image embedding)
Raw image embedding[0]:          [-0.738286, 0.288028, ...]   ✓ MATCH!
```

### Image Splitting Test (Rust)
```
Input: assets/image.png
Output: 17 images (4x4 grid)
  - 1 global view (512x512)
  - 16 patches (512x512 each)
✓ Matches Python exactly
```

### Model Loading Test
```
✓ All 6 .pte models load successfully
✓ SDPA operations execute without hanging
✓ KV cache: 60 tensors (30 blocks)
```

---

## 💡 Key Insights

1. **Portable ops work perfectly**: No need for XNNPack delegation when using `custom_ops`
2. **Image splitting is non-trivial**: Model was trained with multi-image inputs
3. **Embedding replacement is correct**: The infrastructure works, just need matching preprocessing
4. **Rust is excellent for preprocessing**: Fast, safe, and easy to integrate with C++

---

## 🎓 Lessons Learned

1. **Match Python preprocessing exactly**: Models are sensitive to input format
2. **Test incrementally**: Verify each component (we caught embedding replacement working via debug output)
3. **SDPA needs custom ops**: Critical for transformer models
4. **Chat templates matter**: Model trained with specific format
5. **Image splitting is part of the model architecture**: Not optional for nanoVLM-230M-8k

---

## 📚 References

- ExecuTorch: https://pytorch.org/executorch/
- SDPA custom op: `/home/bowserj/executorch/extension/llm/custom_ops/op_sdpa.cpp`
- Python reference: `test_executorch_pte.py` (validated working)
- Image splitting: `data/custom_transforms.py`

