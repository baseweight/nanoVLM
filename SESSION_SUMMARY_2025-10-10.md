# nanoVLM C++ ExecuTorch - Session Summary

**Date:** 2025-10-10 19:45 UTC  
**Objective:** Export full nanoVLM pipeline to ExecuTorch and test in C++

---

## ✅ Achievements

### 1. Fixed Export Script for Portable Ops
- Added `--use-xnnpack` flag to export script
- Default behavior: portable ops (compatible with `custom_ops` + `optimized_native_cpu_ops_lib`)
- Optional: XNNPack delegation with `--use-xnnpack` flag

### 2. Exported Full Pipeline (nanoVLM-230M-8k)
Successfully exported all 6 models with int8 quantization:
- `vision_encoder.pte` (88MB) - quantized
- `modality_projector.pte` (6.8MB) - quantized
- `language_decoder_prefill.pte` (103MB) - quantized
- `language_decoder_decode.pte` (103MB) - quantized
- `token_embedding.pte` (109MB) - fp32
- `lm_head.pte` (109MB) - fp32
- **Total: 518MB**

Export command:
```bash
python export_executorch.py \
    --checkpoint lusxvr/nanoVLM-230M-8k \
    --output_dir executorch_models_portable \
    --quantize
```

### 3. Successful C++ Testing
All models load and execute correctly:
```
✅ Vision encoder - no hanging!
✅ Modality projector
✅ Token embeddings
✅ Prefill decoder (returns hidden states + 60 KV cache tensors)
```

Test command:
```bash
cd cpp-inference/build
./nanovlm-executorch ../../executorch_models_portable ../../assets/image.png "Describe this image"
```

---

## Key Technical Solutions

### SDPA (Scaled Dot Product Attention)
- **Working Solution:** Link `custom_ops` library in C++ build
- ExecuTorch LLM extension provides SDPA implementation
- No decomposition needed in Python export
- Models work with portable ops (no XNNPack required)

### Portable Ops vs XNNPack
- **Current build:** `custom_ops` + `optimized_native_cpu_ops_lib`
- **Export method:** Portable ops (default, no `--use-xnnpack` flag)
- **Result:** Models load and execute successfully ✅

---

## Current Pipeline Status

### ✅ Working Components
1. Rust preprocessing (image + tokenization)
2. Vision encoder → features
3. Modality projector → image embeddings
4. Token embedding → text embeddings
5. Prefill decoder → hidden states + KV cache

### ⏳ TODO (Not Implemented)
1. Load config from `config.json`
2. Embedding replacement (swap image tokens with image embeddings)
3. Extract last token hidden state
4. LM head forward pass → logits
5. Decode loop with KV cache
6. Token sampling (greedy/top-k/top-p)
7. Text decoding

---

## Files Modified

### Export Script
**File:** `/home/bowserj/vlm/nanoVLM/export_executorch.py`
- Added `--use-xnnpack` argument
- Conditional XNNPack delegation based on flag
- Defaults to portable ops

### Documentation
**Files:**
- `/home/bowserj/vlm/nanoVLM/cpp-inference/BUILD_LOG.md` - Updated with latest progress
- `/home/bowserj/vlm/nanoVLM/cpp-inference/EXPORT_NOTES.md` - Added XNNPack flag documentation

---

## Next Steps

1. **Config Loading**
   - Read `config.json` instead of hardcoded values
   - Extract: `mp_image_token_length`, `vit_img_size`, `lm_hidden_dim`, etc.

2. **Embedding Replacement**
   - Replace image token positions with image embeddings
   - Currently: using text embeddings only (incorrect)
   - Need: proper tensor manipulation to swap embeddings

3. **Complete Inference Loop**
   - Extract last token from prefill output
   - Run LM head → get logits
   - Sample next token
   - Implement decode loop with KV cache reuse
   - Continue until EOS or max_tokens

4. **Text Decoding**
   - Add decode function to Rust tokenizer
   - Convert token IDs back to text

---

## Performance Notes

- Models load instantly (ExecuTorch .pte format)
- Vision encoder: No hanging (SDPA working via custom ops)
- Prefill runs successfully with 259 tokens
- Total size: 518MB (down from ~2GB unquantized)

---

## References

- ExecuTorch docs: https://pytorch.org/executorch/
- SDPA custom op: `/home/bowserj/executorch/extension/llm/custom_ops/op_sdpa.cpp`
- Python reference: `test_executorch_pte.py` (working inference)
- LLaMA example: `/home/bowserj/executorch/examples/models/llama/`
