# ExecuTorch Model Export Notes

**Date:** 2025-10-10
**Model:** lusxvr/nanoVLM-230M-8k
**Export Type:** Quantized (int8 weight-only)

---

## Export Order

### Phase 1: Export Embeddings (BEFORE Quantization)
These layers are exported in fp32 to maintain precision:
1. **token_embedding.pte** - Token lookup table (vocab_size → hidden_dim)
2. **lm_head.pte** - Output projection (hidden_dim → vocab_size)

### Phase 2: Apply Quantization
```python
from torchao.quantization import quantize_, int8_weight_only

# Quantize model components (reduces size ~4x)
quantize_(vlm_model.vision_encoder, int8_weight_only())
quantize_(vlm_model.MP, int8_weight_only())
quantize_(vlm_model.decoder, int8_weight_only())
```

### Phase 3: Export Quantized Models
3. **vision_encoder.pte** - Vision transformer (SigLIP)
4. **modality_projector.pte** - Vision → language projection
5. **language_decoder_prefill.pte** - Full sequence processing with KV cache init
6. **language_decoder_decode.pte** - Single token autoregressive generation

---

## Model Sizes (Expected)

**Unquantized:**
- vision_encoder: ~330MB
- modality_projector: ~46MB
- prefill/decode: ~1.2GB each
- Total: ~2.8GB

**Quantized (int8):**
- vision_encoder: ~88MB (3.75x smaller)
- modality_projector: ~12MB
- prefill/decode: ~300MB each
- Total: ~700MB

**Embeddings (always fp32):**
- token_embedding: ~109MB
- lm_head: ~109MB

---

## SDPA Handling

**Previous Attempt:** Tried to decompose SDPA with `torch.nn.attention.sdpa_kernel([SDPBackend.MATH])`
- ❌ **Result:** SDPA still appears in exported graph, models hang

**Current Approach:** Keep SDPA in the model
- ✅ **Result:** Works when C++ runtime links `custom_ops` library
- The ExecuTorch LLM extension provides a working SDPA implementation

**Key Learning:** Don't decompose SDPA - just ensure the runtime has the custom ops!

---

## Dynamic Shapes

All models support dynamic sequence lengths up to `lm_max_position_embeddings` (8192 for 230M-8k):

```python
from torch.export import Dim

seq_dim = Dim("seq_len", min=1, max=8192)
kv_seq_dim = Dim("kv_seq_len", min=1, max=8192)

# Prefill: variable input length
prefill_dynamic_shapes = {
    "embeddings": {1: seq_dim},
    "attention_mask": {1: seq_dim},
    "position_ids": {1: seq_dim}
}

# Decode: variable KV cache length
decode_dynamic_shapes = {
    "attention_mask": {1: kv_seq_dim + 1},
    "kv_cache": [{
        "key": {2: kv_seq_dim},
        "value": {2: kv_seq_dim}
    } for _ in range(n_blocks)]
}
```

---

## C++ Runtime Requirements

```cmake
# CMakeLists.txt
option(EXECUTORCH_BUILD_KERNELS_OPTIMIZED "" ON)
option(EXECUTORCH_BUILD_KERNELS_CUSTOM "" ON)  # Required for SDPA!
option(EXECUTORCH_BUILD_XNNPACK "" ON)

target_link_libraries(app PRIVATE
    executorch
    extension_module_static
    extension_tensor
    optimized_native_cpu_ops_lib
    custom_ops  # Critical: includes SDPA implementation!
)
```

---

## Export Command

```bash
# Export for portable ops + custom ops (current C++ build)
python export_executorch.py \
    --checkpoint lusxvr/nanoVLM-230M-8k \
    --output_dir executorch_models_portable \
    --quantize

# Export with XNNPack delegation (requires XNNPack runtime in C++)
python export_executorch.py \
    --checkpoint lusxvr/nanoVLM-230M-8k \
    --output_dir executorch_models_xnnpack \
    --quantize \
    --use-xnnpack
```

**Estimated Time:** 5-10 minutes
**Output:** 6 .pte files + config.json + embeddings.pt

**Important:** Use portable ops export (no `--use-xnnpack` flag) when linking with `custom_ops` and `optimized_native_cpu_ops_lib` in C++. Use XNNPack export only when linking with XNNPack runtime libraries.

---

## Testing Pipeline

```python
# Python test (should work)
python test_executorch_pte.py \
    --model_dir executorch_models_full \
    --image assets/image.png \
    --prompt "Describe this image"
```

```bash
# C++ test (after successful export)
cd cpp-inference/build
./nanovlm-executorch \
    ../../executorch_models_full \
    ../../assets/image.png \
    "Describe this image"
```
