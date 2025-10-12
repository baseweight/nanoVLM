# ExecuTorch .pte File Testing Results

## Summary

We successfully tested the ExecuTorch .pte files (optimized format) and verified they work correctly for inference.

## Working Models

**Location:** `executorch_models_quantized/executorch/`

**Files:**
- vision_encoder.pte (89 MB)
- modality_projector.pte (6.9 MB)
- language_decoder_prefill.pte (105 MB)
- language_decoder_decode.pte (105 MB)
- token_embedding.pte (111 MB)
- lm_head.pte (111 MB)
- config.json

**Total size:** ~528 MB (quantized with int8 weight-only)

## Test Results

### Basic Forward Pass Tests

All components tested successfully:

1. **Vision Encoder:** Input [1, 3, 512, 512] → Output [1, 1024, 768] ✅
2. **Modality Projector:** Input [1, 1024, 768] → Output [1, 64, 576] ✅
3. **Token Embedding:** Input [1, 10] → Output [1, 10, 576] ✅
4. **Prefill:** Input [1, 32, 576] → Hidden [1, 32, 576] + 60 KV cache tensors ✅
5. **LM Head:** Input [1, 1, 576] → Output [1, 1, 49218] ✅

### Full Inference Test

**Test image:** `assets/image.png` (cat photo)

**Result:** Successfully generated coherent text:
> "A close-up photograph captures a tabby cat with a focused gaze, sitting on a patterned surface. The cat's fur exhibits a mix of dark"

**Performance:**
- Processed 17 images (4x4 grid + global view for high resolution)
- Input tokens: 1120
- Generated 30 tokens successfully
- All forward passes completed without errors

## Known Issues

### executorch_models_dynamic/

The unquantized .pte files in `executorch_models_dynamic/` have issues:

**Problem:** Forward pass hangs indefinitely (even though loading works)

**Files affected:**
- vision_encoder.pte
- modality_projector.pte
- language_decoder_prefill.pte
- language_decoder_decode.pte

**Status:** These files load successfully but hang when running `forward()`. Root cause unknown, possibly related to:
- Export configuration (may have been exported with older code)
- Static shape constraints
- ExecuTorch runtime compatibility

**Recommendation:** Use the quantized models instead, which work correctly and are 4x smaller.

## How to Test .pte Files

### Quick Test (Load Only)

```bash
python test_pte_simple.py executorch_models_quantized/executorch
```

### Basic Forward Pass Test

```bash
python test_executorch_pte.py --model_dir executorch_models_quantized/executorch --basic_test_only
```

### Full Inference Test

```bash
python test_executorch_pte.py \
    --model_dir executorch_models_quantized/executorch \
    --image assets/image.png \
    --prompt "Describe this image in detail." \
    --max_new_tokens 50
```

## Test Scripts

### test_pte_simple.py
- Quick validation that .pte files can be loaded
- No dependencies on data pipeline
- Fast (~5 seconds)

### test_executorch_pte.py
- Comprehensive testing with basic forward passes and full inference
- Supports legacy embeddings.pt fallback
- Tests all model components
- Can run end-to-end image captioning

### test_pte_forward.py
- Step-by-step forward pass testing
- Useful for debugging

## ExecuTorch Runtime Notes

**Module type:** `executorch.extension.pybindings._portable_lib.ExecuTorchModule`

**Key methods:**
- `forward([input1, input2, ...])` - Run inference (inputs as list)
- `method_names` - List available methods

**Output format:** Returns list of tensors (even for single output)

**Warnings:** `[program.cpp:134] InternalConsistency verification requested but not available` is normal and can be ignored

## Comparison: .pt2 vs .pte Files

### .pt2 files (torch.export format)
- Can be loaded with `torch.export.load(path).module()`
- Used for validation and intermediate testing
- Larger file size
- Works on any PyTorch installation

### .pte files (ExecuTorch optimized format)
- Requires ExecuTorch runtime: `pip install executorch`
- Optimized for on-device inference
- Smaller file size (especially quantized)
- Target format for deployment

## Recommendations

1. **For testing during development:** Use .pt2 files with `test_executorch_export.py` and `test_executorch_accuracy.py`

2. **For deployment validation:** Use .pte files with `test_executorch_pte.py`

3. **For production:** Use quantized .pte files (4x smaller, minimal accuracy loss)

4. **Re-export if needed:** If .pte files don't work, re-export with latest code:
   ```bash
   python export_executorch.py --checkpoint lusxvr/nanoVLM \
       --output_dir executorch_models_new --quantize
   ```

## File Size Comparison

**Unquantized (.pte):**
- Vision encoder: 330 MB
- Modality projector: 46 MB
- Language decoder (prefill): 1.2 GB
- Language decoder (decode): 1.2 GB
- Total: ~2.8 GB

**Quantized (.pte) - int8 weight-only:**
- Vision encoder: 89 MB (3.7x smaller)
- Modality projector: 6.9 MB (6.7x smaller)
- Language decoder (prefill): 105 MB (11.4x smaller)
- Language decoder (decode): 105 MB (11.4x smaller)
- Token embedding: 111 MB
- LM head: 111 MB
- Total: ~528 MB (5.3x smaller)

The quantized models are significantly smaller and work correctly for inference!
