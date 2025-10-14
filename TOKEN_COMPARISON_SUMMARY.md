# Token Comparison: Python vs C++

## Test Setup
- **Models**: Same .pte models in `executorch_models_portable/`
- **Prompt**: "What is this?"
- **Image**: assets/image.png
- **Max tokens**: 5

## Results

### Python (test_executorch_pte.py)
```
Generated text: This is a close-
```
- ✅ Coherent output
- Uses same .pte models as C++
- Decode loop works correctly

### C++ (main.cpp)
```
Generated text: This isardedardedternoon
Generated token IDs: 1348, 314, 11969, 11969, 10889
```
- ❌ Garbled output
- First token: 1348 ("This ")
- Subsequent tokens produce gibberish

## Analysis

**The decoder models are NOT the problem** - Python generates coherent text with the same .pte models.

**The problem is in the C++ decode loop** - specifically how tokens are being fed into the decoder or how embeddings are being combined.

### Differences Between Python and C++:

1. **Tokenization**: Both generate 1118 tokens (verified identical)
2. **Vision encoder**: Both process 17 images correctly
3. **Prefill**: Both complete prefill successfully
4. **First token**: C++ generates 1348, Python likely generates something different (need to verify)
5. **Subsequent tokens**: C++ diverges immediately, suggesting the decode loop has a bug

## Next Steps

To identify where C++ diverges:
1. Modify C++ to print token IDs at each decode step ✅ (already doing this)
2. Modify Python to print token IDs at each decode step
3. Compare token-by-token to find the exact divergence point
4. Check C++ decode loop for:
   - Incorrect token embedding lookup
   - Wrong attention mask construction
   - Incorrect position IDs
   - KV cache corruption or incorrect passing

## Hypothesis

The C++ code likely has a bug in one of these areas:
1. **Token embedding retrieval** for the new token in decode loop
2. **Attention mask** not being constructed correctly for decode
3. **Position IDs** not incrementing correctly
4. **KV cache** not being passed or updated correctly between decode steps

The fact that the first token might be correct (1348 = "This ") but subsequent tokens are wrong suggests the problem is in the **decode loop iteration**, not the prefill or initial setup.
