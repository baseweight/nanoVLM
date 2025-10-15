# Decode Loop Investigation - KV Cache Reference Invalidation

**Date:** October 14, 2025

## Problem Summary

After fixing the image token replacement bug, the C++ ExecuTorch inference still produces incorrect output during the decode loop. Tokens start correct (49 → 2800 → 10889) but then begin repeating (10889 → 10889 → ...). The prefill stage works perfectly and matches Python output exactly.

## Root Cause Identified

**KV Cache Reference Invalidation**: The C++ code stores `EValue` references to KV cache tensors returned by the decode model's `forward()` call. However, ExecuTorch's `Module` class owns these output tensors and likely reuses/overwrites their internal buffers on subsequent `forward()` calls. This causes the stored references to point to stale or corrupted data.

## Evidence

### Step-by-Step Comparison (Python vs C++)

**Python Decode Step 2 (token 2800):**
```
current_pos: 1121, current_seq_len: 1122
KV cache key shape: [1, 3, 1122, 64]
Hidden vec (first 5): [0.00690, 0.92284, 0.55385, -0.43968, -0.01257]
Logits (first 5): [-11.201, -3.695, 4.719, -6.920, -5.726]
Max logit: 23.0878 at token 29
Output: "-" (token 29) ✅
```

**C++ Decode Step 2 (token 2800):**
```
current_seq_len: 1121
KV cache shape: [1, 3, 1121, 64]
Token embedding (first 5): -0.0477 -0.0818 -0.137 -0.137 -0.0659
Hidden vec (first 5): 1.4257 -0.5067 -1.3477 -0.4731 -3.0278
Logits (first 5): -4.798 -3.196 -1.966 -4.703 -5.786
Max logit: 15.9458 at token 5172
Output: (wrong token) ❌
```

**Key Observations:**
1. Same input token (2800) produces completely different hidden states
2. Token embeddings look reasonable
3. KV cache shapes match between Python and C++
4. But the hidden states diverge dramatically → suggests KV cache data corruption

### Code Pattern Analysis

**Current (Buggy) Implementation:**
```cpp
// Prefill
auto& prefill_outputs = prefill_decoder_->forward(prefill_inputs).get();
std::vector<EValue> kv_cache;
for (size_t i = 1; i < prefill_outputs.size(); i++) {
    kv_cache.push_back(prefill_outputs[i]);  // Storing references!
}

// Decode loop
for (size_t step = 1; step < max_new_tokens; step++) {
    // ...
    std::vector<EValue> decode_inputs = {token_emb, attention_mask, position_ids};
    for (auto& kv : kv_cache) {
        decode_inputs.push_back(kv);  // Using potentially stale references
    }

    auto decode_result = decode_decoder_->forward(decode_inputs);
    auto& decode_outputs = decode_result.get();

    // Update KV cache with NEW references from this forward() call
    kv_cache.clear();
    for (size_t i = 1; i < decode_outputs.size(); i++) {
        kv_cache.push_back(decode_outputs[i]);  // Old references now invalid!
    }
}
```

**The Problem:**
- `prefill_outputs` is owned by `prefill_decoder_` Module
- When we call `forward()` again, the Module may reuse the output tensor buffers
- Our `kv_cache` vector holds `EValue` objects that reference these now-invalid buffers
- Each decode iteration corrupts the KV cache from the previous iteration

## Attempted Fix #1: Copy KV Cache Data

**Approach:** Instead of storing `EValue` references, copy the actual tensor data:

```cpp
// Store copied data instead of references
std::vector<std::vector<float>> kv_cache_data;
std::vector<std::vector<int32_t>> kv_cache_shapes;

// Copy from outputs
for (size_t i = 1; i < prefill_outputs.size(); i++) {
    const auto& kv_tensor = prefill_outputs[i].toTensor();
    // Copy shape
    std::vector<int32_t> shape = ...; // Extract from kv_tensor.sizes()
    // Copy data
    std::vector<float> data = ...; // memcpy from kv_tensor.const_data_ptr()
    kv_cache_data.push_back(data);
    kv_cache_shapes.push_back(shape);
}

// Create tensors from copied data for each decode
for (size_t i = 0; i < kv_cache_data.size(); i++) {
    auto kv_tensor = from_blob(kv_cache_data[i].data(), kv_cache_shapes[i], ScalarType::Float);
    decode_inputs.push_back(kv_tensor);
}
```

**Result:** **FAILED** - Decode forward() call immediately fails with no error message. The manually created tensors using `from_blob()` don't work with the decode model.

**Hypothesis:** ExecuTorch's Module expects tensors with specific internal properties (memory layout, ownership flags, etc.) that `from_blob()` doesn't provide.

## Current Status

**Working (but incorrect):**
- Prefill stage: ✅ Perfect match with Python
- First token prediction: ✅ Correct (token 49 → 2800)
- Second token: ✅ Correct (2800 → 10889)
- Third token onward: ❌ Starts repeating due to KV cache corruption

**Not Working:**
- KV cache copying approach fails decode forward() call
- Need alternative solution

## Potential Solutions to Explore

### 1. **Module Output Ownership Investigation**
Research ExecuTorch's `Module::forward()` documentation to understand:
- Do output tensors persist across forward() calls?
- Is there a way to prevent buffer reuse?
- Should we be using a different API?

### 2. **Persistent Output Buffers**
Instead of storing references from `forward()`, maintain our own persistent buffers:
```cpp
// Pre-allocate persistent buffers for KV cache
std::vector<std::vector<float>> kv_cache_buffers(60);  // 60 KV tensors
// Initialize sizes...

// After each forward(), copy INTO our buffers
for (size_t i = 1; i < decode_outputs.size(); i++) {
    const auto& kv_tensor = decode_outputs[i].toTensor();
    memcpy(kv_cache_buffers[i-1].data(), kv_tensor.const_data_ptr<float>(), ...);
}

// Create temporary EValue wrappers before each forward()
// (may still fail like attempted fix #1)
```

### 3. **Multiple Module Instances**
Use separate Module instances for each decode step (wasteful but might work):
```cpp
std::vector<std::unique_ptr<Module>> decode_modules;
// But this defeats the purpose of KV caching...
```

### 4. **Check Python ExecuTorch Implementation**
Compare with how Python's ExecuTorch bindings handle KV cache:
- Does Python copy the data?
- Does it use special tensor creation methods?
- Is there a different forward() API variant?

### 5. **ExecuTorch Extension API**
Investigate if there's an extension API for proper tensor creation:
```cpp
// Hypothetical - need to research actual API
auto kv_tensor = executorch::extension::tensor_from_data(
    data.data(),
    shape,
    ScalarType::Float,
    /* ownership flags? */
);
```

## Debug Output Added

Added comprehensive debug logging for first 3 decode iterations:
- Current sequence length
- Token being embedded
- KV cache size and shapes
- Token embeddings
- Attention mask shapes
- Position IDs
- Decode output shapes
- Hidden state values
- Logits and predictions

**Location:** `cpp-inference/main.cpp` lines 737-890

## Files Modified

- `cpp-inference/main.cpp`: Added debug output, attempted KV cache copying (reverted)
- `test_executorch_pte.py`: Added parallel debug output for Python comparison

## Comparison Data

### Prefill Stage (Working Perfectly ✅)
| Metric | Python | C++ | Match |
|--------|--------|-----|-------|
| Combined embeddings mean | -0.148899 | -0.148899 | ✅ |
| Combined embeddings std | 6.537184 | 6.53718 | ✅ |
| Last hidden (first 5) | [0.17351, 0.06222, 0.07061, ...] | [0.17351, 0.06222, 0.07061, ...] | ✅ |
| Logits (first 5) | [1.061, -1.485, 4.398, ...] | [1.061, -1.485, 4.398, ...] | ✅ |
| First token | 49 | 49 | ✅ |

### Decode Step 1 (Working ✅)
| Metric | Python | C++ | Match |
|--------|--------|-----|-------|
| Input token | 49 | 49 | ✅ |
| Hidden vec (first 5) | [1.450, 0.895, -1.912, ...] | [1.450, 0.895, -1.912, ...] | ✅ |
| Predicted token | 2800 | 2800 | ✅ |

### Decode Step 2 (Diverges ❌)
| Metric | Python | C++ | Match |
|--------|--------|-----|-------|
| Input token | 2800 | 2800 | ✅ |
| Token emb (first 5) | N/A | [-0.048, -0.082, -0.137, ...] | ? |
| Hidden vec (first 5) | [0.007, 0.923, 0.554, ...] | [1.426, -0.507, -1.348, ...] | ❌ |
| Predicted token | 29 | 10889 | ❌ |

## Next Steps

1. **Research ExecuTorch Documentation**
   - Review Module forward() API and output tensor ownership
   - Check for tensor creation APIs that work with model forward()
   - Look for examples of KV cache handling in ExecuTorch

2. **Examine Python Bindings**
   - How does `_load_for_executorch` handle tensor returns?
   - Does Python copy data or use smart pointers?
   - What's different about Python's EValue handling?

3. **Test Alternative Approaches**
   - Try pre-allocated buffers with careful memory management
   - Investigate ExecuTorch extension APIs
   - Consider filing issue with ExecuTorch team if this is a known limitation

4. **Potential Workaround**
   - If no proper solution found, may need to run full prefill each time (no KV caching)
   - Or investigate if ExecuTorch supports stateful models

## References

- ExecuTorch GitHub: https://github.com/pytorch/executorch
- ExecuTorch Docs: https://pytorch.org/executorch/
- Related issue: Need to search for similar KV cache problems
