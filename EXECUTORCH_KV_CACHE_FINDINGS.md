# ExecuTorch KV Cache Investigation - Critical Findings

**Date:** October 14, 2025

## Summary

After investigating ExecuTorch's official LLM runner implementation, we discovered that **we are using KV cache completely wrong**. The official implementation does NOT manually pass KV cache tensors as inputs/outputs - instead, the model manages KV cache internally as state.

## Key Files Examined

- `/home/bowserj/executorch/extension/llm/runner/text_decoder_runner.cpp`
- `/home/bowserj/executorch/extension/llm/runner/text_llm_runner.cpp`
- `/home/bowserj/executorch/extension/llm/runner/text_token_generator.h`

## How ExecuTorch's Official Runner Handles KV Cache

### text_decoder_runner.cpp:74
```cpp
// Only 2 inputs: tokens and start_pos!
auto outputs_res = module_->forward({tokens, start_pos_tensor});

// Returns ONLY logits (1 output), NOT KV cache!
ET_CHECK_MSG(
    outputs_res.get().size() == 1,
    "More then one output returned from executing LLM.");
```

### text_token_generator.h:68-110
```cpp
// Create token tensor ONCE before the loop
std::vector<uint64_t> token_data;
if (use_kv_cache_) {
    token_data = {cur_token};
    token_shape = {1, 1};
} else {
    token_data = tokens;
    token_shape = {1, static_cast<int>(tokens.size())};
}
auto tokens_managed = from_blob(token_data.data(), token_shape, ...);

// In the decode loop:
while (pos < start_pos + max_new_tokens) {
    // Call model with ONLY tokens and position
    auto logits_res = text_decoder_runner_->step(tokens_managed, pos);

    // Sample next token
    cur_token = text_decoder_runner_->logits_to_token(logits_tensor, temperature);
    pos++;

    // Update the SAME tensor in place (just change the data)
    if (use_kv_cache_) {
        token_data[0] = cur_token;  // Reuse same tensor!
    }
}
```

**Critical Points:**
1. **No KV cache inputs/outputs** - The model manages KV cache internally
2. **Only 2 inputs**: `tokens` (current token) and `start_pos` (position index)
3. **Only 1 output**: `logits` tensor
4. **No reference invalidation** - They don't store KV cache references at all!
5. **Tensor reuse** - Same `tokens_managed` tensor is reused throughout, just update the underlying data

## Our Current (Wrong) Implementation

### cpp-inference/main.cpp:676-826
```cpp
// Prefill - we get KV cache outputs (61 outputs total)
auto& prefill_outputs = prefill_decoder_->forward(prefill_inputs).get();
std::vector<EValue> kv_cache;
for (size_t i = 1; i < prefill_outputs.size(); i++) {
    kv_cache.push_back(prefill_outputs[i]);  // Store references!
}

// Decode loop - we manually pass KV cache back in
for (size_t step = 1; step < max_new_tokens; step++) {
    std::vector<EValue> decode_inputs = {token_emb, attention_mask, position_ids};
    for (auto& kv : kv_cache) {
        decode_inputs.push_back(kv);  // Pass all 60 KV tensors!
    }

    auto decode_result = decode_decoder_->forward(decode_inputs);
    auto& decode_outputs = decode_result.get();  // 61 outputs (hidden + 60 KV)

    // Update KV cache - OLD REFERENCES BECOME INVALID!
    kv_cache.clear();
    for (size_t i = 1; i < decode_outputs.size(); i++) {
        kv_cache.push_back(decode_outputs[i]);  // Reference invalidation!
    }
}
```

**Problems:**
1. **Wrong model export** - Our models expect 63 inputs (embedding + mask + pos + 60 KV) and output 61 (hidden + 60 KV)
2. **Manual KV management** - We're manually passing KV cache in/out
3. **Reference invalidation** - EValue references become stale when Module reuses buffers
4. **Copying fails** - Can't create valid tensors manually using `from_blob()`

## Root Cause of Our Decode Loop Bug

Our KV cache copying attempt failed because:
1. ExecuTorch models expect KV cache to be managed **internally** as state
2. When we try to create tensors manually, they don't have the right internal properties
3. The Module's `forward()` likely has special handling for its internal state that we can't replicate externally

## Solution: Re-export Models with Internal KV Cache

We need to modify our export process to make the model manage KV cache internally:

### Current Export (Wrong)
```python
# export_executorch.py - Current approach
# Decoder expects: (hidden_states, attention_mask, position_ids, *kv_cache)
# Decoder returns: (hidden_states, *updated_kv_cache)
```

### Needed Export (Correct)
```python
# Decoder should expect: (hidden_states, position_ids)
# Decoder should return: (logits)  # Only logits!
# KV cache managed internally as buffers/state
```

This requires:
1. **Stateful model export** - Use ExecuTorch's stateful export mechanisms
2. **Internal KV buffers** - Model allocates KV cache as internal buffers
3. **Position-based indexing** - Model uses position_ids to know where to read/write in KV cache
4. **No KV inputs/outputs** - KV cache never crosses the model boundary

## How to Fix

### Option 1: Use ExecuTorch's Stateful Export (Recommended)
Research ExecuTorch's documentation for:
- How to export models with internal state/buffers
- KV cache as persistent model state
- Examples of stateful LLM exports for ExecuTorch

### Option 2: Single-Module Export
Instead of separate prefill/decode modules, export a single model that:
- Handles both prefill and decode internally
- Manages KV cache state across calls
- Uses a mode flag to switch between prefill/decode

### Option 3: No KV Caching (Fallback)
If stateful export is too complex:
- Export decode model without KV cache
- Re-run full context every time (slow but correct)
- Similar to our current prefill-only approach

## Comparison: Official vs Our Implementation

| Aspect | ExecuTorch Official | Our Implementation |
|--------|-------------------|-------------------|
| **Model inputs** | tokens, position | hidden, mask, position, 60×KV |
| **Model outputs** | logits | hidden, 60×KV |
| **KV cache location** | Internal state | External (passed in/out) |
| **Decode loop** | Simple 2-input call | Complex 63-input call |
| **Reference handling** | No references stored | Store EValue references |
| **Memory management** | Model owns all buffers | Try to copy/manage externally |
| **Complexity** | ~20 lines | ~150 lines |
| **Works correctly** | ✅ Yes | ❌ No (reference invalidation) |

## Next Steps

1. **Research ExecuTorch stateful export**:
   - Check PyTorch/ExecuTorch docs for stateful module export
   - Look for KV cache examples in ExecuTorch repo
   - Find examples of LLM exports with internal state

2. **Modify export_executorch.py**:
   - Refactor decoder export to manage KV cache internally
   - Remove KV cache from inputs/outputs
   - Test that exported model matches official pattern

3. **Simplify C++ inference**:
   - Remove manual KV cache management
   - Call decode model with only 2 inputs: tokens + position
   - Expect only logits output

4. **Test and verify**:
   - Ensure decode loop produces correct output
   - Compare with Python ExecuTorch inference
   - Verify no reference invalidation issues

## References

- ExecuTorch LLM Runner: `/home/bowserj/executorch/extension/llm/runner/`
- ExecuTorch Docs: https://pytorch.org/executorch/
- Our investigation: `DECODE_LOOP_INVESTIGATION.md`
- Our export code: `export_executorch.py`

## Lessons Learned

1. **Always check official implementations first** - We spent days debugging a problem that doesn't exist in the official code
2. **Model export matters** - The way you export a model fundamentally affects how you use it
3. **State management is critical** - Internal state vs external state changes the entire architecture
4. **Simpler is better** - Official implementation is 10x simpler because it uses the right pattern
