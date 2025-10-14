# Image Token Replacement Bug Fix

**Date:** October 14, 2025

## Problem Summary

C++ ExecuTorch inference was producing garbage text output. After extensive debugging over the course of a week, the root cause was identified: the C++ code was not replacing `<|global_image|>` tokens (ID 49153) with image embeddings, only replacing `<|image|>` tokens (ID 49152).

## Root Cause

The Rust tokenizer in `rust-preprocessor/src/lib.rs` (lines 174-182) only tracks `<|image|>` token positions:

```rust
// Find positions for ONLY <|image|> tokens
// Special tokens like <|global_image|> and <row_X_col_Y> are context tokens
// that should NOT be replaced with embeddings - they tell the model which patch to expect
let mut image_positions = Vec::new();
for (idx, &token_id) in token_ids.iter().enumerate() {
    if token_id == tokenizer_handle.image_token_id {
        image_positions.push(idx);
    }
}
```

However, the Python implementation in `test_executorch_pte.py` replaces **BOTH** token types:

```python
if token_id in [image_token_id, global_image_token_id]:
    if image_emb_idx < image_embeddings_flat.shape[1]:
        combined_embeddings.append(image_embeddings_flat[0, image_emb_idx:image_emb_idx+1])
        image_emb_idx += 1
```

### Impact

For a typical multi-image inference with a 4x4 grid:
- **Total image tokens to replace:** 1088
  - 1 `<|global_image|>` token (position 3)
  - 1087 `<|image|>` tokens (positions 4-1090)
- **C++ was replacing:** Only 1087 positions (missing position 3)
- **Result:** Position 3 had a text embedding instead of the global image embedding, causing the entire prefill output to be incorrect

## Debugging Process

1. **Week 1:** Verified decode loop works correctly with Python tokens
2. **Isolated prefill stage:** Confirmed prefill model produces correct output with Python's exact inputs
3. **Isolated vision encoder/projector:** Confirmed they produce correct outputs with Python's preprocessed images
4. **Byte-for-byte comparison:** Found combined embeddings differed starting at position 3
5. **Token inspection:** Discovered position 3 should be `<|global_image|>` (49153) but wasn't being replaced

## The Fix

Modified `cpp-inference/main.cpp` (lines 507-562) to manually scan ALL tokens and replace both token types:

```cpp
// Replace image token positions with image embeddings
// IMPORTANT: Tokenizer only tracks <|image|> tokens (49152), NOT <|global_image|> (49153)
// So we manually iterate through ALL tokens and replace BOTH types
const int64_t IMAGE_TOKEN_ID = 49152;
const int64_t GLOBAL_IMAGE_TOKEN_ID = 49153;

size_t image_emb_idx = 0;
size_t num_replacements = 0;
std::vector<size_t> replaced_positions;

for (size_t pos = 0; pos < total_tokens; pos++) {
    int64_t token_id = tok_result.token_ids[pos];

    // Check if this token is either <|image|> or <|global_image|>
    if (token_id == IMAGE_TOKEN_ID || token_id == GLOBAL_IMAGE_TOKEN_ID) {
        // Replace with image embedding if we have one available
        if (image_emb_idx < total_image_tokens) {
            size_t src_offset = image_emb_idx * hidden_dim;
            size_t dst_offset = pos * hidden_dim;
            std::memcpy(combined_embeddings.data() + dst_offset,
                       combined_image_embeddings.data() + src_offset,
                       hidden_dim * sizeof(float));

            if (replaced_positions.size() < 20) {
                replaced_positions.push_back(pos);
            }
            image_emb_idx++;
            num_replacements++;
        }
    }
}
```

## Verification

After the fix, C++ and Python outputs match perfectly for the prefill stage:

| Metric | Python | C++ (Fixed) | Status |
|--------|--------|-------------|--------|
| Token at position 3 | 49153 (global_image) | 49153 (global_image) | ✅ Match |
| Total replacements | 1088 | 1088 | ✅ Match |
| Combined embeddings (first 10) | [0.10883, 0.03417, -0.00034, ...] | [0.10883, 0.03417, -0.00034, ...] | ✅ Match |
| Combined embeddings mean/std | -0.148899 / 6.537184 | -0.148899 / 6.53718 | ✅ Match |
| Max embedding difference | N/A | 0.000153 | ✅ Acceptable |
| Last hidden state (first 10) | [0.17351, 0.06222, 0.07061, ...] | [0.17351, 0.06222, 0.07061, ...] | ✅ Match |
| First token logits (first 10) | [1.06057, -1.48457, 4.39777, ...] | [1.06058, -1.48456, 4.39778, ...] | ✅ Match |
| First predicted token | 49 | 49 | ✅ Match |

## Files Modified

- `cpp-inference/main.cpp`: Updated token replacement logic (lines 507-582)

## Notes

- The decode loop still has issues causing token repetition after the first few tokens, but this is a separate problem unrelated to the image token replacement bug
- The Rust tokenizer comment is misleading - `<|global_image|>` tokens SHOULD be replaced with embeddings in the Python implementation
- Consider updating the Rust tokenizer to track both token types, or updating its comment to clarify the actual behavior

## Lessons Learned

1. **Trust the data, not assumptions:** The Rust tokenizer comment suggested `<|global_image|>` shouldn't be replaced, but the Python code proved otherwise
2. **Byte-for-byte comparison is invaluable:** Comparing intermediate outputs at every stage pinpointed the exact position where values diverged
3. **Save intermediate outputs:** Using `.npy` files to save Python outputs allowed direct comparison with C++ values
4. **Test with forced inputs:** Loading Python's exact inputs into C++ isolated which stage had the bug
