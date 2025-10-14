# Tokenization Bug Fix - Summary

## The Problem

The C++ inference was producing gibberish output. After investigating, we found a **critical bug in the tokenization logic** in the Rust preprocessor.

## Root Cause

### What Was Happening (WRONG ❌)

In `rust-preprocessor/src/lib.rs` (lines 178-186), the tokenizer was finding positions for **BOTH**:
1. `<|image|>` tokens (correct - should be replaced with embeddings)
2. `<|global_image|>` tokens (WRONG - should NOT be replaced)

```rust
// BEFORE (WRONG):
for (idx, &token_id) in token_ids.iter().enumerate() {
    if token_id == tokenizer_handle.image_token_id || token_id == global_image_token_id {
        image_positions.push(idx);
    }
}
```

### What Should Happen (CORRECT ✓)

In the Python code (`models/vision_language_model.py` line 46), **only** `<|image|>` tokens are replaced:

```python
mask = (input_ids == self.tokenizer.image_token_id)
updated_token_embd[mask] = image_embd.view(-1, image_embd.size(-1))
```

## Why This Matters

### Context Tokens vs Image Placeholder Tokens

There are **two types** of special tokens in the prompt:

1. **Context Tokens** (should NOT be replaced):
   - `<|global_image|>` - tells the model "here comes the global/downsampled view"
   - `<row_1_col_1>`, `<row_1_col_2>`, etc. - tells the model "here comes patch at position (row, col)"
   
2. **Image Placeholder Tokens** (should BE replaced):
   - `<|image|>` - repeated `mp_image_token_length` times (64x in our case)
   - These get replaced with actual image embeddings

### Example Prompt Structure (2x2 grid)

```
<|im_start|>user
<|global_image|><|image|>...(64x)...<|image|>
<row_1_col_1><|image|>...(64x)...<|image|>
<row_1_col_2><|image|>...(64x)...<|image|>
<row_2_col_1><|image|>...(64x)...<|image|>
<row_2_col_2><|image|>...(64x)...<|image|>
What is this?<|im_end|>
<|im_start|>assistant
```

### The Mismatch

For a 2x2 grid image:
- **Image embeddings available**: 320 (5 images × 64 tokens/image)
- **BEFORE fix**: Tokenizer found 321 positions (320 `<|image|>` + 1 `<|global_image|>`)
- **AFTER fix**: Tokenizer finds 320 positions (only `<|image|>` tokens)

**Result**: The counts now match! ✓

## The Fix

### Changed in `rust-preprocessor/src/lib.rs`

```rust
// AFTER (CORRECT):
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

### Files Modified
1. `rust-preprocessor/src/lib.rs` - Fixed tokenization logic (lines 173-181)
2. Also fixed some unrelated compilation errors with `fast_image_resize` API

## Impact

This fix should resolve the gibberish output issue because:

1. ✅ Token counts now match embedding counts
2. ✅ Context tokens are preserved (not replaced with embeddings)
3. ✅ Model receives proper spatial context (`<|global_image|>`, `<row_X_col_Y>`)
4. ✅ Image embeddings are injected at the correct positions

## Testing

Run the verification script:
```bash
python test_tokenization_fix_simple.py
```

To test C++ inference with the fix:
1. The Rust library has been rebuilt with the fix
2. Need to rebuild C++ inference (or manually copy the updated `.a` library)
3. Run inference and check if output is now coherent

## Next Steps

1. Rebuild C++ inference with the updated Rust library
2. Test with sample images to verify output quality
3. Compare C++ output with Python reference to ensure parity

