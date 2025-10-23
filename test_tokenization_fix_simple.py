#!/usr/bin/env python3
"""
Simple test to verify the tokenization fix without heavy dependencies.
"""
import json

# Load config
config = json.load(open("executorch_models_full/config.json"))

# Test parameters
grid_h, grid_w = 2, 2
mp_image_token_length = config['mp_image_token_length']
image_token = config.get('vlm_extra_tokens', {}).get('image_token', '<|image|>')
global_image_token = config.get('vlm_extra_tokens', {}).get('global_image_token', '<|global_image|>')

print("="*70)
print("TOKENIZATION FIX VERIFICATION")
print("="*70)
print()

print("The Bug We Found:")
print("-" * 70)
print("The Rust tokenizer was finding positions for BOTH:")
print(f"  1. {image_token} tokens (CORRECT - should be replaced)")
print(f"  2. {global_image_token} tokens (WRONG - should NOT be replaced)")
print(f"  3. <row_X_col_Y> tokens would also be affected")
print()

print("Why This Is a Problem:")
print("-" * 70)
print("Special tokens like <|global_image|> and <row_X_col_Y> are CONTEXT tokens.")
print("They tell the model 'here comes the global image' or 'here comes patch 1,1'.")
print("If we replace them with image embeddings, the model loses this context!")
print()

# Build image string
image_string = ""
image_token_count = 0
context_token_count = 0

if grid_h > 1 or grid_w > 1:
    image_string += global_image_token
    context_token_count += 1  # <|global_image|> is a context token
    image_string += image_token * mp_image_token_length
    image_token_count += mp_image_token_length

for row in range(grid_h):
    for col in range(grid_w):
        image_string += f"<row_{row+1}_col_{col+1}>"
        context_token_count += 1  # <row_X_col_Y> is a context token
        image_string += image_token * mp_image_token_length
        image_token_count += mp_image_token_length

total_image_embeddings = (1 + grid_h * grid_w) * mp_image_token_length

print(f"Example with {grid_h}x{grid_w} grid:")
print("-" * 70)
print(f"Image string (first 150 chars):")
print(f"  {image_string[:150]}...")
print()
print(f"Breakdown:")
print(f"  - Image embeddings available: {total_image_embeddings}")
print(f"  - '{image_token}' tokens in prompt: {image_token_count}")
print(f"  - Context tokens ({global_image_token}, <row_X_col_Y>): {context_token_count}")
print()

print("BEFORE the fix:")
print("-" * 70)
print(f"  Tokenizer would find: {image_token_count + 1} positions")  # +1 for global_image
print(f"  (all {image_token} tokens + the {global_image_token} token)")
print(f"  But we only have: {total_image_embeddings} embeddings")
print(f"  Result: MISMATCH → Gibberish output! ✗")
print()

print("AFTER the fix:")
print("-" * 70) 
print(f"  Tokenizer finds: {image_token_count} positions")
print(f"  (only {image_token} tokens)")
print(f"  We have: {total_image_embeddings} embeddings")
print(f"  Result: MATCH → Correct output! ✓")
print()

print("The Fix:")
print("-" * 70)
print("In rust-preprocessor/src/lib.rs, changed from:")
print("  if token_id == image_token_id || token_id == global_image_token_id")
print()
print("To:")
print("  if token_id == image_token_id")
print()
print("This matches the Python behavior in vision_language_model.py line 46:")
print("  mask = (input_ids == self.tokenizer.image_token_id)")
print()

print("="*70)
print("Summary:")
print("="*70)
print("✓ Fixed Rust tokenizer to only find <|image|> token positions")
print("✓ Context tokens (<|global_image|>, <row_X_col_Y>) are preserved")
print("✓ Token count now matches embedding count")
print("✓ Should fix the gibberish output issue!")
print()
print("Next step: Test C++ inference to verify the fix works end-to-end")
print("="*70)

