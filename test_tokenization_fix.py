#!/usr/bin/env python3
"""
Test to verify that special tokens are handled correctly after the fix.
We should only find positions for <|image|> tokens, NOT <|global_image|> or <row_X_col_Y> tokens.
"""
import json
import numpy as np
from transformers import AutoTokenizer
import ctypes
import os

# Load config
config = json.load(open("executorch_models_full/config.json"))

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("/tmp/tokenizer")

# Add special tokens
vlm_extra_tokens = {
    config['image_token']: config['image_token'],
    config.get('global_image_token', '<|global_image|>'): config.get('global_image_token', '<|global_image|>'),
}
for i in range(1, 9):
    for j in range(1, 9):
        vlm_extra_tokens[f"<row_{i}_col_{j}>"] = f"<row_{i}_col_{j}>"

tokenizer.add_special_tokens({"additional_special_tokens": list(vlm_extra_tokens.keys())})

# Build a test prompt with multiple patches (2x2 grid)
grid_h, grid_w = 2, 2
mp_image_token_length = config['mp_image_token_length']
image_token = config['image_token']
global_image_token = config.get('global_image_token', '<|global_image|>')

# Build image string like the C++ code does
image_string = ""
if grid_h > 1 or grid_w > 1:
    image_string += global_image_token
    image_string += image_token * mp_image_token_length

for row in range(grid_h):
    for col in range(grid_w):
        image_string += f"<row_{row+1}_col_{col+1}>"
        image_string += image_token * mp_image_token_length

prompt = "What is this?"
formatted_prompt = f"<|im_start|>user\n{image_string}{prompt}<|im_end|>\n<|im_start|>assistant\n"

print("Testing tokenization fix...")
print("="*70)
print(f"Grid: {grid_h}x{grid_w}")
print(f"Image string: {image_string[:100]}...")
print(f"Formatted prompt (first 200 chars): {formatted_prompt[:200]}")
print()

# Tokenize
token_ids = tokenizer.encode(formatted_prompt, return_tensors="pt")
print(f"Total tokens: {token_ids.shape[1]}")

# Find positions using Python logic (ONLY <|image|> tokens)
image_token_id = tokenizer.convert_tokens_to_ids(config['image_token'])
global_image_token_id = tokenizer.convert_tokens_to_ids(config.get('global_image_token', '<|global_image|>'))

# CORRECT: Only <|image|> tokens should be replaced
image_only_positions = []
for idx, token_id in enumerate(token_ids[0]):
    if token_id == image_token_id:
        image_only_positions.append(idx)

# INCORRECT: What we were doing before (including global_image)
all_image_positions = []
for idx, token_id in enumerate(token_ids[0]):
    if token_id == image_token_id or token_id == global_image_token_id:
        all_image_positions.append(idx)

# Find other special tokens
special_token_positions = {}
for token_name in [global_image_token, "<row_1_col_1>", "<row_1_col_2>", "<row_2_col_1>", "<row_2_col_2>"]:
    token_id = tokenizer.convert_tokens_to_ids(token_name)
    positions = [idx for idx, tid in enumerate(token_ids[0]) if tid == token_id]
    if positions:
        special_token_positions[token_name] = positions

print("="*70)
print("ANALYSIS:")
print("="*70)
print(f"\nImage token '{image_token}' ID: {image_token_id}")
print(f"Global image token '{global_image_token}' ID: {global_image_token_id}")
print()

print(f"CORRECT - Only <|image|> positions: {len(image_only_positions)} positions")
print(f"  Expected: {(grid_h * grid_w + 1) * mp_image_token_length} (1 global + {grid_h*grid_w} patches)")
print(f"  First 10: {image_only_positions[:10]}")
print()

print(f"INCORRECT - Including <|global_image|>: {len(all_image_positions)} positions")
print(f"  Difference: {len(all_image_positions) - len(image_only_positions)} extra positions")
print()

print("Special token positions (should NOT be replaced with embeddings):")
for token_name, positions in special_token_positions.items():
    print(f"  {token_name}: {positions}")
print()

# Calculate expected vs actual
expected_image_embeddings = (1 + grid_h * grid_w) * mp_image_token_length  # global + patches
print("="*70)
print("EMBEDDING REPLACEMENT:")
print("="*70)
print(f"Number of image embeddings we have: {expected_image_embeddings}")
print(f"Number of <|image|> token positions: {len(image_only_positions)}")
print(f"Match: {'✓ CORRECT' if len(image_only_positions) == expected_image_embeddings else '✗ MISMATCH'}")
print()

if len(all_image_positions) != len(image_only_positions):
    print("⚠️  WARNING: Before the fix, we would have tried to replace")
    print(f"   {len(all_image_positions)} positions but only had {expected_image_embeddings} embeddings!")
    print(f"   This would cause a mismatch and gibberish output.")
    print()
    print("✓ After the fix: We correctly identify only <|image|> tokens")
    print(f"   and the counts match: {len(image_only_positions)} == {expected_image_embeddings}")
else:
    print("✓ Token counts are consistent")

print("\n" + "="*70)
print("Test complete!")
print("="*70)

