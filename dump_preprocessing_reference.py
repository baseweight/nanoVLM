"""
Dump Python preprocessing outputs as reference data for Rust tests.
"""
import torch
import numpy as np
from PIL import Image
from data.processors import get_image_processor, get_tokenizer

# Test image
image_path = "assets/image.png"
prompt = "What is in this image?"
image = Image.open(image_path).convert('RGB')

# Image preprocessing (matching nanoVLM config)
vit_img_size = 512
max_img_size = 512  # No splitting for simple test
resize_to_max_side_len = False

image_processor = get_image_processor(max_img_size, vit_img_size, resize_to_max_side_len)
processed_images, splitted_ratio = image_processor(image)

# Get first image tensor
image_tensor = processed_images[0]  # Shape: [3, 512, 512]
print(f"Image tensor shape: {image_tensor.shape}")
print(f"Image tensor dtype: {image_tensor.dtype}")
print(f"Image tensor range: [{image_tensor.min():.6f}, {image_tensor.max():.6f}]")

# Save image tensor
np.save("test_image_tensor.npy", image_tensor.numpy())

# Tokenization
tokenizer = get_tokenizer(
    "HuggingFaceTB/SmolLM2-135M",
    extra_special_tokens={"image_token": "<|image|>", "global_image_token": "<|global_image|>"},
    chat_template=None
)

image_token = "<|image|>"
image_token_length = 256

# Create prompt with image tokens
image_tokens_str = image_token * image_token_length
full_prompt = image_tokens_str + prompt

# Tokenize
tokens = tokenizer.encode(full_prompt, add_special_tokens=False)
token_ids = np.array(tokens, dtype=np.int64)

print(f"\nToken IDs shape: {token_ids.shape}")
print(f"Number of tokens: {len(token_ids)}")

# Find image token positions
image_token_id = tokenizer.convert_tokens_to_ids(image_token)
image_token_positions = np.where(token_ids == image_token_id)[0]
print(f"Image token ID: {image_token_id}")
print(f"Image token positions: {len(image_token_positions)} found")

# Save tokenization results
np.save("test_token_ids.npy", token_ids)
np.save("test_image_token_positions.npy", image_token_positions)

# Save metadata
with open("test_metadata.txt", "w") as f:
    f.write(f"image_path: {image_path}\n")
    f.write(f"prompt: {prompt}\n")
    f.write(f"vit_img_size: {vit_img_size}\n")
    f.write(f"image_token: {image_token}\n")
    f.write(f"image_token_length: {image_token_length}\n")
    f.write(f"image_token_id: {image_token_id}\n")
    f.write(f"num_tokens: {len(token_ids)}\n")
    f.write(f"num_image_token_positions: {len(image_token_positions)}\n")

print("\n✅ Reference data saved:")
print("   - test_image_tensor.npy")
print("   - test_token_ids.npy")
print("   - test_image_token_positions.npy")
print("   - test_metadata.txt")
