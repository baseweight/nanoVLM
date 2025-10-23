"""
Detailed comparison of Python pipeline outputs at each step
"""
import torch
import numpy as np
from PIL import Image
from data.processors import get_image_processor
from models.vision_language_model import VisionLanguageModel
from transformers import AutoTokenizer
import json

# Load model and tokenizer
print("Loading model and tokenizer...")
model_dir = "executorch_models_portable"
config = json.load(open(f"{model_dir}/config.json"))

# Load image
image_path = "assets/image.png"
img = Image.open(image_path).convert("RGB")
print(f"Original image size: {img.size}")

# 1. Image preprocessing
print("\n" + "="*70)
print("STEP 1: Image Preprocessing")
print("="*70)
processor = get_image_processor(
    max_img_size=config.get('max_img_size', 2048),
    splitted_image_size=config.get('splitted_image_size', 512),
    resize_to_max_side_len=config.get('resize_to_max_side_len', True)
)

result = processor(img)
processed_images_tensor, grid_info = result
processed_images = list(processed_images_tensor.unbind(0))

print(f"Number of images: {len(processed_images)}")
print(f"Grid: {grid_info}")

for i in range(min(3, len(processed_images))):
    img_data = processed_images[i]
    print(f"\nImage {i}:")
    print(f"  Shape: {list(img_data.shape)}")
    print(f"  First 20 values [C=0]: {img_data[0].flatten()[:20].tolist()}")
    print(f"  Mean [C=0]: {img_data[0].mean().item():.6f}")
    print(f"  Min [C=0]: {img_data[0].min().item():.6f}")
    print(f"  Max [C=0]: {img_data[0].max().item():.6f}")

    # Save first image for C++ comparison
    if i == 0:
        np.save("python_step1_image0.npy", img_data.cpu().numpy())
        print(f"  Saved to python_step1_image0.npy")

# 2. Load .pte models and run vision encoder
print("\n" + "="*70)
print("STEP 2: Vision Encoder")
print("="*70)

import executorch.extension.pybindings.portable_lib as exec_lib

vision_encoder = exec_lib.Module(f"{model_dir}/vision_encoder.pte")
modality_projector = exec_lib.Module(f"{model_dir}/modality_projector.pte")

all_image_embeddings = []
for i in range(min(3, len(processed_images))):
    # Add batch dimension
    img_tensor = processed_images[i].unsqueeze(0)

    # Run vision encoder
    vision_output = vision_encoder.forward((img_tensor,))[0]

    print(f"\nImage {i}:")
    print(f"  Input shape: {list(img_tensor.shape)}")
    print(f"  Vision output shape: {list(vision_output.shape)}")
    print(f"  First 20 values: {vision_output.flatten()[:20].tolist()}")
    print(f"  Mean: {vision_output.mean().item():.6f}")
    print(f"  Min: {vision_output.min().item():.6f}")
    print(f"  Max: {vision_output.max().item():.6f}")

    if i == 0:
        np.save("python_step2_vision0.npy", vision_output.cpu().numpy())
        print(f"  Saved to python_step2_vision0.npy")

    # 3. Run modality projector
    proj_output = modality_projector.forward((vision_output,))[0]

    print(f"  Projection shape: {list(proj_output.shape)}")
    print(f"  First 20 values: {proj_output.flatten()[:20].tolist()}")
    print(f"  Mean: {proj_output.mean().item():.6f}")
    print(f"  Min: {proj_output.min().item():.6f}")
    print(f"  Max: {proj_output.max().item():.6f}")

    if i == 0:
        np.save("python_step3_projection0.npy", proj_output.cpu().numpy())
        print(f"  Saved to python_step3_projection0.npy")

    all_image_embeddings.append(proj_output)

# 4. Tokenization
print("\n" + "="*70)
print("STEP 4: Tokenization")
print("="*70)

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

# Build prompt
def get_image_string(grid_h, grid_w, image_token, global_image_token, mp_image_token_length):
    image_string = ""
    if grid_h > 1 or grid_w > 1:
        image_string += global_image_token
        image_string += image_token * mp_image_token_length

    for row in range(grid_h):
        for col in range(grid_w):
            image_string += f"<row_{row+1}_col_{col+1}>"
            image_string += image_token * mp_image_token_length

    return image_string

grid_h, grid_w = grid_info
image_string = get_image_string(
    grid_h, grid_w,
    config['image_token'],
    config.get('global_image_token', '<|global_image|>'),
    config['mp_image_token_length']
)

prompt = "What is this?"
formatted_prompt = f"<|im_start|>user\n{image_string}{prompt}<|im_end|>\n<|im_start|>assistant\n"

print(f"Formatted prompt length: {len(formatted_prompt)} chars")
print(f"First 200 chars: {formatted_prompt[:200]}")

# Tokenize
token_ids = tokenizer.encode(formatted_prompt, return_tensors="pt")
print(f"\nToken IDs shape: {list(token_ids.shape)}")
print(f"First 20 token IDs: {token_ids[0, :20].tolist()}")

# Find image token positions
image_token_id = tokenizer.convert_tokens_to_ids(config['image_token'])
global_image_token_id = tokenizer.convert_tokens_to_ids(config.get('global_image_token', '<|global_image|>'))
image_token_positions = []
for idx, token_id in enumerate(token_ids[0]):
    if token_id == image_token_id or token_id == global_image_token_id:
        image_token_positions.append(idx)

print(f"Image token ID: {image_token_id}")
print(f"Global image token ID: {global_image_token_id}")
print(f"Number of image token positions: {len(image_token_positions)}")
print(f"First 10 positions: {image_token_positions[:10]}")

np.save("python_step4_token_ids.npy", token_ids.cpu().numpy())
np.save("python_step4_image_positions.npy", np.array(image_token_positions))
print(f"\nSaved token_ids and positions")

print("\n" + "="*70)
print("Pipeline analysis complete!")
print("="*70)
