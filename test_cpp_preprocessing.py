"""
Test Python preprocessing and save first image to compare with C++
"""
import torch
import numpy as np
from PIL import Image
from data.processors import get_image_processor

# Load image
image_path = "assets/image.png"
img = Image.open(image_path).convert("RGB")

print(f"Original image size: {img.size}")

# Use nanoVLM's image processor
processor = get_image_processor(
    max_img_size=2048,
    splitted_image_size=512,
    resize_to_max_side_len=False
)

# Process image
result = processor(img)
print(f"Result type: {type(result)}, length: {len(result)}")

# Unpack tuple - returns (images_tensor, grid_info)
if isinstance(result, tuple):
    processed_images_tensor, grid_info = result
    print(f"Images tensor shape: {processed_images_tensor.shape}")
    print(f"Grid info: {grid_info}")
    # Split into list of individual images
    processed_images = list(processed_images_tensor.unbind(0))
else:
    processed_images = result
    grid_info = None

print(f"Number of images after preprocessing: {len(processed_images)}")

# Get first image (global view)
first_image = processed_images[0]
print(f"\nFirst image (global view) shape: {first_image.shape}")  # Should be [3, 512, 512]

# Print first 10 values from channel 0
first_10 = first_image[0].flatten()[:10].tolist()
print(f"First 10 values [C=0]: {first_10}")

# Calculate mean of first channel
mean_c0 = first_image[0].mean().item()
print(f"Mean value [C=0]: {mean_c0:.4f}")

# Save to numpy for C++ comparison if needed
np.save("python_preprocessed_global.npy", first_image.cpu().numpy())
print("\nSaved first image to python_preprocessed_global.npy")

# Print info for all images
print("\n=== All Images ===")
for i, img in enumerate(processed_images):
    first_10 = img[0].flatten()[:10].tolist()
    mean_c0 = img[0].mean().item()
    print(f"Image {i}: shape={list(img.shape)}, first_10={[f'{v:.4f}' for v in first_10]}, mean={mean_c0:.4f}")
