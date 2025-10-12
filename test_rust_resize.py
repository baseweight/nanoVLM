"""
Test what filter Rust's image crate should use to match Python.
"""
from PIL import Image
import numpy as np

# Load with PIL
img_pil = Image.open('assets/image.png').convert('RGB')
print(f"Original PIL size: {img_pil.size}")

# Resize with different PIL filters
filters = {
    'NEAREST': Image.NEAREST,
    'BOX': Image.BOX,
    'BILINEAR': Image.BILINEAR,
    'HAMMING': Image.HAMMING,
    'BICUBIC': Image.BICUBIC,
    'LANCZOS': Image.LANCZOS,
}

print("\nFirst 3 pixel values for each filter:")
for name, filter_type in filters.items():
    resized = img_pil.resize((512, 512), filter_type)
    arr = np.array(resized, dtype=np.float32) / 255.0
    print(f"{name:10s}: [{arr[0,0,0]:.6f}, {arr[0,0,1]:.6f}, {arr[0,1,0]:.6f}]")

# The Python code uses BICUBIC
print("\n✅ Python uses BICUBIC")
resized_bicubic = img_pil.resize((512, 512), Image.BICUBIC)
arr_bicubic = np.array(resized_bicubic, dtype=np.float32) / 255.0
print(f"BICUBIC values: [{arr_bicubic[0,0,0]:.6f}, {arr_bicubic[0,0,1]:.6f}, {arr_bicubic[0,1,0]:.6f}]")
