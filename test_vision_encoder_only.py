"""
Test vision encoder with exact same input tensor in Python and C++.
Save a preprocessed tensor to file, then load and run in both environments.
"""
import torch
import numpy as np
from PIL import Image
import argparse
from data.processors import get_image_processor

def save_preprocessed_image():
    """Save preprocessed image tensor to file for C++ to load."""
    image_path = "assets/image.png"
    image = Image.open(image_path).convert('RGB')

    # Use same preprocessing as in test
    image_processor = get_image_processor(
        max_img_size=2048,
        splitted_image_size=512,
        resize_to_max_side_len=True
    )

    processed_images, splitted_ratio = image_processor(image)
    print(f"Processed {len(processed_images)} images, grid: {splitted_ratio}")

    # Save first image (global view) as numpy file
    first_image = processed_images[0]  # Shape: [3, 512, 512]
    print(f"First image shape: {first_image.shape}")
    print(f"First image dtype: {first_image.dtype}")
    print(f"First image min/max: {first_image.min():.6f} / {first_image.max():.6f}")
    print(f"First 10 values [0, 0:10]: {first_image[0, 0, 0:10].tolist()}")

    # Save as numpy file
    np.save("test_vision_input.npy", first_image.numpy())
    print("Saved preprocessed image to test_vision_input.npy")

    return first_image

def test_vision_encoder_python(input_tensor, model_dir="executorch_models_portable"):
    """Run vision encoder in Python."""
    from executorch.extension.pybindings.portable_lib import _load_for_executorch
    import os

    vision_path = os.path.join(model_dir, "vision_encoder.pte")
    projection_path = os.path.join(model_dir, "modality_projector.pte")

    print(f"\nLoading Python ExecuTorch models from {model_dir}...")
    vision_module = _load_for_executorch(vision_path)
    projection_module = _load_for_executorch(projection_path)

    # Add batch dimension
    img_batch = input_tensor.unsqueeze(0)  # [1, 3, 512, 512]
    print(f"Input tensor shape: {img_batch.shape}")
    print(f"Input tensor dtype: {img_batch.dtype}")

    # Run vision encoder
    vision_output = vision_module.forward([img_batch])
    if isinstance(vision_output, (list, tuple)):
        vision_features = vision_output[0]
    else:
        vision_features = vision_output

    print(f"Vision features shape: {vision_features.shape}")

    # Run projector
    projection_output = projection_module.forward([vision_features])
    if isinstance(projection_output, (list, tuple)):
        image_emb = projection_output[0]
    else:
        image_emb = projection_output

    print(f"Projection output shape: {image_emb.shape}")
    print(f"Projection output first 20 values: {image_emb[0, 0, :20].tolist()}")

    # Save output for C++ comparison
    np.save("test_vision_output_python.npy", image_emb.numpy())
    print("Saved Python vision output to test_vision_output_python.npy")

    return image_emb

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true", help="Save preprocessed image")
    parser.add_argument("--test", action="store_true", help="Test with saved image")
    parser.add_argument("--model_dir", default="executorch_models_portable")
    args = parser.parse_args()

    if args.save or not args.test:
        # Save preprocessed image
        input_tensor = save_preprocessed_image()

    if args.test or not args.save:
        # Load saved tensor
        if not args.save:
            input_tensor = torch.from_numpy(np.load("test_vision_input.npy"))
            print(f"\nLoaded preprocessed image: {input_tensor.shape}")
            print(f"First 10 values [0, 0:10]: {input_tensor[0, 0, 0:10].tolist()}")

        # Test vision encoder
        test_vision_encoder_python(input_tensor, args.model_dir)

if __name__ == "__main__":
    main()
