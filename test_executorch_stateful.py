"""
Test ExecuTorch .pte files with STATEFUL KV cache.

This script tests the new stateful decoder export where KV cache is managed
internally as buffers using register_buffer().

Key differences from old version:
- Single language_decoder.pte (not separate prefill/decode)
- Decoder takes only 2 inputs: (embeddings, position_ids)
- Decoder returns only 1 output: (hidden_states)
- No KV cache inputs/outputs - managed internally

Requires: pip install executorch
"""
import argparse
import torch
import json
import os
import numpy as np
from PIL import Image


def load_pte_models(model_dir):
    """Load all .pte models using ExecuTorch runtime."""
    print(f"Loading .pte models from {model_dir}...")

    try:
        from executorch.extension.pybindings.portable_lib import _load_for_executorch
    except ImportError:
        print("❌ ExecuTorch not installed. Install with: pip install executorch")
        return None

    # Load each .pte file
    vision_path = os.path.join(model_dir, "vision_encoder.pte")
    projection_path = os.path.join(model_dir, "modality_projector.pte")
    decoder_path = os.path.join(model_dir, "language_decoder.pte")  # Single unified decoder
    token_embedding_path = os.path.join(model_dir, "token_embedding.pte")
    lm_head_path = os.path.join(model_dir, "lm_head.pte")

    # Check which core files exist (required)
    required_files = [
        (vision_path, "vision_encoder.pte"),
        (projection_path, "modality_projector.pte"),
        (decoder_path, "language_decoder.pte"),
    ]

    missing_required = []
    for path, name in required_files:
        if not os.path.exists(path):
            missing_required.append(name)

    if missing_required:
        print(f"❌ Missing required .pte files: {', '.join(missing_required)}")
        print(f"   Make sure to export with: python export_executorch_stateful.py --checkpoint <model> --output_dir {model_dir}")
        return None

    # Check for embedding files
    has_embedding_pte = os.path.exists(token_embedding_path) and os.path.exists(lm_head_path)

    if not has_embedding_pte:
        print("❌ Missing token_embedding.pte and lm_head.pte")
        return None

    # Load core models
    print("Loading vision_encoder.pte...")
    vision_module = _load_for_executorch(vision_path)

    print("Loading modality_projector.pte...")
    projection_module = _load_for_executorch(projection_path)

    print("Loading language_decoder.pte (stateful)...")
    decoder_module = _load_for_executorch(decoder_path)

    print("Loading token_embedding.pte...")
    token_embedding_module = _load_for_executorch(token_embedding_path)

    print("Loading lm_head.pte...")
    lm_head_module = _load_for_executorch(lm_head_path)

    # Load config
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.exists(config_path):
        print(f"⚠️  Warning: config.json not found at {config_path}")
        config = None
    else:
        with open(config_path, 'r') as f:
            config = json.load(f)

    print("✅ All .pte models loaded successfully")

    return {
        'vision': vision_module,
        'projection': projection_module,
        'decoder': decoder_module,  # Single stateful decoder
        'token_embedding': token_embedding_module,
        'lm_head': lm_head_module,
        'config': config
    }


def test_pte_inference(models, image_path, prompt="Describe this image in detail.", max_new_tokens=50):
    """Test inference with stateful .pte models."""

    config = models['config']
    if config is None:
        print("❌ Cannot run inference without config")
        return None

    print(f"\n{'='*70}")
    print("Testing STATEFUL .pte model inference")
    print(f"{'='*70}")
    print(f"Image: {image_path}")
    print(f"Prompt: {prompt}")

    # 1. Preprocess image
    from data.processors import get_image_processor, get_tokenizer, get_image_string

    print("\n1. Preprocessing image...")
    image = Image.open(image_path).convert('RGB')

    resize_to_max_side_len = config.get('resize_to_max_side_len', False)
    image_processor = get_image_processor(
        config['max_img_size'],
        config['vit_img_size'],
        resize_to_max_side_len
    )

    processed_images, splitted_ratio = image_processor(image)
    print(f"   Number of images: {len(processed_images)} (grid: {splitted_ratio})")

    # 2. Encode all images
    print("\n2. Running vision encoder on all images...")
    all_image_embeddings = []
    for i, img_tensor in enumerate(processed_images):
        img_batch = img_tensor.unsqueeze(0)  # Add batch dimension
        vision_output = models['vision'].forward([img_batch])

        # ExecuTorch runtime returns a list of outputs
        if isinstance(vision_output, (list, tuple)):
            vision_features = vision_output[0]
        else:
            vision_features = vision_output

        # Project to language space
        projection_output = models['projection'].forward([vision_features])
        if isinstance(projection_output, (list, tuple)):
            image_emb = projection_output[0]
        else:
            image_emb = projection_output

        all_image_embeddings.append(image_emb)
        print(f"   Image {i}: vision {vision_features.shape} -> projection {image_emb.shape}")

    # Concatenate all image embeddings
    all_image_embeddings = torch.cat(all_image_embeddings, dim=0)
    print(f"   All image embeddings: {all_image_embeddings.shape}")

    # 3. Prepare text with image tokens
    print("\n3. Tokenizing prompt with image tokens...")
    tokenizer = get_tokenizer(
        config['lm_tokenizer'],
        config['vlm_extra_tokens'],
        config['lm_chat_template']
    )

    image_string = get_image_string(tokenizer, [splitted_ratio], config['mp_image_token_length'])
    messages = [{'role': 'user', 'content': image_string + prompt}]
    formatted_prompt = tokenizer.apply_chat_template([messages], tokenize=False, add_generation_prompt=True)[0]

    tokens = tokenizer.encode(formatted_prompt, add_special_tokens=False)
    input_ids = torch.tensor([tokens], dtype=torch.long)
    print(f"   Input tokens: {len(tokens)}")

    # 4. Get token embeddings
    print("\n4. Getting token embeddings...")
    token_embedding_output = models['token_embedding'].forward([input_ids])
    if isinstance(token_embedding_output, (list, tuple)):
        text_embeddings = token_embedding_output[0]
    else:
        text_embeddings = token_embedding_output
    print(f"   Text embeddings: {text_embeddings.shape}")

    # 5. Replace image tokens with image embeddings
    print("\n5. Replacing image tokens with image embeddings...")
    image_token = config['vlm_extra_tokens']['image_token']
    global_image_token = config['vlm_extra_tokens']['global_image_token']
    image_token_id = tokenizer.convert_tokens_to_ids(image_token)
    global_image_token_id = tokenizer.convert_tokens_to_ids(global_image_token)

    # Flatten image embeddings
    image_embeddings_flat = all_image_embeddings.reshape(1, -1, all_image_embeddings.shape[-1])

    # Build combined embeddings
    combined_embeddings = []
    image_emb_idx = 0

    for i in range(input_ids.shape[1]):
        token_id = input_ids[0, i].item()
        if token_id in [image_token_id, global_image_token_id]:
            if image_emb_idx < image_embeddings_flat.shape[1]:
                combined_embeddings.append(image_embeddings_flat[0, image_emb_idx:image_emb_idx+1])
                image_emb_idx += 1
            else:
                combined_embeddings.append(text_embeddings[0, i:i+1])
        else:
            combined_embeddings.append(text_embeddings[0, i:i+1])

    combined_embeddings = torch.cat(combined_embeddings, dim=0).unsqueeze(0)
    seq_len = combined_embeddings.shape[1]
    print(f"   Combined embeddings: {combined_embeddings.shape}")
    print(f"   DEBUG - Combined embeddings mean: {combined_embeddings.mean().item():.6f}, std: {combined_embeddings.std().item():.6f}")

    # 6. Prefill phase (using stateful decoder)
    print("\n6. Running prefill with stateful decoder...")
    position_ids = torch.arange(0, seq_len, dtype=torch.long).unsqueeze(0)

    print(f"   DEBUG - Inputs:")
    print(f"     - embeddings: {combined_embeddings.shape}")
    print(f"     - position_ids: {position_ids.shape}")

    # NEW: Only 2 inputs! No attention mask, no KV cache
    prefill_output = models['decoder'].forward([
        combined_embeddings,
        position_ids
    ])

    # Parse output - should be single hidden states tensor
    if isinstance(prefill_output, (list, tuple)):
        hidden_states = prefill_output[0]
    else:
        hidden_states = prefill_output

    print(f"   DEBUG - Output:")
    print(f"     - hidden_states: {hidden_states.shape}")
    print(f"     - No KV cache outputs (managed internally!)")

    # Get first token
    last_hidden = hidden_states[:, -1:, :]
    print(f"   DEBUG - Last hidden state first 5 values: {last_hidden[0, 0, :5].tolist()}")

    lm_head_output = models['lm_head'].forward([last_hidden])
    if isinstance(lm_head_output, (list, tuple)):
        logits = lm_head_output[0]
    else:
        logits = lm_head_output

    print(f"   DEBUG - Logits first 5 values: {logits[0, 0, :5].tolist()}")

    next_token_id = torch.argmax(logits, dim=-1)
    generated_ids = [next_token_id.item()]
    print(f"   DEBUG - First token ID: {next_token_id.item()}")

    print(f"\n7. Decoding with stateful decoder (max {max_new_tokens} tokens)...")
    print(f"Generated tokens: ", end='', flush=True)

    # 7. Decode phase - MUCH SIMPLER!
    for step in range(max_new_tokens - 1):
        debug_this_step = (step < 3)  # Debug first 3 steps

        if debug_this_step:
            print(f"\n  Python DEBUG - Decode step {step+1}:")
            print(f"    next_token to embed: {next_token_id.item()}")

        # Get embedding for next token
        next_embedding_output = models['token_embedding'].forward([next_token_id])
        if isinstance(next_embedding_output, (list, tuple)):
            next_embedding = next_embedding_output[0]
        else:
            next_embedding = next_embedding_output

        # Current position
        current_pos = seq_len + step
        decode_position_ids = torch.tensor([[current_pos]], dtype=torch.long)

        if debug_this_step:
            print(f"    current_pos: {current_pos}")
            print(f"    position_ids: {decode_position_ids.tolist()}")

        # NEW: Only 2 inputs! Same as prefill
        decode_output = models['decoder'].forward([
            next_embedding,
            decode_position_ids
        ])

        # Parse output - just hidden states
        if isinstance(decode_output, (list, tuple)):
            hidden_states = decode_output[0]
        else:
            hidden_states = decode_output

        if debug_this_step:
            print(f"    hidden_states shape: {hidden_states.shape}")
            print(f"    No KV cache to manage!")

        # Get next token
        last_hidden = hidden_states[:, -1:, :]

        lm_head_output = models['lm_head'].forward([last_hidden])
        if isinstance(lm_head_output, (list, tuple)):
            logits = lm_head_output[0]
        else:
            logits = lm_head_output

        if debug_this_step:
            print(f"    Hidden vec (first 5): {last_hidden[0, 0, :5].tolist()}")
            print(f"    Logits (first 5): {logits[0, 0, :5].tolist()}")
            print(f"    Max logit: {logits.max().item():.4f} at token {torch.argmax(logits).item()}")

        next_token_id = torch.argmax(logits, dim=-1)
        token_id = next_token_id.item()
        generated_ids.append(token_id)

        # Print token
        token_str = tokenizer.decode([token_id])
        print(token_str, end='', flush=True)

        # Check for EOS
        if token_id == tokenizer.eos_token_id:
            break

    print()  # Newline

    # Decode all generated tokens
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    print(f"\n{'='*70}")
    print("Generated text:")
    print(f"{'='*70}")
    print(generated_text)
    print(f"{'='*70}\n")

    return generated_text


def test_basic_forward_pass(models):
    """Test basic forward pass through each model."""

    config = models['config']
    if config is None:
        print("❌ Cannot run basic test without config")
        return False

    print(f"\n{'='*70}")
    print("Testing basic forward passes (STATEFUL)")
    print(f"{'='*70}")

    all_passed = True

    # Test 1: Vision encoder
    print("\n1. Testing vision_encoder.pte...")
    try:
        test_image = torch.randn(1, 3, config['vit_img_size'], config['vit_img_size'])
        output = models['vision'].forward([test_image])
        if isinstance(output, (list, tuple)):
            vision_features = output[0]
        else:
            vision_features = output
        print(f"   ✅ Input: {test_image.shape} -> Output: {vision_features.shape}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        all_passed = False

    # Test 2: Modality projector
    print("\n2. Testing modality_projector.pte...")
    try:
        output = models['projection'].forward([vision_features])
        if isinstance(output, (list, tuple)):
            proj_features = output[0]
        else:
            proj_features = output
        print(f"   ✅ Input: {vision_features.shape} -> Output: {proj_features.shape}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        all_passed = False

    # Test 3: Token embedding
    print("\n3. Testing token_embedding.pte...")
    try:
        test_tokens = torch.randint(0, config['lm_vocab_size'], (1, 10), dtype=torch.long)
        output = models['token_embedding'].forward([test_tokens])
        if isinstance(output, (list, tuple)):
            token_emb = output[0]
        else:
            token_emb = output
        print(f"   ✅ Input: {test_tokens.shape} -> Output: {token_emb.shape}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        all_passed = False

    # Test 4: Stateful decoder (prefill)
    print("\n4. Testing language_decoder.pte (stateful - prefill)...")
    try:
        seq_len = 32
        test_embeddings = torch.randn(1, seq_len, config['lm_hidden_dim'])
        test_pos = torch.arange(0, seq_len, dtype=torch.long).unsqueeze(0)

        # Only 2 inputs!
        output = models['decoder'].forward([test_embeddings, test_pos])
        if isinstance(output, (list, tuple)):
            hidden = output[0]
        else:
            hidden = output
        print(f"   ✅ Input: embeddings {test_embeddings.shape}, position_ids {test_pos.shape}")
        print(f"      Output: hidden_states {hidden.shape} (no KV cache!)")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        all_passed = False

    # Test 5: Stateful decoder (decode - single token)
    print("\n5. Testing language_decoder.pte (stateful - decode)...")
    try:
        test_embeddings = torch.randn(1, 1, config['lm_hidden_dim'])
        test_pos = torch.tensor([[seq_len]], dtype=torch.long)

        # Only 2 inputs!
        output = models['decoder'].forward([test_embeddings, test_pos])
        if isinstance(output, (list, tuple)):
            hidden = output[0]
        else:
            hidden = output
        print(f"   ✅ Input: embeddings {test_embeddings.shape}, position_ids {test_pos.shape}")
        print(f"      Output: hidden_states {hidden.shape} (KV cache persists internally!)")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        all_passed = False

    # Test 6: LM head
    print("\n6. Testing lm_head.pte...")
    try:
        test_hidden = torch.randn(1, 1, config['lm_hidden_dim'])
        output = models['lm_head'].forward([test_hidden])
        if isinstance(output, (list, tuple)):
            logits = output[0]
        else:
            logits = output
        print(f"   ✅ Input: {test_hidden.shape} -> Output: {logits.shape}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        all_passed = False

    print(f"\n{'='*70}")
    if all_passed:
        print("✅ All basic tests passed!")
    else:
        print("⚠️  Some tests failed")
    print(f"{'='*70}\n")

    return all_passed


def main():
    parser = argparse.ArgumentParser(description='Test ExecuTorch .pte files with stateful KV cache')
    parser.add_argument(
        '--model_dir',
        type=str,
        default='executorch_models_stateful',
        help='Directory containing .pte files'
    )
    parser.add_argument(
        '--image',
        type=str,
        default='assets/demo.png',
        help='Path to test image'
    )
    parser.add_argument(
        '--prompt',
        type=str,
        default='Describe this image in detail.',
        help='Text prompt'
    )
    parser.add_argument(
        '--max_new_tokens',
        type=int,
        default=50,
        help='Maximum tokens to generate'
    )
    parser.add_argument(
        '--basic_test_only',
        action='store_true',
        help='Only run basic forward pass tests'
    )

    args = parser.parse_args()

    # Load models
    models = load_pte_models(args.model_dir)
    if models is None:
        return 1

    # Run basic tests
    basic_passed = test_basic_forward_pass(models)

    if not args.basic_test_only and basic_passed:
        # Run full inference test
        if os.path.exists(args.image):
            test_pte_inference(models, args.image, args.prompt, args.max_new_tokens)
        else:
            print(f"\n⚠️  Image not found: {args.image}")
            print("   Skipping inference test")

    return 0 if basic_passed else 1


if __name__ == '__main__':
    exit(main())
