"""
Test ExecuTorch .pte files using the ExecuTorch runtime.

This script loads and tests the optimized .pte files (not .pt2 files).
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
    prefill_path = os.path.join(model_dir, "language_decoder_prefill.pte")
    decode_path = os.path.join(model_dir, "language_decoder_decode.pte")
    token_embedding_path = os.path.join(model_dir, "token_embedding.pte")
    lm_head_path = os.path.join(model_dir, "lm_head.pte")

    # Check which core files exist (required)
    required_files = [
        (vision_path, "vision_encoder.pte"),
        (projection_path, "modality_projector.pte"),
        (prefill_path, "language_decoder_prefill.pte"),
        (decode_path, "language_decoder_decode.pte")
    ]

    missing_required = []
    for path, name in required_files:
        if not os.path.exists(path):
            missing_required.append(name)

    if missing_required:
        print(f"❌ Missing required .pte files: {', '.join(missing_required)}")
        print(f"   Make sure to export with: python export_executorch.py --checkpoint <model> --output_dir {model_dir}")
        return None

    # Check for optional embedding files (can fall back to legacy)
    has_embedding_pte = os.path.exists(token_embedding_path) and os.path.exists(lm_head_path)
    embeddings_pt_path = os.path.join(model_dir, "embeddings.pt")

    # Load core models
    print("Loading vision_encoder.pte...")
    vision_module = _load_for_executorch(vision_path)

    print("Loading modality_projector.pte...")
    projection_module = _load_for_executorch(projection_path)

    print("Loading language_decoder_prefill.pte...")
    prefill_module = _load_for_executorch(prefill_path)

    print("Loading language_decoder_decode.pte...")
    decode_module = _load_for_executorch(decode_path)

    # Load embedding models (either .pte or legacy .pt)
    token_embedding_module = None
    lm_head_module = None
    embeddings = None

    if has_embedding_pte:
        print("Loading token_embedding.pte...")
        token_embedding_module = _load_for_executorch(token_embedding_path)

        print("Loading lm_head.pte...")
        lm_head_module = _load_for_executorch(lm_head_path)
    elif os.path.exists(embeddings_pt_path):
        print("Loading legacy embeddings.pt (token_embedding.pte and lm_head.pte not found)...")
        embeddings = torch.load(embeddings_pt_path, map_location='cpu')
    else:
        print("⚠️  Warning: No embedding files found (.pte or .pt)")
        print("   Inference tests will not work without embeddings")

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
        'prefill': prefill_module,
        'decode': decode_module,
        'token_embedding': token_embedding_module,  # May be None
        'lm_head': lm_head_module,  # May be None
        'embeddings': embeddings,  # Legacy format (may be None)
        'config': config
    }


def test_pte_inference(models, image_path, prompt="Describe this image in detail.", max_new_tokens=50):
    """Test inference with .pte models."""

    config = models['config']
    if config is None:
        print("❌ Cannot run inference without config")
        return None

    print(f"\n{'='*70}")
    print("Testing .pte model inference")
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

    # Save preprocessed images for C++ testing
    for i, img_tensor in enumerate(processed_images):
        np.save(f"python_preprocessed_image_{i}.npy", img_tensor.cpu().numpy())
    print(f"   DEBUG - Saved {len(processed_images)} preprocessed images to python_preprocessed_image_*.npy")

    # 2. Encode all images
    print("\n2. Running vision encoder on all images...")
    print(f"   DEBUG - processed_images type: {type(processed_images)}, length: {len(processed_images)}")
    all_image_embeddings = []
    for i, img_tensor in enumerate(processed_images):
        if i == 0:
            print(f"   DEBUG - First image tensor shape: {img_tensor.shape}")
            print(f"   DEBUG - First image pixel values [0:10]: {img_tensor[0, 0, 0:10].tolist()}")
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

        # Debug: Print first image's projection output
        if i == 0:
            print(f"   DEBUG - First image projection output (first 10 values): {image_emb[0, 0, :10].tolist()}")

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

    # Check which embedding method to use
    if models['token_embedding'] is not None:
        # Use .pte model
        token_embedding_output = models['token_embedding'].forward([input_ids])
        if isinstance(token_embedding_output, (list, tuple)):
            text_embeddings = token_embedding_output[0]
        else:
            text_embeddings = token_embedding_output
    elif models['embeddings'] is not None:
        # Use legacy weights
        text_embeddings = torch.nn.functional.embedding(input_ids, models['embeddings']['token_embedding'])
    else:
        print("   ❌ No embedding model or weights available")
        return None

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
    replaced_positions = []
    replaced_token_ids = []

    print(f"   DEBUG - Token replacement details:")
    print(f"   DEBUG - image_token_id: {image_token_id}, global_image_token_id: {global_image_token_id}")
    print(f"   DEBUG - Total input tokens: {input_ids.shape[1]}")
    print(f"   DEBUG - Token at position 3: {input_ids[0, 3].item() if input_ids.shape[1] > 3 else 'N/A'}")
    print(f"   DEBUG - Token at position 4: {input_ids[0, 4].item() if input_ids.shape[1] > 4 else 'N/A'}")

    for i in range(input_ids.shape[1]):
        token_id = input_ids[0, i].item()
        if token_id in [image_token_id, global_image_token_id]:
            if image_emb_idx < image_embeddings_flat.shape[1]:
                combined_embeddings.append(image_embeddings_flat[0, image_emb_idx:image_emb_idx+1])
                replaced_positions.append(i)
                replaced_token_ids.append(token_id)
                image_emb_idx += 1
            else:
                combined_embeddings.append(text_embeddings[0, i:i+1])
        else:
            combined_embeddings.append(text_embeddings[0, i:i+1])

    combined_embeddings = torch.cat(combined_embeddings, dim=0).unsqueeze(0)
    seq_len = combined_embeddings.shape[1]
    print(f"   Combined embeddings: {combined_embeddings.shape}")

    # Print replacement summary
    print(f"   DEBUG - Total positions replaced: {len(replaced_positions)}")
    print(f"   DEBUG - Replaced positions (first 20): {replaced_positions[:20]}")
    print(f"   DEBUG - Replaced token IDs (first 20): {replaced_token_ids[:20]}")
    image_token_count = sum(1 for tid in replaced_token_ids if tid == image_token_id)
    global_image_token_count = sum(1 for tid in replaced_token_ids if tid == global_image_token_id)
    print(f"   DEBUG - <|image|> tokens replaced: {image_token_count}")
    print(f"   DEBUG - <|global_image|> tokens replaced: {global_image_token_count}")

    # Debug: Save and print combined embeddings stats
    print(f"   DEBUG - Combined embeddings first 10 values: {combined_embeddings[0, 0, :10].tolist()}")
    print(f"   DEBUG - Combined embeddings last 10 values: {combined_embeddings[0, -1, :10].tolist()}")
    print(f"   DEBUG - Combined embeddings mean: {combined_embeddings.mean().item():.6f}, std: {combined_embeddings.std().item():.6f}")

    # Save first and last token embeddings for detailed comparison
    np.save("python_prefill_first_emb.npy", combined_embeddings[0, 0, :].cpu().numpy())
    np.save("python_prefill_last_emb.npy", combined_embeddings[0, -1, :].cpu().numpy())

    # Save complete combined embeddings for C++ testing
    np.save("python_prefill_combined_embeddings.npy", combined_embeddings.cpu().numpy())
    print(f"   DEBUG - Saved first and last token embeddings")
    print(f"   DEBUG - Saved complete combined embeddings to python_prefill_combined_embeddings.npy")

    # 6. Prefill phase
    print("\n6. Running prefill...")
    attention_mask = torch.ones(1, seq_len, dtype=torch.long)
    position_ids = torch.arange(0, seq_len, dtype=torch.long).unsqueeze(0)

    # Debug: Print attention mask and position IDs
    print(f"   DEBUG - Attention mask shape: {attention_mask.shape}, sum: {attention_mask.sum().item()}")
    print(f"   DEBUG - Position IDs shape: {position_ids.shape}")
    print(f"   DEBUG - Position IDs first 10: {position_ids[0, :10].tolist()}")
    print(f"   DEBUG - Position IDs last 10: {position_ids[0, -10:].tolist()}")

    prefill_output = models['prefill'].forward([
        combined_embeddings,
        attention_mask,
        position_ids
    ])

    # Parse prefill output
    if isinstance(prefill_output, (list, tuple)):
        if len(prefill_output) == 1:
            # Single output - might be tuple (hidden, kv_cache)
            output = prefill_output[0]
            if isinstance(output, (list, tuple)) and len(output) >= 2:
                hidden_states = output[0]
                # Rest are KV cache tensors (flattened)
                kv_cache_flat = output[1:]
            else:
                print(f"❌ Unexpected prefill output structure: {type(output)}")
                return None
        else:
            # Multiple outputs: hidden_states + KV cache tensors
            hidden_states = prefill_output[0]
            kv_cache_flat = prefill_output[1:]
    else:
        print(f"❌ Unexpected prefill output type: {type(prefill_output)}")
        return None

    print(f"   Hidden states: {hidden_states.shape}")
    print(f"   KV cache: {len(kv_cache_flat)} tensors")

    # Convert KV cache from flat to list of dicts
    n_blocks = config['lm_n_blocks']
    kv_cache = []
    for i in range(n_blocks):
        key_idx = i * 2
        value_idx = i * 2 + 1
        if key_idx < len(kv_cache_flat) and value_idx < len(kv_cache_flat):
            kv_cache.append({
                'key': kv_cache_flat[key_idx],
                'value': kv_cache_flat[value_idx]
            })

    print(f"   Reconstructed KV cache: {len(kv_cache)} blocks")

    # Get first token
    last_hidden = hidden_states[:, -1:, :]

    # Save prefill hidden state for debugging
    np.save("python_prefill_last_hidden.npy", last_hidden.cpu().numpy())
    print(f"   DEBUG - Saved last hidden state: shape {last_hidden.shape}")
    print(f"   DEBUG - Last hidden state first 10 values: {last_hidden[0, 0, :10].tolist()}")

    # Use appropriate LM head
    if models['lm_head'] is not None:
        lm_head_output = models['lm_head'].forward([last_hidden])
        if isinstance(lm_head_output, (list, tuple)):
            logits = lm_head_output[0]
        else:
            logits = lm_head_output
    elif models['embeddings'] is not None:
        logits = torch.matmul(last_hidden, models['embeddings']['lm_head'].T)
    else:
        print("   ❌ No LM head model or weights available")
        return None

    # Save logits for debugging
    np.save("python_first_token_logits.npy", logits.cpu().numpy())
    print(f"   DEBUG - Saved first token logits: shape {logits.shape}")
    print(f"   DEBUG - Logits first 10 values: {logits[0, 0, :10].tolist()}")
    print(f"   DEBUG - Logits max value: {logits.max().item()}, min value: {logits.min().item()}")

    next_token_id = torch.argmax(logits, dim=-1)
    generated_ids = [next_token_id.item()]

    print(f"   DEBUG - First token ID from argmax: {next_token_id.item()}")

    print(f"\n7. Decoding (max {max_new_tokens} tokens)...")
    print(f"Generated tokens: ", end='', flush=True)

    # Save decode loop input tokens (for debugging C++ version)
    decode_input_tokens = [next_token_id.item()]  # Start with first token

    # 7. Decode phase
    for step in range(max_new_tokens - 1):
        debug_this_step = (step < 3)  # Debug first 3 steps

        if debug_this_step:
            print(f"\n  Python DEBUG - Decode step {step+1}:")
            print(f"    seq_len: {seq_len}, step: {step}")
            print(f"    next_token to embed: {next_token_id.item()}")

        # Get embedding for next token
        if models['token_embedding'] is not None:
            next_embedding_output = models['token_embedding'].forward([next_token_id])
            if isinstance(next_embedding_output, (list, tuple)):
                next_embedding = next_embedding_output[0]
            else:
                next_embedding = next_embedding_output
        elif models['embeddings'] is not None:
            next_embedding = torch.nn.functional.embedding(next_token_id, models['embeddings']['token_embedding'])
        else:
            print("\n❌ No embedding model or weights available")
            break

        # Update attention mask and position IDs
        current_pos = seq_len + step
        current_seq_len = current_pos + 1
        decode_attention_mask = torch.ones(1, current_seq_len, dtype=torch.long)
        decode_position_ids = torch.tensor([[current_pos]], dtype=torch.long)

        if debug_this_step:
            print(f"    current_pos: {current_pos}, current_seq_len: {current_seq_len}")
            print(f"    attention_mask shape: {decode_attention_mask.shape}")
            print(f"    position_ids: {decode_position_ids.tolist()}")

        # Flatten KV cache for decode input
        kv_cache_input = []
        for block_cache in kv_cache:
            kv_cache_input.append(block_cache['key'])
            kv_cache_input.append(block_cache['value'])

        # Run decode
        decode_output = models['decode'].forward([
            next_embedding,
            decode_attention_mask,
            decode_position_ids,
            *kv_cache_input  # Unpack flattened KV cache
        ])

        # Parse decode output (similar to prefill)
        if isinstance(decode_output, (list, tuple)):
            if len(decode_output) >= 2:
                if isinstance(decode_output[0], (list, tuple)):
                    hidden_states = decode_output[0][0]
                    kv_cache_flat = decode_output[0][1:]
                else:
                    hidden_states = decode_output[0]
                    kv_cache_flat = decode_output[1:]
            else:
                print(f"\n❌ Unexpected decode output length: {len(decode_output)}")
                break
        else:
            print(f"\n❌ Unexpected decode output type: {type(decode_output)}")
            break

        # Update KV cache
        kv_cache = []
        for i in range(n_blocks):
            key_idx = i * 2
            value_idx = i * 2 + 1
            if key_idx < len(kv_cache_flat) and value_idx < len(kv_cache_flat):
                kv_cache.append({
                    'key': kv_cache_flat[key_idx],
                    'value': kv_cache_flat[value_idx]
                })

        if debug_this_step:
            print(f"    hidden_states shape: {hidden_states.shape}")
            print(f"    Updated KV cache: {len(kv_cache)} blocks")
            if len(kv_cache) > 0:
                print(f"    First KV key shape: {kv_cache[0]['key'].shape}")

        # Get next token
        last_hidden = hidden_states[:, -1:, :]

        if models['lm_head'] is not None:
            lm_head_output = models['lm_head'].forward([last_hidden])
            if isinstance(lm_head_output, (list, tuple)):
                logits = lm_head_output[0]
            else:
                logits = lm_head_output
        elif models['embeddings'] is not None:
            logits = torch.matmul(last_hidden, models['embeddings']['lm_head'].T)
        else:
            print("\n❌ No LM head model or weights available")
            break

        if debug_this_step:
            print(f"    Hidden vec (first 5): {last_hidden[0, 0, :5].tolist()}")
            print(f"    Logits (first 5): {logits[0, 0, :5].tolist()}")
            print(f"    Max logit: {logits.max().item():.4f} at token {torch.argmax(logits).item()}")

        next_token_id = torch.argmax(logits, dim=-1)
        token_id = next_token_id.item()
        generated_ids.append(token_id)
        decode_input_tokens.append(token_id)  # Save for debugging

        # Print token
        token_str = tokenizer.decode([token_id])
        print(token_str, end='', flush=True)

        # Check for EOS
        if token_id == tokenizer.eos_token_id:
            break

    print()  # Newline

    # Decode all generated tokens
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    # Save decode input tokens for C++ debugging
    # Note: decode_input_tokens contains the token fed to each decode iteration
    # First token is from prefill output, subsequent tokens are from previous decode outputs
    decode_tokens_path = "python_decode_input_tokens.npy"
    np.save(decode_tokens_path, np.array(decode_input_tokens, dtype=np.int64))
    print(f"\n  ✓ Saved decode input tokens to {decode_tokens_path}")
    print(f"    Total decode iterations: {len(decode_input_tokens)}")
    print(f"    Token IDs: {decode_input_tokens[:10]}..." if len(decode_input_tokens) > 10 else f"    Token IDs: {decode_input_tokens}")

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
    print("Testing basic forward passes")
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
    print("\n3. Testing token_embedding...")
    try:
        test_tokens = torch.randint(0, config['lm_vocab_size'], (1, 10), dtype=torch.long)

        if models['token_embedding'] is not None:
            output = models['token_embedding'].forward([test_tokens])
            if isinstance(output, (list, tuple)):
                token_emb = output[0]
            else:
                token_emb = output
            print(f"   ✅ Input: {test_tokens.shape} -> Output: {token_emb.shape} (using .pte)")
        elif models['embeddings'] is not None:
            token_emb = torch.nn.functional.embedding(test_tokens, models['embeddings']['token_embedding'])
            print(f"   ✅ Input: {test_tokens.shape} -> Output: {token_emb.shape} (using legacy .pt)")
        else:
            print(f"   ⚠️  Skipped (no embedding model available)")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        all_passed = False

    # Test 4: Prefill
    print("\n4. Testing language_decoder_prefill.pte...")
    try:
        seq_len = 32
        test_embeddings = torch.randn(1, seq_len, config['lm_hidden_dim'])
        test_mask = torch.ones(1, seq_len, dtype=torch.long)
        test_pos = torch.arange(0, seq_len, dtype=torch.long).unsqueeze(0)

        output = models['prefill'].forward([test_embeddings, test_mask, test_pos])
        if isinstance(output, (list, tuple)):
            if len(output) >= 2:
                hidden = output[0] if not isinstance(output[0], (list, tuple)) else output[0][0]
                print(f"   ✅ Input: {test_embeddings.shape} -> Hidden: {hidden.shape}, KV cache: {len(output)-1} tensors")
            else:
                print(f"   ⚠️  Unexpected output length: {len(output)}")
        else:
            print(f"   ⚠️  Unexpected output type: {type(output)}")
    except Exception as e:
        print(f"   ❌ Failed: {e}")
        all_passed = False

    # Test 5: LM head
    print("\n5. Testing lm_head...")
    try:
        test_hidden = torch.randn(1, 1, config['lm_hidden_dim'])

        if models['lm_head'] is not None:
            output = models['lm_head'].forward([test_hidden])
            if isinstance(output, (list, tuple)):
                logits = output[0]
            else:
                logits = output
            print(f"   ✅ Input: {test_hidden.shape} -> Output: {logits.shape} (using .pte)")
        elif models['embeddings'] is not None:
            logits = torch.matmul(test_hidden, models['embeddings']['lm_head'].T)
            print(f"   ✅ Input: {test_hidden.shape} -> Output: {logits.shape} (using legacy .pt)")
        else:
            print(f"   ⚠️  Skipped (no LM head model available)")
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
    parser = argparse.ArgumentParser(description='Test ExecuTorch .pte files')
    parser.add_argument(
        '--model_dir',
        type=str,
        default='executorch_models_dynamic',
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
