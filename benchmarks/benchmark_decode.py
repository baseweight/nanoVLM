"""
Benchmark Python decode loop performance
"""
import torch
import time
import numpy as np
from PIL import Image
from data.processors import get_image_processor
from executorch.extension.pybindings.portable_lib import _load_for_executorch
from transformers import AutoTokenizer
import json

# Load config
config = json.load(open("executorch_models_portable/config.json"))

# Load models
print("Loading models...")
start = time.time()
vision_encoder = _load_for_executorch("executorch_models_portable/vision_encoder.pte")
modality_projector = _load_for_executorch("executorch_models_portable/modality_projector.pte")
prefill_decoder = _load_for_executorch("executorch_models_portable/language_decoder_prefill.pte")
decode_decoder = _load_for_executorch("executorch_models_portable/language_decoder_decode.pte")
token_embedding = _load_for_executorch("executorch_models_portable/token_embedding.pte")
lm_head = _load_for_executorch("executorch_models_portable/lm_head.pte")
print(f"Models loaded in {time.time() - start:.2f}s")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("/tmp/tokenizer")
vlm_extra_tokens = config.get('vlm_extra_tokens', {})
tokenizer.add_special_tokens({"additional_special_tokens": list(vlm_extra_tokens.values())})

# 1. Preprocess image
print("\n1. Preprocessing image...")
start = time.time()
img = Image.open("assets/image.png").convert("RGB")
processor = get_image_processor(
    max_img_size=config.get('max_img_size', 2048),
    splitted_image_size=config.get('splitted_image_size', 512),
    resize_to_max_side_len=config.get('resize_to_max_side_len', True)
)
processed_images_tensor, grid_info = processor(img)
processed_images = list(processed_images_tensor.unbind(0))
print(f"   Time: {time.time() - start:.3f}s ({len(processed_images)} images)")

# 2. Run vision encoder
print("\n2. Running vision encoder...")
start = time.time()
all_image_embeddings = []
for img_tensor in processed_images:
    vision_output = vision_encoder.forward((img_tensor.unsqueeze(0),))[0]
    proj_output = modality_projector.forward((vision_output,))[0]
    all_image_embeddings.append(proj_output)
print(f"   Time: {time.time() - start:.3f}s")

# 3. Tokenize
print("\n3. Tokenizing...")
start = time.time()
def get_image_string(grid_h, grid_w):
    image_string = ""
    image_token = vlm_extra_tokens.get('image_token', '<|image|>')
    global_image_token = vlm_extra_tokens.get('global_image_token', '<|global_image|>')
    if grid_h > 1 or grid_w > 1:
        image_string += global_image_token
        image_string += image_token * config['mp_image_token_length']
    for row in range(grid_h):
        for col in range(grid_w):
            image_string += f"<row_{row+1}_col_{col+1}>"
            image_string += image_token * config['mp_image_token_length']
    return image_string

grid_h, grid_w = grid_info
image_string = get_image_string(grid_h, grid_w)
prompt = "What is this?"
formatted_prompt = f"<|im_start|>user\n{image_string}{prompt}<|im_end|>\n<|im_start|>assistant\n"
token_ids = tokenizer.encode(formatted_prompt, return_tensors="pt")
print(f"   Time: {time.time() - start:.3f}s ({token_ids.shape[1]} tokens)")

# 4. Get token embeddings
print("\n4. Getting token embeddings...")
start = time.time()
text_embeddings = token_embedding.forward((token_ids,))[0]
print(f"   Time: {time.time() - start:.3f}s")

# 5. Combine embeddings
print("\n5. Combining embeddings...")
start = time.time()
image_token = vlm_extra_tokens.get('image_token', '<|image|>')
global_image_token = vlm_extra_tokens.get('global_image_token', '<|global_image|>')
image_token_id = tokenizer.convert_tokens_to_ids(image_token)
global_image_token_id = tokenizer.convert_tokens_to_ids(global_image_token)
image_token_positions = []
for idx, token_id in enumerate(token_ids[0]):
    if token_id == image_token_id or token_id == global_image_token_id:
        image_token_positions.append(idx)

# Concatenate all image embeddings
all_img_emb = torch.cat(all_image_embeddings, dim=1)  # [1, total_tokens, hidden_dim]
combined_embeddings = text_embeddings.clone()
num_replacements = min(len(image_token_positions), all_img_emb.shape[1])
for i in range(num_replacements):
    pos = image_token_positions[i]
    combined_embeddings[0, pos, :] = all_img_emb[0, i, :]
print(f"   Time: {time.time() - start:.3f}s")

# 6. Prefill
print("\n6. Running prefill...")
start = time.time()
seq_len = token_ids.shape[1]
attention_mask = torch.ones((1, seq_len), dtype=torch.long)
position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
prefill_outputs = prefill_decoder.forward((combined_embeddings, attention_mask, position_ids))
prefill_hidden = prefill_outputs[0]
kv_cache = prefill_outputs[1:]
print(f"   Time: {time.time() - start:.3f}s")

# 7. First token prediction
print("\n7. Getting first token...")
start = time.time()
last_hidden = prefill_hidden[0, -1:, :]  # [1, 1, hidden_dim]
logits = lm_head.forward((last_hidden,))[0]
next_token = logits[0, 0].argmax().item()
print(f"   Time: {time.time() - start:.3f}s (token={next_token})")

# 8. Decode loop (measure per-token time)
print("\n8. Decode loop (10 tokens)...")
generated_tokens = [next_token]
all_tokens = token_ids[0].tolist() + [next_token]  # Initial tokens + first generated
decode_times = []
current_seq_len = seq_len

for step in range(9):  # 9 more tokens (already have 1)
    step_start = time.time()

    # Get embedding for new token
    token_tensor = torch.tensor([[next_token]], dtype=torch.long)
    token_emb = token_embedding.forward((token_tensor,))[0]

    # Attention mask and position
    decode_mask = torch.ones((1, current_seq_len + 1), dtype=torch.long)
    decode_pos = torch.tensor([[current_seq_len]], dtype=torch.long)

    # Decode
    decode_inputs = (token_emb, decode_mask, decode_pos) + tuple(kv_cache)
    decode_outputs = decode_decoder.forward(decode_inputs)
    decode_hidden = decode_outputs[0]
    kv_cache = decode_outputs[1:]

    # Get logits and sample
    logits = lm_head.forward((decode_hidden,))[0]
    next_token = logits[0, 0].argmax().item()

    generated_tokens.append(next_token)
    all_tokens.append(next_token)
    current_seq_len += 1

    step_time = time.time() - step_start
    decode_times.append(step_time)
    print(f"   Token {step+1}: {step_time*1000:.1f}ms (token={next_token})")

print(f"\n   Average decode time: {np.mean(decode_times)*1000:.1f}ms per token")
print(f"   Total decode time: {sum(decode_times):.3f}s")

# Save tokens
np.save("python_decode_all_tokens.npy", np.array(all_tokens))
np.save("python_decode_generated_tokens.npy", np.array(generated_tokens))
print(f"\n   Saved tokens to python_decode_all_tokens.npy and python_decode_generated_tokens.npy")
print(f"   Total tokens: {len(all_tokens)}, Generated: {len(generated_tokens)}")
print(f"   Generated token IDs: {generated_tokens}")

# Decode text
decoded = tokenizer.decode(generated_tokens, skip_special_tokens=True)
print(f"\nGenerated text: {decoded}")
