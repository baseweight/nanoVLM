"""
Compare decode tokens - Python side
Captures all tokens fed into the decoder during generation
"""
import torch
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
vision_encoder = _load_for_executorch("executorch_models_portable/vision_encoder.pte")
modality_projector = _load_for_executorch("executorch_models_portable/modality_projector.pte")
prefill_decoder = _load_for_executorch("executorch_models_portable/language_decoder_prefill.pte")
decode_decoder = _load_for_executorch("executorch_models_portable/language_decoder_decode.pte")
token_embedding = _load_for_executorch("executorch_models_portable/token_embedding.pte")
lm_head = _load_for_executorch("executorch_models_portable/lm_head.pte")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("/tmp/tokenizer")
vlm_extra_tokens = {
    config['image_token']: config['image_token'],
    config.get('global_image_token', '<|global_image|>'): config.get('global_image_token', '<|global_image|>'),
}
for i in range(1, 9):
    for j in range(1, 9):
        vlm_extra_tokens[f"<row_{i}_col_{j}>"] = f"<row_{i}_col_{j}>"
tokenizer.add_special_tokens({"additional_special_tokens": list(vlm_extra_tokens.keys())})

# Preprocess image
print("Preprocessing image...")
img = Image.open("assets/image.png").convert("RGB")
processor = get_image_processor(
    max_img_size=config.get('max_img_size', 2048),
    splitted_image_size=config.get('splitted_image_size', 512),
    resize_to_max_side_len=config.get('resize_to_max_side_len', True)
)
processed_images_tensor, grid_info = processor(img)
processed_images = list(processed_images_tensor.unbind(0))

# Run vision encoder
print("Running vision encoder...")
all_image_embeddings = []
for img_tensor in processed_images:
    vision_output = vision_encoder.forward((img_tensor.unsqueeze(0),))[0]
    proj_output = modality_projector.forward((vision_output,))[0]
    all_image_embeddings.append(proj_output)

# Tokenize
print("Tokenizing...")
def get_image_string(grid_h, grid_w):
    image_string = ""
    if grid_h > 1 or grid_w > 1:
        image_string += config.get('global_image_token', '<|global_image|>')
        image_string += config['image_token'] * config['mp_image_token_length']
    for row in range(grid_h):
        for col in range(grid_w):
            image_string += f"<row_{row+1}_col_{col+1}>"
            image_string += config['image_token'] * config['mp_image_token_length']
    return image_string

grid_h, grid_w = grid_info
image_string = get_image_string(grid_h, grid_w)
prompt = "What is this?"
formatted_prompt = f"<|im_start|>user\n{image_string}{prompt}<|im_end|>\n<|im_start|>assistant\n"
token_ids = tokenizer.encode(formatted_prompt, return_tensors="pt")

print(f"Initial prompt tokens: {token_ids.shape[1]}")
print(f"First 20 tokens: {token_ids[0, :20].tolist()}")

# Get token embeddings
text_embeddings = token_embedding.forward((token_ids,))[0]

# Combine embeddings
image_token_id = tokenizer.convert_tokens_to_ids(config['image_token'])
global_image_token_id = tokenizer.convert_tokens_to_ids(config.get('global_image_token', '<|global_image|>'))
image_token_positions = []
for idx, token_id in enumerate(token_ids[0]):
    if token_id == image_token_id or token_id == global_image_token_id:
        image_token_positions.append(idx)

all_img_emb = torch.cat(all_image_embeddings, dim=1)
combined_embeddings = text_embeddings.clone()
num_replacements = min(len(image_token_positions), all_img_emb.shape[1])
for i in range(num_replacements):
    pos = image_token_positions[i]
    combined_embeddings[0, pos, :] = all_img_emb[0, i, :]

# Prefill
print("Running prefill...")
seq_len = token_ids.shape[1]
attention_mask = torch.ones((1, seq_len), dtype=torch.long)
position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
prefill_outputs = prefill_decoder.forward((combined_embeddings, attention_mask, position_ids))
prefill_hidden = prefill_outputs[0]
kv_cache = prefill_outputs[1:]

# First token prediction
last_hidden = prefill_hidden[0, -1:, :]
logits = lm_head.forward((last_hidden,))[0]
next_token = logits[0, 0].argmax().item()

print(f"First generated token: {next_token}")

# Decode loop - capture all tokens
all_tokens = token_ids[0].tolist()  # Start with initial tokens
generated_tokens = [next_token]
all_tokens.append(next_token)
current_seq_len = seq_len

print("\nGenerating 10 tokens...")
for step in range(9):  # 9 more tokens (already have 1)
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

    print(f"  Step {step+1}: token={next_token}")

# Save all tokens
np.save("python_decode_all_tokens.npy", np.array(all_tokens))
np.save("python_decode_generated_tokens.npy", np.array(generated_tokens))

print(f"\nSaved tokens:")
print(f"  Total tokens (initial + generated): {len(all_tokens)}")
print(f"  Generated tokens: {len(generated_tokens)}")
print(f"  Generated: {generated_tokens}")

# Decode text
decoded = tokenizer.decode(generated_tokens, skip_special_tokens=True)
print(f"\nGenerated text: {decoded}")
