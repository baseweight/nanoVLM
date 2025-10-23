# Training nanoVLM for llama.cpp Compatibility

## Goal
Create a llama.cpp-compatible version of nanoVLM that:
- Uses simple `<image>` tokens (like LLaVA/SmolVLM)
- Works with llama.cpp's standard multimodal system
- Maintains small size (163M-230M params) for CPU performance

## Current Status

### ✅ What's Already Working:
- Pixel shuffle implementation in llama.cpp
- Vision encoder loading (SigLIP)
- Projector working (64 image tokens generated correctly)
- Language model fully functional

### ❌ What Needs Retraining:
- Token structure (currently uses 66 special tokens, needs just 1)
- Image string formatting (remove grid position tokens)
- Model expects specific token IDs that llama.cpp doesn't provide

---

## Required Code Changes

### 1. Simplify Config (`models/config.py`)

**Current:**
```python
vlm_extra_tokens: dict[str, str] = field(default_factory=lambda: {
    "image_token": "<|image|>",
    "global_image_token": "<|global_image|>",
    "r1c1": "<row_1_col_1>", "r1c2": "<row_1_col_2>", # ... 64 more tokens
})
extra_token_amount: int = 66
```

**Change to:**
```python
vlm_extra_tokens: dict[str, str] = field(default_factory=lambda: {
    "image_token": "<image>",  # Simple token, llama.cpp compatible
})
extra_token_amount: int = 1  # Just one image token
lm_vocab_size: int = lm_base_vocab_size + extra_token_amount  # 49152 + 1 = 49153
```

### 2. Simplify Image String (`data/processors.py`)

**Current:**
```python
def get_image_string(tokenizer, splitted_image_counts, mp_image_token_length):
    image_string = ""
    for idx, (n_h, n_w) in enumerate(splitted_image_counts):
        if len(splitted_image_counts) > 1:
            image_string += f"<image: {idx}>"
        if hasattr(tokenizer, "global_image_token"):
            image_string += tokenizer.global_image_token
            image_string += tokenizer.image_token * mp_image_token_length
            if n_h == 1 and n_w == 1:
                continue
        for i in range(n_h):
            for j in range(n_w):
                image_string += getattr(tokenizer, f'r{i+1}c{j+1}')
                image_string += tokenizer.image_token * mp_image_token_length
    return image_string
```

**Change to:**
```python
def get_image_string(tokenizer, splitted_image_counts, mp_image_token_length):
    # Simple llama.cpp-compatible format
    # Just repeat <image> token for each vision token
    # For single image: 64 tokens
    # For grid images: 64 * num_patches tokens
    total_images = sum(n_h * n_w for n_h, n_w in splitted_image_counts)
    # Add global image if we have splits
    if len(splitted_image_counts) > 0 and splitted_image_counts[0] != (1, 1):
        total_images += 1  # add 1 for global/overview image
    
    total_tokens = total_images * mp_image_token_length
    return tokenizer.image_token * total_tokens
```

**Or even simpler** (disable grid splitting entirely):
```python
def get_image_string(tokenizer, splitted_image_counts, mp_image_token_length):
    # Ultra-simple: just one image, 64 tokens
    return tokenizer.image_token * mp_image_token_length
```

### 3. Simplify Image Processing (Optional)

In `models/config.py`:
```python
max_img_size: int = 512  # Don't allow images larger than vit_img_size
resize_to_max_side_len: bool = True  # Always resize to fit
```

This prevents grid splitting entirely, making it work exactly like LLaVA.

---

## Retraining Steps

### Option A: Quick Fine-Tune (Recommended)

Start from existing nanoVLM checkpoint and fine-tune with new token structure:

```bash
# 1. Modify the config files as shown above

# 2. Load existing checkpoint but reinitialize the token embeddings
python train.py \
  --checkpoint lusxvr/nanoVLM-230M-8k \
  --reinit_embeddings \  # Reinitialize the new special tokens
  --epochs 1-2 \
  --learning_rate 1e-5 \  # Low LR for fine-tuning
  --dataset <your_dataset>
```

**Pros**: Fast (hours, not days), leverages existing vision+language knowledge  
**Cons**: Model might need to "unlearn" old token structure

### Option B: Train from Pretrained Backbones

```bash
# Start from scratch with pretrained vision + language backbones
python train.py \
  --vit_model google/siglip2-base-patch16-512 \
  --lm_model HuggingFaceTB/SmolLM2-360M-Instruct \
  --epochs 5-10 \
  --dataset <your_dataset>
```

**Pros**: Clean training, model learns correct token structure from start  
**Cons**: Takes longer, requires more compute

---

## Testing llama.cpp Compatibility

After retraining, test with:

```bash
# 1. Export to GGUF (your existing script should work)
python export_gguf.py \
  --model_path ./trained_model \
  --output_dir ./gguf_llamacpp_compat \
  --ftype f32

# 2. Test in llama.cpp
cd /home/bowserj/llama.cpp
./build/bin/llama-mtmd-cli \
  -m ./gguf_llamacpp_compat/nanovlm-f32.gguf \
  --mmproj ./gguf_llamacpp_compat/nanovlm-mmproj-f32.gguf \
  --image test.jpg \
  -p "What is this?" \
  --chat-template vicuna
```

If you see actual image descriptions (not "Champions..."), it's working!

---

## Expected Results

With simplified tokens:
- ✅ Model should work in llama.cpp immediately
- ✅ ~163M params (same size as current)
- ✅ ~64 image tokens per image (with pixel shuffle)
- ✅ Fast inference on CPU/GPU
- ⚠️ Loses grid-splitting capability (but can re-add later using llama.cpp's UHD system)

---

## Alternative: Minimal Modification Approach

If you want to keep grid splitting but make it llama.cpp-compatible:

1. Keep `<image>` token only (remove global and row/col tokens)
2. For grid images, just concatenate: `<image>×64 <image>×64 <image>×64...`
3. Train model to understand that consecutive groups of 64 tokens are separate image patches

This would work with llama.cpp's multi-image support.

---

## Recommendation

Given your CPU performance requirements:

**Best approach**: Fine-tune nanoVLM-230M with simplified tokens (Option A)
- Fastest to implement (~few hours of training)
- Keeps model small and fast
- Should maintain most of the learned vision-language knowledge

**Alternative**: If you can't retrain, consider using nanoVLM language-model-only for now and adding vision later when you can retrain.

---

Would you like me to create the modified config files ready for retraining?

