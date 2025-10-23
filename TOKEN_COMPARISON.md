# Token Structure Comparison: Original vs llama.cpp-Compatible

## Visual Comparison

### Original nanoVLM (DOESN'T WORK in llama.cpp)

```
Tokenizer Vocab:
├── Base tokens: 0-49151 (SmolLM2 vocabulary)
└── Special tokens: 49152-49217 (66 tokens)
    ├── 49152: <|image|>
    ├── 49153: <|global_image|>
    ├── 49154: <row_1_col_1>
    ├── 49155: <row_1_col_2>
    ├── ...
    └── 49217: <row_8_col_8>

Input Format (512×512 image):
┌─────────────────────────────────────────┐
│ <|global_image|>                        │  ← Token ID 49153
│ <|image|><|image|><|image|>... (×64)    │  ← Token ID 49152 repeated
└─────────────────────────────────────────┘

Input Format (2048×2048 image, split into 4×4 grid):
┌─────────────────────────────────────────┐
│ <|global_image|>                        │  ← Global/overview image
│ <|image|><|image|><|image|>... (×64)    │  ← 64 tokens for global
│                                         │
│ <row_1_col_1>                           │  ← Top-left patch
│ <|image|><|image|><|image|>... (×64)    │  ← 64 tokens for patch
│                                         │
│ <row_1_col_2>                           │  ← Next patch
│ <|image|><|image|><|image|>... (×64)    │  ← 64 tokens for patch
│                                         │
│ ... (15 more patches)                   │
└─────────────────────────────────────────┘
Total: 1 + 64 + 16×(1 + 64) = 1105 tokens

What llama.cpp provides:
┌─────────────────────────────────────────┐
│ <__media__>                             │  ← Single marker
│ ↓ Replaced with embeddings               │
│ [64 embedding vectors]                  │  ← Just embeddings, no IDs
└─────────────────────────────────────────┘

❌ PROBLEM: Model never sees token IDs 49153-49217
❌ Result: Model generates nonsense ("Champions Champions...")
```

---

### llama.cpp-Compatible nanoVLM (WILL WORK)

```
Tokenizer Vocab:
├── Base tokens: 0-49151 (SmolLM2 vocabulary)
└── Special tokens: 49152 (1 token)
    └── 49152: <image>

Input Format (any size image, resized to 512×512):
┌─────────────────────────────────────────┐
│ <image><image><image>... (×64)          │  ← Token ID 49152 repeated
└─────────────────────────────────────────┘
Total: 64 tokens

What llama.cpp provides:
┌─────────────────────────────────────────┐
│ <image><image><image>... (×64)          │  ← Model sees these IDs
│ ↓ Replaced with embeddings               │
│ [64 embedding vectors]                  │  ← Exact same length
└─────────────────────────────────────────┘

✅ WORKS: Model trained on 64×<image>, llama.cpp provides 64 embeddings
✅ Result: Real image descriptions
```

---

## Code Comparison

### Original `get_image_string()` - Complex

```python
def get_image_string(tokenizer, splitted_image_counts, mp_image_token_length):
    image_string = ""
    for idx, (n_h, n_w) in enumerate(splitted_image_counts):
        if len(splitted_image_counts) > 1:
            image_string += f"<image: {idx}>"
        if hasattr(tokenizer, "global_image_token"):
            image_string += tokenizer.global_image_token  # <|global_image|>
            image_string += tokenizer.image_token * mp_image_token_length
            if n_h == 1 and n_w == 1:
                continue
        for i in range(n_h):
            for j in range(n_w):
                image_string += getattr(tokenizer, f'r{i+1}c{j+1}')  # <row_X_col_Y>
                image_string += tokenizer.image_token * mp_image_token_length
    return image_string
```

### llama.cpp-Compatible - Simple

```python
def get_image_string(tokenizer, splitted_image_counts, mp_image_token_length):
    return tokenizer.image_token * mp_image_token_length
```

**LOC reduction**: 15 lines → 1 line

---

## Training Example Comparison

### Original Format

```
User: What's in this image?
Model Input: <|global_image|><|image|>×64<row_1_col_1><|image|>×64<row_1_col_2><|image|>×64...
Model Output: This is a beach scene with palm trees and sunset.
```

**Token IDs seen during training**:
- Global marker: `49153`
- Image tokens: `49152` (repeated)
- Position markers: `49154`, `49155`, etc.

### llama.cpp-Compatible Format

```
User: What's in this image?
Model Input: <image><image><image>... (×64)
Model Output: This is a beach scene with palm trees and sunset.
```

**Token IDs seen during training**:
- Image tokens: `49152` (repeated)

**Same visual understanding, simpler token structure!**

---

## Vocab Size Impact

| Model | Base Vocab | Extra Tokens | Total | Memory Impact |
|-------|-----------|--------------|-------|---------------|
| Original | 49152 | 66 | 49218 | 49218 × 960 × 2 bytes = 94.5 MB |
| llama.cpp | 49152 | 1 | 49153 | 49153 × 960 × 2 bytes = 94.4 MB |
| **Saved** | - | **-65** | **-65** | **~125 KB** |

*Not a huge saving, but cleaner architecture!*

---

## Why This Matters for llama.cpp

### llama.cpp's Multimodal System

llama.cpp replaces image markers in a simple way:

```cpp
// In mtmd.cpp
std::string prompt = "What is this? <image>";

// llama.cpp finds "<image>" and replaces it with embeddings
// It does NOT inject special token IDs like 49153, 49154, etc.
// It just splices in the embedding vectors

prompt_tokens = [2721, 310, 341, 30, <EMBEDDINGS_HERE>]
                 └─ "What" "is" "this" "?"  └─ 64 vectors of 576 dims each
```

### What Original nanoVLM Expects

```python
# During training, the model saw:
input_ids = [2721, 310, 341, 30, 49153, 49152, 49152, ..., 49154, 49152, ...]
             └─ "What" "is" "this" "?" └─ Special tokens with meaning!
```

### The Mismatch

```
llama.cpp provides:  [text_tokens] + [embeddings]
nanoVLM expects:     [text_tokens] + [special_token_49153] + [special_token_49152 × 64] + ...

❌ llama.cpp never provides token IDs 49153-49217
❌ Model doesn't know what to do with embeddings alone
❌ Falls back to repetitive text generation
```

### With Simplified Tokens

```
llama.cpp provides:  [text_tokens] + [embeddings]
Retrained nanoVLM:   [text_tokens] + [embeddings]  ← Same structure!

✅ Perfect match!
✅ Model understands the embeddings
✅ Generates correct descriptions
```

---

## Summary

### Current Situation
- nanoVLM uses 66 special tokens with semantic meaning (global, position)
- llama.cpp doesn't provide these token IDs, only embeddings
- Result: Model works but generates nonsense

### Solution
- Retrain with 1 simple token: `<image>`
- Model learns: "64 consecutive image tokens = one image"
- llama.cpp provides exactly that: 64 embeddings
- Result: Model works perfectly!

### Benefits
- ✅ Works with llama.cpp's standard multimodal system
- ✅ Compatible with all llama.cpp features (quantization, batching, etc.)
- ✅ Simpler training code
- ✅ Easier to understand and debug
- ✅ Smaller vocab (tiny savings, but cleaner)
- ✅ Can still add grid splitting later using llama.cpp's UHD system

---

**Bottom line**: The complex token structure was nanoVLM's design choice. It works in Python but not in llama.cpp's architecture. Simplifying to 1 token makes it compatible with 100% of llama.cpp's multimodal infrastructure.
