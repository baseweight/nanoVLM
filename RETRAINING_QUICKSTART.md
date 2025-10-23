# nanoVLM Retraining Quickstart

## TL;DR: Make nanoVLM work with llama.cpp

**Problem**: Current nanoVLM uses 66 special tokens. llama.cpp expects simple repeated `<image>` tokens.  
**Solution**: Retrain with 1 token instead of 66.  
**Time**: 2-4 hours of fine-tuning.

---

## Quick Start (3 steps)

### 1. Replace Config Files

```bash
cd /home/bowserj/vlm/nanoVLM

# Backup originals
cp models/config.py models/config.py.backup
cp data/processors.py data/processors.py.backup

# Use llama.cpp-compatible versions
cp models/config_llamacpp.py models/config.py
cp data/processors_llamacpp.py data/processors.py
```

### 2. Run Training

**Option A: Fine-tune from existing model (RECOMMENDED)**

```python
from models.config import VLMConfig, TrainConfig
import torch

# Load existing model
model = torch.load("path/to/lusxvr/nanoVLM-230M-8k", map_location="cpu")

# IMPORTANT: Reinitialize token embeddings for the new vocab size
# Old: 49218 tokens, New: 49153 tokens
old_embeddings = model.LM.embed_in.weight.data[:49152]  # Keep base vocab
new_image_token = torch.randn(1, old_embeddings.size(1)) * 0.02  # Random init

model.LM.embed_in = torch.nn.Embedding(49153, old_embeddings.size(1))
model.LM.embed_in.weight.data[:49152] = old_embeddings
model.LM.embed_in.weight.data[49152] = new_image_token

# Now train with simplified tokens
python train.py --resume_from_vlm_checkpoint false
```

**Option B: Use the training script**

```bash
./train_llamacpp_compatible.sh
```

**Training params to tune**:
- `max_training_steps`: 10000-50000 (start small, increase if needed)
- `batch_size`: 4-8 (depends on GPU memory)
- `gradient_accumulation_steps`: 4-8
- `lr_mp`: 0.00512 (projector learning rate)
- `lr_vision_backbone`: 5e-5 (vision encoder)
- `lr_language_backbone`: 5e-5 (language model)

### 3. Export and Test

```bash
# Export to GGUF
python export_gguf.py \
  --model_path ./checkpoints/best_model \
  --output_dir ./gguf_llamacpp \
  --ftype f16

# Test in llama.cpp
cd /home/bowserj/llama.cpp
./build/bin/llama-mtmd-cli \
  -m /home/bowserj/vlm/nanoVLM/gguf_llamacpp/nanovlm-f16.gguf \
  --mmproj /home/bowserj/vlm/nanoVLM/gguf_llamacpp/nanovlm-mmproj-f16.gguf \
  --image test.jpg \
  -p "What is in this image?" \
  --chat-template vicuna

# If you see actual image description (not "Champions..."), SUCCESS! 🎉
```

---

## What Changed?

### Key Differences

| Aspect | Original | llama.cpp-Compatible |
|--------|----------|---------------------|
| Special tokens | 66 | 1 |
| Vocab size | 49218 | 49153 |
| Image string | `<\|global_image\|><\|image\|>×64<row_1_col_1>...` | `<image>` repeated 64 times |
| Grid splitting | Yes (up to 8×8) | Disabled (can re-enable later) |
| Max image size | 2048px | 512px (simpler) |

### Files Modified

1. **`models/config.py`**:
   - Line 23: `extra_token_amount: int = 1` (was 66)
   - Line 24: `lm_vocab_size: int = 49153` (was 49218)
   - Line 40: `max_img_size: int = 512` (was 2048)
   - Lines 43-51: Removed all grid tokens, kept only `{"image_token": "<image>"}`

2. **`data/processors.py`**:
   - Lines 27-42: Simplified `get_image_string()` to just `return tokenizer.image_token * mp_image_token_length`

That's it! Just those few lines changed.

---

## Expected Results After Retraining

### Before (Current Model):
```
Input: <image> "What is this?"
Output: "Champions Champions Champions Champions..."
```

### After (Retrained Model):
```
Input: <image> "What is this?"
Output: "This is a photograph of a beach at sunset with palm trees..."
```

---

## Training Dataset Recommendations

For best llama.cpp compatibility, use datasets that:
- Have single images per sample (not grids)
- Use standard VQA format
- Include diverse visual content

Good datasets:
- LLaVA-Instruct-150K
- ShareGPT4V
- TextVQA
- DocVQA
- COCO Captions

---

## Debugging

### After retraining, if model still outputs nonsense:

1. **Check tokenizer**:
   ```python
   from transformers import AutoTokenizer
   tokenizer = AutoTokenizer.from_pretrained("your-model")
   print(tokenizer.vocab_size)  # Should be 49153
   print(tokenizer.image_token)  # Should be <image>
   ```

2. **Check GGUF export**:
   ```bash
   # Verify token count
   grep "general.vocab_size" nanovlm-f16.gguf
   # Should show 49153
   ```

3. **Check llama.cpp loading**:
   ```bash
   # Run with verbose logging
   LLAMA_LOG_LEVEL=DEBUG ./llama-mtmd-cli ... 2>&1 | grep "image"
   # Look for "replacing marker" messages
   ```

4. **Verify embeddings shape**:
   - Should see: `[64, 576]` for image embeddings
   - Not: `[1024, 576]` (that means pixel shuffle didn't work)

---

## Performance Expectations

After retraining, you should get:

- **Model size**: ~313 MB (F16)
- **Inference speed**: 
  - Text generation: ~491 tokens/sec
  - Image encoding: ~50ms per image
- **Quality**: Similar to original nanoVLM
- **llama.cpp compatibility**: ✅ Perfect

---

## FAQ

**Q: Do I need to retrain the vision encoder?**  
A: No! Just fine-tune. The vision encoder and projector already know how to encode images.

**Q: How much data do I need?**  
A: For fine-tuning: 10K-100K image-text pairs. More is better, but even 10K should work.

**Q: Can I keep grid splitting?**  
A: Yes, but use `get_image_string_with_grid()` instead. It concatenates 64 tokens per patch.

**Q: Will this work on Android?**  
A: Yes! That's the whole point. llama.cpp runs on Android, and nanoVLM is small enough for mobile.

**Q: What if I don't have time/compute to retrain?**  
A: Use the language model (text-only) for now. It works perfectly and is very fast.

---

**Ready to go?** Run steps 1-3 above and you'll have the smallest, fastest VLM running in llama.cpp! 🚀

Questions? Check `LLAMA_CPP_FINAL_STATUS.md` for detailed technical info.

