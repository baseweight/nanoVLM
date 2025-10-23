# Guide: Implementing Stateful KV Cache for ExecuTorch

**Date:** October 14, 2025

## Summary

YES! You can absolutely keep your HF tokenizers and Rust preprocessing while using ExecuTorch's stateful KV cache. The tokenizer and preprocessing are completely independent from how the model manages its internal state.

## Key Discovery: `register_buffer()`

Looking at `/home/bowserj/executorch/examples/models/llama/attention.py:79-84`:

```python
class KVCache(nn.Module):
    def __init__(self, max_batch_size, max_context_length, n_heads, head_dim, ...):
        super().__init__()
        cache_shape = (max_batch_size, n_heads, max_context_length, head_dim)

        # THIS IS THE KEY: register_buffer makes it persistent state
        self.register_buffer(
            "k_cache", torch.zeros(cache_shape, dtype=dtype, device="cpu")
        )
        self.register_buffer(
            "v_cache", torch.zeros(cache_shape, dtype=dtype, device="cpu")
        )
```

**What `register_buffer()` does:**
- Makes the tensor part of the module's state (persists across forward() calls)
- NOT a trainable parameter (won't appear in `model.parameters()`)
- Gets saved/loaded with the model
- **Perfect for KV cache!**

## How Official Implementation Works

### 1. KV Cache as Internal State (attention.py:86-116)

```python
def update(self, input_pos: torch.Tensor, k_val: torch.Tensor, v_val: torch.Tensor):
    # Update cache IN PLACE - no inputs/outputs!
    if self.enable_dynamic_shape:
        start_pos = input_pos[0].item()
        seq_length = k_val.size(2)

        # Use .narrow() and .copy_() to update in place
        narrowed_k = self.k_cache.narrow(2, start_pos, seq_length)
        narrowed_v = self.v_cache.narrow(2, start_pos, seq_length)
        narrowed_k.copy_(k_val)
        narrowed_v.copy_(v_val)

        return self.k_cache, self.v_cache
    else:
        # Simple indexing update
        self.k_cache[:, :, input_pos] = k_val
        self.v_cache[:, :, input_pos] = v_val
        return self.k_cache, self.v_cache
```

### 2. Forward Signature (attention.py:424-442)

```python
def forward(self, x, freqs_cos, freqs_sin, **kwargs):
    input_pos = kwargs.get("input_pos")  # Just the position index!

    # Compute Q, K, V from input
    q, k, v = self.wq(x), self.wk(x), self.wv(x)

    # Update internal KV cache buffers
    k, v = self.kv_cache.update(input_pos, k, v)

    # Do attention using full cache
    output = self.SDPA(input_pos, q, k, v, bsz, seqlen, attn_mask)
    return self.wo(output), None
```

**Notice:**
- Inputs: `(hidden_states, position_ids)` only!
- Outputs: `(hidden_states,)` only!
- KV cache never crosses the model boundary

## What Needs to Change in Your Code

### Current Export (Wrong)

```python
# Your current export_executorch.py
class LanguageDecoderWrapper:
    def forward(self, hidden_states, attention_mask, position_ids, *kv_cache):
        # Manually pass in 60 KV tensors!
        # Returns 61 tensors (hidden + 60 KV)
```

### New Export (Correct)

```python
class LanguageDecoderWithKVCache(nn.Module):
    def __init__(self, decoder, max_seq_len, n_blocks, hidden_dim):
        super().__init__()
        self.decoder = decoder
        self.n_blocks = n_blocks

        # Register KV cache as buffers!
        for i in range(n_blocks):
            self.register_buffer(
                f"k_cache_{i}",
                torch.zeros((1, n_kv_heads, max_seq_len, head_dim), dtype=torch.float32)
            )
            self.register_buffer(
                f"v_cache_{i}",
                torch.zeros((1, n_kv_heads, max_seq_len, head_dim), dtype=torch.float32)
            )

    def forward(self, hidden_states, position_ids):
        # Only 2 inputs!
        pos = position_ids[0, 0].item()

        # Update KV cache in place as we go through layers
        outputs = self.decoder(
            hidden_states=hidden_states,
            position_ids=position_ids,
            # Access internal buffers, update in place
        )

        # Only 1 output!
        return outputs[0]
```

## Step-by-Step Implementation Plan

### Step 1: Modify Your Decoder Model

Create a wrapper that:
1. Uses `register_buffer()` for KV cache
2. Accepts only `(hidden_states, position_ids)` as inputs
3. Returns only `hidden_states` as output
4. Updates KV cache buffers in place during forward()

### Step 2: Export the Stateful Model

```python
# In export_executorch.py
decoder_with_cache = LanguageDecoderWithKVCache(
    decoder=model.language_model.model.layers,
    max_seq_len=config.lm_max_position_embeddings,
    n_blocks=config.lm_n_blocks,
)

# Export as normal - torch.export will handle the buffers
exported = torch.export.export(
    decoder_with_cache,
    args=(example_hidden, example_position_ids),
)
```

### Step 3: Update C++ Inference

```cpp
// BEFORE (wrong): 63 inputs, 61 outputs
std::vector<EValue> decode_inputs = {token_emb, attention_mask, position_ids};
for (auto& kv : kv_cache) {
    decode_inputs.push_back(kv);  // Don't do this!
}

// AFTER (correct): 2 inputs, 1 output
std::vector<EValue> decode_inputs = {token_emb, position_ids};
auto decode_result = decode_decoder_->forward(decode_inputs);
auto& logits = decode_result.get()[0];  // Only logits!
```

### Step 4: Keep Everything Else

**What DOESN'T change:**
- ✅ HF tokenizers (use whatever you want!)
- ✅ Rust preprocessing (completely independent)
- ✅ Vision encoder export
- ✅ Modality projector export
- ✅ Token embedding export
- ✅ LM head export
- ✅ Image token replacement logic
- ✅ Your entire preprocessing pipeline

**Only changes:**
- ❌ Decoder model wrapper to use `register_buffer()`
- ❌ C++ decode loop to pass 2 inputs instead of 63

## Benefits

1. **Simpler C++ code**: From 150 lines to ~20 lines
2. **No reference invalidation**: Module owns the buffers
3. **Matches official pattern**: Same as ExecuTorch's LLaMA
4. **Better performance**: Less data copying
5. **Easier to debug**: Standard PyTorch pattern

## Example: Minimal Decoder Wrapper

```python
class StatefulDecoder(nn.Module):
    def __init__(self, base_decoder, config):
        super().__init__()
        self.decoder = base_decoder
        self.n_blocks = config.lm_n_blocks
        self.n_kv_heads = config.lm_n_kv_heads
        self.head_dim = config.lm_head_dim
        self.max_seq_len = config.lm_max_position_embeddings

        # Register KV cache buffers
        for i in range(self.n_blocks):
            k_shape = (1, self.n_kv_heads, self.max_seq_len, self.head_dim)
            v_shape = (1, self.n_kv_heads, self.max_seq_len, self.head_dim)

            self.register_buffer(f"k_cache_{i}", torch.zeros(k_shape))
            self.register_buffer(f"v_cache_{i}", torch.zeros(v_shape))

    def forward(self, hidden_states, position_ids):
        # Get position
        pos = position_ids[0, 0].item() if position_ids.dim() > 1 else position_ids.item()

        # Build KV cache list from buffers
        kv_cache = []
        for i in range(self.n_blocks):
            k_cache = getattr(self, f"k_cache_{i}")
            v_cache = getattr(self, f"v_cache_{i}")
            kv_cache.append({'key': k_cache, 'value': v_cache})

        # Run decoder with internal cache
        outputs = self.decoder(
            hidden_states=hidden_states,
            position_ids=position_ids,
            past_key_values=kv_cache,
            use_cache=True,
        )

        # Update buffers in place (if decoder returns new KV)
        if outputs.past_key_values:
            for i, (k_new, v_new) in enumerate(outputs.past_key_values):
                k_buf = getattr(self, f"k_cache_{i}")
                v_buf = getattr(self, f"v_cache_{i}")
                # Update at position 'pos'
                k_buf[:, :, pos:pos+1, :] = k_new
                v_buf[:, :, pos:pos+1, :] = v_new

        return outputs.last_hidden_state
```

## Next Steps

1. Create `StatefulDecoder` wrapper class
2. Test export with simple example
3. Verify C++ can load and run it
4. Update main.cpp decode loop
5. Test end-to-end inference

Your tokenizer and preprocessing stay exactly the same! This only affects the decoder model's internal state management.
