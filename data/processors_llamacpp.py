"""
llama.cpp-Compatible Data Processors for nanoVLM

Simplified version that uses single <image> token repeated,
compatible with llama.cpp's standard multimodal system.
"""

from transformers import AutoTokenizer
import torchvision.transforms as transforms

from data.custom_transforms import DynamicResize, SplitImage, GlobalAndSplitImages

TOKENIZERS_CACHE = {}

def get_tokenizer(name, extra_special_tokens=None, chat_template=None):
    if name not in TOKENIZERS_CACHE:
        tokenizer_init_kwargs = {"use_fast": True}
        if extra_special_tokens is not None:
            tokenizer_init_kwargs["extra_special_tokens"] = extra_special_tokens
        if chat_template is not None:
            tokenizer_init_kwargs["chat_template"] = chat_template
        tokenizer = AutoTokenizer.from_pretrained(name, **tokenizer_init_kwargs,)
        tokenizer.pad_token = tokenizer.eos_token
        TOKENIZERS_CACHE[name] = tokenizer
    return TOKENIZERS_CACHE[name]

def get_image_processor(max_img_size, splitted_image_size, resize_to_max_side_len=False):
    """
    Simplified image processor for llama.cpp compatibility.
    Always resizes to splitted_image_size (512x512), no grid splitting.
    """
    return transforms.Compose([
        DynamicResize(splitted_image_size, max_img_size, resize_to_max_side_len),
        transforms.ToTensor(),
        # Note: For llama.cpp compatibility, we don't use GlobalAndSplitImages
        # Just process as single image
        lambda x: [x],  # Wrap in list for compatibility with existing code
    ])

def get_image_string(tokenizer, splitted_image_counts, mp_image_token_length):
    """
    llama.cpp-compatible image string generation.
    
    Simple format: just repeat <image> token for each vision embedding.
    For nanoVLM with pixel_shuffle_factor=4: 64 tokens per image.
    
    This matches llama.cpp's LLaVA-style image token handling.
    """
    # For llama.cpp compatibility: simple repeated image tokens
    # No global_image_token, no row/col position tokens
    return tokenizer.image_token * mp_image_token_length


# Alternative version if you want to keep grid splitting:
def get_image_string_with_grid(tokenizer, splitted_image_counts, mp_image_token_length):
    """
    Alternative that supports grid images but in llama.cpp-compatible format.
    
    For grid images, concatenates tokens for each patch:
    <image>×64 <image>×64 <image>×64 ... (one group per grid cell)
    
    This should work with llama.cpp's multi-image support.
    """
    total_patches = sum(n_h * n_w for n_h, n_w in splitted_image_counts)
    
    # Each patch gets mp_image_token_length tokens
    total_tokens = total_patches * mp_image_token_length
    
    return tokenizer.image_token * total_tokens

