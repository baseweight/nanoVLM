"""
llama.cpp-Compatible Configuration for nanoVLM

This config simplifies the token structure to work with llama.cpp's standard
multimodal system, similar to LLaVA.

Key changes from original config.py:
1. Single <image> token instead of 66 special tokens
2. Simpler vocab size (49153 instead of 49218)
3. Disabled grid splitting for simplicity (can re-enable later)
"""

from dataclasses import dataclass, field


@dataclass
class VLMConfig:
    # Vision Transformer (SigLIP) - unchanged
    vit_hidden_dim: int = 768
    vit_inter_dim: int = 4 * vit_hidden_dim
    vit_patch_size: int = 16
    vit_img_size: int = 512
    vit_n_heads: int = 12
    vit_dropout: float = 0.0
    vit_n_blocks: int = 12
    vit_ln_eps: float = 1e-6
    vit_cls_flag: bool = False
    vit_model_type: str = 'google/siglip2-base-patch16-512'

    # Language Model (SmolLM2) - unchanged except vocab size
    lm_hidden_dim: int = 960
    lm_inter_dim: int = 2560
    lm_rms_eps: float = 1e-5
    lm_re_base: int = 100000
    lm_max_position_embeddings: int = 8192
    lm_base_vocab_size: int = 49152
    
    # CHANGED: Simplified special tokens for llama.cpp compatibility
    extra_token_amount: int = 1  # Just <image> token
    lm_vocab_size: int = lm_base_vocab_size + extra_token_amount  # 49153
    
    lm_n_heads: int = 15
    lm_n_kv_heads: int = 5
    lm_dropout: float = 0.0
    lm_n_blocks: int = 32
    lm_attn_scaling: float = 1.0
    lm_max_length: int = 8192
    lm_use_tokens: bool = False
    lm_tie_weights: bool = True
    lm_model_type: str = 'HuggingFaceTB/SmolLM2-360M-Instruct'
    lm_tokenizer: str = 'HuggingFaceTB/SmolLM2-360M-Instruct'
    lm_chat_template: str = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"

    # Modality Projector (Pixel Shuffle) - unchanged
    mp_pixel_shuffle_factor: int = 4
    mp_image_token_length: int = 64  # 1024 / (4*4) = 64 tokens after pixel shuffle

    # CHANGED: Simplified image processing (no grid splitting)
    max_img_size: int = 512  # Same as vit_img_size, no splitting
    resize_to_max_side_len: bool = True

    # CHANGED: Simple single image token
    vlm_extra_tokens: dict[str, str] = field(default_factory=lambda: {
        "image_token": "<image>",  # llama.cpp compatible
        # Removed: global_image_token, all row_X_col_Y tokens
    })
    
    vlm_load_backbone_weights: bool = True
    vlm_checkpoint_path: str = 'checkpoints'
    hf_repo_name: str = 'nanoVLM-llamacpp'


@dataclass
class TrainConfig:
    lr_mp: float = 0.00512
    lr_vision_backbone: float = 5e-5
    lr_language_backbone: float = 5e-5
    data_cutoff_idx: int = None
    val_ratio: float = 0.005
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    max_grad_norm: float = 1.0
    eval_in_epochs: bool = True
    eval_interval: int = 500
    stats_log_interval: int = 100
    max_training_steps: int = 80100
    max_images_per_example: int = 1  # CHANGED: Single image only for simplicity
    max_images_per_knapsack: int = 8  # CHANGED: Reduced
    max_sample_length: int = 8192
    compile: bool = False
    resume_from_vlm_checkpoint: bool = False
    train_dataset_path: str = '/fsx/luis_wiedmann/datasets/asterix_rated'
    train_dataset_name: tuple[str, ...] = ("all", )
    relevance_min_rating: int = 1
    image_correspondence_min_rating: int = 1
    visual_dependency_min_rating: int = 1
    formatting_min_rating: int = 1
    wandb_entity: str = "HuggingFace"
    log_wandb: bool = True
    use_lmms_eval: bool = True
    lmms_eval_tasks: str = 'mmstar,mmmu,ocrbench,textvqa,docvqa,scienceqa,mme,infovqa'
    lmms_eval_limit: float = None
    lmms_eval_batch_size: int = 64

