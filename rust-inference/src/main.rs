use anyhow::{Context, Result};
use clap::Parser;
use executorch::evalue::{EValue, IntoEValue};
use executorch::module::Module;
use executorch::tensor::TensorPtr;
use image::ImageReader;
use ndarray::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use tokenizers::Tokenizer;

#[derive(Parser, Debug)]
#[command(name = "nanovlm-executorch")]
#[command(about = "Run nanoVLM inference using ExecuTorch models")]
struct Args {
    /// Directory containing .pte model files
    #[arg(long, default_value = "executorch_models")]
    model_dir: PathBuf,

    /// Path to input image
    #[arg(long)]
    image: PathBuf,

    /// Text prompt
    #[arg(long, default_value = "Describe this image in detail.")]
    prompt: String,

    /// Maximum number of tokens to generate
    #[arg(long, default_value = "50")]
    max_new_tokens: usize,

    /// Use greedy decoding (argmax) instead of sampling
    #[arg(long)]
    greedy: bool,
}

#[derive(Debug, Deserialize, Serialize)]
struct VLMConfig {
    vit_img_size: usize,
    vit_hidden_dim: usize,
    lm_hidden_dim: usize,
    lm_vocab_size: usize,
    lm_n_blocks: usize,
    mp_image_token_length: usize,
    lm_tokenizer: String,
    vlm_extra_tokens: ExtraTokens,
    max_img_size: usize,
    resize_to_max_side_len: bool,
}

#[derive(Debug, Deserialize, Serialize)]
struct ExtraTokens {
    image_token: String,
    global_image_token: String,
}

struct ExecuTorchModels<'a> {
    vision_encoder: Module<'a>,
    modality_projector: Module<'a>,
    prefill_decoder: Module<'a>,
    decode_decoder: Module<'a>,
    token_embedding: Module<'a>,
    lm_head: Module<'a>,
    config: VLMConfig,
}

impl<'a> ExecuTorchModels<'a> {
    fn load(model_dir: &PathBuf) -> Result<Self> {
        println!("Loading ExecuTorch models from {:?}...", model_dir);

        let vision_encoder = Module::from_file_path(model_dir.join("vision_encoder.pte"));
        println!("  ✓ vision_encoder.pte loaded");

        let modality_projector = Module::from_file_path(model_dir.join("modality_projector.pte"));
        println!("  ✓ modality_projector.pte loaded");

        let prefill_decoder =
            Module::from_file_path(model_dir.join("language_decoder_prefill.pte"));
        println!("  ✓ language_decoder_prefill.pte loaded");

        let decode_decoder = Module::from_file_path(model_dir.join("language_decoder_decode.pte"));
        println!("  ✓ language_decoder_decode.pte loaded");

        let token_embedding = Module::from_file_path(model_dir.join("token_embedding.pte"));
        println!("  ✓ token_embedding.pte loaded");

        let lm_head = Module::from_file_path(model_dir.join("lm_head.pte"));
        println!("  ✓ lm_head.pte loaded");

        // Load config
        let config_path = model_dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path)
            .context(format!("Failed to read config from {:?}", config_path))?;
        let config: VLMConfig = serde_json::from_str(&config_str)
            .context("Failed to parse config.json")?;
        println!("  ✓ config.json loaded");

        Ok(Self {
            vision_encoder,
            modality_projector,
            prefill_decoder,
            decode_decoder,
            token_embedding,
            lm_head,
            config,
        })
    }
}

fn preprocess_image(image_path: &PathBuf, target_size: usize) -> Result<Array4<f32>> {
    println!("\nPreprocessing image: {:?}", image_path);

    let img = ImageReader::open(image_path)
        .context("Failed to open image")?
        .decode()
        .context("Failed to decode image")?;

    // Resize to target size (512x512 for the model)
    let resized = img.resize_exact(
        target_size as u32,
        target_size as u32,
        image::imageops::FilterType::Lanczos3,
    );

    // Convert to RGB and normalize to [0, 1] range
    let rgb = resized.to_rgb8();

    println!("  Image resized to {}x{}", target_size, target_size);

    // Convert to CHW format (channels, height, width) and normalize
    let mut arr = Array4::<f32>::zeros((1, 3, target_size, target_size));

    // Process each channel separately (R, G, B)
    for c in 0..3 {
        for y in 0..target_size {
            for x in 0..target_size {
                let pixel = rgb.get_pixel(x as u32, y as u32);
                arr[[0, c, y, x]] = pixel[c] as f32 / 255.0;
            }
        }
    }

    println!("  Image tensor shape: {:?}", arr.dim());

    Ok(arr)
}

fn tensor_to_array<D>(evalue: &EValue) -> Result<ArrayD<f32>>
where
    D: ndarray::Dimension,
{
    let tensor = evalue.as_tensor();
    let typed_tensor = tensor.into_typed::<f32>();

    // Get shape
    let shape: Vec<usize> = (0..typed_tensor.dim())
        .map(|i| typed_tensor.size(i))
        .collect();

    // Get data
    let data_ptr = typed_tensor.as_ptr();
    let num_elements: usize = shape.iter().product();
    let data = unsafe { std::slice::from_raw_parts(data_ptr, num_elements) };

    // Create ndarray
    ArrayD::from_shape_vec(IxDyn(&shape), data.to_vec())
        .map_err(|e| anyhow::anyhow!("Failed to create ndarray from tensor: {}", e))
}

fn argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(idx, _)| idx)
        .unwrap_or(0)
}

fn run_inference<'a>(
    models: &mut ExecuTorchModels<'a>,
    image_path: &PathBuf,
    prompt: &str,
    max_new_tokens: usize,
    _greedy: bool,
) -> Result<String> {
    println!("\n{}", "=".repeat(70));
    println!("Running inference");
    println!("{}", "=".repeat(70));
    println!("Prompt: {}", prompt);

    // 1. Preprocess image
    let img_size = models.config.vit_img_size;
    let image_array = preprocess_image(image_path, img_size)?;
    let image_tensor = TensorPtr::from_array(image_array).unwrap();

    // 2. Run vision encoder
    println!("\nRunning vision encoder...");
    let vision_input = [image_tensor.into_evalue()];
    let vision_outputs = models
        .vision_encoder
        .forward(&vision_input)
        .map_err(|e| anyhow::anyhow!("Vision encoder forward failed: {:?}", e))?;

    let vision_features = &vision_outputs[0];
    let vf_tensor = vision_features.as_tensor();
    println!("  Vision features shape: {} dims, size [", vf_tensor.dim());
    for i in 0..vf_tensor.dim() {
        print!("{}", vf_tensor.size(i));
        if i < vf_tensor.dim() - 1 {
            print!(", ");
        }
    }
    println!("]");

    // 3. Run modality projector
    println!("\nRunning modality projector...");
    // Convert vision features to tensor_ptr to pass as input
    let vf_array: ArrayD<f32> = tensor_to_array::<ndarray::Dim<[usize; 3]>>(vision_features)?;
    let vf_tensor_ptr = TensorPtr::from_array(vf_array).unwrap();

    let proj_input = [vf_tensor_ptr.into_evalue()];
    let proj_outputs = models
        .modality_projector
        .forward(&proj_input)
        .map_err(|e| anyhow::anyhow!("Modality projector forward failed: {:?}", e))?;

    let image_embeddings = &proj_outputs[0];
    let ie_tensor = image_embeddings.as_tensor();
    println!("  Image embeddings shape: {} dims", ie_tensor.dim());

    // 4. Tokenize prompt
    println!("\nTokenizing prompt...");
    // Download tokenizer from HuggingFace if needed
    let tokenizer_path = format!("{}/tokenizer.json", &models.config.lm_tokenizer);
    let tokenizer = if std::path::Path::new(&tokenizer_path).exists() {
        Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {}", e))?
    } else {
        // Try to load from HF cache
        anyhow::bail!("Tokenizer file not found at {}. Please download it from HuggingFace first.", tokenizer_path)
    };

    // Create prompt with image token
    let image_token = &models.config.vlm_extra_tokens.image_token;
    let image_tokens_repeated = image_token.repeat(models.config.mp_image_token_length);
    let full_prompt = format!("{}{}", image_tokens_repeated, prompt);

    let encoding = tokenizer
        .encode(full_prompt, false)
        .map_err(|e| anyhow::anyhow!("Failed to encode prompt: {}", e))?;
    let token_ids = encoding.get_ids();
    println!("  Token IDs: {} tokens", token_ids.len());

    // Get image token ID for replacement
    let _image_token_id = tokenizer
        .token_to_id(image_token)
        .ok_or_else(|| anyhow::anyhow!("Image token not found in tokenizer"))?;

    // 5. Get text embeddings
    println!("\nGetting token embeddings...");
    let token_ids_i64: Vec<i64> = token_ids.iter().map(|&id| id as i64).collect();
    let token_array = Array2::from_shape_vec((1, token_ids.len()), token_ids_i64)?;
    let token_tensor = TensorPtr::from_array(token_array).unwrap();
    let token_input = [token_tensor.into_evalue()];
    let token_outputs = models
        .token_embedding
        .forward(&token_input)
        .map_err(|e| anyhow::anyhow!("Token embedding forward failed: {:?}", e))?;

    // Convert and drop token_outputs early to avoid borrow issues
    let text_embeddings = &token_outputs[0];
    let te_array: ArrayD<f32> = tensor_to_array::<ndarray::Dim<[usize; 3]>>(text_embeddings)?;
    println!("  Text embeddings shape: {:?}", te_array.shape());
    drop(token_outputs);

    // 6. Combine embeddings (replace image tokens)
    println!("\nCombining embeddings...");
    // Note: This is simplified - in reality we need to properly replace image tokens
    // with image embeddings. For now, we'll use text embeddings directly.
    // TODO: Implement proper embedding replacement logic

    let seq_len = token_ids.len();

    // Create attention mask (all ones)
    let attention_mask = Array2::from_elem((1, seq_len), 1i64);
    let attention_mask_tensor = TensorPtr::from_array(attention_mask).unwrap();

    // Create position IDs
    let position_ids: Vec<i64> = (0..seq_len as i64).collect();
    let position_ids_array = Array2::from_shape_vec((1, seq_len), position_ids)?;
    let position_ids_tensor = TensorPtr::from_array(position_ids_array).unwrap();

    // 7. Run prefill
    println!("\nRunning prefill decoder...");

    // Use te_array we already converted
    let te_tensor_ptr = TensorPtr::from_array(te_array).unwrap();

    let prefill_inputs = [
        te_tensor_ptr.into_evalue(),
        attention_mask_tensor.into_evalue(),
        position_ids_tensor.into_evalue(),
    ];

    let prefill_outputs = models
        .prefill_decoder
        .forward(&prefill_inputs)
        .map_err(|e| anyhow::anyhow!("Prefill decoder forward failed: {:?}", e))?;

    println!("  Prefill outputs: {} values", prefill_outputs.len());

    let hidden_states = &prefill_outputs[0];

    // Extract KV cache from prefill outputs (all outputs after the first)
    let kv_cache_slice = &prefill_outputs[1..];
    println!("  KV cache: {} tensors", kv_cache_slice.len());

    // Get logits for last token
    let hidden_array: ArrayD<f32> = tensor_to_array::<ndarray::Dim<[usize; 3]>>(hidden_states)?;
    let hidden_dim = models.config.lm_hidden_dim;

    // Extract last token's hidden state
    let shape = hidden_array.shape();
    let batch_size = shape[0];
    let seq_len_out = shape[1];
    let last_hidden_slice = hidden_array
        .slice(s![0..batch_size, (seq_len_out - 1)..seq_len_out, 0..hidden_dim])
        .to_owned();
    let last_hidden_tensor = TensorPtr::from_array(last_hidden_slice).unwrap();

    // Get first token
    let lm_head_input = [last_hidden_tensor.into_evalue()];
    let lm_head_output = models.lm_head.forward(&lm_head_input)?;

    let logits_evalue = &lm_head_output[0];
    let logits_array: ArrayD<f32> = tensor_to_array::<ndarray::Dim<[usize; 3]>>(logits_evalue)?;
    let logits_slice = logits_array.as_slice().expect("logits should be contiguous");
    let mut next_token_id = argmax(logits_slice);
    let mut generated_ids = vec![next_token_id as u32];

    // Drop lm_head_output to release the borrow
    drop(lm_head_output);

    println!("\nGenerating tokens (max {}):", max_new_tokens);
    print!("  ");

    // Print first token
    if let Some(token_str) = tokenizer.id_to_token(next_token_id as u32) {
        print!("{}", token_str);
    }

    // Convert KV cache to owned arrays to avoid lifetime issues
    let mut kv_cache_arrays: Vec<ArrayD<f32>> = kv_cache_slice
        .iter()
        .map(|kv| tensor_to_array::<ndarray::Dim<[usize; 4]>>(kv))
        .collect::<Result<Vec<_>>>()?;

    // 8. Autoregressive generation
    for step in 0..max_new_tokens - 1 {
        // Get embedding for next token
        let next_token_array = Array2::from_elem((1, 1), next_token_id as i64);
        let next_token_tensor = TensorPtr::from_array(next_token_array).unwrap();
        let next_emb_input = [next_token_tensor.into_evalue()];
        let next_emb_output = models.token_embedding.forward(&next_emb_input)?;

        let next_embedding = &next_emb_output[0];
        let ne_array: ArrayD<f32> = tensor_to_array::<ndarray::Dim<[usize; 3]>>(next_embedding)?;
        drop(next_emb_output);

        // Update attention mask and position
        let current_pos = seq_len + step;
        let current_seq_len = current_pos + 1;

        let decode_mask = Array2::from_elem((1, current_seq_len), 1i64);
        let decode_mask_tensor = TensorPtr::from_array(decode_mask).unwrap();

        let decode_pos_array = Array2::from_elem((1, 1), current_pos as i64);
        let decode_pos_tensor = TensorPtr::from_array(decode_pos_array).unwrap();

        // Prepare decode inputs: [embedding, mask, position] + KV cache
        // Create all TensorPtrs at once so they live long enough
        let ne_tensor_ptr = TensorPtr::from_array(ne_array).unwrap();
        let kv_tensor_ptrs: Vec<_> = kv_cache_arrays
            .iter()
            .map(|kv_array| TensorPtr::from_array(kv_array.clone()).unwrap())
            .collect();

        let mut decode_inputs = vec![
            ne_tensor_ptr.into_evalue(),
            decode_mask_tensor.into_evalue(),
            decode_pos_tensor.into_evalue(),
        ];

        // Add KV cache evalues
        for kv_tensor_ptr in &kv_tensor_ptrs {
            decode_inputs.push(kv_tensor_ptr.into_evalue());
        }

        // Run decode
        let decode_outputs = models
            .decode_decoder
            .forward(&decode_inputs)
            .map_err(|e| anyhow::anyhow!("Decode forward failed: {:?}", e))?;

        // Update hidden states and KV cache
        let hidden_states = &decode_outputs[0];

        // Update kv_cache_arrays for next iteration
        kv_cache_arrays = decode_outputs[1..]
            .iter()
            .map(|kv| tensor_to_array::<ndarray::Dim<[usize; 4]>>(kv))
            .collect::<Result<Vec<_>>>()?;

        // Get next token
        let hidden_array: ArrayD<f32> = tensor_to_array::<ndarray::Dim<[usize; 3]>>(hidden_states)?;
        let shape = hidden_array.shape();
        let batch_size = shape[0];
        let seq_len_decode = shape[1];
        let last_hidden_slice = hidden_array
            .slice(s![0..batch_size, (seq_len_decode - 1)..seq_len_decode, 0..hidden_dim])
            .to_owned();
        let last_hidden_tensor = TensorPtr::from_array(last_hidden_slice).unwrap();

        let lm_output = models.lm_head.forward(&[last_hidden_tensor.into_evalue()])?;
        let logits_evalue = &lm_output[0];
        let logits_array: ArrayD<f32> = tensor_to_array::<ndarray::Dim<[usize; 3]>>(logits_evalue)?;
        let logits_slice = logits_array.as_slice().expect("logits should be contiguous");

        next_token_id = argmax(logits_slice);
        generated_ids.push(next_token_id as u32);

        // Print token
        if let Some(token_str) = tokenizer.id_to_token(next_token_id as u32) {
            print!("{}", token_str);
            std::io::Write::flush(&mut std::io::stdout()).ok();
        }

        // Check for EOS
        if let Some(eos_id) = tokenizer.token_to_id("[EOS]") {
            if next_token_id == eos_id as usize {
                break;
            }
        }
    }

    println!("\n");

    // Decode generated tokens
    let generated_text = tokenizer
        .decode(&generated_ids, true)
        .map_err(|e| anyhow::anyhow!("Failed to decode generated tokens: {}", e))?;

    Ok(generated_text)
}

fn main() -> Result<()> {
    let args = Args::parse();

    println!("nanoVLM ExecuTorch Inference");
    println!("{}", "=".repeat(70));

    // Load models
    let mut models = ExecuTorchModels::load(&args.model_dir)?;

    // Run inference
    let result = run_inference(
        &mut models,
        &args.image,
        &args.prompt,
        args.max_new_tokens,
        args.greedy,
    )?;

    println!("\n{}", "=".repeat(70));
    println!("Generated text:");
    println!("{}", "=".repeat(70));
    println!("{}", result);
    println!("{}", "=".repeat(70));

    Ok(())
}
