#include <iostream>
#include <memory>
#include <vector>
#include <string>
#include <fstream>
#include <cstring>
#include <algorithm>
#include <cmath>

#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>

#include "nanovlm_preprocessor.h"
#include "config_loader.h"

using namespace torch::executor;
using executorch::extension::from_blob;
using executorch::runtime::EValue;

class NanoVLMInference {
private:
    std::unique_ptr<Module> vision_encoder_;
    std::unique_ptr<Module> modality_projector_;
    std::unique_ptr<Module> prefill_decoder_;
    std::unique_ptr<Module> decode_decoder_;
    std::unique_ptr<Module> token_embedding_;
    std::unique_ptr<Module> lm_head_;

    TokenizerHandle* tokenizer_;
    NanoVLMConfig config_;

public:
    NanoVLMInference(const std::string& model_dir,
                     const std::string& tokenizer_path,
                     const NanoVLMConfig& config)
        : config_(config) {

        std::cout << "Loading ExecuTorch models from " << model_dir << "..." << std::endl;

        // Load modules
        vision_encoder_ = std::make_unique<Module>(model_dir + "/vision_encoder.pte");
        std::cout << "  ✓ vision_encoder.pte loaded" << std::endl;

        modality_projector_ = std::make_unique<Module>(model_dir + "/modality_projector.pte");
        std::cout << "  ✓ modality_projector.pte loaded" << std::endl;

        prefill_decoder_ = std::make_unique<Module>(model_dir + "/language_decoder_prefill.pte");
        std::cout << "  ✓ language_decoder_prefill.pte loaded" << std::endl;

        decode_decoder_ = std::make_unique<Module>(model_dir + "/language_decoder_decode.pte");
        std::cout << "  ✓ language_decoder_decode.pte loaded" << std::endl;

        token_embedding_ = std::make_unique<Module>(model_dir + "/token_embedding.pte");
        std::cout << "  ✓ token_embedding.pte loaded" << std::endl;

        lm_head_ = std::make_unique<Module>(model_dir + "/lm_head.pte");
        std::cout << "  ✓ lm_head.pte loaded" << std::endl;

        // Load tokenizer
        tokenizer_ = nanovlm_load_tokenizer(tokenizer_path.c_str(), config_.image_token.c_str());
        if (!tokenizer_) {
            throw std::runtime_error("Failed to load tokenizer");
        }
        std::cout << "  ✓ Tokenizer loaded" << std::endl;
    }

    ~NanoVLMInference() {
        if (tokenizer_) {
            nanovlm_free_tokenizer(tokenizer_);
        }
    }

    // Greedy sampling - just take argmax
    int64_t sample_token(const std::vector<float>& logits) {
        auto max_it = std::max_element(logits.begin(), logits.end());
        return std::distance(logits.begin(), max_it);
    }

    // Extract a single element from a tensor (for extracting hidden state of last token)
    std::vector<float> extract_token_hidden_state(const EValue& hidden_states_eval, size_t token_index) {
        // hidden_states shape: [batch_size, seq_len, hidden_dim]
        const auto& tensor = hidden_states_eval.toTensor();
        const float* data_ptr = tensor.const_data_ptr<float>();

        auto sizes = tensor.sizes();
        size_t batch_size = sizes[0];
        size_t seq_len = sizes[1];
        size_t hidden_dim = sizes[2];

        // Extract the specific token's hidden state
        std::vector<float> hidden_state(hidden_dim);
        size_t offset = token_index * hidden_dim;
        std::memcpy(hidden_state.data(), data_ptr + offset, hidden_dim * sizeof(float));

        return hidden_state;
    }

    // Run LM head and return logits
    std::vector<float> get_logits(const std::vector<float>& hidden_state) {
        // Reshape hidden state to [1, 1, hidden_dim]
        std::vector<float> hidden_copy = hidden_state;
        std::vector<int32_t> hidden_shape = {1, 1, (int32_t)config_.lm_hidden_dim};
        auto hidden_tensor = from_blob(hidden_copy.data(), hidden_shape, ScalarType::Float);

        // Run LM head
        std::vector<EValue> lm_inputs = {hidden_tensor};
        auto lm_result = lm_head_->forward(lm_inputs);
        if (!lm_result.ok()) {
            throw std::runtime_error("LM head forward failed");
        }

        // Extract logits [1, 1, vocab_size]
        const auto& logits_tensor = lm_result.get()[0].toTensor();
        const float* logits_ptr = logits_tensor.const_data_ptr<float>();

        std::vector<float> logits(config_.lm_vocab_size);
        std::memcpy(logits.data(), logits_ptr, config_.lm_vocab_size * sizeof(float));

        return logits;
    }

    // Helper function to generate image string with grid tokens (like Python's get_image_string)
    std::string get_image_string(size_t grid_h, size_t grid_w) {
        std::string image_string;

        // If grid is larger than 1x1, add global image token first
        if (grid_h > 1 || grid_w > 1) {
            image_string += config_.global_image_token;
            for (size_t i = 0; i < config_.mp_image_token_length; i++) {
                image_string += config_.image_token;
            }
        }

        // Add grid position tokens for each patch
        for (size_t row = 0; row < grid_h; row++) {
            for (size_t col = 0; col < grid_w; col++) {
                // Format: <row_X_col_Y> where X and Y are 1-indexed
                image_string += "<row_" + std::to_string(row + 1) + "_col_" + std::to_string(col + 1) + ">";
                for (size_t i = 0; i < config_.mp_image_token_length; i++) {
                    image_string += config_.image_token;
                }
            }
        }

        return image_string;
    }

    std::string run_inference(const std::string& image_path,
                            const std::string& prompt,
                            size_t max_new_tokens) {
        std::cout << "\n" << std::string(70, '=') << std::endl;
        std::cout << "Running inference" << std::endl;
        std::cout << std::string(70, '=') << std::endl;
        std::cout << "Prompt: " << prompt << std::endl;

        // 1. Preprocess image with splitting
        std::cout << "\n[1/11] Preprocessing image with splitting: " << image_path << std::endl;
        MultiImageData multi_image_data = nanovlm_preprocess_image_with_splitting(
            image_path.c_str(),
            config_.max_img_size,
            config_.splitted_image_size,
            config_.resize_to_max_side_len ? 1 : 0
        );
        if (!multi_image_data.images) {
            throw std::runtime_error("Failed to preprocess image");
        }
        std::cout << "  Number of images: " << multi_image_data.num_images << std::endl;
        std::cout << "  Grid: " << multi_image_data.grid_h << " x " << multi_image_data.grid_w << std::endl;

        // 2. Run vision encoder on all images and collect embeddings
        std::cout << "\n[2/11] Running vision encoder on all images..." << std::endl;
        std::vector<std::vector<float>> all_image_embeddings;

        for (size_t img_idx = 0; img_idx < multi_image_data.num_images; img_idx++) {
            ImageData& img_data = multi_image_data.images[img_idx];

            // Create tensor from image data
            std::vector<int32_t> image_shape = {1, (int32_t)img_data.channels,
                                                (int32_t)img_data.height, (int32_t)img_data.width};
            auto image_tensor = from_blob(img_data.data, image_shape, ScalarType::Float);

            // Run vision encoder
            std::vector<EValue> vision_inputs = {image_tensor};
            auto vision_result = vision_encoder_->forward(vision_inputs);
            if (!vision_result.ok()) {
                nanovlm_free_multi_image_data(multi_image_data);
                throw std::runtime_error("Vision encoder forward failed");
            }
            auto& vision_features = vision_result.get()[0];

            // Run modality projector
            std::vector<EValue> proj_inputs = {vision_features};
            auto proj_result = modality_projector_->forward(proj_inputs);
            if (!proj_result.ok()) {
                nanovlm_free_multi_image_data(multi_image_data);
                throw std::runtime_error("Modality projector forward failed");
            }

            const auto& img_emb_eval = proj_result.get()[0];
            const auto& img_emb_tensor = img_emb_eval.toTensor();

            // Extract embeddings to vector
            size_t emb_size = config_.mp_image_token_length * config_.lm_hidden_dim;
            std::vector<float> embeddings(emb_size);
            const float* emb_ptr = img_emb_tensor.const_data_ptr<float>();
            std::memcpy(embeddings.data(), emb_ptr, emb_size * sizeof(float));
            all_image_embeddings.push_back(embeddings);
        }
        std::cout << "  ✓ Processed " << multi_image_data.num_images << " images" << std::endl;

        // 3. Concatenate all image embeddings
        std::cout << "\n[3/11] Concatenating image embeddings..." << std::endl;
        size_t total_image_tokens = multi_image_data.num_images * config_.mp_image_token_length;
        std::vector<float> combined_image_embeddings(total_image_tokens * config_.lm_hidden_dim);

        for (size_t i = 0; i < all_image_embeddings.size(); i++) {
            size_t offset = i * config_.mp_image_token_length * config_.lm_hidden_dim;
            std::memcpy(combined_image_embeddings.data() + offset,
                       all_image_embeddings[i].data(),
                       all_image_embeddings[i].size() * sizeof(float));
        }
        std::cout << "  ✓ Combined embeddings shape: [" << multi_image_data.num_images << ", "
                  << config_.mp_image_token_length << ", " << config_.lm_hidden_dim << "]" << std::endl;
        std::cout << "  Total image tokens: " << total_image_tokens << std::endl;

        // 4. Format prompt with chat template and tokenize
        std::cout << "\n[4/11] Formatting and tokenizing prompt..." << std::endl;

        // Generate image string with grid tokens (like Python's get_image_string)
        std::string image_string = get_image_string(multi_image_data.grid_h, multi_image_data.grid_w);
        std::cout << "  Image string length: " << image_string.length() << " chars" << std::endl;

        // Build formatted prompt with chat template:
        // <|im_start|>user\n<image_string><prompt><|im_end|>\n<|im_start|>assistant\n
        std::string formatted_prompt = "<|im_start|>user\n";
        formatted_prompt += image_string;
        formatted_prompt += prompt;
        formatted_prompt += "<|im_end|>\n<|im_start|>assistant\n";

        std::cout << "  Formatted prompt (first 200 chars): "
                  << formatted_prompt.substr(0, 200) << "..." << std::endl;

        // Tokenize the formatted prompt (grid tokens + image tokens already in the text)
        TokenizationResult tok_result = nanovlm_tokenize(tokenizer_, formatted_prompt.c_str(), 0);
        if (!tok_result.token_ids) {
            nanovlm_free_multi_image_data(multi_image_data);
            throw std::runtime_error("Tokenization failed");
        }
        std::cout << "  Total tokens: " << tok_result.num_tokens << std::endl;
        std::cout << "  Image token positions: " << tok_result.num_image_tokens << std::endl;
        std::cout << "  Expected image tokens: " << total_image_tokens << std::endl;

        // Debug: print first 20 token IDs
        std::cout << "  First 20 token IDs: ";
        for (size_t i = 0; i < std::min((size_t)20, tok_result.num_tokens); i++) {
            std::cout << tok_result.token_ids[i] << " ";
        }
        std::cout << std::endl;

        // 5. Get token embeddings
        std::cout << "\n[5/11] Getting token embeddings..." << std::endl;
        std::vector<int32_t> token_shape = {1, (int32_t)tok_result.num_tokens};
        auto token_tensor = from_blob(tok_result.token_ids, token_shape, ScalarType::Long);

        std::vector<EValue> token_inputs = {token_tensor};
        auto token_emb_result = token_embedding_->forward(token_inputs);
        if (!token_emb_result.ok()) {
            nanovlm_free_tokenization_result(tok_result);
            nanovlm_free_multi_image_data(multi_image_data);
            throw std::runtime_error("Token embedding forward failed");
        }
        const auto& text_embeddings_eval = token_emb_result.get()[0];
        const auto& text_emb_tensor = text_embeddings_eval.toTensor();
        std::cout << "  ✓ Text embeddings generated" << std::endl;

        // 6. Combine embeddings (replace image tokens with image embeddings)
        std::cout << "\n[6/11] Combining embeddings (replacing image tokens)..." << std::endl;

        // Copy text embeddings and replace image token positions with image embeddings
        size_t total_tokens = tok_result.num_tokens;
        size_t hidden_dim = config_.lm_hidden_dim;

        std::cout << "  Combined image embeddings size: " << combined_image_embeddings.size()
                  << " (expected: " << total_image_tokens * hidden_dim << ")" << std::endl;

        std::vector<float> combined_embeddings(total_tokens * hidden_dim);
        const float* text_emb_ptr = text_emb_tensor.const_data_ptr<float>();

        // Copy all text embeddings first
        std::memcpy(combined_embeddings.data(), text_emb_ptr, total_tokens * hidden_dim * sizeof(float));

        // Debug: check a few values before replacement
        if (tok_result.num_image_tokens > 0) {
            std::cout << "  Before replacement - position " << tok_result.image_token_positions[0]
                      << " first 5 values: ";
            size_t first_img_pos = tok_result.image_token_positions[0];
            for (int j = 0; j < 5; j++) {
                std::cout << combined_embeddings[first_img_pos * hidden_dim + j] << " ";
            }
            std::cout << std::endl;
        }

        // Replace image token positions with image embeddings
        for (size_t i = 0; i < tok_result.num_image_tokens; i++) {
            size_t pos = tok_result.image_token_positions[i];
            size_t src_offset = i * hidden_dim;
            size_t dst_offset = pos * hidden_dim;
            std::memcpy(combined_embeddings.data() + dst_offset,
                       combined_image_embeddings.data() + src_offset,
                       hidden_dim * sizeof(float));
        }

        // Debug: check the same position after replacement
        if (tok_result.num_image_tokens > 0) {
            size_t first_img_pos = tok_result.image_token_positions[0];
            std::cout << "  After replacement - position " << first_img_pos
                      << " first 5 values: ";
            for (int j = 0; j < 5; j++) {
                std::cout << combined_embeddings[first_img_pos * hidden_dim + j] << " ";
            }
            std::cout << std::endl;

            // Debug: check raw image embedding
            std::cout << "  Raw image embedding[0] first 5 values: ";
            for (int j = 0; j < 5; j++) {
                std::cout << combined_image_embeddings[j] << " ";
            }
            std::cout << std::endl;
        }

        std::cout << "  ✓ Replaced " << tok_result.num_image_tokens << " image tokens" << std::endl;

        // Create tensor for combined embeddings
        std::vector<int32_t> combined_shape = {1, (int32_t)total_tokens, (int32_t)hidden_dim};
        auto combined_tensor = from_blob(combined_embeddings.data(), combined_shape, ScalarType::Float);

        // Create attention mask (all ones)
        std::vector<int64_t> mask_data(total_tokens, 1);
        std::vector<int32_t> mask_shape = {1, (int32_t)total_tokens};
        auto attention_mask = from_blob(mask_data.data(), mask_shape, ScalarType::Long);

        // Create position IDs
        std::vector<int64_t> pos_data(total_tokens);
        for (size_t i = 0; i < total_tokens; i++) {
            pos_data[i] = i;
        }
        auto position_ids = from_blob(pos_data.data(), mask_shape, ScalarType::Long);

        // 7. Run prefill
        std::cout << "\n[7/11] Running prefill decoder..." << std::endl;
        std::vector<EValue> prefill_inputs = {combined_tensor, attention_mask, position_ids};
        auto prefill_result = prefill_decoder_->forward(prefill_inputs);
        if (!prefill_result.ok()) {
            nanovlm_free_tokenization_result(tok_result);
            nanovlm_free_multi_image_data(multi_image_data);
            throw std::runtime_error("Prefill decoder forward failed");
        }

        auto& prefill_outputs = prefill_result.get();
        std::cout << "  ✓ Prefill complete (returned " << prefill_outputs.size() << " outputs)" << std::endl;

        // Extract hidden states (first output) and KV cache (remaining outputs)
        const auto& prefill_hidden = prefill_outputs[0];

        // KV cache: outputs 1 through 2*n_blocks (key0, value0, key1, value1, ...)
        std::vector<EValue> kv_cache;
        for (size_t i = 1; i < prefill_outputs.size(); i++) {
            kv_cache.push_back(prefill_outputs[i]);
        }

        std::cout << "  KV cache size: " << kv_cache.size() << " tensors (" << config_.lm_n_blocks << " blocks)" << std::endl;

        // 8. Extract last token hidden state and get first prediction
        std::cout << "\n[8/11] Getting first token prediction..." << std::endl;
        auto last_hidden = extract_token_hidden_state(prefill_hidden, total_tokens - 1);
        auto logits = get_logits(last_hidden);
        int64_t next_token = sample_token(logits);
        std::cout << "  ✓ First predicted token: " << next_token << std::endl;

        // Start generation
        std::vector<int64_t> generated_tokens;
        generated_tokens.push_back(next_token);

        size_t current_seq_len = total_tokens;

        std::cout << "  Generated token IDs: " << next_token;

        // 9-10. Decode loop
        std::cout << "\n[9-10/11] Running decode loop (max " << max_new_tokens << " tokens)..." << std::endl;

        // EOS token ID (<|im_end|> for SmolLM2)
        const int64_t eos_token_id = 2;

        for (size_t step = 1; step < max_new_tokens; step++) {
            // Get embedding for new token
            std::vector<int64_t> token_id_vec = {next_token};
            std::vector<int32_t> single_token_shape = {1, 1};
            auto single_token_tensor = from_blob(token_id_vec.data(), single_token_shape, ScalarType::Long);

            std::vector<EValue> emb_inputs = {single_token_tensor};
            auto emb_result = token_embedding_->forward(emb_inputs);
            if (!emb_result.ok()) {
                std::cerr << "  Failed to get embedding for token " << next_token << std::endl;
                break;
            }

            const auto& token_emb = emb_result.get()[0];

            // Create attention mask for decode (length = current_seq_len + 1)
            std::vector<int64_t> decode_mask(current_seq_len + 1, 1);
            std::vector<int32_t> decode_mask_shape = {1, (int32_t)(current_seq_len + 1)};
            auto decode_attention_mask = from_blob(decode_mask.data(), decode_mask_shape, ScalarType::Long);

            // Create position ID (single position at current_seq_len)
            std::vector<int64_t> decode_pos = {(int64_t)current_seq_len};
            std::vector<int32_t> decode_pos_shape = {1, 1};
            auto decode_position_ids = from_blob(decode_pos.data(), decode_pos_shape, ScalarType::Long);

            // Run decode with KV cache
            std::vector<EValue> decode_inputs = {token_emb, decode_attention_mask, decode_position_ids};
            // Append KV cache tensors
            for (auto& kv : kv_cache) {
                decode_inputs.push_back(kv);
            }

            auto decode_result = decode_decoder_->forward(decode_inputs);
            if (!decode_result.ok()) {
                std::cerr << "  Decode failed at step " << step << std::endl;
                break;
            }

            auto& decode_outputs = decode_result.get();
            const auto& decode_hidden = decode_outputs[0];

            // Update KV cache
            kv_cache.clear();
            for (size_t i = 1; i < decode_outputs.size(); i++) {
                kv_cache.push_back(decode_outputs[i]);
            }

            // Get logits and sample
            auto hidden_vec = extract_token_hidden_state(decode_hidden, 0);  // Only 1 token in decode output
            logits = get_logits(hidden_vec);
            next_token = sample_token(logits);

            generated_tokens.push_back(next_token);
            current_seq_len++;

            // Debug: print token ID
            std::cout << " " << next_token;
            if ((step + 1) % 20 == 0) {
                std::cout << std::endl << "  ";
            }

            // Check for EOS
            if (next_token == eos_token_id) {
                std::cout << std::endl;
                std::cout << "  ✓ EOS token generated at step " << step << std::endl;
                break;
            }
        }

        std::cout << "  ✓ Generation complete: " << generated_tokens.size() << " tokens" << std::endl;

        // 11. Decode tokens to text
        std::cout << "\n[11/11] Decoding generated tokens to text..." << std::endl;
        char* decoded_text = nanovlm_decode(tokenizer_, generated_tokens.data(), generated_tokens.size());
        if (!decoded_text) {
            nanovlm_free_tokenization_result(tok_result);
            nanovlm_free_multi_image_data(multi_image_data);
            throw std::runtime_error("Failed to decode tokens");
        }

        std::string result(decoded_text);
        nanovlm_free_string(decoded_text);

        // Cleanup
        nanovlm_free_tokenization_result(tok_result);
        nanovlm_free_multi_image_data(multi_image_data);

        return result;
    }
};

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <model_dir> <image_path> <prompt> [max_tokens]" << std::endl;
        return 1;
    }

    std::string model_dir = argv[1];
    std::string image_path = argv[2];
    std::string prompt = argv[3];
    size_t max_tokens = (argc > 4) ? std::stoull(argv[4]) : 50;

    try {
        std::cout << "nanoVLM ExecuTorch C++ Inference" << std::endl;
        std::cout << std::string(70, '=') << std::endl;

        // Load config
        NanoVLMConfig config = load_config(model_dir + "/config.json");

        // Determine tokenizer path
        std::string tokenizer_path = "/tmp/tokenizer/tokenizer.json";

        NanoVLMInference inference(model_dir, tokenizer_path, config);

        std::string result = inference.run_inference(image_path, prompt, max_tokens);

        std::cout << "\n" << std::string(70, '=') << std::endl;
        std::cout << "Generated text:" << std::endl;
        std::cout << std::string(70, '=') << std::endl;
        std::cout << result << std::endl;
        std::cout << std::string(70, '=') << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
