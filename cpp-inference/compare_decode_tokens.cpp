/**
 * Compare decode tokens - C++ side
 * Captures all tokens fed into the decoder during generation
 */
#include "image_preprocessor.h"
#include "nanovlm_preprocessor.h"
#include "config_loader.h"
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>

using namespace torch::executor;
using executorch::extension::from_blob;

void save_tokens_to_npy(const std::string& filename, const std::vector<int64_t>& tokens) {
    std::ofstream file(filename, std::ios::binary);

    // Write NPY header for int64
    file << "\x93NUMPY";
    file.put(1); // major version
    file.put(0); // minor version

    // Build header dict
    std::string header_dict = "{'descr': '<i8', 'fortran_order': False, 'shape': (";
    header_dict += std::to_string(tokens.size());
    header_dict += ",)}";

    // Pad to multiple of 64 bytes
    size_t total_size = 10 + header_dict.size();
    size_t padding = (64 - (total_size % 64)) % 64;
    header_dict += std::string(padding - 1, ' ') + "\n";

    // Write header length
    uint16_t header_len = header_dict.size();
    file.write((char*)&header_len, 2);

    // Write header
    file.write(header_dict.c_str(), header_dict.size());

    // Write data
    file.write((char*)tokens.data(), tokens.size() * sizeof(int64_t));
}

int main(int argc, char** argv) {
    std::string model_dir = "executorch_models_portable";
    std::string image_path = "assets/image.png";

    try {
        // Load config
        NanoVLMConfig config = load_config(model_dir + "/config.json");

        // Preprocess image
        std::cout << "Preprocessing image..." << std::endl;
        nanovlm::MultiImageResult multi_image_data = nanovlm::preprocess_image_with_splitting(
            image_path,
            config.max_img_size,
            config.splitted_image_size,
            config.resize_to_max_side_len
        );

        // Load models
        std::cout << "Loading models..." << std::endl;
        Module vision_encoder(model_dir + "/vision_encoder.pte");
        Module modality_projector(model_dir + "/modality_projector.pte");
        Module prefill_decoder(model_dir + "/language_decoder_prefill.pte");
        Module decode_decoder(model_dir + "/language_decoder_decode.pte");
        Module token_embedding(model_dir + "/token_embedding.pte");
        Module lm_head(model_dir + "/lm_head.pte");

        // Run vision encoder
        std::cout << "Running vision encoder..." << std::endl;
        std::vector<EValue> all_image_embeddings;
        for (size_t i = 0; i < multi_image_data.images.size(); i++) {
            auto& img = multi_image_data.images[i];
            std::vector<int32_t> image_shape = {1, (int32_t)img.channels,
                                                (int32_t)img.height, (int32_t)img.width};
            auto image_tensor = from_blob(img.data.data(), image_shape, ScalarType::Float);

            auto vision_result = vision_encoder.forward({image_tensor});
            if (!vision_result.ok()) {
                throw std::runtime_error("Vision encoder failed");
            }

            auto& vision_features = vision_result.get()[0];
            auto proj_result = modality_projector.forward({vision_features});
            if (!proj_result.ok()) {
                throw std::runtime_error("Modality projector failed");
            }

            all_image_embeddings.push_back(proj_result.get()[0]);
        }

        // Tokenize
        std::cout << "Tokenizing..." << std::endl;
        TokenizerHandle* tokenizer = nanovlm_load_tokenizer("/tmp/tokenizer/tokenizer.json", config.image_token.c_str());
        if (!tokenizer) {
            throw std::runtime_error("Failed to load tokenizer");
        }

        // Build prompt
        std::string image_string;
        if (multi_image_data.grid_h > 1 || multi_image_data.grid_w > 1) {
            image_string += config.global_image_token;
            for (int j = 0; j < config.mp_image_token_length; j++) {
                image_string += config.image_token;
            }
        }

        for (size_t row = 0; row < multi_image_data.grid_h; row++) {
            for (size_t col = 0; col < multi_image_data.grid_w; col++) {
                image_string += "<row_" + std::to_string(row + 1) + "_col_" + std::to_string(col + 1) + ">";
                for (int j = 0; j < config.mp_image_token_length; j++) {
                    image_string += config.image_token;
                }
            }
        }

        std::string prompt = "What is this?";
        std::string formatted_prompt = "<|im_start|>user\n" + image_string + prompt + "<|im_end|>\n<|im_start|>assistant\n";

        TokenizationResult tok_result = nanovlm_tokenize(tokenizer, formatted_prompt.c_str(), 0);
        if (!tok_result.token_ids) {
            throw std::runtime_error("Tokenization failed");
        }

        std::cout << "Initial prompt tokens: " << tok_result.num_tokens << std::endl;
        std::cout << "First 20 tokens: ";
        for (size_t i = 0; i < std::min((size_t)20, tok_result.num_tokens); i++) {
            std::cout << tok_result.token_ids[i] << " ";
        }
        std::cout << std::endl;

        // Get token embeddings
        std::vector<int32_t> token_shape = {1, (int32_t)tok_result.num_tokens};
        auto token_tensor = from_blob(tok_result.token_ids, token_shape, ScalarType::Long);

        auto emb_result = token_embedding.forward({token_tensor});
        if (!emb_result.ok()) {
            throw std::runtime_error("Token embedding failed");
        }

        auto text_embeddings_eval = emb_result.get()[0];
        const auto& text_embeddings_tensor = text_embeddings_eval.toTensor();

        // Clone embeddings for modification
        auto text_emb_sizes = text_embeddings_tensor.sizes();
        size_t total_emb_size = 1;
        for (auto s : text_emb_sizes) total_emb_size *= s;

        std::vector<float> combined_embeddings_data(total_emb_size);
        const float* text_emb_ptr = text_embeddings_tensor.const_data_ptr<float>();
        std::copy(text_emb_ptr, text_emb_ptr + total_emb_size, combined_embeddings_data.begin());

        // Combine with image embeddings
        const int hidden_dim = text_emb_sizes[2];

        for (size_t i = 0; i < tok_result.num_image_tokens; i++) {
            if (i >= all_image_embeddings.size()) break;

            size_t pos = tok_result.image_token_positions[i];
            const auto& img_emb = all_image_embeddings[i].toTensor();
            const float* img_data = img_emb.const_data_ptr<float>();

            // img_emb shape is [1, mp_image_token_length, hidden_dim]
            // We need to copy all mp_image_token_length tokens
            auto img_sizes = img_emb.sizes();
            size_t num_tokens_per_image = img_sizes[1];

            // Copy each token from this image embedding
            for (size_t tok_idx = 0; tok_idx < num_tokens_per_image && (i + tok_idx) < tok_result.num_image_tokens; tok_idx++) {
                size_t target_pos = tok_result.image_token_positions[i + tok_idx];
                const float* src_ptr = img_data + tok_idx * hidden_dim;
                float* dst_ptr = combined_embeddings_data.data() + target_pos * hidden_dim;
                std::copy(src_ptr, src_ptr + hidden_dim, dst_ptr);
            }

            // Skip ahead by the number of tokens we just copied
            i += num_tokens_per_image - 1;
        }

        // Create combined embeddings tensor
        std::vector<int32_t> emb_shape = {1, (int32_t)tok_result.num_tokens, hidden_dim};
        auto combined_emb_tensor = from_blob(combined_embeddings_data.data(), emb_shape, ScalarType::Float);

        // Prefill
        std::cout << "Running prefill..." << std::endl;
        std::vector<int64_t> mask_data(tok_result.num_tokens, 1);
        std::vector<int32_t> mask_shape = {1, (int32_t)tok_result.num_tokens};
        auto attention_mask = from_blob(mask_data.data(), mask_shape, ScalarType::Long);

        std::vector<int64_t> position_data(tok_result.num_tokens);
        for (size_t i = 0; i < tok_result.num_tokens; i++) {
            position_data[i] = i;
        }
        std::vector<int32_t> pos_shape = {1, (int32_t)tok_result.num_tokens};
        auto position_ids = from_blob(position_data.data(), pos_shape, ScalarType::Long);

        auto prefill_result = prefill_decoder.forward({combined_emb_tensor, attention_mask, position_ids});
        if (!prefill_result.ok()) {
            throw std::runtime_error("Prefill failed");
        }

        auto prefill_outputs = prefill_result.get();
        auto& prefill_hidden = prefill_outputs[0];

        // First token prediction
        const auto& prefill_tensor = prefill_hidden.toTensor();
        const float* prefill_data = prefill_tensor.const_data_ptr<float>();
        auto prefill_sizes = prefill_tensor.sizes();

        // Get last hidden state
        int seq_len = prefill_sizes[1];
        std::vector<float> last_hidden(hidden_dim);
        const float* last_hidden_ptr = prefill_data + (seq_len - 1) * hidden_dim;
        std::copy(last_hidden_ptr, last_hidden_ptr + hidden_dim, last_hidden.begin());

        std::vector<int32_t> last_hidden_shape = {1, 1, hidden_dim};
        auto last_hidden_tensor = from_blob(last_hidden.data(), last_hidden_shape, ScalarType::Float);

        auto logits_result = lm_head.forward({last_hidden_tensor});
        if (!logits_result.ok()) {
            throw std::runtime_error("LM head failed");
        }

        const auto& logits_tensor = logits_result.get()[0].toTensor();
        const float* logits_data = logits_tensor.const_data_ptr<float>();
        auto logits_sizes = logits_tensor.sizes();
        int vocab_size = logits_sizes[logits_sizes.size() - 1];

        // Argmax
        int next_token = 0;
        float max_logit = logits_data[0];
        for (int i = 1; i < vocab_size; i++) {
            if (logits_data[i] > max_logit) {
                max_logit = logits_data[i];
                next_token = i;
            }
        }

        std::cout << "First generated token: " << next_token << std::endl;

        // Store all tokens
        std::vector<int64_t> all_tokens(tok_result.token_ids, tok_result.token_ids + tok_result.num_tokens);
        std::vector<int64_t> generated_tokens;
        generated_tokens.push_back(next_token);
        all_tokens.push_back(next_token);

        // Decode loop
        std::cout << "\nGenerating 10 tokens..." << std::endl;

        // Prepare KV cache
        std::vector<EValue> kv_cache;
        for (size_t i = 1; i < prefill_outputs.size(); i++) {
            kv_cache.push_back(prefill_outputs[i]);
        }

        int current_seq_len = seq_len;

        for (int step = 0; step < 9; step++) {  // 9 more tokens
            // Get embedding for new token
            std::vector<int64_t> new_token_data = {next_token};
            std::vector<int32_t> new_token_shape = {1, 1};
            auto new_token_tensor = from_blob(new_token_data.data(), new_token_shape, ScalarType::Long);

            auto token_emb_result = token_embedding.forward({new_token_tensor});
            if (!token_emb_result.ok()) {
                throw std::runtime_error("Token embedding failed");
            }
            auto token_emb = token_emb_result.get()[0];

            // Attention mask and position
            std::vector<int64_t> decode_mask_data(current_seq_len + 1, 1);
            std::vector<int32_t> decode_mask_shape = {1, current_seq_len + 1};
            auto decode_mask = from_blob(decode_mask_data.data(), decode_mask_shape, ScalarType::Long);

            std::vector<int64_t> decode_pos_data = {current_seq_len};
            std::vector<int32_t> decode_pos_shape = {1, 1};
            auto decode_pos = from_blob(decode_pos_data.data(), decode_pos_shape, ScalarType::Long);

            // Build decode inputs
            std::vector<EValue> decode_inputs;
            decode_inputs.push_back(token_emb);
            decode_inputs.push_back(decode_mask);
            decode_inputs.push_back(decode_pos);
            for (auto& kv : kv_cache) {
                decode_inputs.push_back(kv);
            }

            // Decode
            auto decode_result = decode_decoder.forward(decode_inputs);
            if (!decode_result.ok()) {
                throw std::runtime_error("Decode failed");
            }

            auto decode_outputs = decode_result.get();
            auto& decode_hidden = decode_outputs[0];

            // Update KV cache
            kv_cache.clear();
            for (size_t i = 1; i < decode_outputs.size(); i++) {
                kv_cache.push_back(decode_outputs[i]);
            }

            // Get logits
            auto logits_result2 = lm_head.forward({decode_hidden});
            if (!logits_result2.ok()) {
                throw std::runtime_error("LM head failed");
            }

            const auto& logits_tensor2 = logits_result2.get()[0].toTensor();
            const float* logits_data2 = logits_tensor2.const_data_ptr<float>();

            // Argmax
            next_token = 0;
            max_logit = logits_data2[0];
            for (int i = 1; i < vocab_size; i++) {
                if (logits_data2[i] > max_logit) {
                    max_logit = logits_data2[i];
                    next_token = i;
                }
            }

            generated_tokens.push_back(next_token);
            all_tokens.push_back(next_token);
            current_seq_len++;

            std::cout << "  Step " << (step + 1) << ": token=" << next_token << std::endl;
        }

        // Save tokens
        save_tokens_to_npy("cpp_decode_all_tokens.npy", all_tokens);
        save_tokens_to_npy("cpp_decode_generated_tokens.npy", generated_tokens);

        std::cout << "\nSaved tokens:" << std::endl;
        std::cout << "  Total tokens (initial + generated): " << all_tokens.size() << std::endl;
        std::cout << "  Generated tokens: " << generated_tokens.size() << std::endl;
        std::cout << "  Generated: ";
        for (auto t : generated_tokens) {
            std::cout << t << " ";
        }
        std::cout << std::endl;

        // Decode text
        char* decoded_text = nanovlm_decode(tokenizer, generated_tokens.data(), generated_tokens.size());
        if (decoded_text) {
            std::cout << "\nGenerated text: " << decoded_text << std::endl;
            nanovlm_free_string(decoded_text);
        }

        // Cleanup
        nanovlm_free_tokenization_result(tok_result);
        nanovlm_free_tokenizer(tokenizer);

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
