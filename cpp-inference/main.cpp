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

#include "nanovlm_preprocessor.h"  // For tokenizer only
#include "image_preprocessor.h"    // For C++ image preprocessing
#include "config_loader.h"

using namespace torch::executor;
using executorch::extension::from_blob;
using executorch::runtime::EValue;

// Load float32 .npy file
std::vector<float> load_float32_npy(const std::string& filename, std::vector<size_t>& shape) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Failed to open " + filename);
    }

    // Read NPY header
    char magic[6];
    file.read(magic, 6);
    if (std::string(magic, 6) != "\x93NUMPY") {
        throw std::runtime_error("Invalid NPY file");
    }

    uint8_t major, minor;
    file.read((char*)&major, 1);
    file.read((char*)&minor, 1);

    uint16_t header_len;
    file.read((char*)&header_len, 2);

    std::vector<char> header(header_len);
    file.read(header.data(), header_len);
    std::string header_str(header.begin(), header.end());

    // Parse shape
    size_t shape_start = header_str.find("(");
    size_t shape_end = header_str.find(")", shape_start);
    if (shape_start == std::string::npos || shape_end == std::string::npos) {
        throw std::runtime_error("Failed to parse NPY shape");
    }

    std::string shape_str = header_str.substr(shape_start + 1, shape_end - shape_start - 1);

    size_t pos = 0;
    while ((pos = shape_str.find(",")) != std::string::npos) {
        std::string num = shape_str.substr(0, pos);
        while (!num.empty() && num[0] == ' ') num.erase(0, 1);
        if (!num.empty()) {
            shape.push_back(std::stoul(num));
        }
        shape_str.erase(0, pos + 1);
    }
    while (!shape_str.empty() && shape_str[0] == ' ') shape_str.erase(0, 1);
    if (!shape_str.empty() && shape_str != ",") {
        shape.push_back(std::stoul(shape_str));
    }

    // Calculate total size
    size_t total_size = 1;
    for (size_t dim : shape) {
        total_size *= dim;
    }

    // Read data
    std::vector<float> data(total_size);
    file.read((char*)data.data(), total_size * sizeof(float));

    return data;
}

// Load int64 .npy file (for token IDs)
std::vector<int64_t> load_int64_npy(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file) {
        throw std::runtime_error("Failed to open " + filename);
    }

    // Read NPY header
    char magic[6];
    file.read(magic, 6);
    if (std::string(magic, 6) != "\x93NUMPY") {
        throw std::runtime_error("Invalid NPY file");
    }

    uint8_t major, minor;
    file.read((char*)&major, 1);
    file.read((char*)&minor, 1);

    uint16_t header_len;
    file.read((char*)&header_len, 2);

    std::vector<char> header(header_len);
    file.read(header.data(), header_len);
    std::string header_str(header.begin(), header.end());

    std::cout << "  NPY header: " << header_str << std::endl;

    // Parse shape to get total size
    std::vector<size_t> shape;
    size_t shape_start = header_str.find("(");
    size_t shape_end = header_str.find(")", shape_start);
    if (shape_start == std::string::npos || shape_end == std::string::npos) {
        throw std::runtime_error("Failed to parse NPY shape");
    }

    std::string shape_str = header_str.substr(shape_start + 1, shape_end - shape_start - 1);

    // Simple parsing for "(N,)" or "(N)" format
    size_t pos = 0;
    while ((pos = shape_str.find(",")) != std::string::npos) {
        std::string num = shape_str.substr(0, pos);
        // Trim spaces
        while (!num.empty() && num[0] == ' ') num.erase(0, 1);
        if (!num.empty()) {
            shape.push_back(std::stoul(num));
        }
        shape_str.erase(0, pos + 1);
    }
    // Handle last element
    while (!shape_str.empty() && shape_str[0] == ' ') shape_str.erase(0, 1);
    if (!shape_str.empty() && shape_str != ",") {
        shape.push_back(std::stoul(shape_str));
    }

    // Calculate total size
    size_t total_size = 1;
    for (size_t dim : shape) {
        total_size *= dim;
    }

    // Read data (assume int64)
    std::vector<int64_t> data(total_size);
    file.read((char*)data.data(), total_size * sizeof(int64_t));

    std::cout << "  Loaded int64 NPY with " << total_size << " elements" << std::endl;

    return data;
}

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
                            size_t max_new_tokens,
                            const std::vector<int64_t>* forced_tokens = nullptr,
                            const std::string& preprocessed_images_prefix = "") {
        std::cout << "\n" << std::string(70, '=') << std::endl;
        std::cout << "Running inference" << std::endl;
        std::cout << std::string(70, '=') << std::endl;
        std::cout << "Prompt: " << prompt << std::endl;

        if (forced_tokens != nullptr) {
            std::cout << "*** DEBUG MODE: Using forced tokens from Python! ***" << std::endl;
            std::cout << "*** Will use " << forced_tokens->size() << " pre-defined tokens ***" << std::endl;
        }

        if (!preprocessed_images_prefix.empty()) {
            std::cout << "*** DEBUG MODE: Using preprocessed images from Python! ***" << std::endl;
        }

        // 1. Preprocess image with splitting (using C++ bicubic preprocessing OR load from Python)
        nanovlm::MultiImageResult multi_image_data;

        if (!preprocessed_images_prefix.empty()) {
            std::cout << "\n[1/11] Loading preprocessed images from Python .npy files..." << std::endl;

            // Load images from .npy files
            size_t img_idx = 0;
            while (true) {
                std::string npy_path = preprocessed_images_prefix + std::to_string(img_idx) + ".npy";
                std::ifstream test_file(npy_path);
                if (!test_file.good()) {
                    break; // No more files
                }

                std::vector<size_t> shape;
                std::vector<float> img_data = load_float32_npy(npy_path, shape);

                if (img_idx == 0) {
                    std::cout << "  First image shape: [" << shape[0] << ", " << shape[1] << ", " << shape[2] << "]" << std::endl;
                    std::cout << "  First image pixel values [0:10]: ";
                    for (int i = 0; i < 10; i++) {
                        std::cout << img_data[i] << " ";
                    }
                    std::cout << std::endl;
                }

                // Convert to PreprocessedImage structure
                nanovlm::PreprocessedImage img;
                img.channels = shape[0];
                img.height = shape[1];
                img.width = shape[2];
                img.data = img_data;

                multi_image_data.images.push_back(img);
                img_idx++;
            }

            if (multi_image_data.images.empty()) {
                throw std::runtime_error("Failed to load any preprocessed images");
            }

            // Infer grid size from number of images (assuming global + grid)
            size_t num_images = multi_image_data.images.size();
            if (num_images > 1) {
                // Has global image + patches
                size_t num_patches = num_images - 1;
                multi_image_data.grid_h = static_cast<size_t>(std::sqrt(num_patches));
                multi_image_data.grid_w = multi_image_data.grid_h;
            } else {
                // Single image
                multi_image_data.grid_h = 1;
                multi_image_data.grid_w = 1;
            }

            std::cout << "  Loaded " << multi_image_data.images.size() << " preprocessed images" << std::endl;
            std::cout << "  Grid: " << multi_image_data.grid_h << " x " << multi_image_data.grid_w << std::endl;
        } else {
            std::cout << "\n[1/11] Preprocessing image with splitting: " << image_path << std::endl;
            multi_image_data = nanovlm::preprocess_image_with_splitting(
                image_path,
                config_.max_img_size,
                config_.splitted_image_size,
                config_.resize_to_max_side_len
            );
            if (multi_image_data.images.empty()) {
                throw std::runtime_error("Failed to preprocess image");
            }
            std::cout << "  Number of images: " << multi_image_data.images.size() << std::endl;
            std::cout << "  Grid: " << multi_image_data.grid_h << " x " << multi_image_data.grid_w << std::endl;
        }

        // 2. Run vision encoder on all images and collect embeddings
        std::cout << "\n[2/11] Running vision encoder on all images..." << std::endl;
        std::vector<std::vector<float>> all_image_embeddings;

        for (size_t img_idx = 0; img_idx < multi_image_data.images.size(); img_idx++) {
            auto& img = multi_image_data.images[img_idx];

            // Debug: print first image's pixel values
            if (img_idx == 0) {
                std::cout << "  DEBUG - First image pixel values [0, 0, 0:10]: ";
                for (int j = 0; j < 10; j++) {
                    std::cout << img.data[j] << " ";
                }
                std::cout << std::endl;
            }

            // Create tensor from image data (C++ preprocessing uses vector, need mutable pointer)
            std::vector<int32_t> image_shape = {1, (int32_t)img.channels,
                                                (int32_t)img.height, (int32_t)img.width};
            auto image_tensor = from_blob(img.data.data(), image_shape, ScalarType::Float);

            // Run vision encoder
            std::vector<EValue> vision_inputs = {image_tensor};
            auto vision_result = vision_encoder_->forward(vision_inputs);
            if (!vision_result.ok()) {
                throw std::runtime_error("Vision encoder forward failed");
            }
            auto& vision_features = vision_result.get()[0];

            // Run modality projector
            std::vector<EValue> proj_inputs = {vision_features};
            auto proj_result = modality_projector_->forward(proj_inputs);
            if (!proj_result.ok()) {
                throw std::runtime_error("Modality projector forward failed");
            }

            const auto& img_emb_eval = proj_result.get()[0];
            const auto& img_emb_tensor = img_emb_eval.toTensor();

            // Extract embeddings to vector
            size_t emb_size = config_.mp_image_token_length * config_.lm_hidden_dim;
            std::vector<float> embeddings(emb_size);
            const float* emb_ptr = img_emb_tensor.const_data_ptr<float>();
            std::memcpy(embeddings.data(), emb_ptr, emb_size * sizeof(float));

            // Debug: print first image's projection output
            if (img_idx == 0) {
                std::cout << "  DEBUG - First image projection output (first 10 values): ";
                for (int j = 0; j < 10; j++) {
                    std::cout << embeddings[j] << " ";
                }
                std::cout << std::endl;
            }

            all_image_embeddings.push_back(embeddings);
        }
        std::cout << "  ✓ Processed " << multi_image_data.images.size() << " images" << std::endl;

        // 3. Concatenate all image embeddings
        std::cout << "\n[3/11] Concatenating image embeddings..." << std::endl;
        size_t total_image_tokens = multi_image_data.images.size() * config_.mp_image_token_length;
        std::vector<float> combined_image_embeddings(total_image_tokens * config_.lm_hidden_dim);

        for (size_t i = 0; i < all_image_embeddings.size(); i++) {
            size_t offset = i * config_.mp_image_token_length * config_.lm_hidden_dim;
            std::memcpy(combined_image_embeddings.data() + offset,
                       all_image_embeddings[i].data(),
                       all_image_embeddings[i].size() * sizeof(float));
        }
        std::cout << "  ✓ Combined embeddings shape: [" << multi_image_data.images.size() << ", "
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

        // Replace image token positions with image embeddings
        // IMPORTANT: Tokenizer only tracks <|image|> tokens (49152), NOT <|global_image|> (49153)
        // So we manually iterate through ALL tokens and replace BOTH types
        const int64_t IMAGE_TOKEN_ID = 49152;
        const int64_t GLOBAL_IMAGE_TOKEN_ID = 49153;

        std::cout << "  DEBUG - Manually scanning for image tokens to replace..." << std::endl;
        std::cout << "  DEBUG - image_token_id: " << IMAGE_TOKEN_ID
                  << ", global_image_token_id: " << GLOBAL_IMAGE_TOKEN_ID << std::endl;
        std::cout << "  DEBUG - Token at position 3: " << (total_tokens > 3 ? tok_result.token_ids[3] : -1) << std::endl;
        std::cout << "  DEBUG - Token at position 4: " << (total_tokens > 4 ? tok_result.token_ids[4] : -1) << std::endl;

        size_t image_emb_idx = 0;
        size_t num_replacements = 0;
        std::vector<size_t> replaced_positions;

        for (size_t pos = 0; pos < total_tokens; pos++) {
            int64_t token_id = tok_result.token_ids[pos];

            // Check if this token is either <|image|> or <|global_image|>
            if (token_id == IMAGE_TOKEN_ID || token_id == GLOBAL_IMAGE_TOKEN_ID) {
                // Replace with image embedding if we have one available
                if (image_emb_idx < total_image_tokens) {
                    size_t src_offset = image_emb_idx * hidden_dim;
                    size_t dst_offset = pos * hidden_dim;
                    std::memcpy(combined_embeddings.data() + dst_offset,
                               combined_image_embeddings.data() + src_offset,
                               hidden_dim * sizeof(float));

                    if (replaced_positions.size() < 20) {
                        replaced_positions.push_back(pos);
                    }
                    image_emb_idx++;
                    num_replacements++;
                }
            }
        }

        std::cout << "  DEBUG - Total positions replaced: " << num_replacements << std::endl;
        std::cout << "  DEBUG - Replaced positions (first 20): [";
        for (size_t i = 0; i < replaced_positions.size(); i++) {
            std::cout << replaced_positions[i];
            if (i < replaced_positions.size() - 1) std::cout << ", ";
        }
        std::cout << "]" << std::endl;

        // Debug: check first replaced position
        if (!replaced_positions.empty()) {
            size_t first_img_pos = replaced_positions[0];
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

        std::cout << "  ✓ Replaced " << num_replacements << " image tokens (expected " << total_image_tokens << ")" << std::endl;

        // Debug: Print combined embeddings statistics
        std::cout << "  DEBUG - Combined embeddings first 10 values: ";
        for (int i = 0; i < 10; i++) {
            std::cout << combined_embeddings[i] << " ";
        }
        std::cout << std::endl;

        std::cout << "  DEBUG - Combined embeddings last 10 values: ";
        size_t last_token_offset = (total_tokens - 1) * hidden_dim;
        for (int i = 0; i < 10; i++) {
            std::cout << combined_embeddings[last_token_offset + i] << " ";
        }
        std::cout << std::endl;

        // Calculate mean and std
        double sum = 0.0, sum_sq = 0.0;
        size_t total_values = total_tokens * hidden_dim;
        for (size_t i = 0; i < total_values; i++) {
            sum += combined_embeddings[i];
            sum_sq += combined_embeddings[i] * combined_embeddings[i];
        }
        double mean = sum / total_values;
        double variance = (sum_sq / total_values) - (mean * mean);
        double std_dev = std::sqrt(variance);
        std::cout << "  DEBUG - Combined embeddings mean: " << mean << ", std: " << std_dev << std::endl;

        // Debug: Save combined embeddings to .npy for comparison
        if (!preprocessed_images_prefix.empty()) {
            // Write NPY header
            std::ofstream npy_file("cpp_combined_embeddings.npy", std::ios::binary);

            // Magic string
            npy_file.write("\x93NUMPY", 6);
            // Version
            uint8_t major = 1, minor = 0;
            npy_file.write((char*)&major, 1);
            npy_file.write((char*)&minor, 1);

            // Header
            std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (1, " +
                                std::to_string(total_tokens) + ", " + std::to_string(hidden_dim) + "), }";
            // Pad to 16-byte boundary
            while ((10 + header.size()) % 16 != 15) header += " ";
            header += "\n";

            uint16_t header_len = header.size();
            npy_file.write((char*)&header_len, 2);
            npy_file.write(header.c_str(), header_len);

            // Data
            npy_file.write((char*)combined_embeddings.data(), total_tokens * hidden_dim * sizeof(float));
            npy_file.close();

            std::cout << "  DEBUG - Saved C++ combined embeddings to cpp_combined_embeddings.npy" << std::endl;
        }

        // Create tensor for combined embeddings
        std::vector<int32_t> combined_shape = {1, (int32_t)total_tokens, (int32_t)hidden_dim};
        auto combined_tensor = from_blob(combined_embeddings.data(), combined_shape, ScalarType::Float);

        // Create attention mask (all ones)
        std::vector<int64_t> mask_data(total_tokens, 1);
        std::vector<int32_t> mask_shape = {1, (int32_t)total_tokens};
        auto attention_mask = from_blob(mask_data.data(), mask_shape, ScalarType::Long);

        // Debug: Print attention mask info
        size_t mask_sum = 0;
        for (size_t i = 0; i < total_tokens; i++) mask_sum += mask_data[i];
        std::cout << "  DEBUG - Attention mask shape: [1, " << total_tokens << "], sum: " << mask_sum << std::endl;

        // Create position IDs
        std::vector<int64_t> pos_data(total_tokens);
        for (size_t i = 0; i < total_tokens; i++) {
            pos_data[i] = i;
        }
        auto position_ids = from_blob(pos_data.data(), mask_shape, ScalarType::Long);

        // Debug: Print position IDs info
        std::cout << "  DEBUG - Position IDs shape: [1, " << total_tokens << "]" << std::endl;
        std::cout << "  DEBUG - Position IDs first 10: ";
        for (int i = 0; i < 10 && i < total_tokens; i++) {
            std::cout << pos_data[i] << " ";
        }
        std::cout << std::endl;
        std::cout << "  DEBUG - Position IDs last 10: ";
        for (int i = std::max(0, (int)total_tokens - 10); i < total_tokens; i++) {
            std::cout << pos_data[i] << " ";
        }
        std::cout << std::endl;

        // 7. Run prefill
        std::cout << "\n[7/11] Running prefill decoder..." << std::endl;
        std::vector<EValue> prefill_inputs = {combined_tensor, attention_mask, position_ids};
        auto prefill_result = prefill_decoder_->forward(prefill_inputs);
        if (!prefill_result.ok()) {
            nanovlm_free_tokenization_result(tok_result);
            throw std::runtime_error("Prefill decoder forward failed");
        }

        auto& prefill_outputs = prefill_result.get();
        std::cout << "  ✓ Prefill complete (returned " << prefill_outputs.size() << " outputs)" << std::endl;

        // Extract hidden states (first output) and KV cache (remaining outputs)
        const auto& prefill_hidden = prefill_outputs[0];

        // KV cache: outputs 1 through 2*n_blocks (key0, value0, key1, value1, ...)
        // TODO: Fix KV cache reference invalidation issue (see DECODE_LOOP_INVESTIGATION.md)
        std::vector<EValue> kv_cache;
        for (size_t i = 1; i < prefill_outputs.size(); i++) {
            kv_cache.push_back(prefill_outputs[i]);
        }

        std::cout << "  KV cache size: " << kv_cache.size() << " tensors (" << config_.lm_n_blocks << " blocks)" << std::endl;

        // 8. Extract last token hidden state and get first prediction
        std::cout << "\n[8/11] Getting first token prediction..." << std::endl;
        auto last_hidden = extract_token_hidden_state(prefill_hidden, total_tokens - 1);

        // Debug: print last hidden state
        std::cout << "  DEBUG - Last hidden state first 10 values: ";
        for (int i = 0; i < 10 && i < last_hidden.size(); i++) {
            std::cout << last_hidden[i] << " ";
        }
        std::cout << std::endl;

        auto logits = get_logits(last_hidden);

        // Debug: print logits
        std::cout << "  DEBUG - Logits first 10 values: ";
        for (int i = 0; i < 10 && i < logits.size(); i++) {
            std::cout << logits[i] << " ";
        }
        std::cout << std::endl;

        // Debug: print logits stats
        float max_logit = *std::max_element(logits.begin(), logits.end());
        float min_logit = *std::min_element(logits.begin(), logits.end());
        std::cout << "  DEBUG - Logits max: " << max_logit << ", min: " << min_logit << std::endl;

        int64_t next_token;

        if (forced_tokens != nullptr && forced_tokens->size() > 0) {
            next_token = (*forced_tokens)[0];
            std::cout << "  ✓ Using forced first token: " << next_token << std::endl;
        } else {
            next_token = sample_token(logits);
            std::cout << "  ✓ First predicted token (from argmax): " << next_token << std::endl;
            std::cout << "  DEBUG - Logit value at predicted token: " << logits[next_token] << std::endl;
        }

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
            // Debug first few iterations
            bool debug_this_step = (step <= 3);

            if (debug_this_step) {
                std::cout << "\n  DEBUG - Decode step " << step << ":" << std::endl;
                std::cout << "    current_seq_len: " << current_seq_len << std::endl;
                std::cout << "    next_token to embed: " << next_token << std::endl;
                std::cout << "    KV cache size: " << kv_cache.size() << " tensors" << std::endl;

                // Check first KV cache tensor shape
                if (!kv_cache.empty()) {
                    const auto& first_kv = kv_cache[0].toTensor();
                    auto kv_sizes = first_kv.sizes();
                    std::cout << "    First KV tensor shape: [";
                    for (int i = 0; i < kv_sizes.size(); i++) {
                        std::cout << kv_sizes[i];
                        if (i < kv_sizes.size() - 1) std::cout << ", ";
                    }
                    std::cout << "]" << std::endl;
                }
            }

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

            if (debug_this_step) {
                const auto& emb_tensor = token_emb.toTensor();
                const float* emb_ptr = emb_tensor.const_data_ptr<float>();
                std::cout << "    Token embedding (first 5): ";
                for (int i = 0; i < 5; i++) std::cout << emb_ptr[i] << " ";
                std::cout << std::endl;
            }

            // Create attention mask for decode (length = current_seq_len + 1)
            std::vector<int64_t> decode_mask(current_seq_len + 1, 1);
            std::vector<int32_t> decode_mask_shape = {1, (int32_t)(current_seq_len + 1)};
            auto decode_attention_mask = from_blob(decode_mask.data(), decode_mask_shape, ScalarType::Long);

            // Create position ID (single position at current_seq_len)
            std::vector<int64_t> decode_pos = {(int64_t)current_seq_len};
            std::vector<int32_t> decode_pos_shape = {1, 1};
            auto decode_position_ids = from_blob(decode_pos.data(), decode_pos_shape, ScalarType::Long);

            if (debug_this_step) {
                std::cout << "    attention_mask shape: [" << decode_mask_shape[0] << ", " << decode_mask_shape[1] << "]" << std::endl;
                std::cout << "    position_ids: [[" << decode_pos[0] << "]]" << std::endl;
            }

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

            if (debug_this_step) {
                std::cout << "    decode_outputs size: " << decode_outputs.size() << std::endl;
                const auto& hidden_tensor = decode_hidden.toTensor();
                auto hidden_sizes = hidden_tensor.sizes();
                std::cout << "    hidden_states shape: [";
                for (int i = 0; i < hidden_sizes.size(); i++) {
                    std::cout << hidden_sizes[i];
                    if (i < hidden_sizes.size() - 1) std::cout << ", ";
                }
                std::cout << "]" << std::endl;
            }

            // Update KV cache
            // TODO: This has a bug - EValue references may become invalid! (see DECODE_LOOP_INVESTIGATION.md)
            kv_cache.clear();
            for (size_t i = 1; i < decode_outputs.size(); i++) {
                kv_cache.push_back(decode_outputs[i]);
            }

            if (debug_this_step) {
                std::cout << "    Updated KV cache size: " << kv_cache.size() << " tensors" << std::endl;
            }

            // Get logits and sample
            auto hidden_vec = extract_token_hidden_state(decode_hidden, 0);  // Only 1 token in decode output
            logits = get_logits(hidden_vec);

            if (debug_this_step) {
                std::cout << "    Hidden vec (first 5): ";
                for (int i = 0; i < 5; i++) std::cout << hidden_vec[i] << " ";
                std::cout << std::endl;
                std::cout << "    Logits (first 5): ";
                for (int i = 0; i < 5; i++) std::cout << logits[i] << " ";
                std::cout << std::endl;
                float max_logit = *std::max_element(logits.begin(), logits.end());
                auto max_it = std::max_element(logits.begin(), logits.end());
                int predicted_token = std::distance(logits.begin(), max_it);
                std::cout << "    Max logit: " << max_logit << " at token " << predicted_token << std::endl;
            }

            // Use forced token if available, otherwise sample
            if (forced_tokens != nullptr && step < forced_tokens->size()) {
                next_token = (*forced_tokens)[step];
                if (debug_this_step) {
                    std::cout << " [forced:" << next_token << "]";
                }
            } else {
                next_token = sample_token(logits);
            }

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
            throw std::runtime_error("Failed to decode tokens");
        }

        std::string result(decoded_text);
        nanovlm_free_string(decoded_text);

        // Cleanup tokenization result (image data cleaned up automatically via RAII)
        nanovlm_free_tokenization_result(tok_result);

        return result;
    }
};

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <model_dir> <image_path> <prompt> [max_tokens] [forced_tokens_npy] [preprocessed_images_prefix]" << std::endl;
        std::cerr << "  forced_tokens_npy: Optional .npy file with tokens to use instead of sampling" << std::endl;
        std::cerr << "  preprocessed_images_prefix: Optional prefix for preprocessed image .npy files (e.g., 'python_preprocessed_image_')" << std::endl;
        return 1;
    }

    std::string model_dir = argv[1];
    std::string image_path = argv[2];
    std::string prompt = argv[3];
    size_t max_tokens = (argc > 4) ? std::stoull(argv[4]) : 50;
    std::string forced_tokens_path = (argc > 5) ? argv[5] : "";
    std::string preprocessed_images_prefix = (argc > 6) ? argv[6] : "";

    try {
        std::cout << "nanoVLM ExecuTorch C++ Inference" << std::endl;
        std::cout << std::string(70, '=') << std::endl;

        // Load config
        NanoVLMConfig config = load_config(model_dir + "/config.json");

        // Determine tokenizer path
        std::string tokenizer_path = "/tmp/tokenizer/tokenizer.json";

        // Load forced tokens if provided
        std::vector<int64_t> forced_tokens;
        const std::vector<int64_t>* forced_tokens_ptr = nullptr;

        if (!forced_tokens_path.empty()) {
            std::cout << "\nLoading forced tokens from " << forced_tokens_path << "..." << std::endl;
            forced_tokens = load_int64_npy(forced_tokens_path);
            std::cout << "  Loaded " << forced_tokens.size() << " forced tokens" << std::endl;
            std::cout << "  First 10 tokens: ";
            for (size_t i = 0; i < std::min(size_t(10), forced_tokens.size()); i++) {
                std::cout << forced_tokens[i] << " ";
            }
            std::cout << std::endl;
            forced_tokens_ptr = &forced_tokens;
        }

        NanoVLMInference inference(model_dir, tokenizer_path, config);

        std::string result = inference.run_inference(image_path, prompt, max_tokens, forced_tokens_ptr, preprocessed_images_prefix);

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
