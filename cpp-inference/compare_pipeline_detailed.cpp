/**
 * Detailed comparison of C++ pipeline outputs at each step
 */
#include "image_preprocessor.h"
#include "nanovlm_preprocessor.h"
#include "config_loader.h"
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>
#include <iostream>
#include <iomanip>
#include <fstream>

using namespace torch::executor;
using executorch::extension::from_blob;

void save_to_npy(const std::string& filename, const float* data, const std::vector<size_t>& shape) {
    std::ofstream file(filename, std::ios::binary);

    // Write NPY header (simplified for float32)
    file << "\x93NUMPY";
    file.put(1); // major version
    file.put(0); // minor version

    // Build header dict
    std::string header_dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); i++) {
        header_dict += std::to_string(shape[i]);
        if (i < shape.size() - 1) header_dict += ", ";
    }
    header_dict += ",)}";

    // Pad to multiple of 64 bytes (header + 10 bytes prefix)
    size_t total_size = 10 + header_dict.size();
    size_t padding = (64 - (total_size % 64)) % 64;
    header_dict += std::string(padding - 1, ' ') + "\n";

    // Write header length
    uint16_t header_len = header_dict.size();
    file.write((char*)&header_len, 2);

    // Write header
    file.write(header_dict.c_str(), header_dict.size());

    // Write data
    size_t total_elements = 1;
    for (size_t s : shape) total_elements *= s;
    file.write((char*)data, total_elements * sizeof(float));
}

int main(int argc, char** argv) {
    std::string model_dir = "executorch_models_portable";
    std::string image_path = "assets/image.png";

    try {
        // Load config
        NanoVLMConfig config = load_config(model_dir + "/config.json");

        // STEP 1: Image Preprocessing
        std::cout << std::string(70, '=') << std::endl;
        std::cout << "STEP 1: Image Preprocessing" << std::endl;
        std::cout << std::string(70, '=') << std::endl;

        nanovlm::MultiImageResult multi_image_data = nanovlm::preprocess_image_with_splitting(
            image_path,
            config.max_img_size,
            config.splitted_image_size,
            config.resize_to_max_side_len
        );

        std::cout << "Number of images: " << multi_image_data.images.size() << std::endl;
        std::cout << "Grid: (" << multi_image_data.grid_h << ", " << multi_image_data.grid_w << ")" << std::endl;

        for (size_t i = 0; i < std::min((size_t)3, multi_image_data.images.size()); i++) {
            auto& img = multi_image_data.images[i];

            std::cout << "\nImage " << i << ":" << std::endl;
            std::cout << "  Shape: [" << img.channels << ", " << img.height << ", " << img.width << "]" << std::endl;

            std::cout << "  First 20 values [C=0]: ";
            std::cout << std::fixed << std::setprecision(6);
            for (int j = 0; j < 20; j++) {
                std::cout << img.data[j] << " ";
            }
            std::cout << std::endl;

            // Calculate mean, min, max for channel 0
            float mean = 0.0f, min_val = img.data[0], max_val = img.data[0];
            size_t channel_size = img.height * img.width;
            for (size_t j = 0; j < channel_size; j++) {
                mean += img.data[j];
                min_val = std::min(min_val, img.data[j]);
                max_val = std::max(max_val, img.data[j]);
            }
            mean /= channel_size;

            std::cout << "  Mean [C=0]: " << mean << std::endl;
            std::cout << "  Min [C=0]: " << min_val << std::endl;
            std::cout << "  Max [C=0]: " << max_val << std::endl;

            if (i == 0) {
                save_to_npy("cpp_step1_image0.npy", img.data.data(),
                           {(size_t)img.channels, (size_t)img.height, (size_t)img.width});
                std::cout << "  Saved to cpp_step1_image0.npy" << std::endl;
            }
        }

        // STEP 2: Vision Encoder
        std::cout << "\n" << std::string(70, '=') << std::endl;
        std::cout << "STEP 2: Vision Encoder" << std::endl;
        std::cout << std::string(70, '=') << std::endl;

        Module vision_encoder(model_dir + "/vision_encoder.pte");
        Module modality_projector(model_dir + "/modality_projector.pte");

        for (size_t i = 0; i < std::min((size_t)3, multi_image_data.images.size()); i++) {
            auto& img = multi_image_data.images[i];

            // Create tensor
            std::vector<int32_t> image_shape = {1, (int32_t)img.channels,
                                                (int32_t)img.height, (int32_t)img.width};
            auto image_tensor = from_blob(img.data.data(), image_shape, ScalarType::Float);

            std::cout << "\nImage " << i << ":" << std::endl;
            std::cout << "  Input shape: [1, " << img.channels << ", " << img.height << ", " << img.width << "]" << std::endl;

            // Run vision encoder
            std::vector<EValue> vision_inputs = {image_tensor};
            auto vision_result = vision_encoder.forward(vision_inputs);
            if (!vision_result.ok()) {
                throw std::runtime_error("Vision encoder failed");
            }

            auto& vision_features = vision_result.get()[0];
            const auto& vision_tensor = vision_features.toTensor();
            const float* vision_data = vision_tensor.const_data_ptr<float>();
            auto vision_sizes = vision_tensor.sizes();

            std::cout << "  Vision output shape: [";
            for (size_t j = 0; j < vision_sizes.size(); j++) {
                std::cout << vision_sizes[j];
                if (j < vision_sizes.size() - 1) std::cout << ", ";
            }
            std::cout << "]" << std::endl;

            // Print first 20 values and stats
            size_t vision_total = 1;
            for (auto s : vision_sizes) vision_total *= s;

            std::cout << "  First 20 values: ";
            for (int j = 0; j < 20; j++) {
                std::cout << vision_data[j] << " ";
            }
            std::cout << std::endl;

            float mean = 0.0f, min_val = vision_data[0], max_val = vision_data[0];
            for (size_t j = 0; j < vision_total; j++) {
                mean += vision_data[j];
                min_val = std::min(min_val, vision_data[j]);
                max_val = std::max(max_val, vision_data[j]);
            }
            mean /= vision_total;

            std::cout << "  Mean: " << mean << std::endl;
            std::cout << "  Min: " << min_val << std::endl;
            std::cout << "  Max: " << max_val << std::endl;

            if (i == 0) {
                std::vector<size_t> shape_vec(vision_sizes.begin(), vision_sizes.end());
                save_to_npy("cpp_step2_vision0.npy", vision_data, shape_vec);
                std::cout << "  Saved to cpp_step2_vision0.npy" << std::endl;
            }

            // STEP 3: Modality Projector
            std::vector<EValue> proj_inputs = {vision_features};
            auto proj_result = modality_projector.forward(proj_inputs);
            if (!proj_result.ok()) {
                throw std::runtime_error("Modality projector failed");
            }

            const auto& proj_output = proj_result.get()[0];
            const auto& proj_tensor = proj_output.toTensor();
            const float* proj_data = proj_tensor.const_data_ptr<float>();
            auto proj_sizes = proj_tensor.sizes();

            std::cout << "  Projection shape: [";
            for (size_t j = 0; j < proj_sizes.size(); j++) {
                std::cout << proj_sizes[j];
                if (j < proj_sizes.size() - 1) std::cout << ", ";
            }
            std::cout << "]" << std::endl;

            size_t proj_total = 1;
            for (auto s : proj_sizes) proj_total *= s;

            std::cout << "  First 20 values: ";
            for (int j = 0; j < 20; j++) {
                std::cout << proj_data[j] << " ";
            }
            std::cout << std::endl;

            mean = 0.0f; min_val = proj_data[0]; max_val = proj_data[0];
            for (size_t j = 0; j < proj_total; j++) {
                mean += proj_data[j];
                min_val = std::min(min_val, proj_data[j]);
                max_val = std::max(max_val, proj_data[j]);
            }
            mean /= proj_total;

            std::cout << "  Mean: " << mean << std::endl;
            std::cout << "  Min: " << min_val << std::endl;
            std::cout << "  Max: " << max_val << std::endl;

            if (i == 0) {
                std::vector<size_t> shape_vec(proj_sizes.begin(), proj_sizes.end());
                save_to_npy("cpp_step3_projection0.npy", proj_data, shape_vec);
                std::cout << "  Saved to cpp_step3_projection0.npy" << std::endl;
            }
        }

        // STEP 4: Tokenization
        std::cout << "\n" << std::string(70, '=') << std::endl;
        std::cout << "STEP 4: Tokenization" << std::endl;
        std::cout << std::string(70, '=') << std::endl;

        // Load tokenizer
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

        std::cout << "Formatted prompt length: " << formatted_prompt.length() << " chars" << std::endl;
        std::cout << "First 200 chars: " << formatted_prompt.substr(0, 200) << std::endl;

        // Tokenize
        TokenizationResult tok_result = nanovlm_tokenize(tokenizer, formatted_prompt.c_str(), 0);
        if (!tok_result.token_ids) {
            throw std::runtime_error("Tokenization failed");
        }

        std::cout << "\nToken IDs shape: [1, " << tok_result.num_tokens << "]" << std::endl;
        std::cout << "First 20 token IDs: ";
        for (size_t i = 0; i < std::min((size_t)20, tok_result.num_tokens); i++) {
            std::cout << tok_result.token_ids[i] << " ";
        }
        std::cout << std::endl;

        std::cout << "Number of image token positions: " << tok_result.num_image_tokens << std::endl;
        std::cout << "First 10 positions: ";
        for (size_t i = 0; i < std::min((size_t)10, tok_result.num_image_tokens); i++) {
            std::cout << tok_result.image_token_positions[i] << " ";
        }
        std::cout << std::endl;

        // Save token IDs
        save_to_npy("cpp_step4_token_ids.npy",
                   reinterpret_cast<const float*>(tok_result.token_ids),
                   {1, tok_result.num_tokens});
        std::cout << "\nSaved token_ids" << std::endl;

        // Cleanup
        nanovlm_free_tokenization_result(tok_result);
        nanovlm_free_tokenizer(tokenizer);

        std::cout << "\n" << std::string(70, '=') << std::endl;
        std::cout << "Pipeline analysis complete!" << std::endl;
        std::cout << std::string(70, '=') << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
