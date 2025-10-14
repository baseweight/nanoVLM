/**
 * Test: Load prefill inputs from Python .npy file and run through prefill model
 * This isolates whether the prefill model itself behaves differently in C++
 */
#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>

using namespace torch::executor;
using executorch::extension::from_blob;

// Load float32 .npy file
std::vector<float> load_npy_float(const std::string& filename, std::vector<size_t>& shape) {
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

    std::cout << "NPY header: " << header_str << std::endl;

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

    std::cout << "Loaded NPY: shape = [";
    for (size_t i = 0; i < shape.size(); i++) {
        std::cout << shape[i];
        if (i < shape.size() - 1) std::cout << ", ";
    }
    std::cout << "], total_size = " << total_size << std::endl;

    return data;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <model_dir> <embeddings_npy>" << std::endl;
        return 1;
    }

    std::string model_dir = argv[1];
    std::string embeddings_file = argv[2];

    try {
        std::cout << "Loading prefill model from " << model_dir << "..." << std::endl;
        Module prefill_decoder(model_dir + "/language_decoder_prefill.pte");
        std::cout << "  ✓ language_decoder_prefill.pte loaded" << std::endl;

        // Load combined embeddings from Python
        std::cout << "\nLoading combined embeddings from " << embeddings_file << "..." << std::endl;
        std::vector<size_t> shape;
        std::vector<float> embeddings_data = load_npy_float(embeddings_file, shape);

        if (shape.size() != 3) {
            throw std::runtime_error("Expected 3D tensor (batch, seq_len, hidden_dim)");
        }

        size_t batch_size = shape[0];
        size_t seq_len = shape[1];
        size_t hidden_dim = shape[2];

        std::cout << "Embeddings shape: [" << batch_size << ", " << seq_len << ", " << hidden_dim << "]" << std::endl;

        // Print first and last 10 values
        std::cout << "First 10 values: ";
        for (int i = 0; i < 10; i++) {
            std::cout << embeddings_data[i] << " ";
        }
        std::cout << std::endl;

        size_t last_token_offset = (seq_len - 1) * hidden_dim;
        std::cout << "Last token first 10 values: ";
        for (int i = 0; i < 10; i++) {
            std::cout << embeddings_data[last_token_offset + i] << " ";
        }
        std::cout << std::endl;

        // Create tensor
        std::vector<int32_t> tensor_shape = {(int32_t)batch_size, (int32_t)seq_len, (int32_t)hidden_dim};
        auto embeddings_tensor = from_blob(embeddings_data.data(), tensor_shape, ScalarType::Float);

        // Create attention mask (all ones)
        std::vector<int64_t> mask_data(seq_len, 1);
        std::vector<int32_t> mask_shape = {1, (int32_t)seq_len};
        auto attention_mask = from_blob(mask_data.data(), mask_shape, ScalarType::Long);

        // Create position IDs
        std::vector<int64_t> pos_data(seq_len);
        for (size_t i = 0; i < seq_len; i++) {
            pos_data[i] = i;
        }
        auto position_ids = from_blob(pos_data.data(), mask_shape, ScalarType::Long);

        std::cout << "\nRunning prefill..." << std::endl;
        std::vector<EValue> prefill_inputs = {embeddings_tensor, attention_mask, position_ids};
        auto prefill_result = prefill_decoder.forward(prefill_inputs);
        if (!prefill_result.ok()) {
            throw std::runtime_error("Prefill forward failed");
        }

        auto& outputs = prefill_result.get();
        std::cout << "  ✓ Prefill complete (returned " << outputs.size() << " outputs)" << std::endl;

        // Extract hidden states
        const auto& hidden_states = outputs[0].toTensor();
        const float* hidden_ptr = hidden_states.const_data_ptr<float>();
        auto sizes = hidden_states.sizes();

        std::cout << "  Hidden states shape: [" << sizes[0] << ", " << sizes[1] << ", " << sizes[2] << "]" << std::endl;

        // Extract last token's hidden state
        size_t last_token_idx = seq_len - 1;
        size_t offset = last_token_idx * hidden_dim;

        std::cout << "\n  Last token hidden state (first 10 values): ";
        for (int i = 0; i < 10; i++) {
            std::cout << hidden_ptr[offset + i] << " ";
        }
        std::cout << std::endl;

        std::cout << "\n✓ Test complete!" << std::endl;
        std::cout << "\nCompare the 'Last token hidden state' above with Python's output" << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
