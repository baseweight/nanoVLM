#include <iostream>
#include <memory>
#include <vector>
#include <random>

#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>

using namespace torch::executor;
using executorch::extension::from_blob;
using executorch::runtime::EValue;

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model_dir>" << std::endl;
        return 1;
    }

    std::string model_dir = argv[1];

    std::cout << "Loading vision encoder..." << std::endl;
    auto vision_encoder = std::make_unique<Module>(model_dir + "/vision_encoder.pte");
    std::cout << "✓ Loaded" << std::endl;

    // Create random image tensor [1, 3, 512, 512]
    std::cout << "\nCreating random input tensor..." << std::endl;
    std::vector<float> image_data(1 * 3 * 512 * 512);

    std::default_random_engine generator;
    std::uniform_real_distribution<float> distribution(0.0, 1.0);
    for (auto& val : image_data) {
        val = distribution(generator);
    }

    std::vector<int32_t> image_shape = {1, 3, 512, 512};
    auto image_tensor = from_blob(image_data.data(), image_shape, ScalarType::Float);

    std::cout << "✓ Tensor created" << std::endl;

    // Run forward pass
    std::cout << "\nRunning forward pass..." << std::endl;
    std::cout << "  Creating input vector..." << std::endl;
    std::vector<EValue> inputs = {image_tensor};

    std::cout << "  Calling forward()..." << std::endl;
    std::cout.flush();
    auto result = vision_encoder->forward(inputs);

    std::cout << "  Forward returned!" << std::endl;
    if (!result.ok()) {
        std::cerr << "✗ Forward pass failed!" << std::endl;
        return 1;
    }

    std::cout << "✓ Forward pass succeeded!" << std::endl;
    std::cout << "  Output: " << result.get().size() << " tensors" << std::endl;

    return 0;
}
