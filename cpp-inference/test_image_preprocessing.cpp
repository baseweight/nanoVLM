/**
 * Test C++ image preprocessing against Python preprocessing
 * Compare pixel values to ensure they match
 */
#include "image_preprocessor.h"
#include <iostream>
#include <iomanip>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <image_path>" << std::endl;
        return 1;
    }

    std::string image_path = argv[1];

    try {
        std::cout << "Testing C++ image preprocessing..." << std::endl;
        std::cout << "Image: " << image_path << std::endl;
        std::cout << std::endl;

        // Test parameters (matching Python)
        int max_side_len = 2048;
        int patch_size = 512;
        bool resize_to_max = false;

        // Preprocess image
        auto result = nanovlm::preprocess_image_with_splitting(
            image_path,
            max_side_len,
            patch_size,
            resize_to_max
        );

        std::cout << std::endl;
        std::cout << "=== Preprocessing Results ===" << std::endl;
        std::cout << "Number of images: " << result.images.size() << std::endl;
        std::cout << "Grid: " << result.grid_h << "x" << result.grid_w << std::endl;
        std::cout << std::endl;

        // Print details for each image
        for (size_t i = 0; i < result.images.size(); i++) {
            const auto& img = result.images[i];
            std::cout << "Image " << i << ": "
                      << img.channels << "x" << img.height << "x" << img.width
                      << " (CHW format)" << std::endl;

            // Print first 10 pixel values from channel 0
            std::cout << "  First 10 values [C=0]: ";
            std::cout << std::fixed << std::setprecision(4);
            for (int j = 0; j < std::min(10, (int)img.data.size()); j++) {
                std::cout << img.data[j] << " ";
            }
            std::cout << std::endl;

            // Print mean value of first channel
            double mean = 0.0;
            int pixels_per_channel = img.height * img.width;
            for (int j = 0; j < pixels_per_channel; j++) {
                mean += img.data[j];
            }
            mean /= pixels_per_channel;
            std::cout << "  Mean value [C=0]: " << mean << std::endl;
            std::cout << std::endl;
        }

        std::cout << "✓ Preprocessing complete!" << std::endl;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
