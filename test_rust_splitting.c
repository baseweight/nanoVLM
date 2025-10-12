#include <stdio.h>
#include <stdlib.h>
#include "rust-preprocessor/include/nanovlm_preprocessor.h"

int main() {
    printf("Testing Rust image splitting...\n\n");

    const char* image_path = "assets/image.png";
    size_t max_side_len = 2048;
    size_t patch_size = 512;
    int resize_to_max = 1;  // True

    // Test with splitting
    MultiImageData result = nanovlm_preprocess_image_with_splitting(
        image_path,
        max_side_len,
        patch_size,
        resize_to_max
    );

    if (result.images == NULL) {
        printf("Failed to preprocess image\n");
        return 1;
    }

    printf("✓ Image splitting successful!\n");
    printf("  Number of images: %zu\n", result.num_images);
    printf("  Grid: %zu x %zu\n", result.grid_h, result.grid_w);

    // Check first image
    if (result.num_images > 0) {
        ImageData* first_img = &result.images[0];
        printf("  First image (global view): %zux%zu, %zu channels\n",
               first_img->width, first_img->height, first_img->channels);

        // Check some values
        printf("  First 5 pixel values: ");
        for (int i = 0; i < 5; i++) {
            printf("%.4f ", first_img->data[i]);
        }
        printf("\n");
    }

    // Check a patch
    if (result.num_images > 1) {
        ImageData* patch = &result.images[1];
        printf("  First patch: %zux%zu, %zu channels\n",
               patch->width, patch->height, patch->channels);
    }

    // Cleanup
    nanovlm_free_multi_image_data(result);

    printf("\n✓ Test passed!\n");
    return 0;
}
