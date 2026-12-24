#pragma once

#include <cstddef>

namespace vectorforge {

float dot_product(const float* a, const float* b, std::size_t dim);

float l2_squared(const float* a, const float* b, std::size_t dim);

float euclidean_distance(const float* a, const float* b, std::size_t dim);

// Returns 0.0f if either vector has zero magnitude to avoid division by zero / NaN.
float cosine_similarity(const float* a, const float* b, std::size_t dim);

} // namespace vectorforge
