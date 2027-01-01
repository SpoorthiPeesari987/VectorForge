#pragma once

#include <cstddef>

namespace vectorforge {

float dot_product(const float* a, const float* b, std::size_t dim);

float l2_squared(const float* a, const float* b, std::size_t dim);

float euclidean_distance(const float* a, const float* b, std::size_t dim);

float l2_norm(const float* a, std::size_t dim);

// Returns 0.0f if either vector has zero magnitude to avoid division by zero / NaN.
float cosine_similarity(const float* a, const float* b, std::size_t dim);

// Reuses precomputed L2 norms to skip squaring/summing vector elements on every query check.
float cosine_with_norms(
    const float* a,
    float norm_a,
    const float* b,
    float norm_b,
    std::size_t dim
);

} // namespace vectorforge
