#include "distance.hpp"

#include <cmath>

namespace vectorforge {

float dot_product(const float* a, const float* b, std::size_t dim) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

float l2_squared(const float* a, const float* b, std::size_t dim) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        const float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

float euclidean_distance(const float* a, const float* b, std::size_t dim) {
    return std::sqrt(l2_squared(a, b, dim));
}

float l2_norm(const float* a, std::size_t dim) {
    float sum_sq = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        sum_sq += a[i] * a[i];
    }
    return std::sqrt(sum_sq);
}

float cosine_similarity(const float* a, const float* b, std::size_t dim) {
    float dot = 0.0f;
    float norm_a_sq = 0.0f;
    float norm_b_sq = 0.0f;

    for (std::size_t i = 0; i < dim; ++i) {
        dot += a[i] * b[i];
        norm_a_sq += a[i] * a[i];
        norm_b_sq += b[i] * b[i];
    }

    // Guard against zero-magnitude vectors so we never divide by zero and produce NaN.
    if (norm_a_sq == 0.0f || norm_b_sq == 0.0f) {
        return 0.0f;
    }

    // Taking separate sqrts avoids overflow when both squared norms are very large.
    return dot / (std::sqrt(norm_a_sq) * std::sqrt(norm_b_sq));
}

float cosine_with_norms(
    const float* a,
    float norm_a,
    const float* b,
    float norm_b,
    std::size_t dim
) {
    if (norm_a == 0.0f || norm_b == 0.0f) {
        return 0.0f;
    }
    return dot_product(a, b, dim) / (norm_a * norm_b);
}

} // namespace vectorforge
