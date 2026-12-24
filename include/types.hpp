#pragma once

#include <cstdint>

namespace vectorforge {

using VectorId = std::uint64_t;

enum class Metric {
    Cosine,
    L2,
    DotProduct
};

// Score convention for SearchResult (always returned best-first):
//   Cosine     -> cosine similarity in [-1, 1] (0.0 for zero vectors); higher is better.
//   DotProduct -> raw dot product; higher is better.
//   L2         -> true Euclidean distance (>= 0.0); lower is better.
struct SearchResult {
    VectorId id;
    float score;
};

} // namespace vectorforge
