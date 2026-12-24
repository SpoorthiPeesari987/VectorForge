#pragma once

#include "types.hpp"
#include "vector_store.hpp"

#include <cstddef>
#include <vector>

namespace vectorforge {

std::vector<SearchResult> search_exact(
    const VectorStore& store,
    const std::vector<float>& query,
    std::size_t k,
    Metric metric
);

} // namespace vectorforge
