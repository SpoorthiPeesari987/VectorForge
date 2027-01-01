#pragma once

#include "hnsw_index.hpp"
#include "ivf_index.hpp"
#include "types.hpp"
#include "vector_store.hpp"

#include <cstddef>
#include <vector>

namespace vectorforge {

std::vector<std::vector<SearchResult>> batch_search_exact(
    const VectorStore& store,
    const std::vector<std::vector<float>>& queries,
    std::size_t k,
    Metric metric,
    std::size_t num_threads = 1
);

std::vector<std::vector<SearchResult>> batch_search(
    const IVFIndex& index,
    const VectorStore& store,
    const std::vector<std::vector<float>>& queries,
    std::size_t k,
    std::size_t nprobe,
    std::size_t num_threads = 1
);

std::vector<std::vector<SearchResult>> batch_search(
    const HNSWIndex& index,
    const VectorStore& store,
    const std::vector<std::vector<float>>& queries,
    std::size_t k,
    std::size_t ef_search,
    std::size_t num_threads = 1
);

} // namespace vectorforge
