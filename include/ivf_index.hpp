#pragma once

#include "types.hpp"
#include "vector_store.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vectorforge {

// Inverted File Index (IVF): stores only coarse centroids and row indices into
// the external VectorStore (raw vectors are never duplicated inside the index).
class IVFIndex {
public:
    IVFIndex(
        std::size_t nlist,
        Metric metric,
        std::size_t max_iters = 50,
        std::uint32_t seed = 42
    );

    void build(const VectorStore& store);

    void save(const std::string& path) const;
    void load(const std::string& path);

    // Optional vectors_scanned receives the exact number of stored vectors evaluated
    // during the fine scan step.
    std::vector<SearchResult> search(
        const VectorStore& store,
        const std::vector<float>& query,
        std::size_t k,
        std::size_t nprobe,
        std::size_t* vectors_scanned = nullptr
    ) const;

    bool is_built() const noexcept;
    std::size_t nlist() const noexcept;
    std::size_t dim() const noexcept;
    std::size_t num_vectors() const noexcept;
    std::size_t max_iters() const noexcept;
    std::uint32_t seed() const noexcept;
    Metric metric() const noexcept;
    std::vector<std::size_t> list_sizes() const;

    // Bytes used by centroids plus inverted list headers and row-index entries.
    std::size_t index_memory_bytes() const noexcept;

private:
    std::size_t nlist_;
    Metric metric_;
    std::size_t max_iters_;
    std::uint32_t seed_;
    std::size_t dim_ = 0;
    std::size_t num_vectors_ = 0;
    bool built_ = false;
    std::vector<float> centroids_;
    std::vector<std::vector<std::size_t>> inverted_lists_;
};

} // namespace vectorforge
