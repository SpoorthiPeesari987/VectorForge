#pragma once

#include "types.hpp"
#include "vector_store.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace vectorforge {

// Hierarchical Navigable Small World (HNSW) graph index over an external VectorStore.
// Stores only graph topology (internal row indices); raw vectors are never duplicated.
class HNSWIndex {
public:
    HNSWIndex(
        std::size_t M,
        std::size_t ef_construction,
        Metric metric,
        std::uint32_t seed = 42
    );

    void build(const VectorStore& store);

    void save(const std::string& path) const;
    void load(const std::string& path);

    std::vector<SearchResult> search(
        const VectorStore& store,
        const std::vector<float>& query,
        std::size_t k,
        std::size_t ef_search,
        std::size_t* out_dist_evals = nullptr
    ) const;

    bool is_built() const noexcept;
    std::size_t size() const noexcept;
    std::size_t dim() const noexcept;
    int max_level() const noexcept;
    std::size_t entry_point() const noexcept;
    Metric metric() const noexcept;
    std::size_t M() const noexcept;
    std::size_t ef_construction() const noexcept;
    std::uint32_t seed() const noexcept;

    int node_level(std::size_t node_idx) const;
    const std::vector<std::size_t>& neighbors(std::size_t node_idx, int layer) const;

    // Bytes used by node metadata and adjacency lists (excludes heap allocator overhead).
    std::size_t index_memory_bytes() const noexcept;

private:
    struct Node {
        int level = 0;
        std::vector<std::vector<std::size_t>> neighbors;
    };

    struct DistNode {
        float dist = 0.0f;
        std::size_t id = 0;
    };

    int sample_level(std::mt19937& rng) const;

    DistNode search_layer_greedy(
        const VectorStore& store,
        const float* query,
        float query_norm,
        std::size_t entry_point,
        float entry_dist,
        int layer,
        std::size_t* dist_evals
    ) const;

    std::vector<DistNode> search_layer(
        const VectorStore& store,
        const float* query,
        float query_norm,
        std::size_t entry_point,
        std::size_t ef,
        int layer,
        std::vector<std::uint32_t>& visited,
        std::uint32_t& stamp,
        std::size_t* dist_evals
    ) const;

    static std::vector<std::size_t> select_neighbors_simple(
        const std::vector<DistNode>& candidates,
        std::size_t max_conn
    );

    std::size_t m_;
    std::size_t m_max_;
    std::size_t m_max0_;
    std::size_t ef_construction_;
    Metric metric_;
    std::uint32_t seed_;
    double level_mult_;

    std::size_t dim_ = 0;
    std::size_t num_nodes_ = 0;
    int max_level_ = -1;
    std::size_t entry_point_ = 0;
    bool built_ = false;
    std::vector<Node> nodes_;
};

} // namespace vectorforge
