#pragma once

#include "types.hpp"

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace vectorforge {

// Stores all vectors in one contiguous row-major float buffer:
// vector at internal row index i starts at offset i * dim_.
class VectorStore {
public:
    explicit VectorStore(std::size_t dim);

    void add(VectorId id, const std::vector<float>& values);
    void add_batch(
        const std::vector<VectorId>& ids,
        const std::vector<float>& flat_vectors,
        std::size_t count
    );

    void save(const std::string& path) const;
    void load(const std::string& path);

    // Loads [uint64_t count][uint64_t dim][count * dim float32], assigning IDs 0..count-1.
    void load_raw_dataset(const std::string& path);

    const float* get_pointer(std::size_t index) const;
    VectorId id_at(std::size_t index) const;
    float norm_at(std::size_t index) const;

    std::size_t size() const noexcept;
    std::size_t dim() const noexcept;

    // Bytes used by the contiguous float buffer (kept distinct from norms/ID metadata
    // to preserve Day 1 contract tested in test_exact.cpp).
    std::size_t memory_bytes() const noexcept;
    std::size_t norms_memory_bytes() const noexcept;

private:
    std::size_t dim_;
    std::vector<float> data_;
    std::vector<float> norms_;
    std::vector<VectorId> ids_;
    std::unordered_map<VectorId, std::size_t> id_to_index_;
};

} // namespace vectorforge
