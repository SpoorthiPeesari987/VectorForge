#pragma once

#include "types.hpp"

#include <cstddef>
#include <unordered_map>
#include <vector>

namespace vectorforge {

// Stores all vectors in one contiguous row-major float buffer:
// vector at internal row index i starts at offset i * dim_.
class VectorStore {
public:
    explicit VectorStore(std::size_t dim);

    void add(VectorId id, const std::vector<float>& values);

    const float* get_pointer(std::size_t index) const;
    VectorId id_at(std::size_t index) const;

    std::size_t size() const noexcept;
    std::size_t dim() const noexcept;

    // Bytes used by the contiguous float buffer (excludes ID mapping metadata).
    std::size_t memory_bytes() const noexcept;

private:
    std::size_t dim_;
    std::vector<float> data_;
    std::vector<VectorId> ids_;
    std::unordered_map<VectorId, std::size_t> id_to_index_;
};

} // namespace vectorforge
