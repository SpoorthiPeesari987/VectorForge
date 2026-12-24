#include "vector_store.hpp"

#include <stdexcept>

namespace vectorforge {

VectorStore::VectorStore(std::size_t dim) : dim_(dim) {
    if (dim_ == 0) {
        throw std::invalid_argument("Vector dimension must be greater than 0");
    }
}

void VectorStore::add(VectorId id, const std::vector<float>& values) {
    if (values.size() != dim_) {
        throw std::invalid_argument("Vector dimension does not match store dimension");
    }
    if (id_to_index_.find(id) != id_to_index_.end()) {
        throw std::invalid_argument("Duplicate VectorId");
    }

    const std::size_t index = ids_.size();
    data_.insert(data_.end(), values.begin(), values.end());
    ids_.push_back(id);
    id_to_index_.emplace(id, index);
}

const float* VectorStore::get_pointer(std::size_t index) const {
    if (index >= ids_.size()) {
        throw std::out_of_range("Vector index out of range");
    }
    return data_.data() + (index * dim_);
}

VectorId VectorStore::id_at(std::size_t index) const {
    if (index >= ids_.size()) {
        throw std::out_of_range("Vector index out of range");
    }
    return ids_[index];
}

std::size_t VectorStore::size() const noexcept {
    return ids_.size();
}

std::size_t VectorStore::dim() const noexcept {
    return dim_;
}

std::size_t VectorStore::memory_bytes() const noexcept {
    return data_.size() * sizeof(float);
}

} // namespace vectorforge
