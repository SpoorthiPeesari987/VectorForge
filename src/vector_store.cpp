#include "vector_store.hpp"

#include "distance.hpp"
#include "io_utils.hpp"

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <unordered_set>

namespace vectorforge {
namespace {

constexpr char kStoreMagic[4] = {'V', 'F', 'V', 'S'};
constexpr std::uint32_t kStoreVersion = 1;

} // namespace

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
    const float norm = l2_norm(values.data(), dim_);
    data_.insert(data_.end(), values.begin(), values.end());
    norms_.push_back(norm);
    ids_.push_back(id);
    id_to_index_.emplace(id, index);
}

void VectorStore::add_batch(
    const std::vector<VectorId>& ids,
    const std::vector<float>& flat_vectors,
    std::size_t count
) {
    std::size_t expected_floats = 0;
    if (!io::checked_mul(count, dim_, expected_floats)) {
        throw std::invalid_argument("Batch size overflows element count");
    }
    if (ids.size() != count) {
        throw std::invalid_argument("Batch ids size does not match count");
    }
    if (flat_vectors.size() != expected_floats) {
        throw std::invalid_argument("Batch vector buffer size does not match count * dim");
    }
    if (count == 0) {
        return;
    }

    // Validate all IDs before mutating store state so failed batches leave store intact.
    std::unordered_set<VectorId> batch_seen;
    batch_seen.reserve(count);
    for (VectorId id : ids) {
        if (id_to_index_.find(id) != id_to_index_.end() || !batch_seen.insert(id).second) {
            throw std::invalid_argument("Duplicate VectorId in batch");
        }
    }

    const std::size_t old_count = ids_.size();
    data_.reserve(data_.size() + expected_floats);
    norms_.reserve(old_count + count);
    ids_.reserve(old_count + count);
    id_to_index_.reserve(old_count + count);

    data_.insert(data_.end(), flat_vectors.begin(), flat_vectors.end());
    for (std::size_t i = 0; i < count; ++i) {
        const float* vec = flat_vectors.data() + (i * dim_);
        norms_.push_back(l2_norm(vec, dim_));
        ids_.push_back(ids[i]);
        id_to_index_.emplace(ids[i], old_count + i);
    }
}

void VectorStore::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Failed to open VectorStore file for writing: " + path);
    }

    io::write_magic(out, kStoreMagic);
    io::write_pod<std::uint32_t>(out, kStoreVersion, "store version");
    io::write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(ids_.size()), "vector count");
    io::write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(dim_), "vector dimension");

    std::size_t id_bytes = 0;
    std::size_t float_bytes = 0;
    if (!io::checked_mul(ids_.size(), sizeof(VectorId), id_bytes) ||
        !io::checked_mul(data_.size(), sizeof(float), float_bytes)) {
        throw std::runtime_error("VectorStore byte size overflow");
    }

    io::write_bytes(out, ids_.data(), id_bytes, "vector IDs");
    io::write_bytes(out, data_.data(), float_bytes, "vector data");
    out.flush();
    if (!out) {
        throw std::runtime_error("Failed to flush VectorStore file: " + path);
    }
}

void VectorStore::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open VectorStore file for reading: " + path);
    }

    // Fail-closed load: validate everything into temporaries before mutating *this.
    io::verify_magic(in, kStoreMagic, path);
    const std::uint32_t version = io::read_pod<std::uint32_t>(in, "store version");
    if (version != kStoreVersion) {
        throw std::runtime_error("Unsupported VectorStore version in " + path);
    }

    const std::uint64_t count_u64 = io::read_pod<std::uint64_t>(in, "vector count");
    const std::uint64_t dim_u64 = io::read_pod<std::uint64_t>(in, "vector dimension");
    if (dim_u64 == 0) {
        throw std::runtime_error("Invalid zero dimension in VectorStore file: " + path);
    }

    const std::size_t new_count = static_cast<std::size_t>(count_u64);
    const std::size_t new_dim = static_cast<std::size_t>(dim_u64);
    std::size_t total_floats = 0;
    std::size_t id_bytes = 0;
    std::size_t float_bytes = 0;
    if (!io::checked_mul(new_count, new_dim, total_floats) ||
        !io::checked_mul(new_count, sizeof(VectorId), id_bytes) ||
        !io::checked_mul(total_floats, sizeof(float), float_bytes)) {
        throw std::runtime_error("Corrupted dimensions/count in VectorStore file: " + path);
    }

    std::vector<VectorId> new_ids(new_count);
    std::vector<float> new_data(total_floats);
    io::read_bytes(in, new_ids.data(), id_bytes, "vector IDs");
    io::read_bytes(in, new_data.data(), float_bytes, "vector data");

    std::unordered_map<VectorId, std::size_t> new_map;
    new_map.reserve(new_count);
    std::vector<float> new_norms(new_count);
    for (std::size_t i = 0; i < new_count; ++i) {
        if (!new_map.emplace(new_ids[i], i).second) {
            throw std::runtime_error("Duplicate VectorId in VectorStore file: " + path);
        }
        new_norms[i] = l2_norm(new_data.data() + (i * new_dim), new_dim);
    }

    dim_ = new_dim;
    ids_.swap(new_ids);
    data_.swap(new_data);
    norms_.swap(new_norms);
    id_to_index_.swap(new_map);
}

void VectorStore::load_raw_dataset(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open raw dataset file: " + path);
    }

    const std::uint64_t count_u64 = io::read_pod<std::uint64_t>(in, "raw dataset count");
    const std::uint64_t dim_u64 = io::read_pod<std::uint64_t>(in, "raw dataset dimension");
    if (dim_u64 == 0) {
        throw std::runtime_error("Invalid zero dimension in raw dataset: " + path);
    }

    const std::size_t new_count = static_cast<std::size_t>(count_u64);
    const std::size_t new_dim = static_cast<std::size_t>(dim_u64);
    std::size_t total_floats = 0;
    std::size_t float_bytes = 0;
    if (!io::checked_mul(new_count, new_dim, total_floats) ||
        !io::checked_mul(total_floats, sizeof(float), float_bytes)) {
        throw std::runtime_error("Corrupted dimensions/count in raw dataset: " + path);
    }

    std::vector<float> new_data(total_floats);
    io::read_bytes(in, new_data.data(), float_bytes, "raw dataset vectors");

    std::vector<VectorId> new_ids(new_count);
    std::vector<float> new_norms(new_count);
    std::unordered_map<VectorId, std::size_t> new_map;
    new_map.reserve(new_count);

    for (std::size_t i = 0; i < new_count; ++i) {
        new_ids[i] = static_cast<VectorId>(i);
        new_norms[i] = l2_norm(new_data.data() + (i * new_dim), new_dim);
        new_map.emplace(new_ids[i], i);
    }

    dim_ = new_dim;
    ids_.swap(new_ids);
    data_.swap(new_data);
    norms_.swap(new_norms);
    id_to_index_.swap(new_map);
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

float VectorStore::norm_at(std::size_t index) const {
    if (index >= norms_.size()) {
        throw std::out_of_range("Vector index out of range");
    }
    return norms_[index];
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

std::size_t VectorStore::norms_memory_bytes() const noexcept {
    return norms_.size() * sizeof(float);
}

} // namespace vectorforge
