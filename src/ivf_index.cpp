#include "ivf_index.hpp"

#include "distance.hpp"
#include "io_utils.hpp"
#include "kmeans.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <queue>
#include <stdexcept>

namespace vectorforge {
namespace {

constexpr char kIVFMagic[4] = {'V', 'F', 'I', 'F'};
constexpr std::uint32_t kIVFVersion = 1;

bool is_better(const SearchResult& a, const SearchResult& b, Metric metric) {
    if (a.score != b.score) {
        if (metric == Metric::L2) {
            return a.score < b.score;
        }
        return a.score > b.score;
    }
    // Match Day 1 brute-force deterministic tie-breaking: smaller VectorId wins.
    return a.id < b.id;
}

float compute_scan_score(
    const float* query,
    float query_norm,
    const VectorStore& store,
    std::size_t row_idx,
    std::size_t dim,
    Metric metric
) {
    const float* vec = store.get_pointer(row_idx);
    switch (metric) {
        case Metric::Cosine:
            return cosine_with_norms(query, query_norm, vec, store.norm_at(row_idx), dim);
        case Metric::DotProduct:
            return dot_product(query, vec, dim);
        case Metric::L2:
            return l2_squared(query, vec, dim);
    }
    throw std::invalid_argument("Unsupported metric");
}

struct WorstOnTop {
    Metric metric;

    bool operator()(const SearchResult& a, const SearchResult& b) const {
        return is_better(a, b, metric);
    }
};

std::vector<float> normalized_query(const std::vector<float>& query) {
    std::vector<float> out = query;
    float norm_sq = 0.0f;
    for (float v : out) {
        norm_sq += v * v;
    }
    if (norm_sq == 0.0f) {
        return out;
    }
    const float inv_norm = 1.0f / std::sqrt(norm_sq);
    for (float& v : out) {
        v *= inv_norm;
    }
    return out;
}

} // namespace

IVFIndex::IVFIndex(
    std::size_t nlist,
    Metric metric,
    std::size_t max_iters,
    std::uint32_t seed
)
    : nlist_(nlist),
      metric_(metric),
      max_iters_(max_iters),
      seed_(seed) {
    if (nlist_ == 0) {
        throw std::invalid_argument("nlist must be greater than 0");
    }
    if (max_iters_ == 0) {
        throw std::invalid_argument("max_iters must be greater than 0");
    }
}

void IVFIndex::build(const VectorStore& store) {
    KMeansResult km = run_kmeans(store, nlist_, max_iters_, seed_, metric_);

    std::vector<std::vector<std::size_t>> lists(nlist_);
    for (std::size_t i = 0; i < km.assignments.size(); ++i) {
        lists[km.assignments[i]].push_back(i);
    }

    centroids_ = std::move(km.centroids);
    inverted_lists_ = std::move(lists);
    dim_ = store.dim();
    num_vectors_ = store.size();
    built_ = true;
}

void IVFIndex::save(const std::string& path) const {
    if (!built_) {
        throw std::logic_error("Cannot save an unbuilt IVFIndex");
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Failed to open IVFIndex file for writing: " + path);
    }

    io::write_magic(out, kIVFMagic);
    io::write_pod<std::uint32_t>(out, kIVFVersion, "IVF version");
    io::write_pod<std::uint8_t>(out, io::metric_to_u8(metric_), "IVF metric");
    io::write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(nlist_), "IVF nlist");
    io::write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(dim_), "IVF dim");
    io::write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(num_vectors_), "IVF num_vectors");
    io::write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(max_iters_), "IVF max_iters");
    io::write_pod<std::uint32_t>(out, seed_, "IVF seed");

    std::size_t centroid_bytes = 0;
    if (!io::checked_mul(centroids_.size(), sizeof(float), centroid_bytes)) {
        throw std::runtime_error("IVF centroid byte size overflow");
    }
    io::write_bytes(out, centroids_.data(), centroid_bytes, "IVF centroids");

    for (const auto& list : inverted_lists_) {
        io::write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(list.size()), "IVF list len");
        for (std::size_t row_idx : list) {
            io::write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(row_idx), "IVF row index");
        }
    }

    out.flush();
    if (!out) {
        throw std::runtime_error("Failed to flush IVFIndex file: " + path);
    }
}

void IVFIndex::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open IVFIndex file for reading: " + path);
    }

    // Fail-closed load: validate everything into temporaries before mutating *this.
    io::verify_magic(in, kIVFMagic, path);
    const std::uint32_t version = io::read_pod<std::uint32_t>(in, "IVF version");
    if (version != kIVFVersion) {
        throw std::runtime_error("Unsupported IVFIndex version in " + path);
    }

    const Metric new_metric = io::u8_to_metric(io::read_pod<std::uint8_t>(in, "IVF metric"));
    const std::uint64_t nlist_u64 = io::read_pod<std::uint64_t>(in, "IVF nlist");
    const std::uint64_t dim_u64 = io::read_pod<std::uint64_t>(in, "IVF dim");
    const std::uint64_t num_vec_u64 = io::read_pod<std::uint64_t>(in, "IVF num_vectors");
    const std::uint64_t max_iters_u64 = io::read_pod<std::uint64_t>(in, "IVF max_iters");
    const std::uint32_t new_seed = io::read_pod<std::uint32_t>(in, "IVF seed");

    if (nlist_u64 == 0 || dim_u64 == 0 || num_vec_u64 == 0 || max_iters_u64 == 0) {
        throw std::runtime_error("Invalid zero header field in IVFIndex file: " + path);
    }
    if (nlist_u64 > num_vec_u64) {
        throw std::runtime_error("Invalid IVF header: nlist exceeds num_vectors in " + path);
    }

    const std::size_t new_nlist = static_cast<std::size_t>(nlist_u64);
    const std::size_t new_dim = static_cast<std::size_t>(dim_u64);
    const std::size_t new_num_vectors = static_cast<std::size_t>(num_vec_u64);
    const std::size_t new_max_iters = static_cast<std::size_t>(max_iters_u64);

    std::size_t centroid_floats = 0;
    std::size_t centroid_bytes = 0;
    if (!io::checked_mul(new_nlist, new_dim, centroid_floats) ||
        !io::checked_mul(centroid_floats, sizeof(float), centroid_bytes)) {
        throw std::runtime_error("Corrupted IVF centroid dimensions in " + path);
    }

    std::vector<float> new_centroids(centroid_floats);
    io::read_bytes(in, new_centroids.data(), centroid_bytes, "IVF centroids");

    std::vector<std::vector<std::size_t>> new_lists(new_nlist);
    std::vector<bool> seen(new_num_vectors, false);
    std::size_t total_entries = 0;

    for (std::size_t c = 0; c < new_nlist; ++c) {
        const std::uint64_t len_u64 = io::read_pod<std::uint64_t>(in, "IVF list len");
        if (len_u64 > num_vec_u64) {
            throw std::runtime_error("Corrupted IVF list length in " + path);
        }
        const std::size_t len = static_cast<std::size_t>(len_u64);
        new_lists[c].resize(len);
        for (std::size_t j = 0; j < len; ++j) {
            const std::uint64_t row_u64 = io::read_pod<std::uint64_t>(in, "IVF row index");
            if (row_u64 >= num_vec_u64) {
                throw std::runtime_error("Out-of-range row index in IVFIndex file: " + path);
            }
            const std::size_t row = static_cast<std::size_t>(row_u64);
            if (seen[row]) {
                throw std::runtime_error("Duplicate row index in IVFIndex file: " + path);
            }
            seen[row] = true;
            new_lists[c][j] = row;
        }
        total_entries += len;
    }

    if (total_entries != new_num_vectors) {
        throw std::runtime_error("IVF list entry count mismatch in " + path);
    }

    nlist_ = new_nlist;
    metric_ = new_metric;
    max_iters_ = new_max_iters;
    seed_ = new_seed;
    dim_ = new_dim;
    num_vectors_ = new_num_vectors;
    centroids_.swap(new_centroids);
    inverted_lists_.swap(new_lists);
    built_ = true;
}

std::vector<SearchResult> IVFIndex::search(
    const VectorStore& store,
    const std::vector<float>& query,
    std::size_t k,
    std::size_t nprobe,
    std::size_t* vectors_scanned
) const {
    if (!built_) {
        throw std::logic_error("IVFIndex must be built before searching");
    }
    if (store.dim() != dim_) {
        throw std::invalid_argument("Store dimension does not match index dimension");
    }
    if (store.size() != num_vectors_) {
        throw std::invalid_argument("Store size does not match index size");
    }
    if (query.size() != dim_) {
        throw std::invalid_argument("Query dimension does not match index dimension");
    }
    if (nprobe == 0) {
        throw std::invalid_argument("nprobe must be at least 1");
    }
    if (vectors_scanned != nullptr) {
        *vectors_scanned = 0;
    }
    if (k == 0 || store.size() == 0) {
        return {};
    }

    const std::size_t probes = std::min(nprobe, nlist_);

    // Step 1: coarse search over centroids using the same metric family as K-Means.
    std::vector<float> coarse_query_buf;
    const float* coarse_query_ptr = query.data();
    if (metric_ == Metric::Cosine) {
        coarse_query_buf = normalized_query(query);
        coarse_query_ptr = coarse_query_buf.data();
    }

    std::vector<SearchResult> centroid_scores;
    centroid_scores.reserve(nlist_);
    for (std::size_t c = 0; c < nlist_; ++c) {
        const float* centroid_ptr = centroids_.data() + (c * dim_);
        const float score = (metric_ == Metric::Cosine)
            ? cosine_similarity(coarse_query_ptr, centroid_ptr, dim_)
            : l2_squared(coarse_query_ptr, centroid_ptr, dim_);
        centroid_scores.push_back(SearchResult{static_cast<VectorId>(c), score});
    }

    const Metric coarse_metric = (metric_ == Metric::Cosine) ? Metric::Cosine : Metric::L2;
    std::partial_sort(
        centroid_scores.begin(),
        centroid_scores.begin() + static_cast<std::ptrdiff_t>(probes),
        centroid_scores.end(),
        [coarse_metric](const SearchResult& a, const SearchResult& b) {
            return is_better(a, b, coarse_metric);
        }
    );

    // Step 2: fine search across only the selected inverted lists.
    // When nprobe == nlist, every row index is visited once, matching brute force exactly.
    std::priority_queue<SearchResult, std::vector<SearchResult>, WorstOnTop> heap{
        WorstOnTop{metric_}
    };

    const float* query_ptr = query.data();
    const float query_norm = (metric_ == Metric::Cosine) ? l2_norm(query_ptr, dim_) : 0.0f;
    std::size_t scanned = 0;

    for (std::size_t p = 0; p < probes; ++p) {
        const std::size_t list_idx = static_cast<std::size_t>(centroid_scores[p].id);
        for (std::size_t row_idx : inverted_lists_[list_idx]) {
            const float score = compute_scan_score(query_ptr, query_norm, store, row_idx, dim_, metric_);
            const SearchResult candidate{store.id_at(row_idx), score};
            scanned++;

            if (heap.size() < k) {
                heap.push(candidate);
            } else if (is_better(candidate, heap.top(), metric_)) {
                heap.pop();
                heap.push(candidate);
            }
        }
    }

    if (vectors_scanned != nullptr) {
        *vectors_scanned = scanned;
    }

    std::vector<SearchResult> results;
    results.reserve(heap.size());
    while (!heap.empty()) {
        results.push_back(heap.top());
        heap.pop();
    }
    std::reverse(results.begin(), results.end());

    if (metric_ == Metric::L2) {
        for (SearchResult& r : results) {
            r.score = std::sqrt(r.score);
        }
    }

    return results;
}

bool IVFIndex::is_built() const noexcept {
    return built_;
}

std::size_t IVFIndex::nlist() const noexcept {
    return nlist_;
}

std::size_t IVFIndex::dim() const noexcept {
    return dim_;
}

std::size_t IVFIndex::num_vectors() const noexcept {
    return num_vectors_;
}

std::size_t IVFIndex::max_iters() const noexcept {
    return max_iters_;
}

std::uint32_t IVFIndex::seed() const noexcept {
    return seed_;
}

Metric IVFIndex::metric() const noexcept {
    return metric_;
}

std::vector<std::size_t> IVFIndex::list_sizes() const {
    std::vector<std::size_t> sizes;
    sizes.reserve(inverted_lists_.size());
    for (const auto& list : inverted_lists_) {
        sizes.push_back(list.size());
    }
    return sizes;
}

std::size_t IVFIndex::index_memory_bytes() const noexcept {
    std::size_t bytes = centroids_.size() * sizeof(float);
    for (const auto& list : inverted_lists_) {
        bytes += sizeof(std::vector<std::size_t>) + list.size() * sizeof(std::size_t);
    }
    return bytes;
}

} // namespace vectorforge
