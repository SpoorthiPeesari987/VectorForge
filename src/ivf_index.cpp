#include "ivf_index.hpp"

#include "distance.hpp"
#include "kmeans.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <stdexcept>

namespace vectorforge {
namespace {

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
    const float* vec,
    std::size_t dim,
    Metric metric
) {
    switch (metric) {
        case Metric::Cosine:
            return cosine_similarity(query, vec, dim);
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
    std::size_t scanned = 0;

    for (std::size_t p = 0; p < probes; ++p) {
        const std::size_t list_idx = static_cast<std::size_t>(centroid_scores[p].id);
        for (std::size_t row_idx : inverted_lists_[list_idx]) {
            const float score = compute_scan_score(query_ptr, store.get_pointer(row_idx), dim_, metric_);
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
