#include "brute_force.hpp"

#include "distance.hpp"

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
    // Deterministic tie-breaking: smaller VectorId wins.
    return a.id < b.id;
}

float compute_scan_score(
    const float* query,
    float query_norm,
    const VectorStore& store,
    std::size_t index,
    std::size_t dim,
    Metric metric
) {
    const float* vec = store.get_pointer(index);
    switch (metric) {
        case Metric::Cosine:
            return cosine_with_norms(query, query_norm, vec, store.norm_at(index), dim);
        case Metric::DotProduct:
            return dot_product(query, vec, dim);
        case Metric::L2:
            // Compare squared distances during the scan because sqrt is strictly monotonic.
            return l2_squared(query, vec, dim);
    }
    throw std::invalid_argument("Unsupported metric");
}

struct WorstOnTop {
    Metric metric;

    // std::priority_queue is a max-heap over this comparator, so returning true when
    // 'a' is better than 'b' pushes the worst candidate among the Top-K to top().
    bool operator()(const SearchResult& a, const SearchResult& b) const {
        return is_better(a, b, metric);
    }
};

} // namespace

std::vector<SearchResult> search_exact(
    const VectorStore& store,
    const std::vector<float>& query,
    std::size_t k,
    Metric metric
) {
    const std::size_t dim = store.dim();
    if (query.size() != dim) {
        throw std::invalid_argument("Query dimension does not match store dimension");
    }
    if (k == 0 || store.size() == 0) {
        return {};
    }

    const std::size_t top_k = std::min(k, store.size());
    std::priority_queue<SearchResult, std::vector<SearchResult>, WorstOnTop> heap{
        WorstOnTop{metric}
    };

    const float* query_ptr = query.data();
    const float query_norm = (metric == Metric::Cosine) ? l2_norm(query_ptr, dim) : 0.0f;
    for (std::size_t i = 0; i < store.size(); ++i) {
        const float score = compute_scan_score(query_ptr, query_norm, store, i, dim, metric);
        const SearchResult candidate{store.id_at(i), score};

        if (heap.size() < top_k) {
            heap.push(candidate);
        } else if (is_better(candidate, heap.top(), metric)) {
            heap.pop();
            heap.push(candidate);
        }
    }

    std::vector<SearchResult> results;
    results.reserve(heap.size());
    while (!heap.empty()) {
        results.push_back(heap.top());
        heap.pop();
    }
    // Heap pops worst-to-best, so reverse to return best-first.
    std::reverse(results.begin(), results.end());

    if (metric == Metric::L2) {
        for (SearchResult& r : results) {
            r.score = std::sqrt(r.score);
        }
    }

    return results;
}

} // namespace vectorforge
