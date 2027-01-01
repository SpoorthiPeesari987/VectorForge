#include "hnsw_index.hpp"

#include "distance.hpp"
#include "io_utils.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <unordered_set>

namespace vectorforge {
namespace {

constexpr char kHNSWMagic[4] = {'V', 'F', 'H', 'N'};
constexpr std::uint32_t kHNSWVersion = 1;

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

// Internal navigation distance where smaller is always better.
float nav_distance(
    const float* query,
    float query_norm,
    const VectorStore& store,
    std::size_t node_idx,
    std::size_t dim,
    Metric metric
) {
    const float* vec = store.get_pointer(node_idx);
    switch (metric) {
        case Metric::L2:
            return l2_squared(query, vec, dim);
        case Metric::Cosine:
            // cosine_with_norms returns 0.0f for zero vectors -> 1.0f distance, no NaN.
            return 1.0f - cosine_with_norms(query, query_norm, vec, store.norm_at(node_idx), dim);
        case Metric::DotProduct:
            return -dot_product(query, vec, dim);
    }
    throw std::invalid_argument("Unsupported metric");
}

float exact_score(
    const float* query,
    float query_norm,
    const VectorStore& store,
    std::size_t node_idx,
    std::size_t dim,
    Metric metric
) {
    const float* vec = store.get_pointer(node_idx);
    switch (metric) {
        case Metric::L2:
            return euclidean_distance(query, vec, dim);
        case Metric::Cosine:
            return cosine_with_norms(query, query_norm, vec, store.norm_at(node_idx), dim);
        case Metric::DotProduct:
            return dot_product(query, vec, dim);
    }
    throw std::invalid_argument("Unsupported metric");
}

// Incrementing a generation stamp marks visited nodes in O(1) per query without
// zeroing the entire visited vector on every search.
void advance_stamp(std::vector<std::uint32_t>& visited, std::uint32_t& stamp) {
    ++stamp;
    if (stamp == 0) {
        std::fill(visited.begin(), visited.end(), 0);
        stamp = 1;
    }
}

} // namespace

HNSWIndex::HNSWIndex(
    std::size_t M,
    std::size_t ef_construction,
    Metric metric,
    std::uint32_t seed
)
    : m_(M),
      m_max_(M),
      m_max0_(2 * M),
      ef_construction_(ef_construction),
      metric_(metric),
      seed_(seed),
      level_mult_(0.0) {
    if (m_ < 2) {
        throw std::invalid_argument("M must be at least 2");
    }
    if (ef_construction_ == 0) {
        throw std::invalid_argument("ef_construction must be at least 1");
    }
    if (metric_ != Metric::L2 && metric_ != Metric::Cosine && metric_ != Metric::DotProduct) {
        throw std::invalid_argument("Unsupported metric");
    }
    level_mult_ = 1.0 / std::log(static_cast<double>(m_));
}

int HNSWIndex::sample_level(std::mt19937& rng) const {
    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    // Clamp u away from 0.0 so -log(u) never becomes +infinity.
    const double u = std::max(uniform(rng), 1e-9);
    return static_cast<int>(-std::log(u) * level_mult_);
}

HNSWIndex::DistNode HNSWIndex::search_layer_greedy(
    const VectorStore& store,
    const float* query,
    float query_norm,
    std::size_t entry_point,
    float entry_dist,
    int layer,
    std::size_t* dist_evals
) const {
    std::size_t curr = entry_point;
    float curr_dist = entry_dist;

    // Upper layers act like express lanes (ef = 1): walk greedily to a local minimum.
    while (true) {
        bool improved = false;
        std::size_t best_id = curr;
        float best_dist = curr_dist;

        for (std::size_t neighbor : nodes_[curr].neighbors[static_cast<std::size_t>(layer)]) {
            const float d = nav_distance(query, query_norm, store, neighbor, dim_, metric_);
            if (dist_evals != nullptr) {
                ++(*dist_evals);
            }
            if (d < best_dist) {
                best_dist = d;
                best_id = neighbor;
                improved = true;
            }
        }

        if (!improved) {
            break;
        }
        curr = best_id;
        curr_dist = best_dist;
    }

    return DistNode{curr_dist, curr};
}

std::vector<HNSWIndex::DistNode> HNSWIndex::search_layer(
    const VectorStore& store,
    const float* query,
    float query_norm,
    std::size_t entry_point,
    std::size_t ef,
    int layer,
    std::vector<std::uint32_t>& visited,
    std::uint32_t& stamp,
    std::size_t* dist_evals
) const {
    struct MinDist {
        bool operator()(const DistNode& a, const DistNode& b) const {
            if (a.dist != b.dist) {
                return a.dist > b.dist;
            }
            return a.id > b.id;
        }
    };

    struct MaxDist {
        bool operator()(const DistNode& a, const DistNode& b) const {
            if (a.dist != b.dist) {
                return a.dist < b.dist;
            }
            return a.id < b.id;
        }
    };

    advance_stamp(visited, stamp);
    visited[entry_point] = stamp;

    const float entry_dist = nav_distance(query, query_norm, store, entry_point, dim_, metric_);
    if (dist_evals != nullptr) {
        ++(*dist_evals);
    }

    std::priority_queue<DistNode, std::vector<DistNode>, MinDist> candidates;
    std::priority_queue<DistNode, std::vector<DistNode>, MaxDist> results;

    candidates.push(DistNode{entry_dist, entry_point});
    results.push(DistNode{entry_dist, entry_point});

    while (!candidates.empty()) {
        const DistNode curr = candidates.top();
        candidates.pop();

        // Since candidates is a min-heap and results is capped at ef, once the closest
        // unexpanded node is worse than our worst retained result we can stop.
        if (results.size() >= ef && curr.dist > results.top().dist) {
            break;
        }

        for (std::size_t neighbor : nodes_[curr.id].neighbors[static_cast<std::size_t>(layer)]) {
            if (visited[neighbor] == stamp) {
                continue;
            }
            visited[neighbor] = stamp;

            const float d = nav_distance(query, query_norm, store, neighbor, dim_, metric_);
            if (dist_evals != nullptr) {
                ++(*dist_evals);
            }

            if (results.size() < ef || d < results.top().dist) {
                candidates.push(DistNode{d, neighbor});
                results.push(DistNode{d, neighbor});
                if (results.size() > ef) {
                    results.pop();
                }
            }
        }
    }

    std::vector<DistNode> out;
    out.reserve(results.size());
    while (!results.empty()) {
        out.push_back(results.top());
        results.pop();
    }
    std::reverse(out.begin(), out.end());
    return out;
}

std::vector<std::size_t> HNSWIndex::select_neighbors_simple(
    const std::vector<DistNode>& candidates,
    std::size_t max_conn
) {
    // Baseline closest-first selection; HNSW's diversity heuristic (Algorithm 4)
    // can replace this later to keep long-range bridges in clustered datasets.
    std::vector<DistNode> sorted = candidates;
    std::sort(sorted.begin(), sorted.end(), [](const DistNode& a, const DistNode& b) {
        if (a.dist != b.dist) {
            return a.dist < b.dist;
        }
        return a.id < b.id;
    });

    std::vector<std::size_t> selected;
    selected.reserve(std::min(max_conn, sorted.size()));

    for (const DistNode& c : sorted) {
        if (selected.size() >= max_conn) {
            break;
        }
        if (std::find(selected.begin(), selected.end(), c.id) == selected.end()) {
            selected.push_back(c.id);
        }
    }
    return selected;
}

void HNSWIndex::build(const VectorStore& store) {
    if (store.size() == 0) {
        throw std::invalid_argument("Cannot build HNSWIndex on an empty store");
    }

    nodes_.clear();
    dim_ = store.dim();
    num_nodes_ = store.size();
    max_level_ = -1;
    entry_point_ = 0;
    built_ = false;

    nodes_.resize(num_nodes_);
    std::mt19937 rng(seed_);
    std::vector<std::uint32_t> visited(num_nodes_, 0);
    std::uint32_t stamp = 0;

    for (std::size_t idx = 0; idx < num_nodes_; ++idx) {
        const int level = sample_level(rng);
        nodes_[idx].level = level;
        nodes_[idx].neighbors.resize(static_cast<std::size_t>(level) + 1);

        if (idx == 0) {
            entry_point_ = 0;
            max_level_ = level;
            continue;
        }

        const float* vec_ptr = store.get_pointer(idx);
        const float vec_norm = (metric_ == Metric::Cosine) ? store.norm_at(idx) : 0.0f;
        std::size_t curr = entry_point_;
        float curr_dist = nav_distance(vec_ptr, vec_norm, store, curr, dim_, metric_);

        for (int l = max_level_; l > level; --l) {
            const DistNode closest =
                search_layer_greedy(store, vec_ptr, vec_norm, curr, curr_dist, l, nullptr);
            curr = closest.id;
            curr_dist = closest.dist;
        }

        const int top_connect_layer = std::min(level, max_level_);
        for (int l = top_connect_layer; l >= 0; --l) {
            // Layer 0 holds every node, so allowing 2*M edges reduces dead ends during recall search.
            const std::size_t max_conn = (l == 0) ? m_max0_ : m_max_;
            const std::vector<DistNode> candidates = search_layer(
                store,
                vec_ptr,
                vec_norm,
                curr,
                ef_construction_,
                l,
                visited,
                stamp,
                nullptr
            );

            if (!candidates.empty()) {
                curr = candidates.front().id;
                curr_dist = candidates.front().dist;
            }

            std::vector<std::size_t> selected = select_neighbors_simple(candidates, max_conn);
            auto& my_neighbors = nodes_[idx].neighbors[static_cast<std::size_t>(l)];
            my_neighbors.reserve(selected.size());
            for (std::size_t nb : selected) {
                if (nb != idx) {
                    my_neighbors.push_back(nb);
                }
            }

            for (std::size_t nb : my_neighbors) {
                auto& nb_list = nodes_[nb].neighbors[static_cast<std::size_t>(l)];
                if (std::find(nb_list.begin(), nb_list.end(), idx) == nb_list.end()) {
                    nb_list.push_back(idx);
                }

                if (nb_list.size() > max_conn) {
                    const float* nb_ptr = store.get_pointer(nb);
                    const float nb_norm = (metric_ == Metric::Cosine) ? store.norm_at(nb) : 0.0f;
                    std::vector<DistNode> nb_candidates;
                    nb_candidates.reserve(nb_list.size());
                    for (std::size_t other : nb_list) {
                        if (other == nb) {
                            continue;
                        }
                        nb_candidates.push_back(DistNode{
                            nav_distance(nb_ptr, nb_norm, store, other, dim_, metric_),
                            other
                        });
                    }
                    nb_list = select_neighbors_simple(nb_candidates, max_conn);
                }
            }
        }

        if (level > max_level_) {
            entry_point_ = idx;
            max_level_ = level;
        }
    }

    built_ = true;
}

void HNSWIndex::save(const std::string& path) const {
    if (!built_) {
        throw std::logic_error("Cannot save an unbuilt HNSWIndex");
    }

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("Failed to open HNSWIndex file for writing: " + path);
    }

    io::write_magic(out, kHNSWMagic);
    io::write_pod<std::uint32_t>(out, kHNSWVersion, "HNSW version");
    io::write_pod<std::uint8_t>(out, io::metric_to_u8(metric_), "HNSW metric");
    io::write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(m_), "HNSW M");
    io::write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(ef_construction_), "HNSW ef_construction");
    io::write_pod<std::uint32_t>(out, seed_, "HNSW seed");
    io::write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(dim_), "HNSW dim");
    io::write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(num_nodes_), "HNSW num_nodes");
    io::write_pod<std::int32_t>(out, static_cast<std::int32_t>(max_level_), "HNSW max_level");
    io::write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(entry_point_), "HNSW entry_point");

    for (const Node& node : nodes_) {
        io::write_pod<std::int32_t>(out, static_cast<std::int32_t>(node.level), "HNSW node level");
        for (int l = 0; l <= node.level; ++l) {
            const auto& list = node.neighbors[static_cast<std::size_t>(l)];
            io::write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(list.size()), "HNSW degree");
            for (std::size_t nb : list) {
                io::write_pod<std::uint64_t>(out, static_cast<std::uint64_t>(nb), "HNSW neighbor");
            }
        }
    }

    out.flush();
    if (!out) {
        throw std::runtime_error("Failed to flush HNSWIndex file: " + path);
    }
}

void HNSWIndex::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open HNSWIndex file for reading: " + path);
    }

    // Fail-closed load: validate everything into temporaries before mutating *this.
    io::verify_magic(in, kHNSWMagic, path);
    const std::uint32_t version = io::read_pod<std::uint32_t>(in, "HNSW version");
    if (version != kHNSWVersion) {
        throw std::runtime_error("Unsupported HNSWIndex version in " + path);
    }

    const Metric new_metric = io::u8_to_metric(io::read_pod<std::uint8_t>(in, "HNSW metric"));
    const std::uint64_t m_u64 = io::read_pod<std::uint64_t>(in, "HNSW M");
    const std::uint64_t ef_c_u64 = io::read_pod<std::uint64_t>(in, "HNSW ef_construction");
    const std::uint32_t new_seed = io::read_pod<std::uint32_t>(in, "HNSW seed");
    const std::uint64_t dim_u64 = io::read_pod<std::uint64_t>(in, "HNSW dim");
    const std::uint64_t num_nodes_u64 = io::read_pod<std::uint64_t>(in, "HNSW num_nodes");
    const std::int32_t new_max_level = io::read_pod<std::int32_t>(in, "HNSW max_level");
    const std::uint64_t entry_u64 = io::read_pod<std::uint64_t>(in, "HNSW entry_point");

    if (m_u64 < 2 || ef_c_u64 == 0 || dim_u64 == 0 || num_nodes_u64 == 0) {
        throw std::runtime_error("Invalid hyperparameter in HNSWIndex file: " + path);
    }
    if (new_max_level < 0 || entry_u64 >= num_nodes_u64) {
        throw std::runtime_error("Invalid entry point or max_level in HNSWIndex file: " + path);
    }

    const std::size_t new_m = static_cast<std::size_t>(m_u64);
    const std::size_t new_m_max = new_m;
    const std::size_t new_m_max0 = 2 * new_m;
    const std::size_t new_ef_c = static_cast<std::size_t>(ef_c_u64);
    const std::size_t new_dim = static_cast<std::size_t>(dim_u64);
    const std::size_t new_num_nodes = static_cast<std::size_t>(num_nodes_u64);
    const std::size_t new_entry = static_cast<std::size_t>(entry_u64);

    std::vector<Node> new_nodes(new_num_nodes);
    int observed_max_level = -1;

    for (std::size_t i = 0; i < new_num_nodes; ++i) {
        const std::int32_t level = io::read_pod<std::int32_t>(in, "HNSW node level");
        if (level < 0 || level > new_max_level) {
            throw std::runtime_error("Invalid node level in HNSWIndex file: " + path);
        }
        observed_max_level = std::max(observed_max_level, static_cast<int>(level));

        Node node;
        node.level = static_cast<int>(level);
        node.neighbors.resize(static_cast<std::size_t>(level) + 1);

        for (int l = 0; l <= level; ++l) {
            const std::size_t max_conn = (l == 0) ? new_m_max0 : new_m_max;
            const std::uint32_t deg = io::read_pod<std::uint32_t>(in, "HNSW degree");
            if (static_cast<std::size_t>(deg) > max_conn) {
                throw std::runtime_error("Node degree exceeds cap in HNSWIndex file: " + path);
            }

            auto& list = node.neighbors[static_cast<std::size_t>(l)];
            list.resize(deg);
            std::unordered_set<std::size_t> seen;
            seen.reserve(deg);

            for (std::uint32_t e = 0; e < deg; ++e) {
                const std::uint64_t nb_u64 = io::read_pod<std::uint64_t>(in, "HNSW neighbor");
                if (nb_u64 >= new_num_nodes) {
                    throw std::runtime_error("Out-of-range neighbor in HNSWIndex file: " + path);
                }
                const std::size_t nb = static_cast<std::size_t>(nb_u64);
                if (nb == i || !seen.insert(nb).second) {
                    throw std::runtime_error("Invalid self-loop or duplicate edge in HNSWIndex file: " + path);
                }
                list[e] = nb;
            }
        }
        new_nodes[i] = std::move(node);
    }

    if (observed_max_level != new_max_level || new_nodes[new_entry].level != new_max_level) {
        throw std::runtime_error("Inconsistent max_level/entry_point in HNSWIndex file: " + path);
    }

    for (std::size_t i = 0; i < new_num_nodes; ++i) {
        for (int l = 0; l <= new_nodes[i].level; ++l) {
            for (std::size_t nb : new_nodes[i].neighbors[static_cast<std::size_t>(l)]) {
                if (new_nodes[nb].level < l) {
                    throw std::runtime_error("Edge targets node missing layer in HNSWIndex file: " + path);
                }
            }
        }
    }

    m_ = new_m;
    m_max_ = new_m_max;
    m_max0_ = new_m_max0;
    ef_construction_ = new_ef_c;
    metric_ = new_metric;
    seed_ = new_seed;
    level_mult_ = 1.0 / std::log(static_cast<double>(new_m));
    dim_ = new_dim;
    num_nodes_ = new_num_nodes;
    max_level_ = new_max_level;
    entry_point_ = new_entry;
    nodes_.swap(new_nodes);
    built_ = true;
}

std::vector<SearchResult> HNSWIndex::search(
    const VectorStore& store,
    const std::vector<float>& query,
    std::size_t k,
    std::size_t ef_search,
    std::size_t* out_dist_evals
) const {
    if (!built_) {
        throw std::logic_error("HNSWIndex must be built before searching");
    }
    if (store.dim() != dim_) {
        throw std::invalid_argument("Store dimension does not match index dimension");
    }
    if (store.size() != num_nodes_) {
        throw std::invalid_argument("Store size does not match index size");
    }
    if (query.size() != dim_) {
        throw std::invalid_argument("Query dimension does not match index dimension");
    }
    if (ef_search == 0) {
        throw std::invalid_argument("ef_search must be at least 1");
    }
    if (out_dist_evals != nullptr) {
        *out_dist_evals = 0;
    }
    if (k == 0) {
        return {};
    }

    const float* query_ptr = query.data();
    const float query_norm = (metric_ == Metric::Cosine) ? l2_norm(query_ptr, dim_) : 0.0f;
    std::size_t dist_evals = 0;
    std::size_t curr = entry_point_;
    float curr_dist = nav_distance(query_ptr, query_norm, store, curr, dim_, metric_);
    ++dist_evals;

    for (int l = max_level_; l >= 1; --l) {
        const DistNode closest =
            search_layer_greedy(store, query_ptr, query_norm, curr, curr_dist, l, &dist_evals);
        curr = closest.id;
        curr_dist = closest.dist;
    }

    // Local visited array keeps search() const and thread-safe without mutable state.
    std::vector<std::uint32_t> visited(num_nodes_, 0);
    std::uint32_t stamp = 0;
    const std::size_t effective_ef = std::max(ef_search, k);

    const std::vector<DistNode> candidates = search_layer(
        store,
        query_ptr,
        query_norm,
        curr,
        effective_ef,
        0,
        visited,
        stamp,
        &dist_evals
    );

    if (out_dist_evals != nullptr) {
        *out_dist_evals = dist_evals;
    }

    // Recompute exact Metric scores to avoid drift (e.g., 1 - (1 - cos)) and match Day 1.
    std::vector<SearchResult> results;
    results.reserve(candidates.size());
    for (const DistNode& c : candidates) {
        const float score = exact_score(query_ptr, query_norm, store, c.id, dim_, metric_);
        results.push_back(SearchResult{store.id_at(c.id), score});
    }

    std::sort(results.begin(), results.end(), [this](const SearchResult& a, const SearchResult& b) {
        return is_better(a, b, metric_);
    });

    const std::size_t limit = std::min(k, std::min(num_nodes_, results.size()));
    results.resize(limit);
    return results;
}

bool HNSWIndex::is_built() const noexcept {
    return built_;
}

std::size_t HNSWIndex::size() const noexcept {
    return num_nodes_;
}

std::size_t HNSWIndex::dim() const noexcept {
    return dim_;
}

int HNSWIndex::max_level() const noexcept {
    return max_level_;
}

std::size_t HNSWIndex::entry_point() const noexcept {
    return entry_point_;
}

Metric HNSWIndex::metric() const noexcept {
    return metric_;
}

std::size_t HNSWIndex::M() const noexcept {
    return m_;
}

std::size_t HNSWIndex::ef_construction() const noexcept {
    return ef_construction_;
}

std::uint32_t HNSWIndex::seed() const noexcept {
    return seed_;
}

int HNSWIndex::node_level(std::size_t node_idx) const {
    if (node_idx >= nodes_.size()) {
        throw std::out_of_range("Node index out of range");
    }
    return nodes_[node_idx].level;
}

const std::vector<std::size_t>& HNSWIndex::neighbors(std::size_t node_idx, int layer) const {
    if (node_idx >= nodes_.size()) {
        throw std::out_of_range("Node index out of range");
    }
    if (layer < 0 || static_cast<std::size_t>(layer) >= nodes_[node_idx].neighbors.size()) {
        throw std::out_of_range("Layer out of range for node");
    }
    return nodes_[node_idx].neighbors[static_cast<std::size_t>(layer)];
}

std::size_t HNSWIndex::index_memory_bytes() const noexcept {
    std::size_t bytes = nodes_.size() * sizeof(Node);
    for (const Node& node : nodes_) {
        for (const auto& list : node.neighbors) {
            bytes += sizeof(std::vector<std::size_t>) + list.size() * sizeof(std::size_t);
        }
    }
    return bytes;
}

} // namespace vectorforge
