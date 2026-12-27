#include "brute_force.hpp"
#include "hnsw_index.hpp"
#include "ivf_index.hpp"
#include "types.hpp"
#include "vector_store.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>

using vectorforge::HNSWIndex;
using vectorforge::IVFIndex;
using vectorforge::Metric;
using vectorforge::SearchResult;
using vectorforge::VectorId;
using vectorforge::VectorStore;

namespace {

template <typename ExceptionType, typename Fn>
void assert_throws(Fn&& fn) {
    bool threw = false;
    try {
        fn();
    } catch (const ExceptionType&) {
        threw = true;
    }
    assert(threw);
}

double recall_at_k(
    const std::vector<SearchResult>& exact,
    const std::vector<SearchResult>& approx,
    std::size_t k
) {
    if (k == 0) {
        return 1.0;
    }
    std::unordered_set<VectorId> exact_ids;
    const std::size_t exact_limit = std::min(k, exact.size());
    for (std::size_t i = 0; i < exact_limit; ++i) {
        exact_ids.insert(exact[i].id);
    }

    std::size_t hits = 0;
    const std::size_t approx_limit = std::min(k, approx.size());
    for (std::size_t i = 0; i < approx_limit; ++i) {
        if (exact_ids.find(approx[i].id) != exact_ids.end()) {
            ++hits;
        }
    }
    return static_cast<double>(hits) / static_cast<double>(k);
}

void assert_graph_invariants(const HNSWIndex& index) {
    assert(index.is_built());
    assert(index.size() > 0);
    assert(index.entry_point() < index.size());
    assert(index.index_memory_bytes() > 0);

    int observed_max_level = -1;
    const std::size_t m = index.M();

    for (std::size_t i = 0; i < index.size(); ++i) {
        const int level = index.node_level(i);
        assert(level >= 0);
        observed_max_level = std::max(observed_max_level, level);

        for (int l = 0; l <= level; ++l) {
            const std::size_t max_conn = (l == 0) ? (2 * m) : m;
            const auto& nbs = index.neighbors(i, l);
            assert(nbs.size() <= max_conn);

            std::unordered_set<std::size_t> seen;
            for (std::size_t nb : nbs) {
                assert(nb < index.size());
                assert(nb != i);
                assert(index.node_level(nb) >= l);
                assert(seen.insert(nb).second);
            }
        }
    }

    assert(observed_max_level == index.max_level());
    assert(index.node_level(index.entry_point()) == index.max_level());
}

void test_invalid_inputs_and_edge_cases() {
    assert_throws<std::invalid_argument>([] { HNSWIndex bad(0, 16, Metric::L2); });
    assert_throws<std::invalid_argument>([] { HNSWIndex bad(1, 16, Metric::L2); });
    assert_throws<std::invalid_argument>([] { HNSWIndex bad(4, 0, Metric::L2); });

    VectorStore empty(4);
    HNSWIndex index(4, 16, Metric::L2, 7);
    assert(!index.is_built());
    assert_throws<std::invalid_argument>([&] { index.build(empty); });

    VectorStore store(4);
    store.add(1, {1.0f, 0.0f, 0.0f, 0.0f});
    store.add(2, {0.0f, 1.0f, 0.0f, 0.0f});
    store.add(3, {0.0f, 0.0f, 1.0f, 0.0f});

    assert_throws<std::logic_error>([&] {
        (void)index.search(store, {1.0f, 0.0f, 0.0f, 0.0f}, 1, 8);
    });

    index.build(store);
    assert(index.is_built());
    assert(index.size() == 3);
    assert(index.dim() == 4);
    assert(index.M() == 4);
    assert(index.ef_construction() == 16);
    assert(index.metric() == Metric::L2);
    assert_graph_invariants(index);

    assert_throws<std::invalid_argument>([&] {
        (void)index.search(store, {1.0f, 0.0f, 0.0f, 0.0f}, 1, 0);
    });
    assert_throws<std::invalid_argument>([&] {
        (void)index.search(store, {1.0f, 0.0f}, 1, 8);
    });

    VectorStore wrong_dim(2);
    wrong_dim.add(1, {1.0f, 0.0f});
    wrong_dim.add(2, {0.0f, 1.0f});
    wrong_dim.add(3, {1.0f, 1.0f});
    assert_throws<std::invalid_argument>([&] {
        (void)index.search(wrong_dim, {1.0f, 0.0f, 0.0f, 0.0f}, 1, 8);
    });

    VectorStore wrong_size(4);
    wrong_size.add(1, {1.0f, 0.0f, 0.0f, 0.0f});
    assert_throws<std::invalid_argument>([&] {
        (void)index.search(wrong_size, {1.0f, 0.0f, 0.0f, 0.0f}, 1, 8);
    });

    std::size_t evals = 999;
    assert(index.search(store, {1.0f, 0.0f, 0.0f, 0.0f}, 0, 8, &evals).empty());
    assert(evals == 0);

    const auto all = index.search(store, {1.0f, 0.0f, 0.0f, 0.0f}, 50, 8, &evals);
    assert(all.size() == 3);
    assert(all[0].id == 1);
    assert(evals > 0);

    // Zero-vector safety for Cosine.
    VectorStore cos_store(2);
    cos_store.add(10, {1.0f, 0.0f});
    cos_store.add(20, {0.0f, 1.0f});
    cos_store.add(30, {0.0f, 0.0f});
    cos_store.add(40, {-1.0f, 0.0f});

    HNSWIndex cos_index(4, 16, Metric::Cosine, 11);
    cos_index.build(cos_store);
    assert_graph_invariants(cos_index);

    const auto zero_q = cos_index.search(cos_store, {0.0f, 0.0f}, 4, 8);
    assert(zero_q.size() == 4);
    for (const SearchResult& r : zero_q) {
        assert(!std::isnan(r.score));
        assert(std::fabs(r.score) <= 1e-5f);
    }
    assert(zero_q[0].id == 10 && zero_q[1].id == 20 && zero_q[2].id == 30 && zero_q[3].id == 40);
}

void test_determinism_and_invariants() {
    constexpr std::size_t dim = 8;
    VectorStore store(dim);
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

    for (VectorId id = 1; id <= 120; ++id) {
        std::vector<float> v(dim);
        for (float& x : v) {
            x = dist(rng);
        }
        store.add(id, v);
    }

    HNSWIndex idx1(8, 64, Metric::L2, 123);
    HNSWIndex idx2(8, 64, Metric::L2, 123);
    idx1.build(store);
    idx2.build(store);

    assert_graph_invariants(idx1);
    assert(idx1.max_level() == idx2.max_level());
    assert(idx1.entry_point() == idx2.entry_point());

    std::vector<float> query(dim, 0.5f);
    std::size_t evals1 = 0;
    std::size_t evals2 = 0;
    const auto r1 = idx1.search(store, query, 10, 40, &evals1);
    const auto r2 = idx2.search(store, query, 10, 40, &evals2);

    assert(evals1 == evals2);
    assert(r1.size() == r2.size());
    for (std::size_t i = 0; i < r1.size(); ++i) {
        assert(r1[i].id == r2[i].id);
        assert(std::fabs(r1[i].score - r2[i].score) <= 1e-6f);
    }
}

void test_smoke_all_metrics() {
    constexpr std::size_t dim = 8;
    constexpr std::size_t num_queries = 15;
    constexpr std::size_t k = 10;

    VectorStore store(dim);
    std::mt19937 rng(321);
    std::normal_distribution<float> dist(0.0f, 1.5f);

    for (VectorId id = 1; id <= 150; ++id) {
        std::vector<float> v(dim);
        for (float& x : v) {
            x = dist(rng);
        }
        store.add(id, v);
    }

    std::vector<std::vector<float>> queries(num_queries, std::vector<float>(dim));
    for (auto& q : queries) {
        for (float& x : q) {
            x = dist(rng);
        }
    }

    for (Metric metric : {Metric::L2, Metric::Cosine, Metric::DotProduct}) {
        HNSWIndex index(12, 80, metric, 42);
        index.build(store);
        assert_graph_invariants(index);

        double recall_sum = 0.0;
        for (const auto& q : queries) {
            const auto exact = vectorforge::search_exact(store, q, k, metric);
            const auto approx = index.search(store, q, k, 64);
            assert(approx.size() == k);
            for (const SearchResult& r : approx) {
                assert(!std::isnan(r.score));
            }
            recall_sum += recall_at_k(exact, approx, k);
        }

        const double avg_recall = recall_sum / static_cast<double>(num_queries);
        assert(avg_recall >= 0.85);
    }
}

void test_recall_vs_ef_search_and_ivf_comparison() {
    constexpr std::size_t dim = 16;
    constexpr std::size_t num_clusters = 12;
    constexpr std::size_t points_per_cluster = 50;
    constexpr std::size_t num_queries = 30;
    constexpr std::size_t k = 10;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> center_dist(-3.5f, 3.5f);
    std::normal_distribution<float> point_noise(0.0f, 1.5f);
    std::normal_distribution<float> query_noise(0.0f, 1.8f);

    std::vector<std::vector<float>> centers(num_clusters, std::vector<float>(dim));
    for (auto& c : centers) {
        for (float& x : c) {
            x = center_dist(rng);
        }
    }

    std::vector<std::vector<float>> all_points;
    all_points.reserve(num_clusters * points_per_cluster);
    for (std::size_t c = 0; c < num_clusters; ++c) {
        for (std::size_t i = 0; i < points_per_cluster; ++i) {
            std::vector<float> v(dim);
            for (std::size_t d = 0; d < dim; ++d) {
                v[d] = centers[c][d] + point_noise(rng);
            }
            all_points.push_back(std::move(v));
        }
    }
    // Shuffle insertion order so clusters do not seal themselves off before other
    // clusters are inserted (baseline select_neighbors_simple lacks the diversity heuristic).
    std::shuffle(all_points.begin(), all_points.end(), rng);

    VectorStore store(dim);
    VectorId id = 0;
    for (const auto& v : all_points) {
        store.add(id++, v);
    }

    std::uniform_int_distribution<std::size_t> pick_cluster(0, num_clusters - 1);
    std::vector<std::vector<float>> queries(num_queries, std::vector<float>(dim));
    for (auto& q : queries) {
        const std::size_t c = pick_cluster(rng);
        for (std::size_t d = 0; d < dim; ++d) {
            q[d] = centers[c][d] + query_noise(rng);
        }
    }

    std::vector<std::vector<SearchResult>> exact_results;
    exact_results.reserve(num_queries);
    for (const auto& q : queries) {
        exact_results.push_back(vectorforge::search_exact(store, q, k, Metric::L2));
    }

    HNSWIndex hnsw(12, 80, Metric::L2, 42);
    hnsw.build(store);
    assert_graph_invariants(hnsw);

    const std::vector<std::size_t> ef_values = {10, 20, 40, 80, 120};
    std::cout << "\nHNSW Recall@10 vs ef_search (N=" << store.size()
              << ", D=" << dim << ", M=12, ef_construction=80"
              << ", max_level=" << hnsw.max_level()
              << ", queries=" << num_queries << ")\n";
    std::cout << "  ef_search | avg Recall@10 | avg dist evals (% of N)\n";
    std::cout << "  ----------+---------------+------------------------\n";

    double recall_at_10 = 0.0;
    double recall_at_80 = 0.0;
    double recall_at_120 = 0.0;
    double eval_pct_at_80 = 0.0;

    for (std::size_t ef : ef_values) {
        double recall_sum = 0.0;
        std::size_t eval_sum = 0;

        for (std::size_t i = 0; i < num_queries; ++i) {
            std::size_t evals = 0;
            const auto approx = hnsw.search(store, queries[i], k, ef, &evals);
            recall_sum += recall_at_k(exact_results[i], approx, k);
            eval_sum += evals;
        }

        const double avg_recall = recall_sum / static_cast<double>(num_queries);
        const double avg_eval_pct =
            100.0 * static_cast<double>(eval_sum) /
            static_cast<double>(num_queries * store.size());

        std::cout << "  " << std::setw(9) << ef
                  << " | " << std::setw(13) << std::fixed << std::setprecision(4) << avg_recall
                  << " | " << std::setw(21) << std::fixed << std::setprecision(2) << avg_eval_pct
                  << "%\n";

        if (ef == 10) {
            recall_at_10 = avg_recall;
        } else if (ef == 80) {
            recall_at_80 = avg_recall;
            eval_pct_at_80 = avg_eval_pct;
        } else if (ef == 120) {
            recall_at_120 = avg_recall;
        }
    }

    // Compare against Day 2 IVF on the exact same dataset/queries at a similar Recall@10.
    IVFIndex ivf(num_clusters, Metric::L2, 50, 42);
    ivf.build(store);

    std::size_t best_nprobe = 1;
    double best_ivf_recall = 0.0;
    double best_ivf_pct = 0.0;
    double best_diff = 1e9;

    for (std::size_t nprobe : {1UL, 2UL, 4UL, 6UL, 12UL}) {
        double recall_sum = 0.0;
        std::size_t scanned_sum = 0;
        for (std::size_t i = 0; i < num_queries; ++i) {
            std::size_t scanned = 0;
            const auto approx = ivf.search(store, queries[i], k, nprobe, &scanned);
            recall_sum += recall_at_k(exact_results[i], approx, k);
            scanned_sum += scanned;
        }
        const double avg_recall = recall_sum / static_cast<double>(num_queries);
        const double avg_pct =
            100.0 * static_cast<double>(scanned_sum) /
            static_cast<double>(num_queries * store.size());
        const double diff = std::fabs(avg_recall - recall_at_80);
        if (diff < best_diff) {
            best_diff = diff;
            best_nprobe = nprobe;
            best_ivf_recall = avg_recall;
            best_ivf_pct = avg_pct;
        }
    }

    std::cout << "  IVF comparison (nlist=" << num_clusters << ", nprobe=" << best_nprobe << ")"
              << ": avg Recall@10 = " << std::fixed << std::setprecision(4) << best_ivf_recall
              << ", avg scanned = " << std::fixed << std::setprecision(2) << best_ivf_pct
              << "% of N\n\n" << std::flush;

    assert(recall_at_120 >= recall_at_10);
    assert(recall_at_80 >= 0.90);
    assert(eval_pct_at_80 < 100.0);
}

} // namespace

int main() {
    test_invalid_inputs_and_edge_cases();
    test_determinism_and_invariants();
    test_smoke_all_metrics();
    test_recall_vs_ef_search_and_ivf_comparison();

    std::cout << "All Day 3 VectorForge HNSW tests passed." << std::endl;
    return 0;
}
