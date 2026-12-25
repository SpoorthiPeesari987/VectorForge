#include "brute_force.hpp"
#include "distance.hpp"
#include "ivf_index.hpp"
#include "kmeans.hpp"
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

using vectorforge::IVFIndex;
using vectorforge::KMeansResult;
using vectorforge::Metric;
using vectorforge::SearchResult;
using vectorforge::VectorId;
using vectorforge::VectorStore;

namespace {

bool approx_equal(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) <= eps;
}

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
    const std::size_t limit = std::min(k, exact.size());
    for (std::size_t i = 0; i < limit; ++i) {
        exact_ids.insert(exact[i].id);
    }

    std::size_t hits = 0;
    const std::size_t approx_limit = std::min(k, approx.size());
    for (std::size_t i = 0; i < approx_limit; ++i) {
        if (exact_ids.find(approx[i].id) != exact_ids.end()) {
            hits++;
        }
    }
    return static_cast<double>(hits) / static_cast<double>(k);
}

void test_kmeans_basic_and_determinism() {
    VectorStore store(2);
    std::mt19937 rng(101);
    std::normal_distribution<float> noise(0.0f, 0.25f);

    const std::vector<std::vector<float>> true_centers = {
        {0.0f, 0.0f},
        {10.0f, 0.0f},
        {0.0f, 10.0f}
    };

    VectorId id = 1;
    for (const auto& center : true_centers) {
        for (int i = 0; i < 15; ++i) {
            store.add(id++, {center[0] + noise(rng), center[1] + noise(rng)});
        }
    }

    const KMeansResult r1 = vectorforge::run_kmeans(store, 3, 50, 123, Metric::L2);
    const KMeansResult r2 = vectorforge::run_kmeans(store, 3, 50, 123, Metric::L2);

    assert(r1.centroids.size() == 3 * 2);
    assert(r1.assignments.size() == store.size());
    assert(r1.iterations_run >= 1 && r1.iterations_run <= 50);
    assert(r1.inertia >= 0.0 && !std::isnan(r1.inertia));

    // Deterministic output for the same seed.
    assert(r1.centroids == r2.centroids);
    assert(r1.assignments == r2.assignments);
    assert(r1.iterations_run == r2.iterations_run);
    assert(r1.inertia == r2.inertia);

    std::vector<std::size_t> counts(3, 0);
    for (std::size_t c : r1.assignments) {
        assert(c < 3);
        counts[c]++;
    }
    for (std::size_t count : counts) {
        assert(count == 15);
    }

    // Each true center must match a unique learned centroid closely.
    std::vector<bool> matched(3, false);
    for (std::size_t c = 0; c < 3; ++c) {
        const float* centroid = r1.centroids.data() + (c * 2);
        bool found = false;
        for (std::size_t t = 0; t < 3; ++t) {
            if (matched[t]) {
                continue;
            }
            const float dist = vectorforge::euclidean_distance(centroid, true_centers[t].data(), 2);
            if (dist < 0.5f) {
                matched[t] = true;
                found = true;
                break;
            }
        }
        assert(found);
    }
}

void test_kmeans_cosine_zero_vectors() {
    VectorStore store(2);
    store.add(1, {1.0f, 0.1f});
    store.add(2, {2.0f, -0.1f});
    store.add(3, {0.1f, 3.0f});
    store.add(4, {-0.1f, 1.5f});
    store.add(5, {0.0f, 0.0f});
    store.add(6, {0.0f, 0.0f});

    const KMeansResult res = vectorforge::run_kmeans(store, 2, 30, 7, Metric::Cosine);
    assert(!std::isnan(res.inertia));

    std::vector<std::size_t> counts(2, 0);
    for (std::size_t c : res.assignments) {
        counts[c]++;
    }
    assert(counts[0] > 0 && counts[1] > 0);

    for (std::size_t c = 0; c < 2; ++c) {
        const float* centroid = res.centroids.data() + (c * 2);
        assert(!std::isnan(centroid[0]) && !std::isnan(centroid[1]));
        const float norm = std::sqrt(vectorforge::dot_product(centroid, centroid, 2));
        assert(approx_equal(norm, 1.0f, 1e-4f) || approx_equal(norm, 0.0f, 1e-5f));
    }
}

void test_invalid_inputs() {
    VectorStore empty(4);
    assert_throws<std::invalid_argument>([&] {
        (void)vectorforge::run_kmeans(empty, 1, 10, 42, Metric::L2);
    });

    VectorStore store(4);
    store.add(1, {1.0f, 0.0f, 0.0f, 0.0f});
    store.add(2, {0.0f, 1.0f, 0.0f, 0.0f});

    assert_throws<std::invalid_argument>([&] {
        (void)vectorforge::run_kmeans(store, 0, 10, 42, Metric::L2);
    });
    assert_throws<std::invalid_argument>([&] {
        (void)vectorforge::run_kmeans(store, 3, 10, 42, Metric::L2);
    });
    assert_throws<std::invalid_argument>([&] {
        (void)vectorforge::run_kmeans(store, 1, 0, 42, Metric::L2);
    });

    assert_throws<std::invalid_argument>([] { IVFIndex bad(0, Metric::L2); });
    assert_throws<std::invalid_argument>([] { IVFIndex bad(2, Metric::L2, 0); });

    IVFIndex index(2, Metric::L2);
    assert(!index.is_built());
    assert_throws<std::logic_error>([&] {
        (void)index.search(store, {1.0f, 0.0f, 0.0f, 0.0f}, 1, 1);
    });
    assert_throws<std::invalid_argument>([&] { index.build(empty); });

    IVFIndex too_many_lists(3, Metric::L2);
    assert_throws<std::invalid_argument>([&] { too_many_lists.build(store); });

    index.build(store);
    assert(index.is_built());
    assert_throws<std::invalid_argument>([&] {
        (void)index.search(store, {1.0f, 0.0f, 0.0f, 0.0f}, 1, 0);
    });
    assert_throws<std::invalid_argument>([&] {
        (void)index.search(store, {1.0f, 0.0f}, 1, 1);
    });
    assert(index.search(store, {1.0f, 0.0f, 0.0f, 0.0f}, 0, 1).empty());

    // nprobe > nlist should clamp cleanly rather than throw.
    const auto clamped = index.search(store, {1.0f, 0.0f, 0.0f, 0.0f}, 2, 99);
    assert(clamped.size() == 2);
}

void test_golden_nprobe_equals_nlist() {
    constexpr std::size_t dim = 8;
    constexpr std::size_t nlist = 8;
    constexpr std::size_t k = 10;

    VectorStore store(dim);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

    for (VectorId id = 1; id <= 116; ++id) {
        std::vector<float> v(dim);
        for (float& x : v) {
            x = dist(rng);
        }
        store.add(id, v);
    }
    // Include duplicate and zero vectors to verify tie-breaking and zero-norm parity.
    store.add(200, std::vector<float>(dim, 1.0f));
    store.add(150, std::vector<float>(dim, 1.0f));
    store.add(300, std::vector<float>(dim, 0.0f));
    store.add(250, std::vector<float>(dim, 0.0f));

    std::vector<std::vector<float>> queries;
    for (int i = 0; i < 10; ++i) {
        std::vector<float> q(dim);
        for (float& x : q) {
            x = dist(rng);
        }
        queries.push_back(std::move(q));
    }

    for (Metric metric : {Metric::L2, Metric::Cosine, Metric::DotProduct}) {
        IVFIndex index(nlist, metric, 50, 42);
        index.build(store);

        assert(index.is_built());
        assert(index.nlist() == nlist);
        assert(index.dim() == dim);
        assert(index.metric() == metric);
        assert(index.index_memory_bytes() > 0);

        std::size_t total_items = 0;
        for (std::size_t sz : index.list_sizes()) {
            total_items += sz;
        }
        assert(total_items == store.size());

        for (const auto& q : queries) {
            const auto exact = vectorforge::search_exact(store, q, k, metric);
            std::size_t scanned = 0;
            const auto approx = index.search(store, q, k, nlist, &scanned);

            assert(scanned == store.size());
            assert(approx.size() == exact.size());
            for (std::size_t i = 0; i < exact.size(); ++i) {
                assert(approx[i].id == exact[i].id);
                assert(approx_equal(approx[i].score, exact[i].score));
            }
        }
    }
}

void test_recall_vs_nprobe() {
    constexpr std::size_t dim = 16;
    constexpr std::size_t num_clusters = 12;
    constexpr std::size_t points_per_cluster = 50;
    constexpr std::size_t num_queries = 30;
    constexpr std::size_t k = 10;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> center_dist(-8.0f, 8.0f);
    std::normal_distribution<float> point_noise(0.0f, 0.8f);
    std::normal_distribution<float> query_noise(0.0f, 1.0f);

    std::vector<std::vector<float>> centers(num_clusters, std::vector<float>(dim));
    for (auto& c : centers) {
        for (float& x : c) {
            x = center_dist(rng);
        }
    }

    VectorStore store(dim);
    VectorId id = 0;
    for (std::size_t c = 0; c < num_clusters; ++c) {
        for (std::size_t i = 0; i < points_per_cluster; ++i) {
            std::vector<float> v(dim);
            for (std::size_t d = 0; d < dim; ++d) {
                v[d] = centers[c][d] + point_noise(rng);
            }
            store.add(id++, v);
        }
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

    IVFIndex index(num_clusters, Metric::L2, 50, 42);
    index.build(store);

    const std::vector<std::size_t> nprobes = {1, 2, 4, 6, 12};
    std::cout << "\nIVF Recall@10 vs nprobe (N=" << store.size()
              << ", D=" << dim << ", nlist=" << num_clusters
              << ", queries=" << num_queries << ")\n";
    std::cout << "  nprobe | avg Recall@10 | avg scanned (%)\n";
    std::cout << "  -------+---------------+----------------\n";

    double recall_at_4 = 0.0;
    double recall_at_all = 0.0;

    for (std::size_t nprobe : nprobes) {
        double recall_sum = 0.0;
        std::size_t scanned_sum = 0;

        for (std::size_t i = 0; i < num_queries; ++i) {
            std::size_t scanned = 0;
            const auto approx = index.search(store, queries[i], k, nprobe, &scanned);
            recall_sum += recall_at_k(exact_results[i], approx, k);
            scanned_sum += scanned;
        }

        const double avg_recall = recall_sum / static_cast<double>(num_queries);
        const double avg_scanned_pct =
            100.0 * static_cast<double>(scanned_sum) /
            static_cast<double>(num_queries * store.size());

        std::cout << "  " << std::setw(6) << nprobe
                  << " | " << std::setw(13) << std::fixed << std::setprecision(4) << avg_recall
                  << " | " << std::setw(13) << std::fixed << std::setprecision(2) << avg_scanned_pct
                  << "%\n";

        if (nprobe == 4) {
            recall_at_4 = avg_recall;
        }
        if (nprobe == num_clusters) {
            recall_at_all = avg_recall;
        }
    }
    std::cout << std::endl;

    assert(recall_at_4 >= 0.90);
    assert(std::fabs(recall_at_all - 1.0) <= 1e-9);
}

} // namespace

int main() {
    test_kmeans_basic_and_determinism();
    test_kmeans_cosine_zero_vectors();
    test_invalid_inputs();
    test_golden_nprobe_equals_nlist();
    test_recall_vs_nprobe();

    std::cout << "All Day 2 VectorForge IVF tests passed." << std::endl;
    return 0;
}
