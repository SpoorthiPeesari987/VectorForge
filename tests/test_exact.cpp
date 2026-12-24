#include "brute_force.hpp"
#include "distance.hpp"
#include "types.hpp"
#include "vector_store.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using vectorforge::Metric;
using vectorforge::SearchResult;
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

void test_distances() {
    const float a[2] = {3.0f, 4.0f};
    const float zero2[2] = {0.0f, 0.0f};
    assert(approx_equal(vectorforge::dot_product(a, zero2, 2), 0.0f));
    assert(approx_equal(vectorforge::l2_squared(a, zero2, 2), 25.0f));
    assert(approx_equal(vectorforge::euclidean_distance(a, zero2, 2), 5.0f));
    assert(approx_equal(vectorforge::cosine_similarity(a, zero2, 2), 0.0f));
    assert(approx_equal(vectorforge::cosine_similarity(zero2, zero2, 2), 0.0f));

    const float u[3] = {1.0f, 2.0f, 3.0f};
    const float v[3] = {4.0f, -5.0f, 6.0f};
    assert(approx_equal(vectorforge::dot_product(u, v, 3), 12.0f));
    assert(approx_equal(vectorforge::l2_squared(u, v, 3), 67.0f));
    assert(approx_equal(vectorforge::euclidean_distance(u, v, 3), std::sqrt(67.0f)));

    const float x[2] = {1.0f, 0.0f};
    const float y[2] = {1.0f, 1.0f};
    const float opp[2] = {-1.0f, 0.0f};
    assert(approx_equal(vectorforge::cosine_similarity(x, y, 2), 1.0f / std::sqrt(2.0f)));
    assert(approx_equal(vectorforge::cosine_similarity(x, x, 2), 1.0f));
    assert(approx_equal(vectorforge::cosine_similarity(x, opp, 2), -1.0f));
    assert(!std::isnan(vectorforge::cosine_similarity(zero2, x, 2)));
}

void test_vector_store() {
    assert_throws<std::invalid_argument>([] { VectorStore bad(0); });

    VectorStore store(3);
    assert(store.size() == 0);
    assert(store.dim() == 3);
    assert(store.memory_bytes() == 0);

    store.add(10, {1.0f, 2.0f, 3.0f});
    store.add(20, {4.0f, 5.0f, 6.0f});

    assert(store.size() == 2);
    assert(store.memory_bytes() == 2 * 3 * sizeof(float));
    assert(store.id_at(0) == 10);
    assert(store.id_at(1) == 20);

    const float* p0 = store.get_pointer(0);
    const float* p1 = store.get_pointer(1);
    assert(p1 == p0 + 3);
    assert(approx_equal(p0[2], 3.0f));
    assert(approx_equal(p1[0], 4.0f));

    assert_throws<std::invalid_argument>([&] { store.add(30, {1.0f, 2.0f}); });
    assert_throws<std::invalid_argument>([&] { store.add(10, {7.0f, 8.0f, 9.0f}); });
    assert_throws<std::out_of_range>([&] { (void)store.get_pointer(2); });
    assert_throws<std::out_of_range>([&] { (void)store.id_at(2); });
}

void test_search_cosine() {
    VectorStore store(2);
    store.add(1, {1.0f, 0.0f});
    store.add(2, {1.0f, 1.0f});
    store.add(3, {0.0f, 1.0f});
    store.add(4, {-1.0f, 0.0f});
    store.add(5, {0.0f, 0.0f});

    const std::vector<SearchResult> results =
        vectorforge::search_exact(store, {2.0f, 0.0f}, 4, Metric::Cosine);

    assert(results.size() == 4);
    assert(results[0].id == 1 && approx_equal(results[0].score, 1.0f));
    assert(results[1].id == 2 && approx_equal(results[1].score, 1.0f / std::sqrt(2.0f)));
    assert(results[2].id == 3 && approx_equal(results[2].score, 0.0f));
    assert(results[3].id == 5 && approx_equal(results[3].score, 0.0f));

    const std::vector<SearchResult> zero_query_results =
        vectorforge::search_exact(store, {0.0f, 0.0f}, 3, Metric::Cosine);
    assert(zero_query_results.size() == 3);
    assert(zero_query_results[0].id == 1 && approx_equal(zero_query_results[0].score, 0.0f));
    assert(zero_query_results[1].id == 2 && approx_equal(zero_query_results[1].score, 0.0f));
    assert(zero_query_results[2].id == 3 && approx_equal(zero_query_results[2].score, 0.0f));
}

void test_search_l2() {
    VectorStore store(2);
    store.add(10, {3.0f, 4.0f});
    store.add(20, {1.0f, 0.0f});
    store.add(30, {0.0f, 2.0f});
    store.add(40, {10.0f, 10.0f});

    const std::vector<SearchResult> results =
        vectorforge::search_exact(store, {0.0f, 0.0f}, 3, Metric::L2);

    assert(results.size() == 3);
    assert(results[0].id == 20 && approx_equal(results[0].score, 1.0f));
    assert(results[1].id == 30 && approx_equal(results[1].score, 2.0f));
    assert(results[2].id == 10 && approx_equal(results[2].score, 5.0f));
}

void test_search_dot_product() {
    VectorStore store(2);
    store.add(7, {2.0f, 3.0f});
    store.add(8, {5.0f, -1.0f});
    store.add(9, {-1.0f, -2.0f});
    store.add(10, {10.0f, 0.0f});

    const std::vector<SearchResult> results =
        vectorforge::search_exact(store, {1.0f, 2.0f}, 3, Metric::DotProduct);

    assert(results.size() == 3);
    assert(results[0].id == 10 && approx_equal(results[0].score, 10.0f));
    assert(results[1].id == 7 && approx_equal(results[1].score, 8.0f));
    assert(results[2].id == 8 && approx_equal(results[2].score, 3.0f));
}

void test_edge_cases_and_tie_breaking() {
    VectorStore empty(2);
    assert(vectorforge::search_exact(empty, {1.0f, 2.0f}, 5, Metric::Cosine).empty());
    assert(vectorforge::search_exact(empty, {1.0f, 2.0f}, 5, Metric::L2).empty());
    assert(vectorforge::search_exact(empty, {1.0f, 2.0f}, 5, Metric::DotProduct).empty());
    assert_throws<std::invalid_argument>([&] {
        (void)vectorforge::search_exact(empty, {1.0f}, 1, Metric::L2);
    });

    VectorStore store(2);
    store.add(50, {1.0f, 0.0f});
    store.add(10, {1.0f, 0.0f});
    store.add(30, {1.0f, 0.0f});
    store.add(20, {1.0f, 0.0f});

    assert(vectorforge::search_exact(store, {1.0f, 0.0f}, 0, Metric::Cosine).empty());
    assert_throws<std::invalid_argument>([&] {
        (void)vectorforge::search_exact(store, {1.0f, 0.0f, 0.0f}, 0, Metric::Cosine);
    });
    assert_throws<std::invalid_argument>([&] {
        (void)vectorforge::search_exact(store, {1.0f}, 2, Metric::DotProduct);
    });

    for (Metric metric : {Metric::Cosine, Metric::L2, Metric::DotProduct}) {
        const std::vector<SearchResult> tied =
            vectorforge::search_exact(store, {1.0f, 0.0f}, 2, metric);
        assert(tied.size() == 2);
        assert(tied[0].id == 10);
        assert(tied[1].id == 20);

        const std::vector<SearchResult> all =
            vectorforge::search_exact(store, {1.0f, 0.0f}, 99, metric);
        assert(all.size() == 4);
        assert(all[0].id == 10);
        assert(all[1].id == 20);
        assert(all[2].id == 30);
        assert(all[3].id == 50);
    }
}

} // namespace

int main() {
    test_distances();
    test_vector_store();
    test_search_cosine();
    test_search_l2();
    test_search_dot_product();
    test_edge_cases_and_tie_breaking();

    std::cout << "All Day 1 VectorForge tests passed." << std::endl;
    return 0;
}
