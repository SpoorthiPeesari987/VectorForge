#include "batch_search.hpp"
#include "brute_force.hpp"
#include "distance.hpp"
#include "hnsw_index.hpp"
#include "io_utils.hpp"
#include "ivf_index.hpp"
#include "types.hpp"
#include "vector_store.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using vectorforge::HNSWIndex;
using vectorforge::IVFIndex;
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

void assert_results_equal(
    const std::vector<SearchResult>& a,
    const std::vector<SearchResult>& b
) {
    assert(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        assert(a[i].id == b[i].id);
        assert(approx_equal(a[i].score, b[i].score, 1e-6f));
    }
}

void write_raw_file(const std::string& path, const std::vector<std::vector<float>>& vecs) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    assert(out.good());
    const std::uint64_t count = vecs.size();
    const std::uint64_t dim = vecs.empty() ? 0 : vecs[0].size();
    vectorforge::io::write_pod<std::uint64_t>(out, count, "count");
    vectorforge::io::write_pod<std::uint64_t>(out, dim, "dim");
    for (const auto& v : vecs) {
        vectorforge::io::write_bytes(out, v.data(), v.size() * sizeof(float), "vec");
    }
}

void write_truncated_copy(const std::string& src, const std::string& dst, std::size_t keep_bytes) {
    std::ifstream in(src, std::ios::binary);
    assert(in.good());
    std::vector<char> buf(keep_bytes);
    in.read(buf.data(), static_cast<std::streamsize>(keep_bytes));
    const std::streamsize got = in.gcount();
    std::ofstream out(dst, std::ios::binary | std::ios::trunc);
    assert(out.good());
    out.write(buf.data(), got);
}

void write_bad_magic_copy(const std::string& src, const std::string& dst) {
    std::ifstream in(src, std::ios::binary | std::ios::ate);
    assert(in.good());
    const std::size_t size = static_cast<std::size_t>(in.tellg());
    in.seekg(0);
    std::vector<char> buf(size);
    in.read(buf.data(), static_cast<std::streamsize>(size));
    assert(size >= 4);
    buf[0] = 'X';
    buf[1] = 'X';
    buf[2] = 'X';
    buf[3] = 'X';
    std::ofstream out(dst, std::ios::binary | std::ios::trunc);
    assert(out.good());
    out.write(buf.data(), static_cast<std::streamsize>(size));
}

VectorStore make_sample_store(std::size_t count, std::size_t dim, std::uint32_t seed) {
    VectorStore store(dim);
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.5f);

    for (std::size_t i = 0; i < count; ++i) {
        std::vector<float> v(dim);
        if (i == 0) {
            // Keep one zero vector to verify norm cache and persistence zero-norm safety.
            std::fill(v.begin(), v.end(), 0.0f);
        } else {
            for (float& x : v) {
                x = dist(rng);
            }
        }
        store.add(static_cast<VectorId>(100 + i), v);
    }
    return store;
}

void test_cosine_norm_cache() {
    VectorStore store = make_sample_store(40, 12, 77);
    const std::vector<float> query(12, 0.75f);
    const float query_norm = vectorforge::l2_norm(query.data(), 12);
    const std::vector<float> zero_q(12, 0.0f);

    for (std::size_t i = 0; i < store.size(); ++i) {
        const float* vec = store.get_pointer(i);
        const float slow = vectorforge::cosine_similarity(query.data(), vec, 12);
        const float fast = vectorforge::cosine_with_norms(query.data(), query_norm, vec, store.norm_at(i), 12);
        assert(!std::isnan(fast));
        assert(approx_equal(slow, fast, 1e-5f));

        const float zero_fast = vectorforge::cosine_with_norms(zero_q.data(), 0.0f, vec, store.norm_at(i), 12);
        assert(zero_fast == 0.0f);
    }
    assert(store.norms_memory_bytes() == store.size() * sizeof(float));
}

void test_batch_and_raw_dataset() {
    VectorStore store(3);
    store.add_batch({10, 20, 30}, {1, 2, 3, 4, 5, 6, 7, 8, 9}, 3);
    assert(store.size() == 3);
    assert(store.id_at(1) == 20);
    assert(approx_equal(store.norm_at(0), std::sqrt(14.0f)));

    // Duplicate ID inside batch or already in store must leave store untouched.
    assert_throws<std::invalid_argument>([&] {
        store.add_batch({40, 40}, {1, 1, 1, 2, 2, 2}, 2);
    });
    assert(store.size() == 3);
    assert_throws<std::invalid_argument>([&] {
        store.add_batch({40, 20}, {1, 1, 1, 2, 2, 2}, 2);
    });
    assert(store.size() == 3);
    assert_throws<std::invalid_argument>([&] {
        store.add_batch({40}, {1, 1}, 1);
    });
    assert(store.size() == 3);

    const std::string raw_path = "build/vf_tmp_raw.bin";
    const std::vector<std::vector<float>> vecs = {
        {1.0f, 0.0f, 0.0f},
        {0.0f, 2.0f, 0.0f},
        {0.0f, 0.0f, 3.0f},
        {0.0f, 0.0f, 0.0f}
    };
    write_raw_file(raw_path, vecs);

    VectorStore loaded(1);
    loaded.load_raw_dataset(raw_path);
    assert(loaded.size() == 4);
    assert(loaded.dim() == 3);
    assert(loaded.id_at(0) == 0 && loaded.id_at(3) == 3);
    assert(approx_equal(loaded.norm_at(2), 3.0f));
    assert(approx_equal(loaded.norm_at(3), 0.0f));

    const auto exact = vectorforge::search_exact(loaded, {0.0f, 0.0f, 2.5f}, 2, Metric::L2);
    assert(exact.size() == 2 && exact[0].id == 2);

    std::remove(raw_path.c_str());
}

void test_round_trip_and_fail_closed() {
    const std::string store_path = "build/vf_tmp_store.vfvs";
    const std::string ivf_path = "build/vf_tmp_idx.vfif";
    const std::string hnsw_path = "build/vf_tmp_idx.vfhn";
    const std::string trunc_path = "build/vf_tmp_trunc.bin";
    const std::string bad_magic_path = "build/vf_tmp_badmagic.bin";
    const std::string corrupt_ivf_path = "build/vf_tmp_corrupt.vfif";
    const std::string corrupt_hnsw_path = "build/vf_tmp_corrupt.vfhn";

    VectorStore store = make_sample_store(100, 8, 2027);
    const std::vector<float> query(8, 0.25f);

    store.save(store_path);
    VectorStore loaded_store(1);
    loaded_store.load(store_path);
    assert(loaded_store.size() == store.size());
    assert(loaded_store.dim() == store.dim());
    for (std::size_t i = 0; i < store.size(); ++i) {
        assert(loaded_store.id_at(i) == store.id_at(i));
        assert(approx_equal(loaded_store.norm_at(i), store.norm_at(i), 1e-6f));
    }

    // Fail-closed VectorStore checks.
    const auto store_before = vectorforge::search_exact(loaded_store, query, 5, Metric::L2);
    write_truncated_copy(store_path, trunc_path, 20);
    write_bad_magic_copy(store_path, bad_magic_path);
    assert_throws<std::runtime_error>([&] { loaded_store.load(trunc_path); });
    assert_throws<std::runtime_error>([&] { loaded_store.load(bad_magic_path); });
    assert(loaded_store.size() == 100 && loaded_store.dim() == 8);
    assert_results_equal(store_before, vectorforge::search_exact(loaded_store, query, 5, Metric::L2));

    for (Metric metric : {Metric::L2, Metric::Cosine, Metric::DotProduct}) {
        IVFIndex ivf(8, metric, 40, 42);
        ivf.build(store);
        const auto ivf_before = ivf.search(store, query, 8, 3);
        ivf.save(ivf_path);

        IVFIndex ivf_loaded(1, Metric::L2);
        ivf_loaded.load(ivf_path);
        assert(ivf_loaded.metric() == metric);
        assert(ivf_loaded.nlist() == 8);
        assert(ivf_loaded.dim() == 8);
        assert(ivf_loaded.num_vectors() == store.size());
        assert_results_equal(ivf_before, ivf_loaded.search(loaded_store, query, 8, 3));

        HNSWIndex hnsw(8, 48, metric, 42);
        hnsw.build(store);
        const auto hnsw_before = hnsw.search(store, query, 8, 32);
        hnsw.save(hnsw_path);

        HNSWIndex hnsw_loaded(2, 1, Metric::L2);
        hnsw_loaded.load(hnsw_path);
        assert(hnsw_loaded.metric() == metric);
        assert(hnsw_loaded.M() == 8);
        assert(hnsw_loaded.ef_construction() == 48);
        assert(hnsw_loaded.max_level() == hnsw.max_level());
        assert(hnsw_loaded.entry_point() == hnsw.entry_point());
        assert_results_equal(hnsw_before, hnsw_loaded.search(loaded_store, query, 8, 32));

        if (metric == Metric::L2) {
            // Mismatched store dim / size must throw loudly.
            VectorStore wrong_dim(4);
            wrong_dim.add(1, {0, 0, 0, 0});
            assert_throws<std::invalid_argument>([&] { (void)ivf_loaded.search(wrong_dim, query, 5, 2); });
            assert_throws<std::invalid_argument>([&] { (void)hnsw_loaded.search(wrong_dim, query, 5, 16); });

            VectorStore wrong_size(8);
            wrong_size.add(1, std::vector<float>(8, 0.0f));
            assert_throws<std::invalid_argument>([&] { (void)ivf_loaded.search(wrong_size, query, 5, 2); });
            assert_throws<std::invalid_argument>([&] { (void)hnsw_loaded.search(wrong_size, query, 5, 16); });

            // Fail-closed IVF: truncation, bad magic, and out-of-range row index.
            write_truncated_copy(ivf_path, trunc_path, 30);
            write_bad_magic_copy(ivf_path, bad_magic_path);
            assert_throws<std::runtime_error>([&] { ivf_loaded.load(trunc_path); });
            assert_throws<std::runtime_error>([&] { ivf_loaded.load(bad_magic_path); });

            {
                std::ifstream in(ivf_path, std::ios::binary | std::ios::ate);
                const std::size_t sz = static_cast<std::size_t>(in.tellg());
                in.seekg(0);
                std::vector<char> buf(sz);
                in.read(buf.data(), static_cast<std::streamsize>(sz));
                // Overwrite the last row index (uint64_t) with an out-of-range value.
                const std::uint64_t bad_row = 999999;
                std::memcpy(buf.data() + sz - sizeof(std::uint64_t), &bad_row, sizeof(std::uint64_t));
                std::ofstream out(corrupt_ivf_path, std::ios::binary | std::ios::trunc);
                out.write(buf.data(), static_cast<std::streamsize>(sz));
            }
            assert_throws<std::runtime_error>([&] { ivf_loaded.load(corrupt_ivf_path); });
            assert_results_equal(ivf_before, ivf_loaded.search(loaded_store, query, 8, 3));

            // Fail-closed HNSW: truncation, bad magic, and out-of-range neighbor ID.
            write_truncated_copy(hnsw_path, trunc_path, 30);
            write_bad_magic_copy(hnsw_path, bad_magic_path);
            assert_throws<std::runtime_error>([&] { hnsw_loaded.load(trunc_path); });
            assert_throws<std::runtime_error>([&] { hnsw_loaded.load(bad_magic_path); });

            {
                std::ifstream in(hnsw_path, std::ios::binary | std::ios::ate);
                const std::size_t sz = static_cast<std::size_t>(in.tellg());
                in.seekg(0);
                std::vector<char> buf(sz);
                in.read(buf.data(), static_cast<std::streamsize>(sz));
                const std::uint64_t bad_nb = 999999;
                std::memcpy(buf.data() + sz - sizeof(std::uint64_t), &bad_nb, sizeof(std::uint64_t));
                std::ofstream out(corrupt_hnsw_path, std::ios::binary | std::ios::trunc);
                out.write(buf.data(), static_cast<std::streamsize>(sz));
            }
            assert_throws<std::runtime_error>([&] { hnsw_loaded.load(corrupt_hnsw_path); });
            assert_results_equal(hnsw_before, hnsw_loaded.search(loaded_store, query, 8, 32));
        }
    }

    std::remove(store_path.c_str());
    std::remove(ivf_path.c_str());
    std::remove(hnsw_path.c_str());
    std::remove(trunc_path.c_str());
    std::remove(bad_magic_path.c_str());
    std::remove(corrupt_ivf_path.c_str());
    std::remove(corrupt_hnsw_path.c_str());
}

void test_parallel_batch_search() {
    VectorStore store = make_sample_store(200, 12, 999);
    std::mt19937 rng(555);
    std::normal_distribution<float> dist(0.0f, 1.2f);

    std::vector<std::vector<float>> queries(50, std::vector<float>(12));
    for (auto& q : queries) {
        for (float& x : q) {
            x = dist(rng);
        }
    }

    IVFIndex ivf(10, Metric::Cosine, 40, 42);
    ivf.build(store);

    HNSWIndex hnsw(10, 64, Metric::L2, 42);
    hnsw.build(store);

    const auto exact_1 = vectorforge::batch_search_exact(store, queries, 10, Metric::DotProduct, 1);
    const auto exact_4 = vectorforge::batch_search_exact(store, queries, 10, Metric::DotProduct, 4);
    assert(exact_1.size() == 50 && exact_4.size() == 50);

    const auto ivf_1 = vectorforge::batch_search(ivf, store, queries, 10, 4, 1);
    const auto ivf_4 = vectorforge::batch_search(ivf, store, queries, 10, 4, 4);

    const auto hnsw_1 = vectorforge::batch_search(hnsw, store, queries, 10, 48, 1);
    const auto hnsw_4 = vectorforge::batch_search(hnsw, store, queries, 10, 48, 4);

    for (std::size_t i = 0; i < queries.size(); ++i) {
        assert_results_equal(exact_1[i], exact_4[i]);
        assert_results_equal(ivf_1[i], ivf_4[i]);
        assert_results_equal(hnsw_1[i], hnsw_4[i]);
    }
}

} // namespace

int main() {
    test_cosine_norm_cache();
    test_batch_and_raw_dataset();
    test_round_trip_and_fail_closed();
    test_parallel_batch_search();

    std::cout << "All Day 4 VectorForge persistence & batch tests passed." << std::endl;
    return 0;
}
