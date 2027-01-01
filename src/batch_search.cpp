#include "batch_search.hpp"

#include "brute_force.hpp"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <thread>

namespace vectorforge {
namespace {

template <typename SearchFn>
std::vector<std::vector<SearchResult>> run_parallel(
    std::size_t query_count,
    std::size_t num_threads,
    SearchFn&& search_one
) {
    if (query_count == 0) {
        return {};
    }

    std::vector<std::vector<SearchResult>> results(query_count);
    const std::size_t workers = std::max<std::size_t>(1, std::min(num_threads, query_count));

    if (workers == 1) {
        for (std::size_t i = 0; i < query_count; ++i) {
            results[i] = search_one(i);
        }
        return results;
    }

    // Static contiguous [start, end) slicing lets each thread write to its own disjoint
    // slots in results and errors, so no mutexes are needed.
    std::vector<std::thread> threads;
    std::vector<std::exception_ptr> errors(workers, nullptr);
    threads.reserve(workers);

    const std::size_t base = query_count / workers;
    const std::size_t rem = query_count % workers;
    std::size_t offset = 0;

    for (std::size_t t = 0; t < workers; ++t) {
        const std::size_t start = offset;
        const std::size_t count = base + (t < rem ? 1 : 0);
        const std::size_t end = start + count;
        offset = end;

        threads.emplace_back([&, start, end, t] {
            try {
                for (std::size_t i = start; i < end; ++i) {
                    results[i] = search_one(i);
                }
            } catch (...) {
                errors[t] = std::current_exception();
            }
        });
    }

    for (std::thread& th : threads) {
        th.join();
    }

    for (const std::exception_ptr& err : errors) {
        if (err) {
            std::rethrow_exception(err);
        }
    }

    return results;
}

void validate_query_dims(
    const std::vector<std::vector<float>>& queries,
    std::size_t expected_dim
) {
    for (const auto& q : queries) {
        if (q.size() != expected_dim) {
            throw std::invalid_argument("Query dimension does not match store dimension");
        }
    }
}

} // namespace

std::vector<std::vector<SearchResult>> batch_search_exact(
    const VectorStore& store,
    const std::vector<std::vector<float>>& queries,
    std::size_t k,
    Metric metric,
    std::size_t num_threads
) {
    validate_query_dims(queries, store.dim());
    return run_parallel(queries.size(), num_threads, [&](std::size_t i) {
        return search_exact(store, queries[i], k, metric);
    });
}

std::vector<std::vector<SearchResult>> batch_search(
    const IVFIndex& index,
    const VectorStore& store,
    const std::vector<std::vector<float>>& queries,
    std::size_t k,
    std::size_t nprobe,
    std::size_t num_threads
) {
    if (!index.is_built()) {
        throw std::logic_error("IVFIndex must be built before searching");
    }
    if (store.dim() != index.dim()) {
        throw std::invalid_argument("Store dimension does not match index dimension");
    }
    if (store.size() != index.num_vectors()) {
        throw std::invalid_argument("Store size does not match index size");
    }
    if (nprobe == 0) {
        throw std::invalid_argument("nprobe must be at least 1");
    }
    validate_query_dims(queries, index.dim());

    return run_parallel(queries.size(), num_threads, [&](std::size_t i) {
        return index.search(store, queries[i], k, nprobe);
    });
}

std::vector<std::vector<SearchResult>> batch_search(
    const HNSWIndex& index,
    const VectorStore& store,
    const std::vector<std::vector<float>>& queries,
    std::size_t k,
    std::size_t ef_search,
    std::size_t num_threads
) {
    if (!index.is_built()) {
        throw std::logic_error("HNSWIndex must be built before searching");
    }
    if (store.dim() != index.dim()) {
        throw std::invalid_argument("Store dimension does not match index dimension");
    }
    if (store.size() != index.size()) {
        throw std::invalid_argument("Store size does not match index size");
    }
    if (ef_search == 0) {
        throw std::invalid_argument("ef_search must be at least 1");
    }
    validate_query_dims(queries, index.dim());

    return run_parallel(queries.size(), num_threads, [&](std::size_t i) {
        return index.search(store, queries[i], k, ef_search);
    });
}

} // namespace vectorforge
