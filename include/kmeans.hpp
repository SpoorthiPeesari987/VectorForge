#pragma once

#include "types.hpp"
#include "vector_store.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace vectorforge {

struct KMeansResult {
    // Flat row-major buffer of size num_clusters * dim.
    std::vector<float> centroids;
    // Cluster index in [0, num_clusters) for each row in the VectorStore.
    std::vector<std::size_t> assignments;
    std::size_t iterations_run = 0;
    // Sum of clustering distances/errors from each vector to its assigned centroid.
    double inertia = 0.0;
};

KMeansResult run_kmeans(
    const VectorStore& store,
    std::size_t num_clusters,
    std::size_t max_iters,
    std::uint32_t seed,
    Metric metric
);

} // namespace vectorforge
