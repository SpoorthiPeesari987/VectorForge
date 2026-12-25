#include "kmeans.hpp"

#include "distance.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace vectorforge {
namespace {

void normalize_in_place(float* vec, std::size_t dim) {
    float norm_sq = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        norm_sq += vec[i] * vec[i];
    }
    // Leave zero-magnitude vectors as zeros to avoid division by zero / NaN.
    if (norm_sq == 0.0f) {
        return;
    }
    const float inv_norm = 1.0f / std::sqrt(norm_sq);
    for (std::size_t i = 0; i < dim; ++i) {
        vec[i] *= inv_norm;
    }
}

float cluster_distance(const float* a, const float* b, std::size_t dim, Metric metric) {
    if (metric == Metric::Cosine) {
        // For unit vectors, 2 * (1 - cos) == ||a - b||^2, so 1 - cos behaves like
        // a squared chordal distance while staying safe for zero vectors.
        return std::max(0.0f, 1.0f - cosine_similarity(a, b, dim));
    }
    // Raw dot product is not a valid centroid metric (scaling a vector increases its
    // dot product and breaks triangle inequality), so DotProduct clusters with L2^2.
    return l2_squared(a, b, dim);
}

void copy_vector(const float* src, float* dst, std::size_t dim) {
    std::copy(src, src + dim, dst);
}

std::vector<float> build_normalized_copy(const VectorStore& store) {
    const std::size_t n = store.size();
    const std::size_t dim = store.dim();
    std::vector<float> copy(n * dim);

    for (std::size_t i = 0; i < n; ++i) {
        float* dst = copy.data() + (i * dim);
        copy_vector(store.get_pointer(i), dst, dim);
        normalize_in_place(dst, dim);
    }
    return copy;
}

const float* get_working_vector(
    const VectorStore& store,
    const std::vector<float>& normalized_data,
    std::size_t index,
    Metric metric
) {
    if (metric == Metric::Cosine) {
        return normalized_data.data() + (index * store.dim());
    }
    return store.get_pointer(index);
}

// K-Means++ spreads initial centroids apart by sampling each new center with
// probability proportional to its squared distance from the closest existing center.
void init_centroids_kmeans_pp(
    const VectorStore& store,
    const std::vector<float>& normalized_data,
    std::size_t num_clusters,
    std::mt19937& rng,
    Metric metric,
    std::vector<float>& centroids
) {
    const std::size_t n = store.size();
    const std::size_t dim = store.dim();
    centroids.assign(num_clusters * dim, 0.0f);

    std::uniform_int_distribution<std::size_t> uniform_idx(0, n - 1);
    const std::size_t first = uniform_idx(rng);
    copy_vector(get_working_vector(store, normalized_data, first, metric), centroids.data(), dim);

    std::vector<double> min_dist_sq(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        min_dist_sq[i] = static_cast<double>(
            cluster_distance(
                get_working_vector(store, normalized_data, i, metric),
                centroids.data(),
                dim,
                metric
            )
        );
    }

    for (std::size_t c = 1; c < num_clusters; ++c) {
        double total_weight = 0.0;
        for (double w : min_dist_sq) {
            total_weight += w;
        }

        std::size_t chosen = 0;
        if (total_weight > 0.0) {
            std::uniform_real_distribution<double> dist_weight(0.0, total_weight);
            const double target = dist_weight(rng);
            double cumulative = 0.0;
            std::size_t last_nonzero = 0;

            for (std::size_t i = 0; i < n; ++i) {
                if (min_dist_sq[i] > 0.0) {
                    last_nonzero = i;
                    cumulative += min_dist_sq[i];
                    if (cumulative >= target) {
                        chosen = i;
                        break;
                    }
                }
                if (i == n - 1) {
                    chosen = last_nonzero;
                }
            }
        } else {
            // All remaining points coincide with existing centroids.
            chosen = uniform_idx(rng);
        }

        float* centroid_ptr = centroids.data() + (c * dim);
        copy_vector(get_working_vector(store, normalized_data, chosen, metric), centroid_ptr, dim);

        for (std::size_t i = 0; i < n; ++i) {
            const double d = static_cast<double>(
                cluster_distance(
                    get_working_vector(store, normalized_data, i, metric),
                    centroid_ptr,
                    dim,
                    metric
                )
            );
            if (d < min_dist_sq[i]) {
                min_dist_sq[i] = d;
            }
        }
    }
}

} // namespace

KMeansResult run_kmeans(
    const VectorStore& store,
    std::size_t num_clusters,
    std::size_t max_iters,
    std::uint32_t seed,
    Metric metric
) {
    if (store.size() == 0) {
        throw std::invalid_argument("Cannot run K-Means on an empty store");
    }
    if (num_clusters == 0) {
        throw std::invalid_argument("num_clusters must be at least 1");
    }
    if (num_clusters > store.size()) {
        throw std::invalid_argument("num_clusters cannot exceed store size");
    }
    if (max_iters == 0) {
        throw std::invalid_argument("max_iters must be at least 1");
    }
    if (metric != Metric::L2 && metric != Metric::Cosine && metric != Metric::DotProduct) {
        throw std::invalid_argument("Unsupported metric");
    }

    const std::size_t n = store.size();
    const std::size_t dim = store.dim();

    // Cluster Cosine on normalized copies without mutating VectorStore.
    std::vector<float> normalized_data;
    if (metric == Metric::Cosine) {
        normalized_data = build_normalized_copy(store);
    }

    std::mt19937 rng(seed);
    KMeansResult result;
    init_centroids_kmeans_pp(store, normalized_data, num_clusters, rng, metric, result.centroids);

    result.assignments.assign(n, num_clusters); // Sentinel forces first update to run.
    std::vector<float> point_dists(n, 0.0f);
    std::vector<std::size_t> counts(num_clusters, 0);
    std::vector<float> sums(num_clusters * dim, 0.0f);

    for (std::size_t iter = 1; iter <= max_iters; ++iter) {
        bool changed = false;
        std::fill(counts.begin(), counts.end(), 0);

        for (std::size_t i = 0; i < n; ++i) {
            const float* vec = get_working_vector(store, normalized_data, i, metric);
            std::size_t best_c = 0;
            float best_dist = std::numeric_limits<float>::max();

            for (std::size_t c = 0; c < num_clusters; ++c) {
                const float d = cluster_distance(vec, result.centroids.data() + (c * dim), dim, metric);
                if (d < best_dist) {
                    best_dist = d;
                    best_c = c;
                }
            }

            if (result.assignments[i] != best_c) {
                result.assignments[i] = best_c;
                changed = true;
            }
            point_dists[i] = best_dist;
            counts[best_c]++;
        }

        result.iterations_run = iter;
        if (!changed) {
            break;
        }

        // Repair empty clusters by stealing the farthest point from a multi-point cluster
        // so we reduce error without emptying the donor cluster.
        for (std::size_t c = 0; c < num_clusters; ++c) {
            if (counts[c] > 0) {
                continue;
            }
            std::size_t donor_idx = 0;
            float max_dist = -1.0f;
            for (std::size_t i = 0; i < n; ++i) {
                if (counts[result.assignments[i]] > 1 && point_dists[i] > max_dist) {
                    max_dist = point_dists[i];
                    donor_idx = i;
                }
            }
            counts[result.assignments[donor_idx]]--;
            result.assignments[donor_idx] = c;
            counts[c] = 1;
            point_dists[donor_idx] = 0.0f;
        }

        std::fill(sums.begin(), sums.end(), 0.0f);
        for (std::size_t i = 0; i < n; ++i) {
            const float* vec = get_working_vector(store, normalized_data, i, metric);
            float* sum_ptr = sums.data() + (result.assignments[i] * dim);
            for (std::size_t d = 0; d < dim; ++d) {
                sum_ptr[d] += vec[d];
            }
        }

        for (std::size_t c = 0; c < num_clusters; ++c) {
            const float inv_count = 1.0f / static_cast<float>(counts[c]);
            const float* sum_ptr = sums.data() + (c * dim);
            float* centroid_ptr = result.centroids.data() + (c * dim);
            for (std::size_t d = 0; d < dim; ++d) {
                centroid_ptr[d] = sum_ptr[d] * inv_count;
            }
            if (metric == Metric::Cosine) {
                normalize_in_place(centroid_ptr, dim);
            }
        }
    }

    double total_inertia = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const float* vec = get_working_vector(store, normalized_data, i, metric);
        const float* centroid_ptr = result.centroids.data() + (result.assignments[i] * dim);
        total_inertia += static_cast<double>(cluster_distance(vec, centroid_ptr, dim, metric));
    }
    result.inertia = total_inertia;

    return result;
}

} // namespace vectorforge
