#include "batch_search.hpp"
#include "brute_force.hpp"
#include "hnsw_index.hpp"
#include "io_utils.hpp"
#include "ivf_index.hpp"
#include "types.hpp"
#include "vector_store.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using vectorforge::HNSWIndex;
using vectorforge::IVFIndex;
using vectorforge::Metric;
using vectorforge::SearchResult;
using vectorforge::VectorStore;

namespace {

void print_usage() {
    std::cout
        << "VectorForge CLI (pure C++17)\n\n"
        << "Usage:\n"
        << "  vectorforge --help\n"
        << "  vectorforge build  --data <raw.bin> --store <out.vfvs> [--algo none|ivf|hnsw]\n"
        << "                     [--index <out.vfif|vfhn>] [--metric l2|cosine|dot]\n"
        << "                     [--nlist N] [--max-iters N] [--M N] [--ef-construction N] [--seed N]\n"
        << "  vectorforge search --store <store.vfvs> --algo exact|ivf|hnsw [--index <idx>]\n"
        << "                     --metric l2|cosine|dot --k K [--nprobe N] [--ef-search N]\n"
        << "                     [--threads N] (--query \"1.0,2.0,...\" | --queries <queries.bin>)\n"
        << "  vectorforge info   --file <path>\n";
}

Metric parse_metric(const std::string& s) {
    if (s == "l2") {
        return Metric::L2;
    }
    if (s == "cosine") {
        return Metric::Cosine;
    }
    if (s == "dot") {
        return Metric::DotProduct;
    }
    throw std::invalid_argument("Invalid --metric value (expected l2, cosine, or dot): " + s);
}

std::string metric_to_string(Metric m) {
    switch (m) {
        case Metric::L2:
            return "l2";
        case Metric::Cosine:
            return "cosine";
        case Metric::DotProduct:
            return "dot";
    }
    return "unknown";
}

std::size_t parse_size_t(const std::string& s, const std::string& flag) {
    if (s.empty() || s[0] == '-') {
        throw std::invalid_argument("Invalid integer for " + flag + ": " + s);
    }
    std::size_t pos = 0;
    const unsigned long long v = std::stoull(s, &pos);
    if (pos != s.size()) {
        throw std::invalid_argument("Invalid integer for " + flag + ": " + s);
    }
    return static_cast<std::size_t>(v);
}

std::uint32_t parse_u32(const std::string& s, const std::string& flag) {
    const std::size_t v = parse_size_t(s, flag);
    return static_cast<std::uint32_t>(v);
}

std::unordered_map<std::string, std::string> parse_flags(int argc, char** argv, int start_idx) {
    std::unordered_map<std::string, std::string> flags;
    for (int i = start_idx; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help" || key == "-h") {
            flags[key] = "";
            continue;
        }
        if (key.rfind("--", 0) != 0) {
            throw std::invalid_argument("Unexpected positional argument: " + key);
        }
        if (i + 1 >= argc) {
            throw std::invalid_argument("Missing value for flag: " + key);
        }
        flags[key] = argv[++i];
    }
    return flags;
}

std::string require_flag(
    const std::unordered_map<std::string, std::string>& flags,
    const std::string& name
) {
    auto it = flags.find(name);
    if (it == flags.end()) {
        throw std::invalid_argument("Missing required flag: " + name);
    }
    return it->second;
}

std::vector<float> parse_query_csv(const std::string& csv) {
    std::vector<float> values;
    std::stringstream ss(csv);
    std::string token;
    while (std::getline(ss, token, ',')) {
        if (token.empty()) {
            throw std::invalid_argument("Empty value in --query list");
        }
        std::size_t pos = 0;
        const float v = std::stof(token, &pos);
        if (pos != token.size()) {
            throw std::invalid_argument("Invalid float in --query: " + token);
        }
        values.push_back(v);
    }
    if (values.empty()) {
        throw std::invalid_argument("--query must contain at least one float");
    }
    return values;
}

std::vector<std::vector<float>> load_raw_queries(const std::string& path) {
    VectorStore qstore(1);
    qstore.load_raw_dataset(path);
    const std::size_t dim = qstore.dim();
    std::vector<std::vector<float>> queries(qstore.size(), std::vector<float>(dim));
    for (std::size_t i = 0; i < qstore.size(); ++i) {
        const float* ptr = qstore.get_pointer(i);
        std::copy(ptr, ptr + dim, queries[i].begin());
    }
    return queries;
}

double to_mb(std::size_t bytes) {
    return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

int cmd_build(const std::unordered_map<std::string, std::string>& flags) {
    const std::string data_path = require_flag(flags, "--data");
    const std::string store_path = require_flag(flags, "--store");
    const std::string algo = flags.count("--algo") ? flags.at("--algo") : "none";
    const Metric metric = flags.count("--metric") ? parse_metric(flags.at("--metric")) : Metric::L2;
    const std::size_t max_iters =
        flags.count("--max-iters") ? parse_size_t(flags.at("--max-iters"), "--max-iters") : 50;
    const std::uint32_t seed =
        flags.count("--seed") ? parse_u32(flags.at("--seed"), "--seed") : 42;

    if (algo != "none" && algo != "ivf" && algo != "hnsw") {
        throw std::invalid_argument("Invalid --algo (expected none, ivf, or hnsw): " + algo);
    }

    const auto t0 = std::chrono::steady_clock::now();

    VectorStore store(1);
    store.load_raw_dataset(data_path);
    store.save(store_path);

    const std::size_t store_bytes = store.memory_bytes() + store.norms_memory_bytes();
    std::size_t index_bytes = 0;

    if (algo == "ivf") {
        const std::string index_path = require_flag(flags, "--index");
        const std::size_t nlist = parse_size_t(require_flag(flags, "--nlist"), "--nlist");
        IVFIndex index(nlist, metric, max_iters, seed);
        index.build(store);
        index.save(index_path);
        index_bytes = index.index_memory_bytes();
    } else if (algo == "hnsw") {
        const std::string index_path = require_flag(flags, "--index");
        const std::size_t m = flags.count("--M") ? parse_size_t(flags.at("--M"), "--M") : 16;
        const std::size_t ef_c = flags.count("--ef-construction")
            ? parse_size_t(flags.at("--ef-construction"), "--ef-construction")
            : 100;
        HNSWIndex index(m, ef_c, metric, seed);
        index.build(store);
        index.save(index_path);
        index_bytes = index.index_memory_bytes();
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "Build complete (" << algo << ", metric=" << metric_to_string(metric) << ")\n"
              << "  vectors:       " << store.size() << " (dim=" << store.dim() << ")\n"
              << "  build time:    " << std::fixed << std::setprecision(2) << ms << " ms\n"
              << "  store memory:  " << std::fixed << std::setprecision(3) << to_mb(store_bytes) << " MB\n";
    if (algo != "none") {
        std::cout << "  index memory:  " << std::fixed << std::setprecision(3) << to_mb(index_bytes) << " MB\n";
    }
    return 0;
}

void print_results(const std::vector<SearchResult>& results) {
    for (std::size_t r = 0; r < results.size(); ++r) {
        std::cout << "  #" << (r + 1)
                  << "  id=" << results[r].id
                  << "  score=" << std::fixed << std::setprecision(6) << results[r].score << "\n";
    }
}

int cmd_search(const std::unordered_map<std::string, std::string>& flags) {
    const std::string store_path = require_flag(flags, "--store");
    const std::string algo = require_flag(flags, "--algo");
    const Metric metric = parse_metric(require_flag(flags, "--metric"));
    const std::size_t k = parse_size_t(require_flag(flags, "--k"), "--k");
    const std::size_t threads =
        flags.count("--threads") ? parse_size_t(flags.at("--threads"), "--threads") : 1;

    if (algo != "exact" && algo != "ivf" && algo != "hnsw") {
        throw std::invalid_argument("Invalid --algo (expected exact, ivf, or hnsw): " + algo);
    }

    const bool has_query = flags.count("--query") > 0;
    const bool has_queries = flags.count("--queries") > 0;
    if (has_query == has_queries) {
        throw std::invalid_argument("Specify exactly one of --query or --queries");
    }

    VectorStore store(1);
    store.load(store_path);

    std::vector<std::vector<float>> queries;
    if (has_query) {
        queries.push_back(parse_query_csv(flags.at("--query")));
    } else {
        queries = load_raw_queries(flags.at("--queries"));
    }

    std::vector<std::vector<SearchResult>> all_results;
    double elapsed_us = 0.0;

    if (algo == "exact") {
        const auto t0 = std::chrono::steady_clock::now();
        all_results = vectorforge::batch_search_exact(store, queries, k, metric, threads);
        const auto t1 = std::chrono::steady_clock::now();
        elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    } else if (algo == "ivf") {
        const std::string index_path = require_flag(flags, "--index");
        const std::size_t nprobe =
            flags.count("--nprobe") ? parse_size_t(flags.at("--nprobe"), "--nprobe") : 4;
        IVFIndex index(1, metric);
        index.load(index_path);
        if (index.metric() != metric) {
            throw std::invalid_argument("Index metric does not match --metric flag");
        }
        const auto t0 = std::chrono::steady_clock::now();
        all_results = vectorforge::batch_search(index, store, queries, k, nprobe, threads);
        const auto t1 = std::chrono::steady_clock::now();
        elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    } else {
        const std::string index_path = require_flag(flags, "--index");
        const std::size_t ef_search =
            flags.count("--ef-search") ? parse_size_t(flags.at("--ef-search"), "--ef-search") : 50;
        HNSWIndex index(2, 1, metric);
        index.load(index_path);
        if (index.metric() != metric) {
            throw std::invalid_argument("Index metric does not match --metric flag");
        }
        const auto t0 = std::chrono::steady_clock::now();
        all_results = vectorforge::batch_search(index, store, queries, k, ef_search, threads);
        const auto t1 = std::chrono::steady_clock::now();
        elapsed_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }

    const std::size_t show = std::min<std::size_t>(all_results.size(), 3);
    for (std::size_t i = 0; i < show; ++i) {
        if (all_results.size() > 1) {
            std::cout << "Query " << i << ":\n";
        }
        print_results(all_results[i]);
    }
    if (all_results.size() > show) {
        std::cout << "... (" << (all_results.size() - show) << " more queries)\n";
    }

    const double avg_us = queries.empty() ? 0.0 : (elapsed_us / static_cast<double>(queries.size()));
    std::cout << "Queries: " << queries.size()
              << " | threads: " << threads
              << " | avg latency: " << std::fixed << std::setprecision(2) << avg_us << " us"
              << " (" << std::fixed << std::setprecision(4) << (avg_us / 1000.0) << " ms)\n";
    return 0;
}

int cmd_info(const std::unordered_map<std::string, std::string>& flags) {
    const std::string path = require_flag(flags, "--file");
    const std::uint64_t fsize = vectorforge::io::file_size_bytes(path);

    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open file: " + path);
    }

    char magic[4] = {};
    vectorforge::io::read_bytes(in, magic, 4, "magic header");
    const std::uint32_t version = vectorforge::io::read_pod<std::uint32_t>(in, "version");

    if (std::memcmp(magic, "VFVS", 4) == 0) {
        const std::uint64_t count = vectorforge::io::read_pod<std::uint64_t>(in, "count");
        const std::uint64_t dim = vectorforge::io::read_pod<std::uint64_t>(in, "dim");
        std::cout << "File type:    VectorStore (VFVS)\n"
                  << "Version:      " << version << "\n"
                  << "Vectors:      " << count << "\n"
                  << "Dimension:    " << dim << "\n"
                  << "File size:    " << fsize << " bytes ("
                  << std::fixed << std::setprecision(3) << to_mb(static_cast<std::size_t>(fsize)) << " MB)\n";
    } else if (std::memcmp(magic, "VFIF", 4) == 0) {
        const Metric metric = vectorforge::io::u8_to_metric(vectorforge::io::read_pod<std::uint8_t>(in, "metric"));
        const std::uint64_t nlist = vectorforge::io::read_pod<std::uint64_t>(in, "nlist");
        const std::uint64_t dim = vectorforge::io::read_pod<std::uint64_t>(in, "dim");
        const std::uint64_t num_vectors = vectorforge::io::read_pod<std::uint64_t>(in, "num_vectors");
        const std::uint64_t max_iters = vectorforge::io::read_pod<std::uint64_t>(in, "max_iters");
        const std::uint32_t seed = vectorforge::io::read_pod<std::uint32_t>(in, "seed");
        std::cout << "File type:    IVFIndex (VFIF)\n"
                  << "Version:      " << version << "\n"
                  << "Metric:       " << metric_to_string(metric) << "\n"
                  << "Vectors:      " << num_vectors << "\n"
                  << "Dimension:    " << dim << "\n"
                  << "nlist:        " << nlist << "\n"
                  << "max_iters:    " << max_iters << "\n"
                  << "seed:         " << seed << "\n"
                  << "File size:    " << fsize << " bytes ("
                  << std::fixed << std::setprecision(3) << to_mb(static_cast<std::size_t>(fsize)) << " MB)\n";
    } else if (std::memcmp(magic, "VFHN", 4) == 0) {
        const Metric metric = vectorforge::io::u8_to_metric(vectorforge::io::read_pod<std::uint8_t>(in, "metric"));
        const std::uint64_t m = vectorforge::io::read_pod<std::uint64_t>(in, "M");
        const std::uint64_t ef_c = vectorforge::io::read_pod<std::uint64_t>(in, "ef_construction");
        const std::uint32_t seed = vectorforge::io::read_pod<std::uint32_t>(in, "seed");
        const std::uint64_t dim = vectorforge::io::read_pod<std::uint64_t>(in, "dim");
        const std::uint64_t num_nodes = vectorforge::io::read_pod<std::uint64_t>(in, "num_nodes");
        const std::int32_t max_level = vectorforge::io::read_pod<std::int32_t>(in, "max_level");
        const std::uint64_t entry = vectorforge::io::read_pod<std::uint64_t>(in, "entry_point");
        std::cout << "File type:       HNSWIndex (VFHN)\n"
                  << "Version:         " << version << "\n"
                  << "Metric:          " << metric_to_string(metric) << "\n"
                  << "Vectors:         " << num_nodes << "\n"
                  << "Dimension:       " << dim << "\n"
                  << "M:               " << m << "\n"
                  << "ef_construction: " << ef_c << "\n"
                  << "max_level:       " << max_level << "\n"
                  << "entry_point:     " << entry << "\n"
                  << "seed:            " << seed << "\n"
                  << "File size:       " << fsize << " bytes ("
                  << std::fixed << std::setprecision(3) << to_mb(static_cast<std::size_t>(fsize)) << " MB)\n";
    } else {
        throw std::runtime_error("Unknown VectorForge file magic in: " + path);
    }

    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            print_usage();
            return 1;
        }

        const std::string cmd = argv[1];
        if (cmd == "--help" || cmd == "-h") {
            print_usage();
            return 0;
        }

        const auto flags = parse_flags(argc, argv, 2);
        if (flags.count("--help") || flags.count("-h")) {
            print_usage();
            return 0;
        }

        if (cmd == "build") {
            return cmd_build(flags);
        }
        if (cmd == "search") {
            return cmd_search(flags);
        }
        if (cmd == "info") {
            return cmd_info(flags);
        }

        std::cerr << "Error: unknown command '" << cmd << "'\n";
        print_usage();
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
