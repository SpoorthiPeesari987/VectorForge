#pragma once

#include "types.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace vectorforge {
namespace io {

inline void write_bytes(
    std::ostream& out,
    const void* ptr,
    std::size_t nbytes,
    const std::string& context = "data"
) {
    if (nbytes == 0) {
        return;
    }
    out.write(static_cast<const char*>(ptr), static_cast<std::streamsize>(nbytes));
    if (!out) {
        throw std::runtime_error("Failed to write " + context);
    }
}

inline void read_bytes(
    std::istream& in,
    void* ptr,
    std::size_t nbytes,
    const std::string& context = "data"
) {
    if (nbytes == 0) {
        return;
    }
    in.read(static_cast<char*>(ptr), static_cast<std::streamsize>(nbytes));
    if (!in || static_cast<std::size_t>(in.gcount()) != nbytes) {
        throw std::runtime_error("Failed to read " + context + " (truncated or corrupted file)");
    }
}

// Explicit fixed-width POD writes avoid compiler struct padding and pointer serialization.
template <typename T>
inline void write_pod(std::ostream& out, T value, const std::string& context = "value") {
    static_assert(std::is_trivially_copyable_v<T>, "write_pod requires trivially copyable type");
    write_bytes(out, &value, sizeof(T), context);
}

template <typename T>
inline T read_pod(std::istream& in, const std::string& context = "value") {
    static_assert(std::is_trivially_copyable_v<T>, "read_pod requires trivially copyable type");
    T value{};
    read_bytes(in, &value, sizeof(T), context);
    return value;
}

inline void write_magic(std::ostream& out, const char magic[4]) {
    write_bytes(out, magic, 4, "magic header");
}

inline void verify_magic(std::istream& in, const char expected[4], const std::string& path = "") {
    char actual[4] = {};
    read_bytes(in, actual, 4, "magic header");
    if (std::memcmp(actual, expected, 4) != 0) {
        const std::string where = path.empty() ? "" : (" in " + path);
        throw std::runtime_error(
            "Invalid magic header" + where + " (expected " + std::string(expected, 4) + ")"
        );
    }
}

inline std::uint8_t metric_to_u8(Metric metric) {
    switch (metric) {
        case Metric::L2:
            return 0;
        case Metric::Cosine:
            return 1;
        case Metric::DotProduct:
            return 2;
    }
    throw std::invalid_argument("Unsupported metric");
}

inline Metric u8_to_metric(std::uint8_t value) {
    switch (value) {
        case 0:
            return Metric::L2;
        case 1:
            return Metric::Cosine;
        case 2:
            return Metric::DotProduct;
    }
    throw std::runtime_error("Invalid metric encoding in file");
}

inline std::uint64_t file_size_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("Failed to open file: " + path);
    }
    const std::streampos pos = in.tellg();
    if (pos < 0) {
        throw std::runtime_error("Failed to determine file size: " + path);
    }
    return static_cast<std::uint64_t>(pos);
}

inline bool checked_mul(std::size_t a, std::size_t b, std::size_t& out) {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > static_cast<std::size_t>(-1) / b) {
        return false;
    }
    out = a * b;
    return true;
}

} // namespace io
} // namespace vectorforge
