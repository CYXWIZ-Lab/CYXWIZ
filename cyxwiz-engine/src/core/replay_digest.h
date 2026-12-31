#pragma once

#include "sha256_digest.h"
#include <cstdint>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace cyxwiz {

// A framed stream of reader settings, ordered arrays and file digests. No
// expanded CSR matrix, decoded images or concatenated dataset in memory.
class ReplayDigest {
public:
    explicit ReplayDigest(std::function<bool()> stop) : stop_(std::move(stop)) {}

    void Check() const {
        if (stop_ && stop_()) throw std::runtime_error("Replay cancelled.");
    }

    void Add(std::string_view bytes) {
        Check();
        const auto length = static_cast<uint64_t>(bytes.size());
        Update({reinterpret_cast<const char*>(&length), sizeof(length)});
        while (!bytes.empty()) {
            Check();
            const auto part = bytes.substr(0, 1024 * 1024);
            Update(part);
            bytes.remove_prefix(part.size());
        }
    }

    template<class T>
    void Array(const std::vector<T>& values) {
        static_assert(std::is_arithmetic_v<T>);
        if (values.empty()) Add({});
        else Add({reinterpret_cast<const char*>(values.data()), sizeof(T) * values.size()});
    }

    void Strings(const std::vector<std::string>& values) {
        Add(std::to_string(values.size()));
        for (const auto& item : values) Add(item);
    }

    std::string File(const std::filesystem::path& path) const {
        Check();
        std::ifstream file(path, std::ios::binary);
        if (!file) throw std::runtime_error("Cannot read a replay source file.");
        Sha256Hasher sha;
        std::string error, digest;
        char buffer[65536];
        do {
            Check();
            file.read(buffer, sizeof(buffer));
            if (file.gcount() && !sha.Update({buffer, static_cast<size_t>(file.gcount())}, error))
                throw std::runtime_error(error);
        } while (file);
        if (!file.eof() || file.bad()) throw std::runtime_error("Incomplete replay source read.");
        if (!sha.Finish(digest, error)) throw std::runtime_error(error);
        return digest;
    }

    std::string Finish() {
        Check();
        std::string digest;
        if (!hash_.Finish(digest, error_)) throw std::runtime_error(error_);
        return digest;
    }

private:
    void Update(std::string_view bytes) {
        if (!hash_.Update(bytes, error_)) throw std::runtime_error(error_);
    }
    std::function<bool()> stop_;
    Sha256Hasher hash_;
    std::string error_;
};

}  // namespace cyxwiz
