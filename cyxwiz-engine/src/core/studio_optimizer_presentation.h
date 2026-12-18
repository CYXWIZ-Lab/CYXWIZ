#pragma once

#include <charconv>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::studio_optimizer {

constexpr int kRecordedTensorView = 4;

struct Parameter {
    size_t module;
    std::string name;

    std::string ReplayKey() const {
        return "parameter/" + (name == "weights" ? std::string("weight") : name);
    }

    bool Matches(size_t index, int node, int owner, const std::string& captured,
                 const std::vector<size_t>& shape, const std::vector<size_t>& expected) const {
        return owner >= 0 && node == owner && index == module && captured == name && shape == expected;
    }
};

inline std::optional<Parameter> ParseParameter(const std::string& key) {
    const size_t dot = key.find('.');
    if (key.rfind("layer", 0) != 0 || dot == std::string::npos || dot <= 5 || dot+1 >= key.size()) return {};
    size_t module = 0;
    const auto parsed = std::from_chars(key.data()+5, key.data()+dot, module);
    if (parsed.ec != std::errc{} || parsed.ptr != key.data()+dot) return {};
    return Parameter{module, key.substr(dot+1)};
}

}  // namespace cyxwiz::studio_optimizer
