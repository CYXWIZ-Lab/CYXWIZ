#pragma once

#include "node_metadata.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <optional>
#include <string>

namespace cyxwiz::studio_hover {

struct Partition {
    std::array<uint64_t, 3> rows{};
    std::string selection;
};

struct Evidence {
    bool allow_unmapped = false;
    std::optional<Partition> split;
    std::string source;
    std::string shape;
    std::string dtype;
};

struct Port {
    bool usable = true;
    std::string state, description, contract;
};

// The live pin includes dynamic and migrated ports. Never borrow a definition
// from another slot just because its ordinal is the same.
inline Port Describe(const gui::MLNode& node, const gui::NodePin& pin,
                     const NodeMetadata* meta, int count) {
    using gui::NodeType;
    Port out;
    out.description = pin.description;
    if (meta && out.description.empty()) {
        const auto& ports = pin.is_input ? meta->inputs : meta->outputs;
        for (const auto& port : ports)
            if (port.name == pin.name && port.type == pin.type) {
                out.description = port.description;
                break;
            }
    }
    const bool attention = node.type == NodeType::MultiHeadAttention && pin.is_input;
    if (attention && (pin.name == "Key" || pin.name == "Value")) {
        out.state = "Unavailable";
        out.description = "Query supplies this sequence. Use Cross Attention for a separate sequence.";
    } else if (attention && pin.name == "Mask") {
        out.state = "Reserved";
        out.description = "This input rejects connections. Configure causal masking in Settings.";
    } else if (!pin.is_input && pin.name == "Hidden" &&
               (node.type == NodeType::LSTM || node.type == NodeType::GRU || node.type == NodeType::RNN)) {
        out.state = "Legacy";
        out.description = "Kept for older graphs. Use Output for this layer's result.";
    }
    if (!out.state.empty()) {
        out.usable = false;
        out.contract = count ? "Disconnect this pin" : "Leave this pin disconnected";
        return out;
    }
    if (attention && pin.name == "Query")
        out.description = "Supplies the sequence for query, key and value. Leave Key and Value disconnected.";
    const int minimum = std::max(pin.min_connections, pin.is_required ? 1 : 0);
    out.contract = minimum ? "Required" : "Optional";
    if (minimum > 1) out.contract += " · minimum " + std::to_string(minimum);
    if (pin.max_connections == gui::PIN_UNLIMITED) out.contract += " · unlimited";
    else if (pin.max_connections > 1) out.contract += " · limit " + std::to_string(pin.max_connections);
    if (pin.max_connections >= 0 && count > pin.max_connections) out.state = "Over limit";
    else if (count && count < minimum) out.state = "Incomplete";
    else out.state = count ? "Connected" : minimum ? "Required" : "Optional";
    return out;
}

// A sequential capture has no pin IDs. Only map it when one usable tensor
// on this side can own it. Explicit graph port IDs always take precedence.
inline bool UniqueTensor(const gui::MLNode& node, bool input) {
    const auto& side = input ? node.inputs : node.outputs;
    return std::count_if(side.begin(), side.end(), [&](const auto& p) {
        return p.type == gui::PinType::Tensor && Describe(node, p, nullptr, 0).usable;
    }) == 1;
}

inline std::pair<std::string, std::string> Setting(const gui::MLNode& node, const NodeMetadata& meta) {
    // Only present short numeric settings. Paths, credentials, scripts and
    // arbitrary plugin strings do not belong on an incidental hover.
    std::pair<std::string, std::string> first;
    for (const auto& p : meta.parameters) {
        if (p.advanced || (p.type != "int" && p.type != "float")) continue;
        const auto it = node.parameters.find(p.name);
        if (it == node.parameters.end() || it->second.empty() || it->second.size() > 20 ||
            it->second.find_first_not_of("0123456789.eE+-") != std::string::npos) continue;
        if (p.name == "num_heads") return {"Heads", it->second};
        if (!first.first.empty()) continue;
        std::string label = p.display_name;
        if (label.empty() && !p.name.empty()) {
            label = p.name;
            std::replace(label.begin(), label.end(), '_', ' ');
            label.front() = static_cast<char>(std::toupper(static_cast<unsigned char>(label.front())));
        }
        first = {label, it->second};
    }
    return first;
}

inline std::string AttentionSummary(const gui::MLNode& node) {
    std::string summary;
    const auto add = [&](const char* key, const char* value, const char* phrase) {
        const auto it = node.parameters.find(key);
        if (it != node.parameters.end() && it->second == value) {
            if (!summary.empty()) summary += " · ";
            summary += phrase;
        }
    };
    add("causal", "true", "Causal attention");
    add("position_encoding", "rope", "RoPE");
    add("position_encoding", "alibi", "ALiBi");
    add("qk_norm", "true", "QK normalization");
    return summary;
}
} // namespace cyxwiz::studio_hover
