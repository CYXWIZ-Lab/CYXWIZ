#pragma once
#include "graph_model.h"
#include <algorithm>
#include <array>
#include <cctype>
#include <string_view>

namespace cyxwiz::studio_inspector {
using gui::MLNode;
using gui::NodeCategory;
using gui::NodeType;

enum class Group { Pipeline, Network, Training, Other };
constexpr std::array<const char*, 4> headings{"Data pipeline", "Network", "Training & output", "Other"};
constexpr float narrow_width = 466.f;
constexpr std::array<int, 7> zoom_presets{25, 50, 55, 60, 100, 135, 200};

inline Group Stage(const MLNode& node) {
    if (node.type == NodeType::Output || node.type == NodeType::DataOutput) return Group::Training;
    if (node.type == NodeType::DataInput || node.type == NodeType::DataLoader ||
        node.type == NodeType::DataSplit || node.type == NodeType::Normalize) return Group::Pipeline;
    switch (node.category) {
        case NodeCategory::DataSources: case NodeCategory::Database: case NodeCategory::CloudStorage:
        case NodeCategory::DataTransform: case NodeCategory::Preprocessing: case NodeCategory::DataPipeline:
        case NodeCategory::TextProcessing: case NodeCategory::TimeSeries: case NodeCategory::Audio:
        case NodeCategory::JsonXml: return Group::Pipeline;
        case NodeCategory::Layers: case NodeCategory::Activation: case NodeCategory::Pooling:
        case NodeCategory::Normalization: case NodeCategory::Attention: case NodeCategory::Recurrent:
        case NodeCategory::ShapeOps: case NodeCategory::MergeOps: case NodeCategory::Upsampling:
        case NodeCategory::Regularization: case NodeCategory::DNN: return Group::Network;
        case NodeCategory::Training: case NodeCategory::ModelIO: return Group::Training;
        default: return Group::Other;
    }
}

inline std::string DisplayName(const MLNode& node, int ordinal) {
    if (ordinal > 0 && (node.name == "Dense" || node.name == "ReLU"))
        return node.name + " " + std::to_string(ordinal);
    if (node.name == "DataLoader") return "Loader";
    if (node.name == "Train/Val/Test Split") return "Data Split";
    return node.name;
}

inline std::string InstanceName(const std::vector<MLNode>& nodes, const MLNode& node) {
    int ordinal = 0;
    if (node.type == NodeType::Dense || node.type == NodeType::ReLU) {
        for (const auto& n : nodes) {
            if (n.type == node.type) ++ordinal;
            if (n.id == node.id) break;
        }
    }
    return DisplayName(node, ordinal);
}

inline bool Matches(std::string_view query, const MLNode& node, const std::string& label) {
    if (query.empty()) return true;
    const auto id = std::to_string(node.id);
    if (query.front() == '#') return query.substr(1) == id;
    const auto contains = [&](const std::string& s) {
        return std::search(s.begin(), s.end(), query.begin(), query.end(),
            [](unsigned char a, unsigned char b) { return std::tolower(a) == std::tolower(b); }) != s.end();
    };
    return contains(label) || contains(node.name) || contains(id);
}

inline float CanvasWidth(float available, bool narrow) {
    return narrow ? std::min(narrow_width, available) : available;
}
} // namespace cyxwiz::studio_inspector
