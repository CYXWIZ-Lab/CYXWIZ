#pragma once

#include "node_editor.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace gui::detail {

// Only the editor document and its dirty check need canvas frames.
// Selection, open popups and drag handles belong to the current session.
inline void WriteCanvasFrames(nlohmann::json& document, const std::vector<CanvasFrame>& frames) {
    if (frames.empty()) return;
    auto& records = document["frames"] = nlohmann::json::array();
    for (const auto& f : frames) {
        records.push_back({{"id", f.id}, {"title", f.title}, {"description", f.description},
                           {"pos_x", f.position.x}, {"pos_y", f.position.y},
                           {"width", f.size.x}, {"height", f.size.y},
                           {"color_r", f.color.x}, {"color_g", f.color.y},
                           {"color_b", f.color.z}, {"color_a", f.color.w}});
    }
}

struct LoadedCanvasFrames {
    std::vector<CanvasFrame> frames;
    int next_id = 1;
};

inline LoadedCanvasFrames ReadCanvasFrames(const nlohmann::json& document) {
    LoadedCanvasFrames result;
    const auto records = document.find("frames");
    if (records == document.end()) return result;
    if (!records->is_array()) throw std::runtime_error("frames must be an array");
    std::set<int> ids;
    result.frames.reserve(records->size());
    for (const auto& record : *records) {
        const auto& id = record.at("id");
        if (!id.is_number_integer() || id < 1 || id >= (std::numeric_limits<int>::max)() ||
            !ids.insert(id.get<int>()).second)
            throw std::runtime_error("Canvas frame IDs must be unique positive integers with room for the next ID");

        auto& f = result.frames.emplace_back();
        f.id = id.get<int>();
        result.next_id = std::max(result.next_id, f.id + 1);
        f.title = record.value("title", f.title);
        f.description = record.value("description", f.description);
        f.position = {record.at("pos_x").get<float>(), record.at("pos_y").get<float>()};
        f.size = {record.at("width").get<float>(), record.at("height").get<float>()};
        f.color = {record.value("color_r", f.color.x), record.value("color_g", f.color.y),
                   record.value("color_b", f.color.z), record.value("color_a", f.color.w)};
        if (!std::isfinite(f.position.x) || !std::isfinite(f.position.y) ||
            !std::isfinite(f.size.x) || !std::isfinite(f.size.y) || f.size.x <= 0 || f.size.y <= 0 ||
            !std::isfinite(f.color.x) || !std::isfinite(f.color.y) ||
            !std::isfinite(f.color.z) || !std::isfinite(f.color.w))
            throw std::runtime_error("Invalid canvas frame geometry or color");
    }
    return result;
}

} // namespace gui::detail
