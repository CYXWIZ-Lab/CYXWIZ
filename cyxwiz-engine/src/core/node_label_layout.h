#pragma once

#include <string_view>
#include <vector>

namespace cyxwiz::nodes_panel {

// Returned slices borrow the node name. Prefer whole words, then hyphens
// and camel case, and split a long token only at a UTF-8 character boundary.
template <typename Measure>
std::vector<std::string_view> LabelLines(std::string_view name, float width, Measure measure) {
    if (!name.empty() && measure(name) <= width) return {name};
    std::vector<std::string_view> lines;
    while (!name.empty()) {
        size_t fit = 0, word = 0, part = 0;
        for (size_t end = 1; end <= name.size(); ++end) {
            if (end < name.size() && (static_cast<unsigned char>(name[end]) & 0xc0) == 0x80) continue;
            if (fit && measure(name.substr(0, end)) > width) break;
            fit = end;
            if (end == name.size()) break;
            if (name[end] == ' ') word = end;
            if (name[end - 1] == '-' || (name[end] >= 'A' && name[end] <= 'Z' &&
                                         name[end - 1] >= 'a' && name[end - 1] <= 'z')) part = end;
        }
        const size_t stop = fit == name.size() ? fit : word ? word : part ? part : fit;
        lines.push_back(name.substr(0, stop));
        name.remove_prefix(stop);
        while (!name.empty() && name.front() == ' ') name.remove_prefix(1);
    }
    return lines;
}

}  // namespace cyxwiz::nodes_panel
