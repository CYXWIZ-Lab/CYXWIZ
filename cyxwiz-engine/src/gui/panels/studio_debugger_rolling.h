#pragma once

#include "../../core/rolling_capture.h"

namespace cyxwiz {
struct StudioRollingView {
    rolling::Plan plan, draft;
    std::optional<LiveWatch> armed;
    std::shared_ptr<const rolling::Window> archive;
    std::string source;
    int tab = 0, selected = -1, offset = 0;
    bool inspect = false, hit_seen = false, show_archive = false;
};
} // namespace cyxwiz
