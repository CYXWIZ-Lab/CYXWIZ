#include "gui/log_lines.h"

#include <algorithm>

namespace cyxwiz::servernode::gui {

void LogLines::Restart(bool forget) {
    ++round_;
    last_ = 0;
    if (!forget) return;
    known_ = false;
    lines_.clear();
}

cyxwiz::daemon::GetLogsRequest LogLines::Question(const std::string& level) const {
    cyxwiz::daemon::GetLogsRequest request;
    request.set_limit(static_cast<int>(kMost));
    request.set_level_filter(level);
    request.set_after(last_);
    return request;
}

bool LogLines::Take(int round, const cyxwiz::daemon::GetLogsResponse& answer) {
    if (round != round_) return false;
    if (last_ == 0) lines_.clear();
    lines_.insert(lines_.end(), answer.entries().begin(), answer.entries().end());
    if (lines_.size() > kMost) lines_.erase(lines_.begin(), lines_.end() - kMost);
    for (const auto& line : answer.entries()) last_ = std::max(last_, line.number());
    known_ = true;
    return true;
}

}  // namespace cyxwiz::servernode::gui
