// log_lines.h - the last lines of the node's log. The node is asked for the new ones only,
// by the number of the last one that is here.
#pragma once

#include "daemon.pb.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz::servernode::gui {

class LogLines {
public:
    static constexpr std::size_t kMost = 500;

    // From the start again: another level, or another node, whose numbers begin anew. An
    // answer to a question from before that does not count. `forget`: the lines here are no
    // more to be shown; else they stay until the new ones come.
    void Restart(bool forget);
    int Round() const { return round_; }  // of the question that is asked now; goes with its answer

    cyxwiz::daemon::GetLogsRequest Question(const std::string& level) const;
    // False: it is the answer to an older question
    bool Take(int round, const cyxwiz::daemon::GetLogsResponse& answer);

    bool Known() const { return known_; }
    const std::vector<cyxwiz::daemon::LogEntry>& Lines() const { return lines_; }

private:
    std::vector<cyxwiz::daemon::LogEntry> lines_;
    std::uint64_t last_ = 0;  // number of the newest; 0: the next answer replaces them all
    int round_ = 0;
    bool known_ = false;
};

}  // namespace cyxwiz::servernode::gui
