#include "studio_compare_presentation.h"

namespace cyxwiz::studio_compare {

Start Describe(bool busy, bool reading, bool loaded, bool failed, bool scope_matches,
               bool all_projects, bool training, bool local, bool current) {
    if (busy) return {State::Busy, "A run is in progress", "Wait for it to finish before opening a recording."};
    if (reading) return {State::Loading, "Reading saved runs...", "Checking training recordings and Local Debug sessions."};
    if (!scope_matches || !loaded) return {State::Unloaded, "Checking saved runs...", "Reading the current selection."};
    if (failed) return {State::Failed, "Could not read saved runs", "Retry to refresh the list."};
    if (!training && !local)
        return {State::Empty, all_projects ? "No saved recordings" : "No recordings in this project",
                "Run Local Debug to save a session, or capture layers during training to inspect recorded epochs."};
    if (!training)
        return {State::Ready, "Choose a Local Debug run", current
            ? "Choose an earlier session to compare with the current session."
            : "Browse saved sessions. Run Local Debug to establish a current comparison baseline."};
    return {State::Ready, "Choose a run to compare",
            "Choose Compare beside a saved recording. Inspect one training run or select a second to compare."};
}

std::string RunTimeKey(const std::string& minute, const std::string& run_id) {
    // Both kinds of run ID end in Unix milliseconds. The display label stops at minutes.
    const auto tail = run_id.find_last_not_of("0123456789") + 1;
    const auto digits = run_id.size() - tail;
    if (digits < 12 || digits > 15) return minute;
    return minute + " " + std::string(15 - digits, '0') + run_id.substr(tail);
}

bool InScope(const std::string& project, const std::string& scope) {
    return scope.empty() || project == scope;
}

std::string Origin(const std::string& project, const std::string& active) {
    if (project.empty()) return "Unknown project";
    return (active.empty() ? "Project  " : active == project ? "This project  " : "Other project  ") + project.substr(0, 8);
}

}  // namespace cyxwiz::studio_compare
