#pragma once

#include <string>

namespace cyxwiz::studio_compare {

enum class State { Unloaded, Loading, Failed, Busy, Empty, Ready };

struct Start {
    State state;
    const char* heading;
    const char* hint;
};

Start Describe(bool busy, bool reading, bool loaded, bool failed, bool scope_matches,
               bool all_projects, bool training, bool local, bool current);
std::string Origin(const std::string& project, const std::string& active);
std::string RunTimeKey(const std::string& minute, const std::string& run_id);
bool InScope(const std::string& project, const std::string& scope);

}  // namespace cyxwiz::studio_compare
