#pragma once

// "Leave it out" on the samples of a set: the open graph's Row Filter of names
// (core/leave_out.h), added, changed or removed on the canvas with one undo
// point. The same for every type of data that has files.

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_set>
#include <vector>

namespace gui {
class NodeEditor;
}

namespace cyxwiz {

class LeaveOutAction {
public:
    void SetEditor(::gui::NodeEditor* editor) { editor_ = editor; }
    std::function<void()> on_show;  // opens the recipe

    // The button for these samples of `dataset` (whole paths), and what the
    // last press did. `one`: "recording".
    void Render(const std::string& dataset, const std::vector<std::string>& paths, const char* one, const char* many);

private:
    enum class State { Used, ByName, ByCondition };
    // What the graph does with a file now.
    State Of(const std::string& path, const std::string& name) const;
    void Read(const std::string& dataset);
    void Apply(const std::string& dataset, const std::vector<std::string>& names, bool leave_out, const char* one, const char* many);

    ::gui::NodeEditor* editor_ = nullptr;
    std::string blocker_;      // why the open graph cannot leave files of the set out
    int input_id_ = -1;
    std::string folder_;       // the set's
    bool recordings_ = false;  // it is one of recordings
    uint64_t graph_ = 0;       // the canvas `names_` were read from
    std::unordered_set<std::string> names_;     // left out by name
    uint64_t compile_ = 0;
    std::unordered_set<std::string> excluded_;  // by the last compile, whatever step did it
    std::string said_, said_of_;                // what the last press did, and to which set
};

}  // namespace cyxwiz
