#pragma once

// "Leave it out" (Explore > Samples): files named one by one that a graph does
// not use. They are a Row Filter of the graph with the condition
// path NOT IN ('theo/1.wav', ...), so they are saved with it, undone with it
// and seen in Prepare; a name stays right when files are added to the set or
// taken away. Pure data.

#include "graph_model.h"

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

struct TrainingConfiguration;

// The name such a Row Filter gets.
inline constexpr const char* kLeaveOutName = "Leave out";

// The files a condition leaves out by name; nullopt when it is another one.
std::optional<std::vector<std::string>> LeftOutNames(const std::string& condition);
// The condition that leaves out `names`; "" for none.
std::string LeaveOutCondition(const std::vector<std::string>& names);

// What to do to the graph so that it leaves files out, or uses them again.
struct LeaveOutEdit {
    enum class What { Nothing, Set, Add, Remove } what = What::Nothing;
    int node_id = -1;  // Set, Remove: the Row Filter. Add: the node a new one goes after
    std::map<std::string, std::string> parameters;  // Set, Add
    std::string refusal;  // why it cannot be done; the edit is Nothing then
};

// `names`: paths inside the set's folder, "/" between folders (the index's
// "path"). `leave_out` false: they are used again. The files a Row Filter of the
// graph with another condition leaves out are not touched: the refusal names it.
LeaveOutEdit PlanLeaveOut(const std::vector<std::string>& names, bool leave_out, int input_id,
                          const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links);

}  // namespace cyxwiz
