#include "fitted_state_link.h"
#include "fitted_state_path.h"

#include "node_metadata_registry.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <map>
#include <mutex>
#include <set>

namespace cyxwiz {

namespace {

using gui::NodeType;
using gui::PinType;

// "Standard Scaler", "Missing Value", "PCA": the node's name in the Nodes panel.
std::string KindName(NodeType type) {
    auto& registry = NodeMetadataRegistry::Instance();
    registry.Initialize();
    const NodeMetadata* metadata = registry.GetMetadata(type);
    return metadata ? metadata->name : std::string("node");
}

// What the State output carries, from the node's metadata ("The fitted
// values (mean and scale of each column)").
std::string StateOutputDescription(NodeType type) {
    auto& registry = NodeMetadataRegistry::Instance();
    registry.Initialize();
    if (const NodeMetadata* metadata = registry.GetMetadata(type)) {
        for (const auto& port : metadata->outputs)
            if (port.type == PinType::State) return port.description;
    }
    return "The fitted values";
}

// What a link brings that is not fitted values, in the refusal's words.
std::string WhatItCarries(PinType type) {
    switch (type) {
        case PinType::Dataset:
        case PinType::Tensor:
        case PinType::Labels: return "rows";
        case PinType::Parameters: return "a model";
        case PinType::Loss: return "a loss";
        case PinType::Optimizer: return "an optimizer";
        case PinType::Environment: return "an environment";
        case PinType::Task: return "a task's terms";
        case PinType::State: return "fitted values";
    }
    return "rows";
}

std::vector<gui::NodePin>::iterator FindStatePin(std::vector<gui::NodePin>& pins) {
    return std::find_if(pins.begin(), pins.end(), [](const gui::NodePin& pin) { return pin.type == PinType::State; });
}

const gui::MLNode* FindNode(const std::vector<gui::MLNode>& nodes, int id) {
    for (const auto& node : nodes)
        if (node.id == id) return &node;
    return nullptr;
}

const gui::NodePin* FindPin(const std::vector<gui::NodePin>& pins, int id) {
    for (const auto& pin : pins)
        if (pin.id == id) return &pin;
    return nullptr;
}

}  // namespace

bool IsFitCapableNode(NodeType type) {
    switch (type) {
        case NodeType::StandardScaler:
        case NodeType::MinMaxScaler:
        case NodeType::RobustScaler:
        case NodeType::MaxAbsScaler:
        case NodeType::QuantileTransform:
        case NodeType::PowerTransform:
        case NodeType::PCANode:
        case NodeType::TruncatedSVD:
        case NodeType::Whitening:
        case NodeType::FillMissingValues:
        case NodeType::CountVectorizer:
        case NodeType::TFIDFVectorizer:
            return true;
        default:
            return false;
    }
}

std::string FittingNodeKind(NodeType type) {
    return KindName(type);
}

std::string FittedValuesWords(NodeType type) {
    // "The fitted values (mean and scale of each column)" -> "mean and scale".
    std::string words = StateOutputDescription(type);
    const size_t open = words.find('(');
    const size_t close = words.rfind(')');
    if (open == std::string::npos || close == std::string::npos || close <= open) return "fitted values";
    words = words.substr(open + 1, close - open - 1);
    const std::string per_column = " of each column";
    if (words.size() > per_column.size() && words.compare(words.size() - per_column.size(), per_column.size(), per_column) == 0)
        words.erase(words.size() - per_column.size());
    return words;
}

bool IsTransformOnly(const std::map<std::string, std::string>& parameters) {
    const auto it = parameters.find("operation_mode");
    if (it == parameters.end()) return false;
    std::string mode = it->second;
    mode.erase(std::remove_if(mode.begin(), mode.end(), [](unsigned char c) { return std::isspace(c) != 0; }),
               mode.end());
    std::transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return mode == "transform_only";
}

std::vector<int> SyncFittedStatePins(gui::MLNode& node, int& next_pin_id) {
    std::vector<int> removed;
    if (!IsFitCapableNode(node.type)) return removed;
    const bool transform_only = IsTransformOnly(node.parameters);
    // The pin the Mode does not call for goes, with its links.
    std::vector<gui::NodePin>& gone_side = transform_only ? node.outputs : node.inputs;
    if (auto it = FindStatePin(gone_side); it != gone_side.end()) {
        removed.push_back(it->id);
        gone_side.erase(it);
    }
    std::vector<gui::NodePin>& kept_side = transform_only ? node.inputs : node.outputs;
    if (FindStatePin(kept_side) != kept_side.end()) return removed;

    gui::NodePin pin;
    pin.id = next_pin_id++;
    pin.type = PinType::State;
    pin.name = "State";
    pin.is_input = transform_only;
    pin.is_required = false;
    pin.max_connections = transform_only ? gui::PIN_SINGLE : gui::PIN_UNLIMITED;
    const std::string carries = StateOutputDescription(node.type);
    pin.description = transform_only
        ? "From a " + KindName(node.type) + " in Fit + Transform mode. " + carries +
              ". When linked, no state file is read."
        : carries + ". Link it to a " + KindName(node.type) + " in Transform Only mode.";
    const auto at = kept_side.begin() + std::min<std::ptrdiff_t>(kStatePinIndex, static_cast<std::ptrdiff_t>(kept_side.size()));
    kept_side.insert(at, std::move(pin));
    return removed;
}

bool StateInputLinked(const gui::MLNode& node, const std::vector<gui::NodeLink>& links) {
    for (const auto& pin : node.inputs) {
        if (pin.type != PinType::State) continue;
        for (const auto& link : links)
            if (link.to_node == node.id && link.to_pin == pin.id) return true;
    }
    return false;
}

std::string StateLinkRefusal(const StateLinkEnd& from, const StateLinkEnd& to) {
    const bool from_state = from.pin_type == PinType::State;
    const bool to_state = to.pin_type == PinType::State;
    if (!from_state && !to_state) return {};
    if (to_state && !from_state) {
        const std::string kind = KindName(to.node_type);
        return "State takes the fitted values of a " + kind + ", not " + WhatItCarries(from.pin_type) +
               ". Link the State output of the " + kind + " that fits on the training rows.";
    }
    if (from_state && !to_state) {
        return "The State output carries fitted values, not rows: link it to the State input of a " +
               KindName(from.node_type) + " in Transform Only mode.";
    }
    if (from.node_type != to.node_type) {
        const std::string kind = KindName(to.node_type);
        return "State takes the fitted values of a " + kind + "; this State holds a " + KindName(from.node_type) +
               "'s. Link the State output of a " + kind + ".";
    }
    return {};
}

std::vector<StateLinkIssue> CheckFittedStateLinks(const std::vector<gui::MLNode>& nodes,
                                                  const std::vector<gui::NodeLink>& links) {
    std::vector<StateLinkIssue> issues;
    for (const auto& link : links) {
        const gui::MLNode* from = FindNode(nodes, link.from_node);
        const gui::MLNode* to = FindNode(nodes, link.to_node);
        if (!from || !to) continue;
        const gui::NodePin* from_pin = FindPin(from->outputs, link.from_pin);
        const gui::NodePin* to_pin = FindPin(to->inputs, link.to_pin);
        if (!from_pin || !to_pin) continue;
        std::string words = StateLinkRefusal({from->type, from_pin->type}, {to->type, to_pin->type});
        if (!words.empty()) issues.push_back({to->id, to->name, std::move(words)});
    }
    return issues;
}

namespace {

struct LatestState {
    NodeType type = NodeType::Unknown;
    std::string path;
};

std::mutex& LatestMutex() {
    static std::mutex mutex;
    return mutex;
}

std::map<int, LatestState>& Latest() {
    static std::map<int, LatestState> latest;
    return latest;
}

}  // namespace

void NoteLatestFittedState(int node_id, NodeType type, const std::string& path) {
    if (path.empty()) return;
    std::lock_guard<std::mutex> lock(LatestMutex());
    Latest()[node_id] = {type, path};
}

std::string LatestFittedState(int node_id, NodeType type) {
    std::lock_guard<std::mutex> lock(LatestMutex());
    const auto it = Latest().find(node_id);
    return it != Latest().end() && it->second.type == type ? it->second.path : std::string();
}

void ForgetLatestFittedStates() {
    std::lock_guard<std::mutex> lock(LatestMutex());
    Latest().clear();
}

namespace {

namespace fs = std::filesystem;

// The session's saved values files.
struct SavedStates {
    std::mutex mutex;
    std::multiset<std::string> busy_runs;      // run folders of runs in progress
    std::multiset<std::string> busy_files;     // earlier runs' files a run in progress uses
    struct Run {
        std::string folder;
        std::vector<std::string> files;  // the earlier runs' files it uses
    };
    std::map<uint64_t, Run> runs;              // runs in progress, by BeginFittedStateRun's number
    uint64_t next_run = 1;
    std::map<std::string, std::string> latest; // "<artifacts>/preprocessing|<file name>" -> its latest file
    std::map<std::string, int> holds;
    std::set<std::string> named;               // named by a node as its State file: never deleted
    std::set<std::string> waiting;             // replaced, deleted when nothing keeps them any more
};

SavedStates& Saved() {
    static SavedStates saved;
    return saved;
}

// One spelling per file, whoever names it: trimmed (the run trims a
// state_path), absolute (a relative path from the working folder, as the run
// opens it), normalised, and lower case on Windows, whose paths ignore case.
std::string PathKey(const std::string& path) {
    const char* const kSpace = " \t\r\n\f\v";
    const size_t first = path.find_first_not_of(kSpace);
    if (first == std::string::npos) return {};
    const fs::path trimmed(path.substr(first, path.find_last_not_of(kSpace) - first + 1));
    std::error_code error;
    const fs::path absolute = fs::absolute(trimmed, error);
    std::string key = (error ? trimmed : absolute).lexically_normal().generic_string();
#ifdef _WIN32
    std::transform(key.begin(), key.end(), key.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
#endif
    return key;
}

// Deletes a replaced file (and its run folder when left empty) unless
// something keeps it; it then waits.
void DeleteReplaced(SavedStates& s, const std::string& path) {
    const std::string folder = PathKey(fs::path(path).parent_path().string());
    if (s.named.count(path)) {
        s.waiting.erase(path);
        return;
    }
    if (s.busy_runs.count(folder) || s.busy_files.count(path) || s.holds.count(path)) {
        s.waiting.insert(path);
        return;
    }
    s.waiting.erase(path);
    std::error_code error;
    fs::remove(FittedStateIoPath(path), error);
    const auto directory = FittedStateIoPath(folder);
    if (fs::is_directory(directory, error) && fs::is_empty(directory, error)) fs::remove(directory, error);
}

}  // namespace

uint64_t BeginFittedStateRun(const std::string& run_folder, const std::vector<std::string>& in_use) {
    auto& s = Saved();
    std::lock_guard<std::mutex> lock(s.mutex);
    SavedStates::Run run{PathKey(run_folder), {}};
    s.busy_runs.insert(run.folder);
    for (const auto& file : in_use) {
        std::string path = PathKey(file);
        if (path.empty()) continue;
        s.busy_files.insert(path);
        run.files.push_back(std::move(path));
    }
    const uint64_t number = s.next_run++;
    s.runs.emplace(number, std::move(run));
    return number;
}

void EndFittedStateRun(uint64_t number, const std::vector<std::string>& saved, const std::vector<std::string>& named) {
    auto& s = Saved();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (const auto run = s.runs.find(number); run != s.runs.end()) {
        if (const auto it = s.busy_runs.find(run->second.folder); it != s.busy_runs.end()) s.busy_runs.erase(it);
        for (const auto& file : run->second.files)
            if (const auto busy = s.busy_files.find(file); busy != s.busy_files.end()) s.busy_files.erase(busy);
        s.runs.erase(run);
    }
    for (const auto& path : named)
        if (!path.empty()) s.named.insert(PathKey(path));
    for (const auto& file : saved) {
        const std::string path = PathKey(file);
        const fs::path p(path);
        const std::string key = p.parent_path().parent_path().generic_string() + "|" + p.filename().generic_string();
        auto& latest = s.latest[key];
        const std::string replaced = latest;
        latest = path;
        if (!replaced.empty() && replaced != path) DeleteReplaced(s, replaced);
    }
    // Files that waited on a run that has now ended.
    const std::set<std::string> waiting = s.waiting;
    for (const auto& path : waiting) DeleteReplaced(s, path);
}

void KeepNamedFittedStateFiles(const std::vector<gui::MLNode>& nodes) {
    std::vector<std::string> paths;
    for (const auto& node : nodes) {
        const auto path = node.parameters.find("state_path");
        if (path == node.parameters.end()) continue;
        if (std::string key = PathKey(path->second); !key.empty()) paths.push_back(std::move(key));
    }
    if (paths.empty()) return;
    auto& s = Saved();
    std::lock_guard<std::mutex> lock(s.mutex);
    for (const auto& path : paths) {
        s.named.insert(path);
        s.waiting.erase(path);
    }
}

std::shared_ptr<void> HoldFittedStateFile(const std::string& file) {
    if (file.empty()) return nullptr;
    const std::string path = PathKey(file);
    {
        auto& s = Saved();
        std::lock_guard<std::mutex> lock(s.mutex);
        ++s.holds[path];
    }
    return std::shared_ptr<void>(nullptr, [path](void*) {
        auto& s = Saved();
        std::lock_guard<std::mutex> lock(s.mutex);
        const auto it = s.holds.find(path);
        if (it == s.holds.end()) return;
        if (--it->second > 0) return;
        s.holds.erase(it);
        if (s.waiting.count(path)) DeleteReplaced(s, path);
    });
}

}  // namespace cyxwiz
