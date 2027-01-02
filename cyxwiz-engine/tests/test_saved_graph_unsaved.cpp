// The canvas graph's unsaved mark (NodeEditor::UpdateUnsavedState compares the
// graph as it would be saved with the last save or load), and what it guards:
// opening another graph over unsaved changes asks first.
//
// A run is not an edit: Train loads the Data Inputs a reopened graph has not
// loaded in this session (MainWindow::StartDataInputLoads, the same Apply as
// the dialog's OK), and what that load writes into the node about this
// session (data_loaded, loaded_rows, memory_bytes, dataset_name, the node's
// "file.csv / N rows" line) is not a change to the saved graph. A real edit
// still is. Headless: no frame loop, the check is called directly.
#include "../src/core/async_task_manager.h"
#include "../src/core/project_data_path.h"
#include "../src/core/data_input_parameters.h"
#include "../src/core/data_registry.h"
#include "../src/core/graph_run_identity.h"
#include "../src/core/graph_model.h"
#include "../src/core/graph_document.h"
#include "../src/core/graph_fingerprint.h"
#include "../src/core/graph_node_factory.h"
#include "../src/core/studio_recording.h"
#include "../src/gui/subgraph_document.h"
#include "../src/gui/data_studio/prepare_view.h"
#include "../src/gui/node_config_dialog.h"
#include "../src/gui/node_editor.h"
#include "../src/gui/node_import_guardrails.h"
#include "../src/gui/loaders/data_loader.h"

#include <imgui.h>
#include <imnodes.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace gui {
struct SavedGraphTestAccess {
    static bool PipelineFinished(NodeEditor& editor) {
        editor.SyncPipelineExecutionVisualization();
        return !editor.pipeline_execution_active_;
    }
    static bool HasError(const NodeEditor& editor, int id, const std::string& reason) {
        const auto& states = editor.node_execution_states_;
        const auto& errors = editor.node_execution_errors_;
        return states.contains(id) && states.at(id) == NodeExecutionState::Error &&
               errors.contains(id) && errors.at(id) == reason;
    }
    static bool Refused(const NodeEditor& editor) { return editor.load_refusal_pending_; }
    static std::string OpenStep(cyxwiz::PrepareView& view, int id) {
        view.Select(id);
        view.LoadStep(view.selected_);
        return view.pane_.Text();
    }
    static void Edit(cyxwiz::PrepareView& view, const std::string& text) { view.pane_.Editor().SetText(text); }
    static bool SaveStep(cyxwiz::PrepareView& view) { return view.SaveDraft(); }
    static void LeaveSql(cyxwiz::PrepareView& view) { view.LoadStep(-1); }
    static void AddExpandedGroupWithDeletedStep(NodeEditor& editor) {
        MLNode wrapper{};
        wrapper.id = 901;
        wrapper.type = NodeType::Subgraph;
        editor.nodes_.push_back(wrapper);
        SubgraphData data{};
        data.subgraph_node_id = wrapper.id;
        data.expanded = true;
        MLNode stored{};
        stored.id = 902;
        stored.type = NodeType::SQLQuery;
        stored.parameters["query"] = "SELECT 1";
        data.internal_nodes.push_back(stored);
        editor.subgraphs_.push_back(std::move(data));
    }
    static std::optional<size_t> Fingerprint(NodeEditor& editor) { return editor.GraphFingerprint(); }
    static bool Save(NodeEditor& editor, const std::string& path) { return editor.SaveGraph(path); }
    // The question about unsaved changes (ConfirmReplaceUnsaved) is open.
    static bool Asking(const NodeEditor& editor) { return editor.replace_question_.has_value(); }
    static std::string AskError(const NodeEditor& editor) {
        return editor.replace_question_ ? editor.replace_question_->error : std::string();
    }
    // What the frame loop's check would find after an edit.
    static void MarkChanged(NodeEditor& editor) { editor.unsaved_ = true; }
    static void SetFile(NodeEditor& editor, const std::string& path) { editor.current_file_path_ = path; }
    static void Delete(NodeEditor& editor, int id) { editor.DeleteNodes({id}, true); }
    static void Undo(NodeEditor& editor) { editor.Undo(); }
    static void Redo(NodeEditor& editor) { editor.Redo(); }
};
}  // namespace gui

namespace {

namespace fs = std::filesystem;
using gui::SavedGraphTestAccess;

int g_checks = 0;

void Check(bool condition, const std::string& message) {
    ++g_checks;
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

// The saved graph feeds both the editor and the headless training runtime.
// Slot indexes own the wiring. A historical run also needs the same pin IDs.
void CheckRecordingRoundTrip(const fs::path& root) {
    using namespace cyxwiz;
    using gui::NodeType;
    int next_node = 1, next_pin = 1;
    std::vector<gui::MLNode> nodes;
    for (auto type : {NodeType::DataInput, NodeType::DataSplit, NodeType::DataLoader, NodeType::Dense,
                      NodeType::ReLU, NodeType::Dense})
        nodes.push_back(gui::CreateGraphNode(type, "Step " + std::to_string(next_node), next_node, next_pin));
    std::vector<gui::NodeLink> links;
    for (const auto& [a, b] : {std::pair{0, 1}, {1, 2}, {2, 3}, {3, 4}, {3, 5}}) {
        links.push_back({int(links.size()) + 1, nodes[a].id, nodes[a].outputs.at(0).id,
                         nodes[b].id, nodes[b].inputs.at(0).id});
    }
    auto write = [&] {
        auto doc = gui::detail::CreateSerializedGraphDocument("2.1");
        gui::detail::WriteEditorGraphContent(doc, nodes, links, {}, {});
        return doc;
    };
    auto record = [&root](const auto& n, const auto& l) {
        return RecordStudioGraph(root, ModelGraphHash(n, l), n, l);
    };
    {
        auto trained = nodes;
        auto& source = trained.front().parameters;
        source["memory_bytes"] = "10500";
        source["file_path"] = "train.csv";
        source["label_column"] = "class";
        source["loaded_rows"] = "150";
        const auto held = StudioRecording::Decode(record(trained, links).Encode());
        auto disk = trained;
        disk.front().parameters["memory_bytes"] = "11250";
        const auto current = record(disk, links);
        Check(held.revision != current.revision && MatchStudioGraph(held, current, 4).allowed,
              "input storage estimates do not change replay or replace the original revision");
        disk.front().parameters.erase("memory_bytes");
        Check(MatchStudioGraph(held, record(disk, links), 4).allowed, "estimate absent before loading");
        for (const auto* key : {"file_path", "label_column", "loaded_rows", "delimiter"}) {
            auto edit = disk;
            edit.front().parameters[key] = "changed";
            Check(!MatchStudioGraph(held, record(edit, links), 4).allowed, std::string("input edit: ") + key);
        }
        disk[3].parameters["memory_bytes"] = "150";
        Check(!MatchStudioGraph(held, record(disk, links), 4).allowed, "same key on a model node is a real edit");
        auto changed = current;
        changed.project += "other";
        Check(!MatchStudioGraph(held, changed, 4).allowed, "memory estimate cannot cross projects");
        changed = current;
        changed.edges.pop_back();
        Check(!MatchStudioGraph(held, changed, 4).allowed, "memory estimate cannot hide a wire change");
        changed = current;
        changed.nodes.front().pins.front()[2]++;
        Check(!MatchStudioGraph(held, changed, 4).allowed, "memory estimate cannot hide a pin type change");
        auto legacy = nlohmann::json::parse(held.Encode());
        legacy.erase("replay_revision");
        auto old = StudioRecording::Decode(legacy.dump());
        Check(!MatchStudioGraph(old, current, 4).allowed && MatchStudioGraph(old, held, 4).allowed,
              "without a checkpoint older records still require the exact revision");
        auto checkpoint = gui::detail::CreateSerializedGraphDocument("2.1");
        gui::detail::WriteEditorGraphContent(checkpoint, trained, links, {}, {});
        Check(!RestoreStudioReplayRevision(old, "broken") && !RestoreStudioReplayRevision(old, write().dump()) &&
              !MatchStudioGraph(old, current, 4).allowed, "bad or unrelated checkpoint is insufficient");
        Check(RestoreStudioReplayRevision(old, checkpoint.dump()) && MatchStudioGraph(old, current, 4).allowed &&
              old.revision == held.revision, "recover only from the original checkpoint graph");
    }
    auto read = [](const nlohmann::json& doc) {
        GraphDocument loaded;
        std::string error;
        const bool ok = ParseGraphDocument(doc.dump(), loaded, error);
        Check(ok, "load graph for debugger: " + error);
        return loaded;
    };
    auto prior = write();
    for (auto& n : prior["nodes"]) n.erase("pin_identity_v1");
    const auto saved = record(nodes, links);
    const auto loaded = read(prior);
    const auto reopened = record(loaded.nodes, loaded.links);
    const auto match = MatchStudioGraph(saved, reopened, nodes[3].id);
    Check(match.allowed && match.changed.empty(), "unchanged older graph must match, got " + match.reason +
          " (first output " + std::to_string(links.front().from_pin) + " -> " +
          std::to_string(loaded.links.front().from_pin) + ")");
    Check(loaded.nodes[1].inputs.size() == 3 && saved.nodes[1].pins == reopened.nodes[1].pins,
          "unconnected validation and test inputs retain their identity");
    gui::NodeEditor editor;
    Check(editor.LoadGraphFromString(prior.dump()), "editor opens older saved graph");
    Check(MatchStudioGraph(saved, record(editor.GetNodes(), editor.GetLinks()), nodes[3].id).allowed,
          "editor and headless graph identify the same saved run");

    // Slots, not stale endpoint numbers, decide where the wire goes.
    auto moved = prior;
    moved["links"][0]["to_pin_index"] = 1;
    const auto routed = read(moved);
    Check(routed.links.front().to_pin == routed.nodes[1].inputs.at(1).id &&
          !MatchStudioGraph(saved, record(routed.nodes, routed.links), nodes[1].id).allowed,
          "older link rerouted to validation is a real edit");

    // Simulate gaps from deletion, an unused input and a fan-out. Node order
    // on disk is not the allocation order. The next edit needs a fresh ID.
    const auto sparse = [](int id) { return 1000 - id * 7; };
    for (auto& node : nodes) {
        for (auto& pin : node.inputs) pin.id = sparse(pin.id);
        for (auto& pin : node.outputs) pin.id = sparse(pin.id);
    }
    for (auto& link : links) {
        link.from_pin = sparse(link.from_pin);
        link.to_pin = sparse(link.to_pin);
    }
    std::swap(nodes[3], nodes[5]);
    auto doc = write();
    const auto original = record(nodes, links);
    auto reopened_sparse = read(doc);
    const auto after = record(reopened_sparse.nodes, reopened_sparse.links);
    Check(MatchStudioGraph(original, after, 4).allowed && reopened_sparse.next_pin_id > sparse(1),
          "nonconsecutive IDs survive and future allocations remain unique");
    gui::NodeEditor second;
    Check(second.LoadGraphFromString(doc.dump()), "open nonconsecutive IDs in the editor");
    const auto file = root / "pin-identity.cyxgraph";
    Check(SavedGraphTestAccess::Save(second, file.string()), "save reopened graph through the editor");
    gui::NodeEditor third;
    Check(third.LoadGraph(file.string()) && !third.HasUnsavedGraph() &&
          MatchStudioGraph(original, record(third.GetNodes(), third.GetLinks()), 4).allowed,
          "repeated editor save and disk reopen stay linked and clean");

    auto edited = doc;
    edited["links"][0]["to_pin_index"] = 2;
    const auto changed = read(edited);
    const auto rewired = MatchStudioGraph(original, record(changed.nodes, changed.links), 2);
    Check(!rewired.allowed && rewired.changed.size() == 2 &&
          changed.links[0].to_pin == changed.nodes[1].inputs[2].id,
          "changed test wire reports only the removed and added directed endpoints");
    edited = doc;
    edited["nodes"][3]["parameters"]["units"] = "999";
    const auto resized = read(edited);
    const auto settings = MatchStudioGraph(original, record(resized.nodes, resized.links), 4);
    Check(!settings.allowed && settings.changed.empty() && settings.reason == "Graph revision changed",
          "a parameter edit differs from a rewire");
    const auto foreign = RecordStudioGraph(root / "another-project", after.revision,
                                           reopened_sparse.nodes, reopened_sparse.links);
    Check(!MatchStudioGraph(original, foreign, 4).allowed, "saved IDs do not allow cross-project selection");

    // Never apply a partial, malformed or stale map. All links must still
    // resolve against factory slots and no saved ID can leak into allocation.
    auto fallback = [&](nlohmann::json bad) {
        const auto result = read(bad);
        Check(result.nodes[0].outputs[0].id < 100 && result.next_pin_id < 100 &&
              result.links[0].to_pin == result.nodes[1].inputs[0].id &&
              !MatchStudioGraph(original, record(result.nodes, result.links), 1).allowed,
              "unsafe pin metadata falls back as a whole");
    };
    for (const auto& value : std::vector<nlohmann::json>{0, -1, 1.5, "12", 2147483647, 4294967297ULL, sparse(1)}) {
        auto bad = doc;
        bad["nodes"][1]["pin_identity_v1"][0][1] = value;
        fallback(bad);
    }
    auto missing = doc;
    missing["nodes"].back().erase("pin_identity_v1");
    fallback(missing);
    for (int field : {0, 2, 3}) {
        auto bad = doc;
        bad["nodes"][1]["pin_identity_v1"][0][field] = 99;
        fallback(bad);
    }
}

constexpr int kDataInputId = 1;
constexpr int kDenseId = 2;

// A small time-to-event table: two features, a time and an event flag.
void WriteTable(const fs::path& path) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << "x1,x2,time,event\n";
    for (int i = 0; i < 40; ++i)
        out << (i * 0.25) << "," << (40 - i) * 0.5 << "," << (i % 7 + 1) << "," << (i % 3 == 0 ? 1 : 0) << "\n";
}

// The graph as a user saves it before its data was ever loaded: the Data
// Input's settings, no load facts. `description`: the line under the Data
// Input (a graph copied from another keeps that one's).
std::string GraphText(const fs::path& table, const std::string& description = "") {
    nlohmann::json document = gui::detail::CreateSerializedGraphDocument("2.1");
    document["nodes"] = nlohmann::json::array(
        {{{"id", kDataInputId},
          {"type", static_cast<int>(gui::NodeType::DataInput)},
          {"name", "Data Input"},
          {"description", description},
          {"parameters",
           {{"source_type", "file"},
            {"file_category", "tabular"},
            {"file_type", "csv"},
            {"file_path", table.generic_string()},
            {"has_header", "true"},
            {"delimiter", ","},
            {"label_column", "time"},
            {"event_column", "event"}}},
          {"pos_x", 0.0},
          {"pos_y", 0.0}},
         {{"id", kDenseId},
          {"type", static_cast<int>(gui::NodeType::Dense)},
          {"name", "Dense"},
          {"description", ""},
          {"parameters", {{"units", "1"}}},
          {"pos_x", 300.0},
          {"pos_y", 0.0}}});
    document["links"] = nlohmann::json::array();
    return document.dump(2);
}

// What Train does with a Data Input a reopened graph has not loaded:
// the dialog's Apply, then its result each frame until the load ends.
void LoadAsTrainDoes(gui::NodeEditor& editor, const std::optional<size_t>& saved, const char* when) {
    gui::MLNode* node = editor.GetNodeForConfiguration(kDataInputId);
    Check(node != nullptr, std::string(when) + ": the Data Input is on the canvas");
    gui::DataInputDialog dialog(node);
    dialog.SetNodeEditor(&editor);
    dialog.Apply();
    // The title showed the mark as soon as Train was pressed.
    Check(SavedGraphTestAccess::Fingerprint(editor) == saved,
          std::string(when) + ": starting the load Train needs does not change the saved graph");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (dialog.IsBusy() && std::chrono::steady_clock::now() < deadline) {
        dialog.PollLoad();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    dialog.PollLoad();
    Check(!dialog.IsBusy(), std::string(when) + ": the load ends");
    Check(node->parameters["data_loaded"] == "true",
          std::string(when) + ": the table loads (" + dialog.LoadMessage() + ")");
    // ... and kept it after the run, with no edit.
    Check(SavedGraphTestAccess::Fingerprint(editor) == saved,
          std::string(when) + ": the loaded data is not a change to the saved graph (node line '" +
              node->description + "')");
}

// Another graph to open: one layer.
std::string OtherGraphText() {
    nlohmann::json document = gui::detail::CreateSerializedGraphDocument("2.1");
    document["nodes"] = nlohmann::json::array({{{"id", 7},
                                                {"type", static_cast<int>(gui::NodeType::Dense)},
                                                {"name", "Other"},
                                                {"parameters", {{"units", "8"}}},
                                                {"pos_x", 0.0},
                                                {"pos_y", 0.0}}});
    document["links"] = nlohmann::json::array();
    return document.dump(2);
}

// The graph on the canvas is still the first one (its Data Input and Dense).
bool StillFirstGraph(gui::NodeEditor& editor) {
    return editor.GetNodes().size() == 2 && editor.GetNodeForConfiguration(kDataInputId) != nullptr;
}

// Opening another graph while the canvas has unsaved changes does not
// replace them before the user answers.
void CheckPrepareSwitches() {
    using gui::NodeType;
    using cyxwiz::studio::GraphNode;
    using json = nlohmann::json;
    auto doc = gui::detail::CreateSerializedGraphDocument("2.1");
    const auto node = [](int id, NodeType type, const char* name, json params) {
        return json{{"id", id}, {"type", static_cast<int>(type)}, {"name", name}, {"parameters", params},
                    {"pos_x", 200.0 * id}, {"pos_y", 0.0}};
    };
    const auto sql = [&](int id, const char* name, const char* query) {
        return node(id, NodeType::SQLQuery, name,
                    {{"sql_contract_version", "1"}, {"input_alias", "input"}, {"query", query}});
    };
    const auto group = [](int owner, bool expanded, const json& step) {
        const auto pins = json::array({{{"node_id", step.at("id")}, {"pin_index", 0}}});
        return json{{"node_id", owner}, {"expanded", expanded}, {"nodes", json::array({step})},
                    {"links", json::array()}, {"inputs", pins}, {"outputs", pins}};
    };
    const json recipe{{"recipe_role", "preparation_recipe"}, {"recipe_contract_version", "2"}};
    const char* original = "SELECT * FROM input WHERE f0 >= 32";
    const char* draft = "SELECT * FROM input WHERE f0 >= 3";
    const char* beta = "SELECT * FROM input LIMIT 8";
    doc["nodes"] = json::array({node(2, NodeType::Subgraph, "A", recipe), node(3, NodeType::Subgraph, "B", recipe),
                                sql(4, "Loose", "SELECT * FROM input LIMIT 3")});
    doc["links"] = json::array();
    doc["subgraph_contract_version"] = 1;
    doc["subgraphs"] = json::array({group(2, false, sql(12, "Alpha", original)), group(3, true, sql(13, "Beta", beta))});
    gui::NodeEditor editor;
    Check(editor.LoadGraphFromString(doc.dump()), "load collapsed, expanded and loose SQL steps");
    std::vector<GraphNode> rows;
    for (int id : {2, 3, 4, 12, 13}) {
        const auto* live = editor.FindStep(id);
        Check(live != nullptr, "step is available");
        auto& row = rows.emplace_back();
        row.id = id;
        row.type = live->type;
        row.name = live->name;
        if (row.type == NodeType::Subgraph) {
            const auto summary = editor.GetSubgraphSummary(id);
            row.recipe = summary.recipe;
            for (const auto& step : summary.steps) row.recipe_steps.push_back(step.id);
        }
    }
    const cyxwiz::studio::GraphSnapshot snapshot(std::move(rows));
    cyxwiz::PrepareView view;
    const auto refresh = [&] { view.SetGraph(&editor, snapshot, {2, 3, 4, 12, 13}); };
    refresh();
    const auto open = [&](int id) { return SavedGraphTestAccess::OpenStep(view, id); };
    Check(open(12) == original, "load collapsed Alpha");
    SavedGraphTestAccess::Edit(view, draft);
    SavedGraphTestAccess::LeaveSql(view);
    refresh();
    Check(open(12) == draft, "visiting a non-SQL step parks Alpha before refreshing");
    Check(open(13) == beta, "switch to expanded Beta without carrying over Alpha's query");
    SavedGraphTestAccess::Edit(view, "SELECT * FROM input LIMIT 5");
    refresh();
    Check(open(4) == "SELECT * FROM input LIMIT 3", "loose SQL step is independent");
    Check(open(12) == draft && editor.FindStep(12)->parameters.at("query") == original,
          "returning to Alpha restores its edits without writing the graph");
    Check(SavedGraphTestAccess::SaveStep(view) && editor.FindStep(12)->parameters.at("query") == draft,
          "explicit save updates the collapsed step");
    Check(open(13) == "SELECT * FROM input LIMIT 5" && editor.FindStep(13)->parameters.at("query") == beta,
          "Beta has its own unsaved draft");
    Check(editor.SetStepParameters(13, {{"query", "SELECT 42"}}, {}, ""), "simulate an external edit");
    Check(!SavedGraphTestAccess::SaveStep(view) && editor.FindStep(13)->parameters.at("query") == "SELECT 42",
          "saving a stale draft does not overwrite a newer query");
    Check(open(13) == "SELECT 42" && open(12) == draft, "reset accepts the external edit and keeps saved Alpha");
}

// A Data Input's Kaggle or Hugging Face source goes with the node, whichever
// edit takes it away. One that stayed would keep the others from deleting what
// its stopped download left.
void CheckSourcesGoWithTheirNodes(const fs::path& table) {
    gui::NodeEditor editor;
    Check(editor.LoadGraphFromString(GraphText(table)), "the graph loads from its text");
    std::weak_ptr<gui::HubSourceSession> source = editor.HubSourceOf(kDataInputId);
    const auto gone = [&] { return source.expired() && !editor.FindHubSource(kDataInputId); };

    const std::vector<gui::MLNode> nodes = editor.GetNodes();
    const std::vector<gui::NodeLink> links = editor.GetLinks();
    editor.ReplaceWithEditedGraph(nodes, links);
    Check(!source.expired() && editor.FindHubSource(kDataInputId) == source.lock(), "an edit that keeps the Data Input keeps its source");
    std::vector<gui::MLNode> others = nodes;
    std::erase_if(others, [](const gui::MLNode& node) { return node.id == kDataInputId; });
    editor.ReplaceWithEditedGraph(others, links);
    Check(editor.GetNodes().size() == 1 && gone(), "an edit that drops the Data Input drops its source");

    SavedGraphTestAccess::Undo(editor);
    Check(editor.GetNodeForConfiguration(kDataInputId) != nullptr && gone(), "an undo brings the node back, not the source");
    source = editor.HubSourceOf(kDataInputId);
    SavedGraphTestAccess::Redo(editor);
    Check(editor.GetNodes().size() == 1 && gone(), "a redo that takes the node away takes its source");
    SavedGraphTestAccess::Undo(editor);
    source = editor.HubSourceOf(kDataInputId);
    SavedGraphTestAccess::Delete(editor, kDataInputId);
    Check(editor.GetNodes().size() == 1 && gone(), "deleting the node deletes its source");
}

void CheckAsyncGraphOpen(const fs::path& table, const fs::path& other) {
    using cyxwiz::studio_toolbar::ReplaceAnswer;
    auto& tasks = cyxwiz::AsyncTaskManager::Instance();
    tasks.Initialize(1);
    const auto pump = [&](auto done) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        do {
            tasks.ProcessCompletedCallbacks();
            if (done()) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        } while (std::chrono::steady_clock::now() < deadline);
        Check(false, "graph read completed on the UI thread in time");
    };
    const auto broken = other.parent_path() / "broken.cyxgraph";
    std::ofstream(broken) << "{";
    int opened = 0;
    const auto ui = std::this_thread::get_id();
    const auto success = [&] {
        Check(std::this_thread::get_id() == ui, "only the UI thread finishes opening the graph");
        ++opened;
    };
    {
        gui::NodeEditor editor;
        Check(editor.LoadGraphFromString(GraphText(table)), "initial graph for a deferred open");
        Check(editor.RequestGraphOpen(other.string(), success) && SavedGraphTestAccess::Asking(editor),
              "async open asks before reading over unsaved edits");
        editor.AnswerReplaceQuestion(ReplaceAnswer::DontSave);
        Check(StillFirstGraph(editor) && !opened, "dispatch does not replace the current graph inline");
        editor.GetNodeForConfiguration(kDenseId)->parameters["units"] = "77";
        pump([&] { return SavedGraphTestAccess::Asking(editor); });
        Check(StillFirstGraph(editor) && !opened, "a new edit requires a fresh decision");
        editor.AnswerReplaceQuestion(ReplaceAnswer::KeepWorking);
        Check(StillFirstGraph(editor) && !opened, "the later edit survives Keep working");
        Check(editor.RequestGraphOpen(other.string(), success), "retry accepted");
        editor.AnswerReplaceQuestion(ReplaceAnswer::DontSave);
        pump([&] { return opened == 1; });
        Check(editor.GetCurrentFilePath() == other.string() && editor.GetNodeForConfiguration(7),
              "the accepted graph replaces the canvas once");
        const auto previous = cyxwiz::GraphDataSearchDirectory();
        Check(editor.RequestGraphOpen(broken.string(), success), "bad JSON can be queued");
        pump([&] { return SavedGraphTestAccess::Refused(editor); });
        Check(opened == 1 && editor.GetCurrentFilePath() == other.string() && editor.GetNodeForConfiguration(7) &&
                  cyxwiz::GraphDataSearchDirectory() == previous, "a failed read leaves the graph and data root alone");
    }
    {
        gui::NodeEditor editor;
        Check(editor.RequestGraphOpen(other.string(), success), "start a superseded read");
        Check(editor.RequestGraphOpen(broken.string(), success), "request a different file before delivery");
        pump([&] { return SavedGraphTestAccess::Refused(editor); });
        Check(editor.GetNodes().empty() && opened == 1, "latest request wins even if it fails");
        Check(editor.RequestGraphOpen(other.string(), success), "queue a read before editor destruction");
    }
    {
        // One worker processes earlier submissions before this sentinel.
        gui::NodeEditor editor;
        Check(editor.RequestGraphOpen(other.string(), success), "queue a read before a new graph");
        Check(editor.LoadGraphFromString(GraphText(table)), "replace the graph before callback delivery");
        gui::NodeEditor sentinel;
        Check(sentinel.RequestGraphOpen(broken.string()), "submit sentinel");
        pump([&] { return SavedGraphTestAccess::Refused(sentinel); });
        Check(StillFirstGraph(editor) && opened == 1, "destroyed and replaced editors ignore old completions");
    }
    {
        // Exercise the real worker, editor snapshot and badge, including
        // validation errors raised before the first data step starts.
        gui::NodeEditor editor;
        auto doc = nlohmann::json::parse(GraphText(table));
        auto& orphan = doc["nodes"][1];
        const int orphan_id = orphan.at("id").get<int>();
        orphan["type"] = static_cast<int>(gui::NodeType::Normalize);
        orphan["name"] = "Orphan Normalize";
        orphan["parameters"] = {{"axis", "column"}};
        Check(editor.LoadGraphFromString(doc.dump()), "load graph with disconnected Normalize");
        Check(editor.ExecuteDataPipeline(), "submit graph through the editor");
        pump([&] { return SavedGraphTestAccess::PipelineFinished(editor); });
        const auto& facts = editor.GetNodeRunFacts();
        Check(facts.contains(orphan_id) && facts.at(orphan_id).error.find("requires an input connection") !=
                  std::string::npos && SavedGraphTestAccess::HasError(editor, orphan_id, facts.at(orphan_id).error),
              "canvas badge and Studio facts show the same error from the asynchronous run");
    }
    tasks.Shutdown();
}

void CheckOpeningAsksFirst(const fs::path& table, const fs::path& other) {
    using cyxwiz::studio_toolbar::ReplaceAnswer;
    const auto is_other = [](gui::NodeEditor& editor) {
        return editor.GetNodes().size() == 1 && editor.GetNodeForConfiguration(7) != nullptr;
    };
    {
        gui::NodeEditor editor;
        Check(editor.LoadGraphFromString(GraphText(table)), "the first graph loads");
        Check(editor.HasUnsavedGraph(), "an imported graph has not been saved");
        editor.LoadGraph(other.string());
        Check(StillFirstGraph(editor), "opening another graph does not replace unsaved changes without asking");
        Check(SavedGraphTestAccess::Asking(editor), "opening another graph over unsaved changes asks");

        // Keep working: nothing changes and nothing is asked any more.
        editor.AnswerReplaceQuestion(ReplaceAnswer::KeepWorking);
        Check(StillFirstGraph(editor) && !SavedGraphTestAccess::Asking(editor), "Keep working keeps the graph");
        Check(editor.HasUnsavedGraph(), "Keep working keeps its changes unsaved");

        // Don't save: the opening goes on as asked.
        Check(!editor.LoadGraph(other.string()), "asked again, the graph is not loaded yet");
        editor.AnswerReplaceQuestion(ReplaceAnswer::DontSave);
        Check(is_other(editor) && !SavedGraphTestAccess::Asking(editor), "Don't save opens the other graph");
        Check(!editor.HasUnsavedGraph() && editor.GetCurrentFilePath() == other.string(),
              "the opened graph is its file, with nothing unsaved");
        // Nothing unsaved: the next opening goes on without a question.
        Check(editor.LoadGraph(other.string()) && !SavedGraphTestAccess::Asking(editor),
              "a graph without unsaved changes is replaced without asking");
    }
    {
        // An opening that does more than load (the Asset Browser's brings the
        // Studio to the front) asks once, and its retry does not ask again.
        gui::NodeEditor editor;
        Check(editor.LoadGraphFromString(GraphText(table)), "the first graph loads again");
        int opened = 0;
        const auto open = [&]() {
            if (editor.LoadGraph(other.string())) ++opened;
        };
        Check(!editor.ConfirmReplaceUnsaved("other.cyxgraph", open), "the outer opening asks");
        Check(opened == 0, "nothing opens before the answer");
        editor.AnswerReplaceQuestion(ReplaceAnswer::DontSave);
        Check(opened == 1 && is_other(editor) && !SavedGraphTestAccess::Asking(editor),
              "the answer runs the whole opening once, without a second question");
    }
    {
        // Save: a save that fails keeps the graph and the question, and says so.
        const fs::path saved_graph = other.parent_path() / "first.cyxgraph";
        {
            gui::NodeEditor written;
            Check(written.LoadGraphFromString(GraphText(table)), "the first graph loads to be saved");
            Check(SavedGraphTestAccess::Save(written, saved_graph.string()), "the first graph saves");
        }
        gui::NodeEditor editor;
        Check(editor.LoadGraph(saved_graph.string()), "the saved first graph opens");
        editor.GetNodeForConfiguration(kDenseId)->parameters["units"] = "4";
        SavedGraphTestAccess::MarkChanged(editor);
        SavedGraphTestAccess::SetFile(editor, (other.parent_path() / "missing" / "first.cyxgraph").string());
        Check(!editor.LoadGraph(other.string()), "a changed saved graph asks before it is replaced");
        editor.AnswerReplaceQuestion(ReplaceAnswer::Save);
        Check(StillFirstGraph(editor) && SavedGraphTestAccess::Asking(editor),
              "a failed save keeps the graph and the question");
        Check(!SavedGraphTestAccess::AskError(editor).empty(), "the question says why nothing was replaced");
        Check(editor.HasUnsavedGraph(), "the graph is still unsaved after a failed save");

        // Save to where it can be written: saved, then replaced.
        SavedGraphTestAccess::SetFile(editor, saved_graph.string());
        editor.AnswerReplaceQuestion(ReplaceAnswer::Save);
        Check(is_other(editor) && !SavedGraphTestAccess::Asking(editor), "a saved graph is then replaced");
        std::ifstream file(saved_graph);
        const nlohmann::json written = nlohmann::json::parse(file);
        bool units_saved = false;
        for (const auto& node : written["nodes"])
            if (node.value("id", 0) == kDenseId) units_saved = node["parameters"].value("units", "") == "4";
        Check(units_saved, "Save wrote the change before the other graph opened");
    }
}

// The rule itself, on documents: what it leaves out and what it keeps.
void CheckDocumentRule() {
    const int data_input = static_cast<int>(gui::NodeType::DataInput);
    const int data_loader = static_cast<int>(gui::NodeType::DataLoader);
    nlohmann::json input = {{"id", 1},
                            {"type", data_input},
                            {"name", "Data Input"},
                            {"description", "images/"},
                            {"parameters",
                             {{"folder_path", "data/images/"},
                              {"file_category", "image"},
                              {"data_loaded", "true"},
                              {"loaded_rows", "120"},
                              {"dataset_name", "images_2"},
                              {"label_column", ""},
                              {"_meta_status", "ready"},
                              {"image_layout", "1"}}}};
    nlohmann::json loader = {{"id", 2},
                             {"type", data_loader},
                             {"name", "Data Loader"},
                             {"parameters", {{"epochs", "10"}, {"batch_size", "32"}, {"data_loaded", "true"}}}};
    nlohmann::json document = {{"nodes", nlohmann::json::array({input})},
                               {"links", nlohmann::json::array()},
                               {"subgraphs", nlohmann::json::array({{{"nodes", nlohmann::json::array({loader})}}})}};
    const nlohmann::json kept = cyxwiz::WithoutSessionState(document);
    const auto& node = kept["nodes"][0];
    Check(!node.contains("description"), "the line Apply writes under a folder source is left out");
    for (const char* key : {"data_loaded", "loaded_rows", "dataset_name", "label_column", "_meta_status"})
        Check(!node["parameters"].contains(key), std::string("left out: ") + key);
    for (const char* key : {"folder_path", "file_category", "image_layout"})
        Check(node["parameters"].contains(key), std::string("kept: ") + key);
    const auto& inner = kept["subgraphs"][0]["nodes"][0]["parameters"];
    Check(!inner.contains("data_loaded"), "a subgraph's nodes lose their load state too");
    Check(inner.value("epochs", "") == "10" && inner.value("batch_size", "") == "32",
          "the Data Loader's epochs and batch size are settings of the saved graph");

    input["description"] = "Scans from the second clinic";
    document["nodes"][0] = input;
    Check(cyxwiz::WithoutSessionState(document)["nodes"][0].value("description", "") == "Scans from the second clinic",
          "a description the user typed is kept");
    input["description"] = "survival.csv (CyxCloud)";
    input["parameters"] = {{"source_type", "cloud"}, {"cloud_file_name", "survival.csv"}};
    document["nodes"][0] = input;
    Check(!cyxwiz::WithoutSessionState(document)["nodes"][0].contains("description"),
          "the line a CyxCloud source's Apply writes is left out");
}

// A completed load's line under a Data Input is what this session loaded,
// whichever source it names: a graph copied from another and given a new
// file (or a file path changed in Properties) keeps the old line until its
// next load rewrites it, and that rewrite is not an edit. Each loader builds
// its line from the shared shapes (data_input_parameters.h), so the rule
// knows every one of them; a description the user typed stays a setting.
void CheckLoadLines() {
    const int data_input = static_cast<int>(gui::NodeType::DataInput);
    const nlohmann::json table_source = {{"file_path", "exports/second_view.parquet"}, {"file_category", "tabular"}};
    const auto left_out = [&](const std::string& description) {
        const nlohmann::json document = {
            {"nodes", nlohmann::json::array({{{"id", 1},
                                              {"type", data_input},
                                              {"name", "Features"},
                                              {"description", description},
                                              {"parameters", table_source}}})},
            {"links", nlohmann::json::array()}};
        return !cyxwiz::WithoutSessionState(document)["nodes"][0].contains("description");
    };
    Check(left_out("first_view.parquet\n1146 rows, 234 cols"),
          "a load line naming the file the graph was copied with is left out");

    // Each loader's own line, as the dialog writes it after a load.
    struct Case {
        int backend;
        int64_t rows, cols;
        size_t classes;
        const char* expected;
        bool unlabeled = false;
    };
    for (const Case& c : {Case{1, 1146, 234, 0, "1146 rows, 234 cols"},
                          Case{2, 52681, 12, 0, "52681 rows, 12 cols (disk-backed)"},
                          Case{3, 120, 0, 3, "120 images, 3 classes"},
                          Case{4, 80, 0, 4, "80 audio files, 4 classes"},
                          Case{4, 7, 0, 1, "7 audio files, no labels", true},
                          Case{4, 80, 0, 0, "80 recordings with text"},
                          Case{5, 500, 0, 2, "500 samples, 2 classes"}}) {
        cyxwiz::loaders::AsyncLoadState state;
        state.backend = c.backend;
        state.rows = c.rows;
        state.cols = c.cols;
        state.num_classes = c.classes;
        state.unlabeled = c.unlabeled;
        state.source_path = "data/other_source";
        cyxwiz::loaders::DataLoader* loader = cyxwiz::loaders::GetByBackendTag(c.backend);
        Check(loader != nullptr, "a loader for backend " + std::to_string(c.backend));
        const std::string summary = loader->DescribeCompletedLoad(state).node_description_suffix;
        Check(summary == c.expected, "backend " + std::to_string(c.backend) + " writes '" + summary + "'");
        Check(cyxwiz::IsDataInputLoadSummary(summary), "recognised as a load summary: " + summary);
        Check(left_out(cyxwiz::DataInputLoadDescription("other_source", summary)),
              "its line under the node is left out whatever source it names: " + summary);
    }

    Check(!left_out("Scans from the second clinic\nkept for the audit"), "two lines the user typed are kept");
    Check(!left_out("Second clinic\n1146 rows and more"), "a second line that is not a load summary is kept");
    Check(!left_out("Second clinic\n1146 rows, 234 cols\nchecked"), "three lines are not a load line");
    Check(!left_out("data/first_view.parquet\n1146 rows, 234 cols"), "a path is not a source's name");

    // The run's identity does not read descriptions (TrainingGraphFingerprint
    // hashes type, name and settings; WithoutSessionState feeds only the
    // unsaved mark), so a stale line never changes it either.
    gui::MLNode stale{};
    stale.id = 1;
    stale.type = gui::NodeType::DataInput;
    stale.name = "Features";
    stale.parameters = {{"file_path", "exports/second_view.parquet"}, {"file_category", "tabular"}};
    stale.description = "first_view.parquet\n1146 rows, 234 cols";
    gui::MLNode fresh = stale;
    fresh.description = "second_view.parquet\n1146 rows, 234 cols";
    Check(cyxwiz::TrainingGraphFingerprint({stale}, {}) == cyxwiz::TrainingGraphFingerprint({fresh}, {}),
          "the run's fingerprint is the same with a stale or a fresh load line");
}

// When the mark appears, the log names what differs from the last save or
// load, so a change nobody typed (a run or a panel writing into the graph)
// can be traced to what wrote it.
void CheckChangeWords() {
    const fs::path table = "survival.csv";
    const std::string before = cyxwiz::WithoutSessionState(nlohmann::json::parse(GraphText(table))).dump();
    nlohmann::json edited = nlohmann::json::parse(before);
    edited["nodes"][1]["parameters"]["units"] = "4";
    edited["nodes"][1]["pos_x"] = 320.0;
    const std::string words = cyxwiz::GraphDocumentChanges(before, edited.dump());
    Check(words.find("node 'Dense' parameters/units: \"1\" -> \"4\"") != std::string::npos &&
              words.find("node 'Dense' pos_x: 300.0 -> 320.0") != std::string::npos,
          "the change is named by node and setting: " + words);
    Check(cyxwiz::GraphDocumentChanges(before, before) == "no difference", "the same graph: no difference");
    edited["nodes"][0]["parameters"]["delimiter"] = ";";
    edited["nodes"][0]["parameters"]["has_header"] = "false";
    Check(cyxwiz::GraphDocumentChanges(before, edited.dump(), 2).find("; and 2 more") != std::string::npos,
          "at most the asked number, then how many more: " + cyxwiz::GraphDocumentChanges(before, edited.dump(), 2));
}

}  // namespace

int main() {
    CheckDocumentRule();
    CheckLoadLines();
    CheckChangeWords();
    ImGui::CreateContext();
    ImNodes::CreateContext();
    {
        const fs::path work = fs::temp_directory_path() / "cyxwiz_saved_graph_unsaved";
        std::error_code ec;
        fs::remove_all(work, ec);
        fs::create_directories(work);
        const fs::path table = work / "survival.csv";
        const fs::path graph = work / "survival.cyxgraph";
        WriteTable(table);
        CheckRecordingRoundTrip(work);

        // A graph saved before its data was loaded, reopened, then trained.
        {
            gui::NodeEditor written;
            Check(written.LoadGraphFromString(GraphText(table)), "the graph loads from its text");
            Check(SavedGraphTestAccess::Save(written, graph.string()), "the graph saves");
        }
        {
            gui::NodeEditor editor;
            Check(editor.LoadGraph(graph.string()), "the saved graph opens");
            const auto saved = SavedGraphTestAccess::Fingerprint(editor);
            Check(saved.has_value(), "the opened graph can be compared");
            LoadAsTrainDoes(editor, saved, "a graph saved before any load");

            // Saved with its data loaded (the load facts are in the file).
            Check(SavedGraphTestAccess::Save(editor, graph.string()), "the loaded graph saves");
        }
        // The next session: the same graph, its data not in memory any more.
        cyxwiz::DataRegistry::Instance().UnloadAll();
        {
            gui::NodeEditor editor;
            Check(editor.LoadGraph(graph.string()), "the graph saved with its data loaded opens");
            const auto saved = SavedGraphTestAccess::Fingerprint(editor);
            Check(saved.has_value(), "the reopened graph can be compared");
            LoadAsTrainDoes(editor, saved, "a graph saved with its data loaded");

            // Real edits still count.
            gui::MLNode* input = editor.GetNodeForConfiguration(kDataInputId);
            const std::string line = input->description;
            input->description = "Patients followed for five years";
            Check(SavedGraphTestAccess::Fingerprint(editor) != saved, "a description the user typed is a change");
            input->description = line;
            input->parameters["label_column"] = "x2";
            Check(SavedGraphTestAccess::Fingerprint(editor) != saved, "another label column is a change");
            input->parameters["label_column"] = "time";
            Check(SavedGraphTestAccess::Fingerprint(editor) == saved, "the label column put back is no change");
            editor.GetNodeForConfiguration(kDenseId)->parameters["units"] = "4";
            Check(SavedGraphTestAccess::Fingerprint(editor) != saved, "a layer's setting is a change");
        }
        cyxwiz::DataRegistry::Instance().UnloadAll();

        // A graph copied from another and given this file: its Data Input's
        // line still names the other graph's file and what loaded there. The
        // run's load rewrites it, and that is not a change either.
        {
            const fs::path copied = work / "copied.cyxgraph";
            {
                gui::NodeEditor written;
                Check(written.LoadGraphFromString(GraphText(table, "first_view.parquet\n1146 rows, 234 cols")),
                      "the copied graph loads from its text");
                Check(SavedGraphTestAccess::Save(written, copied.string()), "the copied graph saves");
            }
            gui::NodeEditor editor;
            Check(editor.LoadGraph(copied.string()), "the copied graph opens");
            const auto saved = SavedGraphTestAccess::Fingerprint(editor);
            LoadAsTrainDoes(editor, saved, "a graph whose line names the file it was copied with");
            Check(editor.GetNodeForConfiguration(kDataInputId)->description.rfind("survival.csv\n", 0) == 0,
                  "the load wrote this file's line: " + editor.GetNodeForConfiguration(kDataInputId)->description);
        }
        cyxwiz::DataRegistry::Instance().UnloadAll();

        const fs::path other = work / "other.cyxgraph";
        {
            gui::NodeEditor written;
            Check(written.LoadGraphFromString(OtherGraphText()), "the other graph loads from its text");
            Check(SavedGraphTestAccess::Save(written, other.string()), "the other graph saves");
        }
        CheckOpeningAsksFirst(table, other);
        CheckAsyncGraphOpen(table, other);
        CheckPrepareSwitches();
        CheckSourcesGoWithTheirNodes(table);
        {
            gui::NodeEditor editor;
            SavedGraphTestAccess::AddExpandedGroupWithDeletedStep(editor);
            const auto summary = editor.GetSubgraphSummary(901);
            Check(summary.found && summary.expanded && summary.steps.empty(), "deleted step disappears from summary");
            Check(!editor.FindStep(902), "expanded group cannot resurrect a deleted step");
            Check(!editor.SetStepParameters(902, {{"query", "SELECT 2"}}, {}, ""),
                  "a stale editor cannot update a deleted step");
            Check(editor.GetSubgraphs().front().internal_nodes.front().parameters.at("query") == "SELECT 1",
                  "stored copy was untouched");
        }
        fs::remove_all(work, ec);
    }
    ImNodes::DestroyContext();
    ImGui::DestroyContext();
    std::cout << "saved graph unsaved: " << g_checks << " checks passed\n";
    return 0;
}
