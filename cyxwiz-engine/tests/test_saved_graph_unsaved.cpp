// The canvas graph's unsaved mark (NodeEditor::UpdateUnsavedState compares the
// graph as it would be saved with the last save or load).
//
// A run is not an edit: Train loads the Data Inputs a reopened graph has not
// loaded in this session (MainWindow::StartDataInputLoads, the same Apply as
// the dialog's OK), and what that load writes into the node about this
// session (data_loaded, loaded_rows, memory_bytes, dataset_name, the node's
// "file.csv / N rows" line) is not a change to the saved graph. A real edit
// still is. Headless: no frame loop, the check is called directly.
#include "../src/core/data_registry.h"
#include "../src/core/graph_model.h"
#include "../src/gui/node_config_dialog.h"
#include "../src/gui/node_editor.h"
#include "../src/gui/node_import_guardrails.h"

#include <imgui.h>
#include <imnodes.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <thread>

namespace gui {
struct SavedGraphTestAccess {
    static std::optional<size_t> Fingerprint(NodeEditor& editor) { return editor.GraphFingerprint(); }
    static bool Save(NodeEditor& editor, const std::string& path) { return editor.SaveGraph(path); }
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
// Input's settings, no load facts.
std::string GraphText(const fs::path& table) {
    nlohmann::json document = gui::detail::CreateSerializedGraphDocument("2.1");
    document["nodes"] = nlohmann::json::array(
        {{{"id", kDataInputId},
          {"type", static_cast<int>(gui::NodeType::DataInput)},
          {"name", "Data Input"},
          {"description", ""},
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

}  // namespace

int main() {
    ImGui::CreateContext();
    ImNodes::CreateContext();
    int result = 0;
    {
        const fs::path work = fs::temp_directory_path() / "cyxwiz_saved_graph_unsaved";
        std::error_code ec;
        fs::remove_all(work, ec);
        fs::create_directories(work);
        const fs::path table = work / "survival.csv";
        const fs::path graph = work / "survival.cyxgraph";
        WriteTable(table);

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
        fs::remove_all(work, ec);
    }
    ImNodes::DestroyContext();
    ImGui::DestroyContext();
    std::cout << "saved graph unsaved: " << g_checks << " checks passed\n";
    return result;
}
