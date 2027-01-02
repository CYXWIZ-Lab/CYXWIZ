// The Data Input's window drawn without one: the Columns page shows a file's
// columns before it is loaded, an old graph keeps its parameters to the byte,
// and what is chosen there is the node's own parameters (label_column,
// event_column, column_roles, selected_columns, column_types, column_reading),
// written at Apply, in one Undo step, and read by the Data Loader as they are.
// The checks of sounds and of number lists (core/column_checks.h) are stand-ins
// that open no file and say what they were asked.

#include "data_column_test_util.h"
#include "example_graph_test_util.h"
#include "paired_speech_graph_test_util.h"

#include "../src/core/arrow_dataset.h"
#include "../src/core/async_task_manager.h"
#include "../src/core/column_checks.h"
#include "../src/core/column_role_store.h"
#include "../src/core/data_loader_facts.h"
#include "../src/core/data_registry.h"
#include "../src/core/dataset_catalog.h"
#include "../src/core/graph_label_column.h"
#include "../src/core/graph_run_identity.h"
#include "../src/core/project_cache_dir.h"
#include "../src/gui/data_studio/profile_view.h"
#include "../src/gui/loaders/data_loader.h"
#include "../src/gui/node_config_dialog.h"
#include "../src/gui/node_editor.h"
#include "../src/gui/node_import_guardrails.h"
#include "../src/gui/subgraph_document.h"

#include <arrow/io/file.h>
#include <arrow/ipc/writer.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>
#include <parquet/arrow/writer.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <set>
#include <thread>

namespace {

struct {
    std::mutex mutex;
    int asked = 0;
    cyxwiz::ColumnCheckRequest last;
    std::atomic<bool> waits{false};  // until it is stopped
} stand_in;

void CheckedSounds(const cyxwiz::ColumnToCheck& of, std::vector<bool>& usable, cyxwiz::ColumnCheck& found) {
    {
        std::lock_guard lock(stand_in.mutex);
        ++stand_in.asked;
        stand_in.last = of.request;
        stand_in.last.stopped = nullptr;
    }
    while (stand_in.waits && !of.Stopped()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const std::string rows = std::to_string(usable.size());
    found.facts.push_back({"Checked", rows + " of " + rows + " files can be read", "", cyxwiz::CheckTone::Ok});
}

// Every row of a list that counts in the Mel's frames is off, and adds up with
// one frame every 200 samples at 16000 Hz.
void CheckedLists(const cyxwiz::ColumnToCheck& of, std::vector<bool>& usable, cyxwiz::ColumnCheck& found) {
    const auto counted = of.Reading().find(cyxwiz::kCountedInReading);
    if (counted == of.Reading().end()) return;
    const std::string rows = std::to_string(usable.size());
    if (counted->second == "mel_frames") {
        usable.assign(usable.size(), false);
        found.facts.push_back({"Checked", "0 of " + rows + " rows add up to their recording", "row 1 'wavs/u0.wav': 11 frames and 14 in the recording", cyxwiz::CheckTone::Error});
        found.hints.push_back({{{cyxwiz::kCountedInReading, "frames"}, {cyxwiz::kCountedHopReading, "200"}, {cyxwiz::kCountedRateReading, "16000"}},
                               "They add up with one frame every 200 samples at 16000 Hz.", "Use these frames"});
    } else {
        found.facts.push_back({"Checked", rows + " of " + rows + " rows add up to their recording", "", cyxwiz::CheckTone::Ok});
    }
}

}  // namespace

namespace gui {
struct SavedGraphTestAccess {
    static bool CanUndo(const NodeEditor& editor) { return editor.CanUndo(); }
    static void Undo(NodeEditor& editor) { editor.Undo(); }
    static void Redo(NodeEditor& editor) { editor.Redo(); }
};
}  // namespace gui

using namespace data_columns_test;

namespace {

namespace fs = std::filesystem;
using Graph = cyxwiz::test::paired_graph::Graph;
using T = gui::NodeType;
using Params = std::map<std::string, std::string>;

fs::path folder;

// What the screen says, for a check that failed.
std::string OnOneLine(std::string text) {
    std::replace_if(text.begin(), text.end(), [](char c) { return c == '\r' || c == '\n'; }, '|');
    return text.substr(0, 1500);
}

ImGuiID Id(ImGuiID seed, const char* label) { return ImHashStr(label, 0, seed); }
ImGuiID Id(ImGuiID seed, int n) { return ImHashData(&n, sizeof(n), seed); }

// The dialog over an editor, a frame at a time; what a frame wrote is in `text`.
class Screen {
public:
    explicit Screen(const Graph& graph) {
        auto document = gui::detail::CreateSerializedGraphDocument("2.1");
        gui::detail::WriteEditorGraphContent(document, graph.nodes, graph.links, {}, {});
        if (!editor.LoadGraphFromString(document.dump())) throw std::runtime_error("the graph does not open");
        for (const auto& node : editor.GetNodes()) {
            if (node.type == T::DataInput) input_ = node.id;
            if (node.type == T::DataLoader) loader_ = node.id;
            if (node.type == T::DataSplit) split_ = node.id;
        }
        Open();
    }
    void Open(int input) {
        input_ = input;
        Open();
    }
    void Open() {
        dialog = std::make_unique<gui::DataInputDialog>(Node());
        dialog->SetNodeEditor(&editor);
        dialog->Open();
    }

    gui::MLNode* Node() { return editor.GetNodeForConfiguration(input_); }
    const Params& Saved() { return Node()->parameters; }
    std::string Saved(const char* key) { return Saved().count(key) ? Saved().at(key) : "(not there)"; }

    // With `written` every row of a list is drawn, also those outside its window.
    void Frame(bool written = true) {
        cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();
        dialog->RebindNode(Node());
        ImGui::NewFrame();
        if (written) ImGui::LogToBuffer();
        dialog->Render();
        if (written) {
            text = ImGui::GetCurrentContext()->LogBuffer.c_str();
            ImGui::LogFinish();
        }
        ImGui::Render();
    }
    int DrawnInRows() { return Rows()->DrawList->VtxBuffer.Size; }
    bool Until(const std::function<bool()>& done) {
        for (int i = 0; i < 1500; ++i) {
            Frame();
            if (done()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return false;
    }
    void Tab(const char* name) {
        ImGuiContext& g = *ImGui::GetCurrentContext();
        for (int b = 0; b < g.TabBars.GetMapSize(); ++b) {
            ImGuiTabBar* bar = g.TabBars.TryGetMapData(b);
            for (int i = 0; bar && i < bar->Tabs.Size; ++i) {
                ImGuiTabItem* tab = &bar->Tabs[i];
                if (std::string(ImGui::TabBarGetTabName(bar, tab)) != name) continue;
                tab_ = tab->ID;
                ImGui::TabBarQueueFocus(bar, tab);
                Frame();
                Frame();
                return;
            }
        }
        throw std::runtime_error(std::string("no tab ") + name);
    }
    // The Columns page once it knows the columns.
    void Columns() {
        Frame();
        Tab("Columns");
        if (!Until([&] { return Has(text, "How a type is found") && !Has(text, "Reading the columns"); })) throw std::runtime_error("no columns: " + OnOneLine(text));
    }
    void Press(ImGuiID id) {
        ImGui::ActivateItemByID(id);
        Frame();
        Frame();
    }
    ImGuiWindow* Inside(const std::string& name) {
        for (ImGuiWindow* window : ImGui::GetCurrentContext()->Windows)
            if (window->Active && std::string(window->Name).find(name) != std::string::npos) return window;
        throw std::runtime_error("no window " + name);
    }
    ImGuiWindow* Rows() { return Inside("/##columns_"); }
    void Use(int column) { Press(Id(Id(Rows()->ID, column), "##use")); }
    void OpenRow(int column) { Press(Id(Id(Rows()->ID, column), "##type")); }
    void Choose(const char* label) {
        char name[32];
        std::snprintf(name, sizeof(name), "/##card_%08X", Id(Id(tab_, "##picker"), "##card"));
        Press(Id(Inside(name)->ID, label));
    }
    // A button of the tab itself.
    void Choice(const char* label) { Press(Id(tab_, label)); }
    std::string Pins() { return editor.GetNodeForConfiguration(loader_)->parameters["pins"]; }
    std::string KeptTogether() { return editor.GetNodeForConfiguration(split_)->parameters["group_column"]; }
    // Apply, and the load it may start.
    std::string Apply() {
        dialog->Apply();
        if (!Until([&] { return !dialog->IsBusy(); })) throw std::runtime_error("the load does not end");
        Frame();
        return dialog->LoadMessage();
    }
    bool CanUndo() const { return gui::SavedGraphTestAccess::CanUndo(editor); }
    void Undo() {
        gui::SavedGraphTestAccess::Undo(editor);
        Frame();
        Until([&, frames = 0]() mutable { return ++frames > 60; });  // the page follows the node
    }
    // As the editor does it: the window is closed, the graph put back or forth.
    // The columns Train finds in memory for the node after it, "" for none: it loads the data then.
    std::string InMemoryAfter(void (*step)(gui::NodeEditor&)) {
        step(editor);
        Open();
        Frame();
        return InMemory();
    }
    std::string InMemory() {
        const auto held = cyxwiz::DataRegistry::Instance().GetArrowDataset(Saved("dataset_name"));
        std::string names;
        for (int i = 0; held && i < held->GetNumColumns(); ++i) names += (names.empty() ? "" : ",") + held->GetSchema()->field(i)->name();
        return names;
    }
    // What the Data Loader says of the set, from the same parameters.
    cyxwiz::SetColumns ReadByLoader() {
        cyxwiz::DataLoaderFacts facts;
        const gui::MLNode& loader = *editor.GetNodeForConfiguration(loader_);
        for (int i = 0; i < 500; ++i) {
            facts.Refresh(loader, {editor.GetNodes(), editor.GetLinks(), nullptr, nullptr, {}});
            if (!facts.Facts().looking) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return facts.Facts().set;
    }

    gui::NodeEditor editor;
    std::unique_ptr<gui::DataInputDialog> dialog;
    std::string text;

private:
    int input_ = -1, loader_ = -1, split_ = -1;
    ImGuiID tab_ = 0;
};

const cyxwiz::SetColumn* Find(const cyxwiz::SetColumns& set, const std::string& name) {
    for (const auto& column : set)
        if (column.name == name) return &column;
    return nullptr;
}

// name, age, city, code (numbers as text), y; a graph of two layers' ends.
std::string People() {
    std::ofstream out(folder / "people.csv", std::ios::binary);
    out << "name,age,city,code,y\n";
    for (int i = 0; i < 60; ++i)
        out << "person number " << i << "," << 20 + i % 40 << "," << (i % 3 ? "Paris" : "Rome") << "," << i * 0.5 << "," << i % 2 << "\n";
    return (folder / "people.csv").string();
}

Graph TableGraph(const Params& settings) {
    Graph g;
    Params saved = {{"file_category", "tabular"}, {"configured", "true"}, {"data_loaded", "false"}};
    for (const auto& [key, value] : settings) saved[key] = value;
    const int input = g.Add(T::DataInput, "Table", saved);
    g.split = g.Add(T::DataSplit, "Split");
    g.loader = g.Add(T::DataLoader, "Loader");
    g.Link(input, g.split);
    g.Link(g.split, g.loader);
    return g;
}

Params Settings(const std::string& file, const Params& more = {}) {
    Params settings = {{"file_path", file}, {"file_type", "csv"}, {"has_header", "true"}, {"delimiter", ","}};
    for (const auto& [key, value] : more) settings[key] = value;
    return settings;
}

const char* const kColumnKeys[] = {"label_column", "event_column", "selected_columns", "column_roles", "column_types", "column_reading"};

Params ColumnsOf(const Params& all) {
    Params columns;
    for (const char* key : kColumnKeys)
        if (all.count(key)) columns[key] = all.at(key);
    return columns;
}

void TestOldGraph(const std::string& people) {
    std::printf("A graph saved before the page\n");
    // As Data Studio and the old tab wrote them, spaces and all.
    Screen s(TableGraph(Settings(people, {{"label_column", "y"}, {"column_roles", "{\"city\": \"ignore\", \"name\":\"id\"}"}, {"selected_columns", "[]"}})));
    s.Frame();
    s.Node()->parameters.erase("column_types");  // not in a graph of that time
    const Params before = s.Saved();
    s.Columns();
    Check(Has(s.text, "3 of 5 columns in use, 2 pins"), "its columns are there before the file is loaded: " + OnOneLine(s.text));
    Check(Has(s.text, "The label is 'y'") && Has(s.text, "[ ] name ID Text") && Has(s.text, "[x] age Numbers 20 to 59 Data") && Has(s.text, "[ ] city Category") &&
              Has(s.text, "[x] y Label Category 0, 1 Labels"),
          "with the label, the types and the roles it was saved with");
    Check(s.Saved() == before && !s.CanUndo(), "looking at them changes nothing");
    const std::string loaded = s.Apply();
    Check(s.Saved("data_loaded") == "true" && ColumnsOf(s.Saved()) == ColumnsOf(before), "Apply loads it and leaves what it says of its columns to the byte: " + loaded);
    Check(!s.CanUndo(), "a load is no edit to undo");
    const Params applied = s.Saved();
    s.Columns();
    const std::string again = s.Apply();
    Check(Has(again, "Already loaded") && s.Saved() == applied && !s.CanUndo(), "a second Apply without a change leaves every parameter as it is: " + again);
    s.Tab("Source");
    std::string missing;
    for (const char* word : {"Skip first rows", "Limit rows", "Open Columns", "Format options", "Browse file...", "A table file can be used these four ways"})
        if (!Has(s.text, word)) missing += std::string(" ") + word;
    Check(missing.empty(), "Source keeps the rest, the rows to skip and to load with it" + (missing.empty() ? std::string() : ", but lacks" + missing));
    Check(stand_in.asked == 0 && !Has(s.text, "usable"), "a table without sounds or counted numbers pays for no reading of its cells");
}

void TestRolesAndTypes(const std::string& people) {
    std::printf("A use and a type\n");
    Screen s(TableGraph(Settings(people, {{"label_column", "y"}})));
    s.Frame();
    s.Apply();
    s.Columns();
    const Params before = s.Saved();
    s.Use(2);  // city
    Check(s.Saved() == before, "a click is the page's until Apply");
    s.dialog->Reset();
    s.Apply();
    Check(s.Saved() == before && !s.CanUndo(), "Cancel drops it");
    s.Use(2);
    s.OpenRow(1);  // age
    Check(Has(s.text, "Type of age") && Has(s.text, "Used as") && Has(s.text, "Read it from the file"), "the type opens the choices of its column");
    s.Choose("Category##type_category");
    const std::string message = s.Apply();
    Params expected = before;
    expected["column_roles"] = "{\"city\":\"ignore\"}";
    expected["column_types"] = "{\"age\":\"category\"}";
    Check(s.Saved() == expected && Has(message, "Already loaded"), "Apply writes these two and nothing else, and does not load again: " + s.Saved("column_roles") + " " + s.Saved("column_types"));
    const auto set = s.ReadByLoader();
    Check(Find(set, "age") && Find(set, "age")->type == cyxwiz::kCategoryType && Find(set, "age")->known == cyxwiz::SetColumn::Known::Chosen && Find(set, "city") &&
              !Find(set, "city")->in_use && Find(set, "y") && Find(set, "y")->label,
          "the Data Loader reads them as they are");
    const auto entry = cyxwiz::DatasetCatalog::Instance().Resolve(s.Saved("dataset_name"));
    const auto roles = entry ? cyxwiz::ProjectColumnRoles().RolesFor(cyxwiz::RoleSourceKey(entry->source_path, entry->Shown())) : std::map<std::string, cyxwiz::ColumnRole>{};
    Check(roles.size() == 1 && roles.count("city") && roles.at("city") == cyxwiz::ColumnRole::Ignore, "and Data Studio's roles of the file say the same");
    s.Undo();
    Check(s.Saved() == before && !s.CanUndo(), "one Undo takes both back");
    Check(Has(s.text, "[x] city Category") && Has(s.text, "[x] age Numbers"), "and the page shows it: " + OnOneLine(s.text));

    // Another window writes the node while this one is open.
    s.Node()->parameters["column_roles"] = "{\"name\":\"group\"}";
    Check(s.Until([&] { return Has(s.text, "[ ] name Group Text"); }), "a role set elsewhere shows on the page");
}

void TestLabelAndColumns(const std::string& people) {
    std::printf("The label, and the columns to read\n");
    Screen s(TableGraph(Settings(people)));
    s.Columns();
    Check(Has(s.text, "No column is the label") && Has(s.text, "'y' looks like the label"), "a column named like a label is offered, not taken");
    s.OpenRow(4);
    s.Choose("Label##use_Label");
    s.Apply();
    Check(s.Saved("label_column") == "y" && s.Saved("data_loaded") == "true" && s.CanUndo(), "the label is the node's label_column, and the data is loaded with it");
    s.Columns();
    s.OpenRow(0);
    s.Choose("Read it from the file");
    s.Apply();
    const auto held = cyxwiz::DataRegistry::Instance().GetArrowDataset(s.Saved("dataset_name"));
    Check(s.Saved("selected_columns") == "[\"age\",\"city\",\"code\",\"y\"]" && held && held->GetNumColumns() == 4, "a column left in the file is not loaded: " + s.Saved("selected_columns"));
    s.Columns();
    Check(Has(s.text, "of 5 columns in use") && Has(s.text, "Read every column") && Has(s.text, "[ ] name Text"), "its row stays, to turn it on again: " + OnOneLine(s.text));
    s.Use(0);
    s.Apply();
    const auto all = cyxwiz::DataRegistry::Instance().GetArrowDataset(s.Saved("dataset_name"));
    Check(s.Saved("selected_columns") == "[]" && all && all->GetNumColumns() == 5, "and every column is read again: " + s.Saved("selected_columns"));
    Screen both(TableGraph(Settings(people, {{"label_column", "y"}, {"event_column", "y"}})));
    both.Columns();
    both.OpenRow(4);
    Check(Has(both.text, "The event must be another column than the label"), "a label that is also the event is said: " + OnOneLine(both.text));
}

// The load that Train starts for a graph whose data is not in memory: the same
// dialog, never drawn.
void TestLoadAsTrain(const std::string& people) {
    std::printf("Loaded by Train, without the window\n");
    const auto table = cyxwiz::DataRegistry::Instance().LoadCSVToArrow(people, "data_input_dialog_people");
    if (!table) throw std::runtime_error("the table");
    const std::string parquet = (folder / "people.parquet").string();
    {
        const auto out = arrow::io::FileOutputStream::Open(parquet).ValueOrDie();
        Must(parquet::arrow::WriteTable(*table->GetArrowTable(), arrow::default_memory_pool(), out, 1024));
        Must(out->Close());
    }
    {
        std::ofstream out(folder / "plain.csv", std::ios::binary);
        for (int i = 0; i < 30; ++i) out << i << "," << i * 0.5 << "," << i % 2 << "\n";
    }
    const auto load = [](const Params& settings, const char* what, int64_t columns) {
        Screen s(TableGraph(settings));
        const Params before = ColumnsOf(s.Saved());
        s.dialog->Apply();
        for (int i = 0; i < 1500 && s.dialog->IsBusy(); ++i) {
            cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();
            s.dialog->PollLoad();
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        const auto held = cyxwiz::DataRegistry::Instance().GetArrowDataset(s.Saved("dataset_name"));
        const Params after = ColumnsOf(s.Saved());
        Check(held && held->GetNumColumns() == columns && after == before && !s.CanUndo(),
              std::string(what) + ": label " + s.Saved("label_column") + ", read " + s.Saved("selected_columns") + " (" + s.dialog->LoadMessage() + ")");
    };
    load({{"file_path", parquet}, {"file_type", "parquet"}, {"label_column", "y"}, {"selected_columns", "[\"age\",\"y\"]"}},
         "a Parquet file of which two columns are read keeps its list", 2);
    load({{"file_path", (folder / "plain.csv").string()}, {"file_type", "csv"}, {"has_header", "false"}, {"delimiter", ","}, {"label_column", "f2"}},
         "a file without a header keeps its label, by the name the load gives it", 3);
}

// The data in memory is what the graph's settings read, also after an Undo of an
// Apply that loaded the same file in another way.
void TestUndoOfALoad(const std::string& people) {
    std::printf("Undo and Redo of an Apply that loaded the data again\n");
    using Access = gui::SavedGraphTestAccess;
    Screen s(TableGraph(Settings(people, {{"label_column", "y"}})));
    s.Frame();
    s.Apply();
    s.Columns();
    s.OpenRow(0);
    s.Choose("Read it from the file");
    s.Apply();
    Check(s.InMemory() == "age,city,code,y", "a column is left in the file: " + s.InMemory());
    std::string held = s.InMemoryAfter(&Access::Undo);
    Check(s.Saved("selected_columns") == "[]" || s.Saved("selected_columns") == "(not there)", "Undo takes the list back: " + s.Saved("selected_columns"));
    Check(held.empty() || held == "name,age,city,code,y", "and Train does not find the shorter table as the node's data: '" + held + "'");
    Check(s.Saved("data_loaded") == "false", "the node says so");
    s.Apply();
    Check(s.InMemory() == "name,age,city,code,y", "it is loaded again whole: " + s.InMemory() + " (" + s.dialog->LoadMessage() + ")");
    held = s.InMemoryAfter(&Access::Redo);
    Check(s.Saved("selected_columns") == "[\"age\",\"city\",\"code\",\"y\"]" && (held.empty() || held == "age,city,code,y"), "nor the whole one after a Redo: '" + held + "'");
    s.Apply();
    Check(s.InMemory() == "age,city,code,y", "which is loaded with its list: " + s.InMemory());
    // An edit of the roles alone reads the same table.
    s.Columns();
    s.Use(2);
    s.Apply();
    held = s.InMemoryAfter(&Access::Undo);
    Check(held == "age,city,code,y" && s.Saved("data_loaded") == "true", "a use taken back leaves the data where it is: '" + held + "'");
}

// A list of pins with a mistake in it: the page has the ones that can be read, as the canvas does.
void TestPinsWithAMistake(const std::string& people) {
    std::printf("A Data Loader whose list of pins has a mistake\n");
    Graph g = TableGraph(Settings(people, {{"label_column", "y"}}));
    g.Node(g.loader).parameters["pins"] = "words_in: text(name); age numbers(age); y: category(*label)";
    Screen s(g);
    s.Columns();
    Check(Has(s.text, "words_in"), "the pin that reads a column is named: " + OnOneLine(s.text));
}

void TestSameNames() {
    std::printf("Two columns of one name, of a file read in part\n");
    {
        std::ofstream out(folder / "twice.csv", std::ios::binary);
        out << "a,a,b,y\n";
        for (int i = 0; i < 40; ++i) out << i << "," << i * 0.5 << ",word " << i << "," << i % 2 << "\n";
    }
    Screen s(TableGraph(Settings((folder / "twice.csv").string(), {{"label_column", "y"}, {"selected_columns", "[\"a\",\"y\"]"}})));
    const std::string message = s.Apply();
    std::printf("applied: %s, %s, %s\n", message.c_str(), s.Saved("selected_columns").c_str(), s.InMemory().c_str());
    s.Columns();
    Check(Has(s.text, "of 4 columns in use") && Has(s.text, "2 columns are named 'a'") && Has(s.text, "[ ] b"), "every column of the file has its row: " + OnOneLine(s.text));
}

// Another window writes a use while the page holds an edit of its own.
void TestTwoWriters(const std::string& people) {
    std::printf("Another window writes the node while the page is edited\n");
    Screen s(TableGraph(Settings(people, {{"label_column", "y"}})));
    s.Frame();
    s.Apply();
    s.Columns();
    s.Use(2);  // city
    s.Node()->parameters["column_roles"] = "{\"name\":\"id\"}";
    Check(s.Until([&] { return Has(s.text, "[ ] name ID Text") && Has(s.text, "[ ] city"); }), "both show: " + OnOneLine(s.text));
    s.Apply();
    Check(s.Saved("column_roles") == "{\"city\":\"ignore\",\"name\":\"id\"}", "and Apply keeps both: " + s.Saved("column_roles"));
    s.Columns();
    s.OpenRow(1);
    s.Choose("Category##type_category");
    s.Node()->parameters["label_column"] = "code";
    s.Until([&] { return Has(s.text, "The label is 'code'"); });
    s.Apply();
    Check(s.Saved("label_column") == "code" && s.Saved("column_types") == "{\"age\":\"category\"}", "a label set elsewhere stays with a type chosen here: " + s.Saved("label_column") + " " + s.Saved("column_types"));
}

void TestArrowFile(const std::string& people) {
    std::printf("An Arrow file read in part, then whole\n");
    const auto table = cyxwiz::DataRegistry::Instance().LoadCSVToArrow(people, "data_input_dialog_people_2");
    const std::string file = (folder / "people.feather").string();
    const auto write = [&](const std::shared_ptr<arrow::Table>& rows) {
        const auto out = arrow::io::FileOutputStream::Open(file).ValueOrDie();
        const auto writer = arrow::ipc::MakeFileWriter(out, rows->schema()).ValueOrDie();
        Must(writer->WriteTable(*rows));
        Must(writer->Close());
        Must(out->Close());
    };
    write(table->GetArrowTable());
    Screen s(TableGraph({{"file_path", file}, {"file_type", "feather"}, {"label_column", "y"}}));
    s.Columns();
    s.OpenRow(0);
    s.Choose("Read it from the file");
    std::string message = s.Apply();
    Check(s.InMemory() == "age,city,code,y", "a column is left in the file: " + s.InMemory() + " (" + message + ")");
    s.Columns();
    s.Use(0);
    message = s.Apply();
    Check(s.InMemory() == "name,age,city,code,y", "every column is read again: " + s.InMemory() + " (" + message + ")");
    // The file is written anew while it is loaded, and applied with other
    // columns. Not while it is looked at: Windows keeps a mapped file as it is.
    s.Until([] { return !cyxwiz::AsyncTaskManager::Instance().HasActiveTasks(); });
    write(table->GetArrowTable()->Slice(0, 20));
    s.Columns();
    s.Choose("Read it from the file");
    message = s.Apply();
    const auto held = cyxwiz::DataRegistry::Instance().GetArrowDataset(s.Saved("dataset_name"));
    Check(held && held->GetNumRows() == 20, "a file written anew is read as it is now: " + std::to_string(held ? held->GetNumRows() : -1) + " rows (" + message + ")");
}

// The rows to skip and to load are read for a CSV: another file's limits would be a promise nothing keeps.
void TestRowLimits(const std::string& people) {
    std::printf("Rows to skip and to load\n");
    const auto rows = [](Screen& s) {
        const auto held = cyxwiz::DataRegistry::Instance().GetArrowDataset(s.Saved("dataset_name"));
        return held ? held->GetNumRows() : -1;
    };
    {
        Screen s(TableGraph(Settings(people, {{"max_rows", "10"}})));
        s.Columns();
        Check(Has(s.text, "[x] age Numbers 20 to 29"), "of a CSV only the rows it loads are looked at: " + OnOneLine(s.text));
        s.Apply();
        s.Tab("Source");
        Check(rows(s) == 10 && Has(s.text, "only these rows are loaded"), "the limit is kept: " + std::to_string(rows(s)) + " rows; " + OnOneLine(s.text));
    }
    {
        Screen s(TableGraph({{"file_path", (folder / "people.parquet").string()}, {"file_type", "parquet"}, {"label_column", "y"}, {"max_rows", "10"}}));
        s.Columns();
        Check(Has(s.text, "[x] age Numbers 20 to 59"), "of another file every row is loaded, and looked at: " + OnOneLine(s.text));
        s.Apply();
        s.Tab("Source");
        Check(rows(s) == 60 && Has(s.text, "read whole") && !Has(s.text, "only these rows are loaded"), "and the page does not say otherwise: " + std::to_string(rows(s)) + " rows; " + OnOneLine(s.text));
    }
}

// A text table's label: the graph's label_column, or else text_label_column.
void TestTextLabel() {
    std::printf("The label of a text table\n");
    {
        std::ofstream out(folder / "statements.csv", std::ios::binary);
        out << "statement,label,status\n";
        for (int i = 0; i < 40; ++i) out << "words of statement " << i << "," << i % 5 << "," << (i % 2 ? "calm" : "sad") << "\n";
    }
    const std::string file = (folder / "statements.csv").string();
    const auto of_run = [](Screen& s) { return cyxwiz::DataInputLabelColumn(*s.Node()); };
    {
        Screen s(TableGraph(Settings(file, {{"file_category", "text"}, {"label_column", "status"}, {"text_column", "statement"}, {"text_label_column", "status"}})));
        const std::string message = s.Apply();
        Check(s.Saved("label_column") == "status" && of_run(s) == "status", "a label saved both ways stays: " + s.Saved("label_column") + ", " + s.Saved("text_label_column") + " (" + message + ")");
    }
    {
        Screen s(TableGraph(Settings(file, {{"file_category", "text"}, {"label_column", "status"}, {"text_column", "statement"}})));
        s.Frame();
        Check(of_run(s) == "status", "an older graph has only label_column");
        const std::string message = s.Apply();
        Check(of_run(s) == "status", "Apply leaves its label: '" + of_run(s) + "' (" + message + ")");
        s.Columns();
        Check(Has(s.text, "The label is 'status'"), "and the page shows it: " + OnOneLine(s.text));
    }
}

// The look is a task like another: the Tasks panel can stop it before it began.
void TestStoppedLook(const std::string& people) {
    std::printf("A look that is stopped\n");
    auto& tasks = cyxwiz::AsyncTaskManager::Instance();
    std::atomic<bool> go{false};
    for (int i = 0; i < 64; ++i)
        tasks.RunAsync("held", [&go](cyxwiz::LambdaTask&) {
            while (!go) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        });
    Screen s(TableGraph(Settings(people)));
    s.Frame();
    s.Tab("Columns");
    const auto look = tasks.FindActiveTaskId("Finding the types of the columns");
    Check(look != 0 && Has(s.text, "Reading the columns"), "the page waits for it");
    tasks.Cancel(look);
    go = true;
    s.Until([&, frames = 0]() mutable { return ++frames > 100; });
    Check(!Has(s.text, "Reading the columns...") && Has(s.text, "was stopped"), "and does not wait for one that never ran: " + OnOneLine(s.text));
}

// The window goes, the data goes and the file changes while its columns are read.
void TestGoneWhileLooking() {
    std::printf("What goes while the columns are read\n");
    const std::string file = (folder / "going.csv").string();
    const auto write = [&](int columns) {
        std::ofstream out(file, std::ios::binary | std::ios::trunc);
        for (int row = -1; row < 4000; ++row) {
            for (int c = 0; c < columns; ++c) out << (c ? "," : "") << (row < 0 ? "c" + std::to_string(c) : c % 2 ? "words of " + std::to_string(row) : std::to_string(row * 0.5));
            out << "\n";
        }
        return out.good();
    };
    Check(write(20), "a file");
    for (int i = 0; i < 24; ++i) {
        Screen s(TableGraph(Settings(file, {{"label_column", "c0"}})));
        s.Frame();
        s.Tab("Columns");
        std::this_thread::sleep_for(std::chrono::milliseconds(i * 3));
        if (i % 4 == 1) s.dialog->Apply();
        if (i % 4 == 2) cyxwiz::DataRegistry::Instance().UnloadAll();
        if (i % 4 == 3) s.Frame();
        s.dialog.reset();
    }
    auto& tasks = cyxwiz::AsyncTaskManager::Instance();
    for (int i = 0; i < 1000 && (tasks.FindActiveTaskId("Finding the types of the columns") || tasks.FindActiveTaskId("Loading going")); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    Check(write(20), "the file is free again");
    Screen s(TableGraph(Settings(file)));
    s.Columns();
    Check(Has(s.text, "of 20 columns in use"), "its columns are there: " + OnOneLine(s.text));
    Check(write(12), "and can be written while the window is open");
    fs::last_write_time(file, fs::file_time_type::clock::now() + std::chrono::seconds(5));
    Check(s.Until([&] { return Has(s.text, "of 12 columns in use"); }), "a changed file is read again: " + OnOneLine(s.text));
    fs::remove(file);
    Check(s.Until([&] { return Has(s.text, "going.csv") || Has(s.text, "Could not") || Has(s.text, "cannot be read"); }), "and one that is gone is said: " + OnOneLine(s.text));
}

// Data Studio's Profile and the node: Undo of a role holds, whoever set it.
void TestProfile(const std::string& people) {
    std::printf("Profile and the roles of the node\n");
    const std::string file = (folder / "profiled.csv").string();
    fs::copy_file(people, file);
    Screen s(TableGraph(Settings(file, {{"label_column", "y"}})));
    s.Apply();
    const auto open = [&](cyxwiz::ProfileView& profile) {
        profile.SetNodeWriter([&s](int id, const std::map<std::string, std::string>& values) { return s.editor.SetStepParameters(id, values); });
        profile.SetActiveDataset(s.Saved("dataset_name"));
        s.Until([&] { return !profile.IsRunning(); });
    };
    // As Data Studio tells it, a few times a second, and what Profile then shows.
    const auto shown = [&](cyxwiz::ProfileView& profile) {
        const auto roles = s.Saved().find("column_roles");
        profile.SetDataInputNode(s.Node()->id, roles == s.Saved().end() ? std::string() : roles->second);
        ImGui::NewFrame();
        ImGui::LogToBuffer();
        ImGui::Begin("Profile");
        profile.Render();
        ImGui::End();
        const std::string text = ImGui::GetCurrentContext()->LogBuffer.c_str();
        ImGui::LogFinish();
        ImGui::Render();
        return text;
    };
    auto profile = std::make_unique<cyxwiz::ProfileView>();
    open(*profile);
    Check(!Has(shown(*profile), "Ignore 1"), "no column is ignored: " + OnOneLine(shown(*profile)));
    s.Columns();
    s.Use(2);
    s.Apply();
    Check(s.Saved("column_roles") == "{\"city\":\"ignore\"}" && Has(shown(*profile), "Ignore 1"), "a use set on the Columns page shows on an open Profile: " + OnOneLine(shown(*profile)));
    profile.reset();
    s.Undo();
    const std::string undone = s.Saved("column_roles");
    Check(undone == "(not there)", "Undo takes it back: " + undone);
    profile = std::make_unique<cyxwiz::ProfileView>();
    open(*profile);
    Check(!Has(shown(*profile), "Ignore 1") && (s.Saved("column_roles") == undone || s.Saved("column_roles").empty()), "and opening Profile does not bring it back: " + s.Saved("column_roles"));
}

// The committed graphs as they are, their files found from the repository: a
// look changes nothing, an Apply no choice of the Columns page (it writes out
// the reader's defaults of a file never applied), and a use taken off and put
// back leaves the applied graph the one a checkpoint knows.
void TestSavedGraphs() {
    std::printf("The Data Inputs of the committed graphs\n");
    const fs::path repo = CYXWIZ_SOURCE_ROOT;
    std::set<Params> seen;
    int graphs = 0, loaded = 0, changed_back = 0, old_form = 0;
    for (const fs::path& place : {repo / "examples", repo / "cyxwiz-engine" / "resources", repo / "cyxwiz-engine" / "tests" / "computation_truth" / "fixtures"})
        for (const auto& entry : fs::recursive_directory_iterator(place)) {
            if (entry.path().extension() != ".cyxgraph") continue;
            Graph graph;
            std::string error;
            if (!cyxwiz::test::LoadExampleGraph(entry.path(), graph.nodes, graph.links, error)) continue;
            std::vector<int> inputs;
            for (auto& node : graph.nodes) {
                if (node.type != T::DataInput) continue;
                for (const char* key : {"file_path", "folder_path"})
                    for (const fs::path& from : {entry.path().parent_path(), entry.path().parent_path().parent_path(), repo})
                        if (const auto path = node.parameters.find(key); path != node.parameters.end() && !path->second.empty() && fs::exists(from / path->second)) {
                            path->second = (from / path->second).generic_string();
                            break;
                        }
                if (seen.insert(node.parameters).second) inputs.push_back(node.id);
            }
            if (inputs.empty()) continue;
            ++graphs;
            Screen s(graph);
            const auto settings = [&] { return cyxwiz::WithoutSessionState(nlohmann::json::parse(s.editor.GetGraphJson())); };
            const auto run = [&] { return cyxwiz::TrainingGraphFingerprint(s.editor.GetNodes(), s.editor.GetLinks()); };
            for (const int input : inputs) {
                s.Open(input);
                const std::string name = fs::relative(entry.path(), repo).generic_string() + ", " + s.Node()->name;
                std::string before = settings().dump(), fingerprint = run();
                const auto choices = [&] {
                    std::string all;
                    for (const char* key : {"label_column", "text_label_column", "event_column", "selected_columns", "column_roles", "column_types", "column_reading"}) {
                        const auto value = s.Saved().find(key);
                        all += std::string(key) + " '" + (value == s.Saved().end() ? "" : value->second) + "' ";
                    }
                    return all;
                };
                const std::string chosen = choices();
                const auto same = [&](const std::string& after) {
                    const std::string now = settings().dump();
                    Check(now == before && run() == fingerprint,
                          name + " after " + after + ": " + (now == before ? "the same settings, another fingerprint" : cyxwiz::GraphDocumentChanges(before, now)));
                };
                s.Frame();
                s.Tab("Columns");
                if (!s.Until([&] { return !Has(s.text, "Reading the columns"); })) Check(false, name + ": the look does not end");
                same("a look");
                if (s.Saved("file_category") == "paired_speech") {
                    Check(Has(s.text, "saved by an older version") && Has(s.text, " Sound"), name + " is shown as a table: " + OnOneLine(s.text));
                    const std::string said = s.Apply();
                    Check(s.Saved("file_category") == "tabular" && s.Saved("data_loaded") == "true" && s.Saved("audio_text_col") == "(not there)", name + " is applied as one: " + said);
                    ++old_form;
                    continue;
                }
                const std::string message = s.Apply();
                loaded += s.Saved("data_loaded") == "true";
                Check(choices() == chosen, name + " after Apply (" + message + "): " + chosen + "became " + choices());
                before = settings().dump(), fingerprint = run();
                Check(!s.CanUndo(), name + ": an Apply without a change is no edit");
                const bool loads = std::any_of(graph.nodes.begin(), graph.nodes.end(), [](const auto& node) { return node.type == T::DataLoader; });
                if (s.Saved("file_category") != "tabular" || s.Saved("data_loaded") != "true" || !loads) continue;
                s.Columns();
                const cyxwiz::SetColumns set = s.ReadByLoader();
                size_t free = 0;
                while (free < set.size() && (!set[free].in_use || set[free].label || set[free].target > 0)) ++free;
                if (free == set.size()) continue;
                s.Use(static_cast<int>(free));
                s.Use(static_cast<int>(free));
                s.Apply();
                same("a use taken off and put back");
                ++changed_back;
            }
        }
    std::printf("%d graphs, %zu Data Inputs, %d of them loaded, %d changed and put back, %d of the old form\n", graphs, seen.size(), loaded, changed_back, old_form);
    Check(graphs >= 20 && loaded >= 8 && changed_back >= 3, "the committed graphs were found");
}

// A table of 40 recordings with their texts.
std::string Utterances() {
    fs::create_directories(folder / "wavs");
    std::ofstream list(folder / "utterances.csv", std::ios::binary);
    list << "file,text,speaker,durations\n";
    for (int i = 0; i < 40; ++i) {
        const std::string name = "wavs/u" + std::to_string(i) + ".wav";
        std::ofstream(folder / name) << "x";
        list << name << ",mu naf " << i << "," << (i % 2 ? "low" : "high") << ",5 6 " << i % 9 << "\n";
    }
    return (folder / "utterances.csv").string();
}

// A graph saved when recordings with their texts were one use of a file.
void TestOldRecordings(const std::string& utterances) {
    std::printf("A graph of recordings with their texts, saved before they were columns\n");
    Graph g = TableGraph({{"file_category", "paired_speech"}, {"file_path", utterances}, {"file_type", "csv"}, {"sample_rate", "8000"}, {"audio_durations", "column"},
                          {"audio_durations_unit", "seconds"}, {"audio_lowercase", "false"}, {"audio_group_col", "speaker"}, {"label_column", ""}, {"skip_rows", "1"}, {"max_rows", "5"}, {"missing_value_tokens", "low"}});
    g.Node(g.loader).parameters["pins"] = "text: text(text); speaker: category(speaker); audio: sound(file); durations: number_list(durations) as=int32";
    Screen s(g);
    const Params before = s.Saved();
    const std::string pins = s.Pins();
    s.Frame();
    Check(Has(s.text, "saved by an older version") && !Has(s.text, "Paired speech"), "Source says what it is and what to do: " + OnOneLine(s.text));
    s.Columns();
    Check(Has(s.text, "file Sound") && Has(s.text, "text Text") && Has(s.text, "speaker Category") && Has(s.text, "durations Number list") && Has(s.text, "4 of 4 columns in use, 4 pins"),
          "its columns are shown with the types they had: " + OnOneLine(s.text));
    s.OpenRow(1);
    Check(Has(s.text, "Settings of a Text column") && Has(s.text, "are two texts"), "and their settings: " + OnOneLine(s.text));
    Check(s.Saved() == before && !s.CanUndo(), "nothing is changed before it is applied");
    const std::string message = s.Apply();
    Check(s.Saved("file_category") == "tabular" && s.Saved("data_loaded") == "true" && s.InMemory() == "file,text,speaker,durations", "Apply loads it as a table: " + message);
    Check(s.Saved("column_types") == "{\"durations\":\"number_list\",\"file\":\"sound\",\"speaker\":\"category\",\"text\":\"text\"}" &&
              s.Saved("column_reading") == "{\"durations\":{\"counted_in\":\"seconds\"},\"file\":{\"sample_rate\":\"8000\"},\"text\":{\"lower_case\":\"false\"}}",
          "and saves its types and how each is read: " + s.Saved("column_types") + " " + s.Saved("column_reading"));
    const auto loaded = cyxwiz::DataRegistry::Instance().GetArrowDataset(s.Saved("dataset_name"));
    Check(loaded && loaded->GetArrowTable()->num_rows() == 40 && loaded->GetArrowTable()->GetColumnByName("speaker")->null_count() == 0,
          "every row is there: it had read no limit, no lines to skip and no words for missing values");
    std::string left;
    for (const auto& [key, value] : s.Saved())
        if (key.rfind("audio_", 0) == 0 || value == "paired_speech") left += " " + key;
    Check(left.empty(), "nothing of the old form stays" + (left.empty() ? std::string() : ":" + left));
    Check(s.Pins() == pins && !Has(s.text, "older version"), "the Data Loader keeps its pins: " + s.Pins());
    Check(s.KeptTogether() == "speaker", "and the Data Split keeps a speaker's rows together, as before: " + s.KeptTogether());
    s.Undo();
    Check(s.Saved("file_category") == "paired_speech" && s.Saved("audio_durations_unit") == "seconds" && s.Saved("column_reading").empty() && !s.CanUndo(),
          "one Undo gives the old graph back: " + s.Saved("file_category") + ", " + s.Saved("audio_durations_unit") + ", " + s.Saved("column_reading") + (s.CanUndo() ? ", and another Undo is left" : ""));
    Check(s.KeptTogether().empty(), "the Data Split too");
    Check(Has(s.text, "saved by an older version"), "and the window shows it: " + OnOneLine(s.text));

    Screen gone(TableGraph({{"file_category", "paired_speech"}, {"file_path", (folder / "gone.csv").string()}, {"file_type", "csv"}}));
    const Params unread = gone.Saved();
    const std::string refused = gone.Apply();
    Check(Has(refused, "gone.csv") && gone.Saved() == unread, "a file that is gone is named, and the graph stays as it is: " + refused);
}

// The type of a column is how its file is read: a text keeps its zeros and the word nan.
void TestTextsAsWritten() {
    std::printf("A column of digits that is a text\n");
    const auto file = (folder / "codes.csv").string();
    std::ofstream(file, std::ios::binary) << "code,y\n007,0\nnan,1\n042,0\n,1\n";
    Screen s(TableGraph(Settings(file, {{"label_column", "y"}})));
    const auto cells = [&s] {
        const auto held = cyxwiz::DataRegistry::Instance().GetArrowDataset(s.Saved("dataset_name"));
        const auto column = held ? held->GetArrowTable()->GetColumnByName("code") : nullptr;
        std::string text = column ? column->type()->ToString() : "not loaded";
        for (int64_t row = 0; column && row < column->length(); ++row) text += " " + column->GetScalar(row).ValueOrDie()->ToString();
        return text;
    };
    s.Columns();
    Check(Has(s.text, "7") && !Has(s.text, "007"), "without a choice they are numbers: " + OnOneLine(s.text));
    s.Apply();
    const std::string numbers = cells();
    Check(!Has(numbers, "string") && !Has(numbers, "007") && !Has(numbers, "nan"), "and loaded as numbers: " + numbers);
    s.Columns();
    s.OpenRow(0);
    s.Choose("Text##type_text");
    const std::string loaded = s.Apply();
    Check(cells() == "string 007 nan 042 null", "chosen as Text, Apply reads the file again as it is written: " + cells() + " (" + loaded + ")");
    s.Columns();
    Check(Has(s.text, "007"), "and the page shows it: " + OnOneLine(s.text));
    const std::string again = s.Apply();
    Check(Has(again, "Already loaded"), "once: " + again);
    s.Choose("Numbers##type_numbers");  // its card is still open
    s.Apply();
    Check(cells() == numbers, "without the choice they are numbers again: " + cells());
    s.Undo();
    s.Apply();
    Check(cells() == "string 007 nan 042 null", "an Undo to Text does not keep the numbers that are loaded: " + cells());
}

// A table with sounds and numbers counted in them: what Apply finds.
void TestWhatApplyFinds(const std::string& utterances, const std::string& people) {
    std::printf("What Apply finds in the cells\n");
    Screen s(TableGraph(Settings(utterances, {{"column_types", "{\"durations\":\"number_list\",\"speaker\":\"category\",\"text\":\"text\"}"}})));
    s.Columns();
    Check(Has(s.text, "Not read yet") && !Has(s.text, "rows usable"), "before Apply the page says the cells are not read: " + OnOneLine(s.text));
    s.OpenRow(3);
    Check(Has(s.text, "Only numbers") && Has(s.text, "given to the graph as they are"), "a number list begins as only numbers: " + OnOneLine(s.text));
    s.Choose("This Mel's frames##set_counted_in");
    Check(s.Saved("column_reading").empty(), "a setting is the page's until Apply");
    s.Apply();
    Check(s.Saved("column_reading") == "{\"durations\":{\"counted_in\":\"mel_frames\"}}", "then the node's: " + s.Saved("column_reading"));
    Check(s.Until([&] { return Has(s.text, "0 of 40 rows usable"); }), "the rows that can be used are counted: " + OnOneLine(s.text));
    {
        std::lock_guard lock(stand_in.mutex);
        const auto& asked = stand_in.last;
        Check(asked.table && asked.table->num_rows() == 40 && fs::equivalent(asked.folder, folder) && asked.readings.at("durations").at("counted_in") == "mel_frames" &&
                  Find(asked.columns, "file") && Find(asked.columns, "file")->type == cyxwiz::kSoundType,
              "every row was read, with the columns and settings of the page, the files beside the table");
    }
    Check(Has(s.text, "0 of 40 rows add up to their recording") && Has(s.text, "Use these frames"), "the card of the column says what is wrong, and offers what fits: " + OnOneLine(s.text));
    const Params applied = s.Saved();
    s.Choose("Use these frames##hint_0");
    Check(Has(s.text, "Settings changed since these rows were read") && Has(s.text, "select Apply") && s.Saved() == applied, "taken, the rows are to be read again: " + OnOneLine(s.text));
    const std::string again = s.Apply();
    Check(Has(again, "Already loaded") && s.Saved("column_reading") == "{\"durations\":{\"counted_in\":\"frames\",\"hop\":\"200\",\"rate\":\"16000\"}}",
          "Apply saves it and keeps the table that is loaded: " + again + ", " + s.Saved("column_reading"));
    Check(s.Until([&] { return Has(s.text, "40 of 40 rows usable"); }) && !Has(s.text, "Settings changed"), "and reads the rows with it: " + OnOneLine(s.text));
    const int asked = stand_in.asked;
    s.Apply();
    s.Until([&, frames = 0]() mutable { return ++frames > 40; });
    Check(stand_in.asked == asked && Has(s.text, "40 of 40 rows usable"), "a second Apply does not read them again");
    s.Undo();
    Check(s.Saved("column_reading") == "{\"durations\":{\"counted_in\":\"mel_frames\"}}" && Has(s.text, "Settings changed since"), "an Undo of the setting says the same, of the table that is loaded: " + OnOneLine(s.text));

    stand_in.waits = true;
    s.Apply();
    Check(s.Until([&] { return Has(s.text, "Reading the rows and opening the files"); }) && !s.dialog->IsBusy(), "while the rows are read the window can be used");
    s.Choice("Stop##check");
    Check(s.Until([&] { return Has(s.text, "was stopped"); }) && !Has(s.text, "rows usable"), "Stop ends it, and nothing is counted: " + OnOneLine(s.text));
    stand_in.waits = false;
    s.Apply();
    Check(s.Until([&] { return Has(s.text, "0 of 40 rows usable"); }), "the next Apply reads them");

    const int before = stand_in.asked;
    Screen table(TableGraph(Settings(people, {{"label_column", "y"}})));
    table.Columns();
    table.Apply();
    table.Until([&, frames = 0]() mutable { return ++frames > 40; });
    Check(stand_in.asked == before && !Has(table.text, "usable"), "a table of numbers and texts is not read for it");
}

// A file without a header whose quotes are text, as LJ Speech writes them.
void TestFormatHint() {
    std::printf("A file the format options do not fit\n");
    {
        std::ofstream out(folder / "metadata.csv", std::ios::binary);
        for (int i = 0; i < 30; ++i) out << "LJ001-" << 1000 + i << "|Printing, in \"the only sense " << i << "|Printing, in the only sense\n";
    }
    Screen s(TableGraph(Settings((folder / "metadata.csv").string())));
    const Params before = s.Saved();
    s.Frame();
    s.Tab("Source");
    Check(Has(s.text, "Use these settings"), "the settings that fit are offered: " + OnOneLine(s.text));
    s.Choice("Use these settings");
    Check(!Has(s.text, "Use these settings") && s.Saved() == before, "taken, they are the window's until Apply");
    s.Columns();
    Check(Has(s.text, "of 3 columns in use"), "and the file has its three columns: " + OnOneLine(s.text));
    const std::string message = s.Apply();
    Check(s.Saved("delimiter") == "|" && s.Saved("has_header") == "false" && s.InMemory() == "f0,f1,f2", "Apply loads it so: " + s.InMemory() + " (" + message + ")");
}

void TestOtherSources() {
    std::printf("Other sources\n");
    {
        // The same file as a table: nothing says what it is for.
        Screen s(TableGraph(Settings((folder / "utterances.csv").string())));
        s.Columns();
        Check(Has(s.text, "file Sound wavs/u0.wav") && Has(s.text, "durations Number list") && Has(s.text, "1 of 4 columns in use"), "as a table its columns have the same types: " + OnOneLine(s.text));
    }
    fs::create_directories(folder / "pictures" / "cat");
    fs::create_directories(folder / "pictures" / "dog");
    for (int i = 0; i < 3; ++i) {
        std::ofstream(folder / "pictures" / "cat" / (std::to_string(i) + ".png")) << "x";
        std::ofstream(folder / "pictures" / "dog" / (std::to_string(i) + ".png")) << "x";
    }
    {
        Screen s(TableGraph({{"file_category", "image"}, {"folder_path", (folder / "pictures").string()}}));
        s.Columns();
        Check(Has(s.text, "file Picture") && Has(s.text, "6 picture files") && Has(s.text, "cat, dog") && Has(s.text, "The label is 'folder'"),
              "a folder of pictures is a column of pictures and one of folders: " + OnOneLine(s.text));
    }
    {
        Screen s(TableGraph({}));
        s.Frame();
        s.Tab("Columns");
        Check(s.Until([&] { return Has(s.text, "Choose a file or a folder on the Source tab"); }), "without a source the page says where to choose one");
    }
    {
        Screen s(TableGraph({{"file_path", (folder / "gone.csv").string()}, {"file_type", "csv"}}));
        s.Frame();
        s.Tab("Columns");
        Check(s.Until([&] { return Has(s.text, "gone.csv"); }), "a file that is gone is named: " + OnOneLine(s.text));
    }
}

void TestManyColumns() {
    std::printf("2,000 columns\n");
    {
        std::ofstream out(folder / "wide.csv", std::ios::binary);
        for (int row = -1; row < 50; ++row) {
            for (int c = 0; c < 2000; ++c) {
                if (c) out << ',';
                if (row < 0) out << "column_" << c;
                else out << (row * 31 + c) % 97 * 0.5;
            }
            out << '\n';
        }
    }
    Screen s(TableGraph(Settings((folder / "wide.csv").string())));
    s.Columns();
    constexpr int kFrames = 200;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kFrames; ++i) s.Frame(false);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / kFrames;
    std::printf("a frame of the page with 2,000 columns: %.2f ms\n", ms);
    const int seen = s.DrawnInRows();
    s.Frame();
    const int all = s.DrawnInRows();
    Check(seen > 0 && seen * 10 < all && Has(s.text, "2,000 of 2,000 columns in use"),
          "only the rows on the screen are drawn: " + std::to_string(seen) + " points, and " + std::to_string(all) + " for every row");
}

}  // namespace

int main() {
    folder = fs::temp_directory_path() / ("cyxwiz_data_input_dialog_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(folder);
    cyxwiz::SetProjectCacheRoot(folder / "project");
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    cyxwiz::TypesOfData::Instance().SetCheck(cyxwiz::kSoundType, CheckedSounds);
    cyxwiz::TypesOfData::Instance().SetCheck(cyxwiz::kNumberListType, CheckedLists);
    ImGui::CreateContext();
    ImNodes::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = {1600.0f, 1000.0f};
    io.Fonts->AddFontDefault();
    io.Fonts->Build();
    try {
        const std::string people = People();
        TestOldGraph(people);
        TestRolesAndTypes(people);
        TestLabelAndColumns(people);
        TestLoadAsTrain(people);
        TestUndoOfALoad(people);
        TestPinsWithAMistake(people);
        TestSameNames();
        TestTwoWriters(people);
        TestArrowFile(people);
        TestRowLimits(people);
        TestTextLabel();
        TestStoppedLook(people);
        TestGoneWhileLooking();
        TestProfile(people);
        TestFormatHint();
        const std::string utterances = Utterances();
        TestOldRecordings(utterances);
        TestTextsAsWritten();
        TestWhatApplyFinds(utterances, people);
        TestSavedGraphs();
        TestOtherSources();
        TestManyColumns();
    } catch (const std::exception& e) {
        Check(false, std::string("stopped by: ") + e.what());
    }
    ImNodes::DestroyContext();
    ImGui::DestroyContext();
    cyxwiz::DataRegistry::Instance().UnloadAll();
    std::error_code ignored;
    fs::remove_all(folder, ignored);
    std::printf(failures == 0 ? "All tests passed\n" : "%d tests failed\n", failures);
    return failures == 0 ? 0 : 1;
}
