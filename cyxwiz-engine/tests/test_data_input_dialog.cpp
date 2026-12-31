// The Data Input's window drawn without one: the Columns page shows a file's
// columns before it is loaded, an old graph keeps its parameters to the byte,
// and what is chosen there is the node's own parameters (label_column,
// event_column, column_roles, selected_columns, column_types), written at
// Apply, in one Undo step, and read by the Data Loader as they are.

#include "data_column_test_util.h"
#include "paired_speech_graph_test_util.h"

#include "../src/core/arrow_dataset.h"
#include "../src/core/async_task_manager.h"
#include "../src/core/column_role_store.h"
#include "../src/core/data_loader_facts.h"
#include "../src/core/data_registry.h"
#include "../src/core/dataset_catalog.h"
#include "../src/core/graph_run_identity.h"
#include "../src/core/project_cache_dir.h"
#include "../src/gui/loaders/data_loader.h"
#include "../src/gui/node_config_dialog.h"
#include "../src/gui/node_editor.h"
#include "../src/gui/node_import_guardrails.h"
#include "../src/gui/subgraph_document.h"

#include <arrow/io/file.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>
#include <parquet/arrow/writer.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <thread>

namespace gui {
struct SavedGraphTestAccess {
    static bool CanUndo(const NodeEditor& editor) { return editor.CanUndo(); }
    static void Undo(NodeEditor& editor) { editor.Undo(); }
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
        }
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
    int input_ = -1, loader_ = -1;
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

const char* const kColumnKeys[] = {"label_column", "event_column", "selected_columns", "column_roles", "column_types"};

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
    for (const char* word : {"Skip first rows", "Limit rows", "Open Columns", "Format options", "Browse file...", "A table file can be used these five ways"})
        if (!Has(s.text, word)) missing += std::string(" ") + word;
    Check(missing.empty(), "Source keeps the rest, the rows to skip and to load with it" + (missing.empty() ? std::string() : ", but lacks" + missing));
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

void TestOtherSources() {
    std::printf("Other sources\n");
    fs::create_directories(folder / "wavs");
    std::ofstream list(folder / "utterances.csv", std::ios::binary);
    list << "file,text,speaker,durations\n";
    for (int i = 0; i < 40; ++i) {
        const std::string name = "wavs/u" + std::to_string(i) + ".wav";
        std::ofstream(folder / name) << "x";
        list << name << ",mu naf " << i << "," << (i % 2 ? "low" : "high") << ",5 6 " << i % 9 << "\n";
    }
    list.close();
    {
        Screen s(TableGraph({{"file_category", "paired_speech"}, {"file_path", (folder / "utterances.csv").string()}, {"file_type", "csv"},
                             {"audio_durations", "column"}}));
        const Params before = s.Saved();
        s.Columns();
        Check(Has(s.text, "file Sound") && Has(s.text, "text Text") && Has(s.text, "speaker Category") && Has(s.text, "durations Number list") &&
                  Has(s.text, "4 of 4 columns in use, 4 pins"),
              "a list of recordings with their texts is shown by its columns: " + OnOneLine(s.text));
        s.Use(1);
        s.OpenRow(1);
        Check(Has(s.text, "chosen on the Source tab") && s.Saved() == before, "which are chosen on Source");
    }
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
