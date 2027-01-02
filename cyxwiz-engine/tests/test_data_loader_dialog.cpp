// The Data Loader's dialog drawn without a window: its eight tabs keep every
// setting it had, nothing reaches the graph before Apply and then only what was
// changed, a pin added in it leaves the wires where they were and Undo takes it
// back, and See a batch shows the rows a run would read.

#include "matching_pairs_run_test_util.h"

#include "../src/core/arrow_dataset.h"
#include "../src/core/async_task_manager.h"
#include "../src/core/audio_player.h"
#include "../src/core/data_loader_facts.h"
#include "../src/core/data_parts.h"
#include "../src/core/live_graph_compile.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/path_text.h"
#include "../src/gui/data_loader_dialog.h"
#include "../src/gui/node_editor.h"
#include "../src/gui/node_import_guardrails.h"
#include "../src/gui/subgraph_document.h"
#include "../src/gui/ui_widgets.h"

#include <arrow/api.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <iostream>
#include <regex>
#include <thread>

namespace gui {
struct SavedGraphTestAccess {
    static bool CanUndo(const NodeEditor& editor) { return editor.CanUndo(); }
    static void Undo(NodeEditor& editor) { editor.Undo(); }
    static const std::vector<SubgraphData>& Subgraphs(const NodeEditor& editor) { return editor.subgraphs_; }
};
}  // namespace gui

namespace {

namespace fs = std::filesystem;
namespace runs = cyxwiz::test::pair_runs;
using Graph = runs::paired::Graph;
using T = gui::NodeType;
using Params = std::map<std::string, std::string>;

int failures = 0;

void Check(bool ok, const std::string& what) {
    std::cout << (ok ? "  [PASS] " : "  [FAIL] ") << what << "\n";
    if (!ok) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// What the screen says, for a check that failed.
std::string OnOneLine(std::string text) {
    std::replace(text.begin(), text.end(), '\r', ' ');
    std::replace(text.begin(), text.end(), '\n', '|');
    return text.substr(0, 1200);
}

ImGuiID Id(ImGuiID seed, const char* label) { return ImHashStr(label, 0, seed); }
ImGuiID Id(ImGuiID seed, int n) { return ImHashData(&n, sizeof(n), seed); }

// The dialog over an editor, a frame at a time; what a frame wrote is in `text`.
class Screen {
public:
    Screen(const Graph& graph, int loader, gui::DataLoaderRunHooks hooks = {}, const std::vector<gui::SubgraphData>& subgraphs = {})
        : loader_(loader) {
        auto document = gui::detail::CreateSerializedGraphDocument("2.1");
        gui::detail::WriteEditorGraphContent(document, graph.nodes, graph.links, subgraphs, {});
        if (!editor.LoadGraphFromString(document.dump())) throw std::runtime_error("the graph does not open");
        live_.debounce = std::chrono::milliseconds(0);
        editor.SetLiveCompile(&live_);
        dialog = std::make_unique<gui::DataLoaderDialog>(Node());
        dialog->SetNodeEditor(&editor);
        dialog->SetRunHooks(std::move(hooks));
        dialog->Open();
    }

    gui::MLNode* Node() { return editor.GetNodeForConfiguration(loader_); }

    void Frame() {
        cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();
        live_.Update(editor.GetNodes(), editor.GetLinks(), false);
        dialog->RebindNode(Node());
        ImGui::NewFrame();
        ImGui::LogToBuffer();
        dialog->Render();
        text = ImGui::GetCurrentContext()->LogBuffer.c_str();
        ImGui::LogFinish();
        ImGui::Render();
    }
    bool Until(const std::function<bool()>& done) {
        for (int i = 0; i < 3000; ++i) {
            Frame();
            if (done()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return false;
    }
    // Opens a tab; what its fields hang from.
    ImGuiID Tab(const char* name) {
        ImGuiContext& g = *ImGui::GetCurrentContext();
        for (int b = 0; b < g.TabBars.GetMapSize(); ++b) {
            ImGuiTabBar* bar = g.TabBars.TryGetMapData(b);
            for (int i = 0; bar && i < bar->Tabs.Size; ++i) {
                ImGuiTabItem* tab = &bar->Tabs[i];
                if (std::string(ImGui::TabBarGetTabName(bar, tab)) != name) continue;
                const ImGuiID id = tab->ID;
                ImGui::TabBarQueueFocus(bar, tab);
                Frame();
                Frame();
                return id;
            }
        }
        throw std::runtime_error(std::string("no tab ") + name);
    }
    void Press(ImGuiID id) {
        ImGui::ActivateItemByID(id);
        Frame();
        Frame();
    }

    bool CanUndo() const { return gui::SavedGraphTestAccess::CanUndo(editor); }
    void Undo() {
        gui::SavedGraphTestAccess::Undo(editor);
        Frame();
    }
    // A button inside a card.
    void PressInCard(ImGuiID tab, const char* card, const char* label) {
        char name[32];
        std::snprintf(name, sizeof(name), "/##card_%08X", Id(Id(tab, card), "##card"));
        for (ImGuiWindow* window : ImGui::GetCurrentContext()->Windows)
            if (window->Active && std::string(window->Name).ends_with(name)) return Press(Id(window->ID, label));
        throw std::runtime_error(std::string("no card ") + card);
    }

    gui::NodeEditor editor;
    std::unique_ptr<gui::DataLoaderDialog> dialog;
    std::string text;

private:
    cyxwiz::LiveGraphCompile live_;
    int loader_;
};

constexpr const char* kTable = "data_loader_dialog_table";

// 20 rows: two numbers, a text, and the label "even" or "odd"; into a Dense
// and a Cross Entropy Loss, by a Data Loader saved before most settings.
Graph TableGraph() {
    arrow::DoubleBuilder x, y;
    arrow::StringBuilder note, kind;
    for (int i = 0; i < 20; ++i)
        if (!x.Append(i).ok() || !y.Append(i * 0.5).ok() || !note.Append("note number " + std::to_string(i) + " of this table").ok() ||
            !kind.Append(i % 2 ? "odd" : "even").ok())
            throw std::runtime_error("the table");
    const auto schema = arrow::schema({arrow::field("x", arrow::float64()), arrow::field("y", arrow::float64()),
                                       arrow::field("note", arrow::utf8()), arrow::field("kind", arrow::utf8())});
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(arrow::Table::Make(schema, {*x.Finish(), *y.Finish(), *note.Finish(), *kind.Finish()}),
                                                        kTable);
    Graph g;
    const int input = g.Add(T::DataInput, "Table", {{"file_category", "tabular"}, {"file_type", "csv"}, {"dataset_name", kTable},
                                                    {"data_loaded", "true"}, {"configured", "true"}, {"label_column", "kind"}});
    g.split = g.Add(T::DataSplit, "Split");
    g.loader = g.Add(T::DataLoader, "Loader");
    Params& saved = g.Node(g.loader).parameters;
    std::erase_if(saved, [](const auto& setting) { return setting.first != "data_boundary_pin_contract"; });
    saved["batch_size"] = "6";
    const int scores = g.Add(T::Dense, "Scores", {{"units", "2"}});
    g.loss = g.Add(T::CrossEntropyLoss, "Loss");
    const int adam = g.Add(T::Adam, "Adam");
    g.Link(input, g.split);
    g.Link(g.split, g.loader);
    g.Link(g.loader, scores, 0, 0);
    g.Link(scores, g.loss, 0, 0);
    g.Link(g.loader, g.loss, 1, 1);
    g.Link(g.loss, adam);
    return g;
}

void TestTabs(const Graph& graph) {
    std::cout << "Eight tabs, with everything the dialog had\n";
    Screen s(graph, graph.loader);
    s.Frame();
    const Params before = s.Node()->parameters;
    const std::string description = s.Node()->description;
    const std::pair<const char*, std::vector<const char*>> tabs[] = {
        {"Pins", {"One pin for each column you use", "stored as", "in a batch", "shorter rows", "cut after", "wired to", "Add a pin",
                  "Match to the data again"}},
        {"See a batch", {}},  // TestBatch
        {"Training", {"Epochs", "Stop after", "Validate every", "the last one always validates", "Batch size", "Find the largest that fits",
                      "Rows to use", "Batches an epoch", "Batch size to validate", "Seed", "batch order, balancing, augmentation", "Model seed",
                      "-1 draws one and records it", "Shuffle every epoch", "Drop the last short batch"}},
        {"Batches", {"Accumulate gradients", "one more at each epoch's end", "Prefetch", "Count by", "Length of a batch",
                     "Similar lengths together", "Rows per class", "Views of a row"}},
        {"Balance", {"Balance training classes", "validation and test keep their distribution", "Mode", "Target per class", "Balance seed",
                     "Weight column"}},
        {"Checkpoints", {"Save the best validation checkpoint", "Early stop patience", "Keep resume checkpoints", "Checkpoint every (minutes)",
                         "Checkpoint folder", "Start from", "Every layer starts from random weights"}},
        {"Generation", {"Generate samples while training"}},
        {"Advanced", {"Worker threads", "Pin memory", "Report every", "a NaN loss stops at the next", "Waited for data", "from 10 % on"}},
    };
    s.Until([&] { return s.editor.GetLiveCompile()->CleanConfig() != nullptr; });
    for (const auto& [tab, words] : tabs) {
        s.Tab(tab);
        std::string missing;
        for (const char* word : words)
            if (!Has(s.text, word)) missing += std::string(missing.empty() ? "" : ", ") + word;
        Check(missing.empty(), std::string(tab) + (missing.empty() ? "" : " lacks: " + missing));
        Check(Has(s.text, "one place batching is"), std::string(tab) + " has the line under it, and Apply");
    }
    s.dialog->Apply();
    Check(s.Node()->parameters == before && s.Node()->description == description && !s.CanUndo(),
          "an old Data Loader that was only looked at is as it was saved");
}

void TestApply(const Graph& graph) {
    std::cout << "Apply writes what was changed\n";
    Screen s(graph, graph.loader);
    s.Frame();
    const Params before = s.Node()->parameters;
    ImGuiID tab = s.Tab("Training");
    const ImGuiID drop = Id(Id(tab, "drop_last"), "Drop the last short batch");
    s.Press(drop);
    Check(s.Node()->parameters == before, "a tick is the dialog's until Apply");
    s.dialog->Reset();
    s.dialog->Apply();
    Check(s.Node()->parameters == before && !s.CanUndo(), "Cancel drops it");
    s.Press(drop);
    s.dialog->Apply();
    Params expected = before;
    expected["drop_last"] = "true";
    Check(s.Node()->parameters == expected, "Apply writes that one setting, and no other");
    s.Undo();
    Check(s.Node()->parameters == before && !s.CanUndo(), "in one Undo step");

    tab = s.Tab("Balance");
    s.Press(Id(Id(tab, "balance_classes"), "Balance training classes"));
    s.dialog->Apply();
    expected = before;
    expected["balance_classes"] = "true";
    expected["balance_mode"] = "oversample";
    Check(s.Node()->parameters == expected && Has(s.Node()->description, "balanced=oversample"), "balancing starts with oversampling, as before");
}

void TestSaysWhatIsMissing(const Graph& graph) {
    std::cout << "What it says when something is missing\n";
    Graph no_label = graph;
    for (gui::MLNode& node : no_label.nodes)
        if (node.type == T::DataInput) node.parameters["label_column"] = "";
    {
        Screen s(no_label, no_label.loader);
        s.Frame();
        s.Tab("Balance");
        const std::string reason = "no label column is chosen on the Data Input";
        const size_t first = s.text.find(reason);
        Check(first != std::string::npos && s.text.find(reason, first + 1) == std::string::npos,
              "the settings balancing has in common say once why they do nothing");
    }
    Graph no_model = graph;
    std::erase_if(no_model.nodes, [](const gui::MLNode& node) { return node.type != T::DataInput && node.type != T::DataSplit && node.type != T::DataLoader; });
    std::erase_if(no_model.links, [&](const gui::NodeLink& link) { return link.from_node == graph.loader || link.to_node == graph.loss || link.from_node == graph.loss; });
    Screen s(no_model, no_model.loader);
    s.editor.SetExecutionMode(gui::ExecutionMode::DuckDBPipeline);
    s.Frame();
    s.Tab("See a batch");
    Check(Has(s.text, "the graph needs a model and a loss first") && !Has(s.text, "Compiling"),
          "a data pipeline without a model is not said to be compiling");
}

void TestPins(const Graph& graph) {
    std::cout << "A pin for another column\n";
    Screen s(graph, graph.loader);
    const ImGuiID tab = [&] {
        s.Frame();
        return s.Tab("Pins");
    }();
    Check(s.Until([&] { return !Has(s.text, "Finding the types"); }), "the types of the columns are found");
    Check(Has(s.text, "Scores") && Has(s.text, "Loss") && Has(s.text, "note") && Has(s.text, "not used"),
          "each pin names the node it is wired to, and the note is not used");
    const Params before = s.Node()->parameters;
    const auto links = s.editor.GetLinks();
    const auto outputs = s.Node()->outputs;
    const ImGuiID first_unused = Id(Id(Id(tab, "##pins"), 1000000), "##use");
    s.Press(first_unused);
    Check(s.Node()->parameters == before && Has(s.text, "nothing yet"), "a tick gives it a pin, on the screen first");
    s.dialog->Apply();
    s.Frame();
    const auto& now = *s.Node();
    Check(now.parameters.at("pins") == "Data: numbers(*); Labels: category(*label); note: text(note)" && now.outputs.size() == 3,
          "Apply saves the list: " + (now.parameters.count("pins") ? now.parameters.at("pins") : "none"));
    bool same = s.editor.GetLinks().size() == links.size();
    for (size_t i = 0; same && i < links.size(); ++i)
        same = s.editor.GetLinks()[i].from_pin == links[i].from_pin && s.editor.GetLinks()[i].to_pin == links[i].to_pin;
    Check(same && now.outputs[0].id == outputs[0].id && now.outputs[1].id == outputs[1].id, "every wire is where it was");
    s.Undo();
    Check(s.Node()->parameters == before && s.Node()->outputs.size() == 2 && s.editor.GetLinks().size() == links.size(),
          "one Undo takes the pin back");
    s.Press(Id(tab, "Match to the data again"));
    Check(Has(s.text, "Pin 'note' is added") && s.Node()->parameters == before, "matching says what it would do, and does nothing yet");
    s.PressInCard(tab, "##match", "Leave them as they are");
    Check(!Has(s.text, "Pin 'note' is added"), "the question goes");
    s.dialog->Apply();
    Check(s.Node()->parameters == before, "and leaves the pins when told to");
}

// The node gets another list while a pin was being added, as Undo or the Apply of
// its Data Input gives it one.
void TestPinsOfOtherData(const Graph& graph) {
    std::cout << "The node takes other pins while the dialog is open\n";
    Screen s(graph, graph.loader);
    s.Frame();
    const ImGuiID tab = s.Tab("Pins");
    s.Until([&] { return !Has(s.text, "Finding the types"); });
    s.Press(Id(Id(Id(tab, "##pins"), 1000000), "##use"));
    const std::string pins = "Data: numbers(*); Labels: category(*label); remark: text(note); copy: numbers(*)";
    s.editor.GetNodeForConfiguration(s.Node()->id)->parameters["pins"] = pins;
    s.editor.SyncParameterDrivenPins();
    Check(s.Node()->outputs.size() == 4 && s.Until([&] { return Has(s.text, "remark"); }), "the other list's pins are shown");
    s.dialog->Apply();
    s.Frame();
    Check(s.Node()->outputs.size() == 4 && s.Node()->outputs[2].name == "remark" && s.Node()->parameters.at("pins") == pins,
          "and Apply does not put the older edit over them: " + s.Node()->parameters.at("pins"));
}

// The Data Loader alone in an expanded subgraph: its wires are on the subgraph's pins.
void TestPinsInASubgraph(const Graph& table) {
    std::cout << "A Data Loader inside an expanded subgraph\n";
    Graph graph = table;
    const int group = graph.Add(T::Subgraph, "Group");
    gui::SubgraphData data;
    data.subgraph_node_id = group;
    data.expanded = true;
    data.internal_nodes = {graph.Node(graph.loader)};
    const gui::MLNode loader = graph.Node(graph.loader);
    gui::MLNode& wrapper = graph.Node(group);
    wrapper.inputs = {loader.inputs.at(0)};
    wrapper.outputs = loader.outputs;
    wrapper.inputs[0].id = 9001;
    for (size_t i = 0; i < wrapper.outputs.size(); ++i) wrapper.outputs[i].id = 9010 + static_cast<int>(i);
    data.input_pin_mappings = {loader.inputs.at(0).id};
    for (const auto& pin : loader.outputs) data.output_pin_mappings.push_back(pin.id);
    for (auto& link : graph.links) {
        if (link.to_node == loader.id) link.to_node = group, link.to_pin = 9001;
        for (size_t i = 0; i < loader.outputs.size(); ++i)
            if (link.from_pin == loader.outputs[i].id) link.from_node = group, link.from_pin = wrapper.outputs[i].id;
    }
    Screen s(graph, graph.loader, {}, {data});
    s.Frame();
    const ImGuiID tab = s.Tab("Pins");
    const bool wired = s.Until([&] { return !Has(s.text, "Finding the types") && Has(s.text, "note"); }) && Has(s.text, "Scores") &&
                       Has(s.text, "Loss") && !Has(s.text, "nothing yet");
    Check(wired, wired ? "its pins name the nodes outside they are wired to" : "they do not: " + OnOneLine(s.text));
    s.Press(Id(Id(Id(tab, "##pins"), 1), "##use"));
    s.dialog->Apply();
    s.Frame();
    std::string again;
    try {
        auto document = gui::detail::CreateSerializedGraphDocument("2.1");
        gui::detail::WriteEditorGraphContent(document, s.editor.GetNodes(), s.editor.GetLinks(), gui::SavedGraphTestAccess::Subgraphs(s.editor), {});
    } catch (const std::exception& error) {
        again = error.what();
    }
    Check(s.Node()->outputs.size() == 1 && again.empty(), "without its Labels pin the graph can still be saved" + (again.empty() ? "" : ": " + again));
    s.Undo();
    Check(s.Node()->outputs.size() == 2 && s.editor.GetLinks().size() == graph.links.size(), "and Undo brings the pin and its wire back");
}

// The pins a node without a list has, from what is known of its data.
std::string PinsShown(Screen& s) {
    cyxwiz::DataLoaderFacts facts;
    const auto* live = s.editor.GetLiveCompile();
    const auto refresh = [&] {
        facts.Refresh(*s.Node(), {s.editor.GetNodes(), s.editor.GetLinks(), live->CleanConfig(), live->Config(), {}});
        return facts.Facts().looking;
    };
    for (int i = 0; refresh() && i < 500; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    return cyxwiz::PinsText(cyxwiz::loader_view::PinsOf(*s.Node(), facts.Facts()).pins);
}

// The look at the columns stopped from the Tasks panel before a worker took it.
void TestLookStopped(const Graph& graph) {
    std::cout << "The look at the columns is stopped\n";
    auto& tasks = cyxwiz::AsyncTaskManager::Instance();
    std::atomic<bool> go{false};
    std::atomic<unsigned> busy{0};
    const unsigned workers = std::max(2u, std::thread::hardware_concurrency());
    for (unsigned i = 0; i < workers; ++i)
        tasks.RunAsync("busy", [&](cyxwiz::LambdaTask&) {
            ++busy;
            while (!go) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            --busy;
        });
    const auto wait = [](const std::function<bool()>& done) {
        for (int i = 0; i < 3000 && !done(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return done();
    };
    const bool full = wait([&] { return busy == workers; });
    cyxwiz::DataLoaderFacts facts;
    const gui::MLNode& loader = *std::find_if(graph.nodes.begin(), graph.nodes.end(), [&](const gui::MLNode& n) { return n.id == graph.loader; });
    const cyxwiz::DataLoaderFacts::Graph what{graph.nodes, graph.links, nullptr, nullptr, {}};
    facts.Refresh(loader, what);
    const bool looking = facts.Facts().looking;
    for (const auto& task : tasks.GetActiveTasks())
        if (Has(task.name, "Finding the types")) tasks.Cancel(task.id);
    go = true;
    wait([&] { return busy == 0; });
    const bool ended = wait([&] {
        facts.Refresh(loader, what);
        return !facts.Facts().looking;
    });
    Check(full && looking && ended && facts.Facts().set.size() == 4, "the columns are shown by how they are stored, and nothing waits for the look");
}

// A time with its event, a loss on numbers, and a column of weights.
void TestTargetsAndWeights() {
    std::cout << "Two targets and a weight column\n";
    constexpr const char* kNumbers = "data_loader_dialog_numbers";
    arrow::Int64Builder a, b, w, y, y_1;
    for (int i = 0; i < 20; ++i)
        if (!a.Append(i).ok() || !b.Append(2 * i + 1000).ok() || !w.Append(1 + i % 3).ok() || !y.Append(i % 4).ok() || !y_1.Append(i % 2).ok())
            throw std::runtime_error("the table");
    std::vector<std::shared_ptr<arrow::Field>> fields;
    for (const char* name : {"a", "b", "w", "y", "y_1"}) fields.push_back(arrow::field(name, arrow::int64()));
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(
        arrow::Table::Make(arrow::schema(fields), {*a.Finish(), *b.Finish(), *w.Finish(), *y.Finish(), *y_1.Finish()}), kNumbers);
    for (const bool time : {true, false}) {
        Graph g = TableGraph();
        for (auto& node : g.nodes) {
            if (node.type == T::DataInput) {
                node.parameters["dataset_name"] = kNumbers;
                node.parameters["label_column"] = "y";
                if (time) node.parameters["event_column"] = "y_1";
            }
            if (node.type == T::DataLoader) node.parameters["weight_column"] = "w";
            if (node.type == T::Dense) node.parameters["units"] = "1";
        }
        const int loss = g.Add(time ? T::CoxLoss : T::MSELoss, "Numbers loss"), adam = g.Add(T::Adam, "Adam 2");
        for (auto& link : g.links) {
            for (size_t i = 0; i < 2; ++i)
                if (link.to_node == g.loss && link.to_pin == g.Node(g.loss).inputs.at(i).id) {
                    link.to_node = loss;
                    link.to_pin = g.Node(loss).inputs.at(i).id;
                    break;
                }
            if (link.from_node == g.loss) {
                link.from_node = loss;
                link.from_pin = g.Node(loss).outputs.at(0).id;
                link.to_node = adam;
                link.to_pin = g.Node(adam).inputs.at(0).id;
            }
        }
        std::erase_if(g.nodes, [&](const gui::MLNode& node) { return node.id == g.loss || node.name == "Adam"; });
        Screen s(g, g.loader);
        s.Frame();
        s.Tab("Pins");
        const auto* live = s.editor.GetLiveCompile();
        // As training_batcher_setup.cpp reads the table: one number a row for a
        // loss on numbers, and the event beside the time.
        const bool read = s.Until([&] {
            return live->UpToDate() && !Has(s.text, "Finding the types") &&
                   Has(s.text, time ? "{ the label column 'y', with 'y_1' }" : "{ the label column 'y' }") &&
                   Has(s.text, time ? "{ 2 columns }" : "{ 3 columns }");
        });
        Check(read, std::string(time ? "a time's event is the label's, not the data's" : "a second number is one of the data's") +
                        (read ? "" : ", but not here: " + OnOneLine(s.text)));
        const std::string pins = PinsShown(s);
        Check(pins == "Data: numbers(*); Labels: numbers(*label)", "a whole number a loss reads as a number is one: " + pins);
    }

    // The same whole numbers as classes, in a graph that still lacks its optimizer.
    Graph unfinished = TableGraph();
    for (auto& node : unfinished.nodes)
        if (node.type == T::DataInput) node.parameters["dataset_name"] = kNumbers, node.parameters["label_column"] = "y";
    std::erase_if(unfinished.links, [&](const gui::NodeLink& link) { return link.from_node == unfinished.loss; });
    std::erase_if(unfinished.nodes, [](const gui::MLNode& node) { return node.type == T::Adam; });
    Screen u(unfinished, unfinished.loader);
    u.Frame();
    const auto* live = u.editor.GetLiveCompile();
    Check(u.Until([&] { return live->UpToDate(); }) && !live->CleanConfig(), "a graph without an optimizer does not compile");
    const std::string pins = PinsShown(u);
    Check(pins == "Data: numbers(*); Labels: category(*label)", "its loss says all the same that the label is a class: " + pins);
}

void TestBatch(const Graph& graph) {
    std::cout << "See a batch\n";
    Screen s(graph, graph.loader);
    s.Frame();
    s.Tab("See a batch");
    const bool came = s.Until([&] { return Has(s.text, "Batch 1 of 3, training, 6 rows"); });
    Check(came, came ? "the first of the three batches of 16 Train rows" : "no batch came: " + OnOneLine(s.text));
    Check(Has(s.text, "Float32 [6, 2]") && (Has(s.text, "even") || Has(s.text, "odd")) && Has(s.text, "Every row has one size"),
          "its values, its classes by name, its shape, and no filler");
    s.Node()->parameters["batch_size"] = "16";
    Check(s.Until([&] { return Has(s.text, "Batch 1 of 1, training, 16 rows"); }) && Has(s.text, "The first 8 rows of 16"),
          "another batch size, another batch");

    // A batch's own preparation can tell Compile something new of the graph.
    cyxwiz::ColumnCheckSourcesChanged();
    bool stayed = true, again = false;
    s.Until([&] {
        again = again || !s.editor.GetLiveCompile()->UpToDate();
        stayed = stayed && Has(s.text, "Batch 1 of 1, training, 16 rows") && !Has(s.text, "Reading...");
        return again && s.editor.GetLiveCompile()->UpToDate();
    });
    s.Frame();
    Check(again && stayed && Has(s.text, "Batch 1 of 1, training, 16 rows"), "the batch stays while the same graph compiles again");

    s.editor.SetExecutionMode(gui::ExecutionMode::DuckDBPipeline);
    s.Frame();
    Check(Has(s.text, "Batch 1 of 1, training, 16 rows"), "and in Data Pipeline mode");
}

void TestNotReady() {
    std::cout << "What to do first\n";
    Graph g;
    g.loader = g.Add(T::DataLoader, "Loader");
    Screen s(g, g.loader);
    s.Frame();
    s.Tab("See a batch");
    Check(Has(s.text, "Link a Data Input"), "a Data Loader without data says to link it");
    const ImGuiID tab = s.Tab("Training");
    s.Press(Id(tab, "Find the largest that fits"));
    s.dialog->Apply();
    Check(!s.CanUndo(), "a button that has nothing behind it does nothing");
}

void TestLargestBatch(const Graph& graph) {
    std::cout << "Find the largest that fits\n";
    gui::DataLoaderRunHooks hooks;
    hooks.find_largest_batch = [](int, int first) {
        gui::DataLoaderRunHooks::BatchSizeSearch search;
        search.run = [first](const std::function<bool()>& stopped, const std::function<void(int)>& trying) {
            trying(first * 2);
            return gui::DataLoaderRunHooks::BatchSizeSearch::Found{stopped() ? 0 : first * 2, "Batch size 12 fits; 24 is too large."};
        };
        return search;
    };
    hooks.waited_for_data = [](int) { return std::string("3.1 % of the time"); };
    Screen s(graph, graph.loader, std::move(hooks));
    s.Frame();
    const ImGuiID tab = s.Tab("Training");
    s.Press(Id(tab, "Find the largest that fits"));
    Check(s.Until([&] { return Has(s.text, "Batch size 12 fits; 24 is too large. It was 6."); }), "what was found is said");
    Check(s.Node()->parameters.at("batch_size") == "6", "and is the dialog's until Apply");
    s.dialog->Apply();
    Check(s.Node()->parameters.at("batch_size") == "12", "Apply takes it");
    s.Tab("Advanced");
    Check(Has(s.text, "3.1 % of the time"), "the last run's wait for data is shown");
}

void TestRecordings(const fs::path& folder) {
    std::cout << "Recordings with their texts\n";
    const auto graph = runs::PairsGraph("softmax", 1, 8);
    cyxwiz::AudioPlayer player(cyxwiz::AudioPlayer::Output::Silent);
    gui::DataLoaderRunHooks hooks;
    hooks.player = &player;
    Screen s(graph.g, graph.g.loader, hooks);
    s.Frame();
    const Params before = s.Node()->parameters;
    s.Tab("Pins");
    for (const char* word : {"text", "speaker", "audio", "durations", "Sound", "Number list"})
        Check(Has(s.text, word), std::string("the pins of the recordings are listed with their types: ") + word);
    s.Tab("See a batch");
    const bool came = s.Until([&] { return Has(s.text, "Batch 1 of 4, training, 8 rows") && Has(s.text, "Filler in this batch"); });
    Check(came, came ? "the first of the four batches of 32 Train recordings, with its filler" : "no batch came: " + OnOneLine(s.text));
    Check(Has(s.text, "striped = filler") && Has(s.text, ".wav"), "each recording by its file, the filler marked");
    const std::regex seconds("[0-9]\\.[0-9][0-9] s");
    Check(s.Until([&] { return std::regex_search(s.text, seconds); }), "with its seconds once it is read");
    std::smatch file;
    Check(std::regex_search(s.text, file, std::regex("r[0-9]+\\.wav")), "the first recording has a name");
    const auto play = [&] {
        const std::string id = cyxwiz::PathText(folder / "wavs" / file.str());
        return player.Play(std::make_shared<const std::vector<float>>(80000, 0.1f), 8000, id) && player.Playing(id);
    };
    Check(play(), "it plays");
    s.Frame();
    Check(player.Playing(), "while its batch is on the screen");
    s.dialog->Apply();
    Check(s.Node()->parameters == before, "the graph is as it was");
    s.dialog.reset();
    Check(!player.Playing(), "and stops when the window with its Stop button closes");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_data_loader_dialog")) return 1;
    fs::path root = fs::temp_directory_path() /
                    ("cyxwiz_data_loader_dialog_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    root = fs::canonical(root);  // Windows may give the folder's short name (RUNNER~1); the recordings are known by the long one
    cyxwiz::SetProjectCacheRoot(root / "project");
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    ImGui::CreateContext();
    ImNodes::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = {1600.0f, 1000.0f};
    io.Fonts->AddFontDefault();
    io.Fonts->Build();
    try {
        const Graph graph = TableGraph();
        TestTabs(graph);
        TestApply(graph);
        TestSaysWhatIsMissing(graph);
        TestPins(graph);
        TestPinsOfOtherData(graph);
        TestPinsInASubgraph(graph);
        TestLookStopped(graph);
        TestTargetsAndWeights();
        TestBatch(graph);
        TestNotReady();
        TestLargestBatch(graph);
        const runs::Entry entry = runs::WritePairs(root / "pairs");
        const runs::Registered registered("speech", entry);
        TestRecordings(root / "pairs");
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    ImNodes::DestroyContext();
    ImGui::DestroyContext();
    cyxwiz::SetProjectCacheRoot({});
    std::error_code ignored;
    fs::remove_all(root, ignored);
    std::cout << (failures ? "FAIL" : "PASS") << " (" << failures << " failures)\n";
    return failures ? 1 : 0;
}
