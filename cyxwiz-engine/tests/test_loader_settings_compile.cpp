// The Data Loader's settings against the graph and its data, at Compile
// (loader_settings_compile.cpp): what cannot hold is refused on the Data Loader
// with what to do, what changes nothing is a note, and a graph that trains today
// still trains. Training core only.
#include "noise_removal_graph_test_util.h"

#include "../src/core/arrow_dataset.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/training_input_graph.h"

#include <arrow/api.h>

#include <algorithm>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace cyxwiz::test::noise_graph;
using cyxwiz::IssueLevel;

int failures = 0;

void Check(bool ok, const std::string& what) {
    std::cout << (ok ? "[PASS] " : "[FAIL] ") << what << "\n";
    if (!ok) ++failures;
}

// 12 rows: x0, x1, importance (a number), note (a text), label (0 to 2).
std::shared_ptr<cyxwiz::ArrowDataset> Rows() {
    arrow::FloatBuilder x0, x1;
    arrow::DoubleBuilder importance;
    arrow::StringBuilder note;
    arrow::Int32Builder label;
    for (int i = 0; i < 12; ++i) {
        (void)x0.Append(static_cast<float>(i));
        (void)x1.Append(static_cast<float>(i % 3));
        (void)importance.Append(1.0 + i);
        (void)note.Append("row");
        (void)label.Append(i % 3);
    }
    std::vector<std::shared_ptr<arrow::Array>> columns(5);
    (void)x0.Finish(&columns[0]);
    (void)x1.Finish(&columns[1]);
    (void)importance.Finish(&columns[2]);
    (void)note.Finish(&columns[3]);
    (void)label.Finish(&columns[4]);
    const auto schema = arrow::schema({arrow::field("x0", arrow::float32()), arrow::field("x1", arrow::float32()),
                                       arrow::field("importance", arrow::float64()), arrow::field("note", arrow::utf8()),
                                       arrow::field("label", arrow::int32())});
    return std::make_shared<cyxwiz::ArrowDataset>(arrow::Table::Make(schema, columns, 12), "rows");
}

void InstallTable() {
    cyxwiz::GraphCompilerDatasetHooks hooks;
    hooks.is_dataset_registered = [](const std::string& name) { return name == "rows" || name == "spaced"; };
    cyxwiz::SetGraphCompilerDatasetHooks(hooks);
    cyxwiz::GraphDatasetCatalog catalog;
    const auto rows = Rows();
    const auto spaced = std::make_shared<cyxwiz::ArrowDataset>(
        rows->GetArrowTable()->RenameColumns({"x0", " x1", " importance", " note", " label"}).ValueOrDie(), "spaced");
    catalog.arrow_dataset = [rows, spaced](const std::string& name) {
        return name == "rows" ? rows : name == "spaced" ? spaced : std::shared_ptr<cyxwiz::ArrowDataset>();
    };
    cyxwiz::SetGraphDatasetCatalog(catalog);
}

// The table -> split -> 'Loader' -> Dense [-> Dropout] -> Dense -> loss on `label`.
struct TableGraph {
    Graph g;
    int loader = -1, adam = -1;
};
TableGraph OnTable(const Params& loader, T loss = T::CrossEntropyLoss, const std::string& dropout = "",
                   const Params& optimizer = {}) {
    TableGraph t;
    Graph& g = t.g;
    const int data = g.Add(T::DataInput, "Rows", {{"dataset_name", "rows"}, {"label_column", "label"},
                                                  {"file_category", "tabular"}, {"data_loaded", "true"}});
    const int split = g.Add(T::DataSplit, "Split");
    Params settings = {{"batch_size", "4"}};
    for (const auto& [key, value] : loader) settings[key] = value;
    t.loader = g.Add(T::DataLoader, "Loader", settings);
    g.Link(data, split);
    g.Link(split, t.loader);
    int last = g.Add(T::Dense, "Hidden", {{"units", "8"}});
    g.Link(t.loader, last);
    if (!dropout.empty()) {
        const int layer = g.Add(T::Dropout, "Dropout", {{"rate", dropout}});
        g.Link(last, layer);
        last = layer;
    }
    const int head = g.Add(T::Dense, "Head", {{"units", loss == T::MSELoss ? "1" : "3"}});
    g.Link(last, head);
    const int judge = g.Add(loss, "Loss");
    g.Link(head, judge, 0, 0);
    g.Link(t.loader, judge, 1, 1);
    t.adam = g.Add(T::Adam, "Adam", optimizer);
    g.Link(judge, t.adam);
    return t;
}

struct Said {
    bool errors = false;
    std::vector<std::pair<IssueLevel, std::string>> loader;  // on the Data Loader
    std::string all;
    // One message of `level` on the Data Loader holds `words`.
    bool Has(IssueLevel level, const std::string& words) const {
        return std::any_of(loader.begin(), loader.end(), [&](const auto& issue) {
            return issue.first == level && issue.second.find(words) != std::string::npos;
        });
    }
    bool Mentions(const std::string& words) const { return all.find(words) != std::string::npos; }
};
Said Compile(const Graph& g, int loader, cyxwiz::TrainingConfiguration* compiled = nullptr) {
    const auto config = cyxwiz::GraphCompiler{}.Compile(g.nodes, g.links, true);
    Said said;
    said.errors = config.HasErrors();
    for (const auto& issue : config.issues) {
        if (issue.node_id == loader) said.loader.emplace_back(issue.level, issue.message);
        if (issue.level != IssueLevel::Info || issue.node_id == loader) said.all += "\n      " + issue.message;
    }
    if (compiled) *compiled = config;
    return said;
}
Said Compile(const TableGraph& t, cyxwiz::TrainingConfiguration* compiled = nullptr) {
    return Compile(t.g, t.loader, compiled);
}

void TestWithout() {
    cyxwiz::TrainingConfiguration config;
    const Said said = Compile(OnTable({}), &config);
    Check(!said.errors, "a graph without the settings compiles" + said.all);
    Check(config.loader == cyxwiz::LoaderSettings{} || config.loader.similar_lengths, "with none of them on");
}

void TestTry() {
    Said said = Compile(OnTable({{"rows_to_use", "share"}, {"rows_share", "0.5"}}));
    Check(!said.errors && said.Has(IssueLevel::Warning, "A try on 50% of the Train rows"),
          "a run on a share is called a try before it starts" + said.all);
    said = Compile(OnTable({{"rows_to_use", "one_batch"}}));
    Check(!said.errors && said.Has(IssueLevel::Warning, "A try on one batch"), "so is one on one batch");
}

void TestWeightColumn() {
    Said said = Compile(OnTable({{"weight_column", "weights"}}));
    Check(said.errors && said.Has(IssueLevel::Error, "'weights' is not in 'rows': choose one of its number columns"),
          "a Weight column the table does not have" + said.all);
    said = Compile(OnTable({{"weight_column", "note"}}));
    Check(said.errors && said.Has(IssueLevel::Error, "'note' holds string values"), "one that holds texts" + said.all);
    cyxwiz::TrainingConfiguration drawn;
    said = Compile(OnTable({{"weight_column", "importance"}}), &drawn);
    Check(!said.errors && !said.Mentions("'importance' is") && drawn.excluded_feature_columns == std::vector<std::string>{"importance"},
          "one the table has: the rows are drawn by it, and it is no input" + said.all);
    (void)Compile(OnTable({{"weight_column", "label"}}, T::MSELoss), &drawn);
    Check(drawn.excluded_feature_columns.empty(), "the label stays the label when the rows are drawn by it");
    // The role Weight on its own says that training does not use the column.
    const auto with_role = [](const Params& loader) {
        TableGraph t = OnTable(loader);
        t.g.nodes.front().parameters["column_roles"] = R"({"importance":"weight"})";
        return Compile(t);
    };
    said = with_role({{"weight_column", "importance"}});
    Check(!said.errors && !said.Mentions("'importance' is"), "with the role Weight nothing is left to say" + said.all);
    // The same columns are the same list, so a trained model still fits its data.
    const auto kept_out = [](const char* roles) {
        TableGraph t = OnTable({{"weight_column", "importance"}});
        t.g.nodes.front().parameters["column_roles"] = roles;
        cyxwiz::TrainingConfiguration config;
        (void)Compile(t, &config);
        return config.excluded_feature_columns;
    };
    Check(kept_out(R"({"x1":"id"})") == kept_out(R"({"importance":"weight","x1":"id"})"), "the role Weight on the column the rows are drawn by changes nothing");
    // Nor is it one of the inputs a new Normalize is judged by.
    {
        const TableGraph t = OnTable({{"weight_column", "importance"}});
        const auto sample = cyxwiz::TableColumnSampleOf(t.g.nodes, t.g.links, t.g.nodes.front(), false);
        Check(sample && sample->names == std::vector<std::string>{"x0", "x1"}, "the inputs looked at are those of the model");
    }
    said = with_role({});
    Check(!said.errors && said.Mentions("'importance' is not used in training yet"),
          "the role without the setting still says the column is not used" + said.all);
}

void TestClasses() {
    Said said = Compile(OnTable({{"rows_per_class", "2"}}, T::MSELoss));
    Check(said.errors && said.Has(IssueLevel::Error, "Rows per class needs a class for each row, and here the model learns a number"),
          "rows per class on a number to learn" + said.all);
    said = Compile(OnTable({{"rows_per_class", "2"}}));
    Check(!said.errors, "rows per class on classes" + said.all);
    // A saved graph that trains today still does.
    said = Compile(OnTable({{"balance_classes", "true"}}, T::MSELoss));
    Check(!said.errors && said.Has(IssueLevel::Warning, "Balance training classes does nothing here"),
          "class balancing without classes is said, not refused" + said.all);
    said = Compile(OnTable({{"balance_classes", "true"}}));
    Check(!said.errors && !said.Mentions("does nothing here"), "and nothing is said where there are classes" + said.all);
}

void TestViews() {
    Said said = Compile(OnTable({{"views_per_row", "2"}}));
    Check(said.errors && said.Has(IssueLevel::Error, "the 2 copies would be equal. Add a random step"),
          "views of a row that nothing changes at random" + said.all);
    said = Compile(OnTable({{"views_per_row", "2"}}, T::CrossEntropyLoss, "0.5"));
    Check(!said.errors && said.Has(IssueLevel::Info, "only its random layers (Dropout) make them different"),
          "with a Dropout in the model they differ" + said.all);
    said = Compile(OnTable({{"views_per_row", "2"}}, T::CrossEntropyLoss, "0"));
    Check(said.errors, "a Dropout of 0 changes nothing" + said.all);
}

void TestLengths() {
    Said said = Compile(OnTable({{"batch_by", "length"}, {"batch_length", "100"}, {"similar_lengths", "true"}}));
    Check(!said.errors && said.Has(IssueLevel::Info, "Count by: Length changes nothing here") &&
              !said.Mentions("Similar lengths"),
          "rows of one size: a note on Count by, none on what every new Data Loader has on" + said.all);
}

void TestSounds() {
    InstallRecordings(static_cast<int64_t>(kSamples), 2000);
    NoiseRemoval n = NoiseRemovalGraph();
    n.g.Node(n.loader).parameters["similar_lengths"] = "true";
    n.g.Node(n.loader).parameters["views_per_row"] = "2";
    Said said = Compile(n.g, n.loader);
    Check(!said.Mentions("Similar lengths together changes nothing") && !said.Mentions("Views of a row") &&
              !said.Mentions("views of a row"),
          "whole recordings with random noise: both settings do something" + said.all);
    n.g.Node(n.loader).parameters["rows_per_class"] = "2";
    said = Compile(n.g, n.loader);
    Check(said.Has(IssueLevel::Error, "the model learns a sound"), "a model that learns a sound has no classes" + said.all);
    InstallTable();
}

void TestStopAfter() {
    const Params cosine = {{"lr_schedule", "warmup_cosine"}};
    Said said = Compile(OnTable({{"stop_after_minutes", "5"}}, T::CrossEntropyLoss, "", cosine));
    Check(!said.errors && said.Has(IssueLevel::Warning, "Stop after steps ends the schedule with the run"),
          "a schedule cannot know where the minutes end" + said.all);
    said = Compile(OnTable({{"stop_after_steps", "50"}}, T::CrossEntropyLoss, "", cosine));
    Check(!said.Mentions("Stop after"), "it knows where the steps do" + said.all);
}

// A number that is none in another setting of the node is read as its default;
// it once made every setting after it be skipped without a word.
void TestReadAfterAnotherIsWrong() {
    cyxwiz::TrainingConfiguration config;
    Compile(OnTable({{"num_workers", "many"}, {"stop_after_steps", "50"}}), &config);
    Check(config.loader.stop_after_steps == 50, "the settings are read when another one of the node is not a number");
    const Said said = Compile(OnTable({{"num_workers", "many"}, {"stop_after_steps", "soon"}}));
    Check(said.errors && said.Mentions("Stop after steps must be"), "and refused when they are wrong themselves" + said.all);
}

// A CSV headed "x0, x1, label" gives columns whose names begin with a space.
void TestNamesWithASpace() {
    TableGraph t = OnTable({});
    Params& input = t.g.nodes.front().parameters;
    input["dataset_name"] = "spaced";
    input["label_column"] = " label";
    input["event_column"] = " x1";
    cyxwiz::TrainingConfiguration config;
    const Said said = Compile(t, &config);
    Check(!said.errors && config.dataset_roles.train.label_column == " label",
          "the label is the column as the data names it: '" + config.dataset_roles.train.label_column + "'" + said.all);
    Check(cyxwiz::training_input::EventColumnOf(t.g.nodes.front(), nullptr) == " x1", "and so is the event");
    input["label_column"] = " ";
    (void)Compile(t, &config);
    Check(config.dataset_roles.train.label_column.empty(), "a blank name is no label");
}

}  // namespace

int main() {
    InstallTable();
    TestWithout();
    TestNamesWithASpace();
    TestTry();
    TestWeightColumn();
    TestClasses();
    TestViews();
    TestLengths();
    TestSounds();
    TestStopAfter();
    TestReadAfterAnotherIsWrong();
    cyxwiz::SetGraphDatasetCatalog({});
    cyxwiz::SetGraphCompilerDatasetHooks({});
    std::cout << (failures ? std::to_string(failures) + " check(s) failed" : std::string("Loader settings at Compile passed")) << "\n";
    return failures ? 1 : 0;
}
