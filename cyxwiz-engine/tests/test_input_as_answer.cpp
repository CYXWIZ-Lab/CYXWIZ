// A model that learns to give its own input back (core/input_as_answer.h): a pin
// of the Data Loader wired to the model and to a loss's Targets, with a name or
// as the Data of a table or of a set of pictures. It compiles with no label and
// no class, trains on the rows as the model sees them, goes on inside an epoch,
// is tested with an error for each row; a model that can copy is warned of, and
// what cannot be its own answer is refused at Compile, on the node, with what
// to do. A label nobody reads never stops it: not its empty cells, not the steps
// before the Data Split, not a Test table that names another one or none.

#include "data_column_test_util.h"
#include "oracle/training_oracle_test.h"
#include "paired_speech_graph_test_util.h"

#include "../src/core/arrow_dataset.h"
#include "../src/core/code_export_checked.h"
#include "../src/core/cross_validation_runner.h"
#include "../src/core/data_registry.h"
#include "../src/core/graph_run_identity.h"
#include "../src/core/graph_training_prep.h"
#include "../src/core/input_as_answer.h"
#include "../src/core/label_policy.h"
#include "../src/core/media_training_recipe.h"
#include "../src/core/model_builder.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/parquet_backed_dataset.h"
#include "../src/core/part_reader.h"
#include "../src/core/table_feature_order.h"
#include "../src/core/path_text.h"
#include "../src/core/pins_batcher.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/run_pins.h"
#include "../src/core/run_resolver.h"
#include "../src/core/smoke_run_executor.h"
#include "../src/core/test_executor.h"
#include "../src/core/test_predictions_metrics.h"
#include "../src/core/test_results_presentation.h"
#include "../src/core/training_batcher_setup.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_input_graph.h"
#include "../src/core/training_input_preparation.h"
#include "../src/core/training_manager.h"
#include "../src/core/training_recipe.h"
#include "../src/gui/loaders/data_loader.h"

#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <tuple>

namespace {

namespace fs = std::filesystem;
using namespace data_columns_test;
using cyxwiz::IssueLevel;
using cyxwiz::TargetOrigin;
using cyxwiz::test::paired_graph::Graph;
using cyxwiz::test::paired_graph::Params;
using cyxwiz::test::paired_graph::T;

constexpr const char* kSet = "own_answer_rows";
constexpr const char* kPictureSet = "own_answer_pictures";
constexpr int kRows = 60, kPictures = 24;
fs::path root;

// --- The sets --------------------------------------------------------------

// 6 x 6 of 3 channels, no two corners, sides or channels alike.
void WritePicture(const fs::path& path, int shade) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out << "P6\n6 6\n255\n";
    for (int y = 0; y < 6; ++y)
        for (int x = 0; x < 6; ++x)
            for (int k = 0; k < 3; ++k) out.put(static_cast<char>(20 + 25 * x + 9 * y + 15 * k + 2 * shade + (x * shade) % 7));
}
std::string PictureName(int picture) { return "set/" + std::string(picture % 2 ? "one" : "two") + "/p" + std::to_string(10 + picture) + ".ppm"; }

// Six numbers made of two, the same between 0 and 1, a text, a picture's file,
// lists of four numbers and of two to four, and a label.
std::shared_ptr<arrow::Table> Rows(int rows = kRows) {
    std::map<std::string, std::vector<std::optional<double>>> numbers;
    std::vector<std::optional<std::string>> label, text, file, list, uneven;
    for (int i = 0; i < rows; ++i) {
        const double u = std::sin(1.7 * i), v = std::cos(0.9 * i + 0.3);
        const double made[] = {u, v, u + v, u - v, 0.5 * u, -v};
        for (int k = 0; k < 6; ++k) numbers[std::string(1, static_cast<char>('a' + k))].push_back(made[k]);
        numbers["s"].push_back(0.5 + 0.4 * u), numbers["t"].push_back(0.5 - 0.4 * u), numbers["r"].push_back(0.5 + 0.4 * u * v);
        label.push_back(i % 3 ? "kept" : "other");
        text.push_back(std::string(static_cast<size_t>(1 + i % 4), 'x'));
        file.push_back(PictureName(i % kPictures));
        char cell[64];
        std::snprintf(cell, sizeof(cell), "%.4f %.4f %.4f %.4f", u, v, -u, -v);
        list.push_back(cell);
        uneven.push_back(i % 2 ? cell : "0.5 0.25");
    }
    std::vector<std::pair<std::string, Column>> columns;
    for (const auto& [name, values] : numbers) columns.push_back({name, Reals(values)});
    columns.push_back({"label", Texts(label)}), columns.push_back({"words", Texts(text)}), columns.push_back({"file", Texts(file)}), columns.push_back({"list", Texts(list)}), columns.push_back({"uneven", Texts(uneven)});
    return TableOf(columns);
}

// --- Graphs ----------------------------------------------------------------

struct Model {
    Graph g;
    int data = -1, adam = -1;

    int Add(T type, const std::string& name, const Params& params = {}) { return g.Add(type, name, params); }
    int After(int from, T type, const std::string& name, const Params& params = {}) {
        const int to = g.Add(type, name, params);
        g.Link(from, to);
        return to;
    }
    int OnPin(const std::string& pin, T type, const std::string& name, const Params& params = {}) {
        const int to = g.Add(type, name, params);
        g.Field(pin, to);
        return to;
    }
    int Loss(T type, const std::string& name, int prediction, const std::string& target, const Params& params = {}) {
        const int loss = g.Add(type, name, params);
        g.Link(prediction, loss, 0, 0);
        if (!target.empty()) g.Field(target, loss, 1);
        if (adam < 0) adam = g.Add(T::Adam, "Adam", {{"learning_rate", "0.02"}});
        g.Link(loss, adam);
        return loss;
    }
    void Set(const std::string& name, const std::string& key, const std::string& value) {
        for (auto& node : g.nodes)
            if (node.name == name) node.parameters[key] = value;
    }
};

const Params kSixOnly = {{"column_roles", R"({"r": "ignore", "s": "ignore", "t": "ignore"})"}};
constexpr const char* kSix = "a, b, c, d, e, f";

// The table -> Data Split (60 / 20 / 20) -> a Data Loader with these pins; no
// pins: its Data and Labels.
Model On(const std::string& pins, const Params& data = {}, const Params& loader = {}) {
    Model m;
    Params input = {{"dataset_name", kSet}, {"label_column", ""}, {"file_category", "tabular"}, {"data_loaded", "true"}, {"file_path", cyxwiz::PathText(root / "rows.csv")}};
    for (const auto& [key, value] : data) input[key] = value;
    Params settings = {{"batch_size", "9"}, {"epochs", "6"}, {"shuffle", "true"}, {"seed", "11"}};
    if (!pins.empty()) settings[cyxwiz::kPinsParameter] = pins;
    for (const auto& [key, value] : loader) settings[key] = value;
    m.data = m.g.Add(T::DataInput, "Rows", input);
    m.g.split = m.g.Add(T::DataSplit, "Split", {{"train_ratio", "0.6"}, {"val_ratio", "0.2"}, {"test_ratio", "0.2"}, {"shuffle", "true"}, {"seed", "5"}, {"stratified", "false"}});
    m.g.loader = m.g.Add(T::DataLoader, "Loader", settings);
    m.g.Link(m.data, m.g.split);
    m.g.Link(m.g.split, m.g.loader);
    return m;
}

Params Units(int units) { return {{"units", std::to_string(units)}}; }

// Six numbers through a layer of `narrow` and back.
Model Squeezed(const std::string& pins, const std::string& in, const std::string& out, int narrow = 2, T loss = T::MSELoss, int last = 6, const Params& data = {}) {
    Model m = On(pins, data);
    const int small = m.After(m.OnPin(in, T::Dense, "Wide", Units(8)), T::Tanh, "Bend");
    const int back = m.After(m.After(small, T::Dense, "Narrow", Units(narrow)), T::Dense, "Out", Units(last));
    m.Loss(loss, "Error", back, out);
    return m;
}
// The same six by a pin with a name, beside two more numbers the model reads.
Model Beside(int narrow = 2, T loss = T::MSELoss, int last = 6) {
    Model m = On(std::string("values: numbers(") + kSix + "); more: numbers(s, t)");
    const int join = m.g.Add(T::Concatenate, "Join", {{"dim", "1"}});
    m.g.Field("values", join, 0);
    m.g.Field("more", join, 1);
    const int small = m.After(m.After(join, T::Dense, "Wide", Units(8)), T::Tanh, "Bend");
    m.Loss(loss, "Error", m.After(m.After(small, T::Dense, "Narrow", Units(narrow)), T::Dense, "Out", Units(last)), "values");
    return m;
}
// The six columns alone, by the Data pin of a list of Data and Labels.
const std::string kData = "Data: numbers(a, b, c, d, e, f); Labels: category(*label)";

Params Filters(int filters, int kernel = 3) { return {{"filters", std::to_string(filters)}, {"kernel_size", std::to_string(kernel)}, {"padding", "same"}}; }

// A set of pictures in two folders, no list of pins: `layers` between the Data
// and an MSE Loss that reads it too.
Model OfPictures(const std::function<int(Model&, int)>& layers, T loss = T::MSELoss) {
    Model m;
    m.data = m.g.Add(T::DataInput, "Pictures", {{"dataset_name", kPictureSet}, {"file_category", "image"}, {"data_loaded", "true"}, {"folder_path", cyxwiz::PathText(root / "set")}, {"image_layout", "0"}});
    m.g.split = m.After(m.data, T::DataSplit, "Split", {{"train_ratio", "0.5"}, {"val_ratio", "0.25"}, {"test_ratio", "0.25"}, {"shuffle", "true"}, {"seed", "5"}, {"stratified", "false"}});
    m.g.loader = m.After(m.g.split, T::DataLoader, "Loader", {{"batch_size", "5"}, {"epochs", "6"}, {"shuffle", "true"}, {"seed", "11"}});
    const int sized = m.After(m.g.loader, T::Resize, "Resize", {{"width", "5"}, {"height", "4"}, {"mode", "exact"}});
    m.g.Link(sized, m.Loss(loss, "Error", layers(m, sized), ""), 0, 1);
    return m;
}

// --- Compile and train -----------------------------------------------------

cyxwiz::TrainingConfiguration Compiled(const Model& m) { return cyxwiz::GraphCompiler{}.Compile(m.g.nodes, m.g.links, true); }
std::string Said(const cyxwiz::TrainingConfiguration& config, IssueLevel level) {
    std::string words;
    for (const auto& issue : config.issues)
        if (issue.level == level) words += "\n        [" + issue.node_name + "] " + issue.message;
    return words;
}
std::string Errors(const cyxwiz::TrainingConfiguration& config) { return Said(config, IssueLevel::Error); }
// One of the graph's `count` errors is on node `on` and holds `words`.
void Refused(const Model& m, const std::string& on, const std::string& words, const std::string& what, size_t count = 1) {
    const auto config = Compiled(m);
    size_t errors = 0;
    bool said = false;
    for (const auto& issue : config.issues) {
        if (issue.level != IssueLevel::Error) continue;
        ++errors;
        said = said || (issue.node_name == on && Has(issue.message, words));
    }
    Check(errors == count && said, what + " is refused:" + (errors ? Errors(config) : " it compiles"));
}
bool WarnsOfCopy(const cyxwiz::TrainingConfiguration& config) { return Has(Said(config, IssueLevel::Warning), "can learn to copy"); }
void Copies(const Model& m, bool can, const std::string& what) {
    const auto config = Compiled(m);
    Check(!config.HasErrors() && WarnsOfCopy(config) == can, what + (can ? " can copy, and is told so" : " cannot copy") + Errors(config) + (can ? "" : Said(config, IssueLevel::Warning)));
}

cyxwiz::RunDatasets Data() {
    cyxwiz::RunDatasets data;
    data.parquet = [](const std::string& name) { return cyxwiz::DataRegistry::Instance().GetParquetBackedDataset(name); };
    data.arrow = [](const std::string& name) { return cyxwiz::DataRegistry::Instance().GetArrowDataset(name); };
    data.media = [](const cyxwiz::TrainingConfiguration&, const std::string& name) -> std::optional<cyxwiz::TrainingRecipe> {
        if (auto pictures = cyxwiz::DataRegistry::Instance().CopyImageDatasetEntry(name)) return cyxwiz::ImageTrainingRecipe(std::move(*pictures));
        return std::nullopt;
    };
    return data;
}

struct Run {
    std::vector<float> losses, validation;
    std::map<std::string, std::vector<float>> weights;
    cyxwiz::TrainingMetrics metrics;
    std::shared_ptr<cyxwiz::TrainingExecutor> executor;
    std::shared_ptr<cyxwiz::IExecutableModel> model;
    int batches = 0;
    std::string error;
};
Run Train(cyxwiz::TrainingConfiguration config, int epochs, const fs::path& folder = {}, const fs::path& from = {}, int stop_at = 0, cyxwiz::RunIdentity identity = {"own_answer"}) {
    Run run;
    if (config.HasErrors()) {
        run.error = Errors(config);
        return run;
    }
    config.epochs = epochs;
    config.model_seed = 3;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.loader.stop_after_steps = stop_at;
    const auto recipe = cyxwiz::ResolveRun(config, Data());
    if (!recipe.make) {
        run.error = recipe.error;
        return run;
    }
    run.executor = recipe.make(config, config.batch_size, run.error);
    if (!run.executor) return run;
    if (!folder.empty() || !from.empty()) {
        if (from.empty()) run.executor->SetRunFolder(folder);
        else run.executor->SetResumeFrom(from);
        run.executor->EnableResumeCheckpoints(identity, 100);
    }
    try {
        run.executor->Train(
            epochs, config.batch_size, [&](int, int, int, float, float) { ++run.batches; },
            [&](int, float train, float, float validation, float, float) {
                run.losses.push_back(train);
                run.validation.push_back(validation);
            });
    } catch (const std::exception& e) {
        run.error = e.what();
    }
    run.metrics = run.executor->GetMetrics();
    if (run.metrics.terminal_status != "completed" && run.error.empty()) run.error = run.metrics.status_message;
    run.model = run.executor->ReleaseModel();
    if (run.model)
        for (const auto& [name, tensor] : run.model->GetParameters()) run.weights[name].assign(tensor.Data<float>(), tensor.Data<float>() + tensor.NumElements());
    return run;
}
std::string Shown(const std::vector<float>& losses) {
    std::string text;
    char number[32];
    for (const float loss : losses) {
        std::snprintf(number, sizeof(number), " %.6g", loss);
        text += number;
    }
    return text;
}

Run Learns(const Model& m, const std::string& what, int epochs = 12, float share = 0.5f) {
    const Run run = Train(Compiled(m), epochs);
    const bool learned = run.losses.size() == static_cast<size_t>(epochs) && run.losses.back() < share * run.losses.front() && std::isfinite(run.validation.back()) && std::isfinite(run.metrics.test_loss);
    Check(run.error.empty() && learned, what + " trains:" + Shown(run.losses) + run.error);
    const Run again = Train(Compiled(m), epochs);
    Check(run.error.empty() && again.losses == run.losses && again.weights == run.weights && !run.weights.empty(), "    and trains the same again");
    return run;
}

// Run Test of `model`; `trained`: the run that made it.
cyxwiz::TestingMetrics Tested(cyxwiz::TrainingConfiguration config, std::shared_ptr<cyxwiz::IExecutableModel> model, const std::optional<cyxwiz::TrainedRun>& trained, std::string& failure, int batch = 8) {
    failure.clear();
    if (trained) failure = cyxwiz::TakeTrainedNormalization(trained->config.preprocessing, config.preprocessing);
    if (!failure.empty()) return {};
    cyxwiz::TestExecutor tester(config, cyxwiz::ResolveRun(config, Data()).make_test);
    tester.SetModel(std::move(model));
    if (trained) tester.SetTrainedRun(*trained);
    try {
        tester.Test(batch);
    } catch (const std::exception& e) {
        failure = e.what();
    }
    auto metrics = tester.GetMetrics();
    if (!metrics.is_complete && failure.empty()) failure = metrics.status_message;
    return metrics;
}
cyxwiz::TestingMetrics Tested(cyxwiz::TrainingConfiguration config, std::shared_ptr<cyxwiz::IExecutableModel> model, const Run* trained, std::string& failure, int batch = 8) {
    std::optional<cyxwiz::TrainedRun> run;
    if (trained) run = cyxwiz::TrainedRun{trained->executor->GetConfig(), trained->executor->GetLabelPolicy()};
    return Tested(std::move(config), std::move(model), run, failure, batch);
}
bool Near(double one, double other, double within = 1e-5) { return std::abs(one - other) <= within * (1.0 + std::abs(other)); }

// --- The tests -------------------------------------------------------------

void TestCompiled() {
    const auto plain = Compiled(Squeezed("", "Data", "Data", 2, T::MSELoss, 6, kSixOnly));
    Check(!plain.HasErrors() && !plain.HasFields() && plain.target.origin == TargetOrigin::Input && plain.target.primary_column.empty() && plain.losses.size() == 1 &&
              plain.losses[0].target_part == cyxwiz::kDataPart && plain.losses[0].output_size == 6 && plain.output_size == 6 && plain.input_shape == std::vector<size_t>{6},
          "a table's Data goes to the model and to Targets, with no label" + Errors(plain));
    Params labels = kSixOnly;
    labels["label_column"] = "a";
    const auto labelled = Compiled(Squeezed("", "Data", "Data", 2, T::MSELoss, 5, labels));
    Check(!labelled.HasErrors() && labelled.input_shape == std::vector<size_t>{5}, "the column chosen as the label still stays out of the rows" + Errors(labelled));
    const auto listed = Compiled(Squeezed(kData, "Data", "Data"));
    Check(!listed.HasErrors() && !listed.HasFields() && listed.target.origin == TargetOrigin::Input && listed.input_shape == std::vector<size_t>{6}, "the same with a saved list of Data and Labels" + Errors(listed));
    const auto named = Compiled(Beside());
    Check(!named.HasErrors() && named.HasFields() && named.fields.at(0).role == cyxwiz::FieldRole::Input && named.losses.at(0).target_part == "values" && named.output_size == 6,
          "a pin with a name is the model's and the loss's" + Errors(named));

    for (const T loss : {T::MSELoss, T::L1Loss, T::SmoothL1Loss, T::HuberLoss}) {
        const auto config = Compiled(Squeezed(kData, "Data", "Data", 2, loss));
        Check(!config.HasErrors() && !config.losses.empty() && config.losses[0].continuous, "a loss on numbers compares a row with itself" + Errors(config));
    }

    // What the chosen loss and the layers must be.
    Refused(Squeezed(kData, "Data", "Data", 2, T::CrossEntropyLoss), "Error", "does not compare numbers with numbers", "a loss that learns classes on the Data");
    Refused(Squeezed(kData, "Data", "Data", 2, T::MSELoss, 4), "Out", "set the last layer's units to 6", "a last layer of 4 for a row of 6 on the Data");
    Refused(Beside(2, T::CrossEntropyLoss), "Error", "numbers", "a loss that learns classes on a pin with a name");
    Refused(Squeezed("list: number_list(list) shorter=set; said: text(words)", "list", "list", 2, T::BCEWithLogits, 4), "Error", "does not learn number lists, whatever their lengths", "a BCE on lists that all have one length", 2);
    Refused(Squeezed("list: number_list(uneven) shorter=set; said: text(words)", "list", "list", 2, T::BCEWithLogits, 4), "Error", "does not learn number lists, whatever their lengths", "a BCE on lists of several lengths", 2);
    Refused(Beside(2, T::MSELoss, 4), "Error \xC2\xB7 values", "set the last layer's units to 6", "a last layer of 4 for a row of 6 on a pin with a name");
    Model texts = On("said: text(words); list: number_list(list)");
    texts.Loss(T::MSELoss, "Error", texts.After(texts.OnPin("said", T::Embedding, "Characters", {{"num_embeddings", "16"}, {"embedding_dim", "4"}}), T::TimeDistributed, "Out", {{"units", "1"}}), "said");
    Refused(texts, "Error", "length of their own", "a text as its own answer", 2);
    // Two pins on the same columns say it too; one that holds more, or less, gives the answer away.
    const std::string six = std::string("out: numbers(") + kSix + ")";
    Check(!Compiled(Squeezed("in: numbers(f, e, d, c, b, a); " + six, "in", "out")).HasErrors(), "one pin into the model and another with its columns to Targets");
    Refused(Squeezed(std::string("in: numbers(") + kSix + ", s); " + six, "in", "out"), "Error", "Take the column out of the pin 'in'", "the answer's columns among others the model reads");
    Refused(Squeezed("in: numbers(a, b); " + six, "in", "out"), "Error", "Take the column out of the pin 'in'", "some of the answer's columns");
    // The label, and the names of classes, are no rows to give back.
    Refused(Squeezed("truth: numbers(*label); said: text(words)", "truth", "truth", 2, T::MSELoss, 1, {{"label_column", "a"}}), "Wide", "reads the labels", "the label as the model's input and its answer");
    Model kinds = On("kind: category(label); said: text(words)");
    kinds.Loss(T::CrossEntropyLoss, "Error", kinds.After(kinds.After(kinds.OnPin("kind", T::Embedding, "Kinds", {{"num_embeddings", "4"}, {"embedding_dim", "4"}}), T::Flatten, "Flat"), T::Dense, "Out", Units(2)), "kind");
    Refused(kinds, "Error", "learns to copy", "a class as the model's input and its answer");
    const Model list = Squeezed("list: number_list(list) shorter=set; said: text(words)", "list", "list", 2, T::MSELoss, 4);
    const auto lists = Compiled(list);
    Check(!lists.HasErrors() && !lists.losses.at(0).target_padded, "lists of one length are rows of one size" + Errors(lists));
    const Run listed_run = Learns(list, "lists of one length");
    std::string why;
    const auto of_lists = Tested(lists, listed_run.model, &listed_run, why);
    Check(why.empty() && of_lists.row_errors.size() == 12 && of_lists.regression_width == 4, "    and each list has its own error " + why);
    Refused(Squeezed("list: number_list(uneven) shorter=set; said: text(words)", "list", "list", 2, T::MSELoss, 4), "Error", "length of their own", "lists of several lengths");

    // A column of labels beside it, for a loss of its own.
    Model both = Squeezed(kData, "Data", "Data", 2, T::MSELoss, 6, {{"label_column", "label"}});
    int narrow = -1;
    for (const auto& node : both.g.nodes)
        if (node.name == "Narrow") narrow = node.id;
    both.Loss(T::CrossEntropyLoss, "Kind", both.After(narrow, T::Dense, "Scores", Units(2)), "Labels");
    const auto two = Compiled(both);
    Check(!two.HasErrors() && two.losses.size() == 2 && two.losses[0].label == "Kind" && two.losses[1].target_part == cyxwiz::kDataPart && two.target.origin != TargetOrigin::Input,
          "a loss on the label beside it reads the label, and is the run's first" + Errors(two));
    Learns(both, "the rows and their label, learned together", 12, 0.6f);
}

// A step between the Data Loader and the model is seen by both, or is refused.
void TestSteps() {
    Model m = On(kData);
    const int scaled = m.OnPin("Data", T::Normalize, "Scale", {{"statistics", "training"}});
    const int back = m.After(m.After(scaled, T::Dense, "Narrow", Units(2)), T::Dense, "Out", Units(6));
    const int loss = m.Loss(T::MSELoss, "Error", back, "");
    Model before = m;
    m.g.Link(scaled, loss, 0, 1);
    const Run run = Learns(m, "numbers a Normalize scales");
    std::string failure;
    const auto metrics = Tested(Compiled(m), run.model, &run, failure);
    Check(failure.empty() && Near(metrics.test_loss, run.metrics.test_loss) && metrics.row_errors.size() == 12, "    and Run Test compares them as they were scaled " + failure);
    before.g.Field("Data", loss, 1);
    const auto apart = Compiled(before), after = Compiled(m);
    Check(!apart.HasErrors() && !after.HasErrors() && Train(apart, 2).losses == Train(after, 2).losses, "what Normalize gives is the answer, wherever the wire leaves" + Errors(apart) + Errors(after));

    // Two pins on the same columns, and the steps on one of them only.
    Model seen = On(std::string("in: numbers(") + kSix + "); out: numbers(" + kSix + ")");
    const int narrow = seen.After(seen.OnPin("in", T::Normalize, "Scale", {{"statistics", "training"}}), T::Dense, "Narrow", Units(2));
    seen.Loss(T::MSELoss, "Error", seen.After(narrow, T::Dense, "Out", Units(6)), "out");
    const Run as_stored = Learns(seen, "a Normalize on the model's pin alone", 30);
    const auto stored = Tested(Compiled(seen), as_stored.model, &as_stored, failure);
    bool raw = failure.empty() && stored.regression_width == 6 && stored.row_ids.size() == 12 && stored.regression_truth.size() == 72;
    for (size_t row = 0; raw && row < 12; ++row)
        raw = Near(stored.regression_truth[row * 6], std::sin(1.7 * static_cast<double>(stored.row_ids[row])));
    Check(raw, "    learns the numbers as the table holds them " + failure);
}

void TestCopies() {
    Copies(Squeezed(kData, "Data", "Data", 2), false, "a layer of 2 between 6 and 6");
    Copies(Squeezed(kData, "Data", "Data", 6), true, "no layer narrower than a row of 6");
    Copies(Beside(5), false, "a pin with a name and a layer of 5");
    Copies(Beside(7), true, "a pin with a name and a layer of 7");

    // Something that disturbs the row, and a way around the narrow layer.
    Model shaken = On(kData);
    shaken.Loss(T::MSELoss, "Error", shaken.After(shaken.After(shaken.OnPin("Data", T::Dropout, "Shake", {{"rate", "0.2"}}), T::Dense, "Wide", Units(8)), T::Dense, "Out", Units(6)), "Data");
    Copies(shaken, false, "a Dropout before a wide layer");

    // The same said with two pins.
    const std::string twice = "in: numbers(a, b, c, d, e, f); out: numbers(f, e, d, c, b, a)";
    Copies(Squeezed(twice, "in", "out"), false, "two pins on the same columns and a layer of 2");
    Copies(Squeezed(twice, "in", "out", 7), true, "two pins on the same columns and a layer of 7");
    Model one_shaken = On(twice);
    one_shaken.Loss(T::MSELoss, "Error", one_shaken.After(one_shaken.After(one_shaken.OnPin("in", T::Dropout, "Shake", {{"rate", "0.2"}}), T::Dense, "Wide", Units(8)), T::Dense, "Out", Units(6)), "out");
    Copies(one_shaken, false, "two pins, and a Dropout on the one the model reads");
    const auto around = [](int past) {
        Model m = On(kData);
        const int out = m.After(m.OnPin("Data", T::Dense, "Narrow", Units(2)), T::Dense, "Out", Units(6));
        const int join = m.g.Add(T::Concatenate, "Join", {{"dim", "1"}});
        m.g.Link(out, join, 0, 0);
        const int by = m.OnPin("Data", T::Dense, "Around", Units(past));
        m.g.Link(by, join, 0, 1);
        m.Loss(T::MSELoss, "Error", m.After(join, T::Dense, "Last", Units(6)), "Data");
        return m;
    };
    Copies(around(4), true, "2 values through one branch and 4 through another");
    Copies(around(3), false, "2 values and 3");
    Model skip = On(kData);
    const int out = skip.After(skip.OnPin("Data", T::Dense, "Narrow", Units(2)), T::Dense, "Out", Units(6));
    const int sum = skip.g.Add(T::Add, "Sum");
    skip.g.Link(out, sum, 0, 0);
    skip.g.Field("Data", sum, 1);
    skip.Loss(T::MSELoss, "Error", sum, "Data");
    Copies(skip, true, "a skip around the narrow layer");

    // 4 x 5 of 3: 60 values a picture.
    const auto maps = [](int filters) { return OfPictures([=](Model& m, int from) { return m.After(m.After(from, T::Conv2D, "Look", Filters(filters)), T::Conv2D, "Draw", Filters(3)); }); };
    Copies(maps(3), true, "feature maps of 4 x 5 x 3");
    Copies(maps(2), false, "feature maps of 4 x 5 x 2");
    const auto smaller = [](int filters) {
        return OfPictures([=](Model& m, int from) {
            const int small = m.After(from, T::Conv2D, "Look", {{"filters", std::to_string(filters)}, {"kernel_size", "2"}, {"stride", "2"}, {"padding", "0"}});
            return m.After(m.After(small, T::Flatten, "Flat"), T::Dense, "Draw", Units(60));
        });
    };
    Copies(smaller(15), true, "feature maps of 2 x 2 x 15");
    Copies(smaller(14), false, "feature maps of 2 x 2 x 14");
}

void TestTable(const fs::path& work) {
    const Model m = Squeezed(kData, "Data", "Data");
    const Run run = Learns(m, "a table that learns its own rows");
    const auto config = Compiled(m);

    // The same columns by two pins, one in and one to compare with, are the same run.
    const Run apart = Train(Compiled(Squeezed(std::string("in: numbers(") + kSix + "); out: numbers(" + kSix + ")", "in", "out")), 12);
    const Run one_pin = Train(Compiled(Squeezed(std::string("in: numbers(") + kSix + "); said: text(words)", "in", "in")), 12);
    // Near: with NVIDIA's library beside the Engine the first two part in the last digits.
    const auto near_all = [](const std::vector<float>& one, const std::vector<float>& other) {
        return one.size() == other.size() && std::equal(one.begin(), one.end(), other.begin(), [](float a, float b) { return Near(a, b); });
    };
    const auto near_weights = [&](const Run& one, const Run& other) {
        return one.weights.size() == other.weights.size() &&
               std::all_of(one.weights.begin(), one.weights.end(), [&](const auto& weight) { return other.weights.count(weight.first) > 0 && near_all(weight.second, other.weights.at(weight.first)); });
    };
    Check(apart.error.empty() && one_pin.error.empty() && near_all(apart.losses, one_pin.losses) && near_weights(apart, one_pin),
          "two pins on the same columns and one pin are one run:" + Shown(apart.losses) + apart.error + "," + Shown(one_pin.losses) + one_pin.error);
    Check(near_all(apart.losses, run.losses), "and so is the Data:" + Shown(run.losses));

    // Goes on inside an epoch to the same weights.
    auto identity = cyxwiz::GraphRunIdentity("{}", m.g.nodes, m.g.links, "");
    identity.run_id = "own_answer";
    const Run whole = Train(config, 4);
    const Run cut = Train(config, 4, work / "resume", {}, 6, identity);
    const fs::path checkpoint = work / "resume" / cyxwiz::TrainingResumeCheckpointName(2, 2);
    Check(cut.batches == 6 && fs::exists(checkpoint / "manifest.json"), "a run stops inside its second epoch" + cut.error);
    const Run rest = Train(config, 4, {}, checkpoint, 0, identity);
    Check(rest.error.empty() && !rest.weights.empty() && rest.weights == whole.weights, "and goes on to the weights of the run that never stopped, bit for bit" + rest.error);

    // Run Test: the run's own loss, and an error for each row.
    std::string failure;
    const auto metrics = Tested(config, run.model, &run, failure);
    Check(failure.empty() && Near(metrics.test_loss, run.metrics.test_loss) && metrics.regression_mode && metrics.row_errors.size() == 12 && metrics.confusion_matrix.class_names.empty(),
          "Run Test finds the run's loss with no label: " + std::to_string(metrics.test_loss) + ", the run " + std::to_string(run.metrics.test_loss) + " " + failure);
    double sum = 0.0;
    bool as_kept = metrics.regression_truth.size() == 72 && metrics.regression_predictions.size() == 72;
    for (size_t i = 0; i < metrics.row_errors.size(); ++i) {
        double row = 0.0;
        for (size_t k = 0; as_kept && k < 6; ++k) row += std::pow(metrics.regression_predictions[i * 6 + k] - metrics.regression_truth[i * 6 + k], 2);
        as_kept = as_kept && Near(metrics.row_errors[i], std::sqrt(row / 6));
        sum += std::pow(metrics.row_errors[i], 2);
    }
    Check(as_kept && Near(sum / 12, metrics.test_loss, 1e-4), "a row's error is the root of its mean squared difference");

    // The same of a pin with a name, beside another one.
    const Run beside = Learns(Beside(), "a pin with a name that learns its own rows");
    const auto of_pin = Tested(Compiled(Beside()), beside.model, &beside, failure);
    Check(failure.empty() && Near(of_pin.test_loss, beside.metrics.test_loss) && of_pin.row_errors.size() == 12 && of_pin.regression_width == 6, "and Run Test gives its rows their error too " + failure);

    // The table a test writes, and reads back.
    const auto table = cyxwiz::PredictionsTableFromMetrics(metrics);
    cyxwiz::TestingMetrics read;
    std::string error;
    Check(table && table->GetColumnByName("row_id") && table->GetColumnByName("row_error") && cyxwiz::MetricsFromPredictionsTable(*table, read, error) && read.row_errors == metrics.row_errors && read.regression_mode,
          "the table of rows has each row's error, and reads back " + error);
    const auto shown = cyxwiz::test_report::BuildView(metrics, nullptr);
    Check(shown.largest_errors.size() == 12 && metrics.row_errors[shown.largest_errors.front()] == *std::max_element(metrics.row_errors.begin(), metrics.row_errors.end()) &&
              metrics.row_errors[shown.largest_errors.back()] == *std::min_element(metrics.row_errors.begin(), metrics.row_errors.end()),
          "and the results list the odd rows first");
    Check(!cyxwiz::TrainedGraphChange(config, Compiled(Squeezed(kData, "Data", "Data", 2, T::L1Loss))).empty(), "a graph with another loss is not the trained one");

    // A few rows, or none in a part.
    auto& registry = cyxwiz::DataRegistry::Instance();
    for (const int rows : {1, 3}) {
        const std::string name = "own_answer_" + std::to_string(rows);
        registry.RegisterArrowTable(Rows(rows), name);
        Model few = m;
        few.Set("Rows", "dataset_name", name), few.Set("Split", "train_ratio", "1"), few.Set("Split", "val_ratio", "0"), few.Set("Split", "test_ratio", "0"), few.Set("Loader", "batch_size", std::to_string(rows));
        const Run small = Train(Compiled(few), 3);
        Check(small.error.empty() && small.losses.size() == 3 && small.batches == 3 && small.losses.back() < small.losses.front(), std::to_string(rows) + " row(s) in one batch:" + Shown(small.losses) + small.error);
    }
    registry.RegisterArrowTable(Rows(0), "own_answer_0");
    Model none = m;
    none.Set("Rows", "dataset_name", "own_answer_0");
    const Run empty = Train(Compiled(none), 1);
    Check(!empty.error.empty(), "a table with no rows is refused, not trained: " + empty.error);

    // Folds are scored by a column to predict.
    cyxwiz::CrossValidationSettings folds;
    const auto folded = cyxwiz::RunCrossValidation(config, registry.GetArrowDataset(kSet), "", 1, 9, folds, {});
    Check(!folded.ok && Has(folded.error, "learns the rows it reads"), "Cross-validation says why it cannot: " + folded.error);
}

void TestShares() {
    const auto shares = [](const std::string& columns, T loss, T last) {
        Model m = On("Data: numbers(" + columns + "); Labels: category(*label)");
        int at = m.After(m.OnPin("Data", T::Dense, "Narrow", Units(2)), T::Dense, "Out", Units(3));
        if (last != T::Identity) at = m.After(at, last, "Between");
        m.Loss(loss, "Error", at, "Data");
        return m;
    };
    const Run run = Learns(shares("s, t, r", T::BCELoss, T::Sigmoid), "a BCE on values between 0 and 1", 12, 0.99f);
    Learns(shares("s, t, r", T::BCEWithLogits, T::Identity), "a BCE with Logits on the same", 12, 0.99f);
    std::string failure;
    const auto metrics = run.error.empty() ? Tested(Compiled(shares("s, t, r", T::BCELoss, T::Sigmoid)), run.model, &run, failure) : cyxwiz::TestingMetrics{};
    Check(failure.empty() && metrics.regression_mode && metrics.row_errors.size() == 12 && metrics.confusion_matrix.class_names.empty(), "is tested by its error, not by classes " + failure);
    Refused(shares("s, t, a", T::BCELoss, T::Sigmoid), "Error \xC2\xB7 Data", "'a' goes from", "a BCE on a column below 0");
    Model scaled = shares("s, t, r", T::BCELoss, T::Sigmoid);
    for (auto& link : scaled.g.links)
        if (link.from_node == scaled.g.loader && link.to_node != scaled.g.loss) {
            const int scale = scaled.g.Add(T::Normalize, "Scale", {{"statistics", "training"}});
            const int to = link.to_node, pin = link.to_pin;
            if (scaled.g.Node(to).type != T::Dense) continue;
            link.to_node = scale, link.to_pin = scaled.g.Node(scale).inputs.at(0).id;
            scaled.g.LinkPins(scale, scaled.g.Node(scale).outputs.at(0).id, to, pin);
            break;
        }
    Refused(scaled, "Error", "'Scale'", "a BCE after a Normalize");

    // What Compile cannot see stops the run before its first batch: one value
    // among more than it samples, in the Data, a pin with a name and a Test table.
    std::vector<std::optional<double>> half(1200000, 0.5), rare = half;
    rare[600001] = 40.0;
    auto& registry = cyxwiz::DataRegistry::Instance();
    registry.RegisterArrowTable(TableOf({{"p", Reals(half)}, {"q", Reals(rare)}}), "own_answer_rare");
    std::vector<std::optional<double>> whole(20, 1.0);
    for (size_t i = 0; i < whole.size(); i += 2) whole[i] = 0.0;
    whole[1] = std::nextafter(1.0, 2.0);  // the last bit of a scaled double: 1 as the model reads it
    registry.RegisterArrowTable(TableOf({{"p", Reals(whole)}, {"q", Reals(whole)}}), "own_answer_shares");
    Model long_one = Squeezed("", "Data", "Data", 1, T::BCEWithLogits, 2, {{"dataset_name", "own_answer_rare"}});
    Model named = On("seen: numbers(p, q); more: numbers(p)", {{"dataset_name", "own_answer_rare"}});
    const int join = named.g.Add(T::Concatenate, "Join", {{"dim", "1"}});
    named.g.Field("seen", join, 0), named.g.Field("more", join, 1);
    named.Loss(T::BCEWithLogits, "Error", named.After(named.After(join, T::Dense, "Narrow", Units(1)), T::Dense, "Out", Units(2)), "seen");
    for (Model* m : {&long_one, &named}) {
        m->Set("Loader", "batch_size", "100000");
        const Run late = Train(Compiled(*m), 1);
        Check(late.batches == 0 && Has(late.error, "compares values between 0 and 1, and the column 'q' goes from 0.5 to 40"),
              std::string("a BCE on ") + (m == &named ? "a pin" : "the Data") + " with one 40 among 1.2 million rows does not train:" + Shown(late.losses) + late.error);
    }
    for (const std::string test : {"own_answer_shares", "own_answer_rare"}) {
        Model m = Squeezed("", "Data", "Data", 1, T::BCEWithLogits, 2, {{"dataset_name", "own_answer_shares"}});
        m.g.Link(m.Add(T::DataInput, "Test rows", {{"dataset_name", test}, {"file_category", "tabular"}, {"data_loaded", "true"}}), m.g.split, 0, 2);
        const auto config = Compiled(m);
        const Run ends = Train(config, 1);
        const bool right = test == "own_answer_rare" ? ends.batches == 0 && Has(ends.error, "goes from 0.5 to 40") : ends.error.empty() && ends.batches > 0;
        Check(!config.HasErrors() && right, "a BCE on rows of 0 and 1, tested on the table " + test + ":" + Shown(ends.losses) + " " + ends.error);
    }
}

// The weights that hand a row on as it is: 1 on the diagonal of every square
// kernel, 0 elsewhere.
void HandOn(cyxwiz::IExecutableModel& model) {
    std::map<std::string, cyxwiz::Tensor> set;
    for (const auto& [name, tensor] : model.GetParameters()) {
        std::vector<float> values(tensor.NumElements(), 0.0f);
        const size_t side = static_cast<size_t>(std::lround(std::sqrt(static_cast<double>(values.size()))));
        if (Has(name, "weight"))
            for (size_t i = 0; i < side; ++i) values[i * side + i] = 1.0f;
        set[name] = cyxwiz::Tensor(tensor.Shape(), values.data());
    }
    model.SetParameters(set);
}
// A model that hands its pictures on has no error: the loss compares each value
// with its own, whatever the order the layers keep them in.
void ComparesInPlace(const Model& m, const std::string& what) {
    const auto config = Compiled(m);
    auto built = cyxwiz::BuildExecutableFromConfig(config);
    if (!built.ok()) return Check(false, what + " builds" + Errors(config) + built.error_message);
    HandOn(*built.model);
    std::string failure;
    const auto metrics = Tested(config, std::shared_ptr<cyxwiz::IExecutableModel>(std::move(built.model)), nullptr, failure, 4);
    const bool none = std::all_of(metrics.row_errors.begin(), metrics.row_errors.end(), [](float e) { return e < 1e-6f; });
    Check(failure.empty() && metrics.test_loss < 1e-10f && !metrics.row_errors.empty() && none, what + ": a model that hands the picture on has no error: " + std::to_string(metrics.test_loss) + " " + failure);
}

// The six columns as pictures of 1 x 2 of 3 channels.
Model OfRows(const std::function<int(Model&, int)>& layers) {
    Model m = On(kData);
    m.Loss(T::MSELoss, "Error", layers(m, m.OnPin("Data", T::Reshape, "Lay out", {{"shape", "1, 2, 3"}})), "Data");
    return m;
}

void TestPictures() {
    const auto maps = [](Model& m, int from) { return m.After(m.After(from, T::Conv2D, "Look", Filters(2)), T::Conv2D, "Draw", Filters(3)); };
    const auto row = [](Model& m, int from) { return m.After(m.After(m.After(from, T::Flatten, "Flat"), T::Dense, "Narrow", Units(4)), T::Dense, "Draw", Units(60)); };
    const auto config = Compiled(OfPictures(maps));
    Check(!config.HasErrors() && config.target.origin == TargetOrigin::Input && config.input_shape == std::vector<size_t>{4, 5, 3} && config.output_size == 60, "a set of pictures goes to the model and to Targets" + Errors(config));
    Learns(OfPictures(maps), "pictures against feature maps", 20, 0.6f);
    const Run rows = Learns(OfPictures(row), "pictures against a row of numbers", 20, 0.6f);
    std::string failure;
    const auto metrics = rows.error.empty() ? Tested(Compiled(OfPictures(row)), rows.model, &rows, failure) : cyxwiz::TestingMetrics{};
    Check(failure.empty() && Near(metrics.test_loss, rows.metrics.test_loss) && metrics.row_errors.size() == 6, "Run Test reads no class folder: " + failure);

    ComparesInPlace(OfPictures([](Model& m, int from) { return m.After(from, T::Conv2D, "Hand on", Filters(3, 1)); }), "feature maps");
    ComparesInPlace(OfPictures([](Model& m, int from) { return m.After(m.After(from, T::Flatten, "Flat"), T::Dense, "Hand on", Units(60)); }), "a row of numbers");
    ComparesInPlace(OfPictures([](Model& m, int from) { return m.After(m.After(from, T::Conv2D, "Hand on", Filters(3, 1)), T::Flatten, "Flat"); }), "feature maps laid out as a row");
    Refused(OfPictures([](Model& m, int from) { return m.After(from, T::Conv2D, "Draw", Filters(4)); }), "Draw", "a Conv2D with 3 filters", "feature maps of 4 channels for pictures of 3");
    Refused(OfPictures([](Model& m, int from) { return m.After(m.After(from, T::Flatten, "Flat"), T::Dense, "Draw", Units(59)); }), "Draw", "set the last layer's units to 60", "a row of 59 for a picture of 60 values");

    // The same by a pin of a table.
    const auto pin = [](const std::function<int(Model&, int)>& layers) {
        Model m = On("picture: picture(file); x: numbers(a)");
        const int sized = m.OnPin("picture", T::Resize, "Resize", {{"width", "5"}, {"height", "4"}, {"mode", "exact"}});
        const int loss = m.Loss(T::MSELoss, "Error", layers(m, sized), "");
        m.g.Link(sized, loss, 0, 1);
        return m;
    };
    Learns(pin(maps), "a pin of pictures against feature maps", 12, 0.6f);
    ComparesInPlace(pin([](Model& m, int from) { return m.After(from, T::Conv2D, "Hand on", Filters(3, 1)); }), "feature maps of a pin");
    ComparesInPlace(pin([](Model& m, int from) { return m.After(m.After(from, T::Flatten, "Flat"), T::Dense, "Hand on", Units(60)); }), "a row of numbers of a pin");
    ComparesInPlace(pin([](Model& m, int from) { return m.After(m.After(from, T::Conv2D, "Hand on", Filters(3, 1)), T::Flatten, "Flat"); }), "feature maps of a pin laid out as a row");

    // Rows of numbers that a Reshape makes pictures of are compared as those.
    ComparesInPlace(OfRows([](Model& m, int from) { return m.After(from, T::Conv2D, "Hand on", Filters(3, 1)); }), "rows laid out as pictures");
    ComparesInPlace(OfRows([](Model& m, int from) { return m.After(m.After(from, T::Conv2D, "Hand on", Filters(3, 1)), T::Flatten, "Flat"); }), "and as rows again");
}

// One column by two pins: changed on the way in, and clean to compare with.
// What both do at random they do alike.
void TestNoise() {
    const auto steps = [](Model& m, const std::string& pin, const std::string& sigma) {
        int at = m.OnPin(pin, T::Resize, "Resize " + pin, {{"width", "6"}, {"height", "6"}, {"mode", "exact"}});
        if (!sigma.empty()) at = m.After(at, T::GaussianNoise, "Noise", {{"sigma", sigma}, {"clip", "false"}});
        at = m.After(at, T::RandomCrop, "Crop " + pin, {{"width", "4"}, {"height", "4"}});
        return m.After(at, T::HorizontalFlip, "Flip " + pin, {{"probability", "0.5"}});
    };
    const auto graph = [&](const std::string& sigma) {
        Model m = On("seen: picture(file); clean: picture(file)");
        const int seen = steps(m, "seen", sigma), clean = steps(m, "clean", "");
        const int loss = m.Loss(T::MSELoss, "Error", m.After(m.After(seen, T::Conv2D, "Look", Filters(4)), T::Conv2D, "Draw", Filters(3)), "");
        m.g.Link(clean, loss, 0, 1);
        return m;
    };
    const Model noisy = graph("0.01");
    const auto config = Compiled(noisy);
    Check(!config.HasErrors() && config.fields.at(0).role == cyxwiz::FieldRole::Input && config.fields.at(1).role == cyxwiz::FieldRole::Target && !WarnsOfCopy(config), "one picture goes in with noise, and clean to Targets" + Errors(config));
    if (config.HasErrors()) return;
    Learns(noisy, "pictures with noise against the clean ones", 12, 0.6f);

    std::shared_ptr<const cyxwiz::LabelPolicy> labels;
    const auto pins = cyxwiz::MakePinsBatcher(config, cyxwiz::DataRegistry::Instance().GetArrowDataset(kSet)->GetArrowTable(), "", 9, labels);
    double noise = 0.0, apart = 0.0;
    size_t values = 0, changed = 0;
    std::map<int64_t, std::vector<float>> first;
    for (int epoch = 1; epoch <= 3; ++epoch) {
        pins->BeginEpoch(epoch);
        for (size_t b = 0; b < pins->GetNumBatches(); ++b) {
            const auto batch = pins->GetNextBatch();
            const cyxwiz::Tensor &in = batch.fields.at(0).values, &out = batch.fields.at(1).values;
            const float *seen = in.Data<float>(), *clean = out.Data<float>();
            const size_t each = out.NumElements() / batch.size;
            for (size_t i = 0; i < out.NumElements(); ++i) {
                noise += std::pow(seen[i] - clean[i], 2);
                apart = std::max(apart, static_cast<double>(std::abs(seen[i] - clean[i])));
                ++values;
            }
            for (size_t r = 0; r < batch.size; ++r) {
                std::vector<float> now(clean + r * each, clean + (r + 1) * each);
                const auto [at, fresh] = first.try_emplace(batch.row_ids.at(r), now);
                changed += !fresh && at->second != now;
            }
        }
        pins->Reset();
    }
    Check(values > 0 && Near(std::sqrt(noise / values), 0.01, 0.001) && apart < 0.06, "both are cropped and flipped alike, apart by the noise alone: " + std::to_string(std::sqrt(noise / std::max<size_t>(values, 1))) + ", at most " + std::to_string(apart));
    Check(changed > first.size(), "and differently from one epoch to the next");

    // One pin with a random step: its answer is the changed picture itself.
    Model same = On("picture: picture(file); x: numbers(a)");
    const int flipped = steps(same, "picture", "0.1");
    const int loss = same.Loss(T::MSELoss, "Error", same.After(flipped, T::Conv2D, "Hand on", Filters(3, 1)), "", {});
    same.g.Link(flipped, loss, 0, 1);
    const auto alone = Compiled(same);
    Check(!alone.HasErrors() && alone.fields.at(0).role == cyxwiz::FieldRole::Input, "a pin with random steps is its own answer after them" + Errors(alone));
}

// Windows cut from a series: a model learns the window it reads.
void TestWindows() {
    Model m;
    std::vector<std::optional<double>> value;
    for (int i = 0; i < 80; ++i) value.push_back(std::sin(0.4 * i));
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(TableOf({{"value", Reals(value)}}), "own_answer_series");
    m.data = m.g.Add(T::DataInput, "Series", {{"file_category", "timeseries"}, {"dataset_name", "own_answer_series"}, {"data_loaded", "true"}, {"label_column", ""}});
    const int windows = m.After(m.data, T::TimeSeriesWindow, "Window", {{"value_col", "value"}, {"feature_cols", ""}, {"input_width", "6"}, {"label_width", "1"}});
    m.g.loader = m.After(windows, T::DataLoader, "Loader", {{"batch_size", "9"}, {"epochs", "4"}});
    m.Loss(T::MSELoss, "Error", m.After(m.OnPin("Data", T::Dense, "Narrow", Units(2)), T::Dense, "Out", Units(6)), "Data");
    const auto config = Compiled(m);
    Check(!config.HasErrors() && config.target.origin == TargetOrigin::Input && config.output_size == 6 && config.input_shape == std::vector<size_t>{6}, "a window is its own answer" + Errors(config));
}

// --- A label nobody reads --------------------------------------------------

fs::path OnDisk(const fs::path& path, const std::shared_ptr<arrow::Table>& rows) {
    auto out = arrow::io::FileOutputStream::Open(path.string()).ValueOrDie();
    Must(parquet::arrow::WriteTable(*rows, arrow::default_memory_pool(), out, 50));
    Must(out->Close());
    return path;
}
// The part of each row, and how many a part has.
std::pair<std::vector<int>, std::string> PartsOf(const cyxwiz::TrainingBatcherSet& set) {
    std::vector<int> part;
    std::string counts;
    int role = 0;
    for (cyxwiz::IBatcher* batcher : {set.train, set.val, set.test}) {
        size_t rows = 0;
        if (batcher) batcher->Reset();
        for (size_t i = 0; batcher && i < batcher->GetNumBatches(); ++i)
            for (const int64_t row : batcher->GetNextBatch().row_ids) {
                if (part.size() <= static_cast<size_t>(row)) part.resize(static_cast<size_t>(row) + 1, -1);
                part[static_cast<size_t>(row)] = role, ++rows;
            }
        counts += (role++ ? "/" : "") + std::to_string(rows);
    }
    return {part, counts};
}

// Stratified by a label no loss reads, empty here and there or everywhere: a
// file kept on disk gives each row the part it has in memory.
void TestUnreadLabel(const fs::path& work) {
    for (const std::string kind : {"whole", "with gaps", "empty"}) {
        std::vector<std::optional<double>> cells;
        for (int i = 0; i < 120; ++i) cells.push_back(kind == "empty" || (kind == "with gaps" && i % 7 == 3) ? std::nullopt : std::optional<double>(std::sin(0.37 * i)));
        auto rows = Rows(120);
        rows = rows->AddColumn(rows->num_columns(), arrow::field("y", arrow::float64()), Reals(cells)).ValueOrDie();
        const std::string name = "own_answer_unread_" + std::to_string(kind.size());
        cyxwiz::DataRegistry::Instance().RegisterArrowTable(rows, name);
        Model m = Squeezed(kData, "Data", "Data", 2, T::MSELoss, 6, {{"label_column", "y"}, {"dataset_name", name}});
        m.Set("Split", "stratified", "true");
        auto config = Compiled(m);
        std::pair<std::vector<int>, std::string> memory, disk;
        std::string error;
        try {
            memory = PartsOf(cyxwiz::BuildArrowTrainingBatchers(config, cyxwiz::DataRegistry::Instance().GetArrowDataset(name), "y", 9));
            disk = PartsOf(cyxwiz::BuildParquetTrainingBatchers(config, cyxwiz::ParquetBackedDataset::Open(OnDisk(work / (name + ".parquet"), rows).string(), name), "y", 9));
        } catch (const std::exception& e) {
            error = e.what();
        }
        Check(error.empty() && memory.second == "72/24/24" && disk == memory, "a label column of numbers that nobody reads, " + kind + ", divides a file as it does the table in memory: " + memory.second + ", on disk " + disk.second + " " + error);
    }
}

// Steps before the Data Split mark its parts first. With no label there are no
// shares to keep, and one that only stands beside the rows is no number to learn.
void TestStepsBeforeSplit(const fs::path& work) {
    const std::string file = OnDisk(work / "steps.parquet", Rows()).string();
    const auto scaled_first = [&file](Model m, const std::string& columns) {
        const int scaler = m.Add(T::StandardScaler, "Scaler", {{"columns", columns}, {"label_col", ""}});
        for (auto& link : m.g.links)
            if (link.from_node == m.data) link.to_node = scaler, link.to_pin = m.g.Node(scaler).inputs.at(0).id;
        m.g.Link(scaler, m.g.split);
        m.Set("Split", "stratified", "true");
        for (const auto& [key, value] : Params{{"source_type", "file"}, {"file_type", "parquet"}, {"file_path", file}}) m.Set("Rows", key, value);
        return m;
    };
    const auto parts = [](const Model& m, std::string& error) {
        const auto made = cyxwiz::PrepareStepResult(m.g.nodes, m.g.links, cyxwiz::TrainingInputFeeder(m.g.nodes, m.g.links), cyxwiz::DataRegistry::Instance(), {}, {});
        error = made.error;
        std::vector<int> part;
        const auto table = made.ok ? cyxwiz::DataRegistry::Instance().GetArrowDataset(made.dataset) : nullptr;
        if (table)
            for (const int8_t of : cyxwiz::PartitionValues(table->GetArrowTable())) part.push_back(of);
        return part;
    };
    const auto divided = [](const std::vector<int>& part) { return part.size() == 60 && std::count(part.begin(), part.end(), 0) == 36 && std::count(part.begin(), part.end(), 1) == 12; };
    std::string error;
    const auto plain = parts(scaled_first(Squeezed(kData, "Data", "Data"), kSix), error);
    Check(divided(plain), "a Scaler before a stratified Data Split, and no label: the rows are divided " + error);
    Model named = On("seen: numbers(a, b, c); price: numbers(r)");
    named.Loss(T::MSELoss, "Error", named.OnPin("seen", T::Dense, "Out", Units(1)), "price");
    const auto of_pin = parts(scaled_first(named, "a, b, c"), error);
    Check(divided(of_pin), "and so they are where the answer is another pin " + error);

    const Params labelled = {{"label_column", "label"}};
    const auto direct = parts(scaled_first(Squeezed(kData, "Data", "Data", 2, T::MSELoss, 6, labelled), kSix), error);
    Model through = On(kData, labelled);
    const int scale = through.OnPin("Data", T::Normalize, "Scale", {{"statistics", "training"}});
    const int loss = through.Loss(T::MSELoss, "Error", through.After(through.After(scale, T::Dense, "Narrow", Units(2)), T::Dense, "Out", Units(6)), "");
    through.g.Link(scale, loss, 0, 1);
    const auto normalized = parts(scaled_first(through, kSix), error);
    Check(divided(direct) && normalized == direct, "a label of words beside the rows divides them by its words, with a Normalize on the way to Targets too " + error);
}

// A Validation or Test table of its own may name another label, or have none.
void TestTablesOfTheirOwn() {
    auto& registry = cyxwiz::DataRegistry::Instance();
    const auto six = [](int from, int rows, const std::string& more) {
        const auto all = Rows(from + rows)->Slice(from);
        std::vector<std::pair<std::string, Column>> columns;
        for (const char* name : {"a", "b", "c", "d", "e", "f"}) columns.push_back({name, all->GetColumnByName(name)});
        if (!more.empty()) columns.push_back({more, more == "w" ? all->GetColumnByName("label") : all->GetColumnByName("r")});
        return TableOf(columns);
    };
    for (const std::string label : {"", "y", "z", "w"}) registry.RegisterArrowTable(six(0, 60, label), "own_answer_train_" + label), registry.RegisterArrowTable(six(60, 20, label), "own_answer_test_" + label);
    float expected = -1.0f;
    for (const auto& [train, test, answer] : std::vector<std::tuple<std::string, std::string, std::string>>{{"y", "y", "Data"}, {"y", "z", "Data"}, {"y", "", "Data"}, {"", "y", "Data"}, {"y", "w", "Data"}, {"y", "z", "Labels"}}) {
        Model m = Squeezed("", "Data", answer, 2, T::MSELoss, answer == "Data" ? 6 : 1, {{"dataset_name", "own_answer_train_" + train}, {"label_column", train}});
        const int other = m.Add(T::DataInput, "Test rows", {{"dataset_name", "own_answer_test_" + test}, {"label_column", test}, {"file_category", "tabular"}, {"data_loaded", "true"}});
        m.g.Link(other, m.g.split, 0, 2);
        auto config = Compiled(m);
        config.dataset_roles.train.label_column = train;  // as Train sets them
        cyxwiz::NameSuppliedRoleLabels(m.g.nodes, config.dataset_roles);
        cyxwiz::LaunchBlock block;
        const bool let_in = !config.HasErrors() && cyxwiz::ValidateSuppliedRolePreflight(config.dataset_roles, config, block);
        const Run run = Train(config, 2);
        if (expected < 0.0f || answer == "Labels") expected = run.metrics.test_loss;
        Check(let_in && run.error.empty() && run.losses.size() == 2 && run.metrics.test_loss == expected,
              "a loss on " + answer + ", Train with the label '" + train + "', a Test table with '" + test + "': tested on its rows, " + std::to_string(run.metrics.test_loss) + " " + Errors(config) + block.error_message + run.error);
        auto again = Compiled(m);  // as Run Test reads them
        again.dataset_roles.train.label_column = train;
        cyxwiz::NameSuppliedRoleLabels(m.g.nodes, again.dataset_roles);
        cyxwiz::ResolveSuppliedRoleInputs(again.dataset_roles);
        std::string failure;
        const auto metrics = run.error.empty() ? Tested(again, run.model, &run, failure) : cyxwiz::TestingMetrics{};
        Check(failure.empty() && run.error.empty() && metrics.total_samples == 20 && Near(metrics.test_loss, expected), "    and so does Run Test, " + std::to_string(metrics.test_loss) + " " + failure);
        const auto smoke = cyxwiz::SmokeRunExecutor{}.Run(Compiled(m), m.g.nodes, m.g.links, "own_answer", 10);
        Check(smoke.success, "    and a Smoke Run lets it in, " + smoke.summary);
    }
}

// Run Test of a table whose number columns are not those the model learned:
// refused by the first that differs, and never where a pin finds its columns by
// name.
using Names = std::vector<std::pair<std::string, std::string>>;  // a column, and the one of Rows() it holds
std::shared_ptr<arrow::Table> Named(const Names& names, int rows = kRows, int from = 0) {
    const auto all = Rows(from + rows)->Slice(from);
    std::vector<std::pair<std::string, Column>> columns;
    for (const auto& [name, of] : names) columns.push_back({name, all->GetColumnByName(of)});
    return TableOf(columns);
}
void TestOtherColumns(const fs::path& work) {
    auto& registry = cyxwiz::DataRegistry::Instance();
    auto& manager = cyxwiz::TrainingManager::Instance();
    const std::string set = "own_answer_columns", file_set = "own_answer_columns_file", own_test = "own_answer_columns_test";
    const Names learned = {{"a", "a"}, {"b", "b"}, {"c", "c"}, {"d", "d"}, {"e", "e"}, {"f", "f"}, {"y", "r"}, {"kind", "label"}};
    struct Change { std::string what; Names names; std::string says; bool same_width; };
    std::vector<Change> changes = {{"reordered", learned, "feature column 1 is 'b', but the model trained on 'a'", true}, {"renamed", learned, "feature column 3 is 'price', but the model trained on 'c'", true},
                                   {"added at the end", learned, "7 feature columns, but the model trained on 6: column 7 is 'more'", false}, {"added first", learned, "7 feature columns, but the model trained on 6: column 1 is 'more'", false}, {"removed", learned, "5 feature columns, but the model trained on 6: column 6, 'f', is missing", false}};
    std::swap(changes[0].names[0], changes[0].names[1]), changes[1].names[2].first = "price", changes[2].names.push_back({"more", "s"}), changes[3].names.insert(changes[3].names.begin(), {"more", "s"}), changes[4].names.erase(changes[4].names.begin() + 5);

    int files = 0;
    const auto use = [&](const Names& names) {  // a file of its own each time: the one before may still be open
        registry.RegisterArrowTable(Named(names), set), registry.RegisterArrowTable(Named(names, 20, 60), own_test);
        registry.RegisterParquetBacked(file_set, cyxwiz::ParquetBackedDataset::Open(OnDisk(work / ("columns_" + std::to_string(files++) + ".parquet"), Named(names)).string(), file_set));
    };
    struct Graphed { std::string what, label, answer; T loss; int last; };
    for (const Graphed& graph : std::vector<Graphed>{{"its own answer", "", "Data", T::MSELoss, 6}, {"a label of numbers", "y", "Labels", T::MSELoss, 1}, {"a label of classes", "kind", "Labels", T::CrossEntropyLoss, 2}})
        for (const std::string& where : {std::string("in memory"), std::string("on disk"), std::string("a Test table of its own")}) {
            const Params ignored = {{"column_roles", graph.label == "y" ? R"({"kind": "ignore"})" : R"({"y": "ignore"})"}};
            Params input = ignored;
            input["label_column"] = graph.label, input["dataset_name"] = where == "on disk" ? file_set : set;
            Model m = Squeezed("", "Data", graph.answer, 2, graph.loss, graph.last, input);
            if (where == "a Test table of its own") {
                Params rows = {{"dataset_name", own_test}, {"label_column", graph.label}, {"file_category", "tabular"}, {"data_loaded", "true"}};
                m.g.Link(m.Add(T::DataInput, "Test rows", rows), m.g.split, 0, 2);
            }
            const auto compiled = [&] {
                auto config = Compiled(m);
                config.dataset_roles.train.label_column = graph.label;  // as Train and Run Test set them
                cyxwiz::NameSuppliedRoleLabels(m.g.nodes, config.dataset_roles);
                cyxwiz::ResolveSuppliedRoleInputs(config.dataset_roles);
                return config;
            };
            use(learned);
            const auto config = compiled();
            auto identity = cyxwiz::GraphRunIdentity("{}", m.g.nodes, m.g.links, "");
            identity.run_id = "own_answer_columns";
            const fs::path folder = work / ("columns_" + std::to_string(static_cast<int>(graph.loss)) + graph.label + std::to_string(where.size()));
            const Run cut = Train(config, 3, folder, {}, config.HasErrors() ? 0 : 5, identity);
            fs::path checkpoint;  // where it stopped: a Test table of its own leaves Train more batches an epoch
            if (fs::exists(folder))
                for (const auto& entry : fs::directory_iterator(folder))
                    if (entry.is_directory() && fs::exists(entry.path() / "manifest.json")) checkpoint = entry.path();
            const Run whole = Train(config, 3), rest = Train(config, 3, {}, checkpoint, 0, identity);
            const auto loaded = manager.LoadCheckpointForEvaluation(config, registry.GetArrowDataset(set), checkpoint.string());
            const auto kept = manager.GetActiveModelSnapshot();
            const std::string of = graph.what + ", " + where;
            Check(whole.error.empty() && rest.error.empty() && loaded.success && !whole.losses.empty(), "a model of " + of + " trains, goes on and is loaded again " + Errors(config) + cut.error + whole.error + rest.error + loaded.error_message);
            if (!whole.model || !rest.model || !loaded.success) continue;
            const std::optional<cyxwiz::TrainedRun> session = cyxwiz::TrainedRun{whole.executor->GetConfig(), whole.executor->GetLabelPolicy()}, resumed = cyxwiz::TrainedRun{rest.executor->GetConfig(), rest.executor->GetLabelPolicy()},
                                                    opened = cyxwiz::TrainedRunOf(*kept.info);
            Check(opened.has_value(), "    the checkpoint keeps its run");
            std::string failure;
            for (const auto& [model, run] : std::vector<std::pair<std::shared_ptr<cyxwiz::IExecutableModel>, std::optional<cyxwiz::TrainedRun>>>{{whole.model, session}, {rest.model, resumed}, {kept.model, opened}}) {
                const auto metrics = Tested(compiled(), model, run, failure);
                Check(failure.empty() && metrics.is_complete, "    and is tested on the columns it learned " + failure);
            }
            for (const Change& change : changes) {
                if (!change.same_width && graph.answer == "Data") continue;  // Compile asks for another last layer
                use(change.names);
                std::string first, second, third;
                Tested(compiled(), whole.model, session, first), Tested(compiled(), rest.model, resumed, second), Tested(compiled(), kept.model, opened, third);
                Check(Has(first, change.says) && Has(first, where == "on disk" ? file_set : where == "in memory" ? set : own_test) && second == first && third == first, "    and a table with a column " + change.what + " is refused: " + first + (second == first ? "" : " | resumed: " + second) + (third == first ? "" : " | checkpoint: " + third));
                if (!change.same_width) continue;
                if (where != "a Test table of its own") {  // whose change leaves Train's as it was
                    const Run on = Train(compiled(), 3, {}, checkpoint, 0, identity);
                    Check(Has(on.error, change.says) && on.losses.empty(), "    the stopped run does not go on with it: " + on.error);
                    auto fresh = compiled();
                    fresh.initialize_from_checkpoint = checkpoint.string();
                    const Run started = Train(fresh, 1);
                    Check(Has(started.error, change.says) && started.losses.empty(), "    nor does a new run start from its weights: " + started.error);
                }
                auto older = *session;
                std::erase_if(older.config.fitted_steps, [](const auto& step) { return step.kind == cyxwiz::kTableFeatureOrder; });
                const auto metrics = Tested(compiled(), whole.model, std::optional(older), failure);
                Check(failure.empty() && metrics.is_complete, "    but a run that kept no names is tested as before " + failure);
            }
            manager.ClearTrainedModel();
        }

    // By name: a pin with a name that names its columns reads them wherever they
    // stand; one of every number column does not. The Data pin of a list learned
    // its own in the table's order, and Run Test says that the table changed it.
    Names beside = learned;
    beside.insert(beside.end(), {{"s", "s"}, {"t", "t"}});
    Names turned(beside.rbegin(), beside.rend()), wider = beside;
    wider.insert(wider.begin(), {"more", "s"});
    const auto from_set = [&set](Model m) { return m.Set("Rows", "dataset_name", set), m; };
    std::string failure;
    for (const auto& [what, m, refused] : std::vector<std::tuple<std::string, Model, std::string>>{
             {"a pin with a name and its columns", from_set(Beside()), ""},
             {"a pin with a name of every number column", from_set(Squeezed("all: numbers(*); said: text(kind)", "all", "all", 2, T::MSELoss, 9)), "feature column 1 is 't', but the model trained on 'a'"},
             {"the Data pin with its columns", from_set(Squeezed(kData, "Data", "Data")), "the table no longer has the columns of the pin 'Data' in the order the pin lists them"}}) {
        use(beside);
        const Run run = Train(Compiled(m), 3);
        const auto straight = Tested(Compiled(m), run.model, &run, failure);
        Check(run.error.empty() && failure.empty() && straight.is_complete, what + " trains and is tested " + run.error + failure);
        use(turned);
        const auto other = Tested(Compiled(m), run.model, &run, failure);
        Check(refused.empty() ? failure.empty() && Near(other.test_loss, straight.test_loss) : Has(failure, refused), "    and on the same columns turned round " + (refused.empty() ? "gives the same loss " : std::string("is refused: ")) + failure + Errors(Compiled(m)));
        if (!refused.empty()) continue;
        use(wider);
        const auto more = Tested(Compiled(m), run.model, &run, failure);
        Check(failure.empty() && Near(more.test_loss, straight.test_loss), "    and a column it does not name changes nothing " + failure);
    }

    // Many columns are kept and compared at once.
    std::vector<std::string> many;
    for (int i = 0; i < 10000; ++i) many.push_back("measurement_" + std::to_string(i));
    cyxwiz::PreparationManifest kept;
    auto& order = kept.fitted_steps.emplace_back();
    order.kind = cyxwiz::kTableFeatureOrder, order.text["columns"] = many;
    const auto started = std::chrono::steady_clock::now();
    const std::string text = cyxwiz::PreparationManifestJson(kept);
    failure.clear();
    const auto read = cyxwiz::PreparationManifestFromJson(text, failure);
    auto last = many;
    last.back() = "other";
    const auto says = [&](const std::vector<std::string>& names) -> std::string {
        try {
            return cyxwiz::CheckTableFeatureOrder(*cyxwiz::CheckedTableFeatureOrder(read->fitted_steps), names, "It"), "";
        } catch (const std::exception& e) {
            return e.what();
        }
    };
    const bool right = read && says(many).empty() && Has(says(last), "It feature column 10000 is 'other', but the model trained on 'measurement_9999'");
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    Check(right && text.size() < 400000 && ms < 2000.0, "10000 names are kept, read and compared: " + std::to_string(text.size() / 1024) + " KB, " + std::to_string(ms) + " ms " + failure);

    // A name that is not UTF-8 cannot be kept with the model, and its checkpoints are still written.
    Names latin = learned;
    latin[2].first = "caf\xe9";
    use(latin);
    Params input = {{"column_roles", R"({"kind": "ignore"})"}, {"label_column", "y"}, {"dataset_name", set}};
    const Model m = Squeezed("", "Data", "Labels", 2, T::MSELoss, 1, input);
    auto identity = cyxwiz::GraphRunIdentity("{}", m.g.nodes, m.g.links, "");
    identity.run_id = "own_answer_latin";
    const Run run = Train(Compiled(m), 2, work / "latin", {}, 0, identity);
    size_t checkpoints = 0;
    for (const auto& entry : fs::directory_iterator(work / "latin")) checkpoints += fs::exists(entry.path() / "manifest.json");
    Check(run.error.empty() && checkpoints > 0 && cyxwiz::TrainedFeatureNames(run.executor->GetConfig()).empty(), "a name that is not UTF-8 is not kept, and the run is: " + std::to_string(checkpoints) + " checkpoints " + run.error);
}

// --- The other ways to run it ----------------------------------------------

void TestSmokeRun() {
    const auto maps = [](Model& m, int from) { return m.After(m.After(from, T::Conv2D, "Look", Filters(2)), T::Conv2D, "Draw", Filters(3)); };
    const auto row = [](Model& m, int from) { return m.After(m.After(m.After(from, T::Flatten, "Flat"), T::Dense, "Narrow", Units(4)), T::Dense, "Draw", Units(60)); };
    for (const auto& [name, m] : std::vector<std::pair<std::string, Model>>{{"a table", Squeezed(kData, "Data", "Data")}, {"pictures", OfPictures(maps)}, {"pictures as rows", OfPictures(row)}}) {
        const auto result = cyxwiz::SmokeRunExecutor{}.Run(Compiled(m), m.g.nodes, m.g.links, "own_answer", 10);
        Check(result.success && result.average_loss > 0.0f && std::isfinite(result.average_loss), "a Smoke Run of " + name + ": " + result.summary);
    }
    const Model m = OfPictures(maps);
    cyxwiz::SmokeRunOptions data_only;
    data_only.pipeline_only = true;
    const auto result = cyxwiz::SmokeRunExecutor{}.Run(Compiled(m), m.g.nodes, m.g.links, "own_answer", 10, data_only);
    Check(result.success, "and its check of the pictures alone: " + result.summary);
}

// Classes that the run has no use for: said, never dropped in silence.
void TestBalance() {
    Model pictures = OfPictures([](Model& m, int from) { return m.After(from, T::Conv2D, "Draw", Filters(3)); });
    pictures.Set("Loader", "balance_classes", "true");
    const std::string said = Said(Compiled(pictures), IssueLevel::Warning);
    Check(Has(said, "Balance training classes does nothing here: the model learns its own input"), "Balance on pictures that are their own answer says that it does nothing:" + said);
    Model rows = Squeezed(kData, "Data", "Data");
    rows.Set("Loader", "rows_per_class", "2");
    const std::string refused = Errors(Compiled(rows));
    Check(Has(refused, "the model learns its own input: set Rows per class to 0") && !Has(refused, "Label column"), "Rows per class does not ask for a label that would change nothing:" + refused);
}

// What Run Test keeps of the rows.
void TestKeptRows() {
    // Rows with more values than are kept: none is, and the note says it once.
    cyxwiz::TestingMetrics many;
    constexpr size_t most = cyxwiz::TestingMetrics::kMaxRegressionValues;
    many.regression_truth = many.regression_predictions = {1.0f, 2.0f};
    const bool fits = many.CheckRegressionBudget(most - 2, 1, "too many") && many.regression_note.empty() && many.regression_truth.size() == 2;
    const bool beyond = many.CheckRegressionBudget(most - 1, 1, "too many");
    Check(fits && !beyond && many.regression_truth.empty() && many.regression_predictions.empty() && many.regression_note == "too many" && !many.CheckRegressionBudget(1, 1, "again") && many.regression_note == "too many",
          "the values of the tested rows are kept up to a limit, all or none");

    // A small error is read back as it was.
    cyxwiz::TestingMetrics small, read;
    small.regression_mode = small.is_complete = true, small.regression_width = 1, small.total_samples = 2;
    small.test_loss = 2.5e-9f, small.test_mae = 4.1e-5f, small.regression_truth = {0, 0}, small.regression_predictions = {3e-5f, 5.2e-5f}, small.row_errors = {3e-5f, 5.2e-5f}, small.row_ids = {0, 1};
    std::string error;
    const auto table = cyxwiz::PredictionsTableFromMetrics(small);
    Check(table && cyxwiz::MetricsFromPredictionsTable(*table, read, error) && read.test_loss == small.test_loss, "a saved test keeps a loss of 2.5e-9: " + std::to_string(read.test_loss * 1e9) + "e-9 " + error);
}

// The PyTorch script compares the model with its own input.
std::string Loop(const std::string& script) {
    std::string lines;
    std::istringstream all(script);
    for (std::string line; std::getline(all, line);)
        if (Has(line, "batch_idx") || Has(line, "loss = ")) lines += "\n        " + line;
    return lines;
}
void TestExport() {
    std::string error;
    const auto code = [&error](const Model& m) { return cyxwiz::ExportGraphCodeChecked(m.g.nodes, m.g.links, cyxwiz::CodeFramework::PyTorch, error); };
    for (const auto& [graph, batch, compared] : std::vector<std::tuple<Model, std::string, std::string>>{
             {Squeezed(std::string("values: numbers(") + kSix + "); said: text(words)", "values", "values"), "(data,)", "criterion(output, data.view_as(output))"},
             {Beside(), "(values, more)", "criterion(output, values.view_as(output))"},
             {Squeezed("list: number_list(list) shorter=set; said: text(words)", "list", "list", 2, T::MSELoss, 4), "(list,)", "criterion(output, list.view_as(output))"},
             // Each value beside its own: torch's layers hold a picture's channels first.
             {OfPictures([](Model& m, int from) { return m.After(m.After(from, T::Conv2D, "Draw", Filters(3)), T::Flatten, "Flat"); }), "(data,)", "criterion(output, data.flatten(1).view_as(output))"},
             {OfPictures([](Model& m, int from) {
                  const int scaled = m.After(from, T::Normalize, "Scale", {{"statistics", "same"}, {"mean", "0.5"}, {"std", "0.25"}});
                  return m.After(m.After(scaled, T::Reshape, "As it is", {{"shape", "4, 5, 3"}}), T::Conv2D, "Draw", Filters(3));
              }), "(data,)", "criterion(output, data.movedim(1, -1).reshape(data.size(0), *[4, 5, 3]).permute(0, 3, 1, 2).view_as(output))"},
             {OfRows([](Model& m, int from) { return m.After(from, T::Conv2D, "Draw", Filters(3)); }), "(data,)", "criterion(output, data.reshape(data.size(0), *[1, 2, 3]).permute(0, 3, 1, 2).view_as(output))"}}) {
        const std::string script = code(graph);
        Check(Has(script, "for batch_idx, " + batch) && Has(script, compared), "a script compares " + batch + " with what the model makes of it " + error + Loop(script));
    }
    // A script that reads the CSV file itself takes the columns of the pin.
    Model file = Squeezed(kData, "Data", "Data");
    file.Set("Rows", "source_type", "file"), file.Set("Rows", "file_type", "csv");
    const std::string whole = code(file);
    Check(Has(whole, "def load_csv(") && Has(whole, "\"columns\": [\n        \"a\",\n        \"b\",") && Has(whole, "\"f\"\n    ]"), "a script that reads the file takes the columns the pin names, and no other " + error);
    // Wherever the list has the pin that the model reads: Labels first, or a pin
    // nothing is wired to.
    const std::string named = "Data: numbers(a, b)", rest = "Data: numbers(*)", labels = "Labels: category(*label)", idle = "idle: numbers(c)";
    for (const bool own : {true, false})
        for (const auto& list : std::vector<std::vector<std::string>>{{named, labels}, {labels, named}, {idle, labels, named}, {rest, labels, idle}, {labels, rest, idle}, {idle, rest, labels}}) {
            std::string pins;
            for (const std::string& pin : list) pins += (pins.empty() ? "" : "; ") + pin;
            const bool by_name = pins.find(named) != std::string::npos;
            const size_t read = by_name ? 2 : 7;  // of nine numbers, all but c and the label
            Model m = Squeezed(pins, "Data", own ? "Data" : "Labels", 1, T::MSELoss, own ? static_cast<int>(read) : 1, {{"label_column", "r"}});
            m.Set("Rows", "source_type", "file"), m.Set("Rows", "file_type", "csv"), m.Set("Split", "stratified", "false");
            const std::string script = code(m);
            const auto kept_out = [&script](const std::string& column) { return Has(script, "\"" + column + "\",\n            \"pin\""); };
            const bool right = by_name ? Has(script, "\"columns\": [\n        \"a\",\n        \"b\"\n    ]") && !kept_out("c")
                                       : !Has(script, "\"columns\": [") && kept_out("c") && !kept_out("a");
            const auto run = Compiled(m);
            Check(Has(script, "def load_csv(") && right && Has(script, "\"answer\": \"input\"") == own && run.input_shape == std::vector<size_t>{read}, std::string("    and so it does for ") + pins + (own ? ", its own answer " : ", with a label ") + error + Errors(run));
        }
    // A column chosen as a Category is no number of Data's.
    Model chosen = Squeezed("", "Data", "Labels", 2, T::MSELoss, 1, {{"label_column", "r"}, {cyxwiz::kColumnTypesParameter, R"({"c": "category"})"}});
    chosen.Set("Rows", "source_type", "file"), chosen.Set("Rows", "file_type", "csv"), chosen.Set("Split", "stratified", "false");
    const std::string without = code(chosen);
    Check(Has(without, "def load_csv(") && Has(without, "\"c\",\n            \"type\"") && Compiled(chosen).input_shape == std::vector<size_t>{7}, "    nor does it, as the Engine, read a column that was chosen as another type " + error);
}

// The example loop scales the data as the graph's Normalize does, before the
// model and its loss read it, or asks for the numbers.
void TestExportNormalize() {
    using cyxwiz::CodeFramework;
    std::string error;
    const auto code = [&error](const Model& m, CodeFramework framework = CodeFramework::PyTorch, const cyxwiz::GraphPreprocessingConfig* trained = nullptr) {
        cyxwiz::CodeExportOptions options;
        options.trained_preprocessing = trained;
        return cyxwiz::ExportGraphCodeChecked(m.g.nodes, m.g.links, framework, error, options);
    };
    // `pin` through a Normalize to the model; its answer is `answer`, empty: what the Normalize gives.
    const auto scaled = [](Model m, const std::string& pin, const std::string& answer, int last, const Params& settings, T loss = T::MSELoss) {
        const int scale = m.OnPin(pin, T::Normalize, "Scale", settings);
        const int error_of = m.Loss(loss, "Error", m.After(m.After(scale, T::Dense, "Narrow", Units(2)), T::Dense, "Out", Units(last)), answer);
        if (answer.empty()) m.g.Link(scale, error_of, 0, 1);
        return m;
    };
    const Params same = {{"statistics", "same"}, {"mean", "0.5"}, {"std", "0.25"}}, one = {{"statistics", "training"}}, each = {{"statistics", "training"}, {"per", "column"}};
    const Params labelled = {{"label_column", "label"}};
    const auto pictures = [](const Params& settings) { return OfPictures([&settings](Model& m, int from) { return m.After(m.After(m.After(from, T::Normalize, "Scale", settings), T::Conv2D, "Draw", Filters(3)), T::Flatten, "Flat"); }); };
    const std::string by_hand = "data = (data - 0.5) / 0.25  # Normalize 'Scale'\n";
    Model two = scaled(On("values: numbers(a, b, c, d, e, f); more: numbers(s, t)"), "values", "values", 6, same);
    two.Loss(T::MSELoss, "More", two.OnPin("values", T::Dense, "Out of more", Units(2)), "more");
    for (const auto& [what, m, line] : std::vector<std::tuple<std::string, Model, std::string>>{
             {"a table that learns itself", scaled(On(kData), "Data", "Data", 6, same), by_hand},
             {"    its answer through the Normalize too", scaled(On(kData), "Data", "", 6, same), by_hand},
             {"a table with classes", scaled(On("", labelled), "Data", "Labels", 2, same, T::CrossEntropyLoss), by_hand},
             {"a pin with a name", scaled(On("values: numbers(a, b, c); more: numbers(r)"), "values", "more", 1, same), "values = (values - 0.5) / 0.25  # Normalize 'Scale'\n"},
             {"several losses", two, "values = (values - 0.5) / 0.25  # Normalize 'Scale'\n"},
             {"pictures", pictures(same), "data = (data - 0.5) / 0.25  # Normalize 'Scale' on pixels of 0 to 1\n"},
             {"pictures by ImageNet", pictures({{"statistics", "imagenet"}}), "data = (data - torch.tensor([0.485, 0.456, 0.406]).view(-1, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(-1, 1, 1)  # Normalize 'Scale' on pixels of 0 to 1\n"},
             {"the training rows, not measured yet", scaled(On(kData), "Data", "Data", 6, one), "data = (data - mean) / std  # Normalize 'Scale': put its mean and std here; a run measures them on the training rows\n"},
             {"    for each column", scaled(On(kData), "Data", "Data", 6, each), "put its mean and std here, a pair for each column; a run measures"},
             {"    for each channel", pictures({{"statistics", "training"}, {"per", "channel"}}), "put its mean and std here, a pair for each channel; a run measures"}}) {
        const std::string script = code(m);
        const size_t at = script.find(line), unpacked = script.find("for batch_idx"), read = script.find(" = model(", unpacked);
        Check(at != std::string::npos && at > unpacked && at < read, "the script scales " + what + " before the model reads it " + error + Loop(script) + Errors(Compiled(m)));
    }

    // Measured by the model in use: its numbers, and only for this Normalize as it is set now.
    for (const Params& settings : {one, each}) {
        const Model m = scaled(On(kData), "Data", "Data", 6, settings);
        const Run run = Train(Compiled(m), 1);
        const auto& kept = run.executor->GetConfig().preprocessing;
        const std::string script = code(m, CodeFramework::PyTorch, &kept);
        std::string numbers;
        const size_t from = script.find("data = (data - "), to = script.find('\n', from);
        if (from != std::string::npos) numbers = script.substr(from, to - from);
        std::vector<float> read;
        for (size_t i = 15; i < numbers.size() && numbers[i] != '#'; ++i)
            if (std::isdigit(static_cast<unsigned char>(numbers[i])) || (numbers[i] == '-' && i + 1 < numbers.size() && std::isdigit(static_cast<unsigned char>(numbers[i + 1])))) {
                size_t used = 0;
                read.push_back(std::stof(numbers.substr(i), &used));
                i += used;
            }
        std::vector<float> expected = kept.norm_per_column ? kept.norm_channel_mean : std::vector<float>{kept.norm_mean};
        const auto& divisors = kept.norm_channel_std;
        if (kept.norm_per_column) expected.insert(expected.end(), divisors.begin(), divisors.end());
        else expected.push_back(kept.norm_std);
        Check(run.error.empty() && kept.norm_measured && read == expected && Has(numbers, "torch.tensor") == kept.norm_per_column && !Has(numbers, "view") && Has(numbers, "as the trained model measured them"), "the script has the numbers the trained model keeps: " + numbers + run.error);
        const std::string other = code(scaled(On(kData), "Data", "Data", 6, settings == one ? each : one), CodeFramework::PyTorch, &kept);
        Check(Has(other, "put its mean and std here"), "    and not those of a Normalize that is set another way");
        Model moved = m;
        for (auto& node : moved.g.nodes)
            if (node.name == "Scale") node.id += 500;
        for (auto& link : moved.g.links) {
            const int scale = [&m] { for (const auto& node : m.g.nodes) if (node.name == "Scale") return node.id; return -1; }();
            if (link.from_node == scale) link.from_node += 500;
            if (link.to_node == scale) link.to_node += 500;
        }
        Check(Has(code(moved, CodeFramework::PyTorch, &kept), "put its mean and std here"), "    nor those of another Normalize");
        Check(Has(code(scaled(On(kData), "Data", "Data", 6, same), CodeFramework::PyTorch, &kept), by_hand), "    nor in place of numbers set by hand");
    }

    // The other frameworks, and a script that reads the file, scale it once.
    const Model plain = scaled(On(kData), "Data", "Data", 6, same);
    Check(Has(code(plain, CodeFramework::TensorFlow), "# x_train = (x_train - 0.5) / 0.25  # Normalize 'Scale'\n"), "TensorFlow's example scales it too " + error);
    Check(Has(code(plain, CodeFramework::Keras), "# x_train = (x_train - 0.5) / 0.25  # Normalize 'Scale'\n"), "and Keras's " + error);
    Check(Has(code(plain, CodeFramework::PyCyxWiz), "# your_data = (your_data - 0.5) / 0.25  # Normalize 'Scale'\n"), "and PyCyxWiz's " + error);
    Model file = plain;
    file.Set("Rows", "source_type", "file"), file.Set("Rows", "file_type", "csv");
    const std::string reads = code(file);
    Check(Has(reads, "def load_csv(") && !Has(reads, "# Normalize 'Scale'"), "a script that reads the file scales it itself, once " + error);
    Check(!Has(code(Squeezed(std::string("in: numbers(") + kSix + "); said: text(words)", "in", "in")), "Normalize"), "a graph without a Normalize says nothing of one");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_input_as_answer")) return 1;
    const fs::path work = fs::temp_directory_path() / ("cyxwiz_input_as_answer_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    root = work;
    fs::create_directories(work);
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        cyxwiz::SetProjectCacheRoot((work / "project").string());
        for (int i = 0; i < kPictures; ++i) WritePicture(root / PictureName(i), i);
        auto& registry = cyxwiz::DataRegistry::Instance();
        registry.RegisterArrowTable(Rows(), kSet);
        cyxwiz::DataRegistry::ImageDatasetEntry pictures;
        pictures.folder_path = (root / "set").string();
        pictures.num_images = kPictures, pictures.num_classes = 2, pictures.class_names = {"one", "two"};
        registry.RegisterImageDataset(kPictureSet, pictures);
        TestCompiled();
        TestSteps();
        TestCopies();
        TestTable(work);
        TestShares();
        TestPictures();
        TestNoise();
        TestWindows();
        TestUnreadLabel(work);
        TestStepsBeforeSplit(work);
        TestTablesOfTheirOwn();
        TestOtherColumns(work);
        TestSmokeRun();
        TestBalance();
        TestKeptRows();
        TestExport();
        TestExportNormalize();
    } catch (const std::exception& e) {
        Check(false, std::string("stopped by: ") + e.what());
    }
    std::error_code ignored;
    fs::remove_all(work, ignored);
    std::printf(failures == 0 ? "All tests passed\n" : "%d tests failed\n", failures);
    return failures == 0 ? 0 : 1;
}
