// Pictures a table names, in a graph (core/pins_compile.h, run_pins.h,
// training_recipe.h): a Picture pin of the Data Loader with the picture steps
// behind it, beside a text, compiles without reading a file, trains, goes on
// inside an epoch and is tested; each pin has steps of its own; a resume sees a
// picture that changed; a loss that compares pairs asks which picture a row
// has, not what is in it; pictures in two parts of the split are told; and what
// cannot be done is refused at Compile, on the node, with what to do.

#include "data_column_test_util.h"
#include "oracle/training_oracle_test.h"
#include "paired_speech_graph_test_util.h"

#include "../src/core/arrow_dataset.h"
#include "../src/core/batch_preview_source.h"
#include "../src/core/code_export_checked.h"
#include "../src/core/compiled_node_presentation.h"
#include "../src/core/data_registry.h"
#include "../src/core/debug_sample_source.h"
#include "../src/core/graph_run_identity.h"
#include "../src/core/label_policy.h"
#include "../src/core/layer_capture.h"
#include "../src/core/model_builder.h"
#include "../src/core/normalize_from_training.h"
#include "../src/core/path_text.h"
#include "../src/core/pins_batcher.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/run_pins.h"
#include "../src/core/run_resolver.h"
#include "../src/core/spatial_batch_layout.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_pass.h"
#include "../src/core/training_recipe.h"
#include "../src/gui/loaders/data_loader.h"

#include <arrayfire.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>

namespace {

namespace fs = std::filesystem;
using namespace data_columns_test;
using cyxwiz::IssueLevel;
using cyxwiz::test::paired_graph::Graph;
using cyxwiz::test::paired_graph::Params;
using cyxwiz::test::paired_graph::T;

constexpr const char* kSet = "picture_pins_rows";
constexpr int kRows = 48, kPictures = 24;
fs::path root;

// --- The set ---------------------------------------------------------------

// 10 x 10: bright in the channel of its class, more on the left, with a shade of its own.
void WritePicture(const fs::path& path, int kind, int shade) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out << "P6\n10 10\n255\n";
    for (int p = 0; p < 100; ++p)
        for (int k = 0; k < 3; ++k) out.put(static_cast<char>((k == kind ? 200 : 20) - 6 * (p % 10) + (p * shade) % 23 + shade));
}

std::string PictureName(int picture) { return "pictures/p" + std::to_string(10 + picture) + ".ppm"; }

// 48 rows of three classes in turn, two rows a picture; the names are relative
// to the table's file.
std::shared_ptr<arrow::Table> Rows() {
    std::vector<std::optional<std::string>> file, t, label;
    std::vector<std::optional<double>> x;
    const char* const names[] = {"cat", "dog", "owl"};
    for (int i = 0; i < kRows; ++i) {
        const int c = i % 3;
        file.push_back(PictureName(i % kPictures));
        t.push_back(std::string(static_cast<size_t>(2 + i % 4), static_cast<char>('a' + c)));
        x.push_back(0.1 * i);
        label.push_back(names[c]);
    }
    return TableOf({{"file", Texts(file)}, {"t", Texts(t)}, {"x", Reals(x)}, {"label", Texts(label)}});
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
    int Join(const std::vector<int>& from, const std::string& dim = "1") {
        const int join = g.Add(T::Concatenate, "Join", {{"dim", dim}});
        auto& inputs = g.Node(join).inputs;
        while (inputs.size() < from.size()) inputs.push_back({g.next_pin++, gui::PinType::Tensor, "Input " + std::to_string(inputs.size() + 1), true});
        for (size_t i = 0; i < from.size(); ++i) g.Link(from[i], join, 0, i);
        return join;
    }
    int Loss(T type, const std::string& name, int prediction, const std::string& target, const Params& params = {}) {
        const int loss = g.Add(type, name, params);
        g.Link(prediction, loss, 0, 0);
        if (!target.empty()) g.Field(target, loss, 1);
        if (adam < 0) adam = g.Add(T::Adam, "Adam", {{"learning_rate", "0.02"}});
        g.Link(loss, adam);
        return loss;
    }
};

// The table -> Data Split (60 / 20 / 20) -> a Data Loader with these pins.
Model On(const std::string& pins, const Params& split = {}, const Params& data = {}) {
    Model m;
    Params input = {{"dataset_name", kSet}, {"label_column", "label"}, {"file_category", "tabular"}, {"data_loaded", "true"},
                    {"file_path", cyxwiz::PathText(root / "rows.csv")}};
    for (const auto& [key, value] : data) input[key] = value;
    Params parts = {{"train_ratio", "0.6"}, {"val_ratio", "0.2"}, {"test_ratio", "0.2"}, {"shuffle", "true"}, {"seed", "5"},
                    {"stratified", input["label_column"].empty() ? "false" : "true"}};
    for (const auto& [key, value] : split) parts[key] = value;
    m.data = m.g.Add(T::DataInput, "Rows", input);
    m.g.split = m.g.Add(T::DataSplit, "Split", parts);
    m.g.loader = m.g.Add(T::DataLoader, "Loader", {{"batch_size", "8"}, {"epochs", "6"}, {"shuffle", "true"}, {"seed", "11"}, {cyxwiz::kPinsParameter, pins}});
    m.g.Link(m.data, m.g.split);
    m.g.Link(m.g.split, m.g.loader);
    return m;
}

const Params kEmbedding = {{"num_embeddings", "16"}, {"embedding_dim", "6"}};
const Params kResize = {{"width", "8"}, {"height", "8"}, {"mode", "exact"}};
constexpr const char* kPins = "picture: picture(file); text: text(t); Labels: category(*label)";

int Read(Model& m, const std::string& pin = "text") {
    return m.After(m.OnPin(pin, T::Embedding, "Characters", kEmbedding), T::GlobalAvgPool, "Read");
}

// A picture, changed on each Train batch, and its text give the label.
Model PictureWithText(const std::string& pins = kPins, const Params& split = {}) {
    Model m = On(pins, split);
    int at = m.OnPin("picture", T::Resize, "Resize", kResize);
    at = m.After(at, T::RandomCrop, "Crop", {{"width", "6"}, {"height", "6"}});
    at = m.After(at, T::HorizontalFlip, "Flip", {{"probability", "0.5"}});
    at = m.After(m.After(at, T::Flatten, "Flat"), T::Dense, "Seen", {{"units", "6"}});
    m.Loss(T::CrossEntropyLoss, "Kind", m.After(m.Join({at, Read(m)}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    return m;
}

const Params Kernels(const std::string& filters) { return {{"filters", filters}, {"kernel_size", "3"}, {"padding", "same"}}; }

// The same through layers over its height and width, every row read as it is.
Model ConvolvedWithText(const Params& split = {}) {
    Model m = On(kPins, split);
    const int looked = m.After(m.OnPin("picture", T::Resize, "Resize", kResize), T::Conv2D, "Look", Kernels("4"));
    const int pooled = m.After(m.After(looked, T::Tanh, "Bend"), T::AvgPool2D, "Halve", {{"pool_size", "2"}, {"stride", "2"}});
    const int again = m.After(m.After(pooled, T::Conv2D, "Look again", Kernels("5")), T::GlobalAvgPool, "Seen");
    m.Loss(T::CrossEntropyLoss, "Kind", m.After(m.Join({again, Read(m)}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    return m;
}

// Which picture belongs to which text, learned on every row.
Model Pairs(const std::string& pins, const std::string& same) {
    Model m = On(pins, {{"train_ratio", "1"}, {"val_ratio", "0"}, {"test_ratio", "0"}}, {{"label_column", ""}});
    const int seen = m.After(m.After(m.OnPin("picture", T::Resize, "Resize", kResize), T::Flatten, "Flat"), T::Dense, "Seen", {{"units", "4"}});
    const int read = m.After(Read(m), T::Dense, "Said", {{"units", "4"}});
    const int pairs = m.Add(T::PairedEmbeddings, "Pairs");
    m.g.Link(seen, pairs, 0, 0);
    m.g.Link(read, pairs, 0, 1);
    m.Loss(T::MatchingPairsLoss, "Match", pairs, same);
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
// The one error of the graph, on node `on`, holds `words`.
void Refused(const Model& m, const std::string& on, const std::string& words, const std::string& what) {
    const auto config = Compiled(m);
    size_t errors = 0;
    bool said = false;
    for (const auto& issue : config.issues) {
        if (issue.level != IssueLevel::Error) continue;
        ++errors;
        said = said || (issue.node_name == on && Has(issue.message, words));
    }
    Check(errors == 1 && said, what + " is refused:" + (errors ? Errors(config) : " it compiles"));
}

cyxwiz::RunDatasets Data() {
    cyxwiz::RunDatasets data;
    data.arrow = [](const std::string& name) { return cyxwiz::DataRegistry::Instance().GetArrowDataset(name); };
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
Run Train(cyxwiz::TrainingConfiguration config, int epochs, const fs::path& folder = {}, const fs::path& from = {}, int stop_at = 0,
          cyxwiz::RunIdentity identity = {"picture_pins"}) {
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
        for (const auto& [name, tensor] : run.model->GetParameters())
            run.weights[name].assign(tensor.Data<float>(), tensor.Data<float>() + tensor.NumElements());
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

void Learns(const Model& m, const std::string& what) {
    const Run run = Train(Compiled(m), 10);
    const bool learned = run.losses.size() == 10 && run.losses.back() < 0.6f * run.losses.front() && std::isfinite(run.validation.back());
    Check(run.error.empty() && learned, what + " trains:" + Shown(run.losses) + run.error);
    const Run again = Train(Compiled(m), 10);
    Check(run.error.empty() && again.losses == run.losses && again.weights == run.weights && !run.weights.empty(), "    and trains the same again");
}

// Run Test of what `run` trained gives the run's own held-out loss.
cyxwiz::TrainedRun Tests(const cyxwiz::TrainingConfiguration& config, const Run& run, const std::string& what) {
    cyxwiz::TrainedRun trained;
    trained.config = run.executor->GetConfig();
    trained.labels = run.executor->GetLabelPolicy();
    cyxwiz::TestExecutor tester(config, cyxwiz::ResolveRun(config, Data()).make_test);
    tester.SetModel(run.model);
    tester.SetTrainedRun(trained);
    std::string failure;
    try {
        tester.Test(8);
    } catch (const std::exception& e) {
        failure = e.what();
    }
    const auto metrics = tester.GetMetrics();
    Check(failure.empty() && metrics.is_complete && std::abs(metrics.test_loss - run.metrics.test_loss) < 1e-5f,
          what + " finds the run's loss: " + std::to_string(metrics.test_loss) + ", the run " + std::to_string(run.metrics.test_loss) + " " + failure + metrics.status_message);
    return trained;
}

std::shared_ptr<cyxwiz::PinsBatcher> Batches(const cyxwiz::TrainingConfiguration& config) {
    std::shared_ptr<const cyxwiz::LabelPolicy> labels;
    return cyxwiz::MakePinsBatcher(config, cyxwiz::DataRegistry::Instance().GetArrowDataset(config.dataset_name)->GetArrowTable(), "label", 8, labels);
}

void TestCompiled() {
    const auto config = Compiled(PictureWithText());
    Check(!config.HasErrors() && config.fields.size() == 3, "a picture with its text compiles" + Errors(config));
    if (config.fields.size() != 3) return;
    Check(config.fields[0].sample_shape == std::vector<size_t>{6, 6, 3} && !config.fields[0].lengths_padded, "the picture is as its steps leave it");
    const cyxwiz::PictureSteps* steps = config.loader_pins.PicturesOf("picture");
    Check(steps && steps->size.target_width == 8 && steps->changes.ops.size() == 2 && steps->node_ids.size() == 3 && config.image_augmentation.ops.empty(),
          "and the steps are the pin's, not the run's");

    // A table whose pictures are not there: what a picture is, is known without them.
    const auto rows = Rows();
    std::vector<std::optional<std::string>> elsewhere;
    for (int i = 0; i < kRows; ++i) elsewhere.push_back("Z:/nowhere/" + std::to_string(i) + ".png");
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(rows->SetColumn(0, arrow::field("file", arrow::utf8()), Texts(elsewhere)).ValueOrDie(), "picture_pins_far");
    Model m = PictureWithText();
    m.g.Node(m.data).parameters["dataset_name"] = "picture_pins_far";
    const auto lost = Compiled(m);
    Check(!lost.HasErrors() && lost.fields.at(0).sample_shape == std::vector<size_t>{6, 6, 3} && lost.field_rows[0] > 0, "Compile asks the disk for no picture" + Errors(lost));
    const Run run = Train(lost, 1);
    Check(Has(run.error, "cannot be read") && Has(run.error, "nowhere"), "a run does, and names the first that is not there: " + run.error);

    // The table's own file is not known, and its pictures' names are short.
    Model placeless = PictureWithText();
    placeless.g.Node(placeless.data).parameters.erase("file_path");
    Refused(placeless, "Loader", "Write whole paths", "a picture whose folder nobody knows");

    // The data is not loaded yet.
    Model later = PictureWithText();
    later.g.Node(later.data).parameters["dataset_name"] = "not_loaded";
    Check(Compiled(later).fields.at(0).sample_shape == std::vector<size_t>{6, 6, 3}, "nor the data");
}

// class_weight=balanced is of the Train rows that are read: a class that lost
// half its pictures weighs more.
void TestBalancedWeights() {
    const auto without = [](const std::string& set, const std::function<bool(int row)>& lost) {
        const auto rows = Rows();
        std::vector<std::optional<std::string>> files;
        for (int i = 0; i < kRows; ++i) files.push_back(lost(i) ? "pictures/lost" + std::to_string(i) + ".ppm" : PictureName(i % kPictures));
        cyxwiz::DataRegistry::Instance().RegisterArrowTable(rows->SetColumn(0, arrow::field("file", arrow::utf8()), Texts(files)).ValueOrDie(), set);
        Model m = PictureWithText();
        m.g.Node(m.data).parameters["dataset_name"] = set;
        for (auto& node : m.g.nodes)
            if (node.name == "Kind") node.parameters["class_weight"] = "balanced";
        return Compiled(m);
    };
    const auto config = without("picture_pins_half", [](int row) { return row % 6 == 0; });  // every second cat
    const auto batches = Batches(config);
    batches->PrepareFittedSteps({}, true);
    std::vector<uint64_t> left(3, 0);
    for (const size_t row : batches->Part(cyxwiz::BatcherPhase::Train)) ++left[row % 3];
    const Run run = Train(config, 1);
    const auto labels = run.executor ? run.executor->GetLabelPolicy() : nullptr;
    Check(run.error.empty() && labels && labels->train_counts == left && left[0] < left[1],
          "the classes are counted of the rows whose picture is there: " + std::to_string(left[0]) + " cats, " + std::to_string(left[1]) + " dogs" + run.error);
    bool weighs = labels && labels->class_weights.size() == 3;
    for (size_t c = 0; weighs && c < 3; ++c)
        weighs = std::abs(labels->class_weights[c] - static_cast<float>(left[0] + left[1] + left[2]) / (3.0f * static_cast<float>(left[c]))) < 1e-6f;
    Check(weighs, "and balanced weighs them so");

    const Run none = Train(without("picture_pins_no_cat", [](int row) { return row % 3 == 0; }), 1);
    Check(Has(none.error, "no rows of class 'cat'") && Has(none.error, "is not there"), "a class whose pictures are all lost stops the run, which says why: " + none.error);
}

void TestStepsOfAPin() {
    // Two pins read one column, each with steps of its own; those with the same
    // steps are changed alike.
    Model m = On("small: picture(file); large: picture(file); twin: picture(file); Labels: category(*label)");
    const int small = m.OnPin("small", T::Resize, "Small", {{"width", "4"}, {"height", "4"}, {"mode", "exact"}});
    const auto large = [&](const std::string& pin) {
        return m.After(m.OnPin(pin, T::Resize, "Resize " + pin, kResize), T::HorizontalFlip, "Flip " + pin, {{"probability", "0.5"}});
    };
    const int first = m.After(small, T::Flatten, "Flat"), second = m.After(large("large"), T::Flatten, "Flat large"), third = m.After(large("twin"), T::Flatten, "Flat twin");
    m.Loss(T::CrossEntropyLoss, "Kind", m.After(m.Join({first, second, third}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    const auto config = Compiled(m);
    Check(!config.HasErrors() && config.fields.at(0).sample_shape == std::vector<size_t>{4, 4, 3} && config.fields.at(1).sample_shape == std::vector<size_t>{8, 8, 3},
          "each pin of pictures has a size of its own" + Errors(config));
    if (config.HasErrors()) return;
    const auto pins = Batches(config);
    pins->BeginEpoch(3);
    bool alike = true;
    for (size_t b = 0; b < pins->GetNumBatches(); ++b) {
        const auto batch = pins->GetNextBatch();
        const cyxwiz::Tensor &one = batch.fields.at(1).values, &other = batch.fields.at(2).values;
        alike = alike && one.NumElements() == other.NumElements() && std::equal(one.Data<float>(), one.Data<float>() + one.NumElements(), other.Data<float>());
    }
    Check(alike, "two pins with the same steps give the same picture of a row, flipped or not");

    // What is told of a graph knows a pin's steps: what they do, and that they draw.
    for (auto& node : m.g.nodes)
        if (node.name == "Flip twin") node.type = T::ImageSmooth, node.parameters.clear();
    m.g.Node(m.g.loader).parameters["views_per_row"] = "2";
    const auto told = Compiled(m);
    Check(!told.HasErrors(), "two views of a row need a random step, and a pin's flip is one" + Errors(told));
    for (const auto& node : m.g.nodes) {
        if (node.name != "Flip twin") continue;
        cyxwiz::CompiledNodeInputs inputs;
        inputs.state = cyxwiz::LiveCompileState::Compiled;
        inputs.config = &told;
        const auto card = cyxwiz::BuildCompiledNodeCard(m.g.nodes, m.g.links, node.id, inputs);
        Check(Has(card.role, "Done once") && card.input_sample == "[8, 8, 3]" && card.output_sample == "[8, 8, 3]", "an OpenCV step of a pin says what it takes and gives: " + card.input_sample);
    }
    for (auto& node : m.g.nodes)
        if (node.name == "Flip large") node.type = T::Grayscale, node.parameters.clear();
    Refused(m, "Loader", "changes a row at random", "two views of a row whose steps are all fixed");
}

void TestTrains() {
    Learns(PictureWithText(), "a picture with its text");

    // Scaled as a set of pictures is.
    Model m = On(kPins);
    const int scale = m.After(m.OnPin("picture", T::Resize, "Resize", kResize), T::Normalize, "Scale", {{"statistics", "imagenet"}});
    const int seen = m.After(m.After(scale, T::Flatten, "Flat"), T::Dense, "Seen", {{"units", "6"}});
    m.Loss(T::CrossEntropyLoss, "Kind", m.After(m.Join({seen, Read(m)}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    const auto config = Compiled(m);
    Check(!config.HasErrors() && config.preprocessing.norm_part == "picture" && config.preprocessing.norm_channel_mean.size() == 3, "Normalize scales a pin of pictures by channel" + Errors(config));
    if (config.HasErrors()) return;
    auto plain = config;
    plain.preprocessing.has_normalization = false;
    const auto scaled = Batches(config), as_read = Batches(plain);
    scaled->BeginEpoch(1), as_read->BeginEpoch(1);
    const auto one = scaled->GetNextBatch(), other = as_read->GetNextBatch();
    const float *to = one.fields.at(0).values.Data<float>(), *from = other.fields.at(0).values.Data<float>();
    const float mean[] = {0.485f, 0.456f, 0.406f}, deviation[] = {0.229f, 0.224f, 0.225f};
    bool right = true;
    for (size_t i = 0; i < one.fields.at(0).values.NumElements(); ++i) right = right && std::abs(to[i] - (from[i] - mean[i % 3]) / deviation[i % 3]) < 1e-4f;
    Check(right, "with the numbers the node names");
}

std::vector<float> Values(const cyxwiz::Tensor& t) { return {t.ReadData<float>(), t.ReadData<float>() + t.NumElements()}; }

// Measured on the Train rows alone: each once, however often the order repeats
// it, none whose picture is lost, and no random step counted.
void TestNormalizeMeasured() {
    std::vector<std::optional<std::string>> files;
    for (int i = 0; i < kRows; ++i) files.push_back(i % 9 == 4 ? "lost" + std::to_string(i) + ".ppm" : PictureName(i % kPictures));
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(Rows()->SetColumn(0, arrow::field("file", arrow::utf8()), Texts(files)).ValueOrDie(), "picture_pins_some_lost");
    for (const std::string per : {"one", "channel"})
        for (const bool flipped : {false, true}) {
            Model m = On(kPins, {}, {{"dataset_name", "picture_pins_some_lost"}});
            m.g.Node(m.g.loader).parameters["balance_classes"] = "true";
            m.g.Node(m.g.loader).parameters["balance_mode"] = "oversample";
            int at = m.OnPin("picture", T::Resize, "Resize", kResize);
            if (flipped) at = m.After(at, T::HorizontalFlip, "Flip");
            at = m.After(at, T::Normalize, "Scale", {{"statistics", "training"}, {"per", per}});
            at = m.After(m.After(at, T::Flatten, "Flat"), T::Dense, "Seen", {{"units", "6"}});
            m.Loss(T::CrossEntropyLoss, "Kind", m.After(m.Join({at, Read(m)}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
            auto config = Compiled(m);
            const Run run = Train(config, 2);
            const std::string what = "Normalize, per " + per + (flipped ? ", behind a random flip" : "");
            if (!run.error.empty()) {
                Check(false, what + " trains: " + run.error);
                continue;
            }
            auto plain = config;
            plain.preprocessing.has_normalization = false;
            plain.loader_pins.pictures["picture"].changes.ops.clear();
            const auto pins = Batches(plain);
            pins->PrepareFittedSteps({}, true);
            const auto values = Values(pins->GetSourceSamples(pins->Part(cyxwiz::BatcherPhase::Train))->fields.at(0).values);
            const size_t several = per == "one" ? 1 : 3;
            std::vector<double> mean(several, 0.0);
            for (size_t i = 0; i < values.size(); ++i) mean[i % several] += static_cast<double>(values[i]) * static_cast<double>(several) / static_cast<double>(values.size());
            const auto& measured = run.executor->GetConfig().preprocessing;
            const std::vector<float> kept = several == 1 ? std::vector<float>{measured.norm_mean} : measured.norm_channel_mean;
            bool right = kept.size() == several && measured.norm_measured_samples == pins->Part(cyxwiz::BatcherPhase::Train).size();
            for (size_t k = 0; right && k < several; ++k) right = std::abs(kept[k] - mean[k]) < 2e-5;
            Check(right, what + " has the mean of the " + std::to_string(measured.norm_measured_samples) + " Train rows that can be read");
            const std::string refused = cyxwiz::TakeTrainedNormalization(measured, config.preprocessing);
            Check(refused.empty(), what + " is kept with the model " + refused);
            (void)Tests(config, run, "    and Run Test with it");
        }
}

// A model on one batch of its graph's pins.
struct OnBatch {
    cyxwiz::TrainingConfiguration config;
    std::unique_ptr<cyxwiz::IExecutableModel> model;
    std::vector<cyxwiz::BuiltModuleProvenance> modules;
    cyxwiz::Batch batch;
    cyxwiz::TrainingStepInput step;
    cyxwiz::Tensor storage;
    std::string error;

    explicit OnBatch(const Model& m) : config(Compiled(m)) {
        error = Errors(config);
        if (!error.empty()) return;
        // The same weights whatever ran before.
        af::setSeed(3);
        auto built = cyxwiz::BuildExecutableFromConfig(config);
        error = built.error_message;
        if (!built.ok()) return;
        model = std::move(built.model), modules = std::move(built.module_provenance);
        const auto pins = Batches(config);
        pins->BeginEpoch(1);
        batch = pins->GetNextBatch();
        step = cyxwiz::TrainingPassBatches::SampleStep(batch, config, storage);
    }
    cyxwiz::Tensor Forward() { return cyxwiz::ForwardStep(*model, config, step); }
};

// Every kind of weight's gradient against the change the weight makes.
void Differentiates(const Model& m, const std::string& what) {
    OnBatch on(m);
    if (!on.model) return Check(false, what + " builds:" + on.error);
    const std::vector<size_t> shape = on.Forward().Shape();
    const size_t outputs = std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<>());
    std::vector<float> pull(outputs);
    for (size_t i = 0; i < outputs; ++i) pull[i] = 0.4f * static_cast<float>(i % 5) - 0.7f;
    on.model->Backward(cyxwiz::Tensor(shape, pull.data()));
    const auto gradients = on.model->GetGradients();
    const auto score = [&] {
        const auto out = Values(on.Forward());
        double sum = 0.0;
        for (size_t i = 0; i < out.size(); ++i) sum += static_cast<double>(out[i]) * pull[i];
        return sum;
    };
    std::string wrong;
    size_t checked = 0;
    for (const auto& [name, tensor] : on.model->GetParameters()) {
        const auto found = gradients.find(name);
        if (found == gradients.end()) {
            wrong += " " + name + " has none";
            continue;
        }
        const auto made = Values(found->second), start = Values(tensor);
        for (size_t i = 0; i < start.size(); i += 1 + start.size() / 6) {
            const auto with = [&](float change) {
                auto moved = start;
                moved[i] += change;
                on.model->SetParameters({{name, cyxwiz::Tensor(tensor.Shape(), moved.data())}});
                return score();
            };
            double measured = 0.0;
            const auto as_measured = [&](float from, float to) {
                measured = (with(to) - with(from)) / (to - from);
                return std::abs(measured - made[i]) <= 0.02 * (1.0 + std::abs(measured));
            };
            // Another pixel can become a max pool's largest within the step: the gradient is then the slope of one side.
            if (!as_measured(-0.02f, 0.02f) && !as_measured(-0.004f, 0.0f) && !as_measured(0.0f, 0.004f))
                wrong += " " + name + "[" + std::to_string(i) + "] " + std::to_string(made[i]) + " measured " + std::to_string(measured);
            ++checked;
        }
        on.model->SetParameters({{name, tensor}});
    }
    Check(wrong.empty() && checked > 8, what + ": " + std::to_string(checked) + " weights' gradients are as measured" + wrong);
}

void TestOverHeightAndWidth() {
    Learns(ConvolvedWithText(), "a picture through convolutions beside its text");
    Differentiates(ConvolvedWithText(), "a picture through convolutions beside its text");

    // One pin of pictures alone is the picture a model of one input reads.
    const auto stack = [](Model& m, int from) {
        const int looked = m.After(m.After(from, T::Conv2D, "Look", Kernels("4")), T::ReLU, "Bend");
        return m.After(m.After(looked, T::Flatten, "Flat"), T::Dense, "Scores", {{"units", "3"}});
    };
    Model alone = On("picture: picture(file); Labels: category(*label)");
    alone.Loss(T::CrossEntropyLoss, "Kind", stack(alone, alone.OnPin("picture", T::Resize, "Resize", kResize)), "Labels");
    OnBatch pin(alone);
    Check(pin.model != nullptr, "a pin of pictures alone through a convolution builds" + pin.error);
    Model plain;
    const int pixels = plain.Add(T::DataInput, "Pixels", {{"dataset_name", "picture_pins_pixels"}, {"shape", "[8, 8, 3]"}});
    gui::MLNode& data = plain.g.Node(pixels);
    data.outputs = {gui::NodePin{plain.g.next_pin, gui::PinType::Tensor, "Data", false}, gui::NodePin{plain.g.next_pin + 1, gui::PinType::Labels, "Labels", false}};
    plain.g.next_pin += 2;
    const int scores = stack(plain, pixels);
    const int loss = plain.Add(T::CrossEntropyLoss, "Kind");
    plain.g.Link(scores, loss, 0, 0);
    plain.g.Link(pixels, loss, 1, 1);
    plain.g.Link(loss, plain.Add(T::Adam, "Adam"));
    const auto one = Compiled(plain);
    auto built = cyxwiz::BuildExecutableFromConfig(one);
    Check(built.ok(), "the same with one input builds" + Errors(one) + built.error_message);
    if (pin.model && built.ok()) {
        built.model->SetParameters(pin.model->GetParameters());
        const auto as_pin = pin.Forward();
        const auto as_input = built.model->Forward(cyxwiz::SpatialBatchFromRows(pin.batch.fields.at(0).values, {8, 8, 3}));
        Check(Values(as_pin) == Values(as_input), "and gives the same scores, bit for bit");
        const std::vector<float> ones(as_pin.NumElements(), 1.0f);
        pin.model->Backward(cyxwiz::Tensor(as_pin.Shape(), ones.data()));
        built.model->Backward(cyxwiz::Tensor(as_pin.Shape(), ones.data()));
        const auto by_pin = pin.model->GetGradients(), by_input = built.model->GetGradients();
        bool same = by_pin.size() == by_input.size() && by_pin.size() == 4;
        for (const auto& [name, tensor] : by_input) same = same && by_pin.count(name) && Values(by_pin.at(name)) == Values(tensor);
        Check(same, "and the same gradients");
    }

    // A pin read by several: a convolution, a merge of its channels with the
    // pictures themselves, and a row of it.
    Model several = On("picture: picture(file); text: text(t); other: picture(file); Labels: category(*label)");
    const int resized = several.OnPin("picture", T::Resize, "Resize", kResize);
    const int beside = several.Join({several.After(resized, T::Conv2D, "Look", Kernels("2")), resized}, "3");
    const int parts = several.Add(T::Split, "Parts", {{"split_size", "2"}, {"dim", "-1"}});
    several.g.Link(beside, parts);
    const int first = several.Add(T::Conv2D, "First part", Kernels("3")), second = several.Add(T::Conv2D, "Second part", Kernels("3"));
    several.g.Link(parts, first, 0);
    several.g.Link(parts, second, 1);
    const int sum = several.Add(T::Add, "Sum");
    several.g.Link(first, sum, 0, 0);
    several.g.Link(second, sum, 0, 1);
    const int seen = several.After(sum, T::GlobalMaxPool, "Seen");
    const int row = several.After(several.After(resized, T::Flatten, "Flat"), T::Dense, "Row", {{"units", "4"}});
    const int small = several.After(several.OnPin("other", T::Resize, "Small", {{"width", "4"}, {"height", "4"}, {"mode", "exact"}}), T::Flatten, "Flat small");
    several.Loss(T::CrossEntropyLoss, "Kind", several.After(several.Join({seen, row, small, Read(several)}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    Differentiates(several, "a pin read by a convolution, a merge and a Flatten, beside one no layer slides over");

    // What the debugger keeps of a step: pictures as [height, width, channels,
    // rows], in and out of a layer over them; a part no layer slides over too.
    OnBatch kept(several);
    if (kept.model) {
        cyxwiz::LayerCaptureOptions options;
        options.images_batch_first = true;
        cyxwiz::LayerCapture capture(options, kept.modules);
        (void)capture.ObserveForward(*kept.model, [&] { return kept.Forward(); });
        std::string shapes;
        for (const auto& layer : capture.Layers())
            for (const auto& tensor : layer.tensors)
                if (layer.node_name == "Look" || layer.node_name == "Join" || layer.node_name == "Flat small") {
                    shapes += " " + layer.node_name + "." + tensor.name;
                    for (const size_t n : tensor.tensor.Shape()) shapes += "," + std::to_string(n);
                }
        for (const char* shape : {"Look.input,8,8,3,8", "Look.output,8,8,2,8", "Join.input 2,8,8,3,8", "Join.output,8,8,5,8", "Flat small.input,4,4,3,8"})
            Check(Has(shapes, shape), std::string("the debugger keeps ") + shape + ":" + shapes);
    }

    // What cannot run on pictures, and a layer over height and width with none.
    Model early = On(kPins);
    const int dense = early.After(early.After(early.OnPin("picture", T::Resize, "Resize", kResize), T::Conv2D, "Look", Kernels("4")), T::Dense, "Early", {{"units", "4"}});
    early.Loss(T::CrossEntropyLoss, "Kind", early.After(early.Join({early.After(dense, T::GlobalAvgPool, "Seen"), Read(early)}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    Check(Has(Errors(Compiled(early)), "[Early] "), "a Dense on pictures says what it needs:" + Errors(Compiled(early)));
    Model rows = On(kPins);
    const int slid = rows.After(rows.After(rows.After(rows.OnPin("picture", T::Resize, "Resize", kResize), T::Flatten, "Flat"), T::Conv2D, "Look", Kernels("4")), T::Flatten, "Flat again");
    rows.Loss(T::CrossEntropyLoss, "Kind", rows.After(rows.Join({slid, Read(rows)}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    Check(Has(Errors(Compiled(rows)), "[Look] "), "a convolution on a row of numbers too:" + Errors(Compiled(rows)));

    // A model that ends on a picture, against the picture of another pin.
    const auto draws = [](const std::string& filters, bool flat, bool flipped) {
        Model m = On("picture: picture(file); other: picture(file)");
        const auto pin = [&](const std::string& name) {
            const int resize = m.OnPin(name, T::Resize, "Resize " + name, kResize);
            return flipped ? m.After(resize, T::HorizontalFlip, "Flip " + name, {{"probability", "0.5"}}) : resize;
        };
        const int from = pin("picture"), toward = pin("other");
        int drawn = m.After(from, T::Conv2D, "Draw", Kernels(filters));
        if (flat) drawn = m.After(drawn, T::Flatten, "Flat");
        const int error = m.Loss(T::MSELoss, "Error", drawn, "");
        m.g.Link(toward, error, 0, 1);
        return m;
    };
    OnBatch answer(draws("3", false, true));
    if (!answer.model) return Check(false, "a model that ends on a picture builds:" + answer.error);
    // The layer that hands the picture on: then the loss is nothing only when
    // the answer lies as the picture does, changed alike.
    for (const auto& [name, tensor] : answer.model->GetParameters()) {
        std::vector<float> values(tensor.NumElements(), 0.0f);
        if (tensor.Shape().size() == 4)
            for (int c = 0; c < 3; ++c) values[((1 * 3 + 1) * 3 + c) * 3 + c] = 1.0f;  // [3, 3, in, out], the middle
        answer.model->SetParameters({{name, cyxwiz::Tensor(tensor.Shape(), values.data())}});
    }
    const cyxwiz::Tensor drawn = answer.Forward();
    Check(drawn.Shape() == std::vector<size_t>{8, 8, 8, 3}, "it gives the loss rows of pictures, as the batch holds the answer");
    Check(Values(drawn) == Values(*answer.step.targets), "and each pixel meets its own, flipped alike");
    const auto ends = Compiled(draws("3", false, true));
    const Run picture = Train(ends, 10);
    Check(picture.error.empty() && picture.losses.back() < 0.5f * picture.losses.front(), "such a model trains:" + Shown(picture.losses) + picture.error);
    if (picture.error.empty()) (void)Tests(ends, picture, "Run Test of it");
    Differentiates(draws("3", false, false), "a model that ends on a picture");
    Refused(draws("4", false, false), "Draw", "Conv2D with 3 filters", "pictures of other channels than the answer's");
    Check(!Compiled(draws("3", true, false)).HasErrors(), "a row of as many numbers is compared with a picture too" + Errors(Compiled(draws("3", true, false))));
}

void TestResume() {
    const auto identity = [](const Model& m) {
        auto of = cyxwiz::GraphRunIdentity("{}", m.g.nodes, m.g.links, "");
        of.run_id = "picture_pins";
        return of;
    };
    const auto config = Compiled(PictureWithText());  // 4 batches an epoch
    const auto own = identity(PictureWithText());
    const Run whole = Train(config, 4);
    const fs::path folder = root / "resume";
    const Run cut = Train(config, 4, folder, {}, 6, own);
    const fs::path checkpoint = folder / cyxwiz::TrainingResumeCheckpointName(2, 2);
    Check(cut.batches == 6 && fs::exists(checkpoint / "manifest.json"), "a run stops inside its second epoch" + cut.error);
    const Run rest = Train(config, 4, {}, checkpoint, 0, own);
    Check(rest.error.empty() && rest.batches == 10 && !rest.weights.empty() && rest.weights == whole.weights,
          "and goes on to the weights of the run that never stopped, random crops and flips and all, bit for bit" + rest.error);

    const fs::path picture = root / PictureName(4);
    const auto written = fs::last_write_time(picture);
    fs::last_write_time(picture, written + std::chrono::seconds(5));
    const Run changed = Train(config, 4, {}, checkpoint, 0, own);
    Check(!changed.error.empty(), "it does not go on when a picture changed: " + changed.error);
    fs::last_write_time(picture, written);
    Check(Train(config, 4, {}, checkpoint, 0, own).error.empty(), "and does when it is the file it was");
}

void TestRunTest() {
    const auto config = Compiled(PictureWithText());
    const Run run = Train(config, 8);
    if (!run.error.empty()) return Check(false, "the model to test trains" + run.error);
    const cyxwiz::TrainedRun trained = Tests(config, run, "Run Test");

    Model other = PictureWithText();
    for (auto& node : other.g.nodes)
        if (node.name == "Flip") node.parameters["probability"] = "0.25";
    Check(cyxwiz::TrainedGraphChange(config, config).empty() && Has(cyxwiz::TrainedGraphChange(config, Compiled(other)), "'picture'"),
          "another picture step is a change of what the model learned: " + cyxwiz::TrainedGraphChange(config, Compiled(other)));

    auto& registry = cyxwiz::DataRegistry::Instance();
    const auto read = [&](const std::string& table, size_t& rows) {
        std::string stopped;
        try {
            auto now = config;
            const auto role = cyxwiz::ArrowTestRole(registry.GetArrowDataset(table), "label", cyxwiz::TestDatasetScope::EntireProvidedDataset)(now, 9, &trained, {});
            while (role.rows && !role.rows->IsEpochComplete()) rows += role.rows->GetNextBatch().size;
        } catch (const std::exception& e) {
            stopped = e.what();
        }
        return stopped;
    };
    const auto whole = [&](const std::string& table, size_t expected, const std::string& what) {
        size_t rows = 0;
        const std::string stopped = read(table, rows);
        Check(stopped.empty() && rows == expected, what + " is tested whole: " + std::to_string(rows) + " " + stopped);
    };
    std::vector<std::optional<std::string>> files;
    for (int i = 0; i < kRows; ++i) files.push_back(cyxwiz::PathText(root / PictureName(i % kPictures)));
    registry.RegisterArrowTable(Rows()->SetColumn(0, arrow::field("file", arrow::utf8()), Texts(files)).ValueOrDie(), "picture_pins_more");
    whole("picture_pins_more", kRows, "another table");

    // Made of no file, with short names: the trained table's folder has pictures
    // of those names, and they are not this table's.
    registry.RegisterArrowTable(Rows(), "picture_pins_no_file");
    size_t taken = 0;
    const std::string placeless = read("picture_pins_no_file", taken);
    Check(taken == 0 && Has(placeless, "Write whole paths"), "a table without a file of its own is not tested on the trained table's pictures: " + placeless);

    // One with a file of its own: its pictures are beside that file, and nowhere else.
    const fs::path tables = root / "tables";
    const char* const names[] = {"cat", "dog", "owl"};
    std::string cells = "file,t,x,label\n";
    for (int i = 0; i < 9; ++i) {
        const std::string file = "own/" + std::to_string(i) + ".ppm";
        WritePicture(tables / file, i % 3, i);
        cells += file + "," + std::string(2, static_cast<char>('a' + i % 3)) + "," + std::to_string(i) + "," + names[i % 3] + "\n";
    }
    std::ofstream(tables / "more.csv") << cells;
    registry.LoadTabularCSV((tables / "more.csv").string(), "picture_pins_own_file");
    whole("picture_pins_own_file", 9, "a table with its pictures beside it");
}

// What looks at the rows without training: See a batch and Local Debug.
void TestLookedAt() {
    const Model m = PictureWithText();
    const auto config = Compiled(m);
    const auto source = cyxwiz::MakeBatchPreviewSource({config, m.g.nodes, m.g.links, config.loader_pins.pins, {}, {}});
    std::string why;
    cyxwiz::batch_view::PreviewBatch batch;
    const auto never = [] { return false; };
    if (!source->Open(never, why) || !source->Read(0, true, batch, never, why)) return Check(false, "a batch is shown: " + why);
    const auto& part = batch.parts.at(0);
    bool its_own = part.cells.size() == batch.row_ids.size();
    for (size_t r = 0; its_own && r < part.cells.size(); ++r) {
        const std::string name = PictureName(static_cast<int>(batch.row_ids[r]) % kPictures);
        its_own = part.cells[r].text == name && fs::equivalent(part.cells[r].file, root / name);
    }
    Check(its_own && part.preview == cyxwiz::TypeOfData::Preview::Picture && part.shape == "Float32 [8, 6, 6, 3]",
          "See a batch shows each row's picture, by the name the table has: " + part.shape);

    auto sampled = config;
    cyxwiz::DebugSampleRequest request;
    request.index = 4;
    request.nodes = &m.g.nodes;
    request.links = &m.g.links;
    const auto sample = cyxwiz::MakeDebugSample(sampled, request);
    const auto* picture = sample.ok() && sample.named_sample ? sample.named_sample->FindField("picture") : nullptr;
    Check(picture && picture->values.Shape() == std::vector<size_t>{1, 6, 6, 3}, "Local Debug runs the picked row's picture: " + sample.description + sample.unavailable);
}

// The PyTorch script: the pictures are an argument, channels first as torch's
// layers have them, for a pool right on the pin and a join of channels too.
void TestScript() {
    const auto script = [](const Model& m) {
        std::string error;
        const std::string code = cyxwiz::ExportGraphCodeChecked(m.g.nodes, m.g.links, cyxwiz::CodeFramework::PyTorch, error);
        Check(error.empty(), "the script is written " + error);
        return code;
    };
    const std::string convolved = script(ConvolvedWithText());
    Check(Has(convolved, "def forward(self, picture, text") && Has(convolved, "# picture: [batch, channels, height, width]") && Has(convolved, "x = picture"),
          "its forward takes the pictures, channels first, and the texts");
    Model mean = On(kPins);
    const int resized = mean.OnPin("picture", T::Resize, "Resize", kResize);
    const int joined = mean.Join({mean.After(resized, T::Conv2D, "Look", Kernels("2")), resized}, "3");
    const int pooled = mean.After(resized, T::GlobalAvgPool, "Colour");
    mean.Loss(T::CrossEntropyLoss, "Kind", mean.After(mean.Join({mean.After(joined, T::GlobalMaxPool, "Seen"), pooled, Read(mean)}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    const std::string pools = script(mean);
    const size_t at = pools.find("x = picture\n        v");
    const std::string pin = at == std::string::npos ? "?" : pools.substr(at + 20, pools.find(' ', at + 20) - at - 20);
    Check(Has(pools, ", " + pin + "], dim=1)"), "pictures join a layer's maps by channel: " + pin);
    Check(Has(pools, "nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())"), "a pool right on the pin is one over height and width");

    // A Reshape cuts the numbers as the Engine holds them, channels last.
    Model steps = On(kPins);
    const int seen = steps.OnPin("picture", T::Resize, "Resize", kResize);
    const int walk = steps.After(steps.After(seen, T::Reshape, "Wide", {{"shape", "4,16,3"}}), T::Reshape, "Pixel by pixel", {{"shape", "[64, 3]"}});
    const int flat = steps.After(steps.After(seen, T::Conv2D, "Look", Kernels("2")), T::Flatten, "Flat");
    const int lines = steps.After(flat, T::Reshape, "Line by line", {{"shape", "8,16"}});
    const Params last = {{"hidden_size", "4"}, {"return_sequences", "false"}};
    steps.Loss(T::CrossEntropyLoss, "Kind", steps.After(steps.Join({steps.After(walk, T::LSTM, "Walk", last), steps.After(lines, T::LSTM, "Read", last), Read(steps)}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    Differentiates(steps, "a pin read by a convolution and, pixel by pixel, by a recurrent layer");
    const std::string cut = script(steps);
    Check(Has(cut, "x = x.movedim(1, -1).reshape(x.size(0), *[4, 16, 3])") && Has(cut, "x = x.reshape(x.size(0), *[64, 3])") && Has(cut, "x = torch.flatten(x.movedim(1, -1), 1)") && Has(cut, "x = x.reshape(x.size(0), *[8, 16])"),
          "a Reshape of a picture, and one after its Flatten, read height, width, channel");
}

void TestSamePicture() {
    // Which rows have the same picture is the picture's number, whatever its pixels are after the steps.
    Model m = Pairs("picture: picture(file); text: text(t); x: numbers(x)", "picture");
    const auto config = Compiled(m);
    Check(!config.HasErrors(), "the picture itself says which rows are the same" + Errors(config));
    if (config.HasErrors()) return;
    const auto pins = Batches(config);
    pins->BeginEpoch(1);
    bool numbered = true;
    while (!pins->IsEpochComplete()) {
        const auto batch = pins->GetNextBatch();
        const cyxwiz::BatchField& picture = batch.fields.at(0);
        numbered = numbered && picture.HasItems() && !batch.fields.at(1).HasItems();
        for (size_t a = 0; numbered && a < batch.size; ++a)
            for (size_t b = 0; b < batch.size; ++b)
                numbered = numbered && (picture.items.Data<int32_t>()[a] == picture.items.Data<int32_t>()[b]) == (batch.row_ids[a] % kPictures == batch.row_ids[b] % kPictures);
    }
    Check(numbered, "two rows have one number when they name one picture");
    const Run by_picture = Train(config, 4), by_name = Train(Compiled(Pairs("picture: picture(file); text: text(t); name: category(file)", "name")), 4);
    Check(by_picture.error.empty() && by_name.error.empty() && !by_picture.weights.empty() && by_picture.weights == by_name.weights,
          "and trains as its name in a category pin does, bit for bit:" + Shown(by_picture.losses) + by_picture.error + by_name.error);
    Refused(Pairs("picture: picture(file); text: text(t); which: picture(file)", "which"), "Loader", "set this one's type to Category", "a pin of pictures that only says which rows are the same");
}

void TestPartsOfTheSplit() {
    const auto warned = Said(Compiled(PictureWithText()), IssueLevel::Warning);
    Check(Has(warned, "[Split] ") && Has(warned, "of the 24 pictures of the pin 'picture' are in more than one part"), "the same picture on both sides of the split is told:" + warned);
    std::vector<std::optional<std::string>> own;
    const auto rows = Rows();
    for (int i = 0; i < kRows; ++i) own.push_back("own" + std::to_string(i) + ".ppm");
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(rows->SetColumn(0, arrow::field("file", arrow::utf8()), Texts(own)).ValueOrDie(), "picture_pins_own");
    Model one_each = PictureWithText();
    one_each.g.Node(one_each.data).parameters["dataset_name"] = "picture_pins_own";
    Check(!Has(Said(Compiled(one_each), IssueLevel::Warning), "more than one part"), "and a picture a row is in one part");

    // What the warning says to do: the rows of a picture side by side, in their order.
    std::vector<std::optional<std::string>> beside;
    for (int i = 0; i < kRows; ++i) beside.push_back(PictureName(i / 2));
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(rows->SetColumn(0, arrow::field("file", arrow::utf8()), Texts(beside)).ValueOrDie(), "picture_pins_beside");
    Model in_order = PictureWithText(kPins, {{"shuffle", "false"}, {"stratified", "false"}, {"train_ratio", "0.5"}, {"val_ratio", "0.25"}, {"test_ratio", "0.25"}});
    in_order.g.Node(in_order.data).parameters["dataset_name"] = "picture_pins_beside";
    Check(!Has(Said(Compiled(in_order), IssueLevel::Warning), "more than one part"), "nor in two when its rows stand together and the split keeps their order:" + Said(Compiled(in_order), IssueLevel::Warning));
}

void TestRefusals() {
    Model none = On(kPins);
    none.Loss(T::CrossEntropyLoss, "Kind", none.After(none.Join({none.OnPin("picture", T::Flatten, "Flat"), Read(none)}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    Refused(none, "Loader", "Put a Resize after the pin", "a pin of pictures whose size nothing says");

    Model before = On(kPins);
    const int step = before.Add(T::Resize, "Early", kResize);
    before.g.links.front().to_node = step;
    before.g.links.front().to_pin = before.g.Node(step).inputs.at(0).id;
    before.g.Link(step, before.g.split);
    before.Loss(T::CrossEntropyLoss, "Kind", before.After(before.Join({before.OnPin("picture", T::Flatten, "Flat"), Read(before)}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    Check(Has(Errors(Compiled(before)), "[Early] 'Early' changes pictures") && Has(Errors(Compiled(before)), "put it after the Data Loader"), "a picture step before the split is told where it goes:" + Errors(Compiled(before)));

    Model wrong = PictureWithText("picture: picture(file); text: text(t); Labels: category(*label)");
    wrong.g.Node(wrong.g.loader).parameters[cyxwiz::kPinsParameter] = "picture: numbers(x); text: text(t); Labels: category(*label)";
    Check(Has(Errors(Compiled(wrong)), "set the pin's type to Picture"), "a picture step on numbers is refused:" + Errors(Compiled(wrong)));

    Model two = PictureWithText();
    for (const auto& node : two.g.nodes)
        if (node.name == "Resize") {
            const int id = node.id;
            const int flat = two.After(id, T::Flatten, "Early look");
            two.Loss(T::CrossEntropyLoss, "Again", two.After(flat, T::Dense, "Scores again", {{"units", "3"}}), "Labels");
            break;
        }
    Refused(two, "Crop", "give 'Loader' a second pin", "a pin whose pictures are read before their last step");

    Model mixed = On(kPins);
    const int mix = mixed.After(mixed.OnPin("picture", T::Resize, "Resize", kResize), T::AdvancedAugment, "Mix", {{"method", "mixup"}});
    mixed.Loss(T::CrossEntropyLoss, "Kind", mixed.After(mixed.Join({mixed.After(mix, T::Flatten, "Flat"), Read(mixed)}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    Check(Has(Errors(Compiled(mixed)), "[Mix] 'Mix' mixes the pictures of a batch"), "a mix of a batch's pictures is refused:" + Errors(Compiled(mixed)));

    Model late = On(kPins);
    const int scaled = late.After(late.OnPin("picture", T::Resize, "Resize", kResize), T::Normalize, "Scale");
    const int flip = late.After(scaled, T::HorizontalFlip, "Flip");
    late.Loss(T::CrossEntropyLoss, "Kind", late.After(late.Join({late.After(flip, T::Flatten, "Flat"), Read(late)}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    Check(Has(Errors(Compiled(late)), "[Flip] "), "a picture step after Normalize is refused, as for a set of pictures:" + Errors(Compiled(late)));

    Model inside = On(kPins);
    const int dense = inside.After(inside.After(inside.OnPin("picture", T::Resize, "Resize", kResize), T::Flatten, "Flat"), T::Dense, "Seen", {{"units", "6"}});
    const int lost = inside.After(dense, T::Grayscale, "Grey");
    inside.Loss(T::CrossEntropyLoss, "Kind", inside.After(inside.Join({lost, Read(inside)}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    Check(Has(Errors(Compiled(inside)), "[Grey] 'Grey' changes pictures before the model reads them"), "a picture step inside the model is refused:" + Errors(Compiled(inside)));

    // What a layer of pictures and a layer of rows cannot take.
    const auto with_text = [](Model& m, int seen) {
        m.Loss(T::CrossEntropyLoss, "Kind", m.After(m.Join({seen, Read(m)}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    };
    for (const bool alone : {false, true}) {
        Model whole = On(kPins);
        const int straight = whole.After(whole.OnPin("picture", T::Resize, "Resize", kResize), T::Dense, "Straight", {{"units", "3"}});
        if (alone) whole.Loss(T::CrossEntropyLoss, "Kind", straight, "Labels");
        else with_text(whole, straight);
        Refused(whole, "Straight", "put a Flatten before it", alone ? "a Dense on the model's one picture" : "a Dense on a picture beside a text");
    }
    Model gate = On(kPins);
    const int look = gate.After(gate.OnPin("picture", T::Resize, "Resize", kResize), T::Conv2D, "Look", Kernels("4"));
    const int scale = gate.After(gate.After(gate.After(look, T::GlobalAvgPool, "Squeeze"), T::Dense, "Excite", {{"units", "4"}}), T::Reshape, "As channels", {{"shape", "[1, 1, 4]"}});
    const int times = gate.Add(T::Multiply, "Times");
    gate.g.Link(look, times, 0, 0);
    gate.g.Link(scale, times, 0, 1);
    with_text(gate, gate.After(times, T::GlobalAvgPool, "Seen"));
    Refused(gate, "As channels", "'Times' rows of numbers, and its other inputs are pictures", "numbers joined to pictures");
    Model again = On(kPins);
    const int flat = again.After(again.OnPin("picture", T::Resize, "Resize", kResize), T::Flatten, "Flat");
    with_text(again, again.After(again.After(again.After(flat, T::Reshape, "Back", {{"shape", "[8, 8, 3]"}}), T::Conv2D, "Look", Kernels("4")), T::GlobalAvgPool, "Seen"));
    Refused(again, "Look", "no picture reaches it", "a convolution on rows made of a picture");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_picture_pins")) return 1;
    root = fs::temp_directory_path() / ("cyxwiz_picture_pins_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    cyxwiz::SetProjectCacheRoot(root / "project");
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        for (int i = 0; i < kPictures; ++i) WritePicture(root / PictureName(i), i % 3, i);
        std::ofstream(root / "rows.csv") << "the file the table was read from\n";
        cyxwiz::DataRegistry::Instance().RegisterArrowTable(Rows(), kSet);
        TestCompiled();
        TestBalancedWeights();
        TestStepsOfAPin();
        TestTrains();
        TestNormalizeMeasured();
        TestOverHeightAndWidth();
        TestResume();
        TestRunTest();
        TestLookedAt();
        TestScript();
        TestSamePicture();
        TestPartsOfTheSplit();
        TestRefusals();
    } catch (const std::exception& e) {
        Check(false, std::string("stopped by: ") + e.what());
    }
    std::error_code ignored;
    fs::remove_all(root, ignored);
    std::printf(failures == 0 ? "All tests passed\n" : "%d tests failed\n", failures);
    return failures == 0 ? 0 : 1;
}
