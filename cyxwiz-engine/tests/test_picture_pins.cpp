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
#include "../src/core/data_registry.h"
#include "../src/core/graph_run_identity.h"
#include "../src/core/label_policy.h"
#include "../src/core/path_text.h"
#include "../src/core/pins_batcher.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/run_pins.h"
#include "../src/core/run_resolver.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_recipe.h"
#include "../src/gui/loaders/data_loader.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>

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
    int Join(const std::vector<int>& from) {
        const int join = g.Add(T::Concatenate, "Join", {{"dim", "1"}});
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

    // The data is not loaded yet.
    Model later = PictureWithText();
    later.g.Node(later.data).parameters["dataset_name"] = "not_loaded";
    Check(Compiled(later).fields.at(0).sample_shape == std::vector<size_t>{6, 6, 3}, "nor the data");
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
    for (const char* per : {"all", "channel"}) {
        Model measured = m;
        for (auto& node : measured.g.nodes)
            if (node.name == "Scale") node.parameters = {{"statistics", "training"}, {"per_value", per}};
        Learns(measured, std::string("with what it measured on the Train pictures (") + per + ")");
    }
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
          "Run Test finds the run's loss: " + std::to_string(metrics.test_loss) + ", the run " + std::to_string(run.metrics.test_loss) + " " + failure + metrics.status_message);

    Model other = PictureWithText();
    for (auto& node : other.g.nodes)
        if (node.name == "Flip") node.parameters["probability"] = "0.25";
    Check(cyxwiz::TrainedGraphChange(config, config).empty() && Has(cyxwiz::TrainedGraphChange(config, Compiled(other)), "'picture'"),
          "another picture step is a change of what the model learned: " + cyxwiz::TrainedGraphChange(config, Compiled(other)));

    // Another table, whose names lie beside its own file.
    auto& registry = cyxwiz::DataRegistry::Instance();
    registry.RegisterArrowTable(Rows(), "picture_pins_more");
    std::string stopped;
    size_t rows = 0;
    try {
        auto now = config;
        const auto role = cyxwiz::ArrowTestRole(registry.GetArrowDataset("picture_pins_more"), "label", cyxwiz::TestDatasetScope::EntireProvidedDataset)(now, 9, &trained, {});
        while (role.rows && !role.rows->IsEpochComplete()) rows += role.rows->GetNextBatch().size;
    } catch (const std::exception& e) {
        stopped = e.what();
    }
    Check(stopped.empty() && rows == static_cast<size_t>(kRows), "another table is tested whole: " + std::to_string(rows) + " " + stopped);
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
        TestStepsOfAPin();
        TestTrains();
        TestResume();
        TestRunTest();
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
