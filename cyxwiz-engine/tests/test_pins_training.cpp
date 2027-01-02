// The pins of a Data Loader are what trains (core/pins_compile.h, run_pins.h,
// pins_batcher.h): graphs over one table whose Data Loader gives each part by a
// pin of its own - a picture with its text, two sounds, a number list as an
// input and as the answer, two categories - compile, train, resume, are tested,
// shown and exported by what their wires say; a list that is only Data and
// Labels is the graph it always was, bit for bit; and what cannot be read or
// joined is refused at Compile, on the node, with what to do. The picture and
// the sound here are types registered by this test, as a plugin's are.

#include "data_column_test_util.h"
#include "oracle/training_oracle_test.h"
#include "paired_speech_graph_test_util.h"

#include "../src/core/arrow_dataset.h"
#include "../src/core/batch_preview_source.h"
#include "../src/core/code_export_checked.h"
#include "../src/core/data_registry.h"
#include "../src/core/debug_sample_source.h"
#include "../src/core/graph_run_identity.h"
#include "../src/core/label_policy.h"
#include "../src/core/part_reader.h"
#include "../src/core/prefetch_batcher.h"
#include "../src/core/run_pins.h"
#include "../src/core/run_resolver.h"
#include "../src/core/test_executor.h"
#include "../src/core/training_batcher_setup.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_executor.h"
#include "../src/core/training_recipe.h"
#include "../src/gui/loaders/data_loader.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <functional>
#include <map>
#include <sstream>
#include <tuple>

namespace {

namespace fs = std::filesystem;
using namespace data_columns_test;
using cyxwiz::DataType;
using cyxwiz::IssueLevel;
using cyxwiz::test::paired_graph::Graph;
using cyxwiz::test::paired_graph::Params;
using cyxwiz::test::paired_graph::T;

constexpr const char* kSet = "loader_pins_rows";
constexpr int kRows = 60;

// --- The set ---------------------------------------------------------------

std::string Numbers(int count, const std::function<double(int)>& value) {
    std::string text;
    char number[32];
    for (int i = 0; i < count; ++i) {
        std::snprintf(number, sizeof(number), i ? " %g" : "%g", value(i));
        text += number;
    }
    return text;
}

// 60 rows of three classes in turn: numbers a and b, a city and a colour by
// their names, a text t with d's numbers a character, a small picture p (2 x 2
// of 3 values), two sounds of their own lengths, y a number, often 0 for the
// third class and 1 for the others, and a note that is empty in some rows.
std::shared_ptr<arrow::Table> Rows() {
    std::vector<std::optional<double>> a, b, y, often;
    std::vector<std::optional<std::string>> city, colour, t, d, p, left, right, note, label;
    const char* const cities[] = {"oslo", "rome", "bern"};
    const char* const names[] = {"cat", "dog", "owl"};
    for (int i = 0; i < kRows; ++i) {
        const int c = i % 3, length = 2 + i % 4;
        a.push_back(c - 1 + 0.01 * i);
        b.push_back(0.5 * c - 0.02 * i);
        y.push_back(0.5 * c + 0.1 * length);
        often.push_back(c == 2 ? 0.0 : 1.0);
        city.push_back(cities[(i / 3) % 3]);
        colour.push_back(i % 2 ? "red" : "blue");
        t.push_back(std::string(static_cast<size_t>(length), static_cast<char>('a' + c)));
        d.push_back(Numbers(length, [&](int) { return c + 1.0; }));
        p.push_back(Numbers(12, [&](int k) { return k % 3 == c ? 1.0 : 0.0; }));
        left.push_back(Numbers(3 + i % 5, [&](int k) { return c + 0.1 * k; }));
        right.push_back(Numbers(2 + i % 3, [&](int k) { return 1.0 - c + 0.1 * k; }));
        note.push_back(i % 7 ? std::optional<std::string>("n") : std::nullopt);
        label.push_back(names[c]);
    }
    return TableOf({{"a", Reals(a)}, {"b", Reals(b)}, {"city", Texts(city)}, {"colour", Texts(colour)}, {"t", Texts(t)}, {"d", Texts(d)},
                    {"p", Texts(p)}, {"left", Texts(left)}, {"right", Texts(right)}, {"y", Reals(y)}, {"often", Reals(often)}, {"note", Texts(note)}, {"label", Texts(label)}});
}

std::shared_ptr<cyxwiz::ArrowDataset> Set() { return cyxwiz::DataRegistry::Instance().GetArrowDataset(kSet); }

// --- Two types from outside ------------------------------------------------

// The numbers of a cell as rows of `row` values: a picture of one size, or a
// sound of its own number of steps.
class CellReader final : public cyxwiz::PartReader {
public:
    CellReader(const cyxwiz::PartSource& source, std::vector<size_t> row, bool steps) : PartReader(source), table_(source.table), column_(source.columns.at(0)) {
        format_.row = std::move(row);
        format_.steps = steps;
    }
    bool Prepare(const cyxwiz::PartPreparation& preparation) override {
        rows_.clear();
        format_.longest = 1;
        std::vector<double> numbers;
        const auto column = table_->column(column_);
        for (int64_t row = 0; row < column->length(); ++row) {
            const auto cell = std::static_pointer_cast<arrow::StringScalar>(column->GetScalar(row).ValueOrDie());
            if (!cyxwiz::ParseNumberList(cell->view(), numbers)) throw std::runtime_error("Pin '" + Pin().name + "': no numbers");
            rows_.emplace_back(numbers.begin(), numbers.end());
            if (format_.steps && preparation.Uses(static_cast<size_t>(row))) format_.longest = std::max(format_.longest, rows_.back().size());
        }
        return true;
    }
    void Lengths(const cyxwiz::BatchRows& batch, int32_t* lengths) const override {
        for (size_t i = 0; i < batch.rows.size(); ++i) lengths[i] = static_cast<int32_t>(rows_[batch.rows[i]].size());
    }
    void Write(const cyxwiz::BatchRows& batch, std::span<const int32_t>, size_t steps, std::byte* out, cyxwiz::PartScratch&) const override {
        const size_t values = format_.RowBytes() / sizeof(float) * std::max<size_t>(1, steps);
        for (size_t i = 0; i < batch.rows.size(); ++i) {
            const auto& row = rows_[batch.rows[i]];
            std::copy(row.begin(), row.end(), reinterpret_cast<float*>(out) + i * values);
        }
    }

private:
    const std::shared_ptr<arrow::Table> table_;
    const int column_;
    std::vector<std::vector<float>> rows_;
};

void RegisterTypes() {
    cyxwiz::TypeOfData tile;
    tile.id = "tile";
    tile.word = "Tile";
    tile.recognise = [](const cyxwiz::ColumnSample&) { return cyxwiz::TypeGuess{}; };
    tile.axes = {"height", "width", "channels"};
    tile.stored_as = {DataType::Float32};
    tile.provider = "test";
    tile.make_reader = [](const cyxwiz::PartSource& source) -> std::unique_ptr<cyxwiz::PartReader> {
        return std::make_unique<CellReader>(source, std::vector<size_t>{2, 2, 3}, false);
    };
    cyxwiz::TypeOfData wave = tile;
    wave.id = "wave";
    wave.word = "Wave";
    wave.axes = {"steps", "bands"};
    wave.join = cyxwiz::TypeOfData::Join::Fill;
    wave.shorter_rows = {{"zero", "filled up with 0"}};
    wave.make_reader = [](const cyxwiz::PartSource& source) -> std::unique_ptr<cyxwiz::PartReader> {
        return std::make_unique<CellReader>(source, std::vector<size_t>{1}, true);
    };
    std::string error;
    if (!cyxwiz::TypesOfData::Instance().Register(tile, &error) || !cyxwiz::TypesOfData::Instance().Register(wave, &error))
        throw std::runtime_error(error);
}

// --- Graphs ----------------------------------------------------------------

struct Model {
    Graph g;
    int data = -1, adam = -1;

    int Add(T type, const std::string& name, const Params& params = {}) { return g.Add(type, name, params); }
    // `from`'s first output to input `to_pin` of `to`; both returned in a chain.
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
Model On(const std::string& pins, const Params& loader = {}, const Params& data = {}) {
    Model m;
    Params input = {{"dataset_name", kSet}, {"label_column", "label"}, {"file_category", "tabular"}, {"data_loaded", "true"}};
    for (const auto& [key, value] : data) input[key] = value;
    Params settings = {{"batch_size", "9"}, {"epochs", "6"}, {"shuffle", "true"}, {"seed", "11"}};
    if (!pins.empty()) settings[cyxwiz::kPinsParameter] = pins;
    for (const auto& [key, value] : loader) settings[key] = value;
    m.data = m.g.Add(T::DataInput, "Rows", input);
    m.g.split = m.g.Add(T::DataSplit, "Split", {{"train_ratio", "0.6"}, {"val_ratio", "0.2"}, {"test_ratio", "0.2"}, {"shuffle", "true"}, {"seed", "5"},
                                                {"stratified", input["label_column"].empty() ? "false" : "true"}});
    m.g.loader = m.g.Add(T::DataLoader, "Loader", settings);
    m.g.Link(m.data, m.g.split);
    m.g.Link(m.g.split, m.g.loader);
    return m;
}

const Params kEmbedding = {{"num_embeddings", "16"}, {"embedding_dim", "6"}};

// A picture and its text give the label.
Model PictureWithText() {
    Model m = On("picture: tile(p); text: text(t); Labels: category(*label)");
    const int seen = m.After(m.OnPin("picture", T::Flatten, "Flat"), T::Dense, "Seen", {{"units", "6"}});
    const int read = m.After(m.OnPin("text", T::Embedding, "Characters", kEmbedding), T::GlobalAvgPool, "Read");
    m.Loss(T::CrossEntropyLoss, "Kind", m.After(m.Join({seen, read}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    return m;
}
// Two sounds of their own lengths give a number.
Model TwoSounds() {
    Model m = On("left ear: wave(left); right ear: wave(right); y: numbers(y)");
    const Params gru = {{"hidden_size", "5"}, {"return_sequences", "false"}};
    const int left = m.OnPin("left ear", T::GRU, "Left", gru), right = m.OnPin("right ear", T::GRU, "Right", gru);
    m.Loss(T::MSELoss, "Error", m.After(m.Join({left, right}), T::Dense, "Out", {{"units", "1"}}), "y");
    return m;
}
// A list of numbers a row, as wide as the longest of the set, gives a number.
Model ListAsInput() {
    Model m = On("list: number_list(d) shorter=set; y: numbers(y)");
    m.Loss(T::MSELoss, "Error", m.After(m.OnPin("list", T::Dense, "Hidden", {{"units", "6"}}), T::Dense, "Out", {{"units", "1"}}), "y");
    return m;
}
// A number for each character of a text.
Model ListAsAnswer(const std::string& answer = "d") {
    Model m = On("text: text(t); each: number_list(" + answer + ")");
    m.Loss(T::MSELoss, "Error", m.After(m.OnPin("text", T::Embedding, "Characters", kEmbedding), T::TimeDistributed, "Out", {{"units", "1"}}), "each");
    return m;
}
// Two category columns go in, and two are learned, each by a loss of its own.
Model TwoCategories() {
    Model m = On("a: numbers(a, b); city: category(city); colour: category(colour); Labels: category(*label)");
    const int hidden = m.OnPin("a", T::Dense, "Hidden", {{"units", "6"}});
    const int city = m.OnPin("city", T::Embedding, "City", {{"num_embeddings", "3"}, {"embedding_dim", "4"}});
    const int join = m.Join({hidden, city});
    m.Loss(T::CrossEntropyLoss, "Kind", m.After(join, T::Dense, "Kinds", {{"units", "3"}}), "Labels");
    m.Loss(T::CrossEntropyLoss, "Colour", m.After(join, T::Dense, "Colours", {{"units", "2"}}), "colour", {{"loss_weight", "0.2"}});
    return m;
}
// Which picture belongs to which text, with no label at all.
Model Pairs() {
    Model m = On("picture: tile(p); text: text(t); kind: category(label)", {}, {{"label_column", ""}});
    const int seen = m.After(m.OnPin("picture", T::Flatten, "Flat"), T::Dense, "Seen", {{"units", "4"}});
    const int read = m.After(m.After(m.OnPin("text", T::Embedding, "Characters", kEmbedding), T::GlobalAvgPool, "Read"), T::Dense, "Said", {{"units", "4"}});
    const int pairs = m.Add(T::PairedEmbeddings, "Pairs");
    m.g.Link(seen, pairs, 0, 0);
    m.g.Link(read, pairs, 0, 1);
    m.Loss(T::MatchingPairsLoss, "Match", pairs, "kind");
    return m;
}

// --- Compile and train -----------------------------------------------------

cyxwiz::TrainingConfiguration Compiled(const Model& m) {
    return cyxwiz::GraphCompiler{}.Compile(m.g.nodes, m.g.links, true);
}
std::string Errors(const cyxwiz::TrainingConfiguration& config) {
    std::string words;
    for (const auto& issue : config.issues)
        if (issue.level == IssueLevel::Error) words += "\n        [" + issue.node_name + "] " + issue.message;
    return words;
}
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
    Check(errors == 1 && said, what + ":" + (errors ? Errors(config) : " it compiles"));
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
          cyxwiz::RunIdentity identity = {"loader_pins"}) {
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
    const Run run = Train(Compiled(m), 12);
    const bool learned = run.losses.size() == 12 && run.losses.back() < 0.6f * run.losses.front() && std::isfinite(run.validation.back());
    Check(run.error.empty() && learned, what + " trains:" + Shown(run.losses) + run.error);
    const Run again = Train(Compiled(m), 12);
    Check(run.error.empty() && again.losses == run.losses && again.weights == run.weights && !run.weights.empty(), "    and trains the same again");
}

void TestTrains() {
    Learns(PictureWithText(), "a picture with its text");
    Learns(TwoSounds(), "two sounds of their own lengths");
    Learns(ListAsInput(), "a number list as an input");
    Model conv = On("picture: tile(p); text: text(t); Labels: category(*label)");
    const int slid = conv.After(conv.OnPin("picture", T::Conv2D, "Slide", {{"filters", "4"}, {"kernel_size", "1"}}), T::GlobalAvgPool, "Pool");
    const int read = conv.After(conv.OnPin("text", T::Embedding, "Characters", kEmbedding), T::GlobalAvgPool, "Read");
    conv.Loss(T::CrossEntropyLoss, "Kind", conv.After(conv.Join({slid, read}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    Learns(conv, "a plugin's type of height, width and channels into a layer that slides over it, beside a text");
    Learns(ListAsAnswer(), "a number list as the answer, a number a character");
    Learns(TwoCategories(), "two categories in, and two out");
    const Run pairs = Train(Compiled(Pairs()), 8);
    Check(pairs.error.empty() && pairs.losses.size() == 8 && pairs.losses.back() < pairs.losses.front(), "a picture and a text that belong together:" + Shown(pairs.losses) + pairs.error);
}

void TestCompiled() {
    auto config = Compiled(PictureWithText());
    Check(!config.HasErrors() && config.fields.size() == 3 && config.field_node_id >= 0, "each pin is a part of the batch" + Errors(config));
    if (config.fields.size() == 3) {
        const auto &picture = config.fields[0], &text = config.fields[1], &labels = config.fields[2];
        Check(picture.role == cyxwiz::FieldRole::Input && picture.type == "tile" && picture.sample_shape == std::vector<size_t>{2, 2, 3} && !picture.lengths_padded, "the picture goes in, as it is");
        Check(text.role == cyxwiz::FieldRole::Input && text.lengths_padded && text.sample_shape == std::vector<size_t>{5} && text.dtype == DataType::Int64 && text.pad_id == 0, "the text goes in, up to its longest, with its lengths");
        Check(labels.role == cyxwiz::FieldRole::Target && labels.dtype == DataType::Int32 && config.losses.at(0).target_part == "Labels", "and the label is what the loss reads");
        Check(config.field_rows == std::array<size_t, 3>{36, 12, 12} || config.field_rows == std::array<size_t, 3>{36, 13, 11}, "with the rows of each part of the split");
    }

    // The same columns wired the other way round: what a pin is for is its wire's.
    Model turned = On("a: numbers(a); city: category(city); y: numbers(y); note: text(note)");
    turned.Loss(T::CrossEntropyLoss, "Where", turned.After(turned.OnPin("y", T::Dense, "Hidden", {{"units", "4"}}), T::Dense, "Out", {{"units", "3"}}), "city");
    config = Compiled(turned);
    Check(!config.HasErrors() && config.fields.size() == 4 && config.fields[0].role == cyxwiz::FieldRole::Unwired && config.fields[1].role == cyxwiz::FieldRole::Target &&
              config.fields[2].role == cyxwiz::FieldRole::Input && config.fields[3].role == cyxwiz::FieldRole::Unwired,
          "a category learned from a number" + Errors(config));
    const Run run = Train(config, 2);
    Check(run.error.empty() && run.losses.size() == 2, "trains, and the pins nothing is wired to cost nothing, not even for their empty cells" + run.error);
    auto broken = turned;
    broken.g.Node(broken.g.loader).parameters[cyxwiz::kPinsParameter] = "a: numbers(gone); city: category(city); y: numbers(y); note: sound(note)";
    Check(!Compiled(broken).HasErrors(), "nor are they refused for a column that is gone, or a type that has no reader" + Errors(Compiled(broken)));
    broken.g.Node(broken.g.loader).parameters[cyxwiz::kPinsParameter] = "a: point_cloud(a) cut=9; city: category(city); y: numbers(y); note: text(note)";
    Check(!Compiled(broken).HasErrors(), "or for a plugin that is not there" + Errors(Compiled(broken)));
}

// Data, Labels and nothing else: the table's own way, bit for bit.
void TestDataAndLabels() {
    const auto graph = [](const std::string& pins, const Params& loader = {}) {
        Model m = On(pins, loader);
        const std::string data = pins.empty() ? "Data" : m.g.Node(m.g.loader).outputs.at(0).name;
        const std::string labels = pins.empty() ? "Labels" : m.g.Node(m.g.loader).outputs.at(1).name;
        m.Loss(T::CrossEntropyLoss, "Kind", m.After(m.OnPin(data, T::Dense, "Hidden", {{"units", "8"}}), T::Dense, "Scores", {{"units", "3"}}), labels);
        return m;
    };
    const auto before = Compiled(graph("")), saved = Compiled(graph("Data: numbers(*); Labels: category(*label)"));
    Check(!saved.HasErrors() && !saved.HasFields() && saved.loader_pins.Empty() && saved.input_shape == before.input_shape, "a saved Data and Labels is no list of parts" + Errors(saved));
    const Run plain = Train(before, 3), listed = Train(saved, 3);
    Check(plain.error.empty() && listed.error.empty() && !plain.weights.empty() && plain.weights == listed.weights && plain.losses == listed.losses, "and trains the same weights, bit for bit:" + Shown(listed.losses) + listed.error);

    // Another name, and only some of the columns.
    const auto some = Compiled(graph("Values: numbers(a, b); Kind: category(*label)"));
    Check(!some.HasErrors() && !some.HasFields() && some.input_shape == std::vector<size_t>{2} && before.input_shape == std::vector<size_t>{4}, "one pin with some of the number columns is Data without the others" + Errors(some));
    // A trained model is refused with other columns kept out: the same ones are one
    // list, turned off on the Data Input or left out by the pins.
    Model roles = graph("Data: numbers(*); Labels: category(*label)");
    roles.g.Node(roles.data).parameters["column_roles"] = R"({"often": "ignore", "y": "ignore"})";
    const auto turned_off = Compiled(roles);
    Check(some.excluded_feature_columns.size() == 2 && some.excluded_feature_columns == turned_off.excluded_feature_columns, "and those others are kept out as columns turned off are");
    const Run two = Train(some, 3);
    Check(two.error.empty() && two.losses.size() == 3, "and trains:" + Shown(two.losses) + two.error);

    // The same rows by parts: the same batches, so the same training.
    Model parts = On("Values: numbers(b, a); Kind: category(*label)");
    parts.Loss(T::CrossEntropyLoss, "Kind", parts.After(parts.OnPin("Values", T::Dense, "Hidden", {{"units", "8"}}), T::Dense, "Scores", {{"units", "3"}}), "Kind");
    const auto other_order = Compiled(parts);
    Check(!other_order.HasErrors() && other_order.HasFields(), "columns in an order of their own are a part of the batch" + Errors(other_order));
    std::shared_ptr<const cyxwiz::LabelPolicy> labels;
    auto pins = cyxwiz::MakePinsBatcher(other_order, Set()->GetArrowTable(), "label", 9, labels);
    auto as_table = some;
    auto table = cyxwiz::BuildArrowTrainingBatchers(as_table, Set(), "label", 9);
    pins->BeginEpoch(77);
    table.train->BeginEpoch(77);
    bool same = pins->GetNumBatches() == table.train->GetNumBatches();
    for (size_t b = 0; same && b < pins->GetNumBatches(); ++b) {
        const cyxwiz::Batch one = pins->GetNextBatch(), old = table.train->GetNextBatch();
        same = one.row_ids == old.row_ids && one.size == old.size;
        const float *mine = one.fields.at(0).values.Data<float>(), *theirs = old.data.Data<float>();
        const int32_t *kinds = one.fields.at(1).values.Data<int32_t>(), *classes = old.labels.Data<int32_t>();
        for (size_t i = 0; same && i < one.size; ++i) same = mine[2 * i] == theirs[2 * i + 1] && mine[2 * i + 1] == theirs[2 * i] && kinds[i] == classes[i];
    }
    Check(same, "and the batches hold the rows, the values and the classes the table's own hold, in the same order");
}

// The ids a Text Tokenizer makes are the table's own columns: one pin stands for them.
void TestTokenizer() {
    const auto graph = [](const std::string& pins, const std::vector<std::string>& read) {
        Model m = On(pins);
        const int tokens = m.Add(T::TextTokenizer, "Words", {{"text_col", "t"}, {"max_length", "4"}, {"max_vocab_size", "16"}});
        m.g.links.front().to_node = tokens;
        m.g.links.front().to_pin = m.g.Node(tokens).inputs.at(0).id;
        m.g.Link(tokens, m.g.split);
        std::vector<int> pooled;
        for (const std::string& pin : read) pooled.push_back(m.After(m.OnPin(pin, T::Embedding, "Ids of " + pin, kEmbedding), T::GlobalAvgPool, "Read " + pin));
        m.Loss(T::CrossEntropyLoss, "Kind", m.After(pooled.size() > 1 ? m.Join(pooled) : pooled.front(), T::Dense, "Scores", {{"units", "3"}}), "Labels");
        return m;
    };
    const auto before = Compiled(graph("", {"Data"})), saved = Compiled(graph("t: text(t); Labels: category(*label)", {"t"}));
    Check(!saved.HasErrors() && !saved.HasFields() && saved.loader_pins.Empty() && saved.input_shape == before.input_shape && saved.layers.size() == before.layers.size(),
          "the one pin of a tokenized text gives its token ids" + Errors(saved) + Errors(before));
    Refused(graph("t: text(t); city: text(city); Labels: category(*label)", {"t", "city"}), "Loader", "'Words' makes of the texts leaves by one pin", "two pins beside a Text Tokenizer");
}

void TestNormalize() {
    Model m = On("Values: numbers(a, b); text: text(t); Labels: category(*label)");
    const int scale = m.OnPin("Values", T::Normalize, "Scale", {{"statistics", "training"}, {"per_channel", "true"}});
    const int seen = m.After(scale, T::Dense, "Seen", {{"units", "6"}});
    const int read = m.After(m.OnPin("text", T::Embedding, "Characters", kEmbedding), T::GlobalAvgPool, "Read");
    m.Loss(T::CrossEntropyLoss, "Kind", m.After(m.Join({seen, read}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    const auto config = Compiled(m);
    Check(!config.HasErrors() && config.preprocessing.norm_part == "Values", "Normalize scales the pin it follows" + Errors(config));
    const Run run = Train(config, 3);
    Check(run.error.empty() && run.losses.size() == 3, "with what it measured on the Train rows:" + Shown(run.losses) + run.error);
    // What is said of the columns' spreads is of the columns that pin reads.
    std::vector<std::optional<double>> wide;
    for (int i = 0; i < kRows; ++i) wide.push_back(1000.0 * i);
    const auto rows = Rows();
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(
        rows->AddColumn(rows->num_columns(), arrow::field("wide", arrow::float64()), Reals(wide)).ValueOrDie(), "wide rows");
    const auto spreads = [](const std::string& pins) {
        Model of = On(pins, {}, {{"dataset_name", "wide rows"}});
        const int values = of.OnPin("Values", T::Normalize, "Scale", {{"statistics", "training"}});
        const int text = of.After(of.OnPin("text", T::Embedding, "Characters", kEmbedding), T::GlobalAvgPool, "Read");
        of.Loss(T::CrossEntropyLoss, "Kind", of.After(of.Join({of.After(values, T::Dense, "Seen", {{"units", "6"}}), text}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
        std::string words = Errors(Compiled(of));
        for (const auto& issue : Compiled(of).issues)
            if (Has(issue.message, "spreads differ")) words += issue.message;
        return words;
    };
    Check(Has(spreads("Values: numbers(a, wide); text: text(t); Labels: category(*label)"), "'wide'"), "a pin of columns of unlike spreads is told so");
    const std::string alike = spreads("Values: numbers(a, b); text: text(t); Labels: category(*label)");
    Check(alike.empty(), "and one of like columns is not, whatever the others of the table are: " + alike);
    Model wrong = On("text: text(t); Labels: category(*label)");
    const int scaled = wrong.OnPin("text", T::Normalize, "Scale");
    wrong.Loss(T::CrossEntropyLoss, "Kind", wrong.After(wrong.After(scaled, T::Embedding, "Characters", kEmbedding), T::GlobalAvgPool, "Read"), "Labels");
    Check(Has(Errors(Compiled(wrong)), "[Scale] 'Scale' scales numbers, pictures and the features of sounds"), "and is refused after a text:" + Errors(Compiled(wrong)));
}

void TestResume(const fs::path& work) {
    const auto identity = [](const Model& m) {
        auto of = cyxwiz::GraphRunIdentity("{}", m.g.nodes, m.g.links, "");
        of.run_id = "loader_pins";
        return of;
    };
    const auto config = Compiled(PictureWithText());  // 4 batches an epoch
    const auto own = identity(PictureWithText());
    const Run whole = Train(config, 4);
    const fs::path folder = work / "resume";
    const Run cut = Train(config, 4, folder, {}, 6, own);
    const fs::path checkpoint = folder / cyxwiz::TrainingResumeCheckpointName(2, 2);
    Check(cut.batches == 6 && fs::exists(checkpoint / "manifest.json"), "a run stops inside its second epoch" + cut.error);
    const Run rest = Train(config, 4, {}, checkpoint, 0, own);
    Check(rest.error.empty() && rest.batches == 10 && !rest.weights.empty() && rest.weights == whole.weights, "and goes on to the weights of the run that never stopped, bit for bit" + rest.error);

    // The characters and the classes are the checkpoint's, not fitted again.
    Model other = PictureWithText();
    other.g.Node(other.g.loader).parameters[cyxwiz::kPinsParameter] = "picture: tile(p); text: text(city); Labels: category(*label)";
    const Run changed = Train(Compiled(other), 4, {}, checkpoint, 0, identity(other));
    Check(!changed.error.empty(), "it does not go on with a pin that reads another column: " + changed.error);
}

// The rows of every batch under every setting of the Data Loader: the ones a
// table's Data and Labels give, in every epoch, after a resume, and when the
// batches are made ahead by another thread.
void TestRowsAsTheTables() {
    const auto graph = [](const std::string& pins, const Params& loader) {
        Model m = On(pins, loader);
        m.Loss(T::CrossEntropyLoss, "Kind", m.After(m.OnPin("Values", T::Dense, "Hidden", {{"units", "8"}}), T::Dense, "Scores", {{"units", "3"}}), "Kind");
        return Compiled(m);
    };
    const auto epoch = [](cyxwiz::IBatcher& batcher, uint64_t seed, size_t skip = 0, size_t most = 1000) {
        std::vector<std::vector<int64_t>> rows;
        batcher.BeginEpoch(seed);
        batcher.SkipBatches(skip);
        while (!batcher.IsEpochComplete() && rows.size() < most) rows.push_back(batcher.GetNextBatch().row_ids);
        return rows;
    };
    const std::vector<std::pair<std::string, Params>> settings = {
        {"as they come", {{"shuffle", "false"}}},
        {"mixed", {}},
        {"Drop last", {{"drop_last", "true"}, {"batch_size", "7"}}},
        {"one batch of every row", {{"batch_size", "36"}}},
        {"oversample", {{"balance_classes", "true"}, {"balance_mode", "oversample"}}},
        {"undersample", {{"balance_classes", "true"}, {"balance_mode", "undersample"}}},
        {"weighted_sampler", {{"balance_classes", "true"}, {"balance_mode", "weighted_sampler"}}},
        {"a Weight column", {{"weight_column", "often"}}},
        {"Rows per class", {{"rows_per_class", "3"}}},
        {"a share of the rows", {{"rows_to_use", "share"}, {"rows_share", "0.5"}}},
        {"one batch", {{"rows_to_use", "one_batch"}}},
        {"Batches per epoch", {{"batches_per_epoch", "2"}}},
        {"a batch size of Validation", {{"validation_batch_size", "5"}}},
        {"another seed", {{"seed", "99"}}},
    };
    for (const auto& [name, loader] : settings) {
        const auto by_pins = graph("Values: numbers(b, a); Kind: category(*label)", loader), as_data = graph("Values: numbers(a, b); Kind: category(*label)", loader);
        if (by_pins.HasErrors() || as_data.HasErrors() || !by_pins.HasFields() || as_data.HasFields()) {
            Check(false, name + " compiles by pins and as Data and Labels" + Errors(by_pins) + Errors(as_data));
            continue;
        }
        const int size = by_pins.batch_size;
        std::shared_ptr<const cyxwiz::LabelPolicy> labels;
        const auto make = [&] { return cyxwiz::MakePinsBatcher(by_pins, Set()->GetArrowTable(), "label", size, labels); };
        const auto pins = make();
        const auto table = cyxwiz::BuildArrowTrainingBatchers(as_data, Set(), "label", size);
        cyxwiz::PrefetchBatcher ahead(make(), 3, "pins");
        pins->PrepareFittedSteps({}, true);
        ahead.PrepareFittedSteps({}, true);
        bool same = true, held_out = true, made_ahead = true, gone_on = true;
        for (uint64_t seed = 5; seed < 8; ++seed) {
            const auto rows = epoch(*table.train, seed);
            pins->SetPhase(cyxwiz::BatcherPhase::Train);
            same = same && epoch(*pins, seed) == rows && !rows.empty();
            // Left in the middle for Validation, then begun anew.
            ahead.SetPhase(cyxwiz::BatcherPhase::Train);
            epoch(ahead, seed, 0, 1);
            for (auto& [phase, other] : {std::pair{cyxwiz::BatcherPhase::Val, table.val}, std::pair{cyxwiz::BatcherPhase::Test, table.test}}) {
                const auto expected = epoch(*other, seed);
                pins->SetPhase(phase);
                ahead.SetPhase(phase);
                held_out = held_out && epoch(*pins, seed) == expected && epoch(ahead, seed) == expected && !expected.empty();
            }
            ahead.SetPhase(cyxwiz::BatcherPhase::Train);
            made_ahead = made_ahead && epoch(ahead, seed) == rows;
            for (size_t done = 0; done <= rows.size(); ++done) {
                const auto resumed = make();
                resumed->PrepareFittedSteps({}, true);
                gone_on = gone_on && epoch(*resumed, seed, done) == std::vector<std::vector<int64_t>>(rows.begin() + static_cast<std::ptrdiff_t>(done), rows.end());
            }
        }
        Check(same && held_out && made_ahead && gone_on, name + ": the rows a table's Data and Labels give" + (same ? "" : ", but not in Train") + (held_out ? "" : ", but not in Validation and Test") +
                                                             (made_ahead ? "" : ", but not made ahead") + (gone_on ? "" : ", but not after a resume"));
    }
}

// A model that is given its answer learns to copy it, whichever pin gives it.
void TestAnswerAsInput() {
    const auto graph = [](const std::string& pins, const Params& data, const std::string& answer, T loss = T::MSELoss) {
        Model m = On(pins, {}, data);
        m.Loss(loss, "Error", m.After(m.OnPin("in", T::Dense, "Hidden", {{"units", "4"}}), T::Dense, "Out", {{"units", "1"}}), answer);
        return m;
    };
    const Params by_y = {{"label_column", "y"}};
    Refused(graph("in: numbers(a, y); answer: numbers(y)", {}, "answer"), "Error", "learns to copy it", "a column that one pin gives the model and another the loss");
    Refused(graph("text: text(t); in: numbers(a, y); answer: numbers(*label)", by_y, "answer"), "Error", "'y'", "the label's column among the model's inputs");
    Refused(graph("in: numbers(a, y); answer: numbers(*label)", by_y, "answer"), "Error", "'y'", "and where the two pins are Data and Labels by other names");
    Check(!Compiled(graph("in: numbers(a, b); answer: numbers(y)", {}, "answer")).HasErrors(), "other columns are not");

    const Params event = {{"label_column", "y"}, {"event_column", "often"}};
    const auto fits = Compiled(graph("text: text(t); in: numbers(a, b); answer: numbers(*label)", event, "answer", T::CoxLoss));
    Check(!fits.HasErrors(), "a time and its event are learned by pins" + Errors(fits));
    Refused(graph("text: text(t); in: numbers(a, often); answer: numbers(*label)", event, "answer", T::CoxLoss), "Error", "'often'", "the event's column among the inputs");

    // What one loss learns may be given to the prediction of another.
    Model two = On("a: numbers(a, b); kind: category(label); Labels: category(*label); y: numbers(y)");
    two.Loss(T::CrossEntropyLoss, "Kind", two.OnPin("a", T::Dense, "Kinds", {{"units", "3"}}), "Labels");
    two.Loss(T::MSELoss, "Error", two.After(two.OnPin("kind", T::Embedding, "Known", {{"num_embeddings", "3"}, {"embedding_dim", "4"}}), T::Dense, "Out", {{"units", "1"}}), "y");
    Check(!Compiled(two).HasErrors(), "an answer may be given to the prediction of another loss:" + Errors(Compiled(two)));
}

// The label's column, by whichever pin and for whatever its wire says.
void TestLabelPins() {
    const auto kinds = [](const std::string& pins) {
        Model m = On(pins);
        const int read = m.After(m.OnPin("text", T::Embedding, "Characters", kEmbedding), T::GlobalAvgPool, "Read");
        m.Loss(T::CrossEntropyLoss, "Kind", m.After(read, T::Dense, "Scores", {{"units", "3"}}), "Labels");
        return Train(Compiled(m), 2);
    };
    const Run one = kinds("text: text(t); Labels: category(*label)"), spare = kinds("spare: category(*label); text: text(t); Labels: category(*label)");
    Check(one.error.empty() && spare.error.empty() && !one.weights.empty() && one.weights == spare.weights && one.metrics.val_accuracy == spare.metrics.val_accuracy,
          "a second pin of the label that nothing is wired to changes nothing" + one.error + spare.error);

    // The label's pin is a loss's alone; the model may read its column by a pin of the column's name.
    const auto from_label = [](const std::string& in) {
        Model m = On("in: " + in + "; colour: category(colour)");
        m.Loss(T::CrossEntropyLoss, "Colour", m.After(m.OnPin("in", T::Embedding, "Known", {{"num_embeddings", "3"}, {"embedding_dim", "4"}}), T::Dense, "Out", {{"units", "2"}}), "colour");
        return m;
    };
    Refused(from_label("category(*label)"), "Known", "Wire Labels only to a loss", "the label's pin is a loss's alone");
    Check(!Compiled(from_label("category(label)")).HasErrors(), "its column may be read by its name" + Errors(Compiled(from_label("category(label)"))));

    // A label of numbers is learned as its loss reads it, whatever spare pin comes before its own.
    // Stored as whole numbers: the split keeps the shares of their ranges for such a
    // loss, and of every single one for a loss of classes.
    std::vector<std::optional<int64_t>> grades;
    for (int i = 0; i < kRows; ++i) grades.push_back(10 + 7 * i % 20);
    cyxwiz::DataRegistry::Instance().RegisterArrowTable(
        Set()->GetArrowTable()->AddColumn(0, arrow::field("grade", arrow::int64()), Whole(grades)).ValueOrDie(), "graded rows");
    const auto graded = [](const std::string& pins) {
        Model m = On(pins, {}, {{"label_column", "grade"}, {"dataset_name", "graded rows"}});
        const int hidden = m.Join({m.OnPin("a", T::Dense, "Of a", {{"units", "4"}}), m.OnPin("b", T::Dense, "Of b", {{"units", "4"}})});
        m.Loss(T::MSELoss, "Error", m.After(hidden, T::Dense, "Out", {{"units", "1"}}), "grade");
        return Train(Compiled(m), 2);
    };
    const Run alone = graded("a: numbers(a); b: numbers(b); grade: numbers(*label)"), beside = graded("spare: category(*label); a: numbers(a); b: numbers(b); grade: numbers(*label)");
    Check(alone.error.empty() && beside.error.empty() && !alone.weights.empty() && alone.weights == beside.weights && alone.validation == beside.validation,
          "a spare pin of the label as categories changes nothing for a loss of its numbers" + alone.error + beside.error);
}

// class_weight=balanced counts the classes of the label.
void TestBalancedWeights() {
    const auto graph = [](const std::string& kinds, const std::string& cities) {
        Model m = On("a: numbers(a, b); city: category(city); Labels: category(*label)");
        const int hidden = m.OnPin("a", T::Dense, "Hidden", {{"units", "6"}});
        m.Loss(T::CrossEntropyLoss, "Kind", m.After(hidden, T::Dense, "Kinds", {{"units", "3"}}), "Labels", {{"class_weight", kinds}});
        m.Loss(T::CrossEntropyLoss, "City", m.After(hidden, T::Dense, "Cities", {{"units", "3"}}), "city", {{"class_weight", cities}});
        return m;
    };
    const Run label = Train(Compiled(graph("balanced", "none")), 2);
    Check(label.error.empty(), "the label's classes are weighed by how often each comes" + label.error);
    Refused(graph("balanced", "balanced"), "City", "class weight", "the classes of another pin, which would get the label's weights");
    Refused(graph("none", "balanced"), "City", "class weight", "and where nothing counts them at all");

    Model two = On("a: numbers(a, b); text: text(t); Labels: category(*label)");
    const int hidden = two.OnPin("a", T::Dense, "Hidden", {{"units", "6"}}), read = two.After(two.OnPin("text", T::Embedding, "Characters", kEmbedding), T::GlobalAvgPool, "Read");
    two.Loss(T::CrossEntropyLoss, "One", two.After(hidden, T::Dense, "Ones", {{"units", "3"}}), "Labels");
    two.Loss(T::CrossEntropyLoss, "Two", two.After(read, T::Dense, "Twos", {{"units", "3"}}), "Labels", {{"class_weight", "balanced"}});
    const Run second = Train(Compiled(two), 2);
    Check(second.error.empty(), "a second loss of the label may ask for them alone" + second.error);
}

void TestRunTest() {
    const auto config = Compiled(TwoCategories());
    const Run run = Train(config, 12);
    if (!run.error.empty()) return Check(false, "the model to test trains" + run.error);
    const auto tested = [](const Run& run, const cyxwiz::TrainingConfiguration& now) {
        cyxwiz::TrainedRun trained;
        trained.config = run.executor->GetConfig();
        trained.labels = run.executor->GetLabelPolicy();
        std::string failure = cyxwiz::TrainedGraphChange(trained.config, now);
        if (!failure.empty()) return std::pair(failure, cyxwiz::TestingMetrics{});
        cyxwiz::TestExecutor tester(now, cyxwiz::ResolveRun(now, Data()).make_test);
        tester.SetModel(run.model);
        tester.SetTrainedRun(trained);
        try {
            tester.Test(9);
        } catch (const std::exception& e) {
            failure = e.what();
        }
        const auto metrics = tester.GetMetrics();
        if (failure.empty() && !metrics.is_complete) failure = metrics.status_message;
        return std::pair(failure, metrics);
    };
    const auto test = [&](const cyxwiz::TrainingConfiguration& now) { return tested(run, now); };
    const auto [failure, metrics] = test(config);
    Check(failure.empty() && std::abs(metrics.test_loss - run.metrics.test_loss) < 1e-5f, "Run Test reads the rows the run left out and finds its loss: " + std::to_string(metrics.test_loss) + ", the run " + std::to_string(run.metrics.test_loss) + " " + failure);
    Check(metrics.confusion_matrix.class_names == std::vector<std::string>{"cat", "dog", "owl"}, "with the label's names");
    Model other = TwoCategories();
    other.g.Node(other.g.loader).parameters[cyxwiz::kPinsParameter] = "a: numbers(a, y); city: category(city); colour: category(colour); Labels: category(*label)";
    Check(!test(Compiled(other)).first.empty(), "a graph whose pins read other columns than the model learned is refused: " + test(Compiled(other)).first);

    // The same pins and losses, wired the other way round.
    const auto answers = [](const std::string& first, const std::string& second) {
        Model m = On("a: numbers(a, b); city: category(city); kind: category(label)", {}, {{"label_column", ""}});
        const int hidden = m.OnPin("a", T::Dense, "Hidden", {{"units", "6"}});
        m.Loss(T::CrossEntropyLoss, "One", m.After(hidden, T::Dense, "Ones", {{"units", "3"}}), first);
        m.Loss(T::CrossEntropyLoss, "Two", m.After(hidden, T::Dense, "Twos", {{"units", "3"}}), second);
        return Compiled(m);
    };
    const auto learned = answers("city", "kind"), turned = answers("kind", "city");
    Check(!learned.HasErrors() && cyxwiz::TrainedGraphChange(learned, learned).empty(), "a graph that did not change is tested" + Errors(learned));
    const std::string swapped = cyxwiz::TrainedGraphChange(learned, turned);
    Check(Has(swapped, "'One ") && Has(swapped, "learned the pin 'city'"), "one whose losses read other pins than they learned is not: " + swapped);
    // Every number column, in a table that has them in another order.
    const auto table = Set()->GetArrowTable();
    auto& registry = cyxwiz::DataRegistry::Instance();
    std::vector<int> order;
    for (int i = table->num_columns(); i-- > 0;) order.push_back(i);
    registry.RegisterArrowTable(table->SelectColumns(order).ValueOrDie(), "other order");
    registry.RegisterArrowTable(table->Slice(0, 50), "other rows");
    const auto every = [](const std::string& set) {
        Model m = On("all: numbers(*); text: text(t); Labels: category(*label)", {}, {{"dataset_name", set}});
        const int read = m.After(m.OnPin("text", T::Embedding, "Characters", kEmbedding), T::GlobalAvgPool, "Read");
        m.Loss(T::CrossEntropyLoss, "Kind", m.After(m.Join({m.OnPin("all", T::Dense, "Hidden", {{"units", "6"}}), read}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
        return Compiled(m);
    };
    const Run reader = Train(every(kSet), 2);
    const auto fewer = tested(reader, every("other rows"));
    Check(reader.error.empty() && fewer.first.empty() && fewer.second.test_loss > 0.0f, "another table with the same columns is tested:" + reader.error + fewer.first);
    const std::string moved = tested(reader, every("other order")).first;
    Check(Has(moved, "'all'") && Has(moved, "'a'") && Has(moved, "order"), "one with its columns in another order is not read as if they were the model's: " + moved);

    // Another table, read whole: it need not have what only the Train rows are drawn by.
    Model weighed = TwoCategories();
    weighed.g.Node(weighed.g.loader).parameters["weight_column"] = "often";
    const auto drawn = Compiled(weighed);
    const Run taught = Train(drawn, 2);
    registry.RegisterArrowTable(table->RemoveColumn(table->schema()->GetFieldIndex("often")).ValueOrDie(), "without_weights");
    cyxwiz::TrainedRun trained;
    if (taught.executor) {
        trained.config = taught.executor->GetConfig();
        trained.labels = taught.executor->GetLabelPolicy();
    }
    std::string stopped = taught.error;
    size_t rows = 0;
    try {
        auto now = drawn;
        const auto role = cyxwiz::ArrowTestRole(registry.GetArrowDataset("without_weights"), "label", cyxwiz::TestDatasetScope::EntireProvidedDataset)(now, 9, &trained, {});
        while (role.rows && !role.rows->IsEpochComplete()) rows += role.rows->GetNextBatch().size;
    } catch (const std::exception& e) {
        stopped += e.what();
    }
    Check(stopped.empty() && rows == static_cast<size_t>(kRows), "a table without the Weight column is tested whole, every row once: " + std::to_string(rows) + " " + stopped);
}

void TestShown() {
    // The screens read what the run reads.
    const Model m = PictureWithText();
    const auto config = Compiled(m);
    const auto source = cyxwiz::MakeBatchPreviewSource({config, m.g.nodes, m.g.links, {}, {}, {}});
    std::string why;
    cyxwiz::batch_view::PreviewBatch batch;
    const auto never = [] { return false; };
    if (!source->Open(never, why) || !source->Read(0, true, batch, never, why)) return Check(false, "a batch is shown: " + why);
    const size_t row = static_cast<size_t>(batch.row_ids.at(0));
    Check(batch.rows == 9 && batch.parts.size() == 3 && batch.parts[1].name == "text" && batch.parts[1].cells[0].text == std::string(2 + row % 4, static_cast<char>('a' + row % 3)),
          "See a batch shows a part a pin, a text as the table holds it");
    Check(batch.parts[2].cells[0].text == std::vector<std::string>{"cat", "dog", "owl"}[row % 3], "and the label by its name: " + batch.parts[2].cells[0].text);

    auto sampled = config;
    sampled.loader.rows_per_class = 4;  // how batches are drawn says nothing of one row
    cyxwiz::DebugSampleRequest request;
    request.index = 4;
    request.nodes = &m.g.nodes;
    request.links = &m.g.links;
    const auto sample = cyxwiz::MakeDebugSample(sampled, request);
    Check(sample.ok() && sample.named_sample && sample.named_sample->FindField("text") && sample.named_sample->FindField("text")->values.Shape() == std::vector<size_t>{1, 2},
          "Local Debug runs the row that was picked: " + sample.description + sample.unavailable);
}

void TestExport() {
    Model m = TwoSounds();
    std::string error;
    const std::string code = cyxwiz::ExportGraphCodeChecked(m.g.nodes, m.g.links, cyxwiz::CodeFramework::PyTorch, error);
    Check(error.empty() && Has(code, "def forward(self, left_ear, right_ear"), "the PyTorch script's forward takes the pins, by names Python can read " + error);
    Check(!Has(code, "left ear") || Has(code, "# "), "a space in a pin's name stays out of its code");
    Check(cyxwiz::ExportPartNames({"text", "text lengths"}) == std::vector<std::string>{"text", "pin_text_lengths"}, "nor is a pin called as another's lengths are");

    // The forward gives values to names of its own, and a pin's is read again after them.
    Model named = On("mean: text(t); count: numbers(a, b); v5: numbers(a); v6: numbers(b); Labels: category(*label)");
    const int words = named.After(named.OnPin("mean", T::Embedding, "Characters", kEmbedding), T::GlobalAvgPool, "Read");
    int join = words;
    for (const char* pin : {"count", "v5", "v6"}) join = named.Join({join, named.OnPin(pin, T::Dense, std::string("On ") + pin, {{"units", "4"}})});
    named.Loss(T::CrossEntropyLoss, "Kind", named.After(join, T::Dense, "Scores", {{"units", "3"}}), "Labels");
    const std::string script = cyxwiz::ExportGraphCodeChecked(named.g.nodes, named.g.links, cyxwiz::CodeFramework::PyTorch, error);
    std::istringstream lines(script);
    std::string line, taken;
    std::vector<std::string> given;
    size_t given_values = 0;
    while (std::getline(lines, line)) {
        if (const size_t at = line.find("def forward(self, "); at != std::string::npos && Has(line, "count")) {
            std::istringstream parts(line.substr(at + 18, line.rfind(')') - at - 18));
            for (std::string part; std::getline(parts, part, ',');) given.push_back(part.substr(part.find_first_not_of(' ')));
        } else if (!given.empty() && !line.empty() && line.compare(0, 8, "        ") != 0) {
            break;
        } else if (const size_t is = line.find(" = "); !given.empty() && is != std::string::npos && is > 8) {
            ++given_values;
            if (std::find(given.begin(), given.end(), line.substr(8, is - 8)) != given.end()) taken += " " + line.substr(8, is - 8);
        }
    }
    Check(error.empty() && given.size() == 4 && given_values > 4 && taken.empty(), "no line of the forward takes the name of a pin:" + taken + " " + error);
    error.clear();
    const std::string text = cyxwiz::ExportGraphCodeChecked(PictureWithText().g.nodes, PictureWithText().g.links, cyxwiz::CodeFramework::PyTorch, error);
    Check(error.empty() && Has(text, "def forward(self, picture, text"), "a picture with its text " + error);
}

// What the rows of a pin are is kept for the next Compile, and never given for
// another question than the one it answers.
void TestKeptFormats() {
    Model m = On("all: numbers(*); text: text(t); Labels: category(*label)");
    const int read = m.After(m.OnPin("text", T::Embedding, "Characters", kEmbedding), T::GlobalAvgPool, "Read");
    m.Loss(T::CrossEntropyLoss, "Kind", m.After(m.Join({m.OnPin("all", T::Dense, "Hidden", {{"units", "6"}}), read}), T::Dense, "Scores", {{"units", "3"}}), "Labels");
    const auto config = Compiled(m);
    const auto table = Set()->GetArrowTable();
    const auto formats = cyxwiz::PinFormatsOf(config, table, "label");
    if (config.HasErrors() || !formats->problem.empty() || !formats->pins[0]) return Check(false, "the formats of a compiled graph are known" + Errors(config) + formats->problem);
    using Config = cyxwiz::TrainingConfiguration;
    const std::vector<std::pair<std::string, std::function<void(Config&)>>> changes = {
        {"another seed of the split", [](Config& c) { ++c.split_seed; }},
        {"other shares", [](Config& c) { c.train_ratio = 0.5f, c.val_ratio = 0.3f; }},
        {"rows as they come", [](Config& c) { c.dataset_roles.policy.shuffle = false; }},
        {"not by the label", [](Config& c) { c.stratified = false; }},
        {"whole classes", [](Config& c) { c.dataset_roles.policy.whole_classes = true; }},
        {"a column kept out", [](Config& c) { c.excluded_feature_columns.push_back("a"); }},
        {"a column read as another type", [](Config& c) { c.loader_pins.column_types["a"] = cyxwiz::kCategoryType; }},
        {"another event", [](Config& c) { c.target.event_column = "often"; }},
        {"a pin cut", [](Config& c) { c.loader_pins.pins[1].cut_after = 2; }},
        {"a pin no longer wired", [](Config& c) { c.fields[1].role = cyxwiz::FieldRole::Unwired; }},
        {"a loss of numbers", [](Config& c) { c.losses[0].continuous = true; }},
        {"the loss of another plugin", [](Config& c) { c.losses[0].extension_type_id = "another.loss"; }},
        {"a loss of another pin", [](Config& c) { c.losses[0].target_part = "all"; }},
    };
    std::string mixed;
    for (const auto& [name, change] : changes) {
        Config other = config;
        change(other);
        if (cyxwiz::PinFormatsOf(other, table, "label") == formats) mixed += " " + name + ";";
        if (cyxwiz::PinFormatsOf(config, table, "label") != formats) mixed += " the first again after " + name + ";";
    }
    if (cyxwiz::PinFormatsOf(config, table->Slice(0), "label") == formats) mixed += " another table;";
    Config without_a = config, without_b = config;
    without_a.excluded_feature_columns.push_back("a");
    without_b.excluded_feature_columns.push_back("b");
    if (cyxwiz::PinFormatsOf(without_a, table, "label") == cyxwiz::PinFormatsOf(without_b, table, "label")) mixed += " another column kept out;";
    Config elsewhere = config;
    elsewhere.loader_pins.folder = "elsewhere";
    if (cyxwiz::PinFormatsOf(elsewhere, table, "label") == cyxwiz::PinFormatsOf(config, table, "label")) mixed += " another folder for its files;";
    Check(mixed.empty(), "one graph's formats are not taken for another's:" + mixed);

    // Tables that come and go at one place in memory.
    bool own = true;
    for (int i = 0; i < 40; ++i) {
        auto wide = table;
        for (int more = 0; more < 1 + i % 3; ++more)
            wide = wide->AddColumn(0, arrow::field("more" + std::to_string(more), arrow::float64()), wide->GetColumnByName("a")).ValueOrDie();
        const auto of = cyxwiz::PinFormatsOf(config, wide, "label");
        own = own && of->pins[0] && of->pins[0]->row == std::vector<size_t>{formats->pins[0]->row[0] + static_cast<size_t>(1 + i % 3)};
    }
    Check(own, "nor are those of a table that is gone");
}

// Cells no step fills in and no offer of Train names: Compile says them.
void TestEmptyCells() {
    Model m = PictureWithText();
    m.g.Node(m.g.loader).parameters[cyxwiz::kPinsParameter] = "picture: tile(p); text: text(note); Labels: category(*label)";
    Refused(m, "Loader", "missing values (empty cells or NaN), which training does not use: feature 'note' ", "a text column with empty cells");

    std::vector<std::optional<double>> numbers(kRows, 1.0);
    std::vector<std::optional<std::string>> texts(kRows, "ab");
    const auto problem_of = [&](const std::string& pins, const std::string& wired) {
        Model of = On(pins);
        const int read = wired == "x" ? of.OnPin("x", T::Dense, "Hidden", {{"units", "2"}}) : of.After(of.OnPin("t", T::Embedding, "Characters", kEmbedding), T::GlobalAvgPool, "Read");
        of.Loss(T::MSELoss, "Error", of.After(read, T::Dense, "Out", {{"units", "1"}}), "y");
        const auto compiled = Compiled(of);
        const auto table = TableOf({{"a", Reals(numbers)}, {"t", Texts(texts)}, {"y", Reals(std::vector<std::optional<double>>(kRows, 0.5))}, {"label", Texts(std::vector<std::optional<std::string>>(kRows, "cat"))}});
        return Errors(compiled) + cyxwiz::PinFormatsOf(compiled, table, "label")->problem;
    };
    numbers[3] = std::nullopt;
    Check(problem_of("x: numbers(a); y: numbers(y)", "x").empty(), "empty numbers are left to the offer of Train, which fills them: " + problem_of("x: numbers(a); y: numbers(y)", "x"));
    texts[4] = "  ";
    const std::string spaces = problem_of("t: text(t); y: numbers(y)", "t");
    Check(Has(spaces, "Pin 't': 1 row holds nothing to read") && Has(spaces, "first row 4"), "a text of spaces alone is refused before the run: " + spaces);
}

void TestRefusals() {
    const auto with = [](Model m, const std::string& pins) {
        m.g.Node(m.g.loader).parameters[cyxwiz::kPinsParameter] = pins;
        return m;
    };
    Refused(with(PictureWithText(), "picture: tile(p); text: text(gone); Labels: category(*label)"), "Loader", "'gone'", "a wired pin whose column is gone");
    Refused(with(PictureWithText(), "picture: tile(p); text: text(a); Labels: category(*label)"), "Loader", "Text reads texts", "a text read from numbers");
    Refused(with(PictureWithText(), "picture: numbers(t); text: text(t); Labels: category(*label)"), "Loader", "holds 'a", "numbers read from words");
    Refused(with(PictureWithText(), "picture: point_cloud(p); text: text(t); Labels: category(*label)"), "Loader", "plugin", "a type whose plugin is not there");
    const std::string unread = Errors(Compiled(with(PictureWithText(), "picture: sound(p); text: text(t); Labels: category(*label)")));
    Check(Has(unread, "[Loader] The pin 'picture' of 'Loader': it gives sounds, and nothing says what is read of them"), "a pin of sounds without a node that says what is read of them:" + unread);
    Refused(with(PictureWithText(), "picture: tile(p); text: text(t) as=float32; Labels: category(*label)"), "Loader", "float32", "a type stored as what it cannot be");

    // Rows that cannot join: a number a character, and there are not as many.
    Refused(ListAsAnswer("left"), "Loader", "row", "an answer a step for another number of steps than the model gives");

    // A pin into a place that cannot take its shape.
    Model small = PictureWithText();
    for (auto& node : small.g.nodes)
        if (node.name == "Characters") node.parameters["num_embeddings"] = "4";
    Refused(small, "Characters", "num_embeddings", "a text with more different characters than the Embedding has rows");
    Model wide = TwoCategories();
    for (auto& node : wide.g.nodes)
        if (node.name == "Colours") node.parameters["units"] = "1";
    Check(Has(Errors(Compiled(wide)), "learns the 2 values of the pin 'colour', and the model gives 1"), "a category with more values than the model has answers:" + Errors(Compiled(wide)));
    Model flat = On("text: number_list(d); y: numbers(y)");
    flat.Loss(T::MSELoss, "Error", flat.OnPin("text", T::Dense, "Out", {{"units", "1"}}), "y");
    Refused(flat, "Out", "needs rows of one length", "rows of their own lengths into a Dense");

    // An operation over the steps, which reads what fills the shorter rows up, and two that do not.
    const auto ended_by = [](T type, const Params& params) {
        Model m = On("text: text(t); y: numbers(y)");
        const int read = m.After(m.OnPin("text", T::Embedding, "Characters", kEmbedding), type, "Middle", params);
        m.Loss(T::MSELoss, "Error", m.After(read, T::Dense, "Out", {{"units", "1"}}), "y");
        return Compiled(m);
    };
    const auto warned = [](const cyxwiz::TrainingConfiguration& config) {
        return std::count_if(config.issues.begin(), config.issues.end(), [](const auto& issue) {
            return issue.level == cyxwiz::IssueLevel::Warning && issue.node_name == "Middle" && Has(issue.message, "also reads the steps that fill up the shorter rows of the pin 'text'");
        });
    };
    const auto mean = ended_by(T::TensorMean, {{"dim", "0"}});
    const Run averaged = Train(mean, 1);
    Check(!mean.HasErrors() && warned(mean) == 1 && averaged.error.empty() && averaged.losses.size() == 1, "a Tensor Mean over the steps trains, and a warning says what it reads" + Errors(mean) + averaged.error);
    const auto pool = ended_by(T::GlobalAvgPool, {}), first = ended_by(T::TensorIndexSelect, {{"dim", "0"}, {"indices", "0"}}), second = ended_by(T::TensorIndexSelect, {{"dim", "0"}, {"indices", "1"}});
    Check(!pool.HasErrors() && !first.HasErrors() && warned(pool) == 0 && warned(first) == 0 && warned(second) == 1,
          "none of a pool or of the first step, which every row has" + Errors(pool) + Errors(first));

    // Shares of a label that is not there.
    Model shares = ListAsInput();
    shares.g.Node(shares.data).parameters["label_column"] = "";
    const auto as_one = Compiled(shares);
    Check(!as_one.HasErrors() && !as_one.stratified && std::any_of(as_one.issues.begin(), as_one.issues.end(), [](const auto& issue) { return Has(issue.message, "the data has no Label column"); }),
          "a stratified split without a label divides the rows as they come, and says so" + Errors(as_one));

    // A loss and what its pin gives.
    Model numbers = TwoCategories();
    numbers.g.Node(numbers.g.loader).parameters[cyxwiz::kPinsParameter] = "a: numbers(a, b); city: category(city); colour: numbers(y); Labels: category(*label)";
    Refused(numbers, "Colour", "Category", "classes learned from numbers");
    Model names = TwoSounds();
    names.g.Node(names.g.loader).parameters[cyxwiz::kPinsParameter] = "left ear: wave(left); right ear: wave(right); y: category(city)";
    Refused(names, "Error", "Numbers", "numbers learned from a category");
    Model copy = ListAsInput();
    copy.g.links.erase(std::remove_if(copy.g.links.begin(), copy.g.links.end(), [&](const auto& link) { return link.from_pin == copy.g.PinId(copy.g.loader, "y", false); }), copy.g.links.end());
    for (const auto& node : copy.g.nodes)
        if (node.name == "Error") {
            copy.g.Field("list", node.id, 1);
            break;
        }
    Check(Has(Errors(Compiled(copy)), "these have a length of their own"), "an answer the model is given:" + Errors(Compiled(copy)));
}

void TestLoaderSettings() {
    // Balancing and rows per class read the classes of a pin, wired or not.
    Model m = On("a: numbers(a, b); colour: category(colour); y: numbers(y)", {{"rows_per_class", "4"}, {"batch_size", "8"}}, {{"label_column", ""}});
    m.Loss(T::MSELoss, "Error", m.OnPin("a", T::Dense, "Out", {{"units", "1"}}), "y");
    const auto config = Compiled(m);
    const Run run = Train(config, 2);
    Check(!config.HasErrors() && run.error.empty() && run.losses.size() == 2, "Rows per class takes its classes from a category pin nothing is wired to" + Errors(config) + run.error);
    Model none = On("a: numbers(a, b); y: numbers(y); text: text(t)", {{"rows_per_class", "4"}, {"batch_size", "8"}}, {{"label_column", ""}});
    none.Loss(T::MSELoss, "Error", none.OnPin("a", T::Dense, "Out", {{"units", "1"}}), "y");
    Refused(none, "Loader", "no pin gives a class", "and is refused when there is none");
    // Of two such pins the label's, wherever it stands.
    Model two = On("a: numbers(a, b); colour: category(colour); kind: category(*label); y: numbers(y)", {{"rows_per_class", "4"}, {"batch_size", "8"}});
    two.Loss(T::MSELoss, "Error", two.OnPin("a", T::Dense, "Out", {{"units", "1"}}), "y");
    const auto by_label = Compiled(two);
    std::shared_ptr<const cyxwiz::LabelPolicy> none_read;
    const auto grouped = cyxwiz::MakePinsBatcher(by_label, Set()->GetArrowTable(), "label", 8, none_read);
    grouped->PrepareFittedSteps({}, true);
    grouped->BeginEpoch(3);
    bool fours = !by_label.HasErrors() && grouped->GetNumBatches() > 0;
    while (!grouped->IsEpochComplete()) {
        std::array<int, 3> of_kind{};
        for (const auto row : grouped->GetNextBatch().row_ids) ++of_kind[static_cast<size_t>(row % 3)];
        fours = fours && std::all_of(of_kind.begin(), of_kind.end(), [](int rows) { return rows == 0 || rows == 4; });
    }
    Check(fours, "and of two category pins nothing is wired to, from the label's" + Errors(by_label));
    // The Weight column says how often a row is drawn, and is in no pin of every column.
    Model weighed = On("all: numbers(*); text: text(t)", {{"weight_column", "often"}});
    weighed.Loss(T::MSELoss, "Error", weighed.After(weighed.OnPin("text", T::Embedding, "Characters", kEmbedding), T::GlobalAvgPool, "Read", {}), "all");
    for (auto& node : weighed.g.nodes)
        if (node.name == "Characters") node.parameters["embedding_dim"] = "3";
    const auto drawn = Compiled(weighed);
    if (drawn.HasErrors()) return Check(false, "a Weight column beside pins compiles:" + Errors(drawn));
    std::shared_ptr<const cyxwiz::LabelPolicy> labels;
    const auto batches = cyxwiz::MakePinsBatcher(drawn, Set()->GetArrowTable(), "label", 9, labels);
    batches->BeginEpoch(3);
    bool left_out = true;
    size_t rows = 0;
    for (size_t b = 0; b < batches->GetNumBatches(); ++b)
        for (const auto row : batches->GetNextBatch().row_ids) {
            left_out = left_out && row % 3 != 2;
            ++rows;
        }
    Check(left_out && rows == 36 && drawn.fields.at(0).sample_shape == std::vector<size_t>{3}, "a row of weight 0 is never drawn, and the Weight column is no part of a batch");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_pins_training")) return 1;
    const fs::path work = fs::temp_directory_path() / ("cyxwiz_pins_training_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(work);
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        RegisterTypes();
        cyxwiz::DataRegistry::Instance().RegisterArrowTable(Rows(), kSet);
        TestCompiled();
        TestDataAndLabels();
        TestTrains();
        TestTokenizer();
        TestNormalize();
        TestRowsAsTheTables();
        TestAnswerAsInput();
        TestLabelPins();
        TestBalancedWeights();
        TestResume(work);
        TestRunTest();
        TestShown();
        TestKeptFormats();
        TestExport();
        TestEmptyCells();
        TestRefusals();
        TestLoaderSettings();
    } catch (const std::exception& e) {
        Check(false, std::string("stopped by: ") + e.what());
    }
    std::error_code ignored;
    fs::remove_all(work, ignored);
    std::printf(failures == 0 ? "All tests passed\n" : "%d tests failed\n", failures);
    return failures == 0 ? 0 : 1;
}
