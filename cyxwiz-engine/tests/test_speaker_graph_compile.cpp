// A graph that tells people apart, compiled as the Studio compiles it
// (TOFIX251 251.21e): Attentive Pool, Cosine Dense, Angular Margin Loss, a Data
// Split of whole classes and Pair Metrics on a layer in the middle.
//
// What a right graph compiles to: the Cosine Dense's outputs are the Train
// people, counted from the recordings by the split training makes; the loss
// takes the Cosine Dense's scale; the side nodes read the layer they are wired
// to; Compile says how many people and recordings each part has. The same
// after the graph is saved and loaded, and for a table in memory and on disk.
// What cannot work is refused by words that name the node and the way out: each
// refusal is asked for here by its text.
// No model trains here (test_speaker_graph_training.cpp).

#include "speaker_graph_test_util.h"

#include "../src/core/class_part_counts.h"
#include "../src/core/code_export.h"
#include "../src/core/data_registry.h"
#include "../src/core/dataset_partitions.h"
#include "../src/core/graph_document.h"
#include "../src/core/label_policy.h"
#include "../src/core/parquet_backed_dataset.h"
#include "../src/core/speaker_layers.h"
#include "../src/gui/loaders/data_loader.h"

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <parquet/arrow/writer.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace cyxwiz;
using namespace cyxwiz::test::speaker_graph;
using cyxwiz::test::audio_graph::Compile;
using cyxwiz::test::audio_graph::ErrorsOf;
using cyxwiz::test::audio_graph::Has;

namespace {

int failures = 0;

void Check(bool condition, const std::string& what) {
    if (condition) return;
    ++failures;
    std::cout << "FAIL: " << what << "\n";
}

// A set of 12 people with 6 recordings each: 6 / 3 / 3 people.
constexpr const char* kVoices = "speaker_compile_voices";

std::string TextOf(const TrainingConfiguration& config, IssueLevel level) {
    std::string text;
    for (const auto& issue : config.issues)
        if (issue.level == level) text += "[" + issue.node_name + "] " + issue.message + "; ";
    return text;
}

// The graph is refused, on `node`, with exactly these words among them.
void Refused(const Graph& g, const std::string& node, const std::string& words, bool allow_unloaded = false) {
    const auto config = GraphCompiler{}.Compile(g.nodes, g.links, allow_unloaded);
    const std::string errors = TextOf(config, IssueLevel::Error);
    Check(!config.is_valid && Has(errors, "[" + node + "] " + words + "; "),
          "refused with: " + words + "\n      it says: " + (errors.empty() ? "nothing" : errors));
}

void CheckRightGraph() {
    SpeakerGraph s(kVoices, {.cosine = {{kCosineScaleParameter, "24"}}});
    const auto config = Compile(s.g);
    Check(config.is_valid && !config.HasErrors(), "the speaker graph compiles: " + ErrorsOf(config));
    if (!config.is_valid) return;
    Check(config.output_size == 6 && config.layers.back().type == T::CosineDense && config.layers.back().units == 6 &&
              config.layers.back().output_shape == std::vector<size_t>{6},
          "one output for each of the 6 people in Train, not for the 12 of the set");
    const auto pool = std::find_if(config.layers.begin(), config.layers.end(),
                                   [](const CompiledLayer& layer) { return layer.type == T::AttentivePool; });
    Check(pool != config.layers.end() && pool->input_shape.size() == 2 && pool->input_shape[1] == 16 &&
              pool->output_shape == std::vector<size_t>{32},
          "the Attentive Pool turns [steps, 16] into 32 numbers");
    Check(config.loss_type == T::AngularMarginLoss && config.loss_params.count(kMarginScaleParameter) &&
              config.loss_params.at(kMarginScaleParameter) == "24",
          "the loss takes the Cosine Dense's scale");
    Check(config.pair_metrics && config.pair_every_pair && config.pair_cosine && config.pair_metrics_node_id == s.pairs &&
              config.embedding_node_id == s.voice && config.embedding_layer == "Voice" && config.embedding_size == 8,
          "Pair Metrics reads the Dense in the middle of the graph");
    Check(!config.metric_learning_graph.detected, "a side node does not make a model a metric-learning one");
    Check(config.dataset_roles.policy.whole_classes && config.dataset_roles.manifest.whole_classes &&
              !config.dataset_roles.policy.stratified,
          "the split is by whole classes, not stratified");
    const auto& counts = config.class_parts;
    Check(counts && counts->known && counts->recordings && counts->classes == 12 &&
              counts->classes_in == std::array<size_t, 3>{6, 3, 3} && counts->rows == std::array<size_t, 3>{36, 18, 18},
          "the parts' people and recordings are counted");
    Check(Has(TextOf(config, IssueLevel::Info),
              "[Split] Whole classes: 6 / 3 / 3 people and 36 / 18 / 18 recordings in Train / Validation / Test (seed " +
                  std::to_string(config.split_seed) + ").; "),
          "Compile says what each part holds: " + TextOf(config, IssueLevel::Info));
    Check(Has(TextOf(config, IssueLevel::Warning),
              "[Split] Train has 6 people. A model that learns from fewer than about 100 knows these people, not people in "
              "general: expect it to do worse on new ones, or add more; "),
          "Compile warns of few people: " + TextOf(config, IssueLevel::Warning));

    // Another seed: other people in Train, as many. The counts follow the ratios.
    s.g.Node(s.split).parameters["train_ratio"] = "0.75";
    s.g.Node(s.split).parameters["val_ratio"] = "0.25";
    s.g.Node(s.split).parameters["test_ratio"] = "0";
    const auto two_parts = Compile(s.g);
    Check(two_parts.is_valid && two_parts.output_size == 9, "three quarters of 12 people are 9: " + ErrorsOf(two_parts));
}

// Saved as a file and loaded: the same graph for the run.
void CheckSavedGraph() {
    SpeakerGraph s(kVoices, {.pool = {{kAttentionContextParameter, "false"}},
                             .cosine = {{kCosineScaleParameter, "18"}},
                             .margin = {{kMarginParameter, "0.35"}, {kMarginGrowParameter, "7"}}});
    GraphDocument loaded;
    std::string error;
    const bool parsed = ParseGraphDocument(s.Saved(), loaded, error);
    Check(parsed && loaded.nodes.size() == s.g.nodes.size() && loaded.links.size() == s.g.links.size(),
          "the saved graph loads whole: " + error);
    if (!parsed) return;
    Graph g;
    g.nodes = loaded.nodes;
    g.links = loaded.links;
    const auto before = Compile(s.g), after = Compile(g);
    Check(after.is_valid && after.layers.size() == before.layers.size() && after.output_size == before.output_size &&
              after.loss_type == T::AngularMarginLoss && after.loss_params == before.loss_params &&
              after.pair_every_pair && after.pair_cosine && after.embedding_layer == "Voice" &&
              after.dataset_roles.policy.whole_classes,
          "the loaded graph compiles to the same run: " + ErrorsOf(after));
    for (size_t i = 0; i < before.layers.size() && i < after.layers.size(); ++i)
        Check(after.layers[i].type == before.layers[i].type && after.layers[i].parameters == before.layers[i].parameters &&
                  after.layers[i].output_shape == before.layers[i].output_shape,
              "the loaded graph's layer '" + before.layers[i].name + "' is the saved one");
    // A Pair Metrics node saved before its two settings means what it meant.
    for (auto& node : g.nodes)
        if (node.type == T::PairMetrics) {
            node.parameters.erase(kPairsParameter);
            node.parameters.erase(kCompareParameter);
        }
        else if (node.type == T::DataSplit) node.parameters.erase(kSplitPartsOfParameter);
    const auto old = Compile(g);
    Check(old.is_valid && old.pair_metrics && !old.pair_every_pair && !old.pair_cosine && !old.dataset_roles.policy.whole_classes,
          "an older graph's Pair Metrics and Data Split are as they were: " + ErrorsOf(old));
}

// Parts made of rows: every person is in every part, and the equal error rate
// still judges the run when Pair Metrics compares every pair.
void CheckPartsOfRows() {
    SpeakerGraph s(kVoices, {.split = {{kSplitPartsOfParameter, kSplitPartsOfRows}}});
    const auto config = Compile(s.g);
    Check(config.is_valid && config.output_size == 12 && !config.dataset_roles.policy.whole_classes,
          "parts made of rows: one output for each of the 12 people: " + ErrorsOf(config));
    const auto without = Compile(SpeakerGraph(kVoices, {.split = {{kSplitPartsOfParameter, kSplitPartsOfRows}},
                                                        .pair_metrics = false}).g);
    Check(without.is_valid && !without.pair_metrics, "and no Pair Metrics node is needed: " + ErrorsOf(without));
}

void CheckLayerRefusals() {
    SpeakerGraph pooled(kVoices, {.pool = {{kAttentionSizeParameter, "0"}}});
    Refused(pooled.g, "Pool", "'Pool': Attention size must be a whole number from 1, not '0'");

    SpeakerGraph twice(kVoices);
    const int second = twice.g.Add(T::AttentivePool, "Second pool");
    twice.g.Link(twice.voice, second);
    twice.Relink(second, twice.people);
    Refused(twice.g, "Second pool",
            "'Second pool' pools steps over time, [steps, channels], and gets [8]: put it after a Conv1D or a recurrent "
            "layer that returns its sequences, or on audio features");

    // The Dense after the pool gone, and the pool too: steps reach the Cosine Dense.
    SpeakerGraph steps(kVoices);
    const int recurrent = steps.g.Add(T::GRU, "Every step", {{"hidden_size", "5"}, {"return_sequences", "true"}});
    steps.g.Link(steps.conv, recurrent);
    steps.Relink(recurrent, steps.people);
    const auto config = Compile(steps.g);
    Check(!config.is_valid && Has(ErrorsOf(config), "[People] 'People' reads one row of numbers per sample and gets [") &&
              Has(ErrorsOf(config), "]: end the steps first with an Attentive Pool or a Global Avg Pool, or put a Flatten "
                                    "before it; "),
          "steps into a Cosine Dense: " + ErrorsOf(config));

    Refused(SpeakerGraph(kVoices, {.cosine = {{kCosineScaleParameter, "0"}}}).g, "People", "'People': Scale must be above 0");
    Refused(SpeakerGraph(kVoices, {.cosine = {{kCosineClassesParameter, kCosineClassesTyped}, {kCosineClassCountParameter, "4"}}}).g,
            "People",
            "'People' has 4 classes typed, and Train has 6 people: set Classes to One for each Train class, or type 6");
    const auto typed = Compile(SpeakerGraph(kVoices, {.cosine = {{kCosineClassesParameter, kCosineClassesTyped},
                                                                {kCosineClassCountParameter, "6"}}}).g);
    Check(typed.is_valid && typed.output_size == 6, "the right number typed: " + ErrorsOf(typed));
    Refused(SpeakerGraph("speaker_compile_nothing").g, "People",
            "'People' has one output for each Train class, and they cannot be counted: 'speaker_compile_nothing' is not "
            "loaded (open the Data Input and click Apply). Set Classes to Typed to type their number",
            /*allow_unloaded=*/true);

    SpeakerGraph plain(kVoices);
    const int dense = plain.g.Add(T::Dense, "Scores", {{"units", "6"}});
    plain.g.Link(plain.voice, dense);
    plain.Relink(dense, plain.loss);
    Refused(plain.g, "Margin",
            "'Margin' needs a Cosine Dense before it, which says how well the direction of the numbers fits each class and "
            "gives the scale; 'Scores' feeds it. Put a Cosine Dense between them (or in its place), or use Cross Entropy");
    Refused(SpeakerGraph(kVoices, {.margin = {{kMarginParameter, "1.6"}}}).g, "Margin",
            "'Margin': Margin must be from 0 up to 1.57 (90 degrees)");
    Refused(SpeakerGraph(kVoices, {.margin = {{kMarginGrowParameter, "2.5"}}}).g, "Margin",
            "'Margin': Grow over (epochs) must be a whole number from 0, not '2.5'");
}

// Cross Entropy on a Dense of `units` in place of the Cosine Dense and its loss.
SpeakerGraph CrossEntropyGraph(const std::string& units, const Settings& settings = {}) {
    SpeakerGraph s(kVoices, settings);
    const int dense = s.g.Add(T::Dense, "Scores", {{"units", units}});
    s.g.Link(s.voice, dense);
    s.Unlink(s.people);
    std::erase_if(s.g.links, [&](const ::gui::NodeLink& link) { return link.from_node == s.people || link.to_node == s.loss; });
    std::erase_if(s.g.nodes, [&](const ::gui::MLNode& node) { return node.id == s.people || node.id == s.loss; });
    s.loss = s.g.Add(T::CrossEntropyLoss, "Entropy");
    s.g.Link(dense, s.loss);
    s.g.Link(s.loader, s.loss, 1, 1);
    s.Relink(s.loss, s.adam);
    return s;
}

void CheckWholeClassRefusals(const fs::path& root) {
    const std::string head = "'Split' keeps whole classes apart, ";
    const std::string judge = head + "so Validation and Test hold classes the model has no output for, and nothing here "
                                     "would judge the run: ";
    Refused(SpeakerGraph(kVoices, {.pair_metrics = false}).g, "Split",
            judge + "add a Pair Metrics node over every pair of the part, on the layer before the class outputs, or set "
                    "Parts are made of to Rows");
    Refused(SpeakerGraph(kVoices, {.pairs = {{kPairsParameter, kPairsWithinBatch}}}).g, "Split",
            judge + "set the Pair Metrics node's Pairs to Every pair of the part, or set Parts are made of to Rows");

    Refused(CrossEntropyGraph("12").g, "Split",
            head + "so the model learns the 6 people in Train, and it has 12 class outputs: give the last layer 6, or use a "
                   "Cosine Dense, which counts them");
    const auto six = Compile(CrossEntropyGraph("6").g);
    Check(six.is_valid && six.output_size == 6 && six.pair_every_pair,
          "Cross Entropy over the 6 people in Train compiles too: " + ErrorsOf(six));

    // A loss that reads a value per row.
    auto values = CrossEntropyGraph("1");
    std::erase_if(values.g.links, [&](const ::gui::NodeLink& link) { return link.from_node == values.loss || link.to_node == values.loss; });
    const int scores = values.g.nodes.at(values.g.nodes.size() - 2).id;
    const int squares = values.g.Add(T::MSELoss, "Squares");
    values.g.Link(scores, squares);
    values.g.Link(values.loader, squares, 1, 1);
    values.Relink(squares, values.adam);
    std::erase_if(values.g.nodes, [&](const ::gui::MLNode& node) { return node.id == values.loss; });
    Refused(values.g, "Split",
            head + "and the loss does not read one class per row: set Parts are made of to Rows, or train with a class loss "
                   "(Angular Margin Loss, Cross Entropy)");

    // Images whose classes the training mixes.
    {
        Graph images;
        const int data = images.Add(T::DataInput, "Images", {{"file_category", "image"}, {"dataset_name", "speaker_compile_images"},
                                                             {"folder_path", "images"}, {"image_layout", "0"}});
        const int split = images.Add(T::DataSplit, "Split", {{kSplitPartsOfParameter, kSplitPartsOfClasses}});
        const int loader = images.Add(T::DataLoader, "Loader");
        const int mix = images.Add(T::AdvancedAugment, "CutMix", {{"method", "cutmix"}, {"alpha", "0.4"}, {"probability", "1"}});
        const int flat = images.Add(T::Flatten, "Flatten");
        const int dense = images.Add(T::Dense, "Scores", {{"units", "4"}});
        const int entropy = images.Add(T::CrossEntropyLoss, "Entropy");
        const int adam = images.Add(T::Adam, "Adam");
        int last = data;
        for (const int next : {split, loader, mix, flat, dense, entropy, adam}) {
            images.Link(last, next);
            last = next;
        }
        images.Link(loader, entropy, 1, 1);
        Refused(images, "Split",
                head + "and mixup and cutmix mix the classes of two images: turn the mixing off, or set Parts are made of to Rows",
                /*allow_unloaded=*/true);
    }

    // A Validation set of its own.
    SpeakerGraph supplied(kVoices);
    const int other = supplied.g.Add(T::DataInput, "Other recordings", {{"file_category", "audio"}, {"dataset_name", kVoices},
                                                                        {"data_loaded", "true"}, {"configured", "true"}});
    supplied.g.Link(other, supplied.split, 0, 1);
    Refused(supplied.g, "Split",
            head + "so it makes Validation itself, of classes that are not in Train: unlink its Validation Dataset input, or "
                   "set Parts are made of to Rows");

    // Too few people, and too few recordings of each.
    auto& registry = DataRegistry::Instance();
    registry.RegisterAudioDataset("speaker_compile_three", WriteVoices(root / "three", 3, 2));
    Refused(SpeakerGraph("speaker_compile_three").g, "Split",
            head + "and Validation has 1 of the 3 people: a part needs two at least, to tell one from another. Give it a "
                   "larger share, add more people, or set Parts are made of to Rows");
    Refused(SpeakerGraph("speaker_compile_three").g, "People",
            "'People' has one output for each Train class, and Train has 1 person: it needs two at least");
    registry.UnregisterAudioDataset("speaker_compile_three");
    registry.RegisterAudioDataset("speaker_compile_once", WriteVoices(root / "once", 12, 1));
    Refused(SpeakerGraph("speaker_compile_once").g, "Split",
            head + "and each person in Test has one row only: comparing them needs two recordings of one person. Add more "
                   "recordings, or set Parts are made of to Rows");
    registry.UnregisterAudioDataset("speaker_compile_once");

    // A group column that puts two people's recordings in one group.
    const fs::path csv = root / "grouped.csv";
    {
        std::ofstream out(csv);
        out << "file,label,room\n";
        for (size_t p = 0; p < 12; ++p)
            for (size_t r = 0; r < 6; ++r)
                out << PersonName(p) << "/r" << r << ".wav," << PersonName(p) << ",room " << r << "\n";
    }
    Entry grouped;
    grouped.folder_path = root / "voices";
    grouped.labeled_subdirs = false;
    grouped.csv_path = csv;
    grouped.filename_col = "file";
    grouped.label_col = "label";
    grouped.group_col = "room";
    grouped.target_sr = test::speaker_graph::kRate;
    grouped.max_duration = 0.25f;
    LoadAudioManifest(grouped);
    registry.RegisterAudioDataset("speaker_compile_grouped", grouped);
    Refused(SpeakerGraph("speaker_compile_grouped").g, "Split",
            head + "and the Data Input keeps the rows of each 'room' together, one of which has rows of two classes: pick no "
                   "group column, or set Parts are made of to Rows");
    registry.UnregisterAudioDataset("speaker_compile_grouped");
}

void CheckSideNodeRefusals() {
    const std::string pairs = "Pair Metrics 'Pairs' ";
    SpeakerGraph steps(kVoices);
    steps.Relink(steps.conv, steps.pairs);
    const auto on_steps = Compile(steps.g);
    Check(!on_steps.is_valid && Has(ErrorsOf(on_steps), "[Pairs] " + pairs + "reads one row of numbers per sample, and 'Conv' gives [") &&
              Has(ErrorsOf(on_steps), "]: link it from a layer after the pooling or the Flatten; "),
          "Pair Metrics on steps: " + ErrorsOf(on_steps));

    const std::string what = ": link it from the layer whose numbers it reads, such as the Dense before the class outputs";
    SpeakerGraph nothing(kVoices);
    nothing.Unlink(nothing.pairs);
    Refused(nothing.g, "Pairs", pairs + "has nothing on its Embeddings input" + what);
    SpeakerGraph data(kVoices);
    data.Relink(data.loader, data.pairs);
    Refused(data.g, "Pairs", pairs + "reads 'Loader', which is no layer of the model" + what);

    SpeakerGraph apart(kVoices);
    apart.AddBeside(T::RetrievalMetrics, "Neighbours", apart.pool);
    Refused(apart.g, "Neighbours",
            "Retrieval Metrics 'Neighbours' reads 'Pool' and 'Pairs' reads 'Voice': link both from the same layer");
    SpeakerGraph two(kVoices);
    two.AddBeside(T::PairMetrics, "More pairs", two.voice);
    Refused(two.g, "More pairs", "The graph already has a Pair Metrics node; remove 'More pairs'");

    Refused(SpeakerGraph(kVoices, {.pairs = {{kCompareParameter, "angle"}}}).g, "Pairs",
            "Invalid Pair Metrics settings: pairs 'all' (batch or all), compare_by 'angle' (distance or cosine)");
    Refused(SpeakerGraph(kVoices, {.split = {{kSplitPartsOfParameter, kSplitPartsOfRows}},
                                   .pairs = {{kPairsParameter, kPairsWithinBatch}, {"threshold", "1.5"}}}).g,
            "Pairs", "Invalid Pair Metrics threshold '1.5': must be a number from -1 to 1, a cosine");

    // All four beside the same layer: they read it, and the model's own output
    // stays the class outputs.
    SpeakerGraph all(kVoices);
    all.AddBeside(T::RetrievalMetrics, "Neighbours", all.voice, {{"k", "3"}});
    all.AddBeside(T::EmbeddingOutput, "File", all.voice, {{"file_path", "voices.parquet"}, {"partition", "test"}});
    all.AddBeside(T::PairScoreOutput, "Scores", all.voice, {{"score_mode", "cosine_similarity"}, {"threshold", "0.6"}});
    const auto config = Compile(all.g);
    Check(config.is_valid && config.output_size == 6 && config.pair_metrics && config.retrieval_metrics && config.retrieval_k == 3 &&
              config.embedding_output && config.embedding_output_partition == "test" && config.pair_score_output &&
              config.embedding_node_id == all.voice,
          "four side nodes beside one layer: " + ErrorsOf(config));
}

// The exported PyTorch code has the people counted from the recordings.
void CheckExport() {
    const SpeakerGraph s(kVoices);
    CodeExportOptions options;
    options.timestamp = false;
    const std::string code = ExportGraphCode(s.g.nodes, s.g.links, CodeFramework::PyTorch, options).code;
    Check(Has(code, "= CosineDense(classes=6") && Has(code, "= AttentivePool(attention_size=8") &&
              Has(code, "= AngularMarginLoss("),
          "the PyTorch code is written for the 6 people in Train");
}

template <typename Builder, typename Value>
std::shared_ptr<arrow::Array> ArrayOf(const std::vector<Value>& values) {
    Builder builder;
    std::shared_ptr<arrow::Array> array;
    if (!builder.AppendValues(values).ok() || !builder.Finish(&array).ok()) throw std::runtime_error("cannot build a column");
    return array;
}

// A table of 10 classes of 8 rows: in memory and on disk.
void CheckTables(const fs::path& root) {
    std::vector<double> a, b;
    std::vector<std::string> kind;
    for (int row = 0; row < 80; ++row) {
        a.push_back(row % 10 + 0.01 * row);
        b.push_back(row % 7);
        kind.push_back("kind " + std::to_string(row % 10));
    }
    const auto table = arrow::Table::Make(
        arrow::schema({arrow::field("a", arrow::float64()), arrow::field("b", arrow::float64()), arrow::field("kind", arrow::utf8())}),
        {ArrayOf<arrow::DoubleBuilder>(a), ArrayOf<arrow::DoubleBuilder>(b), ArrayOf<arrow::StringBuilder>(kind)});
    const auto graph = [](const std::string& dataset, bool step_first) {
        Graph g;
        const int data = g.Add(T::DataInput, "Table", {{"file_category", "tabular"}, {"dataset_name", dataset}, {"label_column", "kind"},
                                                       {"data_loaded", "true"}, {"configured", "true"}});
        const int split = g.Add(T::DataSplit, "Split", {{"train_ratio", "0.6"}, {"val_ratio", "0.2"}, {"test_ratio", "0.2"},
                                                        {kSplitPartsOfParameter, kSplitPartsOfClasses}});
        const int loader = g.Add(T::DataLoader, "Loader", {{"batch_size", "8"}});
        const int embedding = g.Add(T::Dense, "Numbers", {{"units", "4"}});
        const int cosine = g.Add(T::CosineDense, "Kinds");
        const int loss = g.Add(T::AngularMarginLoss, "Margin");
        const int adam = g.Add(T::Adam, "Adam");
        const int pairs = g.Add(T::PairMetrics, "Pairs");
        if (step_first) {
            const int filter = g.Add(T::FilterRows, "Filter", {{"condition", "a >= 0.5"}});
            g.Link(data, filter);
            g.Link(filter, split);
        } else {
            g.Link(data, split);
        }
        g.Link(split, loader);
        g.Link(loader, embedding);
        g.Link(embedding, cosine);
        g.Link(cosine, loss);
        g.Link(loader, loss, 1, 1);
        g.Link(loss, adam);
        g.Link(embedding, pairs);
        g.Link(loader, pairs, 1, 1);
        return g;
    };
    auto& registry = DataRegistry::Instance();
    registry.RegisterArrowTable(table, "speaker_compile_table");
    const fs::path file = root / "kinds.parquet";
    {
        auto sink = arrow::io::FileOutputStream::Open(file.string()).ValueOrDie();
        Check(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), sink, 13).ok() && sink->Close().ok(),
              "the table is written");
    }
    registry.RegisterParquetBacked("speaker_compile_parquet", ParquetBackedDataset::Open(file.string(), "speaker_compile_parquet"));
    for (const char* name : {"speaker_compile_table", "speaker_compile_parquet"}) {
        const auto config = Compile(graph(name, false));
        Check(config.is_valid && config.output_size == 6 && config.class_parts && !config.class_parts->recordings &&
                  config.class_parts->classes == 10 && config.class_parts->classes_in == std::array<size_t, 3>{6, 2, 2} &&
                  config.class_parts->rows == std::array<size_t, 3>{48, 16, 16},
              std::string(name) + ": 6 / 2 / 2 classes, the model has the 6 of Train: " + ErrorsOf(config));
        Check(Has(TextOf(config, IssueLevel::Info), "Whole classes: 6 / 2 / 2 classes and 48 / 16 / 16 rows in Train / Validation / Test"),
              std::string(name) + ": a table's words are classes and rows: " + TextOf(config, IssueLevel::Info));
    }
    // A step before the Data Split: its rows are known when the run starts.
    Refused(graph("speaker_compile_table", true), "Kinds",
            "'Kinds' has one output for each Train class, and they cannot be counted: a step before the Data Split changes its "
            "rows, so they are known only when the run starts. Set Classes to Typed to type their number");
    Graph typed = graph("speaker_compile_table", true);
    for (auto& node : typed.nodes)
        if (node.type == T::CosineDense) {
            node.parameters[kCosineClassesParameter] = kCosineClassesTyped;
            node.parameters[kCosineClassCountParameter] = "6";
        }
    const auto later = Compile(typed);
    Check(later.is_valid && later.output_size == 6 &&
              Has(TextOf(later, IssueLevel::Info),
                  "[Split] 'Split' keeps whole classes apart, and the classes of each part are not known yet: a step before "
                  "the Data Split changes its rows, so they are known only when the run starts; "),
          "their number typed, it compiles and says so: " + ErrorsOf(later) + TextOf(later, IssueLevel::Info));
    registry.UnregisterTabularDataset("speaker_compile_table");
    registry.UnregisterTabularDataset("speaker_compile_parquet");
}

// A table whose rows a column keeps together: the Data Split's Keep together, or
// the column of the Data Input with the use Group.
void CheckKeptTogether(const fs::path& root) {
    std::vector<double> a, b;
    std::vector<int64_t> who, take, kind;
    std::vector<std::string> two;
    for (int row = 0; row < 120; ++row) {
        a.push_back(row % 10 + 0.01 * row);
        b.push_back(row % 7);
        who.push_back((row * row + row / 7) % 12);
        take.push_back(row % 30);
        kind.push_back(row % 2);
        two.push_back(row % 3 ? "x" : "y");
    }
    const auto table = arrow::Table::Make(
        arrow::schema({arrow::field("a", arrow::float64()), arrow::field("b", arrow::float64()), arrow::field("who", arrow::int64()),
                       arrow::field("take", arrow::int64()), arrow::field("kind", arrow::int64()), arrow::field("two", arrow::utf8())}),
        {ArrayOf<arrow::DoubleBuilder>(a), ArrayOf<arrow::DoubleBuilder>(b), ArrayOf<arrow::Int64Builder>(who), ArrayOf<arrow::Int64Builder>(take),
         ArrayOf<arrow::Int64Builder>(kind), ArrayOf<arrow::StringBuilder>(two)});
    const auto graph = [](const std::string& dataset, const std::string& roles, const Params& split_settings) {
        Graph g;
        const int data = g.Add(T::DataInput, "Table", {{"file_category", "tabular"}, {"dataset_name", dataset}, {"label_column", "kind"},
                                                       {"column_roles", roles}, {"data_loaded", "true"}, {"configured", "true"}});
        Params settings = {{"train_ratio", "0.6"}, {"val_ratio", "0.2"}, {"test_ratio", "0.2"}, {"stratified", "false"}};
        for (const auto& [key, value] : split_settings) settings[key] = value;
        const int split = g.Add(T::DataSplit, "Split", settings);
        const int loader = g.Add(T::DataLoader, "Loader", {{"batch_size", "8"}});
        const int dense = g.Add(T::Dense, "Numbers", {{"units", "2"}});
        const int loss = g.Add(T::CrossEntropyLoss, "Loss");
        const int adam = g.Add(T::Adam, "Adam");
        g.Link(data, split);
        g.Link(split, loader);
        g.Link(loader, dense);
        g.Link(dense, loss);
        g.Link(loader, loss, 1, 1);
        g.Link(loss, adam);
        return g;
    };
    auto& registry = DataRegistry::Instance();
    const std::string name = "kept_together_table", on_disk = "kept_together_parquet";
    registry.RegisterArrowTable(table, name);
    const fs::path file = root / "kept_together.parquet";
    {
        auto sink = arrow::io::FileOutputStream::Open(file.string()).ValueOrDie();
        Check(parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), sink, 13).ok() && sink->Close().ok(), "the table is written");
    }
    registry.RegisterParquetBacked(on_disk, ParquetBackedDataset::Open(file.string(), on_disk));

    const auto free = Compile(graph(name, "", {}));
    Check(free.is_valid && free.dataset_roles.policy.group_column.empty() && !Has(TextOf(free, IssueLevel::Info), "in one part"),
          "no such column: nothing is said of one " + ErrorsOf(free));
    for (const std::string& dataset : {name, on_disk}) {
        const auto chosen = Compile(graph(dataset, "", {{kSplitGroupColumnParameter, "who"}}));
        Check(chosen.is_valid && chosen.dataset_roles.policy.group_column == "who" && chosen.dataset_roles.manifest.group_column == "who" &&
                  Has(TextOf(chosen, IssueLevel::Info), "'who'"),
              dataset + ": the Data Split's column: " + ErrorsOf(chosen) + TextOf(chosen, IssueLevel::Info));
        const auto use = Compile(graph(dataset, R"({"who":"group"})", {}));
        Check(use.is_valid && use.dataset_roles.policy.group_column == "who" &&
                  Has(TextOf(use, IssueLevel::Info),
                      "[Table] 'who' has the use Group on 'Table', so the split keeps the rows of each of its values in one part (an earlier version "
                      "divided them row by row): give it another use to divide the rows freely; "),
              dataset + ": the use Group, and what is new about it: " + ErrorsOf(use) + TextOf(use, IssueLevel::Info));
        const auto both = Compile(graph(dataset, R"({"who":"group"})", {{kSplitGroupColumnParameter, "take"}}));
        Check(both.is_valid && both.dataset_roles.policy.group_column == "take", dataset + ": the Data Split's choice comes first");
        Refused(graph(dataset, "", {{kSplitGroupColumnParameter, "speaker"}}), "Split",
                "'Split' keeps the rows of one 'speaker' together, and the data has no column 'speaker': choose another, or clear Keep together");
        Refused(graph(dataset, "", {{kSplitGroupColumnParameter, "kind"}}), "Split",
                "'Split' keeps the rows of one 'kind' together, which is the Label column: a class would be in one part only. Set the Data Split's "
                "Parts are made of to Whole classes if that is meant, else clear Keep together");
        Refused(graph(dataset, R"({"who":"group","take":"group"})", {}), "Table",
                "The columns 'take' and 'who' of 'Table' both have the use Group, and the split keeps the rows of one column's values together: "
                "give one of them another use");
        const auto few = Compile(graph(dataset, "", {{kSplitGroupColumnParameter, "two"}}));
        Check(!few.is_valid && Has(ErrorsOf(few), "Keeping 'two' together: 3 parts need 3 groups; 'two' has 2 values"),
              dataset + ": fewer values than parts: " + ErrorsOf(few));
        Graph crossing = graph(dataset, "", {{kSplitGroupColumnParameter, "who"}, {kSplitPartsOfParameter, kSplitPartsOfClasses}});
        crossing.nodes.front().parameters["label_column"] = "take";  // classes enough for three parts
        Refused(crossing, "Split",
                "'Split' keeps whole classes apart, and the rows of each 'who' stay together, and one of them has rows of two classes: keep no column "
                "together, or set the Data Split's Parts are made of to Rows");
    }
    // Recordings in folders have no such column.
    SpeakerGraph voices(kVoices, {.split = {{kSplitGroupColumnParameter, "who"}}});
    Refused(voices.g, "Split",
            "'Split' keeps the rows of one 'who' together, and the rows of these recordings are kept together by the group column of the Data Input "
            "(choose it there): clear Keep together");
    // The saved graph keeps the choice.
    Graph g = graph(name, "", {{kSplitGroupColumnParameter, "who"}});
    cyxwiz::test::paired_graph::Graph saved;
    saved.nodes = g.nodes;
    saved.links = g.links;
    GraphDocument loaded;
    std::string error;
    Check(ParseGraphDocument(cyxwiz::test::paired_graph::SavedGraphJson(saved), loaded, error), "the saved graph loads: " + error);
    Check(GraphCompiler{}.Compile(loaded.nodes, loaded.links, false).dataset_roles.policy.group_column == "who", "Keep together is saved with the graph");
    registry.UnregisterTabularDataset(name);
    registry.UnregisterTabularDataset(on_disk);
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_speaker_graph_compile")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_speaker_compile_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        DataRegistry::Instance().RegisterAudioDataset(kVoices, WriteVoices(root / "voices", 12, 6));
        CheckRightGraph();
        CheckSavedGraph();
        CheckPartsOfRows();
        CheckLayerRefusals();
        CheckWholeClassRefusals(root);
        CheckSideNodeRefusals();
        CheckExport();
        CheckTables(root);
        CheckKeptTogether(root);
        DataRegistry::Instance().UnregisterAudioDataset(kVoices);
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    std::error_code ignored;
    fs::remove_all(root, ignored);
    if (failures) {
        std::cout << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "speaker graph compile: all checks passed\n";
    return 0;
}
