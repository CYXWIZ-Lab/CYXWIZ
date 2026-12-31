// The run's role transform (Engine 2.0 core, TOFIX242 2.4d, TRN-04): one rule
// decides the target form of every role of every kind of data, and one apply
// puts it on every batcher (a table in memory or on disk, a supplied role,
// images, audio, the Smoke Run's table).
//
// - Every class-index loss (Cross Entropy, NLL, Focal) trains on int class
//   indices whatever the graph holds (owner Q15): a table and images give the
//   same targets and loss; weighted Cross Entropy divides by the weight sum,
//   with a One-Hot node too.
// - A continuous loss on images or audio trains on the CSV's numbers (owner
//   Q18); class folders with no numbers are refused, naming the loss.
// - A stratified split of a continuous target stratifies by quantile bins,
//   the same in memory and on disk (owner Q19, L7).
// - A supplied, unjoined Validation table gets the Train target transform
//   (owner Q20).
// - The Smoke Run reads the Train part of its table as training does (L10).
// - A batcher with a label and no transform refuses at its first batch.
//
// Oracle: torch.nn.NLLLoss, torch.nn.CrossEntropyLoss(weight=w) with int64
// class-index targets and torch.nn.MSELoss
// (fixtures/role_transform_pytorch.json, written by
// reference/generate_role_transform_fixtures.py).

#include "oracle/training_oracle_test.h"
#include "../src/core/audio_manifest.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/arrow_dataset.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/data_registry.h"
#include "../src/core/image_batchers.h"
#include "../src/core/image_dataset_batcher.h"
#include "../src/core/label_policy.h"
#include "../src/core/model_builder.h"
#include "../src/core/parquet_backed_dataset.h"
#include "../src/core/prepared_image_set.h"
#include "../src/core/preprocessing_state.h"
#include "../src/core/role_transform.h"
#include "../src/core/split_partitioning.h"
#include "../src/core/training_batcher_setup.h"
#include "../src/core/training_executor.h"

#include <arrow/api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    if (!condition) {
        ++g_failures;
        std::cout << "FAIL: " << what << "\n";
    }
}

std::string Shown(double value) {
    char text[48];
    std::snprintf(text, sizeof(text), "%.9g", value);
    return text;
}

json LoadFixture() {
    const fs::path path = fs::path(CYXWIZ_SOURCE_ROOT) / "cyxwiz-engine" / "tests" / "computation_truth" / "fixtures" /
                          "role_transform_pytorch.json";
    std::ifstream in(path);
    if (!in) {
        Check(false, "the role transform fixture opens: " + path.string());
        return json::object();
    }
    return json::parse(in).at("cases");
}

std::string ShapeOf(const cyxwiz::Tensor& t) {
    std::string out = "[";
    for (size_t i = 0; i < t.Shape().size(); ++i) out += (i ? ", " : "") + std::to_string(t.Shape()[i]);
    return out + "]" + (t.GetDataType() == cyxwiz::DataType::Int32 ? " int32" : " float");
}

// The targets as numbers, row-major.
std::vector<double> ValuesOf(const cyxwiz::Tensor& t) {
    std::vector<double> values;
    const size_t n = t.NumElements();
    if (n == 0) return values;
    if (t.GetDataType() == cyxwiz::DataType::Int32) {
        const int32_t* data = t.ReadData<int32_t>();
        for (size_t i = 0; i < n; ++i) values.push_back(data[i]);
    } else {
        const float* data = t.ReadData<float>();
        for (size_t i = 0; i < n; ++i) values.push_back(data[i]);
    }
    return values;
}

std::string Shown(const std::vector<double>& values) {
    std::string out;
    for (size_t i = 0; i < values.size() && i < 12; ++i) out += (i ? ", " : "") + Shown(values[i]);
    return out + (values.size() > 12 ? ", ..." : "");
}

bool IsClassIndex(const cyxwiz::Tensor& t, size_t rows) {
    return t.GetDataType() == cyxwiz::DataType::Int32 && t.Shape() == std::vector<size_t>{rows};
}

// A table of two features and `labels`.
std::shared_ptr<cyxwiz::ArrowDataset> TableOf(const std::vector<int64_t>& labels, const std::string& name) {
    arrow::FloatBuilder x0, x1;
    arrow::Int64Builder label;
    for (size_t row = 0; row < labels.size(); ++row) {
        (void)x0.Append(0.2f * static_cast<float>(row) - 0.5f);
        (void)x1.Append(labels[row] > 0 ? 0.75f : -0.25f + 0.1f * static_cast<float>(row));
        (void)label.Append(labels[row]);
    }
    std::shared_ptr<arrow::Array> a, b, c;
    (void)x0.Finish(&a);
    (void)x1.Finish(&b);
    (void)label.Finish(&c);
    const auto schema = arrow::schema({arrow::field("x0", arrow::float32()), arrow::field("x1", arrow::float32()),
                                       arrow::field("label", arrow::int64())});
    return std::make_shared<cyxwiz::ArrowDataset>(
        arrow::Table::Make(schema, {a, b, c}, static_cast<int64_t>(labels.size())), name);
}

// A classifier run as the graph compiler makes it: the class label from a
// column, all rows Train, a Dense(2) head.
cyxwiz::TrainingConfiguration ClassConfig(const std::string& name, gui::NodeType loss) {
    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.dataset_name = name;
    config.input_size = 2;
    config.input_shape = {2};
    config.output_size = 2;
    config.loss_type = loss;
    config.loss_params["ignore_index"] = "-100";
    config.optimizer_type = gui::NodeType::SGD;
    config.learning_rate = 0.1f;
    config.has_data_split = true;
    config.train_ratio = 1.0f;
    config.val_ratio = 0.0f;
    config.test_ratio = 0.0f;
    config.shuffle = false;
    config.dataset_roles.policy.shuffle = false;
    config.dataloader_seed = 11;
    config.num_workers = 0;
    config.prefetch_factor = 0;
    config.batch_size = 6;
    config.target.required_by_objective = true;
    config.target.origin = cyxwiz::TargetOrigin::DatasetColumn;
    config.target.value_kind = cyxwiz::TargetValueKind::Categorical;
    config.target.primary_column = "label";
    config.dataset_roles.train = {name, "label", 1, true};
    cyxwiz::CompiledLayer dense;
    dense.type = gui::NodeType::Dense;
    dense.units = 2;
    config.layers.push_back(dense);
    return config;
}

// The same run on images or audio (classes from the folders).
cyxwiz::TrainingConfiguration MediaConfig(const std::string& name, gui::NodeType loss) {
    auto config = ClassConfig(name, loss);
    config.target.origin = cyxwiz::TargetOrigin::DatasetStructure;
    config.target.primary_column.clear();
    config.dataset_roles.train = {};
    return config;
}

void WriteLe16(std::ofstream& out, uint16_t value) {
    out.put(static_cast<char>(value & 0xff));
    out.put(static_cast<char>((value >> 8) & 0xff));
}

void WriteLe32(std::ofstream& out, uint32_t value) {
    WriteLe16(out, static_cast<uint16_t>(value & 0xffff));
    WriteLe16(out, static_cast<uint16_t>(value >> 16));
}

// A 2 x 2 24-bit BMP of one colour.
void WriteBmp(const fs::path& path, uint8_t red, uint8_t green, uint8_t blue) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    out.write("BM", 2);
    WriteLe32(out, 54 + 16);
    WriteLe32(out, 0);
    WriteLe32(out, 54);
    WriteLe32(out, 40);
    WriteLe32(out, 2);
    WriteLe32(out, 2);
    WriteLe16(out, 1);
    WriteLe16(out, 24);
    WriteLe32(out, 0);
    WriteLe32(out, 16);
    WriteLe32(out, 2835);
    WriteLe32(out, 2835);
    WriteLe32(out, 0);
    WriteLe32(out, 0);
    for (int row = 0; row < 2; ++row) {
        for (int column = 0; column < 2; ++column) {
            out.put(static_cast<char>(blue));
            out.put(static_cast<char>(green));
            out.put(static_cast<char>(red));
        }
        out.put(0);
        out.put(0);
    }
}

// A 16-bit mono WAV of 128 samples at 8 kHz.
void WriteClip(const fs::path& path, int offset) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    constexpr uint32_t sample_rate = 8000;
    constexpr uint32_t samples = 128;
    out.write("RIFF", 4);
    WriteLe32(out, 36 + samples * 2);
    out.write("WAVE", 4);
    out.write("fmt ", 4);
    WriteLe32(out, 16);
    WriteLe16(out, 1);
    WriteLe16(out, 1);
    WriteLe32(out, sample_rate);
    WriteLe32(out, sample_rate * 2);
    WriteLe16(out, 2);
    WriteLe16(out, 16);
    out.write("data", 4);
    WriteLe32(out, samples * 2);
    for (uint32_t i = 0; i < samples; ++i)
        WriteLe16(out, static_cast<uint16_t>(static_cast<int16_t>((static_cast<int>((i + offset) % 8) - 4) * 2500)));
}

void ImageLayers(cyxwiz::TrainingConfiguration& config, size_t outputs) {
    config.preprocessing_domain = cyxwiz::PreprocessingDomain::Image;
    config.image_preprocessing.resize_mode = cyxwiz::ResizeMode::Exact;
    config.image_preprocessing.target_width = 2;
    config.image_preprocessing.target_height = 2;
    config.input_shape = {2, 2, 3};
    config.input_size = 12;
    config.output_size = outputs;
    cyxwiz::CompiledLayer flatten;
    flatten.type = gui::NodeType::Flatten;
    flatten.input_shape = {2, 2, 3};
    flatten.output_shape = {12};
    cyxwiz::CompiledLayer dense;
    dense.type = gui::NodeType::Dense;
    dense.units = static_cast<int>(outputs);
    dense.input_shape = {12};
    dense.output_shape = {outputs};
    config.layers = {flatten, dense};
}

void AudioFeatures(cyxwiz::TrainingConfiguration& config) {
    config.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
    config.audio_preprocessing.has_feature_node = true;
    config.audio_preprocessing.feature_type = cyxwiz::AudioFeatureType::Spectrogram;
    config.audio_preprocessing.spec.n_fft = 16;
    config.audio_preprocessing.spec.hop_length = 8;
}

// Five images of class_a, one of class_b.
cyxwiz::DataRegistry::ImageDatasetEntry FiveToOneImages(const fs::path& work) {
    const fs::path root = work / "images";
    for (int i = 0; i < 5; ++i)
        WriteBmp(root / "class_a" / ("a" + std::to_string(i) + ".bmp"), 200, static_cast<uint8_t>(i * 20), 0);
    WriteBmp(root / "class_b" / "b0.bmp", 0, 40, 200);
    cyxwiz::DataRegistry::ImageDatasetEntry entry;
    entry.folder_path = root.string();
    entry.layout = 0;
    entry.num_images = 6;
    entry.num_classes = 2;
    entry.class_names = {"class_a", "class_b"};
    return entry;
}

cyxwiz::DataRegistry::AudioDatasetEntry FiveToOneClips(const fs::path& work) {
    const fs::path root = work / "audio";
    for (int i = 0; i < 5; ++i) WriteClip(root / "class_a" / ("a" + std::to_string(i) + ".wav"), i);
    WriteClip(root / "class_b" / "b0.wav", 5);
    cyxwiz::DataRegistry::AudioDatasetEntry entry;
    entry.folder_path = root.string();
    entry.labeled_subdirs = true;
    entry.target_sr = 8000;
    entry.max_duration = 0.016f;
    cyxwiz::LoadAudioManifest(entry);
    return entry;
}

// The served targets' loss on the fixture's predictions (one row per class).
double LossOn(const cyxwiz::TrainingConfiguration& config, const cyxwiz::Tensor& targets,
              const std::vector<std::vector<float>>& by_class) {
    const auto values = ValuesOf(targets);
    std::vector<int> classes;
    const auto& shape = targets.Shape();
    if (shape.size() == 2 && shape[1] > 1) {
        for (size_t i = 0; i < shape[0]; ++i)
            classes.push_back(static_cast<int>(std::max_element(values.begin() + i * shape[1],
                                                                values.begin() + (i + 1) * shape[1]) -
                                               (values.begin() + i * shape[1])));
    } else {
        for (const double v : values) classes.push_back(static_cast<int>(v));
    }
    std::vector<float> rows;
    for (const int c : classes) rows.insert(rows.end(), by_class.at(static_cast<size_t>(c)).begin(),
                                            by_class.at(static_cast<size_t>(c)).end());
    const cyxwiz::Tensor predictions({classes.size(), by_class.front().size()}, rows.data(), cyxwiz::DataType::Float32);
    const auto loss = cyxwiz::BuildLossFromConfig(config, nullptr);
    return static_cast<double>(loss->Forward(predictions, targets).ReadData<float>()[0]);
}

// Q15: the NLL graph's targets are int class indices for a table in memory,
// on disk, images and audio alike, and each gives nn.NLLLoss's value. They
// once were one-hot rows on tables and float class numbers on images, which
// the NLL loss refuses.
void TestClassIndexTargetsForEveryKind(const fs::path& work, const json& fixture) {
    const auto& nll = fixture.at("nll_five_to_one");
    const auto by_class = nll.at("log_probabilities_by_class").get<std::vector<std::vector<float>>>();
    const double reference = nll.at("loss").get<double>();
    const auto check = [&](const std::string& kind, const cyxwiz::TrainingConfiguration& config,
                           const cyxwiz::Tensor& targets) {
        Check(IsClassIndex(targets, 6), kind + ": the NLL targets are int class indices [6] (got " +
                                            ShapeOf(targets) + ": " + Shown(ValuesOf(targets)) + ")");
        try {
            const double loss = LossOn(config, targets, by_class);
            Check(std::fabs(loss - reference) <= 1e-6,
                  kind + ": the loss is nn.NLLLoss's " + Shown(reference) + " (got " + Shown(loss) + ")");
        } catch (const std::exception& e) {
            Check(false, kind + ": the NLL loss takes the served targets (" + e.what() + ")");
        }
    };

    const auto table_config = ClassConfig("nll_table", gui::NodeType::NLLLoss);
    try {
        const auto set = cyxwiz::BuildArrowTrainingBatchers(table_config, TableOf({0, 0, 0, 0, 0, 1}, "nll_table"),
                                                            "label", 6);
        check("table in memory", table_config, set.train->GetNextBatch().labels);
        const auto path = work / "nll_table.parquet";
        Check(TableOf({0, 0, 0, 0, 0, 1}, "nll_export")->ExportParquet(path.string()), "the table exports to Parquet");
        const auto disk = cyxwiz::ParquetBackedDataset::Open(path.string(), "nll_table_parquet");
        const auto disk_set = cyxwiz::BuildParquetTrainingBatchers(table_config, disk, "label", 6);
        check("table on disk", table_config, disk_set.train->GetNextBatch().labels);
    } catch (const std::exception& e) {
        Check(false, std::string("the NLL table batchers are built (") + e.what() + ")");
    }

    auto image_config = MediaConfig("nll_images", gui::NodeType::NLLLoss);
    ImageLayers(image_config, 2);
    try {
        auto batcher = cyxwiz::MakeImageBatcher(FiveToOneImages(work), image_config, 6, cyxwiz::ImageSplitOf(image_config));
        batcher->Reset();
        check("images", image_config, batcher->GetNextBatch().labels);
    } catch (const std::exception& e) {
        Check(false, std::string("the NLL image batcher is built (") + e.what() + ")");
    }

    auto audio_config = MediaConfig("nll_audio", gui::NodeType::NLLLoss);
    AudioFeatures(audio_config);
    try {
        auto batcher = cyxwiz::MakeAudioTrainingBatcher(FiveToOneClips(work), audio_config, 6,
                                                        cyxwiz::AudioTrainingSplit(audio_config));
        batcher->Reset();
        check("audio", audio_config, batcher->GetNextBatch().labels);
    } catch (const std::exception& e) {
        Check(false, std::string("the NLL audio batcher is built (") + e.what() + ")");
    }

    // Focal takes class indices too (it refused one-hot rows).
    const auto focal_config = ClassConfig("focal_table", gui::NodeType::FocalLoss);
    try {
        const auto set = cyxwiz::BuildArrowTrainingBatchers(focal_config, TableOf({0, 0, 0, 0, 0, 1}, "focal_table"),
                                                            "label", 6);
        const auto targets = set.train->GetNextBatch().labels;
        Check(IsClassIndex(targets, 6), "Focal on a table: int class indices (got " + ShapeOf(targets) + ")");
        (void)LossOn(focal_config, targets, by_class);
    } catch (const std::exception& e) {
        Check(false, std::string("Focal on a table takes its targets (") + e.what() + ")");
    }
}

// Q15: Cross Entropy with manual weights and a One-Hot node trains on class
// indices, so the weighted mean divides by the weight sum (PyTorch's
// class-index mean), on a table and on images. With one-hot rows it divided
// by the rows.
void TestWeightedCrossEntropyWithOneHotNode(const fs::path& work, const json& fixture) {
    const auto& weighted = fixture.at("weighted_ce_five_to_one");
    const auto by_class = weighted.at("logits_by_class").get<std::vector<std::vector<float>>>();
    const double reference = weighted.at("loss").get<double>();
    const auto with_weights = [](cyxwiz::TrainingConfiguration config) {
        config.loss_params["class_weight"] = "manual";
        config.loss_params["class_weights"] = "[1, 4]";
        config.preprocessing.has_onehot = true;  // the One-Hot node states the class count
        config.preprocessing.num_classes = 2;
        return config;
    };
    const auto check = [&](const std::string& kind, const cyxwiz::TrainingConfiguration& config,
                           const cyxwiz::Tensor& targets) {
        Check(IsClassIndex(targets, 6), kind + ": with a One-Hot node the targets are int class indices (got " +
                                            ShapeOf(targets) + ")");
        try {
            const double loss = LossOn(config, targets, by_class);
            Check(std::fabs(loss - reference) <= 1e-6,
                  kind + ": weighted Cross Entropy divides by the weight sum: nn.CrossEntropyLoss(weight=[1, 4])'s " +
                      Shown(reference) + " (got " + Shown(loss) + ")");
        } catch (const std::exception& e) {
            Check(false, kind + ": the loss runs (" + e.what() + ")");
        }
    };
    const auto table_config = with_weights(ClassConfig("weighted_table", gui::NodeType::CrossEntropyLoss));
    try {
        const auto set = cyxwiz::BuildArrowTrainingBatchers(table_config,
                                                            TableOf({0, 0, 0, 0, 0, 1}, "weighted_table"), "label", 6);
        check("table", table_config, set.train->GetNextBatch().labels);
    } catch (const std::exception& e) {
        Check(false, std::string("the weighted table batchers are built (") + e.what() + ")");
    }
    auto image_config = with_weights(MediaConfig("weighted_images", gui::NodeType::CrossEntropyLoss));
    ImageLayers(image_config, 2);
    try {
        auto batcher = cyxwiz::MakeImageBatcher(FiveToOneImages(work), image_config, 6,
                                                cyxwiz::ImageSplitOf(image_config));
        batcher->Reset();
        check("images", image_config, batcher->GetNextBatch().labels);
    } catch (const std::exception& e) {
        Check(false, std::string("the weighted image batcher is built (") + e.what() + ")");
    }
}

// A regression table of a text-like run: an id column (kept out by its
// role), one feature and a score of 0.25 / 0.75.
std::shared_ptr<cyxwiz::ArrowDataset> ScoreTable(const std::string& name, const std::vector<int64_t>& classes = {}) {
    arrow::Int64Builder id, label;
    arrow::FloatBuilder x, score;
    for (int row = 0; row < 8; ++row) {
        (void)id.Append(1000 + row);
        (void)x.Append(0.1f * static_cast<float>(row));
        (void)score.Append(row % 2 == 0 ? 0.25f : 0.75f);
        if (!classes.empty()) (void)label.Append(classes[static_cast<size_t>(row)]);
    }
    std::shared_ptr<arrow::Array> a, b, c, d;
    (void)id.Finish(&a);
    (void)x.Finish(&b);
    (void)score.Finish(&c);
    std::vector<std::shared_ptr<arrow::Field>> fields = {arrow::field("id", arrow::int64()),
                                                         arrow::field("x", arrow::float32()),
                                                         arrow::field("score", arrow::float32())};
    std::vector<std::shared_ptr<arrow::Array>> columns = {a, b, c};
    if (!classes.empty()) {
        (void)label.Finish(&d);
        fields.push_back(arrow::field("label", arrow::int64()));
        columns.push_back(d);
    }
    return std::make_shared<cyxwiz::ArrowDataset>(arrow::Table::Make(arrow::schema(fields), columns, 8), name);
}

// L10: the Smoke Run reads its prepared table's Train part as training does:
// a regression score reads 0.25 / 0.75, the id column is no input, and the
// policy's balanced weights come from the Train rows.
void TestSmokeRunTable() {
    auto config = ClassConfig("smoke_score", gui::NodeType::MSELoss);
    config.loss_params.clear();
    config.output_size = 1;
    config.target.value_kind = cyxwiz::TargetValueKind::Continuous;
    config.target.primary_column = "score";
    config.dataset_roles.train = {"smoke_score", "score", 1, true};
    config.excluded_feature_columns = {"id"};
    config.train_ratio = 0.5f;
    config.val_ratio = 0.5f;
    config.test_ratio = 0.0f;
    try {
        auto part = cyxwiz::BuildTrainPartBatcher(config, ScoreTable("smoke_score"), "score", 32);
        const auto batch = part.batcher->GetNextBatch();
        const auto values = ValuesOf(batch.labels);
        bool quarters = !values.empty() && batch.labels.Shape() == std::vector<size_t>{values.size(), 1};
        for (const double v : values) quarters = quarters && (v == 0.25 || v == 0.75);
        Check(quarters, "smoke run regression reads 0.25 / 0.75 as float [N, 1] (got " + ShapeOf(batch.labels) + ": " +
                            Shown(values) + ")");
        Check(part.batcher->GetNumSamples() == 4,
              "the smoke run reads the Train part's 4 rows (got " + std::to_string(part.batcher->GetNumSamples()) + ")");
        Check(part.input_size == 1, "the id column is no input: 1 feature (got " + std::to_string(part.input_size) + ")");
        Check(batch.data.Shape().size() == 2 && batch.data.Shape()[1] == part.input_size,
              "the batch has the input width's features (got " + ShapeOf(batch.data) + ")");
    } catch (const std::exception& e) {
        Check(false, std::string("smoke run regression reads 0.25 / 0.75 (") + e.what() + ")");
    }

    // Balanced Cross Entropy: the Train rows (the first four: 0, 0, 0, 1) make
    // the weights, not every row (0, 0, 0, 1, 1, 1, 1, 1).
    auto balanced = ClassConfig("smoke_balanced", gui::NodeType::CrossEntropyLoss);
    balanced.loss_params["class_weight"] = "balanced";
    balanced.excluded_feature_columns = {"id"};
    balanced.train_ratio = 0.5f;
    balanced.val_ratio = 0.5f;
    balanced.test_ratio = 0.0f;
    try {
        auto part = cyxwiz::BuildTrainPartBatcher(balanced, ScoreTable("smoke_balanced", {0, 0, 0, 1, 1, 1, 1, 1}),
                                                  "label", 32);
        const auto& weights = part.label_policy ? part.label_policy->class_weights : std::vector<float>{};
        Check(weights.size() == 2 && std::fabs(weights[0] - 4.0f / 6.0f) < 1e-6f && std::fabs(weights[1] - 2.0f) < 1e-6f,
              "the smoke run's balanced weights come from the Train part (4 / (2 x 3), 4 / (2 x 1)) (got " +
                  (weights.size() == 2 ? Shown(weights[0]) + ", " + Shown(weights[1]) : std::string("none")) + ")");
    } catch (const std::exception& e) {
        Check(false, std::string("the smoke run's balanced table is read (") + e.what() + ")");
    }
}

// 40 rows whose price spreads over 0.5 .. 39.5 in a scrambled order.
std::shared_ptr<cyxwiz::ArrowDataset> PriceTable(const std::string& name) {
    arrow::FloatBuilder x, price;
    for (int row = 0; row < 40; ++row) {
        (void)x.Append(static_cast<float>(row));
        (void)price.Append(static_cast<float>((row * 17) % 40) + 0.5f);
    }
    std::shared_ptr<arrow::Array> a, b;
    (void)x.Finish(&a);
    (void)price.Finish(&b);
    return std::make_shared<cyxwiz::ArrowDataset>(
        arrow::Table::Make(arrow::schema({arrow::field("x", arrow::float32()), arrow::field("price", arrow::float32())}),
                           {a, b}, 40),
        name);
}

std::vector<int64_t> PartRows(cyxwiz::IBatcher* batcher) {
    std::vector<int64_t> rows;
    if (!batcher) return rows;
    batcher->Reset();
    while (!batcher->IsEpochComplete()) {
        const auto batch = batcher->GetNextBatch();
        if (!batch.IsValid()) break;
        rows.insert(rows.end(), batch.row_ids.begin(), batch.row_ids.end());
    }
    std::sort(rows.begin(), rows.end());
    return rows;
}

std::string Shown(const std::vector<int64_t>& rows) {
    std::string out;
    for (size_t i = 0; i < rows.size(); ++i) out += (i ? " " : "") + std::to_string(rows[i]);
    return out;
}

// Q19 / L7: Stratified with a continuous target splits by quantile bins of
// the target (40 rows: 4 bins of 10), the same rows in memory and on disk.
void TestStratifiedRegressionSplit(const fs::path& work) {
    auto config = ClassConfig("prices", gui::NodeType::MSELoss);
    config.loss_params.clear();
    config.output_size = 1;
    config.input_size = 1;
    config.target.value_kind = cyxwiz::TargetValueKind::Continuous;
    config.target.primary_column = "price";
    config.dataset_roles.train = {"prices", "price", 1, true};
    config.train_ratio = 0.6f;
    config.val_ratio = 0.2f;
    config.test_ratio = 0.2f;
    config.stratified = true;
    config.dataset_roles.policy.shuffle = true;
    config.split_seed = 7;
    try {
        const auto memory = cyxwiz::BuildArrowTrainingBatchers(config, PriceTable("prices"), "price", 8);
        const auto path = work / "prices.parquet";
        Check(PriceTable("prices_export")->ExportParquet(path.string()), "the price table exports to Parquet");
        const auto disk_dataset = cyxwiz::ParquetBackedDataset::Open(path.string(), "prices_parquet");
        const auto disk = cyxwiz::BuildParquetTrainingBatchers(config, disk_dataset, "price", 8);
        const char* names[3] = {"Train", "Validation", "Test"};
        cyxwiz::IBatcher* in_memory[3] = {memory.train, memory.val, memory.test};
        cyxwiz::IBatcher* on_disk[3] = {disk.train, disk.val, disk.test};
        for (int p = 0; p < 3; ++p) {
            const auto a = PartRows(in_memory[p]);
            const auto b = PartRows(on_disk[p]);
            Check(a == b, std::string("stratified regression: the same ") + names[p] +
                              " rows in memory and on disk (memory " + Shown(a) + "; disk " + Shown(b) + ")");
            // Each quantile bin (price 0.5-9.5, 10.5-19.5, ...) gives 6 / 2 / 2.
            std::map<int, int> per_bin;
            for (const int64_t row : a) ++per_bin[((row * 17) % 40) / 10];
            const int want = p == 0 ? 6 : 2;
            bool even = per_bin.size() == 4;
            for (const auto& [bin, count] : per_bin) even = even && count == want;
            Check(even, std::string("stratified regression: every quantile bin gives ") + std::to_string(want) + " " +
                            names[p] + " rows in memory");
        }
    } catch (const std::exception& e) {
        Check(false, std::string("the stratified regression split is made (") + e.what() + ")");
    }
}

// Q18: a continuous loss on images or audio reads the CSV's numbers as float
// targets, and PyTorch's MSE on them is the loss; class folders (no numbers)
// with a continuous loss are refused, naming the loss and the data kind.
void TestMediaRegression(const fs::path& work, const json& fixture) {
    const auto& mse = fixture.at("mse_image_ages");
    const auto ages = mse.at("values").get<std::vector<double>>();
    const auto predicted = mse.at("prediction_by_value").get<std::vector<float>>();
    const auto check = [&](const std::string& kind, const cyxwiz::TrainingConfiguration& config,
                           const cyxwiz::Tensor& targets) {
        auto values = ValuesOf(targets);
        auto sorted = values;
        std::sort(sorted.begin(), sorted.end());
        std::vector<double> want = {ages[0], ages[0], ages[1], ages[1], ages[2], ages[2]};
        Check(sorted == want && targets.Shape() == std::vector<size_t>{6, 1},
              kind + " + MSE trains on the real values 7 / 21 / 35 as float [6, 1] (got " + ShapeOf(targets) + ": " +
                  Shown(values) + ")");
        if (sorted != want) return;
        std::vector<float> rows;
        for (const double v : values)
            rows.push_back(predicted[static_cast<size_t>(std::find(ages.begin(), ages.end(), v) - ages.begin())]);
        const cyxwiz::Tensor predictions({rows.size(), 1}, rows.data(), cyxwiz::DataType::Float32);
        const auto loss = cyxwiz::BuildLossFromConfig(config, nullptr);
        const double value = static_cast<double>(loss->Forward(predictions, targets).ReadData<float>()[0]);
        Check(std::fabs(value - mse.at("loss").get<double>()) <= mse.at("tolerance").get<double>(),
              kind + ": the loss is nn.MSELoss's " + Shown(mse.at("loss").get<double>()) + " (got " + Shown(value) + ")");
    };
    const auto regression = [](cyxwiz::TrainingConfiguration config) {
        config.loss_type = gui::NodeType::MSELoss;
        config.loss_params.clear();
        config.target.value_kind = cyxwiz::TargetValueKind::Continuous;
        return config;
    };

    // Images with a CSV of ages.
    {
        const fs::path root = work / "aged_images";
        fs::create_directories(root);
        std::ofstream labels(root / "ages.csv");
        labels << "filename,label\n";
        for (int i = 0; i < 6; ++i) {
            WriteBmp(root / ("p" + std::to_string(i) + ".bmp"), static_cast<uint8_t>(i * 30), 90, 20);
            labels << "p" << i << ".bmp," << static_cast<int>(ages[static_cast<size_t>(i % 3)]) << "\n";
        }
        labels.close();
        cyxwiz::DataRegistry::ImageDatasetEntry entry;
        entry.folder_path = root.string();
        entry.labels_csv = (root / "ages.csv").string();
        entry.layout = 1;
        entry.num_images = 6;
        entry.num_classes = 3;
        entry.class_names = {"7", "21", "35"};
        auto config = regression(MediaConfig("aged_images", gui::NodeType::MSELoss));
        ImageLayers(config, 1);
        try {
            auto batcher = cyxwiz::MakeImageBatcher(entry, config, 6, cyxwiz::ImageSplitOf(config));
            batcher->Reset();
            check("image", config, batcher->GetNextBatch().labels);
        } catch (const std::exception& e) {
            Check(false, std::string("image + MSE trains on the real values (") + e.what() + ")");
        }
    }
    // Audio with a CSV of ages.
    {
        const fs::path root = work / "aged_audio";
        fs::create_directories(root);
        std::ofstream labels(root / "ages.csv");
        labels << "filename,label\n";
        for (int i = 0; i < 6; ++i) {
            WriteClip(root / ("c" + std::to_string(i) + ".wav"), i);
            labels << "c" << i << ".wav," << static_cast<int>(ages[static_cast<size_t>(i % 3)]) << "\n";
        }
        labels.close();
        cyxwiz::DataRegistry::AudioDatasetEntry entry;
        entry.folder_path = root.string();
        entry.labeled_subdirs = false;
        entry.csv_path = (root / "ages.csv").string();
        entry.target_sr = 8000;
        entry.max_duration = 0.016f;
        cyxwiz::LoadAudioManifest(entry);
        auto config = regression(MediaConfig("aged_audio", gui::NodeType::MSELoss));
        AudioFeatures(config);
        config.output_size = 1;
        try {
            auto batcher = cyxwiz::MakeAudioTrainingBatcher(entry, config, 6, cyxwiz::AudioTrainingSplit(config));
            batcher->Reset();
            check("audio", config, batcher->GetNextBatch().labels);
        } catch (const std::exception& e) {
            Check(false, std::string("audio + MSE trains on the real values (") + e.what() + ")");
        }
    }
    // Class folders have no numbers: refused, naming the loss and the kind.
    {
        auto config = regression(MediaConfig("folder_images", gui::NodeType::MSELoss));
        ImageLayers(config, 1);
        std::string refusal;
        try {
            auto batcher = cyxwiz::MakeImageBatcher(FiveToOneImages(work), config, 6, cyxwiz::ImageSplitOf(config));
            batcher->Reset();
            refusal = "built; targets " + Shown(ValuesOf(batcher->GetNextBatch().labels));
        } catch (const std::exception& e) {
            refusal = e.what();
        }
        Check(refusal.find("MSE") != std::string::npos && refusal.find("image") != std::string::npos &&
                  refusal.find("class_a") != std::string::npos,
              "image folders + MSE are refused naming the loss, the data kind and a class (got '" + refusal + "')");
    }
    {
        auto config = regression(MediaConfig("folder_audio", gui::NodeType::L1Loss));
        config.loss_type = gui::NodeType::L1Loss;
        AudioFeatures(config);
        config.output_size = 1;
        std::string refusal;
        try {
            auto batcher = cyxwiz::MakeAudioTrainingBatcher(FiveToOneClips(work), config, 6,
                                                            cyxwiz::AudioTrainingSplit(config));
            batcher->Reset();
            refusal = "built; targets " + Shown(ValuesOf(batcher->GetNextBatch().labels));
        } catch (const std::exception& e) {
            refusal = e.what();
        }
        Check(refusal.find("L1") != std::string::npos && refusal.find("audio") != std::string::npos,
              "audio folders + L1 are refused naming the loss and the data kind (got '" + refusal + "')");
    }
}

// A binary loss (BCE, BCE with Logits) reads each item's class number as its
// 0 / 1 target: class folders other than two are refused when the run
// starts, with the compile's message (graph_compiler's image check). Before,
// audio trained on the targets 0 / 1 / 2 with no word, and images were
// refused only at compile.
void TestBinaryLossNeedsTwoClasses(const fs::path& work) {
    const fs::path root = work / "three_audio";
    for (const char* name : {"class_a", "class_b", "class_c"})
        for (int i = 0; i < 2; ++i) WriteClip(root / name / (std::string(name) + std::to_string(i) + ".wav"), i);
    cyxwiz::DataRegistry::AudioDatasetEntry three;
    three.folder_path = root.string();
    three.labeled_subdirs = true;
    three.target_sr = 8000;
    three.max_duration = 0.016f;
    cyxwiz::LoadAudioManifest(three);

    auto config = MediaConfig("three_audio", gui::NodeType::BCEWithLogits);
    config.loss_params.clear();
    AudioFeatures(config);
    config.output_size = 1;
    config.layers.back().units = 1;
    std::string refusal;
    try {
        auto batcher = cyxwiz::MakeAudioTrainingBatcher(three, config, 6, cyxwiz::AudioTrainingSplit(config));
        batcher->Reset();
        refusal = "built; targets " + Shown(ValuesOf(batcher->GetNextBatch().labels));
    } catch (const std::exception& e) {
        refusal = e.what();
    }
    Check(refusal.find("audio dataset holds 3 classes (class_a, class_b, class_c)") != std::string::npos &&
              refusal.find("binary loss (BCE) takes 2") != std::string::npos,
          "three audio class folders + BCE with Logits are refused at the run start, as the compile says (got '" +
              refusal + "')");

    // Two classes: the targets are 0 and 1.
    std::string two;
    try {
        auto batcher =
            cyxwiz::MakeAudioTrainingBatcher(FiveToOneClips(work), config, 6, cyxwiz::AudioTrainingSplit(config));
        batcher->Reset();
        const auto values = ValuesOf(batcher->GetNextBatch().labels);
        for (const double v : values)
            if (v != 0.0 && v != 1.0) two = "a target " + std::to_string(v);
    } catch (const std::exception& e) {
        two = e.what();
    }
    Check(two.empty(), "two audio class folders + BCE with Logits train on 0 / 1 (got '" + two + "')");
}

// Q20: a supplied Validation table not joined to the training rows gets the
// Train target transform (a fitted StandardScaler on the target): its raw
// 110 / 90 read 1 / -1, as the Train rows the step scaled.
void TestSuppliedRoleGetsTargetTransform(const fs::path& work) {
    cyxwiz::FittedPreprocessingState state;
    state.operator_name = "StandardScaler";
    state.fit_rows = 4;
    state.input_schema_fingerprint = "fixture";
    state.configuration["with_mean"] = "true";
    state.configuration["with_std"] = "true";
    cyxwiz::PreprocessingFeatureState feature;
    feature.name = "y";
    feature.data_type = "float";
    feature.numeric_values["mean"] = 100.0;
    feature.numeric_values["scale"] = 10.0;
    state.features.push_back(feature);
    const auto state_path = work / "y_scaler.cyxstate.json";
    std::string error;
    Check(cyxwiz::SaveFittedPreprocessingState(state_path.string(), state, error), "the scaler state saves");
    const auto folder = work / "state-folder";
    fs::create_directory(folder);
    Check(!cyxwiz::SaveFittedPreprocessingState(folder.string(), state, error) && fs::is_directory(folder),
          "a directory is never replaced by a state file");
    auto invalid = state;
    invalid.operator_name = std::string(1, static_cast<char>(0xff));
    const auto invalid_path = work / "invalid.cyxstate.json";
    Check(!cyxwiz::SaveFittedPreprocessingState(invalid_path.string(), invalid, error) && !error.empty() &&
              !fs::exists(invalid_path),
          "unserializable state reports a failure and publishes nothing");
    Check(!cyxwiz::SaveFittedPreprocessingState(state_path.string(), state, error),
          "an existing state is never replaced");
    for (const auto& file : fs::directory_iterator(work))
        Check(file.path().filename().string().find("y_scaler.cyxstate.json.tmp") != 0 &&
                  file.path().filename().string().find("invalid.cyxstate.json.tmp") != 0 &&
                  file.path().filename().string().find("state-folder.tmp") != 0,
              "a failed state save discards its temporary output");
    const std::string first_save = (work / "concurrent.cyxstate.json").string();
    bool saved[2]{};
    const auto write = [&](int index) {
        std::string why;
        saved[index] = cyxwiz::SaveFittedPreprocessingState(first_save, state, why);
    };
    std::thread other(write, 0);
    write(1);
    other.join();
    Check(saved[0] != saved[1], "only one worker can publish a new state");
    cyxwiz::FittedPreprocessingState reloaded;
    error.clear();
    Check(cyxwiz::LoadFittedPreprocessingState(first_save, "StandardScaler", reloaded, error) &&
              reloaded.fit_rows == state.fit_rows, "the concurrently published state is complete");
    error.clear();

    const auto table = [](const std::string& name, const std::vector<float>& ys) {
        arrow::FloatBuilder x, y;
        for (size_t i = 0; i < ys.size(); ++i) {
            (void)x.Append(static_cast<float>(i));
            (void)y.Append(ys[i]);
        }
        std::shared_ptr<arrow::Array> a, b;
        (void)x.Finish(&a);
        (void)y.Finish(&b);
        return std::make_shared<cyxwiz::ArrowDataset>(
            arrow::Table::Make(arrow::schema({arrow::field("x", arrow::float32()), arrow::field("y", arrow::float32())}),
                               {a, b}, static_cast<int64_t>(ys.size())),
            name);
    };
    auto config = ClassConfig("scaled_train", gui::NodeType::MSELoss);
    config.loss_params.clear();
    config.output_size = 1;
    config.input_size = 1;
    config.target.value_kind = cyxwiz::TargetValueKind::Continuous;
    config.target.primary_column = "y";
    config.regression_target_transform.enabled = true;
    config.regression_target_transform.operator_name = "StandardScaler";
    config.regression_target_transform.state_path = state_path.string();
    config.regression_target_transform.target_columns = {"y"};
    config.dataset_roles.train = {"scaled_train", "y", 1, true};
    config.dataset_roles.dev = {"raw_validation", "y", 2, true};
    config.dataset_roles.policy.train_ratio = 1.0f;
    config.dataset_roles.policy.dev_ratio = 0.0f;
    config.dataset_roles.policy.test_ratio = 0.0f;
    config.dataset_roles.policy.shuffle = false;
    cyxwiz::ResolvedTabularDatasets datasets;
    datasets.train_arrow = table("scaled_train", {0.5f, -0.5f, 1.5f, -1.5f});
    datasets.dev_arrow = table("raw_validation", {110.0f, 90.0f});
    auto built = cyxwiz::BuildResolvedTabularTrainingBatchers(config, datasets, 4);
    Check(built.ok() && built.batchers.val, "the supplied roles are built (" + built.error_message + ")");
    if (!built.ok() || !built.batchers.val) return;
    built.batchers.val->Reset();
    const auto values = ValuesOf(built.batchers.val->GetNextBatch().labels);
    Check(values.size() == 2 && std::fabs(values[0] - 1.0) < 1e-6 && std::fabs(values[1] + 1.0) < 1e-6,
          "the unjoined Validation table's targets get the Train target transform: 110 / 90 read 1 / -1 (got " +
              Shown(values) + ")");
    Check(config.regression_target_transform.resolved, "the target transform is resolved once, with the roles");
}

// Runs train through the executor: an NLL graph on a table (its first batch
// once refused the one-hot rows it was given) and, as before, a regression
// table (no label policy) and a table with no label and no loss reading it.
void TestRunsTrain(const fs::path& work) {
    const auto train = [&](cyxwiz::TrainingConfiguration config, const std::string& label) {
        config.model_seed = 7;
        config.epochs = 1;
        config.log_interval = 1;
        config.save_best_checkpoint = false;
        config.early_stopping_patience = 0;
        config.strict_execution = true;
        config.checkpoint_dir = (work / "checkpoints" / config.dataset_name).string();
        cyxwiz::TrainingExecutor executor(config, cyxwiz::RunBatchers::Table(TableOf({0, 0, 0, 0, 0, 1},
                                                                                    config.dataset_name), label));
        std::vector<float> losses;
        std::string error;
        try {
            executor.Train(1, 6, [&](int, int, int, float loss, float) { losses.push_back(loss); }, nullptr, nullptr);
        } catch (const std::exception& e) {
            error = e.what();
        }
        const auto metrics = executor.GetMetrics();
        if (error.empty() && metrics.terminal_status == "failed") error = metrics.terminal_reason;
        bool finite = !losses.empty();
        for (const float loss : losses) finite = finite && std::isfinite(loss);
        return error.empty() && finite ? std::string() : (error.empty() ? std::string("no finite loss") : error);
    };
    const std::string nll = train(ClassConfig("nll_run", gui::NodeType::NLLLoss), "label");
    Check(nll.empty(), "an NLL graph on a table trains (" + nll + ")");
    auto regression = ClassConfig("regression_run", gui::NodeType::MSELoss);
    regression.loss_params.clear();
    regression.output_size = 1;
    regression.layers.front().units = 1;
    regression.target.value_kind = cyxwiz::TargetValueKind::Continuous;
    const std::string mse = train(regression, "label");
    Check(mse.empty(), "a regression table trains as before (" + mse + ")");
}

// A saved transform's per-column means only make sense in the same order.
void TestRoleBoundaries() {
    cyxwiz::RoleTransform trained;
    trained.normalize = trained.per_column = true;
    trained.channel_mean = {1.f, 1.f};
    trained.channel_std = {2.f, 2.f};
    trained.norm_columns = {"age", "score"};
    auto now = trained;
    std::swap(now.norm_columns[0], now.norm_columns[1]);
    Check(cyxwiz::RoleTransformChange(trained, now).find("age") != std::string::npos,
          "Run Test detects reordered columns even when their normalization values match");
    trained.norm_columns.clear();
    Check(cyxwiz::RoleTransformChange(trained, now).empty(), "older checkpoints without names remain usable");

    auto config = MediaConfig("numbers", gui::NodeType::MSELoss);
    config.target.value_kind = cyxwiz::TargetValueKind::Continuous;
    ImageLayers(config, 1);
    for (const std::string text : {"1e40", "-1e40", "1e-60", "1e-500"}) {
        std::string error;
        try {
            (void)cyxwiz::ItemRoleTransform(config, nullptr, {text}, "image");
        } catch (const std::exception& e) {
            error = e.what();
        }
        Check(error.find("Float32") != std::string::npos && error.find(text) != std::string::npos,
              "the image regression label " + text + " cannot be represented as a Float32 target");
    }
    const auto numbers = cyxwiz::ItemRoleTransform(config, nullptr, {"0", "-0.5", "1e-40"}, "image");
    Check(numbers.class_values.size() == 3 && numbers.class_values[0] == 0.f &&
              numbers.class_values[1] == -0.5f && numbers.class_values[2] > 0.f,
          "valid zero, negative and small nonzero targets survive parsing");

    // Training uses classes 1 and 2. Class 0 was held out by the split.
    auto policy = std::make_shared<cyxwiz::LabelPolicy>();
    policy->item_classes = {2, 0, 1};
    cyxwiz::RoleTransform role;
    role.labels = policy;
    const auto ids = cyxwiz::ItemTargets(role, {2, 1, 2}, "image");
    Check(IsClassIndex(ids, 3) && ValuesOf(ids) == std::vector<double>{1, 0, 1},
          "class-index media labels use the run order");
    role.form = cyxwiz::TargetForm::OneHot;
    role.classes = 2;
    try {
        const auto hot = cyxwiz::ItemTargets(role, {2, 1, 2}, "audio");
        Check(hot.Shape() == std::vector<size_t>{3, 2} &&
                  ValuesOf(hot) == std::vector<double>{0, 1, 1, 0, 0, 1},
              "one-hot media targets follow the class-index order");
    } catch (const std::exception& e) {
        Check(false, std::string("one-hot training classes fit the two outputs: ") + e.what());
    }
    bool refused = false;
    try {
        (void)cyxwiz::ItemTargets(role, {0}, "audio");
    } catch (const std::runtime_error& e) {
        refused = std::string(e.what()).find("class label 2") != std::string::npos;
    }
    Check(refused, "a held-out class cannot be mislabeled as a training class");
    role.classes = (std::numeric_limits<size_t>::max)();
    refused = false;
    try {
        (void)cyxwiz::ItemTargets(role, {1}, "audio");
    } catch (const std::exception& e) {
        refused = std::string(e.what()).find("tensor size limit") != std::string::npos;
    }
    Check(refused, "a one-hot width beyond the tensor byte budget fails before allocation");
}

// A batcher with a label column and no role transform refuses at its first
// batch (it once guessed float class numbers).
void TestNoTransformRefuses() {
    std::string refusal;
    try {
        cyxwiz::ArrowDatasetBatcher batcher(TableOf({0, 1, 0, 1}, "no_transform"), "label", 4, false, 1.0f, true);
        const auto batch = batcher.GetNextBatch();
        refusal = "built; targets " + ShapeOf(batch.labels);
    } catch (const std::exception& e) {
        refusal = e.what();
    }
    Check(refusal.find("target form") != std::string::npos,
          "a batcher with a label and no role transform refuses at its first batch (got '" + refusal + "')");
}

}  // namespace

int main() {
    const fs::path work = fs::temp_directory_path() / "cyxwiz_role_transform";
    std::error_code ignored;
    fs::remove_all(work, ignored);
    fs::create_directories(work);
    if (!cyxwiz::test::BeginTrainingOracleTest("test_role_transform")) return 1;
    cyxwiz::SetProjectCacheRoot((work / "project").string());

    const json fixture = LoadFixture();
    if (!fixture.empty()) {
        TestClassIndexTargetsForEveryKind(work, fixture);
        TestWeightedCrossEntropyWithOneHotNode(work, fixture);
        TestMediaRegression(work, fixture);
    }
    TestRoleBoundaries();
    TestSmokeRunTable();
    TestStratifiedRegressionSplit(work);
    TestSuppliedRoleGetsTargetTransform(work);
    TestBinaryLossNeedsTwoClasses(work);
    TestNoTransformRefuses();
    TestRunsTrain(work);

    if (const std::string problem = cyxwiz::test::TrainingDeviceProblem(); !problem.empty())
        Check(false, "training device: " + problem);
    fs::remove_all(work, ignored);
    if (g_failures > 0) {
        std::cout << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "Role transform passed\n";
    return 0;
}
