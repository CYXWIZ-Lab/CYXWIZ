#include "data_loader_facts.h"

#include "arrow_dataset.h"
#include "async_task_manager.h"
#include "audio_manifest.h"
#include "column_role_exclusions.h"
#include "data_registry.h"
#include "graph_compiler.h"
#include "graph_label_column.h"
#include "graph_node_factory.h"
#include "image_utils.h"
#include "model_cut_contract.h"
#include "node_value_reader.h"
#include "parquet_backed_dataset.h"
#include "path_text.h"
#include "training_batcher_setup.h"

#include <arrow/api.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <utility>

namespace cyxwiz {

// What the worker finds; read once `done` is true.
struct DataLoaderFacts::Look {
    std::atomic<bool> done{false};
    SetColumns set;
    std::vector<std::vector<std::string>> readable_as;
};

namespace {

// The rows of a file on disk a look takes its cells from.
constexpr int64_t kRowsReadFromDisk = 20000;

const gui::MLNode* NodeById(const std::vector<gui::MLNode>& nodes, int id) {
    const auto node = std::find_if(nodes.begin(), nodes.end(), [id](const gui::MLNode& n) { return n.id == id; });
    return node == nodes.end() ? nullptr : &*node;
}

std::string Parameter(const gui::MLNode& node, const char* key) {
    const auto value = node.parameters.find(key);
    return value == node.parameters.end() ? std::string() : value->second;
}

// The node whose table the loader's rows come from: the Data Input, or the last
// step before the Data Split. Null: nothing is linked.
const gui::MLNode* FeederOf(const gui::MLNode& loader, const DataLoaderFacts::Graph& graph) {
    const gui::MLNode* at = &loader;
    for (size_t steps = 0; steps <= graph.nodes.size(); ++steps) {
        if (at->inputs.empty()) return nullptr;
        const auto link = std::find_if(graph.links.begin(), graph.links.end(),
                                       [&](const gui::NodeLink& l) { return l.to_pin == at->inputs.front().id; });
        at = link == graph.links.end() ? nullptr : NodeById(graph.nodes, link->from_node);
        if (!at || at->type != gui::NodeType::DataSplit) return at;
    }
    return nullptr;
}

double TrainShare(const gui::MLNode& loader, const DataLoaderFacts::Graph& graph) {
    for (const auto& link : graph.links) {
        if (loader.inputs.empty() || link.to_pin != loader.inputs.front().id) continue;
        const gui::MLNode* split = NodeById(graph.nodes, link.from_node);
        double share = 0.0;
        if (split && split->type == gui::NodeType::DataSplit && ReadNodeNumber(Parameter(*split, "train_ratio"), share) &&
            share > 0.0 && share <= 1.0)
            return share;
    }
    return loader_view::Facts{}.train_share;
}

// The steps of the graph that change a row at random; empty when an extension
// does not say.
std::optional<bool> ChangesRowsAtRandom(const TrainingConfiguration& config) {
    const auto& pictures = config.image_augmentation;
    const auto& sound = config.audio_preprocessing;
    if (pictures.mix != image::BatchMix::None ||
        std::any_of(pictures.ops.begin(), pictures.ops.end(), [](const image::ImageOp& op) { return image::IsRandomImageOp(op.kind); }) ||
        (sound.has_augmentation && (sound.augmentation.OnWaveforms() || sound.augmentation.OnFeatures())))
        return true;
    ModelCutContract model;
    std::string error;
    if (!DescribeModelCuts(config, model, error)) return std::nullopt;
    bool known = true;
    for (const CutUnit& unit : model.units) {
        if (unit.draws_random && *unit.draws_random) return true;
        known = known && unit.draws_random.has_value();
    }
    return known ? std::optional<bool>(false) : std::nullopt;
}

std::string WhyNoClasses(const TrainingConfiguration& config) {
    if (config.is_time_series) return "the model learns the next values of a series";
    switch (config.target.value_kind) {
        case TargetValueKind::Continuous: return "the model learns a number";
        case TargetValueKind::TimeToEvent: return "the label is a time";
        case TargetValueKind::TokenIds: return "the model learns the next token";
        case TargetValueKind::Sound: return "the model learns a sound";
        case TargetValueKind::Pairs: return "the model learns which rows belong together";
        default: return config.sequence_batch.enabled ? "each token has a label of its own" : "";
    }
}

// How the loss reads a table's label, however the column is stored. Empty: a
// tag for each token, which is as its column.
std::string LabelType(const TrainingConfiguration& config) {
    if (config.sequence_batch.enabled) return {};
    return RunLabelMode(config) == LabelMode::None ? kNumbersType : kCategoryType;
}

std::vector<std::vector<std::string>> TypesThatRead(const std::vector<ColumnSample>& samples) {
    std::vector<std::vector<std::string>> types(samples.size());
    for (size_t i = 0; i < samples.size(); ++i)
        for (const TypeChoice& choice : TypesOfColumn(samples[i])) types[i].push_back(choice.type->id);
    return types;
}

}  // namespace

DataLoaderFacts::DataLoaderFacts() = default;
DataLoaderFacts::~DataLoaderFacts() = default;

bool DataLoaderFacts::Refresh(const gui::MLNode& loader, const Graph& graph) {
    auto& registry = DataRegistry::Instance();
    const gui::MLNode* input = gui::DataInputUpstreamOf(loader, graph.nodes, graph.links);
    const gui::MLNode* feeder = FeederOf(loader, graph);
    std::string dataset;
    if (feeder) dataset = feeder->type == gui::NodeType::DataInput ? Parameter(*feeder, "dataset_name")
                          : graph.step_result ? graph.step_result(feeder->id) : std::string();
    const std::shared_ptr<ArrowDataset> memory = dataset.empty() ? nullptr : registry.GetArrowDataset(dataset);
    const std::shared_ptr<ParquetBackedDataset> disk = dataset.empty() || memory ? nullptr : registry.GetParquetBackedDataset(dataset);

    ColumnSettings settings;
    if (input) {
        settings.label = DataInputLabelColumn(*input);
        std::string error;
        ReadColumnTypes(Parameter(*input, kColumnTypesParameter), settings.types, error);
        for (auto& [column, role] : RoleKeptOutColumns(*input, settings.label, nullptr)) settings.kept_out.push_back(std::move(column));
    }
    std::string label_type;
    if (const TrainingConfiguration* latest = graph.compiled ? graph.compiled : graph.latest; latest && latest->loss_node_id >= 0) {
        if (settings.label.empty()) settings.label = latest->dataset_roles.train.label_column;
        settings.more_targets = TrainingTargetColumns(*latest, TrainingLabelColumn(*latest, settings.label));
        if (!settings.more_targets.empty()) settings.more_targets.erase(settings.more_targets.begin());  // the label
        label_type = LabelType(*latest);
    }
    const std::string weight_column = Parameter(loader, loader_keys::kWeightColumn);
    if (!weight_column.empty()) settings.kept_out.push_back(weight_column);
    const double train_share = TrainShare(loader, graph);

    // What the facts are made of; the compile's part is short enough to say.
    std::string look_key, key = input ? std::to_string(input->id) + "\n" + input->name : "none";
    if (memory || disk) {
        const void* held = memory ? static_cast<const void*>(memory->GetArrowTable().get()) : static_cast<const void*>(disk.get());
        look_key = dataset + "\n" + std::to_string(reinterpret_cast<uintptr_t>(held)) + "\n" +
                   std::to_string(memory ? memory->GetNumRows() : disk->GetNumRows()) + "\n" + settings.label + "\n" +
                   ColumnTypesText(settings.types) + "\n" + std::to_string(TypesOfData::Instance().Generation());
        for (const std::string& column : settings.kept_out) look_key += "\n" + column;
        look_key += "\ntargets";
        for (const std::string& column : settings.more_targets) look_key += "\n" + column;
    }
    const std::optional<bool> random = graph.compiled ? ChangesRowsAtRandom(*graph.compiled) : std::nullopt;
    std::string no_classes = graph.compiled ? WhyNoClasses(*graph.compiled) : std::string();

    loader_view::Facts facts;
    RecordingColumns recordings;
    facts.linked = input != nullptr;
    if (input) facts.source = input->name;
    facts.train_share = train_share;
    facts.random = random;
    facts.weight_column = weight_column;
    if (memory || disk) {
        facts.loaded = facts.table = true;
        facts.rows = memory ? memory->GetNumRows() : disk->GetNumRows();
        if (settings.label.empty() && no_classes.empty()) no_classes = "no label column is chosen on the Data Input";
    } else if (const auto pictures = dataset.empty() ? std::nullopt : registry.CopyImageDatasetEntry(dataset)) {
        facts.loaded = true;
        facts.rows = static_cast<int64_t>(pictures->num_images);
        facts.set = FolderColumns(kPictureType, true);
    } else if (const auto sounds = dataset.empty() ? std::nullopt : registry.CopyAudioDatasetEntry(dataset)) {
        facts.loaded = true;
        facts.rows = static_cast<int64_t>(sounds->num_samples);
        if (sounds->paired) {
            recordings = {sounds->filename_col, sounds->text_col, sounds->speaker_col, sounds->durations_col};
            const auto add = [&](const std::string& column, const char* type) {
                if (!column.empty()) facts.set.push_back({column, type, SetColumn::Known::Chosen, true, false});
            };
            add(recordings.audio, kSoundType);
            add(recordings.text, kTextType);
            add(recordings.speaker, kCategoryType);
            add(recordings.durations, kNumberListType);
            no_classes.clear();
        } else {
            facts.set = FolderColumns(kSoundType, !sounds->Unlabeled());
            if (sounds->Unlabeled()) no_classes = "the recordings have no labels";
            facts.one_length = sounds->clip_mode != AudioClipMode::Whole;
        }
    }
    facts.no_classes = std::move(no_classes);
    key += "\n" + dataset + "\n" + std::to_string(facts.rows) + "\n" + std::to_string(train_share) + "\n" + facts.no_classes + "\n" +
           (random ? *random ? "random" : "fixed" : "") + "\n" + label_type + "\n" + weight_column + "\n" + look_key + "\n" + std::to_string(facts.set.size()) +
           (facts.one_length ? "\none length" : "") + "\n" + recordings.audio + "\n" + recordings.text + "\n" + recordings.speaker + "\n" +
           recordings.durations;

    if (look_key != look_key_) {
        look_key_ = look_key;
        look_read_ = false;
        look_ = look_key.empty() ? nullptr : std::make_shared<Look>();
        if (look_) {
            const std::string folder = input ? PathText(PathFromText(Parameter(*input, "file_path")).parent_path()) : std::string();
            AsyncTaskManager::Instance().RunAsync("Finding the types of the columns of " + dataset,
                [look = look_, memory, disk, settings, folder](LambdaTask&) {
                    ColumnSampleOptions options;
                    options.label = settings.label;
                    options.folder = folder;
                    options.rows_in_all = static_cast<size_t>(memory ? memory->GetNumRows() : disk->GetNumRows());
                    const std::shared_ptr<arrow::Table> table = memory ? memory->GetArrowTable() : disk->ReadSpreadRowGroups(kRowsReadFromDisk);
                    if (table) {
                        // The samples hold the cells they looked at: only what they say is kept.
                        const std::vector<ColumnSample> samples = SampleColumns(*table, options);
                        look->set = TableColumns(*table->schema(), settings, &samples);
                        look->readable_as = TypesThatRead(samples);
                    }
                    look->done = true;
                });
        }
    }
    const bool found = look_ && look_->done;
    if (key == key_ && found == look_read_) return false;
    key_ = std::move(key);
    look_read_ = found;
    if (memory || disk) {
        const std::shared_ptr<arrow::Schema> schema = memory ? memory->GetSchema() : disk->GetSchema();
        facts.looking = !found;
        if (found && !look_->set.empty()) {
            facts.set = look_->set;
            facts.readable_as = look_->readable_as;
        } else if (schema) {
            facts.set = TableColumns(*schema, settings);
        }
        for (SetColumn& column : facts.set)
            if (column.label && !label_type.empty()) column.type = label_type;
        for (int i = 0; schema && i < schema->num_fields(); ++i) {
            const auto& field = schema->field(i);
            if (arrow::is_numeric(field->type()->id()) && field->name().rfind("__", 0) != 0) facts.number_columns.push_back(field->name());
        }
    }
    facts_ = std::move(facts);
    recordings_ = std::move(recordings);
    return true;
}

}  // namespace cyxwiz
