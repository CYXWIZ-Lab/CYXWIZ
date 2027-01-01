#include "batch_preview_source.h"

#include "arrow_dataset.h"
#include "audio_dataset_batcher.h"
#include "audio_features.h"
#include "audio_manifest.h"
#include "data_loader_presentation.h"
#include "data_registry.h"
#include "data_types.h"
#include "debug_sample_source.h"
#include "graph_topology_utils.h"
#include "image_batchers.h"
#include "media_row_filter.h"
#include "node_value_reader.h"
#include "normalize_from_training.h"
#include "parquet_backed_dataset.h"
#include "part_reader.h"
#include "path_text.h"
#include "recordings_batcher.h"
#include "run_pins.h"
#include "sequence_arrow_batcher.h"
#include "sparse_feature_dataset.h"
#include "training_batcher_setup.h"
#include "training_checkpoint.h"

#include <arrow/api.h>
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <utility>

namespace cyxwiz {

namespace {

using batch_view::Cell;
using batch_view::Part;
using batch_view::PreviewBatch;
using Preview = TypeOfData::Preview;

// The numbers of one row that a cell names.
constexpr size_t kNumbersInACell = 6;

double NumberAt(const Tensor& tensor, const void* data, size_t at) {
    switch (tensor.GetDataType()) {
        case DataType::Float32: return static_cast<const float*>(data)[at];
        case DataType::Float64: return static_cast<const double*>(data)[at];
        case DataType::Int32: return static_cast<const int32_t*>(data)[at];
        case DataType::Int64: return static_cast<double>(static_cast<const int64_t*>(data)[at]);
        case DataType::UInt8: return static_cast<const uint8_t*>(data)[at];
    }
    return 0.0;
}

// The first real values of a row, "0.12, -1.3, 4, ... (11)".
std::string NumbersText(const Tensor& tensor, const void* data, size_t row, size_t a_row, size_t real) {
    std::string text;
    const size_t shown = std::min(real, kNumbersInACell);
    for (size_t i = 0; i < shown; ++i) text += (i ? ", " : "") + fmt::format("{:.4g}", NumberAt(tensor, data, row * a_row + i));
    return real > shown ? text + ", ... (" + std::to_string(real) + ")" : text;
}

class RunBatches final : public batch_view::BatchPreviewSource {
public:
    explicit RunBatches(BatchPreviewRequest request) : request_(std::move(request)) {}

    bool Open(const Stopped& stopped, std::string& why) override {
        TrainingConfiguration& config = request_.config;
        auto& registry = DataRegistry::Instance();
        const int batch_size = config.batch_size;
        if (const auto images = registry.CopyImageDatasetEntry(config.dataset_name)) {
            std::shared_ptr<const LabelPolicy> labels;
            batcher_ = MakeImageBatcher(*images, config, batch_size, ImageSplitOf(config), stopped, &labels);
            class_names_ = images->ShownClassNames();
            ReadImageFiles();
        } else if (auto sounds = registry.CopyAudioDatasetEntry(config.dataset_name)) {
            if (!OpenSounds(WithoutExcludedFiles(std::move(*sounds), config.dataset_name, config), stopped, why)) return false;
        } else if (config.sequence_batch.enabled) {
            if (!OpenSequences(stopped, why)) return false;
        } else if (!OpenTable(stopped, why)) {
            return false;
        }
        if (stopped()) return false;
        if (class_names_.empty()) class_names_ = batcher_->ClassNames();
        batcher_->SetPhase(BatcherPhase::Train);
        batcher_->SetDropLast(config.drop_last);
        Begin();
        if (batcher_->GetNumBatches() > 0) return true;
        why = "The training part holds no batch: load more rows, or lower the batch size.";
        return false;
    }

    bool Read(size_t number, bool cells, PreviewBatch& out, const Stopped& stopped, std::string& why) override {
        if (number < next_) Begin();
        if (number >= batcher_->GetNumBatches()) {
            why = "The epoch has " + std::to_string(batcher_->GetNumBatches()) + " batches.";
            return false;
        }
        batcher_->SkipBatches(number - next_);
        next_ = number;
        if (stopped()) return false;
        const Batch batch = batcher_->GetNextBatch();
        ++next_;
        if (!batch.IsValid()) {
            why = "The epoch ended before this batch.";
            return false;
        }
        out.number = number;
        out.batches = batcher_->GetNumBatches();
        out.rows = batch.size;
        const size_t shown = cells ? std::min(batch.size, batch_view::kShownRows) : 0;
        out.row_ids.assign(batch.row_ids.begin(), batch.row_ids.begin() + static_cast<std::ptrdiff_t>(std::min(shown, batch.row_ids.size())));
        if (batch.HasFields()) {
            for (const BatchField& field : batch.fields) {
                const DataPin* pin = PinNamed(field.name);
                AddPart(out, field.name, field.values, field.lengths, batch.size, shown, pin && pin->from == DataPin::From::Label);
            }
            return true;
        }
        if (batch.HasSparseFeatures()) {
            Part part;
            part.name = NameOf(false);
            part.shape = "sparse " + TensorShapeText({batch.sparse_features->rows, batch.sparse_features->columns});
            for (size_t r = 0; r < shown; ++r) part.cells.push_back({"sparse values", {}});
            out.parts.push_back(std::move(part));
        } else {
            AddPart(out, NameOf(false), batch.data, batch.lengths, batch.size, shown, false);
        }
        if (TensorHasValues(batch.labels)) AddPart(out, NameOf(true), batch.labels, {}, batch.size, shown, true);
        return true;
    }

private:
    void Begin() {
        const int seed = request_.config.dataloader_seed;
        if (seed >= 0) batcher_->BeginEpoch(TrainingEpochSeed(static_cast<uint64_t>(seed), 1));
        else batcher_->Reset();
        next_ = 0;
    }

    bool OpenSounds(const DataRegistry::AudioDatasetEntry& sounds, const Stopped& stopped, std::string& why) {
        TrainingConfiguration& config = request_.config;
        manifest_ = sounds.manifest;
        folder_ = sounds.folder_path;
        files_ = sounds.files;
        if (sounds.paired) {
            auto recordings = MakeRecordingsBatcher(sounds, config, config.batch_size, AudioTrainingSplit(config));
            ApplyAudioInputShape(recordings->FeatureShape(), config);
            batcher_ = std::move(recordings);
        } else {
            std::shared_ptr<const LabelPolicy> labels;
            auto clips = MakeAudioTrainingBatcher(sounds, config, config.batch_size, AudioTrainingSplit(config), &labels);
            if (clips->GetNumSamples() == 0) {
                why = "The recordings hold none that training can read.";
                return false;
            }
            ApplyAudioInputShape(clips->FeatureShape(), config);
            (void)ReadAugmentationRecordings(*clips, config);
            batcher_ = std::move(clips);
        }
        batcher_->PrepareData(stopped);
        (void)batcher_->PrepareFittedSteps(config.fitted_steps, config.fitted_steps.empty(), stopped);
        return true;
    }

    bool OpenTable(const Stopped& stopped, std::string& why) {
        TrainingConfiguration& config = request_.config;
        DebugSampleRequest table;
        table.nodes = &request_.nodes;
        table.links = &request_.links;
        table.roots = request_.roots;
        table.cache_config = request_.cache_config;
        table.stop = stopped;
        if (why = PrepareDebugTable(config, table); !why.empty()) {
            if (stopped()) why.clear();
            return false;
        }
        auto& registry = DataRegistry::Instance();
        const std::string& name = config.dataset_name;
        const std::string& label = config.dataset_roles.train.label_column;
        const auto memory = registry.GetArrowDataset(name);
        if (config.loader_pins.OfTable()) return OpenPins(memory, label, stopped, why);
        if (memory) {
            set_ = BuildArrowTrainingBatchers(config, memory, label, config.batch_size);
            // A run converts the whole table once and keeps it, on the device when
            // it fits. For a few rows on a screen each batch is made alone.
            if (set_.arrow_train) set_.arrow_train->SetDeviceResidentFeatures(false);
        } else if (const auto disk = registry.GetParquetBackedDataset(name)) {
            set_ = BuildParquetTrainingBatchers(config, disk, label, config.batch_size);
        } else if (const auto sparse = registry.GetSparseFeatureDataset(name)) {
            ResolvedTabularDatasets datasets;
            datasets.train_sparse = sparse;
            auto built = BuildResolvedTabularTrainingBatchers(config, datasets, config.batch_size);
            if (!built.ok()) {
                why = built.error_message;
                return false;
            }
            set_ = std::move(built.batchers);
        } else {
            why = NotLoaded(name);
            return false;
        }
        if (!set_.train) {
            why = "No training batches could be made of " + (name.empty() ? "the data" : "'" + name + "'") + ".";
            return false;
        }
        // Normalize's values from the Train rows, as a run measures them at its start.
        if (config.preprocessing.NormalizeMeasuresAtRunStart()) {
            if (!MeasureNormalizationOnTrain(*set_.train, config.preprocessing, why)) {
                why = "Normalize could not measure the training rows: " + why;
                return false;
            }
            ApplyNormalization(config.preprocessing, *set_.train);
        }
        // The set owns it.
        batcher_ = std::shared_ptr<IBatcher>(std::shared_ptr<IBatcher>{}, set_.train);
        return true;
    }

    // A table given by pins with names.
    bool OpenPins(const std::shared_ptr<ArrowDataset>& table, const std::string& label, const Stopped& stopped, std::string& why) {
        TrainingConfiguration& config = request_.config;
        if (!table) {
            why = "Pins with names read a table in memory, and " + (config.dataset_name.empty() ? "the data" : "'" + config.dataset_name + "'") +
                  " is not one: raise the data budget in Preferences.";
            return false;
        }
        std::shared_ptr<const LabelPolicy> labels;
        const auto pins = MakePinsBatcher(config, table->GetArrowTable(), label, config.batch_size, labels);
        (void)pins->PrepareFittedSteps(config.fitted_steps, config.fitted_steps.empty(), stopped);
        if (config.preprocessing.NormalizeMeasuresAtRunStart()) {
            if (!MeasureNormalizationOnTrain(*pins, config.preprocessing, why)) {
                why = "Normalize could not measure the training rows: " + why;
                return false;
            }
            ApplyNormalization(config.preprocessing, *pins);
        }
        schema_ = table->GetSchema();
        pins_ = pins.get();
        batcher_ = pins;
        return true;
    }

    const DataPin* PinNamed(const std::string& name) const {
        for (const DataPin& pin : request_.config.loader_pins.pins)
            if (pin.name == name) return &pin;
        return nullptr;
    }

    // What the table holds for the rows of a pin read from one column of
    // text; empty: it is read from others, and its numbers are shown.
    std::vector<std::string> TextsOf(const std::string& name, std::vector<int64_t> rows) const {
        std::vector<std::string> texts;
        const DataPin* pin = PinNamed(name);
        const auto field = pin && schema_ && pin->columns.size() == 1 ? schema_->GetFieldByName(pin->columns.front()) : nullptr;
        std::string error;
        if (field && arrow::is_base_binary_like(field->type()->id()))
            (void)batcher_->ColumnTextAtRows(pin->columns.front(), rows, texts, error);
        return texts;
    }

    // Token windows, or tagged sentences.
    bool OpenSequences(const Stopped& stopped, std::string& why) {
        TrainingConfiguration& config = request_.config;
        auto& registry = DataRegistry::Instance();
        std::string name = config.dataset_name;
        const bool steps = config.training_data_needs_pipeline_run || config.preprocessing_domain == PreprocessingDomain::Text;
        if (const int feeder = steps ? TrainingInputFeeder(request_.nodes, request_.links) : -1; feeder >= 0) {
            const auto prepared = PrepareStepResult(request_.nodes, request_.links, feeder, registry, request_.roots, request_.cache_config, stopped);
            if (prepared.cancelled) return false;
            if (!prepared.ok) {
                why = "The data steps before the Data Split failed: " + prepared.error;
                return false;
            }
            name = prepared.dataset;
        }
        const auto memory = registry.GetArrowDataset(name);
        SequenceWindowSource file;
        if (!memory) file.file = registry.GetParquetBackedDataset(name);
        if (!memory && file.Empty()) {
            why = NotLoaded(name);
            return false;
        }
        auto built = memory ? BuildSequenceBatcherFromArrowDataset(memory, config, config.batch_size,
                                                                   registry.GetArrowDataset(config.dataset_roles.dev.dataset_name),
                                                                   registry.GetArrowDataset(config.dataset_roles.test.dataset_name))
                            : BuildSequenceBatcherFromWindowSources(file, config, config.batch_size);
        if (!built.success()) {
            why = built.error_message;
            return false;
        }
        batcher_ = std::move(built.batcher);
        return true;
    }

    static std::string NotLoaded(const std::string& name) {
        return (name.empty() ? "The graph's data" : "'" + name + "'") + " is not loaded. Press Apply in the Data Input's dialog.";
    }

    void ReadImageFiles() {
        const auto index = DataRegistry::Instance().GetArrowDataset(DataRegistry::ImageIndexName(request_.config.dataset_name));
        const auto table = index ? index->GetArrowTable() : nullptr;
        if (table) image_paths_ = table->GetColumnByName("path");
    }

    const DataPin* PinOf(bool label) const {
        const auto pin = std::find_if(request_.pins.begin(), request_.pins.end(),
                                      [label](const DataPin& p) { return (p.from == DataPin::From::Label) == label; });
        return pin == request_.pins.end() ? nullptr : &*pin;
    }
    std::string NameOf(bool label) const {
        const DataPin* pin = PinOf(label);
        return pin ? pin->name : label ? kLabelsPin : kDataPin;
    }

    std::filesystem::path FileOf(int64_t row) const {
        if (row < 0) return {};
        if (image_paths_) {
            if (row >= image_paths_->length()) return {};
            const auto cell = image_paths_->GetScalar(row);
            return cell.ok() && (*cell)->is_valid ? PathFromText((*cell)->ToString()) : std::filesystem::path();
        }
        const auto at = static_cast<size_t>(row);
        if (at < files_.size()) return files_[at];
        return manifest_ && at < manifest_->rows.size() ? folder_ / PathFromText(manifest_->rows[at].path) : std::filesystem::path();
    }

    // A part's shape, lengths, and the cells of its first rows.
    void AddPart(PreviewBatch& out, const std::string& name, const Tensor& values, const Tensor& lengths, size_t rows, size_t shown, bool label) {
        Part part;
        part.name = name;
        part.shape = TensorText(values);
        const std::vector<size_t>& shape = values.Shape();
        const size_t a_row = rows > 0 ? values.NumElements() / rows : 0;
        if (TensorHasValues(lengths) && shape.size() > 1) {
            const int32_t* steps = lengths.ReadData<int32_t>();
            part.lengths.assign(steps, steps + std::min(rows, lengths.NumElements()));
            part.steps = shape[1];
            part.values_a_step = part.steps > 0 ? std::max<size_t>(1, a_row / part.steps) : 1;
        }
        // The pin's type says how a cell is shown; a recording's features and a
        // picture's pixels are shown as the file they come from.
        const DataPin* pin = manifest_ && manifest_->paired ? PinNamed(name) : nullptr;
        const auto holds = [&](const char* type) { return !label && pin && pin->type == type; };
        const DataPin* of_table = pins_ && !label ? PinNamed(name) : nullptr;
        // A table's cell that names a file is shown as its type shows one.
        const auto type = of_table ? TypesOfData::Instance().Find(of_table->type) : nullptr;
        const PartReader* named = type && (type->preview == Preview::Picture || type->preview == Preview::Sound) ? pins_->Find(name) : nullptr;
        const bool from_file = !label && (named || image_paths_ || (manifest_ && !manifest_->paired) || holds(kSoundType));
        const bool words = holds(kTextType), speaker = holds(kCategoryType);
        const std::vector<std::string> texts = label ? std::vector<std::string>() : TextsOf(name, out.row_ids);
        part.preview = from_file ? (named ? type->preview : image_paths_ ? Preview::Picture : Preview::Sound) : words || !texts.empty() ? Preview::Text : Preview::Value;
        // Read from the device only when a cell shows its numbers.
        const void* data = shown > 0 && !from_file && !words && !speaker && texts.empty() ? values.ReadData() : nullptr;
        for (size_t r = 0; r < shown; ++r) {
            const int64_t row = r < out.row_ids.size() ? out.row_ids[r] : -1;
            const AudioManifestRow* recording = manifest_ && row >= 0 && static_cast<size_t>(row) < manifest_->rows.size()
                                                    ? &manifest_->rows[static_cast<size_t>(row)] : nullptr;
            Cell cell;
            if (from_file) {
                cell.file = named && row >= 0 ? PathFromText(named->FileOfRow(static_cast<size_t>(row))) : FileOf(row);
                cell.text = r < texts.size() ? texts[r] : row < 0 ? std::string() : batcher_->SourceSampleName(static_cast<size_t>(row));
            } else if (words || speaker) {
                if (recording) cell.text = words ? recording->text : recording->speaker;
            } else if (!texts.empty()) {
                if (r < texts.size()) cell.text = texts[r];
            } else {
                const size_t real = r < part.lengths.size() && part.steps > 0
                                        ? std::min(a_row, static_cast<size_t>(std::max(part.lengths[r], 0)) * part.values_a_step) : a_row;
                cell.text = label ? LabelText(values, data, r, a_row) : NumbersText(values, data, r, a_row, real);
            }
            part.cells.push_back(std::move(cell));
        }
        out.parts.push_back(std::move(part));
    }

    // A class by its name, from its number or its one-hot row.
    std::string LabelText(const Tensor& labels, const void* data, size_t row, size_t a_row) const {
        const size_t classes = class_names_.size();
        const bool one_hot = a_row == classes && labels.GetDataType() == DataType::Float32;
        if (classes > 0 && (a_row == 1 || one_hot)) {
            size_t at = 0;
            if (a_row == 1) {
                const double number = NumberAt(labels, data, row);
                if (number < 0.0 || number != std::floor(number) || number >= static_cast<double>(classes))
                    return NumbersText(labels, data, row, a_row, a_row);
                at = static_cast<size_t>(number);
            } else {
                for (size_t c = 1; c < classes; ++c)
                    if (NumberAt(labels, data, row * a_row + c) > NumberAt(labels, data, row * a_row + at)) at = c;
            }
            return class_names_[at];
        }
        return NumbersText(labels, data, row, a_row, a_row);
    }

    BatchPreviewRequest request_;
    TrainingBatcherSet set_;
    std::shared_ptr<IBatcher> batcher_;
    const PinsBatcher* pins_ = nullptr;  // batcher_ of a table given by pins with names
    size_t next_ = 0;  // the batch the batcher gives next
    std::vector<std::string> class_names_;
    std::shared_ptr<const AudioManifest> manifest_;
    std::filesystem::path folder_;
    std::vector<std::filesystem::path> files_;
    std::shared_ptr<arrow::ChunkedArray> image_paths_;  // by image number
    std::shared_ptr<arrow::Schema> schema_;  // of a table given by pins with names
};

}  // namespace

std::string UseLoaderSettings(TrainingConfiguration& config, const std::map<std::string, std::string>& parameters) {
    std::string error;
    LoaderSettings loader = ReadLoaderSettings(parameters, error);
    if (!error.empty()) return error;
    config.loader = std::move(loader);
    const auto text = [&](const char* key) {
        const auto value = parameters.find(key);
        return value == parameters.end() ? std::string() : value->second;
    };
    int number = 0;
    if (ReadNodeNumber(text("batch_size"), number) && number > 0) config.batch_size = number;
    if (ReadNodeNumber(text("seed"), number)) config.dataloader_seed = std::max(number, 0);
    if (const std::string shuffle = text("shuffle"); !shuffle.empty()) config.shuffle = shuffle == "true";
    if (const std::string drop = text("drop_last"); !drop.empty()) config.drop_last = drop == "true";
    if (!text("balance_classes").empty()) {
        const loader_view::Settings settings(parameters);
        config.balance_mode = loader_view::BalanceMode(settings);
        config.balance_classes = config.balance_mode != "none";
        config.balance_target = settings.Text("balance_target");
        config.balance_seed = std::max(0, settings.Int("balance_seed"));
    }
    // Each batch is read when the screen asks for it.
    config.prefetch_factor = 0;
    return LoaderSettingsConflict(config.loader, config.balance_classes, config.batch_size);
}

std::unique_ptr<batch_view::BatchPreviewSource> MakeBatchPreviewSource(BatchPreviewRequest request) {
    return std::make_unique<RunBatches>(std::move(request));
}

}  // namespace cyxwiz
