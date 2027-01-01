#include "smoke_run_executor.h"
#include "smoke_run_recipe.h"
#include "speech_batcher.h"
#include "loss_node_types.h"

#include <cstdint>
#include <cyxwiz/device.h>
#include "classification_decision.h"

#include "data_registry.h"
#include "arrow_dataset.h"
#include "audio_dataset_batcher.h"
#include "image_batchers.h"
#include "image_pipeline_preview.h"
#include "debug_run_paths.h"
#include <fstream>
#include <nlohmann/json.hpp>
#include "studio_debugger_presentation.h"
#include "training_executor.h"
#include "debug_batch_inspector.h"
#include "debug_sample_source.h"
#include "debug_preparation.h"
#include "normalize_from_training.h"
#include "debug_numerics.h"
#include "error_codes.h"
#include "graph_training_prep.h"
#include "metric_learning_sampling.h"
#include "model_builder.h"
#include "optimizer_step.h"
#include "training_input_preparation.h"
#include "sparse_feature_dataset_batcher.h"
#include "training_batcher_setup.h"
#include "training_pass.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <sstream>

namespace cyxwiz {

namespace {

constexpr int kThumbnailEdge = 180;
constexpr size_t kMaxGalleryBytes = 5 * 1024 * 1024;

std::filesystem::path GalleryPath(const std::string& run_id) {
    if (run_id.empty() || run_id.size() > 128 ||
        run_id.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-_") != std::string::npos)
        return {};
    const auto root = GetDebugRunStoreRoot();
    return root.empty() ? std::filesystem::path{} : root / run_id / "first-batch.cbor";
}

std::vector<size_t> ShapeOf(const Tensor& t) {
    return t.Shape();
}

// Keep only the first real image batch. Soft targets (such as mixup) do
// not have a single ground truth, so they must not get correctness badges.
void InspectImages(SmokeRunResult& result, const ImageDatasetBatcher& source,
                   const Batch& batch, const Tensor& predictions, const TrainingConfiguration& config) {
    const auto& shape = predictions.Shape();
    if (batch.row_ids.size() != batch.size || batch.size > 32 ||
        batch.labels.GetDataType() != DataType::Int32 || batch.labels.NumElements() != batch.size ||
        predictions.GetDataType() != DataType::Float32 || shape.size() != 2 ||
        shape[0] != batch.size || shape[1] < 2 || shape[1] > 1024 ||
        ClassificationDecisionModeForLoss(config.loss_type) != ClassificationDecisionMode::MulticlassScores)
        return;
    const auto* scores = predictions.ReadData<float>();
    const auto* labels = batch.labels.ReadData<int32_t>();
    result.classes = source.ClassNames();
    for (size_t i = 0; i < batch.size; ++i) {
        const size_t row = static_cast<size_t>(batch.row_ids[i]);
        if (row >= source.Files().size() || labels[i] < 0 || static_cast<size_t>(labels[i]) >= shape[1]) continue;
        SmokeImage image;
        image.row = row;
        const auto& path = source.Files()[row];
        image.source = path.substr(path.find_last_of("/\\") + 1);
        auto picture = ReadSourceThumbnail(path, kThumbnailEdge);
        if (!picture.rgba.empty()) image.preview = std::make_shared<const PreviewPicture>(std::move(picture));
        image.label = labels[i];
        auto& p = image.probabilities;
        ClassificationClassProbabilities(scores + i * shape[1], shape[1],
                                           ClassificationDecisionMode::MulticlassScores, p);
        image.predicted = static_cast<int>(std::max_element(p.begin(), p.end()) - p.begin());
        result.images.push_back(std::move(image));
    }
}

// Prepare the graph's training source before selecting a sampler. In particular,
// a text step can replace a table with sparse features or rename the target.
void PrepareTable(TrainingConfiguration& config, const std::vector<gui::MLNode>& nodes,
                  const std::vector<gui::NodeLink>& links, const SmokeRunOptions& options) {
    DebugSampleRequest request;
    request.nodes = &nodes;
    request.links = &links;
    request.roots = options.roots;
    request.cache_config = options.cache_config;
    request.stop = options.should_stop;
    request.preparation = options.preparation;
    if (const auto reason = PrepareDebugTable(config, request); !reason.empty()) throw std::runtime_error(reason);
    config.prefetch_factor = 0;  // Do not read ahead past the requested batches.
}

TrainingBatcherSet TableBatchers(TrainingConfiguration& config, int batch_size) {
    auto& data = DataRegistry::Instance();
    const auto& name = config.dataset_name;
    auto& roles = config.dataset_roles;
    if (roles.dev.IsSupplied() || roles.test.IsSupplied() || data.IsSparseFeatureDataset(name)) {
        LaunchBlock block;
        if (!ValidateSuppliedRolePreflight(roles, config, block))
            throw std::runtime_error(block.error_message.empty() ? block.detail : block.error_message);
        ResolvedTabularDatasets sets;
        const auto fill = [&](const auto& role, auto& table, auto& disk, auto& sparse) {
            if (role.dataset_name.empty() || role.joined_to_training) return;
            table = data.GetArrowDataset(role.dataset_name);
            if (!table) disk = data.GetParquetBackedDataset(role.dataset_name);
            if (!table && !disk) sparse = data.GetSparseFeatureDataset(role.dataset_name);
        };
        fill(roles.train, sets.train_arrow, sets.train_parquet, sets.train_sparse);
        fill(roles.dev, sets.dev_arrow, sets.dev_parquet, sets.dev_sparse);
        fill(roles.test, sets.test_arrow, sets.test_parquet, sets.test_sparse);
        auto built = BuildResolvedTabularTrainingBatchers(config, sets, batch_size);
        if (!built.ok()) throw std::runtime_error(built.error_message);
        return std::move(built.batchers);
    }
    if (auto table = data.GetArrowDataset(name))
        return BuildArrowTrainingBatchers(config, table, roles.train.label_column, batch_size);
    if (auto disk = data.GetParquetBackedDataset(name))
        return BuildParquetTrainingBatchers(config, disk, roles.train.label_column, batch_size);
    throw std::runtime_error("Load the training dataset " + name + " before running Smoke.");
}

DebugTraceRecord MakeSmokeRecord(const std::string& run_id,
                                 const std::string& phase,
                                 DebugTraceRole role,
                                 int node_id,
                                 const std::string& status,
                                 const std::vector<size_t>& input_shape = {},
                                 const std::vector<size_t>& output_shape = {}) {
    DebugTraceRecord record = DebugNodeTraceContract::Make(
        run_id,
        node_id,
        phase.starts_with("DataPipeline") ? "Data Input" : "SmokeRun",
        phase.starts_with("DataPipeline") ? "DataInput" : "SmokeRun",
        phase,
        role,
        input_shape,
        output_shape,
        "float32",
        "Runtime",
        status);
    DebugNodeTraceContract::AttachDiagnosticContext(
        record,
        phase.starts_with("DataPipeline") ? "data_pipeline" : "smoke_run",
        "SmokeRunExecutor",
        "cyxwiz-engine/src/core/smoke_run_executor.cpp",
        "cyxwiz::SmokeRunExecutor::Run");
    record.payload["success"] = status == "ok";
    return record;
}

} // namespace

bool SmokeRunResult::SaveGallery(const std::string& run_id) const {
    try {
        const auto path = GalleryPath(run_id);
        if (path.empty() || images.empty() || images.size() > 32 || classes.size() > 1024) return false;
        auto items = nlohmann::json::array();
        for (const auto& image : images) {
            const auto& picture = image.preview;
            auto& item = items.emplace_back(nlohmann::json{
                {"row", image.row}, {"name", image.source.substr(image.source.find_last_of("/\\") + 1)},
                {"label", image.label}, {"predicted", image.predicted}, {"probabilities", image.probabilities}});
            if (picture) {
                item["width"] = picture->width;
                item["height"] = picture->height;
                item["pixels"] = nlohmann::json::binary(picture->rgba);
            }
        }
        auto bytes = nlohmann::json::to_cbor({{"version", 1}, {"run", run_id}, {"classes", classes},
                                              {"images", std::move(items)}});
        if (bytes.size() > kMaxGalleryBytes) return false;
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        out.close();
        return out.good();
    } catch (const std::exception&) {
        return false;
    }
}

bool SmokeRunResult::LoadGallery(const std::string& run_id) {
    // Decode only a bounded run-local file. Raw RGBA avoids invoking an
    // image codec on untrusted recording data. Publish the whole batch at once.
    try {
        const auto path = GalleryPath(run_id);
        if (path.empty()) return false;
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        const auto size = static_cast<std::streamoff>(in.tellg());
        if (size <= 0 || size > static_cast<std::streamoff>(kMaxGalleryBytes)) return false;
        std::vector<uint8_t> bytes(static_cast<size_t>(size));
        if (!in.seekg(0).read(reinterpret_cast<char*>(bytes.data()), size)) return false;
        auto data = nlohmann::json::from_cbor(bytes);
        const auto& names = data.at("classes");
        const auto& items = data.at("images");
        if (data.at("version") != 1 || data.at("run") != run_id || !names.is_array() || names.size() > 1024 ||
            !items.is_array() || items.empty() || items.size() > 32) return false;
        std::vector<SmokeImage> batch;
        for (const auto& item : items) {
            SmokeImage image;
            const auto& scores = item.at("probabilities");
            if (!scores.is_array() || scores.size() < 2 || scores.size() > 1024) return false;
            item.at("row").get_to(image.row);
            item.at("name").get_to(image.source);
            item.at("label").get_to(image.label);
            item.at("predicted").get_to(image.predicted);
            scores.get_to(image.probabilities);
            const auto valid = [&](int id) { return id >= 0 && static_cast<size_t>(id) < scores.size(); };
            if (!valid(image.label) || !valid(image.predicted) || image.source.find_first_of("/\\") != std::string::npos ||
                !std::all_of(image.probabilities.begin(), image.probabilities.end(),
                             [](float p) { return p >= 0.f && p <= 1.f; })) return false;
            if (item.contains("pixels")) {
                const auto& pixels = item.at("pixels").get_binary();
                auto picture = std::make_shared<PreviewPicture>();
                const int w = picture->width = item.at("width").get<int>();
                const int h = picture->height = item.at("height").get<int>();
                if (w < 1 || h < 1 || w > kThumbnailEdge || h > kThumbnailEdge ||
                    pixels.size() != static_cast<size_t>(w * h * 4)) return false;
                picture->rgba.assign(pixels.begin(), pixels.end());
                image.preview = std::move(picture);
            }
            batch.push_back(std::move(image));
        }
        classes = names.get<std::vector<std::string>>();
        images = std::move(batch);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

SmokeRunResult SmokeRunExecutor::Run(
    TrainingConfiguration config,
    const std::vector<gui::MLNode>& nodes,
    const std::vector<gui::NodeLink>& links,
    const std::string& run_id,
    int max_samples,
    const SmokeRunOptions& options) const {
    SmokeRunResult result;
    const auto stop_requested = [&options]() {
        return options.should_stop && options.should_stop();
    };
    const auto capability = CompiledSmokeCapability(config);
    const bool pipeline = options.pipeline_only;
    const auto* phase = pipeline ? "DataPipeline" : "SmokeRun";
    const int model_node_id = config.layers.empty() ? -1 : config.layers.front().node_id;
    int source = config.data_source_node_id;
    std::string stage = "Read and split";
    max_samples = std::clamp(max_samples, 1, 128);
    result.requested_samples = max_samples;
    if (pipeline ? !capability.image_pipeline : !capability.supported) {
        result.summary = pipeline ? "Data Pipeline Check needs an image graph." : capability.reason;
        result.issues.push_back({IssueLevel::Error, source, phase, result.summary, errors::Runtime::UnsupportedNode});
        return result;
    }
    result.supported = true;
    try {
        if (stop_requested()) throw std::runtime_error("Stopped.");
        auto& registry = DataRegistry::Instance();
        const int batch_size = capability.batch_size;
        std::shared_ptr<IBatcher> metric_source;
        std::shared_ptr<IBatcher> history_validation, history_test;
        const auto original_table = options.preparation && config.preprocessing_domain == PreprocessingDomain::Tabular
                                        ? registry.GetArrowDataset(config.dataset_name) : nullptr;
        std::shared_ptr<IBatcher> batcher;
        std::string batcher_source;
        std::shared_ptr<ImageDatasetBatcher> images;
        size_t validation_samples = 0, test_samples = 0;
        const bool sequence = config.sequence_batch.enabled;
        const bool risk = LossComparesRows(config.loss_type);
        const bool media = !sequence && (capability.image_pipeline || config.preprocessing_domain == PreprocessingDomain::Audio);
        std::vector<std::string> tag_labels;
        std::shared_ptr<arrow::Table> windows;
        std::shared_ptr<const LabelPolicy> label_policy;
        if (sequence) {
            stage = "Assemble token windows";
            PrepareTable(config, nodes, links, options);
            auto tokens = smoke::BuildTokens(config, batch_size);
            label_policy = std::move(tokens.labels);
            tag_labels = std::move(tokens.id_to_label);
            batcher = std::move(tokens.batcher);
            const auto count = [&](BatcherPhase part) -> size_t {
                if (!batcher->HasPhase(part)) return 0;
                batcher->SetPhase(part);
                return batcher->GetNumSamples();
            };
            validation_samples = count(BatcherPhase::Val);
            test_samples = count(BatcherPhase::Test);
            batcher_source = config.sequence_batch.create_causal_lm_targets ? "Next token" : "Token tags";
        } else if (capability.image_pipeline) {
            auto entry = registry.CopyImageDatasetEntry(config.dataset_name);
            if (!entry) throw std::runtime_error("Load the image dataset " + config.dataset_name + ".");
            stage = "Decode and transform";
            images = MakeImageBatcher(*entry, config, batch_size, ImageSplitOf(config), stop_requested, &label_policy);
            validation_samples = images->SamplesIn(BatcherPhase::Val);
            test_samples = images->SamplesIn(BatcherPhase::Test);
            batcher = images;
            batcher_source = "Training images";
        } else if (config.preprocessing_domain == PreprocessingDomain::Audio) {
            auto entry = registry.CopyAudioDatasetEntry(config.dataset_name);
            if (!entry) throw smoke::Unavailable("Load the training audio dataset.");
            const auto prepare_audio = [&](auto audio) {
                ApplyAudioInputShape(audio->FeatureShape(), config);
                validation_samples = audio->SamplesIn(BatcherPhase::Val);
                test_samples = audio->SamplesIn(BatcherPhase::Test);
                batcher = std::move(audio);
            };
            if (entry->paired) {
                if (!config.HasFields()) throw smoke::Unavailable("Connect the named speech inputs and targets.");
                stage = "Verify paired speech rows";
                prepare_audio(MakeSpeechTrainingBatcher(*entry, config, batch_size, AudioTrainingSplit(config)));
                batcher_source = "Paired speech";
            } else {
                stage = "Prepare audio features";
                prepare_audio(MakeAudioTrainingBatcher(*entry, config, batch_size, AudioTrainingSplit(config), &label_policy));
                batcher_source = "Training audio";
            }
        } else {
            PrepareTable(config, nodes, links, options);
            if (config.is_time_series) windows = smoke::ForecastTable(config);
            auto set = TableBatchers(config, batch_size);
            if (set.arrow_train && config.preprocessing_domain == PreprocessingDomain::Text) {
                config.input_size = set.arrow_train->FeatureCount();
                config.input_shape = {config.input_size};
            }
            validation_samples = set.num_val_samples;
            test_samples = set.num_test_samples;
            auto roles = TakeRoleBatchers(std::move(set));
            label_policy = roles.labels;
            if (original_table && config.metric_sampling == MetricSampling::None) {
                history_validation = std::move(roles.dev);
                history_test = std::move(roles.test);
            }
            batcher = std::move(roles.train);
            batcher_source = windows ? "Forecast windows" :
                config.preprocessing_domain == PreprocessingDomain::Text ? "Prepared text" : "Training table";
        }
        if (!batcher) throw std::runtime_error("No Train sampler is available.");
        batcher->SetPhase(BatcherPhase::Train);
        batcher->SetSparseFeatureOutput(false);
        batcher->PrepareData(stop_requested);
        if (stop_requested()) throw std::runtime_error("Stopped.");
        config.fitted_steps = batcher->PrepareFittedSteps({}, true, stop_requested);
        if (!media && !sequence && config.preprocessing.has_normalization && config.preprocessing.norm_statistics == "training") {
            auto& pre = config.preprocessing;
            std::string why;
            if (!pre.norm_measured && !MeasureNormalizationOnTrain(*batcher, pre, why))
                throw std::runtime_error("Could not measure Normalize on Train. " + why);
            ApplyNormalization(pre, *batcher);
        }
        result.train_samples = batcher->GetNumSamples();
        if (auto* h = options.preparation) {
            if (h->origin.empty()) h->origin = "Batch preparation";
            h->source = source;
            h->stages.push_back({source, batcher_source, "Ready", static_cast<int64_t>(result.train_samples)});
            if (h->stages.size() > debug_prep::kEvents) h->stages.erase(h->stages.begin());
        }
        const auto record_split = [&](DebugTraceRecord& record) {
            auto& p = record.payload;
            p["train_samples"] = result.train_samples;
            p["batch_size"] = batch_size;
            p["source_kind"] = batcher_source;
            const auto& roles = config.dataset_roles;
            const auto external = [](const DatasetSourceRef& part) {
                return part.IsSupplied() && !part.joined_to_training;
            };
            if (!media || !external(roles.dev)) p["validation_samples"] = validation_samples;
            if (!media || !external(roles.test)) p["test_samples"] = test_samples;
            if (windows) p["chronological"] = true;
            else if (!external(roles.dev) && !external(roles.test)) p["split_seed"] = config.split_seed;
            if (config.drop_last) p["drop_last"] = true;
            if (auto* device = Device::GetCurrentDevice()) p["device"] = device->GetInfo().name;
        };
        if (!result.train_samples) throw smoke::Unavailable("The split has no eligible Train samples.");
        if (risk && (result.train_samples > static_cast<size_t>(batch_size) ||
                     (config.drop_last && result.train_samples < static_cast<size_t>(batch_size))))
            throw smoke::Unavailable("Cox requires all " + std::to_string(result.train_samples) +
                " Train rows together. Smoke batch size is " + std::to_string(batch_size) +
                " (maximum 32). Check Drop last or use Train for the complete cohort.");
        if (stop_requested()) throw std::runtime_error("Stopped.");
        stage = "Build batch";
        if (config.metric_sampling != MetricSampling::None && !pipeline) {
            // Same stacked pair / triplet batches as Train (TOFIX140 A5).
            metric_source = std::move(batcher);
            batcher = std::make_unique<MetricBatchSampler>(
                *metric_source, config.metric_sampling, config.metric_mining,
                static_cast<std::uint64_t>(std::max(config.dataloader_seed, 0)));
        }
        batcher->SetBatchInspectionEnabled(true);
        batcher->Reset();
        if (pipeline) {
            TrainingPassBatches input(*batcher);
            TrainingStepInput first;
            if (!input.Next(first)) throw std::runtime_error("The Train sampler returned no batch. Check Drop last.");
            const Batch& batch = *first.batch;
            const auto shape = batch.data.Shape();
            if (shape.empty() || !batch.size || shape.front() != batch.size || batch.labels.NumElements() == 0)
                throw std::runtime_error("Missing image data or labels.");
            if (config.input_size && batch.data.NumElements() / batch.size != config.input_size)
                throw std::runtime_error("Prepared image dimensions do not match the first layer.");
            if (stop_requested()) throw std::runtime_error("Stopped.");
            auto trace = MakeSmokeRecord(run_id, "DataPipeline.BatchInput", DebugTraceRole::ModelInput,
                                         source, "ok", shape, ShapeOf(batch.labels));
            trace.payload["batch"] = 1;
            trace.payload["samples"] = batch.size;
            record_split(trace);
            AttachDebugBatchInspection(trace, batch, config, config.dataset_name, batcher_source, batch_size);
            result.traces.push_back(std::move(trace));
            result.success = true;
            result.batches_seen = 1;
            result.samples_seen = static_cast<int>(batch.size);
            std::ostringstream detail;
            detail << "One Train batch · ";
            for (size_t i = 0; i < shape.size(); ++i) detail << (i ? " × " : "") << shape[i];
            detail << ". Stopped before " << (config.layers.empty() ? "the model" : config.layers.front().name);
            if (model_node_id >= 0) detail << " #" << model_node_id;
            result.summary = detail.str();
            return result;
        }
        source = model_node_id;
        stage = "Build temporary model";

        // The model training builds (a graph with branches runs by its plan), in
        // training mode as a training run sets it (a frozen BatchNorm then runs on
        // its kept statistics).
        BuiltExecutableModel built = BuildExecutableFromConfig(config, label_policy.get());
        if (built.ok()) built.model->SetTraining(true);
        if (!built.ok() || !built.loss || !built.optimizer) {
            result.summary = built.error_message.empty()
                ? "Smoke Run failed to build model/loss/optimizer."
                : built.error_message;
            result.issues.push_back({IssueLevel::Error, -1, "ModelBuilder",
                                     result.summary,
                                     errors::Training::ModelBuildFailed});
            return result;
        }
        IExecutableModel& model = *built.model;
        RunObjective objective(config, *built.loss, label_policy.get());
        const OptimizerStepSettings step_settings = OptimizerStepSettingsFor(config);

        const int max_batches = std::max(
            1,
            static_cast<int>((std::min<size_t>(batcher->GetNumSamples(), static_cast<size_t>(max_samples)) +
                              static_cast<size_t>(batch_size) - 1) /
                             static_cast<size_t>(batch_size)));
        const gui::NodeType output_node_type = config.layers.empty()
            ? gui::NodeType::Dense
            : config.layers.back().type;
        // Each head owns its reduction and denominator, including ignored tokens.
        std::vector<MetricAccumulator::Totals> totals(objective.Count());
        // Each batch is one training step (TOFIX242 2.3e, training_pass.h): the
        // forward, loss, backward and optimizer step a training run takes on a
        // window of one batch; its loss and accuracy are read after it, the
        // Smoke Run's per-batch report.
        TrainingPassBatches batches = sequence ? TrainingPassBatches(*batcher, *label_policy)
                                               : TrainingPassBatches(*batcher, config);
        TrainingStepInput step;
        for (int batch_index = 1; batch_index <= max_batches && !batches.Complete(); ++batch_index) {
            if (stop_requested()) {
                result.stopped = true;
                break;
            }
            stage = "Build batch";
            const auto fetch_start = std::chrono::steady_clock::now();
            if (windows) batcher->TracePrefix(32);
            if (!batches.Next(step)) {
                break;
            }
            const Batch& batch = *step.batch;
            const float fetch_ms = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - fetch_start).count();

            // Smoke has its own selection. Follow the first observed draw, never
            // the toolbar's Local Debug row or a guessed source ordinal.
            if (batch_index == 1 && history_validation && history_test && !batch.row_ids.empty() &&
                batch.row_ids.front() >= 0) {
                try {
                    DebugSampleRequest selected;
                    selected.nodes = &nodes;
                    selected.links = &links;
                    selected.index = static_cast<size_t>(batch.row_ids.front());
                    selected.stop = options.should_stop;
                    auto prepared = registry.GetArrowDataset(config.dataset_name);
                    debug_prep::CaptureTable(*options.preparation, selected, config, original_table->GetArrowTable(),
                                             prepared ? prepared->GetArrowTable() : nullptr, *batcher,
                                             *history_validation, *history_test);
                } catch (const std::exception&) {
                    options.preparation->reason = "The first Smoke row could not be inspected.";
                }
                history_validation.reset();
                history_test.reset();
            }

            result.samples_seen += static_cast<int>(batch.size);
            result.batches_seen++;

            auto input_record = MakeSmokeRecord(
                run_id, "SmokeRun.BatchInput", DebugTraceRole::ModelInput,
                model_node_id, "ok", ShapeOf(batch.data), ShapeOf(batch.labels));
            input_record.payload["batch"] = batch_index;
            input_record.payload["samples"] = batch.size;
            input_record.duration_ms = fetch_ms;
            input_record.payload["timing_scope"] =
                "combined_batch_creation_and_data_wait";
            if (batch_index == 1) {
                record_split(input_record);
                if (!batch.HasFields()) AttachDebugBatchInspection(
                    input_record,
                    batch,
                    config,
                    config.dataset_name,
                    batcher_source,
                    static_cast<size_t>(batch_size));
                batcher->SetBatchInspectionEnabled(false);
            }
            result.traces.push_back(std::move(input_record));
            stage = "Check Train membership and targets";
            smoke::RecordBatch(result.traces.back().payload, config, step, *batcher, windows.get(), result.train_samples);
            if (stop_requested()) { result.stopped = true; break; }

            stage = "Forward";
            const auto forward_start = std::chrono::steady_clock::now();
            auto heads = objective.Predictions(model, ForwardStep(model, config, step));
            batches.ReadMadeTargets(model, step);
            const auto& predictions = heads.front();
            const float forward_ms = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - forward_start).count();
            auto prediction_numerics = ScanDebugTensorNumerics(predictions, output_node_type);
            for (size_t i = 1; i < heads.size(); ++i)
                MergeDebugTensorNumerics(prediction_numerics, ScanDebugTensorNumerics(heads[i], gui::NodeType::Dense));
            const bool pred_bad = prediction_numerics.nan_count > 0 ||
                prediction_numerics.inf_count > 0;
            if (pred_bad) {
                result.issues.push_back({
                    IssueLevel::Error, model_node_id, "SmokeRun",
                    "Smoke Run predictions contain NaN or Inf.",
                    errors::Training::TrainingExecutionFailed
                });
            }

            stage = "Loss";
            const auto loss_start = std::chrono::steady_clock::now();
            ObjectivePass metrics(objective, tag_labels, sequence);
            auto losses = metrics.AddStep(heads, step, true);
            metrics.Read("SmokeRun::ReadBatchLoss", "SmokeRun::ReadBatchAccuracy");
            const float loss_ms = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - loss_start).count();
            const float batch_loss = metrics.Total();
            const bool loss_ok = metrics.NonFiniteWords("Smoke loss").empty() && std::isfinite(batch_loss);
            if (!loss_ok) {
                result.issues.push_back({IssueLevel::Error, model_node_id, "SmokeRun",
                    "Smoke Run loss is not finite.", errors::Training::TrainingExecutionFailed});
            }
            const auto compatibility = [&](size_t i) {
                const auto part = step.ForLoss(i);
                auto shape = part.targets->Shape();
                const auto& predicted = heads[i].Shape();
                if (part.target_lengths && shape.size() + 1 == predicted.size() && predicted.back() == 1)
                    shape.push_back(1);  // the length-aware view used by LossTargets
                return CheckDebugPredictionTargetShapes(predicted, shape, objective.At(i).type);
            };
            auto shape_compatibility = compatibility(0);
            nlohmann::json objectives;
            for (size_t i = 0; i < heads.size(); ++i) {
                const auto& part = objective.At(i);
                const auto& counts = metrics.Part(i).totals;
                totals[i].loss_sum += counts.loss_sum;
                totals[i].weight_sum += counts.weight_sum;
                if (heads.size() == 1 && !config.HasFields()) continue;
                const auto check = compatibility(i);
                if (check.available && !check.compatible) shape_compatibility = check;
                auto& item = objectives.emplace_back(nlohmann::json{
                    {"id", part.node_id}, {"label", part.label}, {"weight", part.weight},
                    {"loss", metrics.Loss(i)}, {"target", part.TargetPart()},
                    {"predicted_shape", heads[i].Shape()}, {"target_shape", step.ForLoss(i).targets->Shape()}});
                for (const auto& head : config.graph_plan.heads) {
                    if (head.loss_node_id != part.node_id) continue;
                    item["in"] = head.prediction_pin_id;
                    item["target_pin"] = head.label_target_pin_id;
                    for (const auto& edge : config.graph_plan.edges)
                        if (edge.to_node_id == part.node_id && edge.to_pin_id == head.prediction_pin_id) {
                            item["out"] = edge.from_pin_id;
                            item["producer"] = edge.from_node_id;
                        }
                }
            }
            const bool report_accuracy = heads.size() == 1 && !risk && !UsesContinuousTargetMetrics(config);
            if (report_accuracy) result.last_accuracy = metrics.First().Accuracy();
            const bool target_shape_mismatch =
                shape_compatibility.available && !shape_compatibility.compatible;
            auto loss_record = MakeSmokeRecord(
                run_id, "SmokeRun.Loss", DebugTraceRole::Loss,
                model_node_id,
                !loss_ok || pred_bad || target_shape_mismatch ? "failed" : "ok",
                ShapeOf(predictions), ShapeOf(losses.front()));
            loss_record.payload["batch"] = batch_index;
            loss_record.payload["loss"] = batch_loss;
            if (!objectives.empty()) loss_record.payload["objectives"] = std::move(objectives);
            if (report_accuracy) loss_record.payload["accuracy"] = result.last_accuracy;
            if (images && batch_index == 1 && !pred_bad && !target_shape_mismatch &&
                config.metric_sampling == MetricSampling::None)
                InspectImages(result, *images, batch, predictions, config);
            loss_record.payload["predictions_have_non_finite"] = pred_bad;
            loss_record.payload["prediction_shape"] = predictions.Shape();
            loss_record.payload["target_shape"] = step.targets->Shape();
            loss_record.payload["prediction_target_shape_check_available"] =
                shape_compatibility.available;
            loss_record.payload["prediction_target_shapes_compatible"] =
                shape_compatibility.compatible;
            loss_record.payload["prediction_target_shape_reason"] =
                shape_compatibility.reason;
            AttachDebugNumericsPayload(
                loss_record, prediction_numerics, "predictions");
            if (target_shape_mismatch) {
                DebugNodeTraceContract::AddError(
                    loss_record,
                    "Smoke Run prediction and target shapes are incompatible for the configured loss.",
                    errors::Compiler::TensorShapeMismatch);
                result.issues.push_back({
                    IssueLevel::Error, model_node_id, "SmokeRun",
                    "Smoke Run prediction and target shapes are incompatible for the configured loss.",
                    errors::Compiler::TensorShapeMismatch
                });
            }
            loss_record.duration_ms = loss_ms;
            loss_record.payload["forward_duration_ms"] = forward_ms;
            result.traces.push_back(std::move(loss_record));

            if (!loss_ok || pred_bad || target_shape_mismatch) {
                break;
            }

            stage = "Backward";
            const auto backward_start = std::chrono::steady_clock::now();
            objective.Backward(model, heads, step);
            const float backward_ms = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - backward_start).count();

            // The backward's gradients as they are (the debug view), before the
            // step's penalty and clip.
            auto gradients = model.GetGradients();
            size_t grad_count = 0;
            size_t zero_grad_count = 0;
            float max_grad_norm = 0.0f;
            DebugTensorNumericSummary gradient_numerics;
            for (const auto& [name, tensor] : gradients) {
                (void)name;
                const auto tensor_numerics = ScanDebugTensorNumerics(
                    tensor, gui::NodeType::Dense);
                const float norm = static_cast<float>(tensor_numerics.l2_norm);
                MergeDebugTensorNumerics(gradient_numerics, tensor_numerics);
                max_grad_norm = std::max(max_grad_norm, norm);
                grad_count++;
                if (norm == 0.0f) {
                    zero_grad_count++;
                }
            }

            stage = "Optimizer";
            const bool bad_gradients = gradient_numerics.nan_count || gradient_numerics.inf_count;
            if (bad_gradients) result.issues.push_back({IssueLevel::Error, model_node_id, phase,
                "Non-finite gradients. The optimizer step was skipped.", errors::Training::TrainingExecutionFailed});
            const auto optimizer_start = std::chrono::steady_clock::now();
            if (!bad_gradients && !gradients.empty()) ApplyOptimizerStep(model, *built.optimizer, gradients, step_settings);
            const float optimizer_ms = std::chrono::duration<float, std::milli>(
                std::chrono::steady_clock::now() - optimizer_start).count();

            const bool all_gradients_zero = grad_count > 0 && zero_grad_count >= grad_count;
            auto grad_record = MakeSmokeRecord(
                run_id, "SmokeRun.Backward", DebugTraceRole::Gradient,
                model_node_id, bad_gradients ? "failed" : grad_count == 0 || all_gradients_zero ? "warning" : "ok");
            grad_record.payload["batch"] = batch_index;
            grad_record.payload["gradient_tensor_count"] = grad_count;
            grad_record.payload["zero_gradient_tensor_count"] = zero_grad_count;
            grad_record.payload["max_gradient_l2_norm"] = max_grad_norm;
            AttachDebugNumericsPayload(
                grad_record, gradient_numerics, "gradients");
            grad_record.duration_ms = backward_ms;
            if (!bad_gradients && grad_count) grad_record.payload["optimizer_step_duration_ms"] = optimizer_ms;

            if (grad_count == 0) {
                DebugNodeTraceContract::AddWarning(
                    grad_record,
                    "Smoke Run did not observe parameter gradients.",
                    errors::Training::TrainingExecutionFailed);
                result.issues.push_back({
                    IssueLevel::Warning, model_node_id, "SmokeRun",
                    "Smoke Run did not observe parameter gradients.",
                    errors::Training::TrainingExecutionFailed
                });
            } else if (all_gradients_zero) {
                DebugNodeTraceContract::AddWarning(
                    grad_record,
                    "Smoke Run observed only zero gradients.",
                    errors::Training::TrainingExecutionFailed);
                result.issues.push_back({
                    IssueLevel::Warning, model_node_id, "SmokeRun",
                    "Smoke Run observed only zero gradients.",
                    errors::Training::TrainingExecutionFailed
                });
            }

            result.traces.push_back(std::move(grad_record));
            if (bad_gradients) break;
        }

        for (size_t i = 0; i < objective.Count(); ++i)
            result.average_loss += objective.At(i).weight * static_cast<float>(totals[i].Loss(objective.LossAt(i).GetReduction()));

        const bool has_error = std::any_of(
            result.issues.begin(), result.issues.end(),
            [](const ValidationIssue& issue) { return issue.level == IssueLevel::Error; });
        result.stopped = result.stopped || stop_requested();
        result.success = !result.stopped && result.batches_seen > 0 && !has_error;

        std::ostringstream out;
        out << result.samples_seen << " of " << result.train_samples << " Train · " << result.batches_seen
            << (result.batches_seen == 1 ? " batch" : " batches") << " · target " << max_samples;
        if (result.success) out << " · loss " << result.average_loss;
        else if (!result.issues.empty()) out << ". " << result.issues.back().message;
        else if (!result.stopped) out << ". No batch returned. Check Drop last.";
        if (objective.Count() > 1) out << " · " << objective.Count() << " objectives";
        result.summary = out.str();
    } catch (const smoke::Unavailable& reason) {
        result.stopped = stop_requested();
        result.supported = false;
        result.summary = result.stopped ? "Stopped." : reason.what();
        if (!result.traces.empty()) result.traces.back().payload["refusal"] = reason.what();
    } catch (const std::exception& error) {
        result.stopped = stop_requested();
        result.summary = stage + (result.stopped ? " stopped." : " failed. " + std::string(error.what()));
        if (!result.stopped) {
            result.issues.push_back({IssueLevel::Error, source, phase, result.summary,
                                     errors::Training::TrainingExecutionFailed});
            auto trace = MakeSmokeRecord(run_id, phase, DebugTraceRole::Error, source, "failed");
            trace.payload["stage"] = stage;
            DebugNodeTraceContract::AddError(trace, result.summary, errors::Training::TrainingExecutionFailed);
            result.traces.push_back(std::move(trace));
        }
    }
    return result;
}

} // namespace cyxwiz
