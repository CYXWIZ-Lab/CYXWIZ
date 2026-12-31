// The Data Loader's settings against the data, the model and the random steps
// of the graph, at Compile (TOFIX222). Each value on its own and two that
// cannot both hold are refused where the settings are read (loader_settings.h).

#include "loader_settings_compile.h"

#include "arrow_dataset.h"
#include "audio_manifest.h"
#include "error_codes.h"
#include "graph_compiler.h"
#include "graph_compiler_dataset_hooks.h"
#include "graph_topology_utils.h"
#include "model_cut_contract.h"
#include "parquet_backed_dataset.h"
#include "run_notes.h"
#include "run_pins.h"

#include <arrow/api.h>

#include <algorithm>
#include <string>

namespace cyxwiz {

namespace {

std::shared_ptr<arrow::Schema> TableSchema(const std::string& dataset) {
    if (const auto table = GraphArrowDataset(dataset)) return table->GetSchema();
    if (const auto file = GraphParquetDataset(dataset)) return file->GetSchema();
    return nullptr;
}

bool DataStepsDraw(const TrainingConfiguration& config) {
    const auto& pictures = config.image_augmentation;
    const auto& sound = config.audio_preprocessing;
    return pictures.mix != image::BatchMix::None ||
           std::any_of(pictures.ops.begin(), pictures.ops.end(),
                       [](const image::ImageOp& op) { return image::IsRandomImageOp(op.kind); }) ||
           (sound.has_augmentation && (sound.augmentation.OnWaveforms() || sound.augmentation.OnFeatures()));
}

// Every row of the run is known to have one size.
bool RowsOfOneSize(const TrainingConfiguration& config) {
    if (!config.loader_pins.Empty())
        return std::none_of(config.fields.begin(), config.fields.end(), [](const CompiledFieldPin& field) {
            return field.role != FieldRole::Unwired && field.lengths_padded;
        });
    if (config.HasFields() || config.token_padding || config.sequence_batch.enabled) return false;
    if (config.preprocessing_domain != PreprocessingDomain::Audio) return true;
    const auto clips = GraphAudioClipsOf(config.dataset_name);
    return clips && clips->clip_mode != AudioClipMode::Whole;
}

}  // namespace

std::string WhyNoClasses(const TrainingConfiguration& config) {
    if (UsesSoundTargets(config)) return "the model learns a sound";
    if (!config.loader_pins.Empty()) {
        // A pin of one class number a row gives them, wired or not.
        const bool classes = std::any_of(config.fields.begin(), config.fields.end(), [](const CompiledFieldPin& field) {
            return !field.lengths_padded && field.sample_shape.empty() && field.dtype != DataType::Float32;
        });
        if (!classes) return "no pin gives a class";
        return config.balance_classes && UsesContinuousTargetMetrics(config) ? "the model learns a number" : "";
    }
    if (UsesPairTargets(config)) return "the model learns which rows belong together";
    if (config.HasFields()) return {};
    if (config.preprocessing_domain == PreprocessingDomain::Image) return {};
    if (config.preprocessing_domain == PreprocessingDomain::Audio) {
        const auto clips = GraphAudioClipsOf(config.dataset_name);
        if (!clips || !clips->manifest) return {};
        if (clips->unlabeled || clips->manifest->class_names.empty()) return "its recordings have no class";
        return clips->manifest->class_names.size() == 1 ? "its recordings are all of one class" : "";
    }
    if (config.is_time_series) return "the model learns the next values of a series";
    switch (config.target.value_kind) {
        case TargetValueKind::Continuous: return "the model learns a number";
        case TargetValueKind::TimeToEvent: return "the label is a time";
        case TargetValueKind::TokenIds: return "the model learns the next token";
        default: break;
    }
    return config.sequence_batch.enabled ? "each token has a label of its own" : "";
}

std::optional<bool> RowsChangeAtRandom(const TrainingConfiguration& config) {
    if (DataStepsDraw(config)) return true;
    bool known = true;
    for (const CompiledLayer& layer : config.layers) {
        const std::optional<bool> draws = DrawsRandom(layer);
        if (draws.value_or(false)) return true;
        known = known && draws.has_value();
    }
    return known ? std::optional<bool>(false) : std::nullopt;
}

void GraphCompiler::CheckLoaderSettings(const std::vector<gui::MLNode>& nodes, TrainingConfiguration& config) const {
    if (!config.has_data_loader) return;
    const gui::MLNode* found = NodeById(nodes, config.pin_memory_transfer.node_id);
    if (!found) return;
    const gui::MLNode& loader = *found;
    const LoaderSettings& settings = config.loader;
    const auto report = [&](IssueLevel level, std::string words, const char* code = errors::Compiler::InvalidParameter) {
        config.issues.push_back({level, loader.id, loader.name, std::move(words), code});
    };

    const bool refused = config.HasErrors();  // before the checks here
    if (std::string note = TryRunNote(settings); !note.empty())
        report(IssueLevel::Warning, std::move(note), errors::Compiler::GenericIssue);

    const bool data_known = GraphDatasetIsRegistered(config.dataset_name);
    if (const auto schema = settings.weight_column.empty() ? nullptr : TableSchema(config.dataset_name)) {
        const std::string& column = settings.weight_column;
        const auto field = schema->GetFieldByName(column);
        // What the model does not read: with pins, what no wired pin names.
        const auto kept_out = config.loader_pins.Empty()
                                  ? config.excluded_feature_columns
                                  : ColumnsNoPinReads(config, *schema, config.dataset_roles.train.label_column);
        if (!field && config.training_data_needs_pipeline_run) {
            report(IssueLevel::Warning, "The Weight column '" + column + "' is not in '" + config.dataset_name +
                                            "': a step before the Data Split has to make it. It is looked for again when "
                                            "the run starts");
        } else if (!field) {
            report(IssueLevel::Error, "The Weight column '" + column + "' is not in '" + config.dataset_name +
                                          "': choose one of its number columns, or leave it empty");
        } else if (!arrow::is_numeric(field->type()->id())) {
            report(IssueLevel::Error, "The Weight column '" + column + "' holds " + field->type()->ToString() +
                                          " values, and how often a row is drawn is a number: choose a number column, or "
                                          "leave it empty");
        } else if (column != config.dataset_roles.train.label_column &&
                   std::find(kept_out.begin(), kept_out.end(), column) == kept_out.end()) {
            report(IssueLevel::Warning, "The Weight column '" + column + "' is an input of the model too. If the model "
                                        "must not learn from it, give it the role Weight in the Data Input's Columns");
        }
    }

    if (data_known && (config.balance_classes || settings.rows_per_class > 0)) {
        if (const std::string why = WhyNoClasses(config); !why.empty() && settings.rows_per_class > 0) {
            report(IssueLevel::Error, "Rows per class needs a class for each row, and here " + why +
                                          ": set Rows per class to 0, or choose a class as the Label column");
        } else if (!why.empty()) {
            // Graphs with it on have trained, on the rows as they are.
            report(IssueLevel::Warning, "Balance training classes does nothing here: " + why +
                                            ", so there are no classes to balance. Turn it off");
        }
    }

    if (settings.views_per_row > 1 && !refused && !DataStepsDraw(config)) {
        const std::string views = std::to_string(settings.views_per_row);
        // An extension that does not say may draw.
        if (!RowsChangeAtRandom(config).value_or(true))
            report(IssueLevel::Error, "Views of a row is " + views + ", and nothing in the graph changes a row at random: "
                                      "the " + views + " copies would be equal. Add a random step (an augmentation, or a "
                                      "Dropout in the model), or set it to 1");
        else
            report(IssueLevel::Info, "The " + views + " views of a row enter the model equal: only its random layers "
                                     "(Dropout) make them different");
    }

    // Similar lengths together is on in every new Data Loader: the screen dims
    // it for rows of one size, and Compile has nothing to say.
    if (data_known && settings.batch_by == LoaderSettings::CountBy::Length && RowsOfOneSize(config))
        report(IssueLevel::Info, "Count by: Length changes nothing here, because every row has the same size: a batch "
                                 "holds " + std::to_string(config.batch_size) + " rows");

    if (settings.stop_after_minutes > 0 && config.lr_schedule != "none")
        report(IssueLevel::Warning, "The optimizer's learning rate schedule (" + config.lr_schedule + ") is laid over the "
                                    "whole run, and a run ended by Stop after minutes stops in the middle of it. Stop after "
                                    "steps ends the schedule with the run");
}

}  // namespace cyxwiz
