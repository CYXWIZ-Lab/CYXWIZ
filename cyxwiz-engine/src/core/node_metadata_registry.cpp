#include "node_metadata_registry.h"
#include "language_node_types.h"
#include "audio_features.h"
#include "data_parts.h"
#include "dense_optimizer_node.h"
#include "global_pool_statistics.h"
#include "user_folders.h"
#include "frozen_layers.h"
#include "loader_settings.h"
#include "graph_topology_utils.h"
#include "loss_node_types.h"
#include "matching_pairs.h"
#include "speaker_layers.h"
#include "noise_removal.h"
#include "data_convert_formats.h"
#include "pipeline_runtime_capabilities.h"
#include "training_parameter_contract.h"
#include "simulation_runtime_capabilities.h"
#include "sql_step_contract.h"
#include "rl/run_keeping.h"
#include "node_executors/gradient_boosting_trainer.h"
#include "../gui/icons.h"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <string_view>
#include <utility>
#include <spdlog/spdlog.h>
#include <nlohmann/json.hpp>

namespace cyxwiz {

namespace {

// A default the code that reads it owns, as Properties writes a number ("1", "0.5").
std::string DefaultNumber(double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.6g", value);
    return text;
}

NodeCategory ParseTemplateCategory(const std::string& category_name) {
    if (category_name == "I/O" || category_name == "Data Sources") return NodeCategory::DataSources;
    if (category_name == "DB" || category_name == "Database") return NodeCategory::Database;
    if (category_name == "Cloud" || category_name == "Cloud Storage") return NodeCategory::CloudStorage;
    if (category_name == "Manipulation" || category_name == "Data Transform") return NodeCategory::DataTransform;
    if (category_name == "Analytics") return NodeCategory::Analytics;
    if (category_name == "Visualization") return NodeCategory::Visualization;
    if (category_name == "ML Layers" || category_name == "Layers") return NodeCategory::Layers;
    if (category_name == "Activation") return NodeCategory::Activation;
    if (category_name == "Pooling") return NodeCategory::Pooling;
    if (category_name == "Normalization") return NodeCategory::Normalization;
    if (category_name == "Attention") return NodeCategory::Attention;
    if (category_name == "Recurrent") return NodeCategory::Recurrent;
    if (category_name == "ShapeOps" || category_name == "Shape Ops" || category_name == "Shape Operations") return NodeCategory::ShapeOps;
    if (category_name == "MergeOps" || category_name == "Merge Ops" || category_name == "Merge Operations") return NodeCategory::MergeOps;
    if (category_name == "Training") return NodeCategory::Training;
    if (category_name == "Regularization") return NodeCategory::Regularization;
    if (category_name == "Model I/O") return NodeCategory::ModelIO;
    if (category_name == "ML Services") return NodeCategory::MLServices;
    if (category_name == "ML Advanced" || category_name == "Explainability") return NodeCategory::Explainability;
    if (category_name == "Preprocessing") return NodeCategory::Preprocessing;
    if (category_name == "Data Pipeline") return NodeCategory::DataPipeline;
    if (category_name == "Text" || category_name == "Text Processing") return NodeCategory::TextProcessing;
    if (category_name == "Time Series") return NodeCategory::TimeSeries;
    if (category_name == "Audio") return NodeCategory::Audio;
    if (category_name == "JSON/XML") return NodeCategory::JsonXml;
    if (category_name == "DNN" || category_name == "DNN Models") return NodeCategory::DNN;
    if (category_name == "Language Training") return NodeCategory::LanguageTraining;
    if (category_name == "RL" || category_name == "Reinforcement Learning") return NodeCategory::RL;
    if (category_name == "Big Data") return NodeCategory::BigData;
    if (category_name == "Workflow") return NodeCategory::Workflow;
    if (category_name == "Widgets") return NodeCategory::Widgets;
    if (category_name == "Reporting") return NodeCategory::Reporting;
    if (category_name == "Signal") return NodeCategory::Signal;
    return NodeCategory::Utility;
}

PinType ParseTemplatePinType(const std::string& type_name) {
    if (type_name == "Tensor") return PinType::Tensor;
    if (type_name == "Labels") return PinType::Labels;
    if (type_name == "Parameters") return PinType::Parameters;
    if (type_name == "Loss") return PinType::Loss;
    if (type_name == "Optimizer") return PinType::Optimizer;
    return PinType::Dataset;
}

NodeMetadata WithPropertiesEditor(NodeMetadata metadata,
                                  NodePropertiesEditor editor) {
    metadata.properties_editor = editor;
    return metadata;
}

// `inputs` must outlive the registry (a constant beside the node's contract).
NodeMetadata WithNamedInputs(NodeMetadata metadata, const NamedInputsDefinition& inputs) {
    metadata.named_inputs = &inputs;
    return metadata;
}

void UpsertSupportAxis(NodeMetadata& metadata,
                       std::string name,
                       std::string value,
                       bool supported,
                       std::string reason = {}) {
    auto existing = std::find_if(
        metadata.support_axes.begin(),
        metadata.support_axes.end(),
        [&name](const SupportAxisDefinition& axis) {
            return axis.name == name;
        });
    if (existing != metadata.support_axes.end()) {
        existing->value = std::move(value);
        existing->supported = supported;
        existing->reason = std::move(reason);
        return;
    }
    metadata.support_axes.push_back({
        std::move(name),
        std::move(value),
        supported,
        std::move(reason),
    });
}

void ApplySupportState(NodeMetadata& metadata,
                       std::string state,
                       bool supported,
                       std::string reason = {}) {
    UpsertSupportAxis(metadata, "Support State", state, supported, reason);
}

void ApplyRuntimeSupportAxes(NodeMetadata& metadata,
                             const PipelineRuntimeSupport& support,
                             std::string reason = {}) {
    UpsertSupportAxis(
        metadata,
        "Runtime",
        PipelineRuntimeSupportModeName(support.mode),
        support.mode != PipelineRuntimeSupportMode::FailClosed,
        reason);
    UpsertSupportAxis(
        metadata,
        "Fail Mode",
        PipelineRuntimeFailModeName(support.fail_mode),
        support.fail_mode == PipelineRuntimeFailMode::Real,
        reason);
    UpsertSupportAxis(
        metadata,
        "Pipeline Executor",
        support.pipeline_executor_supported ? "supported" : "unsupported",
        support.pipeline_executor_supported,
        reason);
    UpsertSupportAxis(
        metadata,
        "Materializer",
        PipelineMaterializerStorageSupportName(
            support.materializer_storage_support),
        support.materializer_arrow_table_supported,
        reason);
    UpsertSupportAxis(
        metadata,
        "Implementation Owner",
        PipelineRuntimeImplementationOwnerName(
            support.implementation_owner),
        support.implementation_owner != PipelineRuntimeImplementationOwner::None,
        reason);

    if (support.fail_mode == PipelineRuntimeFailMode::Real &&
        support.pipeline_executor_supported) {
        ApplySupportState(metadata, "real", true, reason);
    }
}

bool IsTrainingMetadataCategory(NodeCategory category) {
    switch (category) {
        case NodeCategory::Layers:
        case NodeCategory::Activation:
        case NodeCategory::Pooling:
        case NodeCategory::Normalization:
        case NodeCategory::Attention:
        case NodeCategory::Recurrent:
        case NodeCategory::ShapeOps:
        case NodeCategory::MergeOps:
        case NodeCategory::Training:
        case NodeCategory::Regularization:
            return true;
        default:
            return false;
    }
}

const char* DefaultWorkflowLane(NodeCategory category) {
    switch (category) {
        case NodeCategory::DataSources:
        case NodeCategory::Database:
        case NodeCategory::CloudStorage:
            return "data_ingestion";
        case NodeCategory::DataTransform:
        case NodeCategory::Preprocessing:
        case NodeCategory::DataPipeline:
        case NodeCategory::JsonXml:
        case NodeCategory::BigData:
            return "data_transformation";
        case NodeCategory::Analytics: return "data_analytics";
        case NodeCategory::Visualization: return "visualization";
        case NodeCategory::Layers:
        case NodeCategory::Activation:
        case NodeCategory::Pooling:
        case NodeCategory::Normalization:
        case NodeCategory::Attention:
        case NodeCategory::Recurrent:
        case NodeCategory::ShapeOps:
        case NodeCategory::MergeOps:
        case NodeCategory::Upsampling:
        case NodeCategory::DNN:
            return "deep_learning";
        case NodeCategory::Training:
        case NodeCategory::Regularization:
            return "training_control";
        case NodeCategory::ModelIO:
        case NodeCategory::MLServices:
            return "model_lifecycle";
        case NodeCategory::Explainability: return "explainability";
        case NodeCategory::TextProcessing: return "text";
        case NodeCategory::TimeSeries: return "time_series";
        case NodeCategory::Audio: return "audio";
        case NodeCategory::LanguageTraining: return "language_training";
        case NodeCategory::RL: return "reinforcement_learning";
        case NodeCategory::Workflow: return "workflow";
        case NodeCategory::Widgets: return "widgets";
        case NodeCategory::Reporting: return "reporting";
        case NodeCategory::Utility: return "utility";
        case NodeCategory::Signal: return "simulation";
        case NodeCategory::Plugin: return "plugin_external";
        case NodeCategory::Unknown: return "unclassified";
    }
    return "unclassified";
}

} // namespace

// Category display order
const std::vector<NodeCategory> NodeMetadataRegistry::category_order_ = {
    // Data I/O
    NodeCategory::DataSources,
    NodeCategory::Database,
    NodeCategory::CloudStorage,
    NodeCategory::DataTransform,

    // Analytics & Visualization
    NodeCategory::Analytics,
    NodeCategory::Visualization,

    // ML Layers
    NodeCategory::Layers,
    NodeCategory::Activation,
    NodeCategory::Normalization,
    NodeCategory::Pooling,
    NodeCategory::Attention,
    NodeCategory::Recurrent,
    NodeCategory::Upsampling,
    NodeCategory::ShapeOps,
    NodeCategory::MergeOps,

    // Training & Models
    NodeCategory::Training,
    NodeCategory::Regularization,
    NodeCategory::ModelIO,
    NodeCategory::MLServices,
    NodeCategory::Explainability,

    // Data Processing
    NodeCategory::Preprocessing,
    NodeCategory::DataPipeline,
    NodeCategory::TextProcessing,
    NodeCategory::TimeSeries,
    NodeCategory::Audio,
    NodeCategory::JsonXml,

    // Specialized
    NodeCategory::DNN,
    NodeCategory::RL,
    NodeCategory::LanguageTraining,
    NodeCategory::BigData,

    // Workflow & UI
    NodeCategory::Workflow,
    NodeCategory::Widgets,
    NodeCategory::Reporting,
    NodeCategory::Utility,
    NodeCategory::Signal,

    NodeCategory::Plugin
};

const char* ColumnParameterEmptyChoice(NodeType type, const std::string& parameter) {
    if (parameter == "strata_column") {
        if (type == NodeType::CoxLoss) return "(none)";
        if (type == NodeType::CrossValidationNode) return "(the Cox Loss's strata column)";
    }
    if (type == NodeType::DataSplit && parameter == kSplitGroupColumnParameter) return "(the Data Input's Group column)";
    if (type == NodeType::DataLoader) return "None";  // the Weight column
    return "(the Data Input's label)";
}

const char* GetCategoryIcon(NodeCategory category) {
    switch (category) {
        // Data I/O
        case NodeCategory::DataSources:     return ICON_FA_FILE_IMPORT;
        case NodeCategory::Database:        return ICON_FA_DATABASE;
        case NodeCategory::CloudStorage:    return ICON_FA_CLOUD;
        case NodeCategory::DataTransform:   return ICON_FA_WAND_MAGIC_SPARKLES;

        // Analytics & Visualization
        case NodeCategory::Analytics:       return ICON_FA_MAGNIFYING_GLASS_CHART;
        case NodeCategory::Visualization:   return ICON_FA_CHART_PIE;

        // ML Layers
        case NodeCategory::Layers:          return ICON_FA_LAYER_GROUP;
        case NodeCategory::Activation:      return ICON_FA_BOLT;
        case NodeCategory::Normalization:   return ICON_FA_SCALE_BALANCED;
        case NodeCategory::Pooling:         return ICON_FA_COMPRESS;
        case NodeCategory::Attention:       return ICON_FA_BULLSEYE;
        case NodeCategory::Recurrent:       return ICON_FA_REPEAT;
        case NodeCategory::Upsampling:      return ICON_FA_EXPAND;
        case NodeCategory::ShapeOps:        return ICON_FA_CUBES;
        case NodeCategory::MergeOps:        return ICON_FA_CODE_BRANCH;

        // Training & Models
        case NodeCategory::Training:        return ICON_FA_GRADUATION_CAP;
        case NodeCategory::Regularization:  return ICON_FA_SHIELD_HALVED;
        case NodeCategory::ModelIO:         return ICON_FA_FLOPPY_DISK;
        case NodeCategory::MLServices:      return ICON_FA_CLOUD_ARROW_UP;
        case NodeCategory::Explainability:  return ICON_FA_LIGHTBULB;

        // Data Processing
        case NodeCategory::Preprocessing:   return ICON_FA_FILTER;
        case NodeCategory::DataPipeline:    return ICON_FA_BARS;
        case NodeCategory::TextProcessing:  return ICON_FA_ALIGN_LEFT;
        case NodeCategory::TimeSeries:      return ICON_FA_CHART_LINE;
        case NodeCategory::Audio:           return ICON_FA_WAVE_SQUARE;
        case NodeCategory::JsonXml:         return ICON_FA_CODE;

        // Specialized
        case NodeCategory::DNN:             return ICON_FA_BRAIN;
        case NodeCategory::LanguageTraining: return ICON_FA_COMMENT;
        case NodeCategory::RL:              return ICON_FA_ROCKET;
        case NodeCategory::BigData:         return ICON_FA_SERVER;

        // Workflow & UI
        case NodeCategory::Workflow:        return ICON_FA_DIAGRAM_PROJECT;
        case NodeCategory::Widgets:         return ICON_FA_SLIDERS;
        case NodeCategory::Reporting:       return ICON_FA_FILE_EXPORT;
        case NodeCategory::Utility:         return ICON_FA_TOOLBOX;
        case NodeCategory::Signal:          return ICON_FA_WAVE_SQUARE;

        case NodeCategory::Plugin:          return ICON_FA_PLUG;
        default:                            return ICON_FA_CUBE;
    }
}

NodeMetadataRegistry& NodeMetadataRegistry::Instance() {
    static NodeMetadataRegistry instance;
    return instance;
}

void NodeMetadataRegistry::Initialize() {
    if (initialized_) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (initialized_) return;
    spdlog::debug("NodeMetadataRegistry: Initializing node metadata...");
    InitializeBuiltinNodes();

    // Load template nodes from JSON files: resources/ beside the executable
    // (never the working folder, which a script run moves).
    const std::filesystem::path templates_path = core::ExecutableDirectory() / "resources" / "node_templates";
    std::error_code not_open;  // the program of a node's job may be kept from looking there
    if (std::filesystem::is_directory(templates_path, not_open)) {
        LoadTemplates(templates_path.string());
    }

    // Apply owner/support/lane truth after optional resource templates are in
    // the registry so generated inventory covers both sources consistently.
    ApplyRuntimeCapabilityStatus();

    initialized_ = true;
    spdlog::debug("NodeMetadataRegistry: Registered {} nodes", metadata_.size());
}

// The node lists are split over several functions to keep each one's stack
// frame small: the compiler gives every temporary of a function its own
// slot, and one function with every analytics node took about 280 KB, which
// overflowed a 1 MB stack when the registry was first read from deep in a
// caller (test_pipeline_executor_operator_routing).
void NodeMetadataRegistry::InitializeBuiltinNodes() {
    InitializeDataSourceNodes();
    InitializeDataTransformNodes();
    InitializeAnalyticsNodes();
    InitializeEvaluationNodes();
    InitializePreprocessingNodes();
    InitializeLayerNodes();
    InitializeMoreLayerNodes();
    InitializeActivationNodes();
    InitializeTrainingNodes();
    InitializeDNNNodes();
    InitializeTextNodes();
    InitializeTimeSeriesNodes();
    InitializeAudioNodes();
    InitializeRLNodes();
    InitializeLanguageTrainingNodes();
    InitializeExportNodes();
    InitializeLinearAlgebraNodes();
    InitializeTimeSeriesAnalysisNodes();
    InitializeStatisticsNodes();
    InitializeOptimizationNodes();
    InitializeAdditionalTextNodes();
    InitializeVisualizationNodes();
    InitializeCatalogPreviewNodes();

    InitializeKNIMENodes();
    InitializeUtilityNodes();
    AddFrozenSettings();
}

// Freezing is the same setting on every layer node that holds weights, so it
// is added in one place rather than written into each node's list.
void NodeMetadataRegistry::AddFrozenSettings() {
    for (auto& [type, metadata] : metadata_) {
        if (!frozen::LayerNodeHoldsWeights(type)) continue;
        metadata.parameters.push_back(
            {frozen::kFrozen, "bool", "false",
             "Keeps this layer's weights as they are while the rest of the model trains: no gradient step, no "
             "weight decay, no optimizer memory. Use it on layers that start from a weights file (fine-tuning), "
             "then turn it off to train them too",
             {}, "", "Frozen", "Fine-tuning", false, false});
        if (!frozen::LayerNodeHasFrozenStatistics(type)) continue;
        ParameterDefinition statistics{
            frozen::kStatistics, "enum", frozen::kStatisticsKeep,
            "What a frozen BatchNorm does with its running mean and variance. Keep its statistics: it normalises "
            "with the loaded values, as in evaluation (usual for fine-tuning on small data). Keep updating "
            "statistics: the weights stay but the statistics follow the new data, as PyTorch does when only "
            "requires_grad is off",
            {frozen::kStatisticsKeep, frozen::kStatisticsUpdate}, "", "When frozen", "Fine-tuning", false, false};
        statistics.enum_labels = {"Keep its statistics", "Keep updating statistics"};
        metadata.parameters.push_back(std::move(statistics));
    }
}

void NodeMetadataRegistry::ApplyRuntimeCapabilityStatus() {
    const auto has_runtime_axis = [](const NodeMetadata& metadata) {
        return std::any_of(
            metadata.support_axes.begin(),
            metadata.support_axes.end(),
            [](const SupportAxisDefinition& axis) {
                return axis.name == "Runtime";
            });
    };

    for (const auto& capability : GetPipelineOperatorRuntimeCapabilities()) {
        auto it = metadata_.find(capability.node_type);
        if (it == metadata_.end()) {
            continue;
        }

        const auto support =
            ResolvePipelineRuntimeSupport(capability.legacy_type_name);
        ApplyRuntimeSupportAxes(it->second, support);
    }

    for (const auto& capability : GetPipelineLegacyRuntimeCapabilities()) {
        if (!capability.node_type.has_value()) {
            continue;
        }

        auto it = metadata_.find(*capability.node_type);
        if (it == metadata_.end()) {
            continue;
        }
        if (has_runtime_axis(it->second)) {
            continue;
        }

        const auto support =
            ResolvePipelineRuntimeSupport(capability.legacy_type_name);
        ApplyRuntimeSupportAxes(it->second, support);
    }

    for (const auto& capability : GetPipelineFailClosedRuntimeCapabilities()) {
        auto metadata_node_type = capability.metadata_node_type;
        if (!metadata_node_type.has_value()) {
            metadata_node_type = capability.node_type;
        }
        if (!metadata_node_type.has_value()) {
            continue;
        }

        auto it = metadata_.find(*metadata_node_type);
        if (it == metadata_.end()) {
            continue;
        }

        auto& metadata = it->second;
        if (capability.blocks_metadata_status) {
            metadata.status = NodeImplementationStatus::Template;
            metadata.badge = "Blocked";
        }

        const std::string reason =
            capability.reason != nullptr ? capability.reason : "";
        const auto support =
            ResolvePipelineRuntimeSupport(capability.legacy_type_name);
        ApplyRuntimeSupportAxes(metadata, support, reason);
        ApplySupportState(
            metadata,
            capability.blocks_metadata_status ? "blocked" : "partial",
            !capability.blocks_metadata_status,
            reason);
    }

    const auto apply_training_backend_status =
        [this](gui::NodeType node_type) {
            auto it = metadata_.find(node_type);
            if (it == metadata_.end()) {
                return;
            }

            const auto support = ResolvePipelineTrainingBackendSupport(node_type);
            if (support.mode == PipelineTrainingBackendSupportMode::Allowed) {
                return;
            }

            auto& metadata = it->second;
            metadata.status = NodeImplementationStatus::Template;
            metadata.badge = "Blocked";

            const std::string reason =
                support.reason != nullptr ? support.reason : "";
            UpsertSupportAxis(
                metadata,
                "Training Backend",
                PipelineTrainingBackendSupportModeName(support.mode),
                false,
                reason);
            if (support.mode ==
                PipelineTrainingBackendSupportMode::UnsupportedSequentialModelLayer) {
                UpsertSupportAxis(
                    metadata,
                    "Model Builder",
                    "unsupported",
                    false,
                    reason);
            }
            UpsertSupportAxis(
                metadata,
                "Compile",
                support.compile_supported ? "supported" : "unsupported",
                support.compile_supported,
                reason);
            UpsertSupportAxis(
                metadata,
                "Training",
                support.training_supported ? "supported" : "unsupported",
                support.training_supported,
                reason);
            UpsertSupportAxis(
                metadata,
                "Implementation Owner",
                "training_backend",
                true,
                reason);

            ApplySupportState(metadata, "blocked", false, reason);
        };

    for (const auto& capability :
         GetPipelineUnsupportedSequentialModelLayerCapabilities()) {
        apply_training_backend_status(capability.node_type);
    }

    for (const auto& capability :
         GetPipelineSupportedTrainingBackendCapabilities()) {
        auto it = metadata_.find(capability.node_type);
        if (it == metadata_.end()) {
            continue;
        }

        const auto support =
            ResolvePipelineTrainingBackendSupport(capability.node_type);
        if (support.mode != PipelineTrainingBackendSupportMode::Allowed) {
            continue;
        }

        auto& metadata = it->second;
        const std::string reason =
            support.reason != nullptr ? support.reason : "";
        UpsertSupportAxis(
            metadata,
            "Training Backend",
            PipelineTrainingBackendSupportModeName(support.mode),
            true,
            reason);
        UpsertSupportAxis(
            metadata,
            "Compile",
            support.compile_supported ? "supported" : "unsupported",
            support.compile_supported,
            reason);
        UpsertSupportAxis(
            metadata,
            "Training",
            support.training_supported ? "supported" : "unsupported",
            support.training_supported,
            reason);
        UpsertSupportAxis(
            metadata,
            "Implementation Owner",
            "training_backend",
            true,
            reason);

        ApplySupportState(metadata, "real", true, reason);
    }

    for (const auto& capability :
         GetPipelineSupportedTrainingRoleCapabilities()) {
        auto it = metadata_.find(capability.node_type);
        if (it == metadata_.end()) {
            continue;
        }

        auto& metadata = it->second;
        const char* role = PipelineTrainingSupportRoleName(capability.role);
        const char* reason =
            capability.reason != nullptr ? capability.reason : "";
        UpsertSupportAxis(metadata, "Training Role", role, true, reason);
        if (capability.role == PipelineTrainingSupportRole::ModelLayer) {
            UpsertSupportAxis(
                metadata,
                "Model Builder",
                "supported",
                true,
                reason);
        } else if (capability.role == PipelineTrainingSupportRole::Activation) {
            UpsertSupportAxis(
                metadata,
                "Activation",
                "supported",
                true,
                reason);
        } else if (capability.role == PipelineTrainingSupportRole::Loss) {
            UpsertSupportAxis(
                metadata,
                "Loss",
                "supported",
                true,
                reason);
        } else if (capability.role == PipelineTrainingSupportRole::Optimizer) {
            UpsertSupportAxis(
                metadata,
                "Optimizer",
                "supported",
                true,
                reason);
        } else if (capability.role == PipelineTrainingSupportRole::DataSource) {
            UpsertSupportAxis(
                metadata,
                "Data Source",
                "supported",
                true,
                reason);
        } else if (capability.role == PipelineTrainingSupportRole::Preprocessing) {
            UpsertSupportAxis(
                metadata,
                "Preprocessing",
                "supported",
                true,
                reason);
        }
        UpsertSupportAxis(metadata, "Compile", "supported", true, reason);
        UpsertSupportAxis(metadata, "Training", "supported", true, reason);
        const auto owner_it = std::find_if(
            metadata.support_axes.begin(),
            metadata.support_axes.end(),
            [](const SupportAxisDefinition& axis) {
                return axis.name == "Implementation Owner";
            });
        if (owner_it == metadata.support_axes.end() ||
            !owner_it->supported || owner_it->value == "none" ||
            owner_it->value == "unknown") {
            UpsertSupportAxis(
                metadata,
                "Implementation Owner",
                "training_backend",
                true,
                reason);
        }
        ApplySupportState(metadata, "real", true, reason);

    }

    const auto apply_task_type_guidance =
        [this](NodeType node_type, const char* task_type, const char* guidance) {
            auto it = metadata_.find(node_type);
            if (it == metadata_.end()) {
                return;
            }
            UpsertSupportAxis(
                it->second,
                "Task Type",
                task_type,
                true,
                guidance);
        };

    apply_task_type_guidance(
        NodeType::MSELoss,
        "regression",
        "Use for numeric targets and continuous-value prediction.");
    apply_task_type_guidance(
        NodeType::L1Loss,
        "regression",
        "Use for robust numeric-target regression.");
    apply_task_type_guidance(
        NodeType::SmoothL1Loss,
        "regression",
        "Use for robust numeric-target regression with smoother gradients.");
    apply_task_type_guidance(
        NodeType::HuberLoss,
        "regression",
        "Use for numeric-target regression when outliers should have limited influence.");
    apply_task_type_guidance(
        NodeType::CrossEntropyLoss,
        "multiclass_classification",
        "Use for mutually exclusive class labels with logits.");
    apply_task_type_guidance(
        NodeType::FocalLoss,
        "multiclass_classification",
        "Use for imbalanced mutually exclusive class labels with logits.");
    apply_task_type_guidance(
        NodeType::SoftDiceLoss,
        "segmentation",
        "Use for probability masks and same-shaped Float32 target masks.");
    apply_task_type_guidance(
        NodeType::TverskyLoss,
        "segmentation",
        "Use for imbalanced probability masks with tunable false-positive and false-negative penalties.");
    apply_task_type_guidance(
        NodeType::JaccardLoss,
        "segmentation",
        "Use for IoU-style probability masks and same-shaped Float32 target masks.");
    apply_task_type_guidance(
        NodeType::NLLLoss,
        "multiclass_classification",
        "Use for class labels when the model outputs log probabilities.");
    apply_task_type_guidance(
        NodeType::PreferencePairLoss,
        "language_model",
        "Use for chosen and rejected answer pairs on a language model.");
    apply_task_type_guidance(
        NodeType::CoxLoss,
        "time_to_event",
        "Use for a time column and an event column (1 = the event happened, 0 = censored): ranks rows by risk.");
    apply_task_type_guidance(
        NodeType::SISDRLoss,
        "noise_removal",
        "Use for a model that takes noise out of recordings, with the clean clips as the targets.");
    apply_task_type_guidance(
        NodeType::MultiResolutionStftLoss,
        "noise_removal",
        "Use beside an SI-SDR Loss: it hears the level and the shape of the spectrum, which SI-SDR does not.");
    apply_task_type_guidance(
        NodeType::AngularMarginLoss,
        "multiclass_classification",
        "Use after a Cosine Dense for an embedding that tells people, faces or products apart, also ones it never saw.");
    apply_task_type_guidance(
        NodeType::MatchingPairsLoss,
        "matching_pairs",
        "Use after a Paired Embeddings for two encoders that learn which rows of two parts belong together, such as "
        "recordings and their texts.");
    apply_task_type_guidance(
        NodeType::BCELoss,
        "binary_classification",
        "Use for binary targets when predictions are probabilities.");
    apply_task_type_guidance(
        NodeType::BCEWithLogits,
        "binary_classification",
        "Use for binary targets when the model outputs logits.");

    const auto apply_workflow_lane_guidance =
        [this](NodeType node_type, const char* lane, const char* guidance) {
            auto it = metadata_.find(node_type);
            if (it == metadata_.end()) {
                return;
            }
            UpsertSupportAxis(
                it->second,
                "Workflow Lane",
                lane,
                true,
                guidance);
        };

    apply_workflow_lane_guidance(
        NodeType::LinearRegressionNode,
        "classic_ml",
        "Table-path classical ML baseline for numeric regression.");
    apply_workflow_lane_guidance(
        NodeType::PolynomialRegressionNode,
        "classic_ml",
        "Table-path classical ML baseline for polynomial regression.");
    apply_workflow_lane_guidance(
        NodeType::SVMRegressor,
        "classic_ml",
        "Table-path classical ML kernel regression for numeric tabular features.");
    apply_workflow_lane_guidance(
        NodeType::DecisionTreeClassifier,
        "classic_ml",
        "Table-path classical ML classifier for numeric tabular features.");
    apply_workflow_lane_guidance(
        NodeType::RandomForestClassifier,
        "classic_ml",
        "Table-path classical ML ensemble classifier for numeric tabular features.");
    apply_workflow_lane_guidance(
        NodeType::GradientBoostingClassifier,
        "classic_ml",
        "Table-path boosted classical ML trees for a class, a number or a time to event from numeric tabular features.");
    apply_workflow_lane_guidance(
        NodeType::NaiveBayesClassifier,
        "classic_ml",
        "Table-path classical ML probabilistic classifier for numeric tabular features.");
    apply_workflow_lane_guidance(
        NodeType::KNNClassifier,
        "classic_ml",
        "Table-path classical ML nearest-neighbour classifier for numeric tabular features.");
    apply_workflow_lane_guidance(
        NodeType::LogisticRegressionNode,
        "classic_ml",
        "Table-path classical ML linear classifier for numeric tabular features.");
    apply_workflow_lane_guidance(
        NodeType::SVMClassifier,
        "classic_ml",
        "Table-path classical ML kernel classifier for numeric tabular features.");
    apply_workflow_lane_guidance(
        NodeType::TreeModelPredictor,
        "classic_ml",
        "Table-path classical ML inference node for saved tree-family model artifacts.");
    apply_workflow_lane_guidance(
        NodeType::RegressionModelPredictor,
        "classic_ml",
        "Table-path inference node for fitted linear and polynomial regression artifacts.");
    apply_workflow_lane_guidance(
        NodeType::ClassicModelPredictor,
        "classic_ml",
        "Table-path inference node for fitted classic ML models (Model input or saved file).");

    const std::string simulation_reason =
        "GraphExecutor owns bounded scalar control evaluation for the live "
        "simulation lane; PipelineExecutor and the training backend reject it.";
    for (const auto& capability : kBuiltInSimulationRuntimeCapabilities) {
        auto it = metadata_.find(capability.node_type);
        if (it == metadata_.end()) continue;
        apply_workflow_lane_guidance(
            capability.node_type, "simulation", simulation_reason.c_str());
        UpsertSupportAxis(it->second, "Simulation Runtime", "supported", true,
                          simulation_reason);
        UpsertSupportAxis(it->second, "Implementation Owner", "graph_executor",
                          true, simulation_reason);
        ApplySupportState(it->second, "real", true, simulation_reason);
    }

    for (NodeType node_type : {
             NodeType::Dense,
             NodeType::Dropout,
             NodeType::BatchNorm,
             NodeType::LSTM,
             NodeType::GRU,
         }) {
        apply_workflow_lane_guidance(
            node_type,
            "deep_learning",
            "Training-backend deep learning architecture node.");
    }

    // The RL graph's nodes: compiled by GraphCompiler's RL branch and trained
    // by the Engine's PPO (TOFIX195 S4.3), SAC (TOFIX216 S4), TD3 (TOFIX216 TD3 U4) or DQN (DQN V4)
    const std::string rl_reason =
        "GraphCompiler compiles the RL graph and the Engine's PPO, SAC, TD3 or DQN (core/rl) trains it on the "
        "environment's copies; PipelineExecutor and the supervised trainer do not run it.";
    for (NodeType node_type : {NodeType::RLEnvironment, NodeType::PolicyHead, NodeType::ValueHead, NodeType::PPO,
                               NodeType::QHead, NodeType::SAC, NodeType::TD3, NodeType::DQN,
                               NodeType::TaskObservations, NodeType::TaskRewards, NodeType::TaskEnds,
                               NodeType::TaskStart, NodeType::TaskActions}) {
        auto it = metadata_.find(node_type);
        if (it == metadata_.end()) continue;
        apply_workflow_lane_guidance(node_type, "reinforcement_learning", rl_reason.c_str());
        UpsertSupportAxis(it->second, "Implementation Owner", "rl_trainer", true, rl_reason);
        ApplySupportState(it->second, "real", true, rl_reason);
    }

    // Native language tasks train through the graph worker. They do not
    // expose individual layers of the nested decoder on this canvas.
    for (auto& [type, metadata] : metadata_) {
        if (!gui::IsLanguageTrainingNode(type)) continue;
        const std::string reason = "Train runs this language workflow using the selected decoder and device.";
        apply_workflow_lane_guidance(type, "language_training", reason.c_str());
        UpsertSupportAxis(metadata, "Implementation Owner", "language_trainer", true, reason);
        UpsertSupportAxis(metadata, "Training Backend", "language_trainer", true, reason);
        UpsertSupportAxis(metadata, "Compile", "supported", true, reason);
        UpsertSupportAxis(metadata, "Training", "supported", true, reason);
        ApplySupportState(metadata, "real", true, reason);
    }

    const auto has_workflow_lane = [](const NodeMetadata& metadata) {
        return std::any_of(
            metadata.support_axes.begin(),
            metadata.support_axes.end(),
            [](const SupportAxisDefinition& axis) {
                return axis.name == "Workflow Lane";
            });
    };

    for (const auto& capability : GetPipelineOperatorRuntimeCapabilities()) {
        auto it = metadata_.find(capability.node_type);
        if (it == metadata_.end() || has_workflow_lane(it->second)) {
            continue;
        }
        apply_workflow_lane_guidance(
            capability.node_type,
            "data_studio_analytics",
            "PipelineExecutor-backed Data Studio analytics or preprocessing node.");
    }

    for (auto& [node_type, metadata] : metadata_) {
        (void)node_type;
        if (has_workflow_lane(metadata)) continue;
        const char* lane = DefaultWorkflowLane(metadata.category);
        UpsertSupportAxis(
            metadata,
            "Workflow Lane",
            lane,
            std::string_view(lane) != "unclassified",
            "Category-derived fallback used only when no narrower runtime "
            "workflow lane is declared.");
    }

    const std::string ui_only_reason =
        "No graph runtime or training backend owner is registered; this node "
        "is currently a UI/panel workflow surface.";
    for (auto& [node_type, metadata] : metadata_) {
        const bool has_implementation_owner = std::any_of(
            metadata.support_axes.begin(),
            metadata.support_axes.end(),
            [](const SupportAxisDefinition& axis) {
                return axis.name == "Implementation Owner";
            });
        if (!metadata.IsImplemented() ||
            has_implementation_owner ||
            IsTrainingMetadataCategory(metadata.category)) {
            continue;
        }

        UpsertSupportAxis(
            metadata,
            "Implementation Owner",
            "ui_only",
            true,
            ui_only_reason);
        ApplySupportState(metadata, "partial", true, ui_only_reason);
    }
}

void NodeMetadataRegistry::RegisterNode(NodeMetadata metadata) {
    // The Mode of a node that fits values reads as the toggle says (TOFIX253).
    for (auto& param : metadata.parameters)
        if (param.name == "operation_mode" && param.enum_labels.empty() &&
            param.enum_values == std::vector<std::string>{"fit_transform", "transform_only"})
            param.enum_labels = {"Fit + Transform", "Transform Only"};
    metadata_[metadata.type] = std::move(metadata);
}

const NodeMetadata* NodeMetadataRegistry::GetMetadata(NodeType type) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = metadata_.find(type);
    return it != metadata_.end() ? &it->second : nullptr;
}

const NamedInputsDefinition* NamedInputsOf(NodeType type) {
    auto& registry = NodeMetadataRegistry::Instance();
    registry.Initialize();
    const NodeMetadata* metadata = registry.GetMetadata(type);
    return metadata ? metadata->named_inputs : nullptr;
}

std::vector<const NodeMetadata*> NodeMetadataRegistry::GetByCategory(NodeCategory category, bool include_templates) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<const NodeMetadata*> result;
    for (const auto& [type, meta] : metadata_) {
        if (meta.category == category) {
            if (include_templates || meta.IsImplemented()) {
                result.push_back(&meta);
            }
        }
    }
    std::sort(result.begin(), result.end(), [](const NodeMetadata* a, const NodeMetadata* b) {
        if (a->usage_count != b->usage_count) return a->usage_count > b->usage_count;
        return a->name < b->name;
    });
    return result;
}

std::vector<const NodeMetadata*> NodeMetadataRegistry::GetAllMetadata() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<const NodeMetadata*> result;
    result.reserve(metadata_.size());
    for (const auto& [type, meta] : metadata_) {
        (void)type;
        result.push_back(&meta);
    }
    std::sort(
        result.begin(),
        result.end(),
        [](const NodeMetadata* lhs, const NodeMetadata* rhs) {
            const int lhs_type = static_cast<int>(lhs->type);
            const int rhs_type = static_cast<int>(rhs->type);
            if (lhs_type != rhs_type) {
                return lhs_type < rhs_type;
            }
            return lhs->name < rhs->name;
        });
    return result;
}

std::vector<const NodeMetadata*> NodeMetadataRegistry::Search(const std::string& query, bool include_templates) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<const NodeMetadata*> result;
    if (query.empty()) return result;
    for (const auto& [type, meta] : metadata_) {
        if (!include_templates && meta.IsTemplate()) continue;
        if (MatchesQuery(meta, query)) result.push_back(&meta);
    }
    std::string lower_query = query;
    std::transform(lower_query.begin(), lower_query.end(), lower_query.begin(), ::tolower);
    std::sort(result.begin(), result.end(), [&lower_query](const NodeMetadata* a, const NodeMetadata* b) {
        std::string name_a = a->name, name_b = b->name;
        std::transform(name_a.begin(), name_a.end(), name_a.begin(), ::tolower);
        std::transform(name_b.begin(), name_b.end(), name_b.begin(), ::tolower);
        bool exact_a = (name_a == lower_query), exact_b = (name_b == lower_query);
        if (exact_a != exact_b) return exact_a > exact_b;
        bool starts_a = (name_a.find(lower_query) == 0), starts_b = (name_b.find(lower_query) == 0);
        if (starts_a != starts_b) return starts_a > starts_b;
        return a->usage_count > b->usage_count;
    });
    return result;
}

std::vector<NodeCategory> NodeMetadataRegistry::GetCategories() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<NodeCategory> result;
    for (auto category : category_order_) {
        for (const auto& [type, meta] : metadata_) {
            if (meta.category == category) { result.push_back(category); break; }
        }
    }
    return result;
}

std::vector<const NodeMetadata*> NodeMetadataRegistry::GetMostUsed(size_t count) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<const NodeMetadata*> result;
    for (const auto& [type, meta] : metadata_) {
        if (meta.usage_count > 0 && meta.IsImplemented()) result.push_back(&meta);
    }
    std::sort(result.begin(), result.end(), [](const NodeMetadata* a, const NodeMetadata* b) {
        return a->usage_count > b->usage_count;
    });
    if (result.size() > count) result.resize(count);
    return result;
}

std::vector<const NodeMetadata*> NodeMetadataRegistry::GetRecent(size_t count) const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<const NodeMetadata*> result;
    for (size_t i = 0; i < std::min(count, recent_nodes_.size()); ++i) {
        auto it = metadata_.find(recent_nodes_[i]);
        if (it != metadata_.end()) result.push_back(&it->second);
    }
    return result;
}

std::vector<const NodeMetadata*> NodeMetadataRegistry::GetFavorites() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<const NodeMetadata*> result;
    for (NodeType type : favorites_) {
        auto it = metadata_.find(type);
        if (it != metadata_.end()) result.push_back(&it->second);
    }
    return result;
}

void NodeMetadataRegistry::RecordUsage(NodeType type) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = metadata_.find(type);
    if (it != metadata_.end()) { it->second.usage_count++; AddToRecent(type); }
}

void NodeMetadataRegistry::AddToRecent(NodeType type) {
    recent_nodes_.erase(std::remove(recent_nodes_.begin(), recent_nodes_.end(), type), recent_nodes_.end());
    recent_nodes_.insert(recent_nodes_.begin(), type);
    if (recent_nodes_.size() > MAX_RECENT) recent_nodes_.resize(MAX_RECENT);
}

void NodeMetadataRegistry::ToggleFavorite(NodeType type) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = std::find(favorites_.begin(), favorites_.end(), type);
    if (it != favorites_.end()) {
        favorites_.erase(it);
        auto meta_it = metadata_.find(type);
        if (meta_it != metadata_.end()) meta_it->second.is_favorite = false;
    } else {
        favorites_.push_back(type);
        auto meta_it = metadata_.find(type);
        if (meta_it != metadata_.end()) meta_it->second.is_favorite = true;
    }
}

void NodeMetadataRegistry::LoadTemplates(const std::string& directory) {
    namespace fs = std::filesystem;

    if (!fs::exists(directory)) {
        spdlog::warn("NodeMetadataRegistry: Template directory does not exist: {}", directory);
        return;
    }

    int loaded_count = 0;

    // Resource template IDs must not depend on filesystem enumeration order.
    std::vector<fs::path> template_files;
    for (const auto& entry : fs::directory_iterator(directory)) {
        if (entry.path().extension() == ".json") {
            template_files.push_back(entry.path());
        }
    }
    std::sort(template_files.begin(), template_files.end());

    for (const auto& template_file : template_files) {
            try {
                std::ifstream file(template_file);
                if (!file.is_open()) {
                    spdlog::warn("NodeMetadataRegistry: Could not open template file: {}", template_file.string());
                    continue;
                }

                nlohmann::json root = nlohmann::json::parse(file);

                // Get category info
                std::string category_name = root.value("category", "Unknown");
                std::string category_description = root.value("description", "");

                // Parse templates array
                if (root.contains("templates") && root["templates"].is_array()) {
                    for (const auto& tmpl : root["templates"]) {
                        NodeMetadata meta;

                        // Basic info
                        meta.type = NodeType::Unknown;  // Template nodes use Unknown type
                        meta.name = tmpl.value("name", "Unknown");
                        meta.icon = ICON_FA_CUBE;  // Default icon for templates
                        meta.status = NodeImplementationStatus::Template;
                        meta.badge = tmpl.value("badge", "Coming Soon");  // Badge text for display

                        meta.category = ParseTemplateCategory(category_name);

                        // Keywords
                        if (tmpl.contains("keywords") && tmpl["keywords"].is_array()) {
                            for (const auto& kw : tmpl["keywords"]) {
                                meta.keywords.push_back(kw.get<std::string>());
                            }
                        }

                        // Documentation
                        meta.brief_description = tmpl.value("brief_description", "");
                        meta.help_text = tmpl.value("help_text", "");
                        meta.example_usage = tmpl.value("implementation_notes", "");  // Show implementation notes as example

                        // Ports - inputs
                        if (tmpl.contains("inputs") && tmpl["inputs"].is_array()) {
                            for (const auto& inp : tmpl["inputs"]) {
                                PortDefinition port;
                                port.name = inp.value("name", "Input");
                                port.type = ParseTemplatePinType(inp.value("type", "Dataset"));
                                port.required = inp.value("required", true);
                                port.description = inp.value("description", "");
                                meta.inputs.push_back(port);
                            }
                        }

                        // Ports - outputs
                        if (tmpl.contains("outputs") && tmpl["outputs"].is_array()) {
                            for (const auto& out : tmpl["outputs"]) {
                                PortDefinition port;
                                port.name = out.value("name", "Output");
                                port.type = ParseTemplatePinType(out.value("type", "Dataset"));
                                port.required = true;
                                port.description = out.value("description", "");
                                meta.outputs.push_back(port);
                            }
                        }

                        // Parameters
                        if (tmpl.contains("parameters") && tmpl["parameters"].is_array()) {
                            for (const auto& param : tmpl["parameters"]) {
                                ParameterDefinition pdef;
                                pdef.name = param.value("name", "param");
                                pdef.type = param.value("type", "string");
                                pdef.default_value = param.value("default", "");
                                pdef.description = param.value("description", "");
                                pdef.validation = param.value("validation", "");
                                pdef.display_name = param.value("display_name", param.value("label", ""));
                                pdef.group = param.value("group", "");
                                pdef.required = param.value("required", false);
                                pdef.advanced = param.value("advanced", false);

                                if (param.contains("enum_values") && param["enum_values"].is_array()) {
                                    for (const auto& ev : param["enum_values"]) {
                                        pdef.enum_values.push_back(ev.get<std::string>());
                                    }
                                }

                                meta.parameters.push_back(pdef);
                            }
                        }

                        // Assign a unique NodeType ID for this template (starting at 10000)
                        // This ensures ImGui::PushID() gets a unique value for each template node
                        NodeType template_type = static_cast<NodeType>(10000 + loaded_count);
                        meta.type = template_type;

                        // Store the template with its unique type
                        metadata_[template_type] = meta;

                        loaded_count++;
                    }
                }
            } catch (const std::exception& e) {
                spdlog::error("NodeMetadataRegistry: Error parsing template file {}: {}", template_file.string(), e.what());
            }
    }

    spdlog::debug("NodeMetadataRegistry: Loaded {} template nodes from {}", loaded_count, directory);
}
std::vector<NodeType> NodeMetadataRegistry::FavoriteTypes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return favorites_;
}

std::vector<NodeType> NodeMetadataRegistry::RecentTypes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return recent_nodes_;
}

void NodeMetadataRegistry::SetUserNodes(const std::vector<NodeType>& favorites, const std::vector<NodeType>& recent) {
    std::lock_guard<std::mutex> lock(mutex_);
    favorites_.clear();
    for (auto& [type, meta] : metadata_) meta.is_favorite = false;
    for (NodeType type : favorites) {
        auto it = metadata_.find(type);
        if (it == metadata_.end()) continue;  // a type this build does not have
        if (std::find(favorites_.begin(), favorites_.end(), type) != favorites_.end()) continue;
        favorites_.push_back(type);
        it->second.is_favorite = true;
    }
    recent_nodes_.clear();
    for (NodeType type : recent) {
        if (metadata_.count(type) && std::find(recent_nodes_.begin(), recent_nodes_.end(), type) == recent_nodes_.end())
            recent_nodes_.push_back(type);
        if (recent_nodes_.size() == MAX_RECENT) break;
    }
}

bool NodeMetadataRegistry::MatchesQuery(const NodeMetadata& metadata, const std::string& query) const {
    std::string lower_query = query;
    std::transform(lower_query.begin(), lower_query.end(), lower_query.begin(), ::tolower);
    std::string lower_name = metadata.name;
    std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(), ::tolower);
    if (lower_name.find(lower_query) != std::string::npos) return true;
    for (const auto& keyword : metadata.keywords) {
        std::string lower_keyword = keyword;
        std::transform(lower_keyword.begin(), lower_keyword.end(), lower_keyword.begin(), ::tolower);
        if (lower_keyword.find(lower_query) != std::string::npos) return true;
    }
    std::string lower_desc = metadata.brief_description;
    std::transform(lower_desc.begin(), lower_desc.end(), lower_desc.begin(), ::tolower);
    if (lower_desc.find(lower_query) != std::string::npos) return true;
    return false;
}

// =============================================================================
// Data Source Nodes (I/O)
// =============================================================================
void NodeMetadataRegistry::InitializeCatalogPreviewNodes() {
    struct PreviewDefinition {
        NodeType type;
        NodeCategory category;
        const char* name;
        std::initializer_list<const char*> keywords;
    };

    const std::initializer_list<PreviewDefinition> previews = {
        {NodeType::TransformerEncoder, NodeCategory::Attention, "Transformer Encoder", {"transformer", "attention", "encoder"}},
        {NodeType::TransformerDecoder, NodeCategory::Attention, "Transformer Decoder", {"transformer", "attention", "decoder"}},
        {NodeType::CyxTransformerDecoder, NodeCategory::Attention, "Cyx Transformer Decoder", {"transformer", "attention", "decoder", "cyx", "loop"}},
        {NodeType::PositionalEncoding, NodeCategory::Attention, "Positional Encoding", {"transformer", "position", "encoding"}},
        {NodeType::ELU, NodeCategory::Activation, "ELU", {"activation"}},
        {NodeType::Swish, NodeCategory::Activation, "Swish", {"activation"}},
        {NodeType::Mish, NodeCategory::Activation, "Mish", {"activation"}},
        {NodeType::Hardswish, NodeCategory::Activation, "Hardswish", {"activation"}},
        {NodeType::Hardsigmoid, NodeCategory::Activation, "Hardsigmoid", {"activation"}},
        {NodeType::ReLU6, NodeCategory::Activation, "ReLU6", {"activation"}},
        {NodeType::Parameter, NodeCategory::Utility, "Parameter", {"parameter", "constant"}},
        {NodeType::SineWave, NodeCategory::Signal, "Sine Wave", {"signal", "sine", "wave"}},
        {NodeType::StepSignal, NodeCategory::Signal, "Step Signal", {"signal", "step"}},
        {NodeType::RampSignal, NodeCategory::Signal, "Ramp Signal", {"signal", "ramp"}},
        {NodeType::Resize, NodeCategory::Preprocessing, "Resize", {"image", "resize"}},
        {NodeType::DNNClassify, NodeCategory::DNN, "DNN Classify", {"dnn", "classification"}},
        {NodeType::DNNPoseEstimate, NodeCategory::DNN, "DNN Pose Estimate", {"dnn", "pose"}},
        {NodeType::DNNFaceDetect, NodeCategory::DNN, "DNN Face Detect", {"dnn", "face", "detection"}},
        {NodeType::DNNPreprocess, NodeCategory::DNN, "DNN Preprocess", {"dnn", "preprocess"}},
        {NodeType::PretrainedMobileNet, NodeCategory::DNN, "Pretrained MobileNet", {"pretrained", "mobilenet"}},
        {NodeType::PretrainedOpenPose, NodeCategory::DNN, "Pretrained OpenPose", {"pretrained", "pose"}},
        {NodeType::PretrainedFaceNet, NodeCategory::DNN, "Pretrained FaceNet", {"pretrained", "face"}},
        {NodeType::NonMaxSuppression, NodeCategory::DNN, "Non-Max Suppression", {"detection", "nms"}},
        {NodeType::ArgMax, NodeCategory::Utility, "ArgMax", {"tensor", "argmax"}},
        {NodeType::TopK, NodeCategory::Utility, "Top K", {"tensor", "topk"}},
        {NodeType::ThresholdFilter, NodeCategory::DNN, "Threshold Filter", {"threshold", "filter"}},
        {NodeType::PivotTable, NodeCategory::DataTransform, "Pivot Table", {"table", "pivot"}},
        {NodeType::UnionTables, NodeCategory::DataTransform, "Union Tables", {"table", "union"}},
        {NodeType::CrossTabulation, NodeCategory::DataTransform, "Cross Tabulation", {"table", "crosstab"}},
        {NodeType::ImageFolderDataset, NodeCategory::DataSources, "Image Folder Dataset", {"image", "folder", "dataset"}},
        {NodeType::MNISTDataset, NodeCategory::DataSources, "MNIST Dataset", {"mnist", "dataset"}},
        {NodeType::CIFAR10Dataset, NodeCategory::DataSources, "CIFAR-10 Dataset", {"cifar", "dataset"}},
        {NodeType::PluginCustom, NodeCategory::Plugin, "Custom Plugin Node", {"plugin", "custom", "extension"}},
    };

    for (const auto& preview : previews) {
        if (metadata_.find(preview.type) != metadata_.end()) {
            continue;
        }

        NodeMetadata metadata;
        metadata.type = preview.type;
        metadata.category = preview.category;
        metadata.name = preview.name;
        metadata.icon = GetCategoryIcon(preview.category);
        metadata.keywords.assign(preview.keywords.begin(), preview.keywords.end());
        metadata.brief_description =
            std::string(preview.name) + " is planned and not yet available in the runtime.";
        metadata.status = NodeImplementationStatus::Template;
        metadata.badge = "Coming Soon";
        RegisterNode(std::move(metadata));
    }
}
void NodeMetadataRegistry::InitializeDataSourceNodes() {
    // ===== Smart I/O Nodes (Universal - replaces individual format nodes) =====
    RegisterNode(WithPropertiesEditor({NodeType::DataInput, NodeCategory::DataSources, "Data Input", ICON_FA_FILE_IMPORT,
        {"csv", "tsv", "parquet", "feather", "arrow", "ipc", "input", "load", "read", "import", "file"}, 0, false,
        "Configure and load a project dataset through the Data Input dialog",
        "The dialog owns source discovery, parsing options, schema inspection, "
        "column roles, preview, and loading. The node emits one Dataset artifact. "
        "The source is a file or folder of this computer, a file in CyxCloud, or files that the dialog downloads "
        "from Kaggle or Hugging Face into the project's datasets folder, where the node then reads them. "
        "Its Columns tab lists every column with a few of its values, its type of data (numbers, category, text, number "
        "list, picture, sound, or one a plugin adds) and why it was chosen, and what the column is used for. "
        "A table file is used as a table, text, token tagging or a time series. "
        "A chosen column shows the settings of its type: the sample rate of a Sound column and what the graph makes of "
        "it, the lower case of a Text column, and what the numbers of a Number list count in a sound (Mel frames, other "
        "frames, seconds or milliseconds; only numbers to begin with). "
        "Where a Sound column or a counted Number list is in use, Apply reads every row and opens the files the cells name: "
        "the strip says how many rows can be used, and each column what was found in it, with its first row that cannot be read. "
        "Train learns the texts' characters and the categories from the Train rows and keeps them with the model.",
        "",
        {}, {{"Dataset", PinType::Dataset, true,
              "Loaded dataset with source, schema, column-role, row-count, and backing-store metadata."}},
        {{"file_path", "file", "", "The file it reads, chosen in the dialog: one on this computer, or one downloaded into the project from Kaggle or Hugging Face", {}, "*.csv;*.tsv;*.parquet;*.feather;*.fea;*.arrow;*.ipc;*.zip;*.txt"},
         {"file_type", "enum", "auto", "Input format", {"auto", "csv", "tsv", "parquet", "feather", "arrow", "ipc", "zip_text", "txt"}, ""},
         {"archive_member", "string", "", "ZIP text: exact member paths, one per line; original UTF-8 rows in selection order with SHA-256 provenance; up to 4096 selections / 64 MiB combined text. Text file in a ZIP: the one file to read (empty = the ZIP's only file)", {}, ""},
         {"column_types", "string", "", "The types of data chosen by hand on the dialog's Columns tab, as JSON: {\"code\": \"category\"}. Types: numbers, category, text, number_list, picture, sound, or one a plugin adds. A column that is not named has the type its values say (empty = all of them). The Data Loader's pins follow the types; a type that cannot read its column's values is not offered", {}, ""},
         {cyxwiz::kColumnReadingParameter, "string", "", "How the values of a column are read, set on the dialog's Columns tab, as JSON: {\"text\": {\"lower_case\": \"false\"}}. Only what was changed is there (empty = nothing). Sound: sample_rate in Hz (none = the files' own). Text: lower_case, false keeps the capital letters. Number list: counted_in, what its numbers count in a sound: mel_frames, frames (with hop in samples and rate in Hz), seconds or milliseconds (none = they are only numbers); sound and text name the columns it counts in and for, where there are several", {}, ""},
         {"configured", "bool", "false", "Whether the dialog has applied a source contract", {}, "", "", "", false, false,
          ParameterConsumption::UiOnly}},
        NodeImplementationStatus::Implemented}, NodePropertiesEditor::Dialog));

    RegisterNode(WithPropertiesEditor({NodeType::DataOutput, NodeCategory::DataSources, "Data Output", ICON_FA_FILE_EXPORT,
        {"csv", "parquet", "output", "save", "write", "export", "file"}, 0, false,
        "Universal data exporter - supports CSV and Parquet", "", "",
        {{"Data", PinType::Dataset, true, "Input dataset"}}, {},
        {{"file_path", "file", "", "Output file", {}, "*.csv;*.parquet"},
         {"path_base", "enum", "project", "Where a relative output path is resolved: project (the project folder, like Data Input paths) or exports (the project exports folder; graphs saved before 2026-09-24 load with this). An empty path always writes to the exports folder.", {"project", "exports"}, "", "Relative To", "Output", false, true},
         {"file_type", "enum", "csv", "Output format", {"csv", "parquet"}, ""},
         {"configured", "bool", "false", "Dialog configured", {}, "", "", "", false, false,
          ParameterConsumption::UiOnly}},
        NodeImplementationStatus::Implemented}, NodePropertiesEditor::Dialog));

    ParameterDefinition rows_to_use{loader_keys::kRowsToUse, "enum", "all",
        "The Train rows a run reads. A share: the same rows every epoch, drawn from the seed, for a quick try. One batch: "
        "the same batch again and again, to see that the model can learn at all. Validation and Test keep their rows",
        {"all", "share", "one_batch"}, "", LoaderSettingName(loader_keys::kRowsToUse), "Training", false, true};
    rows_to_use.enum_labels = {"All", "A share", "One batch"};
    ParameterDefinition similar_lengths{loader_keys::kSimilarLengths, "bool", "true",
        "Rows of about the same length share a batch, so less of it is filler. For sounds, texts and number lists; "
        "nothing changes for rows of one size. The batches are still drawn in a new order every epoch",
        {}, "", LoaderSettingName(loader_keys::kSimilarLengths), "Training", false, true};
    similar_lengths.absent_value = "false";  // graphs saved before the setting
    ParameterDefinition batch_by{loader_keys::kBatchBy, "enum", "rows",
        "What fills a batch. Rows: batch_size of them. Length: rows until their padded length (rows x the longest one) "
        "would pass batch_length, and never more than batch_size rows",
        {"rows", "length"}, "", LoaderSettingName(loader_keys::kBatchBy), "Training", false, true};
    batch_by.enum_labels = {"Rows", "Length"};
    ParameterDefinition prefetch{"prefetch_factor", "int", "2",
        "Batches prepared ahead while the model trains, for all data but rows with an answer for each token. More of them even out slow files, and take "
        "memory. 0: each batch is made when the model asks for it",
        {}, "0-64", "Prefetch", "Runtime", false, true};
    prefetch.absent_value = "0";  // a graph that lacks it queues none
    RegisterNode({NodeType::DataLoader, NodeCategory::DataPipeline, "Data Loader", ICON_FA_DATABASE,
        {"batch", "loader", "dataloader", "shuffle", "epoch", "training", "pins", "columns", "filler"}, 0, false,
        "Gives the model its batches: a pin for each column it uses",
        "Gives one pin for each column a model uses, so a wire says what a column is for: an input of the model, "
        "or an answer for the loss. The data says the type of a pin: numbers (every number column in one pin), a "
        "category, a text, a list of numbers, a picture or a sound. A Picture pin reads the files its column names, and "
        "the picture steps behind it (Resize first) change what that pin gives. Rows of their own length are filled up to the "
        "longest of the batch, and carry their lengths to the layers their pin feeds. The pins are a list saved with "
        "the graph: a new one goes to the end, and a wire stays on its pin when the list changes. Properties shows "
        "each pin with its type and what it is wired to; the dialog's Pins tab adds, removes, renames and orders them, "
        "sets how shorter rows are filled and where longer ones are cut, and Match to the data again fits them to "
        "changed data, after saying what it would do. A node without a saved list gives Data and Labels. A pin may go to "
        "the model and to a loss's Targets at the same time: the model then learns to give its own input back, as the "
        "steps on the pin and Normalize leave it, and the run needs no label. See a batch "
        "shows the rows a run would read, and how much of a batch is filler.",
        "",
        {{"Partitions", PinType::Dataset, true, "Resolved partition set from Data Split"}},
        {{"Data", PinType::Tensor, true, "The columns the model learns from, a batch at a time. Wired to a loss's Targets too, they are also what it learns to give back: numbers and pictures, not texts or sounds"},
         {"Labels", PinType::Labels, false,
          "The label column, a batch at a time, for a loss's targets or a metric (Compile refuses them wired into the model)"}},
        {{"epochs", "int", "10", "Training epochs", {}, "1-10000", "", "Training", false, false},
         {"batch_size", "int", "32", "Samples per batch", {}, "1-100000", "", "Training", false, false},
         {"shuffle", "bool", "true", "Shuffle the Train rows every epoch, from the seed; a table kept on disk draws each batch from several row groups at once (as many as a quarter of the data budget holds, at least 4). It orders the batches only: which rows are training, validation and test is the Data Split's own Shuffle", {}, "", "", "Training", false, false},
         {"drop_last", "bool", "false", "Drop incomplete final batch", {}, "", "", "Training", false, false},
         {"log_interval", "int", "10", "Batches between training loss and metric reports; the loss and metrics are read from the device there, and a NaN or infinite loss stops the run at the next one; the trace's full events and the Health gradient sizes are taken there too (0: each epoch's first and last batch)", {}, "0-100000", "", "Training", false, true},
         {"validation_freq", "int", "1", "Validation frequency in epochs", {}, "1-10000", "", "Training", false, true},
         {"seed", "int", "42", "DataLoader seed: each epoch's batch order, class balancing draw and image / audio augmentation (the Data Split's seed decides the split)", {}, "0-2147483647", "", "Training", false, true},
         {"model_seed", "int", "-1", "Model seed: weight initialisation, dropout and noise layers (each batch's draws come from it, the epoch and the batch number). -1 draws a seed when the run starts and records it in the run's trace, so a resumed run continues with it", {}, "-1-2147483647", "", "Training", false, true},
         {training_contract::kGradientAccumulationStepsKey,
          "int",
          training_contract::kGradientAccumulationStepsDefaultValue,
          "Batches per optimizer step; the batches left at an epoch's end get one more step, so no epoch's gradients reach the next",
          {},
          training_contract::kGradientAccumulationStepsValidation,
          "",
          "Training",
          false,
          true},
         {loader_keys::kBatchesPerEpoch, "int", "0", "Batches in an epoch; each epoch draws its own rows. 0: every row once", {}, "0-2147483647", LoaderSettingName(loader_keys::kBatchesPerEpoch), "Training", false, true},
         {loader_keys::kStopAfterSteps, "int", "0", "End the run after this many optimizer steps of the whole run, those before a resume too, with its last validation and checkpoint. The optimizer's schedule ends with them. 0: no limit", {}, "0-2147483647", LoaderSettingName(loader_keys::kStopAfterSteps), "Training", false, true},
         {loader_keys::kStopAfterMinutes, "int", "0", "End the run after this many minutes of training, with its last validation and checkpoint. Pauses, breakpoints, preparing the data and waiting for the GPU do not count; a resumed run goes on counting. 0: no limit", {}, "0-525600", LoaderSettingName(loader_keys::kStopAfterMinutes), "Training", false, true},
         rows_to_use,
         {loader_keys::kRowsShare, "float", "0.1", "With Rows to use: A share, how much of the Train rows (0.1 is one in ten)", {}, "0-1", LoaderSettingName(loader_keys::kRowsShare), "Training", false, true},
         {loader_keys::kViewsPerRow, "int", "1", "Each row this many times in a batch, changed differently by the graph's random steps, for learning without labels. batch_size counts the rows", {}, "1-64", LoaderSettingName(loader_keys::kViewsPerRow), "Training", false, true},
         similar_lengths,
         batch_by,
         {loader_keys::kBatchLength, "float", "0", "With Count by: Length, the most a batch holds, filler included: seconds for sounds, tokens for texts", {}, "", LoaderSettingName(loader_keys::kBatchLength), "Training", false, true},
         {loader_keys::kRowsPerClass, "int", "0", "So many rows of each class in a batch, for losses that compare rows of a class; batch_size / rows_per_class classes in a batch. 0: as they come", {}, "0-100000", LoaderSettingName(loader_keys::kRowsPerClass), "Training", false, true},
         {loader_keys::kValidationBatchSize, "int", "0", "Rows in a batch of Validation and Test. No gradients are kept there, so more rows fit. 0: the same as batch_size", {}, "0-100000", LoaderSettingName(loader_keys::kValidationBatchSize), "Training", false, true},
         {"num_workers", "int", "0", "Tables: threads that share the columns of each batch (0 or 1: none beside the one that asks). Pictures and sounds: threads that decode the files once, when they are prepared (0: every CPU core)", {}, "0-128", "", "Runtime", false, true},
         prefetch,
         {"generation_preview_enabled", "bool", "false", "Generate samples while training. Prompts, chat template, stop texts and decoding are on the Data Loader's Generation tab.", {}, "", "", "Generation previews", false, false},
         {"generation_preview_mode", "enum", "continuation", "continuation for a base model; chat for an instruction-tuned one (uses the chat template)", {"continuation", "chat"}, "", "", "Generation previews", false, false},
         {"generation_preview_max_new_tokens", "int", "64", "Maximum generated tokens per prompt", {}, "1-1024", "", "Generation previews", false, false},
         {"generation_preview_every", "int", "1", "Generate every N epochs or optimizer steps", {}, "1-1000000", "", "Generation previews", false, false},
         {"generation_preview_every_unit", "enum", "epochs", "What Every counts", {"epochs", "steps"}, "", "", "Generation previews", false, false},
         {"balance_classes", "bool", "false", "Balance the Train rows only: by the label's class, or by a Category pin such as the speaker when no label is wired", {}, "", "", "Balancing", false, true},
         {"balance_mode", "enum", "none", "Class balancing mode", {"none", "oversample", "undersample", "weighted_sampler"}, "", "", "Balancing", false, true},
         {"balance_target", "string", "max", "Class balancing target", {}, "", "", "Balancing", false, true},
         {"balance_seed", "int", "42", "Class balancing seed", {}, "0-2147483647", "", "Balancing", false, true},
         {loader_keys::kWeightColumn, "column", "", "A number column that says how often a row is drawn, against the others: 2 twice as often as 1, 0 never. The epoch keeps its length. Empty: none", {}, "", LoaderSettingName(loader_keys::kWeightColumn), "Balancing", false, true},
         {"save_best_checkpoint", "bool", "true", "Save best validation checkpoint: each better validation loss, or a better value of the measure the run is judged by (the C-index, the mean recall), saves best-<epoch> in the run's folder with the weights, the optimizer and the learning rate schedule of that epoch (the older best goes), and the run ends on it, all three put back", {}, "", "", "Checkpoint", false, true},
         {"early_stopping_patience", "int", "5", "Early stopping patience in validation checks", {}, "0-10000", "", "Checkpoint", false, true},
         {"keep_resume_checkpoints", "int", "1", "Resume checkpoints kept in the run's folder: one is written at each epoch end (resume-<next epoch>-0000000: the weights, the optimizer, the learning rate schedule, the seeds and where the run is) and the newest this many stay; Stop and keep a checkpoint writes one where the run stops, and a long epoch keeps one inside it (Checkpoint every). Train > Resume a run... lists each one kept and continues the one you pick. 0 = none: a stopped run cannot be continued. A new Data Loader starts with Preferences > Training > Resume checkpoints", {}, "0-100", "Keep resume checkpoints", "Checkpoint", false, true},
         {"resume_checkpoint_every_minutes", "int", "15", "With resume checkpoints kept, also write one inside an epoch once this many minutes have passed since the last one, at the next finished optimizer step: a crash or a power cut in a long epoch then costs minutes, not the epoch. The next checkpoint replaces it, so it takes no place among the epoch ends Keep resume checkpoints counts. 0 = only at epoch ends", {}, "0-1440", "Checkpoint every (minutes)", "Checkpoint", false, true},
         {"checkpoint_dir", "directory", "", "Checkpoint output directory: each run writes its checkpoints into <this folder>/<run>/ (best-<epoch>, resume checkpoints); empty = the project's checkpoints folder, or with no project open the Engine's own checkpoints cache", {}, "", "", "Checkpoint", false, true},
         {"initialize_from_checkpoint", "directory", "",
          "A checkpoint folder from an earlier run (for example checkpoints/train-<id>/best-0007), or the run's folder (its best). Its weights become this model's starting point (warm start): every layer starts from the trained values and keeps training on this run's data (full fine-tuning; no layers are frozen). Only the weights are loaded: the optimizer, learning-rate schedule, epochs and random seed start fresh. Layer names and shapes, and for language models the tokenizer, must match the checkpoint exactly, or the run stops with the reason and the model is left untouched. New checkpoints record this folder as initialized_from. Empty = start from random weights.",
          {}, "", "Start from", "Checkpoint", false, true},
         {"initialize_from_weights_file", "file", "",
          "A published weight file: a PyTorch state-dict (.pth, .pt) or a .safetensors file. A layer takes the "
          "entries named after its node (node conv1 takes conv1.weight), with PyTorch's layouts converted. A layer "
          "the file has no fitting weights for starts fresh, and the run says which; the run stops only when no "
          "layer matches. The file is read as data and never run. Optimizer, schedule, epochs and seed start "
          "fresh. Use this or Start from, not both. Empty = not used.",
          {}, "", "Start from weights file", "Checkpoint", false, true}},
        NodeImplementationStatus::Implemented});

    // DataSplit is a graph-level training configuration node. It has a
    // dedicated dialog and compiler support, so it must remain in the modern
    // metadata catalog used by both the Node Browser and the add-node search.
    ParameterDefinition parts_of{kSplitPartsOfParameter, "enum", kSplitPartsOfRows,
        "Rows: every class is in every part. Whole classes: a class is in one part only, so Validation and Test are about "
        "classes the model never saw (people it never heard). Each class goes to the part furthest below its share of the "
        "rows (seeded), so with few classes the parts' shares can differ from the ratios. The model's classes are the Train "
        "classes, numbered 0 to K-1. A class loss and accuracy need those, so Validation and Test have none and the equal "
        "error rate of a Pair Metrics node over every pair judges the run. For audio, images and tables with a class label",
        {kSplitPartsOfRows, kSplitPartsOfClasses}, "", "Parts are made of", "Split", false, false};
    parts_of.enum_labels = {"Rows", "Whole classes"};
    RegisterNode({NodeType::DataSplit, NodeCategory::DataPipeline, "Data Split", ICON_FA_CODE_BRANCH,
        {"split", "train", "validation", "test", "partition", "stratified", "dataset"}, 0, false,
        "Resolves train, validation, and held-out test partition policy", "", "",
        {{"Training Dataset", PinType::Dataset, true, "Required Dataset asset used as the Training source"},
         {"Validation Dataset", PinType::Dataset, false, "Optional externally supplied Validation/Dev source"},
         {"Test Dataset", PinType::Dataset, false, "Optional externally supplied held-out Test source"}},
        {{"Partitions", PinType::Dataset, true, "Resolved Train/Validation/Test partition set plus manifest identity"}},
        {{"train_ratio", "float", "0.8", "Training fraction", {}, "0-1", "Train", "Split", false, false},
         {"val_ratio", "float", "0.1", "Validation fraction", {}, "0-1", "Validation", "Split", false, false},
         {"test_ratio", "float", "0.1", "Held-out test fraction", {}, "0-1", "Test", "Split", false, false},
         parts_of,
         {"stratified", "bool", "true", "Keep each class's share in every part when labels allow it (not for text sequences: a sequence has no one class); the Data Input's rows with an empty label are a group of their own, so a Row Filter or Missing Value step after it can drop or fill them. With a regression loss (MSE, L1, Smooth L1, Huber): keep the share of each quantile bin of the target (10 bins of equal rows, one per 10 rows under 100 rows), the same for a table in memory and on disk. With a Cox Loss (time to event): keep the share of events (1) and censored rows (0) of the Event column in every part, the same for a table in memory and on disk; rows with no event value are a group of their own, so a step after the Data Input can drop or fill them. So does a graph that trains nothing whose Data Split's rows come through a time-to-event model step (a Cox Model, Gradient Boosting with that objective, or a Combine Predictions of them), by the model's Event column (the Data Input's Event column when a data step makes the model's), unless the Data Split names its own Event column (then by it) or its own Label Column other than the model's time and event columns (then by that label's classes, for a classifier after the Split). When that model step learns classes or numbers and neither the Data Split nor the Data Input names a label: by the model's target column, a number by its quantile bins. A model's column that the Data Input's rows cannot be grouped by (a data step makes it, or turns its text into numbers) leaves the split unstratified, with a warning in the log. An audio Data Input with a group column (a labels CSV's speaker, say) keeps every row of a group in one part instead, as Keep together and the use Group on the Data Input do for a table, and the split is then not by class: each group goes to the part furthest below its share, so with few groups the parts' shares can differ from the ratios (Compile warns past 5 points, and refuses fewer groups than parts)", {}, "", "", "Split", false, false},
         {"shuffle", "bool", "true", "Shuffle the rows before splitting them into training, validation and test (seeded). Off: the rows are cut in file order. Time series are always cut in time order. The Data Loader's Shuffle orders the batches and does not change the split", {}, "", "", "Split", false, false},
         {"seed", "int", "42", "Deterministic split seed", {}, "0-2147483647", "", "Split", false, false},
         {"label_column", "column", "", "Label column of the data reaching the Training Dataset input; empty uses the Data Input's label. Set it when a step before the Split makes or renames the label. A label is never picked by a column's name: a graph with a loss and no label here or on the Data Input does not compile. Class labels (a loss that reads classes) are read from the Train rows: whole numbers 0 to K-1 (K: the model's class outputs) as they are; other whole numbers (1..3, -1 / +1) numbered in number order; texts in sorted order (all-number texts as numbers: 1, 2, 10). A fraction, more different values than the K outputs, or a Validation / Test class the Train rows lack stops the run, naming the column, value and rows; with class numbers 0 to K-1 such a number is a class of the model, kept with a warning in the run log. A table loaded in memory with no step before the Split is checked when the graph compiles (every row: a fraction, more values than outputs), and an image folder's classes against the outputs; a regression loss on one label column needs one output", {}, "", "", "Split", false, false},
         {"event_column", "column", "", "Event column for a time-to-event loss (Cox Loss); empty uses the Data Input's Event column. 1 = the event happened, 0 = censored (followed up to the time in the Label column, no event yet). Set it when a step before the Split makes or renames it", {}, "", "Event column", "Split", false, false},
         {kSplitGroupColumnParameter, "column", "", "The rows of one value of this column stay in one part: all rows of a speaker, a patient or a session train, or all of them are held out, so Validation and Test are about ones the model never met. Empty uses the Data Input's column with the use Group; without one, each row is divided on its own. The column may be read by a pin as well. Each group goes to the part furthest below its share of the rows (seeded), so with few groups the parts' shares can differ from the ratios (Compile warns past 5 points), and Stratified does not apply. Refused: a row with no value in the column, fewer groups than parts, a group with rows of two classes when Parts are made of is Whole classes, and cross-validation, whose folds are drawn from the rows. For tables in memory and on disk; recordings with a labels file choose the column on the Data Input", {}, "", "Keep together", "Split", false, false}},
        NodeImplementationStatus::Implemented});
    RegisterNode({NodeType::DeployToNodeEditorNode, NodeCategory::DataSources, "Deploy to Node Editor", ICON_FA_FILE_EXPORT,
        {"deploy", "node", "editor", "handoff", "dataset"}, 0, false,
        "Mark a dataset ready for Node Editor deployment", "", "",
        {{"Data", PinType::Dataset, true, "Input dataset"}},
        {{"Dataset", PinType::Dataset, true, "Deployment-ready dataset"}},
        {{"name", "string", "", "Deployment dataset name", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode(WithPropertiesEditor({NodeType::DataConvert, NodeCategory::DataSources, "Data Convert", ICON_FA_RIGHT_LEFT,
        {"csv", "tsv", "parquet", "feather", "arrow", "ipc", "convert", "conversion", "format", "cache", "file"}, 0, false,
        "Convert datasets between supported table file formats", "", "",
        {{"Input", PinType::Dataset, false, "Optional input dataset artifact; input_path is used when disconnected"}},
        {{"Output", PinType::Dataset, true, "Converted dataset artifact"}},
        {{"input_path", "file", "", "Input data file", {}, cyxwiz::data_convert::ExtensionFilter(cyxwiz::data_convert::Direction::Input, cyxwiz::data_convert::kBuildFeatures, ";", "*.")},
         {"input_format", "enum", "auto", "Input format", cyxwiz::data_convert::PropertyChoices(cyxwiz::data_convert::Direction::Input, cyxwiz::data_convert::kBuildFeatures), ""},
         {"output_path", "file", "", "Output data file", {}, cyxwiz::data_convert::ExtensionFilter(cyxwiz::data_convert::Direction::Output, cyxwiz::data_convert::kBuildFeatures, ";", "*.")},
         {"output_format", "enum", "auto", "Output format", cyxwiz::data_convert::PropertyChoices(cyxwiz::data_convert::Direction::Output, cyxwiz::data_convert::kBuildFeatures), ""},
         {"excel_sheet", "string", "", cyxwiz::data_convert::kXlsxRestrictions, {}, "", "XLSX worksheet (blank selects first)"},
         {"excel_start_column", "string", "A", "XLSX only: first column to read (A to XFD, inclusive). Use with Skip rows to select an offset table. Earlier columns are explicitly excluded; no header detection is performed.", {}, "", "XLSX start column"},
         {"delimiter", "enum", "auto", "CSV delimiter", {"auto", ",", "\\t", ";", "|"}, ""},
         {"decimal_point", "enum", ".", "Input decimal separator", {".", ","}, ""},
         {"header", "bool", "true", "Treat the first selected CSV/TSV/XLSX row as column names", {}, ""},
         {"allow_newlines_in_values", "bool", "true", "Allow quoted multiline CSV values", {}, ""},
         {"skip_rows", "int", "0", "Rows skipped before parsing", {}, ">=0"},
         {"compression", "enum", "snappy", "Parquet compression", {"none", "snappy", "gzip", "zstd", "brotli"}, ""},
         {"row_group_size", "int", "1048576", "Parquet rows per row group", {}, ">0"},
         {"overwrite", "bool", "false", "Allow replacing an existing output file", {}, ""},
         {"create_parent_dirs", "bool", "true", "Create missing output folders", {}, ""},
         {"write_manifest", "bool", "true", "Write the conversion manifest", {}, ""},
         {"configured", "bool", "false", "Dialog configured", {}, "", "", "", false, false,
          ParameterConsumption::UiOnly},
         {"status", "string", "Not run", "Last conversion status", {}, "", "", "", false, false,
          ParameterConsumption::UiOnly},
         {"rows_written", "int", "0", "Rows written by the last conversion", {}, "", "", "", false, false,
          ParameterConsumption::UiOnly}},
        NodeImplementationStatus::Implemented}, NodePropertiesEditor::Dialog));

    // SQL step (contract 1, TOFIX101 package C): input tables under names the
    // user gives them, one read-only SELECT, one result table. Runs in a
    // restricted DuckDB connection (no file/network access). Query Editor
    // keeps scratch exploration; this is the reproducible, saved transform.
    RegisterNode(WithNamedInputs({NodeType::SQLQuery, NodeCategory::DataTransform, "SQL Query", ICON_FA_DATABASE,
        {"sql", "query", "select", "transform"}, 0, false,
        "Transform the input table with one read-only SQL SELECT", "", "",
        {{"Input", PinType::Dataset, false, "Input table. Its name in the query, and more inputs: Properties > Inputs"}},
        {{"Result", PinType::Dataset, true, "Query result"}},
        {{"query", "string", "SELECT * FROM input", "Read-only SELECT over the input table. In a graph with a Data Split a query that "
          "lists its columns must list __partition__ too (SELECT * has it): it holds each row's Train, Validation or Test "
          "mark, and without it the steps after this one learn from every row", {}, ""},
         {"input_alias", "string", "input", "The table name inside the query while the step has one input. Edit it in "
          "Properties > Inputs", {}, ""},
         {"input_aliases", "string", "",
          "The table names of two or more inputs (at most 8), separated by commas: one input pin each, in this order "
          "(e.g. orders, customers). Edit them in Properties > Inputs, or drop a link on the step's free pin on the canvas "
          "to add one. It wins over input_alias",
          {}, ""},
         {"sql_contract_version", "fixed", "1", "SQL step contract version (set by the engine)", {}, ""}},
        NodeImplementationStatus::Implemented}, kSqlNamedInputs));

    // Subgraph (TOFIX146 D5): made by grouping nodes, never from the palette.
    // A visual group only tidies the canvas; a Preparation Recipe
    // (recipe_role) runs its steps as one stage. The role is set from the
    // canvas menu or Properties, which validate it, so its parameters are
    // engine-owned rather than declared as editable fields.
    {
        NodeMetadata subgraph{NodeType::Subgraph, NodeCategory::Workflow, "Subgraph", ICON_FA_OBJECT_GROUP,
            {"workflow", "subgraph", "group", "recipe", "preparation"}, 0, false,
            "A group of nodes; as a Preparation Recipe it runs its steps as one stage",
            "A visual group only tidies the canvas and does not run. A Preparation Recipe takes one dataset, "
            "runs its steps in order and gives one prepared dataset, exactly as the steps would as separate "
            "nodes.", ""};
        subgraph.made_by = "Select two or more nodes, then right-click the canvas: Actions > Create Subgraph "
                           "(Ctrl+Shift+U).";
        // Its owner is recipe lowering, not a UI panel: a Preparation Recipe
        // runs as its steps (TOFIX147 item 7).
        const std::string owner_reason =
            "A Preparation Recipe runs: it is lowered into its steps before the pipeline runs. A visual group "
            "only tidies the canvas and does not run.";
        UpsertSupportAxis(subgraph, "Implementation Owner", "recipe_lowering", true, owner_reason);
        ApplySupportState(subgraph, "real", true, owner_reason);
        RegisterNode(std::move(subgraph));
    }

    // ===== Legacy File Format Nodes (hidden - use DataInput/DataOutput instead) =====
    // Note: Commented out to clean up Node Browser - functionality consolidated into DataInput/DataOutput
    /*
    RegisterNode({NodeType::CSVFile, NodeCategory::DataSources, "CSV Reader", ICON_FA_FILE_CSV,
        {"csv", "file", "read", "import"}, 0, false, "Read CSV file into Arrow table", "", "",
        {}, {{"Table", PinType::Dataset, true, "Arrow table"}},
        {{"file_path", "file", "", "CSV file path", {}, "*.csv"},
         {"delimiter", "enum", ",", "Separator", {",", "\t", ";"}, ""},
         {"has_header", "bool", "true", "First row is header", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ExcelFile, NodeCategory::DataSources, "Excel Reader", ICON_FA_FILE_EXCEL,
        {"excel", "xlsx", "spreadsheet"}, 0, false, "Read Excel file", "", "",
        {}, {{"Table", PinType::Dataset, true, "Arrow table"}},
        {{"file_path", "file", "", "Excel file", {}, "*.xlsx;*.xls"}},
        NodeImplementationStatus::Template, "Blocked"});

    RegisterNode({NodeType::ParquetFile, NodeCategory::DataSources, "Parquet Reader", ICON_FA_DATABASE,
        {"parquet", "columnar"}, 0, false, "Read Parquet file", "", "",
        {}, {{"Table", PinType::Dataset, true, "Arrow table"}},
        {{"file_path", "file", "", "Parquet file", {}, "*.parquet"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::JSONFile, NodeCategory::DataSources, "JSON Reader", ICON_FA_CODE,
        {"json", "javascript"}, 0, false, "Read JSON file", "", "",
        {}, {{"Table", PinType::Dataset, true, "Arrow table"}},
        {{"file_path", "file", "", "JSON file", {}, "*.json"}},
        NodeImplementationStatus::Template, "Blocked"});



    RegisterNode({NodeType::RESTAPISource, NodeCategory::DataSources, "REST API", ICON_FA_GLOBE,
        {"rest", "api", "http"}, 0, false, "Fetch from REST API", "", "",
        {}, {{"Response", PinType::Dataset, true, "API response"}},
        {{"url", "string", "", "API URL", {}, ""},
         {"method", "enum", "GET", "HTTP method", {"GET", "POST"}, ""}},
        NodeImplementationStatus::Template, "Blocked"});


    RegisterNode({NodeType::TSVFile, NodeCategory::DataSources, "TSV Reader", ICON_FA_FILE_LINES,
        {"tsv", "tab", "separated", "import", "load"}, 0, false,
        "Load TSV (tab-separated) file", "", "",
        {}, {{"Table", PinType::Dataset, false, "Table"}},
        {{"file_path", "file", "", "TSV file path", {}, "*.tsv"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TXTFile, NodeCategory::DataSources, "Text Reader", ICON_FA_FILE_LINES,
        {"txt", "text", "plain", "import", "load"}, 0, false,
        "Load plain text file", "", "",
        {}, {{"Text", PinType::Dataset, false, "Text"}},
        {{"file_path", "file", "", "Text file path", {}, "*.txt"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ImageCSVDataset, NodeCategory::DataSources, "Image+CSV Dataset", ICON_FA_IMAGES,
        {"image", "csv", "labels", "folder", "dataset"}, 0, false,
        "Load images from folder with CSV labels", "", "",
        {}, {{"Dataset", PinType::Dataset, false, "Dataset"}},
        {{"image_folder", "folder", "", "Image folder", {}, ""},
         {"labels_csv", "file", "", "Labels CSV", {}, "*.csv"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::StreamingDataset, NodeCategory::DataSources, "Streaming Dataset", ICON_FA_WATER,
        {"streaming", "large", "lazy", "dataset"}, 0, false,
        "Stream large datasets without full memory load", "", "",
        {}, {{"Dataset", PinType::Dataset, false, "Dataset"}},
        {{"path", "folder", "", "Dataset path", {}, ""},
         {"batch_size", "int", "32", "Batch size", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ARFFFile, NodeCategory::DataSources, "ARFF Reader", ICON_FA_FILE_CODE,
        {"arff", "weka", "import", "load"}, 0, false,
        "Load Weka ARFF file", "", "",
        {}, {{"Table", PinType::Dataset, false, "Table"}},
        {{"file_path", "file", "", "ARFF file path", {}, "*.arff"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::FashionMNISTDataset, NodeCategory::DataSources, "Fashion-MNIST", ICON_FA_TAG,
        {"fashion", "mnist", "clothing", "dataset", "benchmark"}, 0, false,
        "Load Fashion-MNIST dataset", "", "",
        {}, {{"Dataset", PinType::Dataset, false, "Dataset"}},
        {{"split", "dropdown", "train", "Split", {"train", "test"}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::CIFAR100Dataset, NodeCategory::DataSources, "CIFAR-100", ICON_FA_IMAGE,
        {"cifar", "100", "dataset", "classification", "benchmark"}, 0, false,
        "Load CIFAR-100 dataset (100 classes)", "", "",
        {}, {{"Dataset", PinType::Dataset, false, "Dataset"}},
        {{"split", "dropdown", "train", "Split", {"train", "test"}, ""},
         {"label_type", "dropdown", "fine", "Labels", {"fine", "coarse"}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::FeatherFile, NodeCategory::DataSources, "Feather Reader", ICON_FA_FILE_CODE,
        {"feather", "arrow", "columnar", "import"}, 0, false,
        "Load Apache Arrow Feather file", "", "",
        {}, {{"Table", PinType::Dataset, false, "Table"}},
        {{"file_path", "file", "", "Feather file", {}, "*.feather;*.fea"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ArrowIPCFile, NodeCategory::DataSources, "Arrow IPC Reader", ICON_FA_FILE_IMPORT,
        {"arrow", "ipc", "binary", "import"}, 0, false,
        "Load Arrow IPC binary file", "", "",
        {}, {{"Table", PinType::Dataset, false, "Table"}},
        {{"file_path", "file", "", "Arrow file", {}, "*.arrow;*.ipc"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::NumPyFile, NodeCategory::DataSources, "NumPy Reader", ICON_FA_CUBES,
        {"numpy", "npy", "npz", "array", "import"}, 0, false,
        "Load NumPy array file", "", "",
        {}, {{"Array", PinType::Tensor, false, "Array"}},
        {{"file_path", "file", "", "NumPy file", {}, "*.npy;*.npz"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TimeSeriesCSV, NodeCategory::DataSources, "Time Series Reader", ICON_FA_CHART_LINE,
        {"timeseries", "csv", "temporal", "sequence", "forecast"}, 0, false,
        "Load time series CSV with windowing", "", "",
        {}, {{"Dataset", PinType::Dataset, false, "Dataset"}},
        {{"file_path", "file", "", "CSV file", {}, "*.csv"},
         {"target_column", "string", "", "Target column", {}, ""},
         {"lookback", "int", "10", "Lookback window", {}, ""},
         {"horizon", "int", "1", "Forecast horizon", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TextCorpusDataset, NodeCategory::DataSources, "Text Corpus", ICON_FA_BOOK,
        {"text", "corpus", "nlp", "tokenize", "language"}, 0, false,
        "Load text corpus for NLP", "", "",
        {}, {{"Dataset", PinType::Dataset, false, "Dataset"}},
        {{"path", "file", "", "Text file/folder", {}, "*.txt;*.csv;*.json"},
         {"text_column", "string", "text", "Text column (CSV)", {}, ""},
         {"label_column", "string", "label", "Label column (CSV)", {}, ""},
         {"max_length", "int", "512", "Max sequence length", {}, ""}},
        NodeImplementationStatus::Implemented});
    */  // End of legacy file format nodes comment

}

// =============================================================================
// Data Transform Nodes (Manipulation)
// =============================================================================
void NodeMetadataRegistry::InitializeDataTransformNodes() {
    RegisterNode({NodeType::FilterRows, NodeCategory::DataTransform, "Row Filter", ICON_FA_FILTER,
        {"filter", "where", "condition"}, 0, false, "Keeps the rows a condition is true for",
        "Of a table, the rows. Between a Data Input of recordings or pictures and the Data Split, the files, by the columns of "
        "their index (length, level, speaker, width ...): the others stay on disk and are in no part, and Compile says how "
        "many there are.", "",
        {{"Table", PinType::Dataset, true, "Input"}},
        {{"Filtered", PinType::Dataset, true, "Filtered"}},
        {{"condition", "string", "", "The rows to keep: amount >= 100, or city in ('Paris', 'Rome') and age is not empty. Over "
          "recordings or pictures it is about their index, a row for each file, and the files it does not keep are in no "
          "part of the split: level_db > -35, speaker != 'theo'. \"path\" is the file's path inside the set's folder", {},
          "", "Condition", "Filter", true}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::SelectColumns, NodeCategory::DataTransform, "Column Filter", ICON_FA_TABLE_COLUMNS,
        {"select", "columns", "project"}, 0, false, "Select columns", "", "",
        {{"Table", PinType::Dataset, true, "Input"}},
        {{"Selected", PinType::Dataset, true, "Selected columns"}},
        {{"columns", "string", "", "Comma-separated columns to retain, in output order", {}, "", "Columns", "Selection", true}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::JoinTables, NodeCategory::DataTransform, "Joiner", ICON_FA_CODE_BRANCH,
        {"join", "merge", "combine"}, 0, false,
        "Join two tables by matching key columns", "", "",
        {{"Left", PinType::Dataset, true, "Left table"},
         {"Right", PinType::Dataset, true, "Right table"}},
        {{"Joined", PinType::Dataset, true, "Joined table"}},
        {{"left_on", "string", "", "Key column in the Left table", {}, "", "Left key", "Join keys", true},
         {"right_on", "string", "", "Key column in the Right table", {}, "", "Right key", "Join keys", true},
         {"join_type", "enum", "inner", "Rows retained from the two inputs", {"inner", "left", "right", "outer"}, "", "Join type", "Join behavior"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::GroupByAggregate, NodeCategory::DataTransform, "GroupBy", ICON_FA_OBJECT_GROUP,
        {"group", "aggregate", "sum", "text", "concatenate"}, 0, false, "Group rows and aggregate numbers or ordered text", "", "",
        {{"Table", PinType::Dataset, true, "Input"}},
        {{"Grouped", PinType::Dataset, true, "Aggregated"}},
        {{"group_columns", "string", "", "Comma-separated grouping columns", {}, "", "Group columns", "Grouping", true},
         {"aggregations", "string", "", "Comma-separated COUNT, SUM, AVG, MIN, MAX, MEDIAN, MODE or STRING_AGG(column) expressions; optional AS alias. A SUM of whole numbers is a whole number.", {}, "", "Aggregations", "Grouping", true},
         {"text_order_by", "string", "", "Required for STRING_AGG: comma-separated numeric/text columns, ascending, nulls last. Equal keys use text as tie-break. Null text is skipped; all-null groups return null.", {}, "", "Text order columns", "Text aggregation"},
         {"text_separator", "string", " ", "Literal separator for STRING_AGG; default is one space. Empty joins without a separator.", {}, "", "Text separator", "Text aggregation"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::SortRows, NodeCategory::DataTransform, "Sorter", ICON_FA_ARROW_DOWN_LONG,
        {"sort", "order"}, 0, false, "Sort rows", "", "",
        {{"Table", PinType::Dataset, true, "Input"}},
        {{"Sorted", PinType::Dataset, true, "Sorted"}},
        {{"columns", "string", "", "Comma-separated columns used as sort keys", {}, "", "Sort columns", "Sorting", true},
         {"order", "enum", "asc", "Sort order", {"asc", "desc"}, ""},
         {"ascending", "bool", "true", "Compatibility ascending flag", {}, "", "", "", false, true}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::FillMissingValues, NodeCategory::DataTransform, "Missing Value", ICON_FA_ERASER,
        {"missing", "null", "fill"}, 0, false, "Handle missing values", "", "",
        {{"Table", PinType::Dataset, true, "Input"}},
        {{"Filled", PinType::Dataset, true, "Filled"},
         {"State", PinType::State, false, "The fitted values (fill value of each column)"}},
        {{"strategy", "enum", "mean", "Statistic or value used to replace nulls", {"mean", "median", "mode", "constant"}, "", "Strategy", "Transformation"},
         {"value", "string", "0", "Value used when Strategy is constant", {}, "", "Constant value", "Transformation"},
         {"columns", "string", "", "Comma-separated feature columns (a name with a comma in double quotes); empty selects all except Label column", {}, "", "Feature columns", "Columns"},
         {"label_col", "string", "", "Label/target column excluded from fitting", {}, "", "Label column", "Columns"},
         {"operation_mode", "enum", "fit_transform", "Fit + Transform fits on these rows and hands the fitted values on its State output. Transform Only applies values fitted elsewhere (a linked State, or a state file) and never fits", {"fit_transform", "transform_only"}, "", "Mode", ""},
         {"state_path", "file", "", "Transform Only without a linked State: fitted values saved by another project or an earlier run (.cyxstate.json)", {}, "*.cyxstate.json", "State file", "Fitted state"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::RemoveDuplicateRows, NodeCategory::DataTransform, "Duplicate Remover", ICON_FA_COPY,
        {"duplicate", "unique"}, 0, false, "Remove duplicates", "", "",
        {{"Table", PinType::Dataset, true, "Input"}},
        {{"Unique", PinType::Dataset, true, "Unique rows"}},
        {{"columns", "string", "", "Comma-separated comparison columns; empty compares every column", {}, "", "Comparison columns", "Duplicates"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::RenameColumns, NodeCategory::DataTransform, "Rename Columns", ICON_FA_TABLE_COLUMNS,
        {"rename", "columns", "mapping"}, 0, false, "Rename one or more columns", "", "",
        {{"Table", PinType::Dataset, true, "Input"}},
        {{"Renamed", PinType::Dataset, true, "Table with updated column names"}},
        {{"mapping", "string", "", "Comma-separated old_name:new_name pairs", {}, "", "Rename mapping", "Columns", true}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::BinningNode, NodeCategory::DataTransform, "Binning", ICON_FA_CHART_COLUMN,
        {"bin", "binning", "bucket", "discretize"}, 0, false, "Bin one numeric column", "", "",
        {{"Table", PinType::Dataset, true, "Input"}},
        {{"Binned", PinType::Dataset, true, "Dataset with bin column"}},
        {{"columns", "string", "", "Numeric column", {}, ""},
         {"method", "enum", "equal_width", "Method", {"equal_width", "equal_freq", "equal_frequency"}, ""},
         {"n_bins", "int", "10", "Number of bins", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::PolynomialFeaturesNode, NodeCategory::DataTransform, "Polynomial Features", ICON_FA_CHART_LINE,
        {"polynomial", "features", "power", "squared", "cubed"}, 0, false, "Generate polynomial features for one numeric column", "", "",
        {{"Table", PinType::Dataset, true, "Input"}},
        {{"Features", PinType::Dataset, true, "Dataset with polynomial feature columns"}},
        {{"columns", "string", "", "Numeric column", {}, ""},
         {"degree", "int", "2", "Maximum polynomial degree", {}, ""}},
        NodeImplementationStatus::Implemented});

    {
        // Statistics (TOFIX178 1.4): one pair for every value, or one per image
        // channel; from the training rows (TOFIX253 Part B): measured at the
        // start of every run on the Train part, the default for new nodes (a
        // node saved without the choice keeps its typed mean and std); audio
        // features (TOFIX251 251.7) per bin or per clip. A new node on a graph
        // that reads audio starts at per_bin (new_node_graph_defaults.h); on a
        // table, Per starts at each column (TOFIX270 gap 20).
        ParameterDefinition statistics{"statistics", "enum", "training",
                                       "training: measured at the start of every run on the training part of the "
                                       "split only, then used unchanged for validation, test and the trained model "
                                       "(tables and images, one value, each image channel or each table column, "
                                       "see Per; not for audio, sparse features or sequence batches: "
                                       "Compile refuses them; batches that cannot be read back row by row stop the "
                                       "run before the first epoch); "
                                       "same: one mean and std typed here for every value (tables, audio, images); "
                                       "per_bin: audio features, one mean and std per feature row (mel bin, frequency "
                                       "bin or coefficient), fitted on the Train clips' real frames when training "
                                       "starts (each clip as Validation reads it: with Random (Train), its middle "
                                       "window) and kept with the model and its checkpoints, not for the raw "
                                       "waveform (no feature node: no bins); per_clip: audio, "
                                       "each clip by the mean and std of its own real frames (with a feature node's "
                                       "deltas, the values, the deltas and the delta-deltas each by their own), or "
                                       "of its own samples on the raw waveform, nothing kept; "
                                       "per_channel: one typed pair per image channel; imagenet: torchvision's "
                                       "ImageNet values. A new node starts at training, or at per_bin when it reads "
                                       "audio: added after audio or a feature node, or added to a graph whose "
                                       "training Data Input is audio",
                                       {"same", "per_bin", "per_clip", "per_channel", "imagenet", "training"}, "",
                                       "Statistics"};
        statistics.enum_labels = {"Same for every channel", "Per bin, fitted on Train", "Per clip", "Per channel",
                                  "ImageNet", "From the training rows"};
        statistics.absent_value = "same";
        ParameterDefinition per{"per", "enum", "one",
                                "From the training rows: one: one mean and std over every value; channel: one pair "
                                "for each image channel (images only); column: one pair for each feature column of a "
                                "table, so columns in different units (0/1 flags beside counts in the thousands) are "
                                "each centred at 0 with spread 1 instead of the widest columns setting one scale for "
                                "all; a constant column (std 0) is divided by 1 and becomes 0, as scikit-learn's "
                                "StandardScaler does. Every choice is kept with the trained model and its "
                                "checkpoints, so Run Test, a warm start and a resume use the same values; column "
                                "refuses a table whose columns are renamed or reordered since. A new Normalize on a "
                                "graph whose training Data Input is a table starts at column, except on a table whose "
                                "feature columns share one range (at least 16, every one whole numbers 0 to 255 or "
                                "every one within 0..1, such as an image kept as a table), which stays at one: there "
                                "a column that is almost always the same would get a tiny std and a rare value a very "
                                "large result. Feature columns are the number columns less the label (with label "
                                "(none) every number column counts), a time-to-event loss's event column and the "
                                "columns whose role is id, group, weight or ignore, so one other column (an id "
                                "without a role) makes the table mixed: give it a role. This is known only for a "
                                "loaded table (in memory; on disk, once the canvas's background compile has read up "
                                "to 16 slices of rows spread over the file and the file's statistics, or Data "
                                "Studio's Profile has profiled it: a new Normalize never reads a file itself), or "
                                "the table the steps before the Data Split made in their "
                                "last run while no step or Data Input changed since, whose chosen label is in it (a "
                                "sample of at most 1,000,000 values, or Data Studio's Profile of that table when it "
                                "has one that settles it). With one on a table whose columns' "
                                "stds "
                                "differ more than 100 times, and with column on columns that share one range, a "
                                "note says so at the run start and, for a loaded table, in Compile. Compile "
                                "refuses column on images, audio, text and time series, and channel on data that is "
                                "not images",
                                {"one", "channel", "column"}, "", "Per"};
        per.enum_labels = {"One value", "Each channel", "Each column"};
        RegisterNode({NodeType::Normalize, NodeCategory::Preprocessing, "Normalize", ICON_FA_SCALE_BALANCED,
            {"normalize", "scale", "mean", "standard deviation", "per channel", "imagenet", "training rows", "per bin",
             "per clip", "audio", "per column", "standardize", "standard scaler"}, 0, false,
            "Centre and scale the inputs by a mean and standard deviation",
            "Each value becomes (x - mean) / std. Statistics: from the training rows (tables and images: measured "
            "at the start of every run on the training part of the split only, one value, one per image channel, or "
            "one per table column, which a new Normalize on a table starts at; kept with the trained model), same "
            "for every channel (one mean and std typed here: tables, audio, "
            "images), per bin (audio features: one mean and std per mel bin, frequency bin or coefficient, fitted "
            "on the Train clips' real frames when training starts, each clip as Validation reads it (with Random "
            "(Train), its middle window), and kept with the model and its checkpoints, so Run Test, a warm start "
            "and a resume use the same), per clip (audio features: each clip by the mean and std of its own real "
            "frames, nothing kept), per channel (one typed pair for each image channel, often measured in Data "
            "Studio), or ImageNet (0.485, 0.456, 0.406 / 0.229, 0.224, 0.225, for models pretrained on ImageNet). "
            "On audio features the padding after each clip's own frames is 0 afterwards and carried by the clip "
            "lengths; nothing else scales audio features, so without Normalize the model reads them as the feature "
            "node gives them. Same values in training, validation and test.",
            "Resize -> image steps -> Normalize -> Conv2D. From the training rows needs nothing typed; Data Studio "
            "> Explore > Profile > Channel statistics > Use in Normalize types the training images' values. On a "
            "table, Per: Each column scales each feature column by its own mean and std.",
            {{"Input", PinType::Tensor, true, "Batched feature tensor to normalize"}},
            {{"Output", PinType::Tensor, true, "Tensor centered by mean and scaled by standard deviation"}},
            {statistics,
             per,
             {"mean", "float", "0.0", "Mean subtracted from each feature", {}, "", "Mean"},
             {"std", "float", "1.0",
              "Standard deviation each value is divided by, above 0; Compile refuses 0 or below", {}, ">0", "Std"},
             {"channel_mean", "channels", "", "Per channel: the mean of each image channel", {}, "", "Channel means"},
             {"channel_std", "channels", "", "Per channel: the std of each image channel, each above 0", {}, ">0", "Channel stds"},
             {"statistics_source", "string", "",
              "Per channel: where the values came from (Data Studio's Use in Normalize writes it)", {}, "",
              "Statistics source"}},
            NodeImplementationStatus::Implemented});
    }

    RegisterNode({NodeType::OneHotEncode, NodeCategory::Preprocessing, "One-Hot Encode", ICON_FA_TH,
        {"onehot", "encode", "categorical", "labels"}, 0, false,
        "States the class count of the labels. Cross Entropy, NLL and Focal still train on the class numbers (as PyTorch takes them), so a weighted Cross Entropy divides by the weight sum; other class losses (Dice, Tversky, Jaccard, plugin losses on classes) and mixup / cutmix train on one-hot rows of this width", "", "",
        {{"Labels", PinType::Labels, true, "Integer class indices in [0, num_classes)"}},
        {{"OneHot", PinType::Tensor, true, "One-hot tensor with shape [batch, num_classes]"}},
        {{"num_classes", "int", "10", "Total number of target classes: the model's class outputs", {}, "1-100000"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Resize, NodeCategory::Preprocessing, "Resize", ICON_FA_EXPAND,
        {"image", "resize", "width", "height", "aspect"}, 0, false,
        "The size every image is decoded to for training",
        "Every image is decoded once at this width and height when training starts (mode: exact "
        "stretches, fit pads, fill crops, center cuts out the middle unscaled) and kept in the "
        "project's cache/images; the compiler takes the model's input shape [H, W, C] from it, so "
        "the convolution layers after it know their sizes. Required for an image Data Input, and behind "
        "each Picture pin of a Data Loader, where it and the picture steps after it change that pin alone.",
        "Data Input (images) -> Resize -> Conv2D -> ... -> Flatten -> Dense",
        {{"Input", PinType::Tensor, true, "Images from the Data Loader, or a Picture pin of it"}},
        {{"Output", PinType::Tensor, true, "Images resized to [height, width, channels]"}},
        {{"width", "int", "224", "Positive output width in pixels", {}, ">0", "Width", "Output shape", true},
         {"height", "int", "224", "Positive output height in pixels", {}, ">0", "Height", "Output shape", true},
         {"mode", "enum", "exact", "Aspect-ratio and crop policy", {"exact", "fit", "fill", "center"}, "", "Mode", "Resize policy"}},
        NodeImplementationStatus::Implemented});

    // Image transforms (TOFIX140): torchvision.transforms semantics, run by the
    // image batcher on the whole batch on the ArrayFire device, between Resize
    // and Normalize. Random nodes change training batches only.
    RegisterNode({NodeType::CenterCrop, NodeCategory::Preprocessing, "Center Crop", ICON_FA_EXPAND,
        {"image", "crop", "center"}, 0, false,
        "Crop the middle height x width of every image",
        "Keeps the centre of each image (torchvision CenterCrop), in training, validation and test. "
        "The model's input shape becomes [height, width, C]. The crop must fit the image.",
        "Resize 256 -> Center Crop 224 -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images [height, width, C]"}},
        {{"width", "int", "224", "Crop width in pixels, at most the image width", {}, ">0", "Width", "Output shape", true},
         {"height", "int", "224", "Crop height in pixels, at most the image height", {}, ">0", "Height", "Output shape", true}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::RandomCrop, NodeCategory::Preprocessing, "Random Crop", ICON_FA_SHUFFLE,
        {"image", "crop", "augmentation", "random"}, 0, false,
        "Crop height x width at a random place in every training image",
        "Each training image is cropped at its own random position (torchvision RandomCrop); "
        "padding first adds a zero border on every side, so the crop may cover some of it. "
        "Validation and test take the centre crop of the same size, so the model's input shape "
        "is [height, width, C] in every phase.",
        "Resize 72 -> Random Crop 64 -> Horizontal Flip -> Normalize",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images [height, width, C]"}},
        {{"width", "int", "224", "Crop width in pixels, at most the padded image width", {}, ">0", "Width", "Output shape", true},
         {"height", "int", "224", "Crop height in pixels, at most the padded image height", {}, ">0", "Height", "Output shape", true},
         {"padding", "int", "0", "Zero border added on every side before cropping (CIFAR recipe: 4)", {}, ">=0", "Padding"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::HorizontalFlip, NodeCategory::Preprocessing, "Horizontal Flip", ICON_FA_ARROWS_LEFT_RIGHT,
        {"image", "flip", "mirror", "augmentation"}, 0, false,
        "Mirror training images left to right at random",
        "Each training image is flipped left to right with the given probability (torchvision "
        "RandomHorizontalFlip). Validation and test images pass through unchanged.",
        "Resize -> Horizontal Flip -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images, same shape"}},
        {{"probability", "float", "0.5", "Chance that a training image is flipped", {}, "0-1", "Probability"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::VerticalFlip, NodeCategory::Preprocessing, "Vertical Flip", ICON_FA_ROTATE,
        {"image", "flip", "augmentation"}, 0, false,
        "Flip training images top to bottom at random",
        "Each training image is flipped top to bottom with the given probability (torchvision "
        "RandomVerticalFlip). Validation and test images pass through unchanged. Suits images "
        "with no natural up (satellite, microscopy), not photos.",
        "Resize -> Vertical Flip -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images, same shape"}},
        {{"probability", "float", "0.5", "Chance that a training image is flipped", {}, "0-1", "Probability"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ImageRotate, NodeCategory::Preprocessing, "Image Rotate", ICON_FA_ROTATE_RIGHT,
        {"image", "rotate", "rotation", "augmentation"}, 0, false,
        "Rotate training images by a random angle",
        "With the given probability, each training image is rotated about its centre by an angle "
        "drawn from [-max_angle, max_angle] degrees (torchvision RandomRotation): same size, "
        "corners outside the image become 0. Validation and test images pass through unchanged.",
        "Resize -> Image Rotate -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images, same shape"}},
        {{"max_angle", "float", "15.0", "Largest rotation in degrees, either way", {}, "0-180", "Max angle"},
         {"probability", "float", "0.5", "Chance that a training image is rotated", {}, "0-1", "Probability"},
         {"interpolation", "enum", "nearest", "Pixel sampling", {"nearest", "bilinear"}, "", "Interpolation"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ColorJitter, NodeCategory::Preprocessing, "Color Jitter", ICON_FA_PALETTE,
        {"image", "color", "brightness", "contrast", "saturation", "hue", "augmentation"}, 0, false,
        "Vary brightness, contrast, saturation and hue of training images",
        "Each training image gets its own factors, applied in a random order (torchvision "
        "ColorJitter): brightness, contrast and saturation factors from [max(0, 1 - v), 1 + v], "
        "a hue shift from [-hue, hue]. 0 turns an adjustment off. Saturation and hue leave "
        "one-channel images unchanged. Validation and test images pass through unchanged.",
        "Resize -> Color Jitter -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images, same shape"}},
        {{"brightness", "float", "0.2", "Brightness spread, 0 or more", {}, ">=0", "Brightness"},
         {"contrast", "float", "0.2", "Contrast spread, 0 or more", {}, ">=0", "Contrast"},
         {"saturation", "float", "0.2", "Saturation spread, 0 or more", {}, ">=0", "Saturation"},
         {"hue", "float", "0.1", "Hue shift, 0 to 0.5", {}, "0-0.5", "Hue"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::RandomResizedCrop, NodeCategory::Preprocessing, "Random Resized Crop", ICON_FA_EXPAND,
        {"image", "crop", "resize", "scale", "zoom", "augmentation", "random"}, 0, false,
        "Crop a random box of every training image and resize it to width x height",
        "Each training image takes a box covering scale_min to scale_max of its area with an aspect "
        "ratio (width / height) from ratio_min to ratio_max, resized to width x height (torchvision "
        "RandomResizedCrop: ten tries, then the centred box of the nearest allowed ratio; bilinear "
        "resizing is antialiased). Validation and test take that centred box. 0 keeps the size of the "
        "image coming in, so adding the node does not change the model's input.",
        "Resize 72 -> Random Resized Crop -> Horizontal Flip -> Normalize",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images [height, width, C]"}},
        {{"width", "int", "0", "Output width in pixels; 0 keeps the incoming width", {}, ">=0", "Width", "Output shape", true},
         {"height", "int", "0", "Output height in pixels; 0 keeps the incoming height", {}, ">=0", "Height", "Output shape", true},
         {"scale_min", "float", "0.08", "Smallest box, as a fraction of the image area", {}, "0-1", "Area min"},
         {"scale_max", "float", "1.0", "Largest box, as a fraction of the image area", {}, "0-1", "Area max"},
         {"ratio_min", "float", "0.75", "Smallest aspect ratio (width / height)", {}, ">0", "Aspect min"},
         {"ratio_max", "float", "1.3333", "Largest aspect ratio (width / height)", {}, ">0", "Aspect max"},
         {"interpolation", "enum", "bilinear", "Pixel sampling", {"bilinear", "nearest"}, "", "Interpolation"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::RandomAffine, NodeCategory::Preprocessing, "Random Affine", ICON_FA_OBJECT_UNGROUP,
        {"image", "affine", "rotate", "translate", "shift", "scale", "shear", "augmentation", "random"}, 0, false,
        "Rotate, shift, scale and shear training images at random",
        "Each training image is rotated by an angle from [-degrees, degrees], shifted by up to "
        "translate_x of its width and translate_y of its height (whole pixels), scaled by a factor "
        "from scale_min to scale_max and sheared by shear_x / shear_y degrees, about its centre "
        "(torchvision RandomAffine); pixels from outside the image take fill. Validation and test "
        "images pass through unchanged.",
        "Resize -> Random Affine -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images, same shape"}},
        {{"degrees", "float", "10", "Largest rotation in degrees, either way", {}, "0-180", "Degrees"},
         {"translate_x", "float", "0.1", "Largest shift, as a fraction of the width", {}, "0-1", "Shift x"},
         {"translate_y", "float", "0.1", "Largest shift, as a fraction of the height", {}, "0-1", "Shift y"},
         {"scale_min", "float", "0.9", "Smallest scale factor", {}, ">0", "Scale min"},
         {"scale_max", "float", "1.1", "Largest scale factor", {}, ">0", "Scale max"},
         {"shear_x_min", "float", "0", "Smallest shear along x, degrees", {}, "", "Shear x min"},
         {"shear_x_max", "float", "0", "Largest shear along x, degrees", {}, "", "Shear x max"},
         {"shear_y_min", "float", "0", "Smallest shear along y, degrees", {}, "", "Shear y min"},
         {"shear_y_max", "float", "0", "Largest shear along y, degrees", {}, "", "Shear y max"},
         {"interpolation", "enum", "nearest", "Pixel sampling", {"nearest", "bilinear"}, "", "Interpolation"},
         {"fill", "float", "0", "Value of the pixels from outside the image (0 = black)", {}, "0-1", "Fill"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::RandomPerspective, NodeCategory::Preprocessing, "Random Perspective", ICON_FA_DRAW_POLYGON,
        {"image", "perspective", "warp", "tilt", "augmentation", "random"}, 0, false,
        "Tilt training images as if seen from another angle, at random",
        "With the given probability, each corner of a training image moves inwards by up to "
        "distortion of half the side and the image follows (torchvision RandomPerspective); "
        "pixels from outside the image take fill. Validation and test images pass through unchanged.",
        "Resize -> Random Perspective -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images, same shape"}},
        {{"distortion", "float", "0.5", "How far the corners may move, 0 to 1", {}, "0-1", "Distortion"},
         {"probability", "float", "0.5", "Chance that a training image is tilted", {}, "0-1", "Probability"},
         {"interpolation", "enum", "bilinear", "Pixel sampling", {"bilinear", "nearest"}, "", "Interpolation"},
         {"fill", "float", "0", "Value of the pixels from outside the image (0 = black)", {}, "0-1", "Fill"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::RandomGrayscale, NodeCategory::Preprocessing, "Random Grayscale", ICON_FA_IMAGE,
        {"image", "grayscale", "gray", "color", "augmentation", "random"}, 0, false,
        "Turn some training images gray, keeping their channels",
        "With the given probability a training image becomes its luminance (0.2989 R + 0.587 G + "
        "0.114 B) in every channel, so the shape stays the same (torchvision RandomGrayscale). "
        "One-channel images are unchanged. Validation and test images pass through unchanged.",
        "Resize -> Random Grayscale -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images, same shape"}},
        {{"probability", "float", "0.1", "Chance that a training image turns gray", {}, "0-1", "Probability"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::GaussianNoise, NodeCategory::Preprocessing, "Gaussian Noise", ICON_FA_DICE,
        {"image", "noise", "gaussian", "augmentation", "random"}, 0, false,
        "Add random noise to every pixel of training images",
        "Every pixel of a training image gets noise drawn from N(mean, sigma), on the device; with "
        "clip the result stays in [0, 1] (torchvision v2 GaussianNoise). Pixels are in [0, 1] here, "
        "before Normalize. Validation and test images pass through unchanged.",
        "Resize -> Gaussian Noise -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images, same shape"}},
        {{"mean", "float", "0", "Mean of the noise", {}, "", "Mean"},
         {"sigma", "float", "0.1", "Standard deviation of the noise, 0 or more", {}, ">=0", "Sigma"},
         {"clip", "bool", "true", "Keep the result in [0, 1]", {}, "", "Clip"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ImageGaussianBlur, NodeCategory::Preprocessing, "Image Gaussian Blur", ICON_FA_BRUSH,
        {"image", "blur", "gaussian", "smooth"}, 0, false,
        "Smooth every image with a Gaussian kernel",
        "Blurs each image with a kernel_size x kernel_size Gaussian of the given sigma, edges "
        "reflected (torchvision gaussian_blur), in training, validation and test.",
        "Resize -> Image Gaussian Blur -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images, same shape"}},
        {{"kernel_size", "int", "5", "Odd kernel width; kernel_size / 2 must be below both image sides", {}, ">0", "Kernel size"},
         {"sigma", "float", "1.0", "Gaussian standard deviation in pixels", {}, ">0", "Sigma"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Grayscale, NodeCategory::Preprocessing, "Grayscale", ICON_FA_IMAGE,
        {"image", "grayscale", "gray", "luminance"}, 0, false,
        "Turn every image into one luminance channel",
        "Each pixel becomes 0.2989 R + 0.587 G + 0.114 B (torchvision Grayscale), in training, "
        "validation and test. The model's input shape becomes [H, W, 1].",
        "Resize -> Grayscale -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images [H, W, 1]"}},
        {},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::MorphologyTransform, NodeCategory::Preprocessing, "Morphology Transform", ICON_FA_BRUSH,
        {"image", "morphology", "erode", "dilate", "open", "close", "tophat"}, 0, false,
        "Erode, dilate, open or close every image with a square kernel",
        "Grey-level morphology with a flat kernel_size x kernel_size square, pixels outside the "
        "image ignored (kornia.morphology, OpenCV's default border), in training, validation and "
        "test. erode = local minimum, dilate = local maximum, open = dilate(erode), close = "
        "erode(dilate), gradient = dilate - erode, tophat = image - open, blackhat = close - image.",
        "Resize -> Morphology Transform (open) -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images, same shape"}},
        {{"operation", "enum", "open", "Morphological operation",
          {"erode", "dilate", "open", "close", "gradient", "tophat", "blackhat"}, "", "Operation"},
         {"kernel_size", "int", "3", "Odd width of the square kernel", {}, ">0", "Kernel size"}},
        NodeImplementationStatus::Implemented});

    // ===== OpenCV image steps (TOFIX178 1.3f): done once with the images =====
    RegisterNode({NodeType::ImageContrast, NodeCategory::Preprocessing, "Image Contrast (CLAHE)", ICON_FA_IMAGE,
        {"image", "contrast", "clahe", "histogram", "equalize", "opencv", "once"}, 0, false,
        "Even out contrast in every image, tile by tile",
        "Contrast Limited Adaptive Histogram Equalization (OpenCV createCLAHE) on each tile of the image; "
        "colour images change only their lightness (Lab L), so colours stay, unless colour is each_channel. "
        "Clip limit caps how far contrast is raised. " "Done once when the images are prepared: OpenCV on the CPU workers, in canvas order with the other steps done once; every epoch reads the result. Same result in training, validation and test.",
        "Resize -> Image Contrast (CLAHE) -> Normalize -> Conv2D. Put it before the first random step "
        "(flips, crops, Rotate, Color Jitter).",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images, same shape"}},
        {{"clip_limit", "float", "2.0", "How far contrast may be raised; 1 is almost none", {}, ">0", "Clip limit"},
         {"tile_grid", "int", "8", "Tiles per side; each tile gets its own histogram", {}, ">0", "Tile grid (tiles per side)"},
         {"colour", "enum", "lightness", "lightness: Lab L only, colours stay; each_channel: R, G and B alone",
          {"lightness", "each_channel"}, "", "Colour images"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ImageDenoise, NodeCategory::Preprocessing, "Image Denoise", ICON_FA_WAND_MAGIC_SPARKLES,
        {"image", "denoise", "noise", "grain", "nlmeans", "opencv", "once"}, 0, false,
        "Remove grain from every image while keeping edges",
        "Non-local means (OpenCV fastNlMeansDenoisingColored; fastNlMeansDenoising for grey images). "
        "Slow: about 45 ms an image at 64 x 64, so it is worth doing once. " "Done once when the images are prepared: OpenCV on the CPU workers, in canvas order with the other steps done once; every epoch reads the result. Same result in training, validation and test.",
        "Resize -> Image Denoise -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images, same shape"}},
        {{"strength", "float", "10", "Filter strength for lightness; higher removes more noise and detail", {}, ">0", "Strength"},
         {"colour_strength", "float", "10", "Filter strength for colour", {}, ">=0", "Colour strength"},
         {"patch_size", "int", "7", "Odd patch width compared between pixels", {}, ">0", "Patch size"},
         {"search_size", "int", "21", "Odd width of the window searched for similar patches", {}, ">0", "Search size"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ImageSharpen, NodeCategory::Preprocessing, "Image Sharpen", ICON_FA_WAND_MAGIC_SPARKLES,
        {"image", "sharpen", "unsharp", "detail", "opencv", "once"}, 0, false,
        "Sharpen every image with an unsharp mask",
        "Adds back the detail a Gaussian blur of the given radius removes: image + amount x (image - blur). "
        "With a threshold, only pixels whose detail is above it change. " "Done once when the images are prepared: OpenCV on the CPU workers, in canvas order with the other steps done once; every epoch reads the result. Same result in training, validation and test.",
        "Resize -> Image Sharpen -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images, same shape"}},
        {{"amount", "float", "1.0", "How much detail is added back", {}, ">=0", "Amount"},
         {"radius", "float", "1.0", "Sigma of the blur, in pixels", {}, ">0", "Radius"},
         {"threshold", "float", "0", "Detail below this (0 to 1) is left alone", {}, "0-1", "Threshold"}},
        NodeImplementationStatus::Implemented});

    {
        ParameterDefinition method{"method", "enum", "canny", "Edge detector, or your own kernel",
                                   {"canny", "sobel", "laplacian", "scharr", "log", "dog", "custom"}, "", "Method"};
        method.enum_labels = {"Canny", "Sobel", "Laplacian", "Scharr", "LoG", "DoG", "Custom kernel"};
        ParameterDefinition custom_use{"custom_use", "enum", "pair",
                                       "Custom: as x with the same kernel transposed for y, joined by Direction (as "
                                       "Sobel), or on its own (as Laplacian: the size of its answer). Start from "
                                       "Laplacian or Roberts sets On its own: each is its own transpose",
                                       {"pair", "single"}, "", "Use the kernel"};
        custom_use.enum_labels = {"As x, transposed for y", "On its own"};
        RegisterNode({NodeType::ImageEdges, NodeCategory::Preprocessing, "Image Edges", ICON_FA_DRAW_POLYGON,
            {"image", "edges", "canny", "sobel", "laplacian", "scharr", "log", "dog", "gradient", "kernel", "custom",
             "opencv", "once"}, 0,
            false,
            "Turn every image into an edge map",
            "Canny gives white edges on black; Sobel, Laplacian and Scharr give the edge strength. Sobel and Scharr "
            "can give one direction (x: left-right changes, y: top-bottom) or the gradient's angle. LoG smooths "
            "with sigma before the Laplacian; DoG is the difference of two blurs (sigma, sigma 2). Custom kernel runs "
            "the grid you type: as x with its transpose as y (like Sobel), or on its own (like Laplacian). Colour "
            "images are made grey first, so the output has one channel and the model's input becomes [H, W, 1]. " "Done once when the images are prepared: OpenCV on the CPU workers, in canvas order with the other steps done once; every epoch reads the result. Same result in training, validation and test.",
            "Resize -> Image Edges -> Normalize -> Conv2D",
            {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
            {{"Output", PinType::Tensor, true, "Edge maps [H, W, 1]; with Keep image, the image and the map [H, W, C + 1]"}},
            {method,
             {"custom_kernel", "kernel", "-1 0 1; -2 0 2; -1 0 1",
              "Custom: the kernel's numbers, its centre on the pixel; up to 31 each way. Edge kernels sum to 0",
              {}, "", "Kernel"},
             custom_use,
             {"direction", "enum", "magnitude",
              "Sobel, Scharr and a custom kernel used as x and y: both directions' size, one direction, or the angle",
              {"magnitude", "x", "y", "angle"}, "", "Direction"},
             {"threshold1", "float", "50", "Canny: weak edge threshold (0 to 255 scale)", {}, ">=0", "Low threshold"},
             {"threshold2", "float", "150", "Canny: strong edge threshold, at least the low one", {}, ">=0", "High threshold"},
             {"kernel_size", "int", "3", "Sobel: 1, 3, 5 or 7; Laplacian and LoG: odd up to 31", {}, ">0", "Kernel size"},
             {"sigma", "float", "1.0", "LoG: the smoothing before the Laplacian; DoG: the finer blur, in pixels", {}, ">0", "Sigma"},
             {"sigma2", "float", "1.6", "DoG: the coarser blur, greater than sigma", {}, ">0", "Sigma 2"},
             {"keep_image", "bool", "false",
              "Keep the image and add the edge map as one more channel (RGB + edges: 4 channels)", {}, "", "Keep image"}},
            NodeImplementationStatus::Implemented});
    }

    RegisterNode({NodeType::ImageSmooth, NodeCategory::Preprocessing, "Image Smooth", ICON_FA_BRUSH,
        {"image", "smooth", "blur", "box", "median", "bilateral", "opencv", "once"}, 0, false,
        "Smooth every image: box, median or bilateral",
        "Box averages the window; median takes its middle value (removes specks, keeps edges); bilateral "
        "averages only similar colours (keeps edges). For a Gaussian blur use Image Gaussian Blur, which runs on "
        "the GPU. " "Done once when the images are prepared: OpenCV on the CPU workers, in canvas order with the other steps done once; every epoch reads the result. Same result in training, validation and test.",
        "Resize -> Image Smooth (median) -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images, same shape"}},
        {{"method", "enum", "median", "Smoothing", {"box", "median", "bilateral"}, "", "Method"},
         {"kernel_size", "int", "5", "Odd window width; bilateral: the neighbourhood's diameter", {}, ">0", "Kernel size"},
         {"sigma_color", "float", "75", "Bilateral: how different colours may be and still mix (0 to 255 scale)", {}, ">0", "Colour sigma"},
         {"sigma_space", "float", "75", "Bilateral: how far pixels may be and still mix", {}, ">0", "Space sigma"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ImageWarp, NodeCategory::Preprocessing, "Image Warp", ICON_FA_EXPAND,
        {"image", "warp", "perspective", "affine", "polar", "log-polar", "opencv", "once"}, 0, false,
        "Warp every image the same way: corners, points or polar",
        "four_corners maps four source points onto four target points (warpPerspective); three_points maps "
        "three (warpAffine); log_polar and linear_polar unroll the image around a centre (warpPolar), so a "
        "rotation becomes a shift. Points are x, y fractions of the image, top-left first, clockwise. " "Done once when the images are prepared: OpenCV on the CPU workers, in canvas order with the other steps done once; every epoch reads the result. Same result in training, validation and test.",
        "Resize -> Image Warp (four corners) -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images; width and height when typed"}},
        {{"method", "enum", "four_corners", "Warp", {"four_corners", "three_points", "log_polar", "linear_polar"}, "", "Method"},
         {"source_points", "string", "0,0, 1,0, 1,1, 0,1", "x, y of each point in the input (fractions 0 to 1)", {}, "", "Source points"},
         {"target_points", "string", "0,0, 1,0, 1,1, 0,1", "Where each source point goes (fractions 0 to 1)", {}, "", "Target points"},
         {"interpolation", "enum", "linear", "Corners and points: how pixels between are read",
          {"nearest", "linear", "cubic", "lanczos"}, "", "Interpolation"},
         {"center_x", "float", "0.5", "Polar: centre x (fraction)", {}, "0-1", "Centre x"},
         {"center_y", "float", "0.5", "Polar: centre y (fraction)", {}, "0-1", "Centre y"},
         {"max_radius", "float", "0.5", "Polar: radius as a fraction of the shorter side", {}, ">0", "Radius"},
         {"inverse", "bool", "false", "Polar: from polar back to the image", {}, "", "Inverse"},
         {"width", "int", "0", "Corners and points: output width, 0 = the input's", {}, ">=0", "Output width"},
         {"height", "int", "0", "Corners and points: output height, 0 = the input's", {}, ">=0", "Output height"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ImagePyramid, NodeCategory::Preprocessing, "Image Pyramid", ICON_FA_LAYER_GROUP,
        {"image", "pyramid", "pyrdown", "pyrup", "laplacian", "downsample", "opencv", "once"}, 0, false,
        "Halve or double every image, or keep one level of detail",
        "down: Gaussian smoothing then half the size, per level (pyrDown); up: double the size, per level "
        "(pyrUp); detail: the Laplacian level (the image minus its smoothed copy) at level - 1 halvings, "
        "stored around mid-grey (128 = no detail). " "Done once when the images are prepared: OpenCV on the CPU workers, in canvas order with the other steps done once; every epoch reads the result. Same result in training, validation and test.",
        "Resize -> Image Pyramid (down) -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images; down halves and up doubles each side per level"}},
        {{"operation", "enum", "down", "Pyramid step", {"down", "up", "detail"}, "", "Operation"},
         {"levels", "int", "1", "How many times; detail: which level (1 = the finest)", {}, ">0", "Levels"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ImageFilter, NodeCategory::Preprocessing, "Image Filter", ICON_FA_TABLE_CELLS,
        {"image", "filter", "kernel", "convolution", "sharpen", "emboss", "outline", "prewitt", "roberts",
         "kirsch", "robinson", "box", "opencv", "once"}, 0, false,
        "Run one fixed kernel over every image",
        "Each output pixel is the sum of its neighbours times the kernel, the kernel's centre on the pixel, each "
        "channel alone (cv::filter2D). Pick a classic kernel or type your own: rows split by ';', numbers by "
        "spaces. A kernel that sums to 0 (outline, Prewitt, Roberts, Kirsch, Robinson) answers with both signs: "
        "output absolute keeps its size, offset stores it around mid-grey (128 = no response). " "Done once when the images are prepared: OpenCV on the CPU workers, in canvas order with the other steps done once; every epoch reads the result. Same result in training, validation and test.",
        "Resize -> Image Filter -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images, same shape"}},
        {{"preset", "enum", "sharpen", "The kernel: a classic one, or custom to type it",
          {"custom", "identity", "box", "sharpen", "emboss", "outline", "prewitt_x", "prewitt_y", "roberts_x",
           "roberts_y", "kirsch", "robinson"}, "", "Kernel"},
         {"direction", "enum", "n", "Kirsch and Robinson: the side an edge is brighter on",
          {"n", "ne", "e", "se", "s", "sw", "w", "nw"}, "", "Direction"},
         {"kernel", "string", "0 -1 0; -1 5 -1; 0 -1 0",
          "custom: rows split by ';', numbers by spaces or commas; up to 31 each way", {}, "", "Custom kernel"},
         {"normalize", "bool", "false", "Divide the kernel by its sum (when not 0), so brightness stays", {}, "",
          "Normalize"},
         {"border", "enum", "reflect_101", "What the kernel reads past the image's edge",
          {"reflect_101", "reflect", "replicate", "zero"}, "", "Border"},
         {"output", "enum", "clip", "A response outside 0 to 1: cut, its size, or around mid-grey",
          {"clip", "absolute", "offset"}, "", "Output"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ImageGabor, NodeCategory::Preprocessing, "Image Gabor", ICON_FA_WAVE_SQUARE,
        {"image", "gabor", "filter", "bank", "texture", "orientation", "stripes", "wavelength", "opencv", "once"}, 0, false,
        "A bank of striped kernels: one channel per orientation and wavelength",
        "Each filter is a small patch of stripes under a Gaussian window: it answers where the image has stripes "
        "of that direction and spacing (texture, fur, edges of one direction). The bank runs every orientation at "
        "every wavelength over the grey image and gives one channel each. Energy is the answer's size whatever "
        "the stripes' phase; even and odd keep one phase, stored around mid-grey (128 = no response). "
        "Done once when the images are prepared: OpenCV on the CPU workers, in canvas order with the other steps "
        "done once; every epoch reads the result. Same result in training, validation and test.",
        "Resize -> Image Gabor -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], grey or RGB, after Resize"}},
        {{"Output", PinType::Tensor, true, "Images [H, W, orientations x wavelengths] (after the image's own channels when kept)"}},
        {{"orientations", "int", "4", "How many directions, spread over 180 degrees (4: 0, 45, 90, 135)", {}, "",
          "Orientations"},
         {"wavelengths", "string", "3, 5", "The stripes' spacing in pixels per cycle; one set of orientations each", {}, "",
          "Wavelengths"},
         {"bandwidth", "float", "1.0", "In octaves: smaller is a wider window that answers to a narrower range of spacings",
          {}, "", "Bandwidth"},
         {"aspect", "float", "0.5", "The window's width across the stripes over its length along them (1 = round)", {}, "",
          "Aspect"},
         {"response", "enum", "energy", "energy: both phases' size; even or odd: one phase, around mid-grey",
          {"energy", "even", "odd"}, "", "Response"},
         {"keep_image", "bool", "false", "Keep the image's channels and add the bank's after them", {}, "",
          "Keep image"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::AugmentationPreset, NodeCategory::Preprocessing, "Augmentation Preset", ICON_FA_WAND_MAGIC_SPARKLES,
        {"image", "augmentation", "preset", "recipe", "cifar", "randaugment"}, 0, false,
        "A standard training augmentation recipe in one node",
        "The preset compiles into the image transform nodes it stands for, so it behaves exactly as "
        "wiring them by hand: flip = Horizontal Flip (0.5); cifar = Random Crop of the image size with "
        "padding 4, then Horizontal Flip (0.5); cifar_cutout = cifar, then Advanced Augment cutout 16 "
        "on every image (DeVries & Taylor 2017); randaugment = Horizontal Flip (0.5), then RandAugment "
        "(2 ops, magnitude 9) on every image. Training images only; validation and test pass through. "
        "Normalize stays its own node after the preset.",
        "Resize 32 -> Augmentation Preset (cifar) -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images, same shape"}},
        {{"preset", "enum", "cifar", "Augmentation recipe", {"flip", "cifar", "cifar_cutout", "randaugment"}, "", "Preset"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::AdvancedAugment, NodeCategory::Preprocessing, "Advanced Augment", ICON_FA_WAND_MAGIC_SPARKLES,
        {"image", "augmentation", "cutout", "random erasing", "mixup", "cutmix", "randaugment", "autoaugment",
         "trivialaugment", "augmix"}, 0, false,
        "Erase patches of training images, mix training images and their labels, or apply a policy",
        "cutout: with the given probability, a cutout_size square centred at a random pixel is set "
        "to value, clipped at the edges (DeVries & Taylor 2017). random_erasing: a box covering "
        "scale_min to scale_max of the image, aspect ratio ratio_min to ratio_max, is set to value "
        "(torchvision RandomErasing; after ten misses the image is left as it is); value is a pixel "
        "value in [0, 1], applied before Normalize. mixup / cutmix (torchvision v2 MixUp / CutMix): "
        "with the given probability a whole batch is mixed with itself rolled by one, using one "
        "lambda from Beta(alpha, alpha): mixup blends the images, cutmix pastes a box of area "
        "1 - lambda; the one-hot labels are mixed the same way, so the loss must be Cross Entropy. "
        "One mixup or cutmix per graph. randaugment (torchvision v2 RandAugment): with the given "
        "probability each training image takes num_ops ops drawn from 14 (identity, shear x / y, "
        "translate x / y, rotate, brightness, color, contrast, sharpness, posterize, solarize, "
        "autocontrast, equalize) at bin magnitude of 31, signed ops with a random sign. autoaugment "
        "(torchvision v2 AutoAugment): one of the policy's 25 learned pairs of ops, each with its own "
        "chance and strength (imagenet, cifar10 or svhn). trivialaugment (torchvision v2 "
        "TrivialAugmentWide): one op of 14 at a random bin of magnitude_bins. augmix (torchvision v2 "
        "AugMix): mixture_width chains of chain_depth ops (-1: 1 to 3) at bins below severity, mixed "
        "with Dirichlet(alpha) weights and blended with the image by Beta(alpha, alpha). The "
        "probability gates each image for these too. Validation and test images pass through unchanged.",
        "Resize -> Random Crop -> Advanced Augment (cutout) -> Normalize -> Conv2D",
        {{"Input", PinType::Tensor, true, "Images [H, W, C] in [0, 1], after Resize"}},
        {{"Output", PinType::Tensor, true, "Images, same shape"}},
        {{"method", "enum", "cutout", "Augmentation method",
          {"cutout", "random_erasing", "mixup", "cutmix", "randaugment", "autoaugment", "trivialaugment", "augmix"},
          "", "Method"},
         {"probability", "float", "0.5", "Chance that a training image is erased or augmented, or a training batch is mixed (mixup, cutmix)", {}, "0-1", "Probability"},
         {"num_ops", "int", "2", "randaugment: ops applied to each image", {}, "0-10", "Ops"},
         {"magnitude", "int", "9", "randaugment: strength bin, 0 to 30", {}, "0-30", "Magnitude"},
         {"policy", "enum", "imagenet", "autoaugment: the learned policy", {"imagenet", "cifar10", "svhn"}, "", "Policy"},
         {"magnitude_bins", "int", "31", "trivialaugment: strength bins drawn from", {}, "2-100", "Magnitude bins"},
         {"severity", "int", "3", "augmix: strength bins drawn from, of 10", {}, "1-10", "Severity"},
         {"mixture_width", "int", "3", "augmix: chains mixed", {}, "1-10", "Chains"},
         {"chain_depth", "int", "-1", "augmix: ops per chain, -1 for 1 to 3 at random", {}, "-1-10", "Chain depth"},
         {"alpha", "float", "1.0", "mixup / cutmix: Beta(alpha, alpha) for the mixing weight; augmix: Dirichlet / Beta concentration", {}, ">0", "Alpha"},
         {"cutout_size", "int", "16", "cutout: side of the square in pixels", {}, ">0", "Cutout size"},
         {"scale_min", "float", "0.02", "random_erasing: smallest box area, as a fraction of the image", {}, "0-1", "Scale min"},
         {"scale_max", "float", "0.33", "random_erasing: largest box area, as a fraction of the image", {}, "0-1", "Scale max"},
         {"ratio_min", "float", "0.3", "random_erasing: smallest aspect ratio (height / width)", {}, ">0", "Ratio min"},
         {"ratio_max", "float", "3.3", "random_erasing: largest aspect ratio (height / width)", {}, ">0", "Ratio max"},
         {"value", "float", "0.0", "Pixel value written into the box (0 = black)", {}, "0-1", "Value"}},
        NodeImplementationStatus::Implemented});

    // Quality Analyzer (TOFIX140): a dataset filter. Its dialog measures the
    // images once on the device; training leaves the rejected files out.
    RegisterNode(WithPropertiesEditor({NodeType::QualityAnalyzer, NodeCategory::Preprocessing, "Quality Analyzer",
        ICON_FA_MAGNIFYING_GLASS_CHART,
        {"image", "quality", "blur", "brightness", "contrast", "duplicate", "filter", "clean"}, 0, false,
        "Leave blurry, too dark or bright, flat and near-duplicate images out of training",
        "Open the node and click Analyze: every image is decoded at the Resize size, as the model "
        "sees it, and measured once on the GPU. Blur is the variance of the Laplacian of the "
        "luminance (low = blurry), brightness its mean (0 to 255), contrast its standard deviation "
        "/ 255, and near-duplicates share a 64-bit difference hash within 4 bits (the first one "
        "stays). The dialog shows what the checks leave out, with examples. Training leaves those "
        "files out of every split and refuses to start without a current analysis (after the "
        "images or the Resize size change, analyze again); changing a check needs no new analysis. "
        "Files are never deleted.",
        "Data Input (images) -> Quality Analyzer -> Data Split -> Data Loader -> Resize 64 -> Conv2D",
        {{"Images", PinType::Dataset, true, "The image dataset from the Data Input"}},
        {{"Images", PinType::Dataset, true, "The images that pass the checks; Data Split partitions them"}},
        {{"blur_check", "bool", "true", "Leave out blurry images", {}, "", "Blur", "Checks"},
         {"blur_min", "float", "700", "Lowest Laplacian variance kept (at the Resize size)", {}, ">=0", "Reject blur below", "Checks"},
         {"brightness_check", "bool", "true", "Leave out too dark or too bright images", {}, "", "Brightness", "Checks"},
         {"brightness_min", "float", "50", "Darkest mean luminance kept, 0 to 255", {}, "0-255", "Reject darker than", "Checks"},
         {"brightness_max", "float", "220", "Brightest mean luminance kept, 0 to 255", {}, "0-255", "Reject brighter than", "Checks"},
         {"contrast_check", "bool", "true", "Leave out flat, low-contrast images", {}, "", "Contrast", "Checks"},
         {"contrast_min", "float", "0.12", "Lowest luminance standard deviation / 255 kept", {}, "0-1", "Reject contrast below", "Checks"},
         {"duplicate_check", "bool", "true", "Leave out near-duplicates, keeping the first", {}, "", "Near-duplicates", "Checks"},
         {"analysis_key", "string", "", "The analysis this node last made", {}, "", "", "", false, false,
          ParameterConsumption::UiOnly}},
        NodeImplementationStatus::Implemented}, NodePropertiesEditor::Dialog));
}

// =============================================================================
// Analytics Nodes
// =============================================================================
void NodeMetadataRegistry::InitializeAnalyticsNodes() {
    RegisterNode({NodeType::DescribeStats, NodeCategory::Analytics, "Descriptive Stats", ICON_FA_CHART_SIMPLE,
        {"statistics", "describe", "summary"}, 0, false, "Summarize numeric columns",
        "Emits one row per numeric column with its non-null count, mean, minimum, and maximum.", "",
        {{"Table", PinType::Dataset, true, "Input table"}},
        {{"Stats", PinType::Dataset, true, "Numeric summary table"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::CorrelationMatrix, NodeCategory::Analytics, "Correlation Matrix", ICON_FA_TABLE_CELLS,
        {"correlation", "pearson"}, 0, false, "Compute Pearson correlations",
        "Emits a long-form table containing every pair of numeric columns and their Pearson correlation.", "",
        {{"Table", PinType::Dataset, true, "Input table"}},
        {{"Matrix", PinType::Dataset, true, "Long-form Pearson correlation matrix"}},
        {},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::SampleRows, NodeCategory::Analytics, "Row Sampler", ICON_FA_DICE,
        {"sample", "head", "first", "limit"}, 0, false, "Take the first rows in source order",
        "Emits up to Count leading rows without shuffling or changing their order.", "",
        {{"Table", PinType::Dataset, true, "Input table"}},
        {{"Sample", PinType::Dataset, true, "Leading rows"}},
        {{"count", "int", "100", "Maximum rows to emit", {}, "0-2147483647"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ValueCounts, NodeCategory::Analytics, "Value Counts", ICON_FA_LIST_OL,
        {"count", "frequency"}, 0, false, "Count distinct values in one column",
        "Emits value and count columns ordered by descending frequency, then ascending value.", "",
        {{"Table", PinType::Dataset, true, "Input table"}},
        {{"Counts", PinType::Dataset, true, "Value-frequency table"}},
        {{"column", "string", "", "Column to count", {}, "", "", "", true, false}},
        NodeImplementationStatus::Implemented});

    // ===== Machine Learning Algorithms (Phase 4) =====

    // Clustering
    RegisterNode({NodeType::KMeansCluster, NodeCategory::Analytics, "K-Means", ICON_FA_CIRCLE_NODES,
        {"kmeans", "cluster", "clustering"}, 0, false,
        "Assign rows to K-Means clusters",
        "Fits K-Means to selected numeric features and appends an Int32 cluster_id column to the input table.", "",
        {{"Data", PinType::Dataset, true, "Input table containing numeric features"}},
        {{"Clustered", PinType::Dataset, true, "Input table plus cluster_id"}},
        {{"feature_cols", "string", "", "Comma-separated numeric features; empty auto-detects numeric columns except the columns earlier model steps added", {}, "", "Feature columns", "Columns"},
         {"label_col", "string", "", "Optional label column excluded from automatic feature detection", {}, "", "Label column", "Columns"},
         {"n_clusters", "int", "8", "Number of clusters", {}, "1-2147483647"},
         {"max_iter", "int", "300", "Maximum fit iterations", {}, "1-2147483647"},
         {"init", "enum", "kmeans++", "Centroid initialization", {"kmeans++", "random"}, ""},
         {"n_init", "int", "10", "Independent initializations; retains the lowest-inertia fit", {}, "1-2147483647"},
         {"tol", "float", "0.0001", "Convergence tolerance", {}, ""},
         {"seed", "int", "0", "Random seed; 0 selects nondeterministic initialization", {}, "0-2147483647"},
         {"standardise", "bool", "false", "Scale each feature to z-scores before fitting (Explore > Groups does)", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::DBSCANCluster, NodeCategory::Analytics, "DBSCAN", ICON_FA_CIRCLE_NODES,
        {"dbscan", "density", "cluster"}, 0, false,
        "Assign rows to density-based clusters",
        "Runs DBSCAN on selected numeric features and appends an Int32 cluster_id column; noise rows receive -1.", "",
        {{"Data", PinType::Dataset, true, "Input table containing numeric features"}},
        {{"Clustered", PinType::Dataset, true, "Input table plus cluster_id"}},
        {{"feature_cols", "string", "", "Comma-separated numeric features; empty auto-detects numeric columns except the columns earlier model steps added", {}, "", "Feature columns", "Columns"},
         {"label_col", "string", "", "Optional label column excluded from automatic feature detection", {}, "", "Label column", "Columns"},
         {"eps", "float", "0.5", "Positive neighborhood radius", {}, ""},
         {"min_samples", "int", "5", "Minimum neighborhood size for a core point", {}, "1-2147483647"},
         {"metric", "enum", "euclidean", "Distance metric", {"euclidean", "manhattan", "cosine"}, ""},
         {"standardise", "bool", "false", "Scale each feature to z-scores before fitting (Explore > Groups does)", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::HierarchicalCluster, NodeCategory::Analytics, "Hierarchical Clustering", ICON_FA_SITEMAP,
        {"hierarchical", "dendrogram", "agglomerative"}, 0, false,
        "Assign rows using agglomerative clustering",
        "Clusters selected numeric features and appends an Int32 cluster_id column. Ward linkage requires Euclidean distance.", "",
        {{"Data", PinType::Dataset, true, "Input table containing numeric features"}},
        {{"Clustered", PinType::Dataset, true, "Input table plus cluster_id"}},
        {{"feature_cols", "string", "", "Comma-separated numeric features; empty auto-detects numeric columns except the columns earlier model steps added", {}, "", "Feature columns", "Columns"},
         {"label_col", "string", "", "Optional label column excluded from automatic feature detection", {}, "", "Label column", "Columns"},
         {"n_clusters", "int", "3", "Number of clusters", {}, "1-2147483647"},
         {"linkage", "enum", "ward", "Linkage method", {"ward", "complete", "average", "single"}, ""},
         {"metric", "enum", "euclidean", "Distance metric", {"euclidean", "manhattan", "cosine"}, ""},
         {"standardise", "bool", "false", "Scale each feature to z-scores before fitting (Explore > Groups does)", {}, ""}},
        NodeImplementationStatus::Implemented});

    // Dimensionality Reduction
    RegisterNode({NodeType::PCANode, NodeCategory::Analytics, "PCA", ICON_FA_COMPRESS,
        {"pca", "principal", "dimensionality"}, 0, false,
        "Project numeric features onto principal components",
        "Fitted on the Train rows when a Data Split marks them (the means, deviations and components), then every row with all its features is projected. With Keep columns on, adds Float64 pc_0..pc_n beside the input columns (null on rows missing a feature); otherwise emits Float32 pc_0..pc_n alone for the rows with every feature, with the label as Int32 y and the split carried.", "",
        {{"Data", PinType::Dataset, true, "Input table containing numeric features"}},
        {{"Transformed", PinType::Dataset, true, "Input plus pc_* columns, or pc_* (and y) alone"},
         {"State", PinType::State, false, "The fitted values (means, deviations and principal components)"}},
        {{"feature_cols", "string", "", "Comma-separated numeric features; empty auto-detects numeric columns", {}, "", "Feature columns", "Columns"},
         {"label_col", "string", "", "Optional label column passed through as y and excluded from automatic features", {}, "", "Label column", "Columns"},
         {"n_components", "int", "2", "Number of principal components", {}, "1-2147483647"},
         {"center", "bool", "true", "Subtract each feature mean before projection", {}, ""},
         {"scale", "bool", "false", "Scale each feature to unit variance before projection", {}, ""},
         {"keep_columns", "bool", "false", "Keep the input columns and add pc_* beside them", {}, ""},
         {"operation_mode", "enum", "fit_transform", "Fit + Transform fits on these rows and hands the fitted values on its State output. Transform Only applies values fitted elsewhere (a linked State, or a state file) and never fits", {"fit_transform", "transform_only"}, "", "Mode", ""},
         {"state_path", "file", "", "Transform Only without a linked State: fitted values saved by another project or an earlier run (.cyxstate.json)", {}, "*.cyxstate.json", "State file", "Fitted state"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TSNENode, NodeCategory::Analytics, "t-SNE", ICON_FA_DIAGRAM_PROJECT,
        {"tsne", "t-sne", "visualization", "embedding", "projection"}, 0, false, "Embed rows in 2 or 3 dimensions (t-SNE)",
        "Exact t-SNE of the chosen numeric columns (scikit-learn's method=exact, init=pca), standardised by default; adds tsne_0..tsne_n beside the input (null on rows missing a feature). Every row is compared with every other, so large tables need sampling first.", "",
        {{"Data", PinType::Dataset, true, "Input table containing numeric features"}},
        {{"Embedded", PinType::Dataset, true, "Input plus tsne_* columns, or tsne_* alone"}},
        {{"feature_cols", "string", "", "Comma-separated numeric features; empty auto-detects numeric columns except the columns earlier model steps added", {}, "", "Feature columns", "Columns"},
         {"label_col", "string", "", "Optional column excluded from automatic feature detection", {}, "", "Label column", "Columns"},
         {"n_components", "int", "2", "Output dimensions (2 or 3)", {}, "2-3"},
         {"perplexity", "int", "30", "About how many neighbours each row keeps close; below the rows used", {}, "1-2147483647"},
         {"learning_rate", "float", "0", "Step size of the layout; 0: auto (rows / 48, at least 50, as scikit-learn)", {}, ""},
         {"iterations", "int", "1000", "Steps of the layout (the first 250 exaggerate early clusters)", {}, "250-2147483647"},
         {"standardise", "bool", "true", "Scale each feature to z-scores first", {}, ""},
         {"keep_columns", "bool", "true", "Keep the input columns and add tsne_* beside them", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::UMAPNode, NodeCategory::Analytics, "UMAP", ICON_FA_DIAGRAM_PROJECT,
        {"umap", "dimension", "embedding", "projection"}, 0, false, "Embed rows in 2 or 3 dimensions (UMAP)",
        "UMAP of the chosen numeric columns (umap-learn's fuzzy graph and a / b curve, PCA start), standardised by default; adds umap_0..umap_n beside the input (null on rows missing a feature).", "",
        {{"Data", PinType::Dataset, true, "Input table containing numeric features"}},
        {{"Embedded", PinType::Dataset, true, "Input plus umap_* columns, or umap_* alone"}},
        {{"feature_cols", "string", "", "Comma-separated numeric features; empty auto-detects numeric columns except the columns earlier model steps added", {}, "", "Feature columns", "Columns"},
         {"label_col", "string", "", "Optional column excluded from automatic feature detection", {}, "", "Label column", "Columns"},
         {"n_components", "int", "2", "Output dimensions (2 or 3)", {}, "2-3"},
         {"n_neighbors", "int", "15", "Neighbours (the row itself included) that shape the layout", {}, "2-2147483647"},
         {"min_dist", "float", "0.1", "How tightly points may pack together", {}, ""},
         {"standardise", "bool", "true", "Scale each feature to z-scores first", {}, ""},
         {"keep_columns", "bool", "true", "Keep the input columns and add umap_* beside them", {}, ""}},
        NodeImplementationStatus::Implemented});

    // Classification
    RegisterNode({NodeType::DecisionTreeClassifier, NodeCategory::Analytics, "Decision Tree", ICON_FA_SITEMAP,
        {"decision", "tree", "classifier", "classification", "classic ml"}, 0, false, "Decision Tree classifier",
        "Learns decision rules from tabular features. It learns from the Train rows when a Data Split marked them "
        "(every row otherwise) and appends a prediction column for every row. The outcome line gives the accuracy "
        "of the Train rows and of the Validation and Test rows, and the tree's nodes and depth. Train > "
        "Cross-validate scores a graph that trains nothing (rows -> Decision Tree -> Data Split): each fold fits the "
        "tree on its own training rows and is scored by the accuracy and macro F1 of the rows it holds out.", "",
        {{"Data", PinType::Dataset, true, "Input table with features and target column"}},
        {{"Predictions", PinType::Dataset, true, "Input table plus prediction column"},
         {"Model", PinType::Parameters, false, "Fitted tree model; link it to a Plot to draw the trees"}},
        {{"target_col", "string", "", "Target label column in the input table", {}, "", "Target column", "Columns", true},
         {"feature_cols", "string", "", "Comma-separated numeric features; empty auto-detects numeric columns except the target and the columns earlier model steps added", {}, "", "Feature columns", "Columns"},
         {"prediction_col", "string", "prediction", "Name of the appended prediction column; it must be a new one, so two model steps in a row need two names", {}, "", "Prediction column", "Output"},
         {"model_path", "string", "", "JSON path to save the fitted tree artifact; empty saves it in the project's artifacts", {}, "", "Save model path", "Artifact"},
         {"max_depth", "int", "10", "Maximum tree depth", {}, "1-2147483647"},
         {"min_samples_split", "int", "2", "Minimum samples required to split a node", {}, "2-2147483647"},
         {"min_samples_leaf", "int", "1", "Minimum samples retained in a leaf", {}, "1-2147483647"},
         {"criterion", "enum", "gini", "Split criterion", {"gini", "entropy"}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::RandomForestClassifier, NodeCategory::Analytics, "Random Forest", ICON_FA_CUBES,
        {"random", "forest", "ensemble", "classification", "classic ml"}, 0, false, "Random Forest ensemble",
        "Fits a bagged ensemble of decision trees. It learns from the Train rows when a Data Split marked them "
        "(every row otherwise) and appends a prediction column for every row. The outcome line gives the accuracy "
        "of the Train rows and of the Validation and Test rows, and the number of trees. Train > Cross-validate "
        "scores a graph that trains nothing (rows -> Random Forest -> Data Split): each fold fits the forest on its "
        "own training rows and is scored by the accuracy and macro F1 of the rows it holds out.", "",
        {{"Data", PinType::Dataset, true, "Input table with features and target column"}},
        {{"Predictions", PinType::Dataset, true, "Input table plus prediction column"},
         {"Model", PinType::Parameters, false, "Fitted tree model; link it to a Plot to draw the trees"}},
        {{"target_col", "string", "", "Target label column in the input table", {}, "", "Target column", "Columns", true},
         {"feature_cols", "string", "", "Comma-separated numeric features; empty auto-detects numeric columns except the target and the columns earlier model steps added", {}, "", "Feature columns", "Columns"},
         {"prediction_col", "string", "prediction", "Name of the appended prediction column; it must be a new one, so two model steps in a row need two names", {}, "", "Prediction column", "Output"},
         {"model_path", "string", "", "JSON path to save the fitted forest artifact; empty saves it in the project's artifacts", {}, "", "Save model path", "Artifact"},
         {"n_estimators", "int", "100", "Number of trees", {}, "1-2147483647"},
         {"max_depth", "int", "10", "Maximum depth per tree", {}, "1-2147483647"},
         {"min_samples_split", "int", "2", "Minimum samples required to split a node", {}, "2-2147483647"},
         {"min_samples_leaf", "int", "1", "Minimum samples retained in a leaf", {}, "1-2147483647"},
         {"criterion", "enum", "gini", "Split criterion", {"gini", "entropy"}, ""},
         {"max_features", "enum", "sqrt", "Features per tree", {"sqrt", "log2", "all"}, ""},
         {"seed", "int", "42", "Random seed", {}, "0-2147483647"}},
        NodeImplementationStatus::Implemented});

    // Objective classes, numbers or time to event, and the Trees options
    // (TOFIX274 274.2b1, 274.2b2). Which settings follow the objective is in
    // parameter_visibility.cpp.
    ParameterDefinition boosting_objective{"objective", "enum", "classes",
        "What the trees learn. Classes: a class label, as before. Numbers: a number. Time to event: a time column and "
        "an event column (1 = the event happened, 0 = censored); the trees learn each row's risk, higher = the event "
        "sooner, as the Cox Model's.",
        {"classes", "numbers", "time_to_event"}, "", "Objective", "Model"};
    boosting_objective.enum_labels = {"classes", "numbers", "time to event"};
    RegisterNode({NodeType::GradientBoostingClassifier, NodeCategory::Analytics, "Gradient Boosting", ICON_FA_CHART_LINE,
        {"gradient", "boosting", "classifier", "regression", "trees", "time to event", "survival", "censored", "risk",
         "classic ml"}, 0, false,
        "Gradient Boosted Trees that learn a class, a number or a time to event",
        "Fits boosted regression trees: with the objective Classes one tree per class each round, one against the "
        "rest, and the class with the largest score is the prediction; with Numbers one tree each round on the "
        "squared error, and the prediction is a number; with Time to event one tree each round on the Cox partial "
        "likelihood (Breslow ties, as xgboost's survival:cox), and the prediction is the row's risk, higher = the "
        "event sooner. It learns from the Train rows when a Data Split marked them "
        "(every row otherwise) and appends a prediction column for every row. The outcome line gives the accuracy "
        "(Classes), the RMSE (Numbers) or the C-index (Time to event) of the Train rows and of the Validation and "
        "Test rows, and the number of rounds. Train > Cross-validate scores a graph that trains nothing (rows -> "
        "Gradient Boosting -> Data Split): each fold fits the trees on its own training rows and is scored by the "
        "rows it holds out, with their accuracy and macro F1 (Classes), their MAE, RMSE and R-squared (Numbers) or "
        "their C-index (Time to event).", "",
        {{"Data", PinType::Dataset, true, "Input table with the features and the target column (Time to event: the time and the event column)"}},
        {{"Predictions", PinType::Dataset, true, "Input table plus prediction column: the class (Classes), a Float64 number (Numbers) or the Float64 risk (Time to event)"},
         {"Model", PinType::Parameters, false, "Fitted tree model; link it to a Plot to draw the trees"}},
        {boosting_objective,
         {"target_col", "string", "", "The column to learn: a class label (classes), a number (numbers) or the time (time to event).", {}, "", "Target column", "Columns", true},
         {"event_column", "string", "", "1 = the event happened at that time, 0 = censored (no event yet when follow-up ended). Used with the time-to-event objective.", {}, "", "Event column", "Columns", true},
         {"feature_cols", "string", "", "Comma-separated number columns; empty uses every number column except the target (the time and the event) and the columns earlier model steps added.", {}, "", "Feature columns", "Columns"},
         {"prediction_col", "string", "prediction", "Name of the appended prediction column; it must be a new one, so two model steps in a row need two names", {}, "", "Prediction column", "Output"},
         {"n_estimators", "int", "100", "Number of boosting rounds", {}, "1-2147483647", "Rounds", "Trees"},
         {"learning_rate", "float", "0.1", "Positive shrinkage applied to each boosting round", {}, "", "Learning rate", "Trees"},
         {"max_depth", "int", "3", "Maximum depth of each regression tree", {}, "1-2147483647", "Max depth", "Trees"},
         {"min_samples_split", "int", "2", "Minimum rows required to split a node", {}, "2-2147483647", "Min rows to split", "Trees"},
         {"min_samples_leaf", "int", "1", "Minimum rows kept in a leaf", {}, "1-2147483647", "Min rows in a leaf", "Trees"},
         {"min_child_weight", "float", DefaultNumber(kDefaultMinChildWeight), "The least total row weight a leaf may hold (the sum of the loss's second derivatives). 0 = no limit. Time to event only; with classes and numbers each row weighs 1, so Min rows in a leaf is the same limit.", {}, "0-3.402823e38", "Min leaf weight", "Trees"},
         {"l2", "float", "0", "Shrinks each leaf's value towards 0; 0 = none.", {}, "0-3.402823e38", "L2 on leaves", "Trees"},
         {"subsample", "float", "1", "The share of the Train rows each round draws. 1 = all. Below 1 the draw follows Seed.", {}, "0.000001-1", "Row share per round", "Trees"},
         {"colsample", "float", "1", "The share of the features each tree may split on. 1 = all. Below 1 the draw follows Seed.", {}, "0.000001-1", "Column share per tree", "Trees"},
         {"seed", "int", "42", "Seeds the row and column draws: the same seed gives the same model. Not used when both shares are 1.", {}, "0-2147483647", "Seed", "Trees"},
         {"model_path", "string", "", "JSON path to save the fitted boosting artifact; empty saves it in the project's artifacts", {}, "", "Save model path", "Artifact"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TreeModelPredictor, NodeCategory::Analytics, "Tree Model Predictor", ICON_FA_FILE_IMPORT,
        {"tree", "model", "predict", "predictor", "inference", "artifact", "classic ml"}, 0, false, "Saved tree model inference",
        "Loads a native CyxWiz tree-family model artifact and appends a prediction column: the class, or, for a "
        "Gradient Boosting model, a Float64 number (saved with the objective Numbers) or each row's Float64 risk, "
        "higher = the event sooner (Time to event).", "",
        {{"Data", PinType::Dataset, true, "Input table with compatible numeric feature columns"}},
        {{"Predictions", PinType::Dataset, true, "Input table plus prediction column: the class, or a Float64 number or risk (Gradient Boosting, Numbers or Time to event)"}},
        {{"model_path", "string", "", "Saved JSON tree-family artifact to load", {}, "", "Model path", "Artifact", true},
         {"feature_cols", "string", "", "Comma-separated numeric features; empty uses the artifact's saved feature order", {}, "", "Feature columns", "Columns"},
         {"prediction_col", "string", "prediction", "Name of the appended prediction column; it must be a new one, so two model steps in a row need two names", {}, "", "Prediction column", "Output"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::SVMClassifier, NodeCategory::Analytics, "SVM Classifier", ICON_FA_BORDER_ALL,
        {"svm", "svc", "support", "vector", "kernel", "classifier", "classic ml"}, 0, false, "Support vector classifier",
        "Fits a kernel support vector machine on the selected device (scikit-learn's SVC; one-vs-one for more "
        "than two classes) and appends a prediction column.", "",
        {{"Data", PinType::Dataset, true, "Input table with features and target column"}},
        {{"Predictions", PinType::Dataset, true, "Input table plus prediction column"},
         {"Model", PinType::Parameters, false, "Fitted SVM (support vectors, coefficients and kernel)"}},
        {{"target_col", "string", "", "Target label column in the input table", {}, "", "Target column", "Columns", true},
         {"feature_cols", "string", "", "Comma-separated numeric features; empty auto-detects numeric columns except the target and the columns earlier model steps added", {}, "", "Feature columns", "Columns"},
         {"prediction_col", "string", "prediction", "Name of the appended prediction column; it must be a new one, so two model steps in a row need two names", {}, "", "Prediction column", "Output"},
         {"probability_columns", "bool", "false", "Also append one probability column per class, named <prediction column>_p_<class> (for ROC and precision-recall)", {}, "", "Probability columns", "Output"},
         {"random_state", "int", "0", "Seed of the 5-fold split that calibrates the probabilities (scikit-learn random_state); used with Probability columns", {}, "0-2147483647", "Random state", "Model"},
         {"model_path", "string", "", "JSON path to save the fitted model; empty saves it in the project's artifacts", {}, "", "Save model path", "Artifact"},
         {"C", "float", "1.0", "Penalty for margin violations; smaller is a softer, more regularised margin", {}, "", "Regularisation (C)", "Model"},
         {"kernel", "enum", "rbf", "Similarity between rows", {"rbf", "linear", "poly", "sigmoid"}, "", "Kernel", "Model"},
         {"gamma", "string", "scale", "Kernel coefficient for rbf, poly and sigmoid: scale (1 / (features x variance)), auto (1 / features) or a positive number", {}, "", "Gamma", "Model"},
         {"degree", "int", "3", "Power of the poly kernel", {}, "", "Degree", "Model"},
         {"coef0", "float", "0.0", "Constant term of the poly and sigmoid kernels", {}, "", "Coef0", "Model"},
         {"tol", "float", "1e-3", "Stop when the largest optimality violation is below this", {}, "", "Tolerance", "Model"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::KNNClassifier, NodeCategory::Analytics, "KNN Classifier", ICON_FA_USERS,
        {"knn", "nearest", "neighbor", "neighbour", "classifier", "classic ml"}, 0, false, "k-nearest neighbours classifier",
        "Classifies each row by the votes of its nearest training rows, computed on the selected device "
        "(scikit-learn's KNeighborsClassifier), and appends a prediction column.", "",
        {{"Data", PinType::Dataset, true, "Input table with features and target column"}},
        {{"Predictions", PinType::Dataset, true, "Input table plus prediction column"},
         {"Model", PinType::Parameters, false, "Fitted KNN model (its training rows and settings)"}},
        {{"target_col", "string", "", "Target label column in the input table", {}, "", "Target column", "Columns", true},
         {"feature_cols", "string", "", "Comma-separated numeric features; empty auto-detects numeric columns except the target and the columns earlier model steps added", {}, "", "Feature columns", "Columns"},
         {"prediction_col", "string", "prediction", "Name of the appended prediction column; it must be a new one, so two model steps in a row need two names", {}, "", "Prediction column", "Output"},
         {"probability_columns", "bool", "false", "Also append one probability column per class, named <prediction column>_p_<class> (for ROC and precision-recall)", {}, "", "Probability columns", "Output"},
         {"model_path", "string", "", "JSON path to save the fitted model; empty saves it in the project's artifacts", {}, "", "Save model path", "Artifact"},
         {"n_neighbors", "int", "5", "Training rows that vote for each prediction", {}, "", "Neighbours", "Model"},
         {"weights", "enum", "uniform", "Every neighbour votes equally, or closer neighbours count more (1/distance)", {"uniform", "distance"}, "", "Weights", "Model"},
         {"metric", "enum", "euclidean", "Distance between rows", {"euclidean", "manhattan", "cosine"}, "", "Distance metric", "Model"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::NaiveBayesClassifier, NodeCategory::Analytics, "Naive Bayes", ICON_FA_PERCENT,
        {"naive", "bayes", "gaussian", "classifier", "classic ml"}, 0, false, "Gaussian naive Bayes classifier",
        "Fits scikit-learn's Gaussian naive Bayes on the selected device (per-class means and variances) and "
        "appends a prediction column.", "",
        {{"Data", PinType::Dataset, true, "Input table with features and target column"}},
        {{"Predictions", PinType::Dataset, true, "Input table plus prediction column"},
         {"Model", PinType::Parameters, false, "Fitted naive Bayes model (class means, variances and priors)"}},
        {{"target_col", "string", "", "Target label column in the input table", {}, "", "Target column", "Columns", true},
         {"feature_cols", "string", "", "Comma-separated numeric features; empty auto-detects numeric columns except the target and the columns earlier model steps added", {}, "", "Feature columns", "Columns"},
         {"prediction_col", "string", "prediction", "Name of the appended prediction column; it must be a new one, so two model steps in a row need two names", {}, "", "Prediction column", "Output"},
         {"probability_columns", "bool", "false", "Also append one probability column per class, named <prediction column>_p_<class> (for ROC and precision-recall)", {}, "", "Probability columns", "Output"},
         {"model_path", "string", "", "JSON path to save the fitted model; empty saves it in the project's artifacts", {}, "", "Save model path", "Artifact"},
         {"var_smoothing", "float", "1e-9", "Share of the largest feature variance added to every variance (scikit-learn var_smoothing)", {}, "", "Variance smoothing", "Model"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::LogisticRegressionNode, NodeCategory::Analytics, "Logistic Regression", ICON_FA_PERCENT,
        {"logistic", "regression", "classifier", "softmax", "classic ml"}, 0, false, "Logistic regression classifier",
        "Fits an L2-regularised logistic regression on the selected device (scikit-learn's LogisticRegression with "
        "lbfgs; softmax for more than two classes) and appends a prediction column.", "",
        {{"Data", PinType::Dataset, true, "Input table with features and target column"}},
        {{"Predictions", PinType::Dataset, true, "Input table plus prediction column"},
         {"Model", PinType::Parameters, false, "Fitted logistic model (coefficients and intercepts)"}},
        {{"target_col", "string", "", "Target label column in the input table", {}, "", "Target column", "Columns", true},
         {"feature_cols", "string", "", "Comma-separated numeric features; empty auto-detects numeric columns except the target and the columns earlier model steps added", {}, "", "Feature columns", "Columns"},
         {"prediction_col", "string", "prediction", "Name of the appended prediction column; it must be a new one, so two model steps in a row need two names", {}, "", "Prediction column", "Output"},
         {"probability_columns", "bool", "false", "Also append one probability column per class, named <prediction column>_p_<class> (for ROC and precision-recall)", {}, "", "Probability columns", "Output"},
         {"model_path", "string", "", "JSON path to save the fitted model; empty saves it in the project's artifacts", {}, "", "Save model path", "Artifact"},
         {"C", "float", "1.0", "Inverse of the L2 regularisation strength; smaller is stronger", {}, "", "Regularisation (C)", "Model"},
         {"max_iter", "int", "100", "Most L-BFGS iterations; the log warns when the fit stops before tol", {}, "", "Maximum iterations", "Model"},
         {"tol", "float", "1e-4", "Stop when the largest gradient entry is at most this", {}, "", "Tolerance", "Model"}},
        NodeImplementationStatus::Implemented});

    // Regression
    RegisterNode({NodeType::LinearRegressionNode, NodeCategory::Analytics, "Linear Regression", ICON_FA_CHART_LINE,
        {"linear", "regression"}, 0, false, "Linear Regression",
        "Fits ordinary least squares from numeric table columns and appends Float32 prediction and residual columns.", "",
        {{"Data", PinType::Dataset, true, "Table containing numeric predictor and target columns"}},
        {{"Fitted", PinType::Dataset, true, "Input table plus Float32 prediction and residual columns"},
         {"Model", PinType::Parameters, false, "Reusable fitted linear-regression artifact"}},
        {{"feature_cols", "string", "", "Comma-separated numeric predictor columns", {}, "", "Predictor columns", "Columns", true, false},
         {"target_col", "string", "", "Numeric response column", {}, "", "Target column", "Columns", true, false},
         {"fit_intercept", "bool", "true", "Include a fitted intercept term", {}, "", "Fit intercept", "Fit Options", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::PolynomialRegressionNode, NodeCategory::Analytics, "Polynomial Regression", ICON_FA_CHART_LINE,
        {"polynomial", "regression", "curve", "fit"}, 0, false, "Polynomial Regression",
        "Fits one numeric predictor as powers from degree one through the selected degree, then appends Float32 prediction and residual columns.", "",
        {{"Data", PinType::Dataset, true, "Table containing one numeric predictor and a numeric target column"}},
        {{"Fitted", PinType::Dataset, true, "Input table plus Float32 prediction and residual columns"},
         {"Model", PinType::Parameters, false, "Reusable fitted polynomial-regression artifact"}},
        {{"feature_col", "string", "", "Single numeric predictor column", {}, "", "Predictor column", "Columns", true, false},
         {"target_col", "string", "", "Numeric response column", {}, "", "Target column", "Columns", true, false},
         {"degree", "int", "2", "Highest polynomial power, 1 to 6; requires at least degree plus two rows", {}, "1-6", "Degree", "Fit Options", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::SVMRegressor, NodeCategory::Analytics, "SVM Regressor", ICON_FA_BORDER_ALL,
        {"svm", "svr", "support", "vector", "kernel", "regression", "classic ml"}, 0, false, "Support vector regression",
        "Fits epsilon-insensitive kernel support vector regression on the selected device (scikit-learn's SVR) and "
        "appends a numeric prediction column.", "",
        {{"Data", PinType::Dataset, true, "Input table with numeric features and a numeric target column"}},
        {{"Predictions", PinType::Dataset, true, "Input table plus prediction column"},
         {"Model", PinType::Parameters, false, "Fitted SVR (support vectors, coefficients and kernel)"}},
        {{"target_col", "string", "", "Numeric target column in the input table", {}, "", "Target column", "Columns", true},
         {"feature_cols", "string", "", "Comma-separated numeric features; empty auto-detects numeric columns except the target and the columns earlier model steps added", {}, "", "Feature columns", "Columns"},
         {"prediction_col", "string", "prediction", "Name of the appended prediction column; it must be a new one, so two model steps in a row need two names", {}, "", "Prediction column", "Output"},
         {"model_path", "string", "", "JSON path to save the fitted model; empty saves it in the project's artifacts", {}, "", "Save model path", "Artifact"},
         {"C", "float", "1.0", "Penalty for errors beyond epsilon; smaller is smoother", {}, "", "Regularisation (C)", "Model"},
         {"epsilon", "float", "0.1", "Errors smaller than this cost nothing (the width of the tube)", {}, "", "Epsilon", "Model"},
         {"kernel", "enum", "rbf", "Similarity between rows", {"rbf", "linear", "poly", "sigmoid"}, "", "Kernel", "Model"},
         {"gamma", "string", "scale", "Kernel coefficient for rbf, poly and sigmoid: scale (1 / (features x variance)), auto (1 / features) or a positive number", {}, "", "Gamma", "Model"},
         {"degree", "int", "3", "Power of the poly kernel", {}, "", "Degree", "Model"},
         {"coef0", "float", "0.0", "Constant term of the poly and sigmoid kernels", {}, "", "Coef0", "Model"},
         {"tol", "float", "1e-3", "Stop when the largest optimality violation is below this", {}, "", "Tolerance", "Model"}},
        NodeImplementationStatus::Implemented});

    // Time to event (TOFIX269 269.2): the classic Cox proportional hazards model.
    RegisterNode({NodeType::CoxModel, NodeCategory::Analytics, "Cox Model", ICON_FA_CHART_LINE,
        {"cox", "proportional hazards", "time to event", "survival", "hazard ratio", "censored", "classic ml"}, 0, false,
        "Cox proportional hazards model of a time to event",
        "Fits the classic Cox proportional hazards model (time to event, also called survival analysis) on a time "
        "column and an event column (1 = the event happened, 0 = censored: followed up to that time with no event "
        "yet), by Newton-Raphson on the partial likelihood with a penalizer (L2, and an L1 share that sets weak "
        "coefficients to exactly 0), as lifelines' CoxPHFitter does (lifelines leaves a value near 0 where this gives exactly 0). It "
        "learns from the Train rows when a Data Split marked them (every row otherwise) and appends each row's risk, "
        "the log partial hazard (x - mean) . coefficients: higher means the event is expected sooner. Coefficients "
        "gives one row per feature (coefficient, hazard ratio, standard error, z, p-value); the outcome line gives "
        "the C-index of the Train rows and of the Validation and Test rows. A feature with one value in every fitted "
        "row is left out of the fit (coefficient 0, named on the outcome line); only features that are all constant "
        "are refused. The Model output feeds a Classic Model Predictor, which gives the risk of other rows. Train > "
        "Cross-validate scores a graph that trains nothing (rows -> Cox Model -> Data Split): each fold fits the Cox "
        "Model on its own training rows and is scored by the C-index of the rows it holds out.", "",
        {{"Data", PinType::Dataset, true, "Input table with the features, the time column and the event column"}},
        {{"Predictions", PinType::Dataset, true, "Input table plus the risk column (log partial hazard)"},
         {"Model", PinType::Parameters, false, "Fitted Cox model (coefficients and the fitted rows' feature means)"},
         {"Coefficients", PinType::Dataset, false, "One row per feature: coefficient, hazard_ratio, standard_error, z, p_value"}},
        {{"target_col", "column", "", "Time column: the time to the event, or to the end of follow-up for a censored row; a number above 0 on every row", {}, "", "Time column", "Columns", true},
         {"event_column", "column", "", "Event column: 1 = the event happened at that time, 0 = censored (no event yet when follow-up ended)", {}, "", "Event column", "Columns", true},
         {"feature_cols", "string", "", "Comma-separated numeric features; empty uses every number column except the time, the event and the columns earlier model steps added (name the features when the table has a numeric id column). A feature with one value in every fitted row is left out of the fit (coefficient 0) and named on the outcome line", {}, "", "Feature columns", "Columns"},
         {"prediction_col", "string", "risk", "Name of the appended risk column (log partial hazard; higher = the event sooner)", {}, "", "Risk column", "Output"},
         {"model_path", "string", "", "JSON path to save the fitted model; empty saves it in the project's artifacts", {}, "", "Save model path", "Artifact"},
         {"penalizer", "float", "0.0", "Penalty strength, lifelines' penalizer: the fit maximises the log partial likelihood minus rows x penalizer x ((1 - L1 share) x 0.5 x sum of squared coefficients + L1 share x sum of absolute coefficients) of the standardised features (the elastic net, as lifelines and scikit-learn compute it), so the same value shrinks alike for any number of rows and any feature scale. 0 = no penalty (the plain Cox model); try 0.01 to 0.1 when features are collinear or a feature separates the events", {}, "", "Penalizer", "Model"},
         {"l1_ratio", "float", "0.0", "The part of the penalizer that is L1: 0 = all L2 (as before), 1 = all L1. The L1 part sets weak features' coefficients to exactly 0; they read 0 in Coefficients, with no standard error, z or p-value.", {}, "0.0-1.0", "L1 share", "Model"},
         {"ties", "enum", "efron", "Tied event times: Efron (lifelines' and R's default) or Breslow (the Cox Loss's); the same when no two events share a time", {"efron", "breslow"}, "", "Ties", "Model"},
         {"max_iter", "int", "100", "Most Newton-Raphson steps; a fit that stops here before Tolerance is marked not converged on the outcome line, with the likely reason (a feature that separates the events: raise the penalizer)", {}, "", "Maximum iterations", "Model"},
         {"tol", "float", "1e-9", "Converged when Newton's full step changes no standardised coefficient by this much", {}, "", "Tolerance", "Model"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::RegressionModelPredictor, NodeCategory::Analytics, "Regression Model Predictor", ICON_FA_FILE_IMPORT,
        {"regression", "model", "predict", "inference", "artifact", "classic ml"}, 0, false, "Fitted regression inference",
        "Applies a fitted Linear or Polynomial Regression model to compatible numeric table columns.", "",
        {{"Data", PinType::Dataset, true, "Input table containing the artifact's predictor columns"},
         {"Model", PinType::Parameters, true, "Fitted regression artifact from a regression node"}},
        {{"Predictions", PinType::Dataset, true, "Input table plus a Float32 prediction column"}},
        {{"prediction_col", "string", "prediction", "Name of the appended prediction column; it must be a new one, so two model steps in a row need two names", {}, "", "Prediction column", "Output"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ClassicModelPredictor, NodeCategory::Analytics, "Classic Model Predictor", ICON_FA_FILE_IMPORT,
        {"classic", "model", "predict", "predictor", "inference", "artifact", "classic ml", "naive bayes", "knn",
         "logistic", "svm", "cox", "saved"}, 0, false, "Fitted classic ML model inference",
        "Applies a fitted Naive Bayes, KNN, Logistic Regression, SVM Classifier, SVM Regressor or Cox model to a table "
        "and appends a prediction column (a Cox model's: the risk, its log partial hazard). The model comes from the Model input, or from a saved model file when the Model "
        "input is not connected. Feature columns are matched by the names the model was fitted on.", "",
        {{"Data", PinType::Dataset, true, "Input table with the model's feature columns"},
         {"Model", PinType::Parameters, false, "Fitted model from a classic ML node; when connected it is used instead of the saved model file"}},
        {{"Predictions", PinType::Dataset, true, "Input table plus prediction column"}},
        {{"model_path", "file", "", "Saved classic model (.cyxclassic.json) to use when the Model input is not connected", {}, "*.cyxclassic.json;*.json", "Saved model", "Artifact"},
         {"prediction_col", "string", "prediction", "Name of the appended prediction column; it must be a new one, so two model steps in a row need two names", {}, "", "Prediction column", "Output"},
         {"probability_columns", "bool", "false", "Also append one probability column per class, named <prediction column>_p_<class> (for ROC and precision-recall)", {}, "", "Probability columns", "Output"}},
        NodeImplementationStatus::Implemented});

    // A blend of several model steps' predictions (TOFIX274 274.4a): an SQL
    // step that learns nothing.
    ParameterDefinition combine_by{"method", "enum", "rank_average",
        "Rank average: each column's rank inside its group, scaled to 0 .. 1, then the weighted mean of the ranks, "
        "rounded to 12 decimals so that equal rank sums are ties. "
        "Mean: the weighted mean of the columns as they are, for predictions on one scale; the group column is not used.",
        {"rank_average", "mean"}, "", "Combine by", "Method", false, false};
    combine_by.enum_labels = {"rank average", "mean"};
    RegisterNode({NodeType::CombinePredictions, NodeCategory::Analytics, "Combine Predictions", ICON_FA_CHART_LINE,
        {"combine", "blend", "ensemble", "rank average", "mean", "prediction", "risk", "score", "time to event"}, 0, false,
        "Blends several prediction columns into one",
        "Blends the prediction columns earlier model steps added (a risk, a score) into one new column, higher = the "
        "event sooner. Rank average (the default) ranks each column, ties taking their average rank, divides the rank "
        "by the rows with a value (0 .. 1, as pandas' rank(pct=True)), and writes the weighted mean of the ranks, "
        "rounded to 12 decimals: rows whose rank sums are equal get the same value, a tie. With "
        "Rank inside each set, the ranks are taken inside each value of that column. Mean writes the weighted mean of "
        "the columns as they are, not rounded. A column listed in Lower means sooner (a predicted time) is turned round first. "
        "Weights are scaled to sum to 1. A row has no value when one of its prediction columns has none (empty or "
        "NaN), or when its group value is empty. Rows keep their order and every input column passes through. The "
        "step learns nothing: it ranks every row of a group, whatever part of a Data Split it is in. The new column "
        "is marked as a model output, so a later step that picks its features itself leaves it out. Train > "
        "Cross-validate scores a graph that trains nothing and whose Data Split's rows come through this node by the "
        "combined column: each fold fits the model steps behind it on its own training rows. They must learn the same "
        "thing: risks of the same time and event columns (scored by the C-index), or numbers of the same target with "
        "Combine by set to mean (MAE, RMSE and R-squared).", "",
        {{"Data", PinType::Dataset, true, "Input table with the prediction columns"}},
        {{"Combined", PinType::Dataset, true, "Input table plus the combined column"}},
        {{"columns", "string", "", "The columns to blend, comma-separated: each one a risk or score an earlier model step added.", {}, "", "Prediction columns", "Columns", true, false},
         {"lower_is_sooner", "string", "", "Those of the prediction columns where a lower value means the event sooner (a predicted time, say), comma-separated. They are turned round before blending. Empty = higher means sooner in every column.", {}, "", "Lower means sooner", "Columns", false, false},
         {"weights", "string", "", "One weight per prediction column, comma-separated, in the same order. Empty = equal weights.", {}, "", "Weights", "Columns", false, false},
         {"group_col", "string", "", "A column whose values split the rows into groups: ranks are taken inside each group. Empty = one ranking of all rows.", {}, "", "Rank inside each", "Columns", false, false},
         combine_by,
         {"output_col", "string", "combined", "Name of the column the blend is written to. Higher = the event sooner.", {}, "", "Combined column", "Output", false, false}},
        NodeImplementationStatus::Implemented});
}

void NodeMetadataRegistry::InitializeEvaluationNodes() {
    // Model Evaluation. Their tables are results to look at: an output need not
    // be read further (an unread required output fails Compile and blocks Train).
    RegisterNode({NodeType::ConfusionMatrixNode, NodeCategory::Analytics, "Confusion Matrix", ICON_FA_TABLE_CELLS,
        {"confusion", "matrix", "evaluation"}, 0, false, "Count actual/predicted label pairs",
        "Emits observed label pairs with raw counts and values normalized by actual label, predicted label, or all valid rows.", "",
        {{"Data", PinType::Dataset, true, "Input table"}},
        {{"Matrix", PinType::Dataset, false, "Observed actual/predicted pairs with count and value"}},
        {{"actual_col", "string", "", "Actual label column", {}, "", "", "", true, false},
         {"predicted_col", "string", "", "Predicted label column", {}, "", "", "", true, false},
         {"normalize", "enum", "none", "none=count; true=by actual; pred=by predicted; all=by all rows", {"none", "true", "pred", "all"}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ROCCurveNode, NodeCategory::Analytics, "ROC Curve", ICON_FA_CHART_AREA,
        {"roc", "auc", "curve"}, 0, false, "ROC curve and AUC",
        "Computes ROC curve points and AUC from binary labels and prediction scores.", "",
        {{"Data", PinType::Dataset, true, "Input table"}},
        {{"Curve", PinType::Dataset, false, "Threshold, FPR, TPR, and AUC table"}},
        {{"actual_col", "string", "", "Binary actual label column", {}, "", "", "", true, false},
         {"score_col", "string", "", "Numeric positive-class score column", {}, "", "", "", true, false},
         {"positive_label", "string", "1", "Positive class label", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::PRCurveNode, NodeCategory::Analytics, "Precision-Recall Curve", ICON_FA_CHART_AREA,
        {"precision", "recall", "pr", "average precision"}, 0, false, "Precision-recall curve",
        "Computes precision-recall curve points and average precision from binary labels and prediction scores.", "",
        {{"Data", PinType::Dataset, true, "Input table"}},
        {{"Curve", PinType::Dataset, false, "Threshold, precision, recall, and average-precision table"}},
        {{"actual_col", "string", "", "Binary actual label column", {}, "", "", "", true, false},
         {"score_col", "string", "", "Numeric positive-class score column", {}, "", "", "", true, false},
         {"positive_label", "string", "1", "Positive class label", {}, ""}},
        NodeImplementationStatus::Implemented});

    // TOFIX129 D4: the settings of Results > Learning curve / Cross-validation on
    // the data path (Train passes through them; Train > Learning curve /
    // Cross-validate read them); the second pin is the last run's table.
    RegisterNode({NodeType::LearningCurvesNode, NodeCategory::Analytics, "Learning Curves", ICON_FA_CHART_LINE,
        {"learning", "curves", "training", "rows"}, 0, false, "Train on shares of the rows: does more data help?",
        "Holds the settings of Train > Learning curve: the graph is trained on shares of each fold's training rows and "
        "scored on those rows and on the fold. The data steps before the Data Split run again in each fold and learn "
        "from its training rows only. Data passes through unchanged, so Train trains as usual; Results' table is "
        "the second output after a run.", "",
        {{"Data", PinType::Dataset, true, "Data"}},
        {{"Data", PinType::Dataset, true, "The same data, for the rest of the graph"},
         {"Results", PinType::Dataset, false, "The last run: one row per training (fold, share, rows, scores)"}},
        {{"folds", "int", "5", "Folds, 2 to 20", {}, ""},
         {"seed", "int", "42", "Seed for the folds and the subsets", {}, ""},
         {"train_sizes", "string", "10%, 25%, 50%, 75%, 100%", "Shares of each fold's training rows", {}, ""},
         {"results_table", "string", "learning_curve_results", "Name the last run's table is published under", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::CrossValidationNode, NodeCategory::Analytics, "Cross-Validation", ICON_FA_ROTATE,
        {"cross", "validation", "cv", "folds"}, 0, false, "Train once per fold; score each fold once",
        "Holds the settings of Train > Cross-validate: the graph is trained once per fold with fresh weights and scored "
        "on the fold it did not see. The data steps before the Data Split run again in each fold and learn from its "
        "training rows only, so the fold never shapes them. A time-to-event graph (Cox Loss) is scored by each fold's "
        "C-index, with the best epoch picked on a validation part of its training rows. A graph with no loss whose "
        "Data Split's rows come through a model step (Cox Model, Gradient Boosting, Random Forest, Decision Tree, or a "
        "Combine Predictions of such steps) trains nothing: each fold fits the model steps on its training rows and is "
        "scored by their answer on the rows it holds out: the C-index of a risk, the accuracy and macro F1 of a class, "
        "the MAE, RMSE and R-squared of a number (no epochs, no validation part, no loss). Repeats draw new folds "
        "and train them all again. Data passes through unchanged, so Train trains as usual; the fold table is the "
        "second output after a run.", "",
        {{"Data", PinType::Dataset, true, "Data"}},
        {{"Data", PinType::Dataset, true, "The same data, for the rest of the graph"},
         {"Results", PinType::Dataset, false,
          "The last run: one row per training (repeat, fold, rows, scores; time to event: events, best epoch, C-index)"}},
        {{"folds", "int", "5", "Folds, 2 to 20", {}, ""},
         {"repeats", "int", "1",
          "Repeats, 1 to 10: each draws new folds (the next seed) and trains every fold again, so the mean leans less on "
          "one draw of the folds. Folds x repeats trainings in all.", {}, ""},
         {"stratified", "bool", "true",
          "Keep each fold's class shares; for a time-to-event graph, its share of events (stratified by the event column). "
          "In a graph that fits a model step and whose data steps make the class or event column, by the Data Input's "
          "own Label or Event column, and not stratified when it names none. Numbers have no shares to keep.",
          {}, ""},
         {"validation_part", "enum", "auto",
          "Carve a validation part from each fold's training rows (the Data Split's validation share of its training "
          "and validation rows) that picks the best epoch and drives early stopping; the fold is scored with that "
          "epoch's weights. A time-to-event graph's part keeps the event share even with stratified off. auto: on for "
          "a time-to-event graph (its best epoch by validation C-index), off for others (they train for their epochs). "
          "A graph that trains nothing (it fits a Cox Model, trees or a blend) has no epochs and no validation part.",
          {"auto", "on", "off"}, ""},
         {"by_strata", "bool", "true",
          "Time to event: score each C-index inside the groups of a strata column (Strata column, else the Cox Loss's), "
          "then average them. Off: one C-index over all the rows.", {}, "", "By strata"},
         {"strata_column", "column", "",
          "Time to event, with By strata on: the column whose groups each C-index is scored inside, then averaged, "
          "with one score per group in the table. Empty: the Cox Loss's strata column (none for a graph that trains "
          "nothing). A graph that fits classes or numbers has no C-index, so a column named here is refused.",
          {}, "", "Strata column"},
         {"seed", "int", "42", "Seed for the folds (repeat n uses seed + n - 1).", {}, ""},
         {"results_table", "string", "cross_validation_results", "Name the last run's table is published under", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::FeatureImportanceNode, NodeCategory::Analytics, "Feature Importance", ICON_FA_RANKING_STAR,
        {"feature", "importance", "selection"}, 0, false, "Feature importance analysis",
        "Compute and visualize feature importances from tree-based models.", "",
        {{"Model", PinType::Parameters, true, "Trained tree model"}},
        {{"Importances", PinType::Dataset, true, "Feature importance scores"}},
        {{"method", "enum", "impurity", "Importance method", {"impurity", "permutation"}, ""}},
        NodeImplementationStatus::Template, "UI-only"});

    RegisterNode({NodeType::RegressionMetricsNode, NodeCategory::Analytics, "Regression Metrics", ICON_FA_CHART_SIMPLE,
        {"regression", "metrics", "mse", "rmse", "mae", "r2"}, 0, false, "Regression metrics",
        "Computes regression metrics from numeric actual and predicted columns.", "",
        {{"Data", PinType::Dataset, true, "Input table"}},
        {{"Metrics", PinType::Dataset, false, "Metric/value table"}},
        {{"actual_col", "string", "", "Numeric actual value column", {}, "", "", "", true, false},
         {"predicted_col", "string", "", "Numeric predicted value column", {}, "", "", "", true, false},
         {"metrics", "string", "mse,rmse,mae,r2", "Comma-separated: mse, rmse, mae, r2, count", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ClassificationMetricsNode, NodeCategory::Analytics, "Classification Metrics", ICON_FA_CHART_SIMPLE,
        {"classification", "metrics", "accuracy", "precision", "recall", "f1", "macro", "weighted"}, 0, false,
        "Classification metrics",
        "Computes accuracy, macro precision/recall/F1, weighted F1, and count from actual and predicted label columns.", "",
        {{"Data", PinType::Dataset, true, "Input table"}},
        {{"Metrics", PinType::Dataset, false, "Metric/value table"}},
        {{"actual_col", "string", "", "Actual label column", {}, "", "", "", true, false},
         {"predicted_col", "string", "", "Predicted label column", {}, "", "", "", true, false},
         {"metrics", "string", "accuracy,precision,recall,f1,weighted_f1,count", "Comma-separated: accuracy, precision, recall, f1, weighted_f1, count, class_count", {}, ""}},
        NodeImplementationStatus::Implemented});

    // A kept test (TOFIX157): reads a test's per-row table (test_predictions,
    // or a copy kept with Data Studio > Results > Keep as node) and gives the
    // Results > Test's figures as tables.
    RegisterNode({NodeType::TestEvaluationNode, NodeCategory::Analytics, "Test Evaluation", ICON_FA_TABLE_CELLS,
        {"test", "evaluation", "kept", "confusion", "metrics", "accuracy", "mae", "worst rows"}, 0, false,
        "A test's results as tables",
        "Reads a test's per-row predictions (the test_predictions table, or a test kept as a file) and gives its "
        "metrics, confusion counts, per-class precision / recall / F1 and worst rows, the same figures as Data Studio > Results > Test.", "",
        {{"Data", PinType::Dataset, true, "A test's per-row predictions (true_class / predicted_class, or true_value / predicted_value)"}},
        // Results to look at: none must be read further (an unread required
        // output fails Compile and so blocks Train).
        {{"Metrics", PinType::Dataset, false, "metric / value: accuracy, macro and weighted F1, AUC, or MAE, RMSE, bias; loss, rows"},
         {"Confusion", PinType::Dataset, false, "true / predicted / count (a classifier)"},
         {"Per class", PinType::Dataset, false, "class / rows / precision / recall / f1 (a classifier)"},
         {"Worst rows", PinType::Dataset, false, "The most confident mistakes, or the largest errors, by dataset row"}},
        {{"worst_rows", "int", "20", "How many worst rows to keep", {}, "1-10000"}},
        NodeImplementationStatus::Implemented});
}

void NodeMetadataRegistry::InitializePreprocessingNodes() {
    // Preprocessing (Phase 4)
    RegisterNode({NodeType::StandardScaler, NodeCategory::Preprocessing, "Standard Scaler", ICON_FA_SCALE_BALANCED,
        {"standardize", "zscore", "scaler"}, 0, false, "Z-score standardization",
        "Transforms features to have mean=0 and std=1.", "",
        {{"Data", PinType::Dataset, true, "Input data"}},
        {{"Scaled", PinType::Dataset, true, "Standardized data"},
         {"State", PinType::State, false, "The fitted values (mean and scale of each column)"}},
        {{"columns", "string", "", "Columns to scale (empty = numeric auto-detect, except the columns earlier model steps added)", {}, ""},
           {"label_col", "string", "", "Label column to exclude", {}, ""},
           {"exclude_columns", "string", "", "Additional columns to exclude from numeric auto-detect (comma-separated)", {}, ""},
         {"with_mean", "bool", "true", "Center data", {}, ""},
         {"with_std", "bool", "true", "Scale to unit variance", {}, ""},
         {"transform_role", "enum", "features", "Declare whether this scaler transforms features or continuous regression targets", {"features", "regression_target"}, "", "Transform role", "Training semantics"},
         {"operation_mode", "enum", "fit_transform", "Fit + Transform fits on these rows and hands the fitted values on its State output. Transform Only applies values fitted elsewhere (a linked State, or a state file) and never fits", {"fit_transform", "transform_only"}, "", "Mode", ""},
         {"state_path", "file", "", "Transform Only without a linked State: fitted values saved by another project or an earlier run (.cyxstate.json)", {}, "*.cyxstate.json", "State file", "Fitted state"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::MinMaxScaler, NodeCategory::Preprocessing, "MinMax Scaler", ICON_FA_ARROWS_LEFT_RIGHT,
        {"minmax", "normalize", "scaler"}, 0, false, "Min-Max normalization",
        "Scales features to [0, 1] or custom range.", "",
        {{"Data", PinType::Dataset, true, "Input data"}},
        {{"Scaled", PinType::Dataset, true, "Normalized data"},
         {"State", PinType::State, false, "The fitted values (minimum and maximum of each column)"}},
        {{"columns", "string", "", "Columns to scale (empty = numeric auto-detect, except the columns earlier model steps added)", {}, ""},
         {"label_col", "string", "", "Label column to exclude", {}, ""},
         {"exclude_columns", "string", "", "Additional columns to exclude from numeric auto-detect (comma-separated)", {}, ""},
         {"min", "float", "0.0", "Target range minimum", {}, ""},
         {"max", "float", "1.0", "Target range maximum", {}, ""},
         {"operation_mode", "enum", "fit_transform", "Fit + Transform fits on these rows and hands the fitted values on its State output. Transform Only applies values fitted elsewhere (a linked State, or a state file) and never fits", {"fit_transform", "transform_only"}, "", "Mode", ""},
         {"state_path", "file", "", "Transform Only without a linked State: fitted values saved by another project or an earlier run (.cyxstate.json)", {}, "*.cyxstate.json", "State file", "Fitted state"}},
        NodeImplementationStatus::Implemented});

    // (TrainTestSplit registration removed â€” use NodeType::DataSplit, which
    //  supports 3-way train/val/test split and is the single source of truth
    //  for dataset partitioning. See node_editor_add_search.cpp for its entry.)

    RegisterNode({NodeType::RobustScaler, NodeCategory::Preprocessing, "Robust Scaler", ICON_FA_SCALE_BALANCED,
        {"robust", "scaler", "median", "iqr"}, 0, false, "Robust scaling",
        "Scales numeric columns using median and interquartile range.", "",
        {{"Data", PinType::Dataset, true, "Input data"}},
        {{"Scaled", PinType::Dataset, true, "Scaled data"},
         {"State", PinType::State, false, "The fitted values (median and interquartile range of each column)"}},
        {{"columns", "string", "", "Columns to scale (empty = numeric auto-detect, except the columns earlier model steps added)", {}, ""},
         {"label_col", "string", "", "Label column to exclude", {}, ""},
         {"exclude_columns", "string", "", "Additional columns to exclude from numeric auto-detect (comma-separated)", {}, ""},
         {"with_centering", "bool", "true", "Subtract median", {}, ""},
         {"with_scaling", "bool", "true", "Scale by IQR", {}, ""},
         {"quantile_min", "float", "25", "Lower quantile", {}, "0-100"},
         {"quantile_max", "float", "75", "Upper quantile", {}, "0-100"},
         {"operation_mode", "enum", "fit_transform", "Fit + Transform fits on these rows and hands the fitted values on its State output. Transform Only applies values fitted elsewhere (a linked State, or a state file) and never fits", {"fit_transform", "transform_only"}, "", "Mode", ""},
         {"state_path", "file", "", "Transform Only without a linked State: fitted values saved by another project or an earlier run (.cyxstate.json)", {}, "*.cyxstate.json", "State file", "Fitted state"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::MaxAbsScaler, NodeCategory::Preprocessing, "Max-Abs Scaler", ICON_FA_SCALE_BALANCED,
        {"maxabs", "scaler", "sparse"}, 0, false, "Max-abs scaling",
        "Divides each column by its largest absolute value, into -1 .. 1; zeros stay zero (sparse data).", "",
        {{"Data", PinType::Dataset, true, "Input data"}},
        {{"Scaled", PinType::Dataset, true, "Scaled data"},
         {"State", PinType::State, false, "The fitted values (largest absolute value of each column)"}},
        {{"columns", "string", "", "Columns to transform (empty = numeric auto-detect, except the columns earlier model steps added)", {}, ""},
         {"label_col", "string", "", "Label column to exclude", {}, ""},
         {"exclude_columns", "string", "", "Additional columns to exclude from numeric auto-detect (comma-separated)", {}, ""},
         {"operation_mode", "enum", "fit_transform", "Fit + Transform fits on these rows and hands the fitted values on its State output. Transform Only applies values fitted elsewhere (a linked State, or a state file) and never fits", {"fit_transform", "transform_only"}, "", "Mode", ""},
         {"state_path", "file", "", "Transform Only without a linked State: fitted values saved by another project or an earlier run (.cyxstate.json)", {}, "*.cyxstate.json", "State file", "Fitted state"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::QuantileTransform, NodeCategory::Preprocessing, "Quantile Transform", ICON_FA_CHART_AREA,
        {"quantile", "rank", "uniform", "normal", "gaussian"}, 0, false, "Quantile transform",
        "Maps each column through its quantiles onto a uniform 0 .. 1 or a normal shape (changes the shape; outliers are pulled in).", "",
        {{"Data", PinType::Dataset, true, "Input data"}},
        {{"Transformed", PinType::Dataset, true, "Transformed data"},
         {"State", PinType::State, false, "The fitted values (quantiles of each column)"}},
        {{"columns", "string", "", "Columns to transform (empty = numeric auto-detect, except the columns earlier model steps added)", {}, ""},
         {"label_col", "string", "", "Label column to exclude", {}, ""},
         {"exclude_columns", "string", "", "Additional columns to exclude from numeric auto-detect (comma-separated)", {}, ""},
         {"output_distribution", "enum", "uniform", "Shape of the output", {"uniform", "normal"}, ""},
         {"n_quantiles", "int", "1000", "How many quantiles to fit (at most the number of values)", {}, "2-100000"},
         {"operation_mode", "enum", "fit_transform", "Fit + Transform fits on these rows and hands the fitted values on its State output. Transform Only applies values fitted elsewhere (a linked State, or a state file) and never fits", {"fit_transform", "transform_only"}, "", "Mode", ""},
         {"state_path", "file", "", "Transform Only without a linked State: fitted values saved by another project or an earlier run (.cyxstate.json)", {}, "*.cyxstate.json", "State file", "Fitted state"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::PowerTransform, NodeCategory::Preprocessing, "Power Transform", ICON_FA_SUPERSCRIPT,
        {"power", "box-cox", "boxcox", "yeo-johnson", "skew", "normalize shape"}, 0, false, "Box-Cox / Yeo-Johnson",
        "Reduces skew with a power transform per column: Box-Cox (values above 0) or Yeo-Johnson (any values), lambda found by maximum likelihood or typed.", "",
        {{"Data", PinType::Dataset, true, "Input data"}},
        {{"Transformed", PinType::Dataset, true, "Transformed data"},
         {"State", PinType::State, false, "The fitted values (lambda of each column)"}},
        {{"columns", "string", "", "Columns to transform (empty = numeric auto-detect, except the columns earlier model steps added)", {}, ""},
         {"label_col", "string", "", "Label column to exclude", {}, ""},
         {"exclude_columns", "string", "", "Additional columns to exclude from numeric auto-detect (comma-separated)", {}, ""},
         {"family", "enum", "yeo-johnson", "Box-Cox needs values above 0; Yeo-Johnson takes any value", {"box-cox", "yeo-johnson"}, ""},
         {"lambda_mode", "enum", "auto", "Find the best lambda per column, or use the one typed", {"auto", "fixed"}, ""},
         {"lambda", "float", "0", "Lambda when typed (0 = log for Box-Cox)", {}, "-10-10"},
         {"operation_mode", "enum", "fit_transform", "Fit + Transform fits on these rows and hands the fitted values on its State output. Transform Only applies values fitted elsewhere (a linked State, or a state file) and never fits", {"fit_transform", "transform_only"}, "", "Mode", ""},
         {"state_path", "file", "", "Transform Only without a linked State: fitted values saved by another project or an earlier run (.cyxstate.json)", {}, "*.cyxstate.json", "State file", "Fitted state"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::LabelEncoder, NodeCategory::Preprocessing, "Label Encoder", ICON_FA_TAG,
        {"label", "encoder", "categorical"}, 0, false, "Encode one categorical column",
        "Replaces one string column with stable int32 category codes.", "",
        {{"Data", PinType::Dataset, true, "Input data"}},
        {{"Encoded", PinType::Dataset, true, "Encoded data"}},
        {{"column", "string", "", "String column to encode", {}, "", "", "", true}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::OrdinalEncoder, NodeCategory::Preprocessing, "Ordinal Encoder", ICON_FA_LIST_OL,
        {"ordinal", "encoder", "categorical"}, 0, false, "Encode categorical columns",
        "Replaces one or more string columns with alphabetical int32 category codes.", "",
        {{"Data", PinType::Dataset, true, "Input data"}},
        {{"Encoded", PinType::Dataset, true, "Encoded data"}},
        {{"columns", "string", "", "Comma-separated string columns to encode", {}, "", "", "", true},
         {"categories", "enum", "auto", "Category ordering (auto only in v1)", {"auto"}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TargetEncoder, NodeCategory::Preprocessing, "Target Encoder", ICON_FA_PERCENT,
        {"target", "encoder", "categorical", "mean"}, 0, false, "Target mean encoding",
        "Replaces categorical columns with smoothed target means.", "",
        {{"Data", PinType::Dataset, true, "Input data"}},
        {{"Encoded", PinType::Dataset, true, "Encoded data"}},
        {{"columns", "string", "", "Comma-separated categorical columns to encode", {}, "", "", "", true},
         {"target_col", "string", "", "Numeric target column used to compute category means", {}, "", "", "", true},
         {"smoothing", "float", "1.0", "Smoothing pseudo-count", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::OutlierDetector, NodeCategory::Preprocessing, "Outlier Detector", ICON_FA_FILTER,
        {"outlier", "iqr", "zscore", "modified z", "clip", "drop", "detect"}, 0, false, "Flag, clip or drop numeric outliers",
        "Learns each column's bounds (IQR, Z-score or Modified Z) from the Train rows, then flags the rows outside them "
        "in an is_outlier column, clips the values into the bounds, or drops those rows.", "",
        {{"Data", PinType::Dataset, true, "Input data"}},
        {{"Result", PinType::Dataset, true, "Input data flagged, clipped or without its outlier rows"}},
        {{"columns", "string", "all", "Columns to inspect (all = numeric auto-detect, except the columns earlier model steps added)", {}, ""},
         {"label_col", "string", "", "Label column to exclude", {}, ""},
         {"method", "dropdown", "iqr", "Rule: IQR fences, Z-score, or Modified Z (median and MAD)", {"iqr", "zscore", "modified_z"}, ""},
         {"threshold", "float", "1.5", "The rule's factor: IQR multiple (1.5), z (3), modified z (3.5)", {}, ""},
         {"action", "dropdown", "flag", "flag adds is_outlier; clip clamps the values into the bounds; remove drops the rows", {"flag", "clip", "remove"}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::DataProfiler, NodeCategory::Analytics, "Data Profiler", ICON_FA_MAGNIFYING_GLASS_CHART,
        {"profiler", "eda", "exploration"}, 0, false, "Comprehensive data profiling",
        "Generate detailed data quality report: types, missing, distributions, correlations.", "",
        {{"Data", PinType::Dataset, true, "Input dataset"}},
        {{"Report", PinType::Dataset, true, "Profiling report"}},
        {},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::DataValidator, NodeCategory::Analytics, "Data Validator", ICON_FA_CHECK_DOUBLE,
        {"validate", "schema", "quality", "rules"}, 0, false, "Data validation report",
        "Validates required, not-null, and unique column constraints and emits an issue report.", "",
        {{"Data", PinType::Dataset, true, "Input dataset"}},
        {{"Issues", PinType::Dataset, true, "Validation issues"}},
        {{"required_columns", "string", "", "Comma-separated required columns", {}, ""},
         {"not_null_columns", "string", "", "Columns that cannot contain nulls", {}, ""},
         {"unique_columns", "string", "", "Columns that must be unique", {}, ""}},
        NodeImplementationStatus::Implemented});
}

// =============================================================================
// ML Layer Nodes
// =============================================================================
void NodeMetadataRegistry::InitializeLayerNodes() {
    RegisterNode({NodeType::Dense, NodeCategory::Layers, "Dense", ICON_FA_LAYER_GROUP,
        {"dense", "linear", "fc"}, 0, false,
        "Linear projection over the final input dimension",
        "Maps input features to a configurable output width. Add a separate "
        "activation node when nonlinear behavior is required. In training on a "
        "CUDA GPU with the NVIDIA provider, Dense layers that follow each other "
        "(with the activation after each) run as one fused call, up to the size "
        "the fused kernels are faster for (Verify measures it on your GPU); "
        "Compile says which do and why the others do not.",
        "",
        {{"Input", PinType::Tensor, true,
          "Input features [batch, in_features]. Flatten higher-rank inputs first."}},
        {{"Output", PinType::Tensor, true,
          "Linear projection [batch, units]."}},
        {{"units", "int", "64", "Number of output features. Up to 512 (and an input up to 1,024 wide) "
          "for the fused Dense chains on CUDA; a wider layer runs on ArrayFire", {}, "1-1048576",
          "Output Units", "Layer", true, false}},
        NodeImplementationStatus::Implemented});

    {
        ParameterDefinition classes{kCosineClassesParameter, "enum", "train",
                                    "How many classes the layer has. One for each Train class: counted from the Train "
                                    "part when the graph compiles, so a new recording folder or another split needs no "
                                    "change here. Typed: a number you set",
                                    {"train", kCosineClassesTyped}, "", "Classes", "Layer", false, false};
        classes.enum_labels = {"One for each Train class", "Typed"};
        ParameterDefinition count{kCosineClassCountParameter, "int", "2",
                                  "How many classes, typed. It has to be the number of Train classes",
                                  {}, "2-1048576", "Number of classes", "Layer", false, false};
        ParameterDefinition scale{kCosineScaleParameter, "float", "30.0",
                                  "How sharp the choice between classes is. 30 is usual. An Angular Margin Loss after "
                                  "this layer reads the scale from here",
                                  {}, "0.000001-1000000", "Scale", "Layer", false, false};
        RegisterNode({NodeType::CosineDense, NodeCategory::Layers, "Cosine Dense", ICON_FA_COMPASS_DRAFTING,
            {"cosine", "dense", "speaker", "voice", "classes", "angular", "margin", "arcface", "aam", "normalized",
             "embedding"}, 0, false,
            "How well the direction of its input fits each class, times a scale",
            "output c = scale x cos(x, w_c): the input and each class's weights are scaled to length 1 first, so how "
            "large the input is does not count, only its direction. No bias. The Softmax of the output is each class's "
            "share, as after a Dense, so Cross Entropy Loss, Test and Run Test read it as they do a Dense. Put it "
            "last in training, before an Angular Margin Loss; comparing two recordings uses the layer before it.",
            "... -> Dense(192) -> Cosine Dense -> Angular Margin Loss",
            {{"Input", PinType::Tensor, true, "[features] per row: the embedding, usually a Dense's output"}},
            {{"Output", PinType::Tensor, true, "[classes] per row: scale x cosine, from -scale to scale"}},
            {classes, count, scale}, NodeImplementationStatus::Implemented});
    }

    {
        ParameterDefinition form{kPairFormParameter, "enum",
                                 kPairFormWords[static_cast<size_t>(PairedEmbeddingsSettings{}.form)],
                                 "How a pair is told from the others. Sigmoid (SigLIP): each pair matches or not on its own, "
                                 "with a learned bias. Softmax (CLIP): each row picks its partner among all the rows of the "
                                 "batch, in both directions; it gains more from large batches. The Matching Pairs Loss after "
                                 "this layer takes the form from here",
                                 {kPairFormWords.begin(), kPairFormWords.end()}, "", "Form", "Layer", false, false};
        form.enum_labels = {"Softmax", "Sigmoid"};
        ParameterDefinition scale{kPairStartScaleParameter, "float", "10.0",
                                  "The scale training starts from. It says how sharply the best partner is told from the "
                                  "others, and it is learned; it never goes above 100. Usual: 10 for Sigmoid, 14.29 "
                                  "(1 / 0.07) for Softmax",
                                  {}, "0.000001-100", "Start scale", "Layer", false, false};
        ParameterDefinition bias{kPairStartBiasParameter, "float", "-10.0",
                                 "The bias training starts from, for Sigmoid only; it is learned. A batch has far more "
                                 "wrong pairs than right ones, so the usual start of -10 says no to every pair",
                                 {}, "", "Start bias", "Layer", false, false};
        RegisterNode({NodeType::PairedEmbeddings, NodeCategory::Layers, "Paired Embeddings", ICON_FA_LINK,
            {"paired", "embeddings", "pairs", "two encoders", "contrastive", "clip", "siglip", "clap", "temperature",
             "scale", "matching", "search"}, 0, false,
            "Ends two encoders, so that a Matching Pairs Loss can compare every row of one with every row of the other",
            "Scales each row of A and of B to length 1, so only its direction counts, and holds the learned scale of "
            "their scores: score = scale x cos(A, B), plus a learned bias in the Sigmoid form. Weight decay and a "
            "regularization node leave the scale and the bias alone. Both sides leave "
            "together by one output, which only a Matching Pairs Loss reads. A and B need the same size: end both "
            "encoders with a Dense of that size. Each side has to be made from its own part of the row (the text, the "
            "audio); a part that reaches both would give the answer away.",
            "text -> Embedding -> GRU -> Dense(128) -> A; audio -> Mel Spectrogram -> GRU -> Dense(128) -> B; Paired "
            "Embeddings -> Matching Pairs Loss",
            {{"A", PinType::Tensor, true, "[numbers] per row: what the first encoder makes of its part, usually a Dense's "
                                          "output"},
             {"B", PinType::Tensor, true, "[numbers] per row, as many as A: what the second encoder makes of its part"}},
            {{"Pairs", PinType::Tensor, true, "[2, numbers] per row, A's and B's, for a Matching Pairs Loss; one number "
                                              "more in the Sigmoid form"}},
            {form, scale, bias}, NodeImplementationStatus::Implemented});
    }

    RegisterNode({NodeType::Conv2D, NodeCategory::Layers, "Conv2D", ICON_FA_BORDER_ALL,
        {"conv", "convolution", "cnn"}, 0, false,
        "2D convolution over an image feature map",
        "Slides filters x kernel x kernel windows over the [H, W, C] sample; the output has "
        "'filters' channels and, with padding 'same' at stride 1, the same height and width "
        "(PyTorch Conv2d rules). Put an activation node after it. Runs on ArrayFire, or on "
        "the NVIDIA provider on an NVIDIA GPU (CUDA); the shapes on the As compiled card are the training shapes. "
        "Under the Strict + path policy a run on an NVIDIA GPU (CUDA) is refused before it starts when this layer is known not to run on the NVIDIA provider; when its shapes are only known during the run, the run's compute path says at the end whether it did.",
        "Data Input (images) -> Resize -> Conv2D -> ReLU -> MaxPool2D -> Flatten -> Dense -> Output",
        {{"Input", PinType::Tensor, true,
          "Image feature map [H, W, C] per sample (from the Data Input or a spatial layer)."}},
        {{"Output", PinType::Tensor, true,
          "Convolved feature map [H', W', filters]."}},
        {{"filters", "int", "32", "Number of output channels", {}, "1-1048576",
          "Output Channels", "Convolution", true, false},
         {"kernel_size", "int", "3", "Square kernel width and height", {}, "1-1048576",
          "Kernel Size", "Convolution", true, false},
         {"stride", "int", "1", "Spatial step between kernel applications", {}, "1-1048576",
          "Stride", "Convolution", true, false},
         {"padding", "enum", "same", "'same' keeps the size at stride 1 (odd kernels); 'valid' adds none",
          {"same", "valid"}, "", "Padding", "Convolution", true, false},
         {"use_bias", "bool", "true", "Adds a learned value per output channel. Turn it off when a BatchNorm "
          "follows (the BatchNorm's shift does the same job), as torchvision's ResNet and MobileNet do", {}, "",
          "Bias", "Convolution", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Conv1D, NodeCategory::Layers, "Conv1D", ICON_FA_BORDER_ALL,
        {"conv", "convolution", "1d", "sequence"}, 0, false,
        "1-D convolution over a sequence: [L, C] -> [L_out, filters]",
        "torch.nn.Conv1d on [N, C, L]: L_out = floor((L + 2p - dilation (kernel_size - 1) - 1) / stride) + 1. "
        "First in the model it reads the input rows as channel-major sequences (time-series windows: one "
        "channel per feature; audio features: one channel per frequency bin; table rows: one channel); after "
        "a layer that gives steps (an Embedding, a Transformer Encoder, an LSTM that returns its sequences) it "
        "convolves over them with one channel per feature. Dilation spaces "
        "the taps (TCN, x-vector / TDNN layers); groups splits the channels (groups = input channels is a "
        "depthwise convolution, and a Conv1D with kernel 1 after it makes it depthwise-separable). When the "
        "batch carries each row's length (Whole clip audio, padded token rows) a row reads only its own steps "
        "(the padding is read as zeros, as torch pads the row alone) and its outputs after its own are 0. An LSTM, "
        "GRU, RNN, attention, Layer Norm, Time Distributed or Length Regulator can read its steps; a Dense needs "
        "a Flatten or Global Avg / Max Pool first. A layer that needs every step (a Length Regulator, a loss with "
        "a target per step) needs padding 'same' and stride 1. In a graph that branches (Add, "
        "Concatenate, Split, Cross Attention) each branch has its own kernels and strides (kernels 3, 4 and 5 over "
        "one text, a residual Add); an Add, Multiply, Average or Concatenate with dim 2 needs its branches to keep "
        "the same steps of every row, or Compile refuses it and names both. A row shorter than the kernel keeps no "
        "step with padding 'valid': Global Max Pool, Global Avg Pool's mean and an LSTM, GRU or RNN then give 0 for it. The kernel "
        "reads the steps after each one too: Compile warns when the targets are the next tokens. Runs on the run's "
        "device.",
        "MFCC -> Normalize -> Conv1D (dilation 2) -> ReLU -> Global Avg Pool (Mean + std) -> Dense",
        {{"Input", PinType::Tensor, true,
          "[L, C] sequence: the model's input rows, or the steps of any layer that gives them"}},
        {{"Output", PinType::Tensor, true,
          "[L_out, filters] sequence; connect any layer that reads steps, or Flatten or Global Avg / Max Pool "
          "before a Dense"}},
        {{"filters", "int", "32", "Output channels; a multiple of groups", {}, "1-1048576",
          "Output Channels", "Convolution", true, false},
         {"kernel_size", "int", "3", "Kernel width along the sequence", {}, "1-1048576",
          "Kernel Size", "Convolution", true, false},
         {"stride", "int", "1", "Step along the sequence", {}, "1-1048576",
          "Stride", "Convolution", true, false},
         {"padding", "enum", "same", "same: dilation (kernel_size - 1) / 2 zeros each side (odd kernels), "
          "keeps L at stride 1; valid: none, for a kernel of any size, an even one (4) included",
          {"same", "valid"}, "", "Padding", "Convolution", true, false},
         {"dilation", "int", "1", "Steps between the kernel's taps (torch dilation): a kernel of k taps spans "
          "dilation (k - 1) + 1 steps. 1: neighbouring steps. TCN and x-vector / TDNN layers grow it layer by "
          "layer", {}, "1-1048576", "Dilation", "Convolution", false, false},
         {"groups", "int", "1", "Splits the input and output channels into this many groups, each convolved "
          "on its own (torch groups); it must divide both. 1: every output reads every input channel; the "
          "input channels: depthwise (one filter set per channel), then a Conv1D with kernel 1 mixes them "
          "(depthwise-separable)", {}, "1-1048576", "Groups", "Convolution", false, false},
         {"use_bias", "bool", "true", "Adds a learned value per output channel. Turn it off when a BatchNorm "
          "follows (the BatchNorm's shift does the same job), as torchvision's ResNet and MobileNet do", {}, "",
          "Bias", "Convolution", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Conv3D, NodeCategory::Layers, "Conv3D", ICON_FA_BORDER_ALL,
        {"conv", "convolution", "3d", "volume", "voxel", "video"}, 0, false,
        "3D convolution over a volume sample [D, H, W, C]",
        "Slides filters x kernel x kernel x kernel windows over each [D, H, W, C] volume (CT or MRI "
        "scans, voxel grids, short clips with time as depth); the output has 'filters' channels and, "
        "with padding 'same' at stride 1, the same depth, height and width (PyTorch Conv3d rules). "
        "Make it the first model layer, after a Data Input whose shape is [D, H, W, C] (each row holds "
        "the volume channel by channel, torch x.view(N, C, D, H, W)), or after another Conv3D. Put an "
        "activation node after it and end with Flatten before Dense. Runs on ArrayFire.",
        "Data Input (shape [D, H, W, C]) -> Conv3D -> ReLU -> Conv3D -> ReLU -> Flatten -> Dense -> Output",
        {{"Input", PinType::Tensor, true,
          "Volume [D, H, W, C] per sample (the Data Input's shape, or a Conv3D output)."}},
        {{"Output", PinType::Tensor, true,
          "Convolved volume [D', H', W', filters]."}},
        {{"filters", "int", "32", "Number of output channels", {}, "1-1048576",
          "Output Channels", "Convolution", true, false},
         {"kernel_size", "int", "3", "Cubic kernel depth, height and width", {}, "1-1048576",
          "Kernel Size", "Convolution", true, false},
         {"stride", "int", "1", "Step between kernel applications on each axis", {}, "1-1048576",
          "Stride", "Convolution", true, false},
         {"padding", "enum", "same", "'same' keeps the size at stride 1 (odd kernels); 'valid' adds none",
          {"same", "valid"}, "", "Padding", "Convolution", true, false},
         {"use_bias", "bool", "true", "Adds a learned value per output channel. Turn it off when a BatchNorm "
          "follows (the BatchNorm's shift does the same job), as torchvision's ResNet and MobileNet do", {}, "",
          "Bias", "Convolution", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::DepthwiseConv2D, NodeCategory::Layers,
        "Depthwise Conv2D", ICON_FA_BORDER_ALL,
        {"conv", "convolution", "depthwise", "image"}, 0, false,
        "Convolves each channel with its own kernels: [H,W,C] -> [H',W',C x depth_multiplier]",
        "torch.nn.Conv2d(C, C x M, kernel_size, stride, padding, groups=C): output channel c x M + m "
        "convolves input channel c alone, so it has k x k x C x M weights instead of Conv2D's "
        "k x k x C x filters. Follow it with a 1x1 Conv2D (pointwise) for a depthwise separable block.",
        "",
        {{"Input", PinType::Tensor, true, "[H,W,C] feature map"}},
        {{"Output", PinType::Tensor, true, "[H',W',C x depth_multiplier] feature map"}},
        {{"kernel_size", "int", "3", "Square kernel size", {}, "1-1048576",
          "Kernel Size", "Convolution", true, false},
         {"stride", "int", "1", "Convolution stride", {}, "1-1048576",
          "Stride", "Convolution", true, false},
         {"padding", "enum", "same", "same: (kernel_size - 1) / 2 zeros each side (odd kernels); valid: none",
          {"same", "valid"}, "", "Padding", "Convolution", true, false},
         {"depth_multiplier", "int", "1", "Output channels per input channel (M)", {}, "1-1048576",
          "Depth Multiplier", "Convolution", true, false},
         {"use_bias", "bool", "true", "Adds a learned value per output channel. Turn it off when a BatchNorm "
          "follows (the BatchNorm's shift does the same job), as torchvision's ResNet and MobileNet do", {}, "",
          "Bias", "Convolution", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::LSTM, NodeCategory::Recurrent, "LSTM", ICON_FA_REPEAT,
        {"lstm", "recurrent", "sequence"}, 0, false,
        "Trainable long short-term memory sequence layer",
        "Engine training supports unidirectional and split-path bidirectional "
        "LSTM, with dropout between stacked layers; each direction runs as an "
        "independent single-direction LSTM on ArrayFire (the selected device), or "
        "on the native neural provider when one serves the run's device. When none "
        "does, Compile says why and what to do (for example: install the CUDA "
        "GPU pack). "
        "Under the Strict + path policy a run on an NVIDIA GPU (CUDA) is refused before it starts when this layer is known not to run on the NVIDIA provider; when its shapes are only known during the run, the run's compute path says at the end whether it did.", "",
        {{"Input", PinType::Tensor, true,
          "Sequence tensor [batch, sequence, features]; features is derived as input_size. A Time Series Window's "
          "rows arrive as input_width steps with one feature per column, in one chain or in a graph that branches. "
          "When the batch carries each row's length (padded tokens, Whole clip audio) it reads the row's own steps, "
          "after a Conv1D or 1-D pool the steps those leave of it; a row with no step left gives 0."}},
        {{"Output", PinType::Tensor, true,
          "Full sequence [batch, sequence, hidden] when return_sequences=true; otherwise [batch, hidden]."},
         {"Hidden", PinType::Tensor, false,
          "Legacy compatibility pin only. Engine SequentialModel does not route a separate h_n output; leave disconnected."}},
        {{"input_size", "int", "0", "Auto-derived input feature count", {}, "Derived from the previous layer output.",
          "Input Size", "Recurrent", true, true},
         {"hidden_size", "int", "256", "Hidden-state width", {}, "1-1048576",
          "Hidden Size", "Recurrent", true, false},
         {"num_layers", "int", "1", "Number of stacked recurrent layers", {}, "1-1048576",
          "Layers", "Recurrent", true, false},
         {"bidirectional", "bool", "false", "Run explicit forward and reverse LSTM branches. With padded rows (tokens, Whole clip audio, a Conv1D's "
          "steps of either) the reverse branch reads each row backwards from its last real step, as PyTorch's packed "
          "sequences", {}, "",
          "Bidirectional", "Recurrent", true, false},
         {"return_sequences", "bool", "false", "Return every timestep instead of the final step. Off: the last step; "
          "bidirectional, the forward direction at the last step joined with the reverse direction at the first "
          "step, where it has read the whole sequence (PyTorch's h_n, Keras' Bidirectional). With padded rows the "
          "last step is each row's last real one, and with it on the steps past a row's length are 0", {}, "",
          "Return Sequences", "Output", true, false},
         {"dropout", "float", "0.0", "Share of each stacked layer's outputs dropped while training, between the "
          "layers (not after the last one, not in validation, test or inference), as PyTorch's dropout. 0 drops "
          "nothing; with Layers 1 it has nothing to drop (a warning)", {}, "0.0-0.999",
          "Dropout", "Regularization", true, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::GRU, NodeCategory::Recurrent, "GRU", ICON_FA_REPEAT,
        {"gru", "recurrent", "sequence"}, 0, false,
        "Trainable gated recurrent unit sequence layer",
        "Engine training supports unidirectional and split-path bidirectional "
        "GRU, with dropout between stacked layers; each direction runs as an "
        "independent single-direction GRU on ArrayFire (the selected device), or "
        "on the native neural provider when one serves the run's device. When none "
        "does, Compile says why and what to do (for example: install the CUDA "
        "GPU pack). "
        "Under the Strict + path policy a run on an NVIDIA GPU (CUDA) is refused before it starts when this layer is known not to run on the NVIDIA provider; when its shapes are only known during the run, the run's compute path says at the end whether it did.", "",
        {{"Input", PinType::Tensor, true,
          "Sequence tensor [batch, sequence, features]; features is derived as input_size. A Time Series Window's "
          "rows arrive as input_width steps with one feature per column, in one chain or in a graph that branches. "
          "When the batch carries each row's length (padded tokens, Whole clip audio) it reads the row's own steps, "
          "after a Conv1D or 1-D pool the steps those leave of it; a row with no step left gives 0."}},
        {{"Output", PinType::Tensor, true,
          "Full sequence [batch, sequence, hidden * directions] when return_sequences=true; otherwise [batch, hidden * directions]."},
         {"Hidden", PinType::Tensor, false,
          "Legacy compatibility pin only. Engine SequentialModel does not route a separate h_n output; leave disconnected."}},
        {{"input_size", "int", "0", "Auto-derived input feature count", {}, "Derived from the previous layer output.",
          "Input Size", "Recurrent", true, true},
         {"hidden_size", "int", "256", "Hidden-state width", {}, "1-1048576",
          "Hidden Size", "Recurrent", true, false},
         {"num_layers", "int", "1", "Number of stacked recurrent layers", {}, "1-1048576",
          "Layers", "Recurrent", true, false},
         {"bidirectional", "bool", "false", "Run explicit forward and reverse GRU branches. With padded rows (tokens, Whole clip audio, a Conv1D's "
          "steps of either) the reverse branch reads each row backwards from its last real step, as PyTorch's packed "
          "sequences", {}, "",
          "Bidirectional", "Recurrent", true, false},
         {"return_sequences", "bool", "false", "Return every timestep instead of the final step. Off: the last step; "
          "bidirectional, the forward direction at the last step joined with the reverse direction at the first "
          "step, where it has read the whole sequence (PyTorch's h_n, Keras' Bidirectional). With padded rows the "
          "last step is each row's last real one, and with it on the steps past a row's length are 0", {}, "",
          "Return Sequences", "Output", true, false},
         {"dropout", "float", "0.0", "Share of each stacked layer's outputs dropped while training, between the "
          "layers (not after the last one, not in validation, test or inference), as PyTorch's dropout. 0 drops "
          "nothing; with Layers 1 it has nothing to drop (a warning)", {}, "0.0-0.999",
          "Dropout", "Regularization", true, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::RNN, NodeCategory::Recurrent, "RNN", ICON_FA_REPEAT,
        {"rnn", "recurrent", "sequence"}, 0, false,
        "Trainable simple (Elman) recurrent sequence layer",
        "Engine training supports stacked simple RNN with tanh or relu "
        "nonlinearity and dropout between stacked layers, unidirectional or "
        "split-path bidirectional, on ArrayFire (the selected device) or the "
        "native neural provider (CUDA/OpenCL). When no provider serves the device, "
        "Compile says why and what to do (for example: install the CUDA GPU "
        "pack). "
        "Under the Strict + path policy a run on an NVIDIA GPU (CUDA) is refused before it starts when this layer is known not to run on the NVIDIA provider; when its shapes are only known during the run, the run's compute path says at the end whether it did.", "",
        {{"Input", PinType::Tensor, true,
          "Sequence tensor [batch, sequence, features]; features is derived as input_size. A Time Series Window's "
          "rows arrive as input_width steps with one feature per column, in one chain or in a graph that branches. "
          "When the batch carries each row's length (padded tokens, Whole clip audio) it reads the row's own steps, "
          "after a Conv1D or 1-D pool the steps those leave of it; a row with no step left gives 0."}},
        {{"Output", PinType::Tensor, true,
          "Full sequence [batch, sequence, hidden] when return_sequences=true; otherwise [batch, hidden]."},
         {"Hidden", PinType::Tensor, false,
          "Legacy compatibility pin only. Engine SequentialModel does not route a separate h_n output; leave disconnected."}},
        {{"input_size", "int", "0", "Auto-derived input feature count", {}, "Derived from the previous layer output.",
          "Input Size", "Recurrent", true, true},
         {"hidden_size", "int", "256", "Hidden-state width", {}, "1-1048576",
          "Hidden Size", "Recurrent", true, false},
         {"num_layers", "int", "1", "Number of stacked recurrent layers", {}, "1-1048576",
          "Layers", "Recurrent", true, false},
         {"bidirectional", "bool", "false", "Run explicit forward and reverse RNN branches. With padded rows (tokens, Whole clip audio, a Conv1D's "
          "steps of either) the reverse branch reads each row backwards from its last real step, as PyTorch's packed "
          "sequences", {}, "",
          "Bidirectional", "Recurrent", true, false},
         {"return_sequences", "bool", "false", "Return every timestep instead of the final step. Off: the last step; "
          "bidirectional, the forward direction at the last step joined with the reverse direction at the first "
          "step, where it has read the whole sequence (PyTorch's h_n, Keras' Bidirectional). With padded rows the "
          "last step is each row's last real one, and with it on the steps past a row's length are 0", {}, "",
          "Return Sequences", "Output", true, false},
         {"dropout", "float", "0.0", "Share of each stacked layer's outputs dropped while training, between the "
          "layers (not after the last one, not in validation, test or inference), as PyTorch's dropout. 0 drops "
          "nothing; with Layers 1 it has nothing to drop (a warning)", {}, "0.0-0.999",
          "Dropout", "Regularization", true, false},
         {"nonlinearity", "enum", "tanh", "Cell nonlinearity: tanh or relu", {"tanh", "relu"}, "",
          "Nonlinearity", "Recurrent", true, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TimeDistributed, NodeCategory::Recurrent, "TimeDistributed Dense", ICON_FA_REPEAT,
        {"time", "distributed", "sequence", "token", "ner", "token classifier"}, 0, false,
        "Apply one shared Dense token-classifier projection independently to every timestep",
        "This is a specific bias-enabled Dense sequence head, not a generic wrapper. "
        "It reshapes [batch, sequence, features] to token rows, uses the existing "
        "trainable LinearModule, and restores the sequence shape.", "",
        {{"Input", PinType::Tensor, true, "Float32 sequence features [batch, sequence, features]."}},
        {{"Output", PinType::Tensor, true, "Float32 token outputs [batch, sequence, units]."}},
        {{"units", "int", "128", "Shared Dense output width for every timestep", {},
          "1-2147483647", "Per-timestep Output Units", "Projection", true, false},
         {"tie_embedding", "bool", "false", "Language-model head: reuse the upstream Embedding table as this projection (tied input/output embeddings, GPT-2 and most small LMs), logits = h E^T with no bias. Needs input width = embedding_dim and units = vocabulary size. Saves vocabulary x width parameters (about 1M for an 8,192-token, width-128 model).", {}, "",
          "Tie to Embedding", "Projection", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Dropout, NodeCategory::Regularization, "Dropout", ICON_FA_SHUFFLE,
        {"dropout", "regularization"}, 0, false,
        "Randomly suppress activations during training",
        "Applies inverted dropout during training and passes values through unchanged during evaluation.", "",
        {{"Input", PinType::Tensor, true, "Activations of any supported shape."}},
        {{"Output", PinType::Tensor, true, "Same shape as Input."}},
        {{"rate", "float", "0.5", "Probability of dropping each activation", {}, "0.0-1.0",
          "Drop Probability", "Regularization", true, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::BatchNorm, NodeCategory::Normalization, "BatchNorm", ICON_FA_SCALE_BALANCED,
        {"batchnorm", "normalization"}, 0, false,
        "Normalize activations with batch statistics and running estimates",
        "Before Flatten or a global pool (after Conv2D, in [H, W, C] images) it is BatchNorm2D: one mean and "
        "variance per channel over the batch and every pixel (torch BatchNorm2d). After Flatten it is "
        "BatchNorm1D: one per feature of [batch, features]. In a model with Conv1D or 1-D pool layers, on the steps of "
        "one or of the layers after it ([L, C] per sample), it is BatchNorm1d on [N, C, L]: one per channel over "
        "the batch and the steps, and "
        "when the batches carry each row's length, over the real steps only, the padding left 0. Training "
        "updates the running mean and variance; evaluation and testing reuse those estimates.", "",
        {{"Input", PinType::Tensor, true,
          "Float32 activations: [H, W, C] images per sample before Flatten, [L, C] steps of a Conv1D, "
          "[batch, features] after."}},
        {{"Output", PinType::Tensor, true, "The same shape, normalized and scaled per channel or feature."}},
        {{"eps", "float", "1e-5", "Positive numerical stability term", {}, "0.000000001-3.402823e38",
          "Epsilon", "Normalization", true, false},
         {"momentum", "float", "0.1", "Running-statistics update momentum", {}, "0.0-1.0",
          "Momentum", "Normalization", true, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::LayerNorm, NodeCategory::Normalization, "LayerNorm", ICON_FA_SCALE_BALANCED,
        {"layernorm", "normalization", "transformer"}, 0, false,
        "Normalize the trailing feature dimensions of each sample", "", "",
        {{"Input", PinType::Tensor, true, "Feature or sequence activations to normalize."}},
        {{"Output", PinType::Tensor, true, "Normalized tensor with the same shape."}},
        {{"normalized_shape", "string", "",
          "Comma-separated trailing dimensions; empty uses the current feature width", {}, "",
          "Normalized Shape", "Normalization", false, false},
         {"eps", "float", "1e-5", "Positive numerical stability term", {}, "0.000000001-3.402823e38",
          "Epsilon", "Normalization", true, false},
         {"elementwise_affine", "bool", "true", "Learn per-element scale and bias", {}, "",
          "Elementwise Affine", "Normalization", false, true}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::GroupNorm, NodeCategory::Normalization, "GroupNorm", ICON_FA_SCALE_BALANCED,
        {"groupnorm", "normalization", "small batch", "channels"}, 0, false,
        "Normalize channels in groups for each sample",
        "Normalizes each sample over groups of channels (PyTorch GroupNorm); num_groups must divide "
        "the input's channel count, which the compiler takes from the layer before it.", "",
        {{"Input", PinType::Tensor, true, "Image feature map [H, W, C] per sample."}},
        {{"Output", PinType::Tensor, true,
          "Normalized feature map, same shape."}},
        {{"num_groups", "int", "32", "Number of channel groups; must divide num_channels", {},
          "1-1048576", "Groups", "Normalization", true, false},
         {"num_channels", "int", "256", "Expected input channel count C", {},
          "1-1048576", "Channels", "Normalization", true, false},
         {"eps", "float", "1e-5", "Positive numerical-stability term", {},
          "0.000000001-1.0", "Epsilon", "Normalization", true, true},
         {"affine", "bool", "true", "Learn one scale and bias per channel", {}, "",
          "Affine", "Normalization", false, true}},
        NodeImplementationStatus::Implemented});

    {
        // One node, six steps inside; Properties lists them under "Inside this layer".
        ParameterDefinition width_mode{"width_mode", "enum", "reduction",
                                       "How the gate's hidden width is set: the channels divided by Reduction, or "
                                       "a number you type (pretrained MobileNetV3 uses widths no reduction gives)",
                                       {"reduction", "exact"}, "", "Hidden width"};
        width_mode.enum_labels = {"Channels / reduction", "Exact number"};
        ParameterDefinition inner{"inner_activation", "enum", "relu",
                                  "The activation between the two Dense steps",
                                  {"relu", "hardswish", "swish"}, "", "Inner activation"};
        inner.enum_labels = {"ReLU", "Hardswish", "Swish"};
        ParameterDefinition gate{"gate", "enum", "sigmoid",
                                 "What turns the last Dense step into one value between 0 and 1 per channel. "
                                 "Hardsigmoid is MobileNetV3's",
                                 {"sigmoid", "hardsigmoid"}, "", "Gate"};
        gate.enum_labels = {"Sigmoid", "Hardsigmoid"};
        RegisterNode({NodeType::SqueezeExcitation, NodeCategory::Normalization, "Squeeze-Excitation", ICON_FA_SCALE_BALANCED,
            {"squeeze", "excitation", "se", "se block", "channel attention", "attention", "gate", "mobilenet", "senet", "sound", "audio", "sequence"}, 0, false,
            "Scale each channel of a feature map, or of a sound's steps, by a learned gate",
            "Squeeze: each channel's mean over the map, or over the steps of a sequence [steps, channels] (each row's own "
            "steps only when the batch carries the lengths). Excite: Dense(C -> hidden width) - activation - Dense(-> C) - gate "
            "gives one value between 0 and 1 per channel, and the map (or every step) is multiplied by it. The model "
            "learns which channels matter for each image or recording. With the defaults (ReLU, Sigmoid) it is the paper's block; same as "
            "torchvision.ops.SqueezeExcitation. The channel count comes from the layer before it.",
            "Conv2D -> BatchNorm -> ReLU -> Squeeze-Excitation -> ..., or Conv1D -> ReLU -> Squeeze-Excitation -> ...",
            {{"Input", PinType::Tensor, true,
              "Image feature map [H, W, C] per sample, or a sequence's steps [steps, channels]."}},
            {{"Output", PinType::Tensor, true, "The input with each channel scaled, same shape."}},
            {width_mode,
             {"reduction", "int", "16", "The gate's hidden width is C / reduction (at least 1). 16 is the paper's value; "
              "4 is usual for small models", {}, "1-1024", "Reduction"},
             {"squeeze_channels", "int", "8", "The gate's hidden width, as typed", {}, "1-65536", "Width"},
             inner, gate,
             {"use_bias", "bool", "true", "A bias on both Dense steps", {}, "", "Bias"}},
            NodeImplementationStatus::Implemented});
    }

    RegisterNode({NodeType::InstanceNorm, NodeCategory::Normalization, "InstanceNorm", ICON_FA_SCALE_BALANCED,
        {"instancenorm", "instance normalization", "style transfer", "channels"}, 0, false,
        "Normalize each channel independently per sample",
        "Normalizes every channel of every sample over its height and width (PyTorch "
        "InstanceNorm2d); the channel count comes from the layer before it.", "",
        {{"Input", PinType::Tensor, true, "Image feature map [H, W, C] per sample."}},
        {{"Output", PinType::Tensor, true,
          "Normalized feature map, same shape."}},
        {{"num_features", "int", "64", "Expected input channel count C", {},
          "1-1048576", "Channels", "Normalization", true, false},
         {"eps", "float", "1e-5", "Positive numerical-stability term", {},
          "0.000000001-1.0", "Epsilon", "Normalization", true, true},
         {"affine", "bool", "false", "Learn one scale and bias per channel", {}, "",
          "Affine", "Normalization", false, true}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::MultiHeadAttention, NodeCategory::Attention, "Multi-Head Attention", ICON_FA_BULLSEYE,
        {"attention", "transformer", "self-attention"}, 0, false,
        "Trainable self-attention over a sequence tensor",
        "Connect one sequence tensor to Query. Studio uses it as query, key, and value. "
        "For attention over another sequence use the Cross Attention node. On padded token rows the "
        "padded keys get no attention, as PyTorch's key_padding_mask (causal: as is_causal with it, so a "
        "padded position reads the row's real tokens only; not with a sliding window). On a GPU its "
        "attention runs on the device's "
        "provider where one takes it. "
        "Under the Strict + path policy a run on an NVIDIA GPU (CUDA) is refused before it starts when this layer is known not to run on the NVIDIA provider; when its shapes are only known during the run, the run's compute path says at the end whether it did.",
        "",
        {{"Query", PinType::Tensor, true,
          "Sequence tensor [batch, sequence, features], used as query, key, and value."},
         {"Key", PinType::Tensor, false,
          "Not used: connecting it is rejected; use the Cross Attention node."},
         {"Value", PinType::Tensor, false,
          "Not used: connecting it is rejected; use the Cross Attention node."},
         {"Mask", PinType::Tensor, false,
          "Reserved for attention masking; connecting this pin is currently rejected."}},
        {{"Output", PinType::Tensor, true,
          "Self-attention output [batch, sequence, features]."}},
        {{"embed_dim", "int", "512", "Expected input feature width", {}, "1-65536",
          "Embedding Dimension", "Attention", true, false},
         {"num_heads", "int", "8",
          "Number of attention heads; embed_dim must divide evenly", {}, "1-4096",
          "Attention Heads", "Attention", true, false},
         {"dropout", "float", "0.0", "Attention dropout probability", {}, "0.0-0.999",
          "Dropout", "Regularization", false, false},
         {"use_bias", "bool", "true", "Enable bias in the attention projections", {}, "",
          "Use Bias", "Advanced", false, true},
         {"causal", "bool", "false", "Hide future positions (decoder / language-model attention). Off = bidirectional (encoder). "
          "On padded token rows the padded keys are hidden either way (causal with a sliding window: not hidden).", {}, "",
          "Causal", "Attention", false, false},
         {"position_encoding", "enum", "none", "none (positions come from elsewhere), rope (rotary embedding on queries and keys) or alibi (linear distance penalty; needs causal).", {"none", "rope", "alibi"}, "",
          "Position Encoding", "Attention", false, false},
         {"qk_norm", "bool", "false", "Per-head RMSNorm of queries and keys before the scores (OLMo 2, Gemma 3, Qwen3).", {}, "",
          "QK Norm", "Attention", false, false},
         {"num_kv_heads", "int", "0", "Key/value heads for grouped-query attention; 0 = num_heads. Must divide num_heads.", {}, "0-4096",
          "Key/Value Heads", "Attention", false, false},
         {"rope_base", "float", "10000", "Rotary frequency base (theta).", {}, "1.0-10000000.0",
          "RoPE Base", "Attention", false, true},
         {"rope_fraction", "float", "1.0", "Fraction of each head's features that RoPE rotates.", {}, "0.01-1.0",
          "RoPE Fraction", "Attention", false, true},
         {"sliding_window", "int", "0", "Causal sliding window; 0 = full.", {}, "0-1048576",
          "Sliding Window", "Attention", false, true},
         {"attn_logit_softcap", "float", "0", "Logit soft-cap cap * tanh(scores / cap); 0 = off.", {}, "0.0-1000.0",
          "Logit Soft-cap", "Attention", false, true}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TransformerEncoder, NodeCategory::Attention, "Transformer Encoder", ICON_FA_BULLSEYE,
        {"transformer", "attention", "encoder"}, 0, false,
        "One trainable transformer encoder block for sequence tensors",
        "Connect Float32 [batch, sequence, d_model]. This node constructs one "
        "self-attention/feed-forward block; stack nodes to create multiple layers. On padded token rows "
        "the padded keys get no attention, as PyTorch's src_key_padding_mask.", "",
        {{"Input", PinType::Tensor, true, "Float32 sequence [batch, sequence, d_model]."}},
        {{"Output", PinType::Tensor, true, "Same-shape encoded Float32 sequence."}},
        {{"d_model", "int", "512", "Required input/output feature width", {}, "1-65536",
          "Model Width", "Transformer", true, false},
         {"num_heads", "int", "8", "Attention heads; d_model must divide evenly", {}, "1-4096",
          "Attention Heads", "Transformer", true, false},
         {"dim_feedforward", "int", "2048", "Inner feed-forward feature width", {}, "1-1048576",
          "Feed-forward Width", "Transformer", true, false},
         {"dropout", "float", "0.1", "Training dropout probability", {}, "0.0-0.999",
          "Dropout", "Regularization", false, false},
         {"ffn_dropout", "float", "0.0", "Dropout after FFN activation, before its second Dense; zero preserves legacy blocks", {}, "0.0-0.999",
          "FFN Hidden Dropout", "Regularization", false, false},
         {"norm_first", "bool", "false", "Apply normalization before each sublayer (pre-norm, as in GPT-2 and LLaMA). Off is the original post-norm layout.", {}, "",
          "Pre-Norm", "Transformer", false, true}},
        NodeImplementationStatus::Implemented});
}

void NodeMetadataRegistry::InitializeMoreLayerNodes() {
    // The decoder block's settings, shared by Transformer Decoder and Cyx
    // Transformer Decoder (which adds repeat and step_signal), so the two
    // nodes cannot drift apart.
    const std::vector<ParameterDefinition> decoder_block_parameters =
        {{"d_model", "int", "512", "Required input/output feature width", {}, "1-65536",
          "Model Width", "Transformer", true, false},
         {"num_heads", "int", "8", "Attention heads; d_model must divide evenly", {}, "1-4096",
          "Attention Heads", "Transformer", true, false},
         {"dim_feedforward", "int", "2048", "Inner feed-forward feature width", {}, "1-1048576",
          "Feed-forward Width", "Transformer", true, false},
         {"dropout", "float", "0.0", "Training dropout probability. Keep zero for strict ArrayFire causal-LM training; nonzero dropout remains a compatibility path until transformer-dropout residency is proven for this graph contract.", {}, "0.0-0.999",
          "Dropout", "Regularization", false, false},
         {"ffn_dropout", "float", "0.0", "Dropout after FFN activation, before its second Dense; zero preserves legacy blocks", {}, "0.0-0.999",
          "FFN Hidden Dropout", "Regularization", false, false},
         {"norm_first", "bool", "false", "Apply normalization before each sublayer (pre-norm, as in GPT-2 and LLaMA). Off is the original post-norm layout.", {}, "",
          "Pre-Norm", "Transformer", false, true},
         {"architecture_preset", "enum", "custom", "Fill the block fields for a known design. classic: the 2017 block (post-norm LayerNorm, ReLU MLP, biases, external positions). gpt2_style: pre-norm LayerNorm, GELU MLP, biases, external positions (use a Positional Encoding node with encoding_type=learned). llama_style: pre-norm RMSNorm, SwiGLU feed-forward, RoPE, no biases. Widths, heads, dropout, epsilon and RoPE base stay yours (LLaMA sizes the gated feed-forward at about 8/3 x d_model to keep the parameter count). Editing any block field afterwards switches this to custom.", {"custom", "classic", "gpt2_style", "llama_style"}, "",
          "Architecture Preset", "Block", false, false},
         {"norm_type", "enum", "layer_norm", "Normalization: layer_norm (mean and variance, learned scale and shift) or rms_norm (root-mean-square scale only, as in LLaMA; cheaper).", {"layer_norm", "rms_norm"}, "",
          "Normalization", "Block", false, false},
         {"norm_eps", "float", "0.00001", "Epsilon added inside the normalization square root.", {}, "0.0-1.0",
          "Norm Epsilon", "Block", false, true},
         {"ffn_type", "enum", "mlp", "Feed-forward type: mlp = Dense -> activation -> Dense; gated = Dense(gate) -> activation, multiplied by Dense(up), then Dense(down). Gated with silu is SwiGLU (LLaMA), with gelu GEGLU, with relu ReGLU, with sigmoid GLU. Gated adds a third d_model x dim_feedforward matrix.", {"mlp", "gated"}, "",
          "Feed-forward Type", "Block", false, false},
         {"ffn_activation", "enum", "relu", "Feed-forward activation (the gate activation when ffn_type=gated). gelu is the tanh approximation (GPT-2), gelu_exact the erf form (BERT, PyTorch default); silu is Swish; squared_relu is relu(x)^2 (Primer).", {"relu", "gelu", "gelu_exact", "silu", "mish", "elu", "selu", "leaky_relu", "sigmoid", "tanh", "hardswish", "squared_relu"}, "",
          "Feed-forward Activation", "Block", false, false},
         {"ffn_bias", "bool", "true", "Learn bias vectors in the feed-forward Dense layers. LLaMA-style blocks turn this off.", {}, "",
          "Feed-forward Bias", "Block", false, true},
         {"position_encoding", "enum", "external", "Where positions come from: external (a Positional Encoding node before the blocks), rope (rotary position embedding inside self-attention, as in LLaMA; needs an even head width) or alibi (a per-head linear distance penalty on the attention scores, Press et al. 2022; handles texts longer than the training context). With rope or alibi, remove the Positional Encoding node.", {"external", "rope", "alibi"}, "",
          "Position Encoding", "Block", false, false},
         {"rope_base", "float", "10000", "Rotary frequency base (theta). Larger values suit longer contexts.", {}, "1.0-10000000.0",
          "RoPE Base", "Block", false, true},
         {"attention_bias", "bool", "true", "Learn bias vectors in the attention query, key, value and output projections. LLaMA-style blocks turn this off.", {}, "",
          "Attention Bias", "Block", false, false},
         {"qk_norm", "bool", "false", "QK-norm: RMS-normalize each head's queries and keys (learned scale per head feature, shared across heads) before the attention scores, as in OLMo 2, Gemma 3 and Qwen3. Keeps attention logits bounded, which allows higher learning rates. Uses Norm Epsilon.", {}, "",
          "QK Norm", "Block", false, false},
         {"rope_fraction", "float", "1.0", "Partial RoPE: fraction of each head's features that are rotated (GPT-NeoX 0.25, Phi 0.5); the rest carry no position signal. 1 rotates all. RoPE only.", {}, "0.01-1.0",
          "RoPE Fraction", "Block", false, true},
         {"block_layout", "enum", "sequential", "sequential: attention then feed-forward, each with its own residual. parallel (GPT-J, PaLM): attention and feed-forward both read the same normalized input and are added together, x + attn(n(x)) + ffn(n(x)); faster per step. Parallel needs Pre-Norm.", {"sequential", "parallel"}, "",
          "Block Layout", "Block", false, false},
         {"sandwich_norm", "bool", "false", "Sandwich norm (Gemma 2/3): also normalize each sub-layer's output before the residual add, x + norm(attn(norm(x))). Stabilises deep or high-learning-rate training. Needs Pre-Norm; not with parallel layout.", {}, "",
          "Sandwich Norm", "Block", false, false},
         {"num_kv_heads", "int", "0", "Key/value heads for grouped-query attention (LLaMA 2-70B/3, Mistral): fewer key/value heads than query heads shrink the generation cache and parameters. 0 = same as num_heads (standard); 1 = multi-query. Must divide num_heads.", {}, "0-4096",
          "Key/Value Heads", "Attention", false, false},
         {"sliding_window", "int", "0", "Sliding-window attention (Mistral): each position sees at most this many most recent positions including itself. 0 = full causal attention. Useful only for contexts longer than the window.", {}, "0-1048576",
          "Sliding Window", "Attention", false, true},
         {"attn_logit_softcap", "float", "0", "Attention logit soft-cap (Gemma 2): scores = cap * tanh(scores / cap) keeps logits bounded. 0 = off; Gemma 2 uses 50.", {}, "0.0-1000.0",
          "Attention Logit Soft-cap", "Attention", false, true},
         {"residual_init_scale", "float", "1.0", "Multiplies the starting weights of the attention output and feed-forward down projections. GPT-2 uses 1/sqrt(2 x number of blocks) so deep stacks start stable (e.g. 0.354 for 4 blocks, 0.204 for 12). Affects initialization only.", {}, "0.001-10.0",
          "Residual Init Scale", "Block", false, true}};
    const std::vector<PortDefinition> decoder_block_inputs =
        {{"Input", PinType::Tensor, true, "Target Float32 sequence [batch, sequence, d_model]."},
         {"Memory", PinType::Tensor, false, "Reserved optional encoder memory; a connected pin is rejected."}};
    const std::vector<PortDefinition> decoder_block_outputs =
        {{"Output", PinType::Tensor, true, "Same-shape decoded Float32 sequence."}};
    RegisterNode({NodeType::TransformerDecoder, NodeCategory::Attention, "Transformer Decoder", ICON_FA_BULLSEYE,
        {"transformer", "attention", "decoder", "causal"}, 0, false,
        "One decoder-only causal transformer block containing masked self-attention "
        "and an internal Dense/FC feed-forward path.",
        "Connect Float32 [batch, sequence, d_model]. Internal Q/K/V/output projections "
        "and the feed-forward path (Dense -> activation -> Dense, or a gated GLU-family FFN) "
        "are owned by this composite node. Change dim_feedforward for its hidden width; "
        "stack TransformerDecoder nodes to add depth. "
        "Connected Memory remains fail-closed until seq2seq cross-attention has a graph owner. On a GPU its "
        "self-attention runs on the device's provider where one takes it. "
        "Under the Strict + path policy a run on an NVIDIA GPU (CUDA) is refused before it starts when this layer is known not to run on the NVIDIA provider; when its shapes are only known during the run, the run's compute path says at the end whether it did.", "",
        decoder_block_inputs, decoder_block_outputs, decoder_block_parameters,
        NodeImplementationStatus::Implemented});

    // Cyx Transformer Decoder (TOFIX124): the same block, applied `repeat`
    // times with one set of weights (a looped block, CyxBlock experiment A2).
    std::vector<ParameterDefinition> cyx_decoder_parameters = decoder_block_parameters;
    const auto after_width = std::find_if(cyx_decoder_parameters.begin(), cyx_decoder_parameters.end(),
        [](const ParameterDefinition& p) { return p.name == "dim_feedforward"; });
    cyx_decoder_parameters.insert(after_width == cyx_decoder_parameters.end() ? after_width : after_width + 1,
        {{"repeat", "int", "1", "Apply this block N times with one set of weights (a looped block). 1 = a normal block. Parameters stay those of one block; compute, activations and the generation cache grow N times. To add depth with separate weights, stack nodes instead.", {}, "1-64",
          "Repeat", "Transformer", false, false},
         {"step_signal", "enum", "none", "What tells the repeated block which pass it is on. none: nothing, the weights are simply shared (ALBERT). step_embedding: a learned vector per pass, added before each pass (Universal Transformer); better than none in the CyxBlock enwik8 test (A2b), but Huginn reports it stops extrapolation to more passes than trained. input_injection: the node's input added again before passes 2..N (Huginn); no extra parameters. Needs Repeat above 1.", {"none", "step_embedding", "input_injection"}, "",
          "Step Signal", "Transformer", false, false}});
    RegisterNode({NodeType::CyxTransformerDecoder, NodeCategory::Attention, "Cyx Transformer Decoder", ICON_FA_BULLSEYE,
        {"transformer", "attention", "decoder", "causal", "cyx", "cyxblock", "loop", "looped", "repeat", "shared weights"}, 0, false,
        "One Transformer Decoder block run Repeat times in a row with one set of weights (a looped, weight-tied "
        "block).",
        "The parts:\n"
        "- Block: every Transformer Decoder setting (width, heads, normalization, feed-forward, positions, "
        "attention options). Every pass runs this same block.\n"
        "- Repeat: how many passes. Parameters stay those of one block; compute, activations and the generation "
        "cache grow Repeat times. Repeat 1 computes exactly what a Transformer Decoder with the same settings "
        "computes.\n"
        "- Step Signal: how the shared block tells its passes apart. none: nothing, the weights are simply shared "
        "(as in ALBERT). step_embedding: a learned vector per pass, added before the pass (as the Universal "
        "Transformer's step embedding); Repeat x Model Width extra parameters. input_injection: the node's input "
        "added again before passes 2..N (as Huginn re-injects its input); no extra parameters.\n\n"
        "Layouts: between ordinary Transformer Decoder nodes (an untied entry block, the looped core, an untied "
        "exit block: the prelude / core / coda of Huginn and Mixture-of-Recursions), or several Cyx nodes in a "
        "row, each with its own weights. Looped transformers are published work: Universal Transformer (2018), "
        "Huginn (2025), Ouro (2025), Mixture-of-Recursions (2025).\n\n"
        "Measured (CyxBlock A2b, enwik8, 3 seeds, bits per byte, lower is better): with the same parameters a "
        "loop beat separate blocks (1.858 against 1.924); with the same compute it lost to separate blocks "
        "(1.858 against 1.817); the step embedding helped (1.858 against 1.890 without). So a loop saves "
        "parameters, not compute. Huginn reports that a step embedding stops a model extrapolating to more passes "
        "than it was trained with; input_injection avoids that.\n\n"
        "Per-token exits (a token stops looping when it is done) were tested in CyxBlock A3 and are not "
        "in this node: they routed well, but a loop trained for fewer passes was as good at the same mean "
        "depth. To spend fewer passes, train with a lower Repeat. Two-path attention (a short window plus "
        "a running summary of the text before it) was tested in CyxBlock A1 and is not in this node: it "
        "was worse than full attention and added nothing over the window alone. "
        "Connected Memory is rejected, as on Transformer Decoder. On a GPU each pass's self-attention runs on "
        "the device's provider where one takes it. "
        "Under the Strict + path policy a run on an NVIDIA GPU (CUDA) is refused before it starts when this layer is known not to run on the NVIDIA provider; when its shapes are only known during the run, the run's compute path says at the end whether it did.", "",
        decoder_block_inputs, decoder_block_outputs, cyx_decoder_parameters,
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::PositionalEncoding, NodeCategory::Attention, "Positional Encoding", ICON_FA_BULLSEYE,
        {"transformer", "position", "encoding", "sequence"}, 0, false,
        "Sinusoidal or learned encoding for sequence positions",
        "Adds position information to Float32 [batch, sequence, d_model]: fixed sine/cosine "
        "values (sinusoidal, no parameters) or a learned table (learned, GPT-2).", "",
        {{"Input", PinType::Tensor, true, "Float32 sequence [batch, sequence, d_model]."}},
        {{"Output", PinType::Tensor, true, "Same-shape position-aware Float32 sequence."}},
        {{"d_model", "int", "512", "Required input/output feature width", {}, "1-65536",
          "Model Width", "Position", true, false},
         {"max_sequence_length", "int", "5000", "Largest accepted sequence length. With encoding_type=learned this is also the table size (max_sequence_length x d_model parameters): set it to the model's context length.", {}, "1-1048576",
          "Maximum Sequence Length", "Position", true, false},
         {"encoding_type", "enum", "sinusoidal", "sinusoidal: fixed sine/cosine values (original Transformer, no parameters). learned: a trainable position table initialized N(0, 0.02), as in GPT-2 and BERT.", {"sinusoidal", "learned"}, "",
          "Encoding Type", "Position", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::CrossAttention, NodeCategory::Attention, "Cross Attention", ICON_FA_BULLSEYE,
        {"attention", "cross_attention", "cross-attention", "encoder-decoder", "transformer"}, 0, false,
        "Trainable attention of one sequence (Query) over another (Key / Value)",
        "Each Query position attends over the Key / Value sequence: softmax(Q K^T / sqrt(d)) V per head, "
        "with learned projections W_q, W_k, W_v, W_o (torch.nn.MultiheadAttention(query, key, value), "
        "batch first). Query is [batch, query length, embed_dim]; Key and Value are [batch, key length, "
        "embed_dim] and may come from another branch with a different length (link the same layer to both "
        "for the usual memory input). The output has the Query's shape. Code export does not support it yet.",
        "",
        {{"Query", PinType::Tensor, true, "Query sequence [batch, query length, embed_dim]."},
         {"Key", PinType::Tensor, true, "Key sequence [batch, key length, embed_dim]."},
         {"Value", PinType::Tensor, true, "Value sequence [batch, key length, embed_dim] (often the same as Key)."}},
        {{"Output", PinType::Tensor, true, "Attention result [batch, query length, embed_dim]."}},
        {{"embed_dim", "int", "512", "Feature width of Query, Key and Value", {}, "1-65536",
          "Embedding Dimension", "Attention", true, false},
         {"num_heads", "int", "8", "Number of attention heads; embed_dim must divide evenly", {}, "1-4096",
          "Attention Heads", "Attention", true, false},
         {"dropout", "float", "0.0", "Dropout on the attention weights while training", {}, "0.0-0.999",
          "Dropout", "Regularization", false, false},
         {"use_bias", "bool", "true", "Enable bias in the attention projections", {}, "",
          "Use Bias", "Advanced", false, true}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::LengthRegulator, NodeCategory::Layers, "Length Regulator", ICON_FA_EXPAND,
        {"length_regulator", "length regulator", "durations", "speech", "tts", "fastspeech", "frames"}, 0, false,
        "Repeats each character's vector by its duration in frames: [characters, D] -> [frames, D]",
        "FastSpeech's length regulator. Each row's characters in order, each repeated by its duration, then zero "
        "frames up to the batch's frame count (while training, the recordings' padded length). Training, Evaluate "
        "and Run Test read Durations (the Data Loader's durations pin with durations From a column, or a Monotonic "
        "Alignment's Durations in Align mode); Speak reads "
        "Predicted durations: frames per character = max(1, round((e^p - 1) x duration scale)), 0 after the text. "
        "Each row's frames are the sum of its durations, and the layers after it read them, so the padded frames "
        "stay out. One alignment matrix and one batched matmul on the run's device; the gradient reaches the "
        "Encodings only.",
        "Text Embedding -> Transformer Encoder -> Length Regulator -> Transformer Encoder -> Time Distributed "
        "(Mel bins) -> L1 Loss on the audio; a Time Distributed (1) duration head into Predicted durations and an "
        "MSE Loss on the durations (targets log1p)",
        {{"Encodings", PinType::Tensor, true,
          "One vector per character [characters, D], from a layer that keeps the characters (Transformer Encoder, "
          "Embedding, an Add of the speaker)."},
         {"Durations", PinType::Tensor, true,
          "Frames per character [characters], whole numbers: the Data Loader's durations pin (durations From a "
          "column) or a Monotonic Alignment's Durations (Align mode). Read in training, Evaluate and Run Test."},
         {"Predicted durations", PinType::Tensor, false,
          "A duration head's prediction [characters] or [characters, 1] (Time Distributed, 1 unit). Read by "
          "Speak only; without it the model trains and cannot speak. The aligner's prior (the Length Regulator "
          "of the Means a Monotonic Alignment reads) needs none while another Length Regulator has them."}},
        {{"Frames", PinType::Tensor, true,
          "[frames, D]: each row's characters repeated by their frames, zero frames after them."}},
        {{"predicted_form", "enum", "log1p",
          "What Predicted durations carry: log1p = log(1 + frames) (a duration loss with targets log1p); frames = "
          "frames as they are. Must match the targets of the loss that trains the head.",
          {"log1p", "frames"}, "", "Predicted Form", "Durations", false, false},
         {"duration_scale", "float", "1.0",
          "Speak only: each character's frames are multiplied by it before rounding (above 1 slower speech, below "
          "1 faster).",
          {}, "0.25-4.0", "Duration Scale", "Durations", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::MonotonicAlignment, NodeCategory::Layers, "Monotonic Alignment", ICON_FA_ROUTE,
        {"monotonic_alignment", "monotonic alignment", "aligner", "align", "mas", "durations", "speech", "tts",
         "glow-tts", "vits"}, 0, false,
        "Finds each character's frames while training: Means [characters, F] and Frames [frames, F] -> Durations",
        "Monotonic alignment search (Glow-TTS, VITS, Grad-TTS), for a table of texts and their recordings "
        "without a column of durations. It scores every recording frame under every character's Mel mean (a unit-variance Gaussian) and "
        "finds the path through the characters in order with the highest total score: every character gets at "
        "least one frame, and each row's durations sum to its frames. No gradient flows through it; the Means learn "
        "through the prior loss, a Length Regulator of the same Means by these Durations into an MSE Loss on the "
        "Data Loader's audio pin. Its Durations feed the Length Regulators and the duration loss's Targets. The "
        "search runs on the run's device, frame by frame over every character and row.",
        "Text Embedding -> Transformer Encoder -> Time Distributed (Mel bins) = Means -> Monotonic Alignment (Frames "
        "= the audio through the Mel node); Means -> Length Regulator (Durations = the aligner's) -> MSE Loss on the "
        "audio; the encodings -> Length Regulator -> decoder -> L1 Loss on the audio; a duration head -> MSE Loss "
        "(targets log1p) with the aligner's Durations as Targets",
        {{"Means", PinType::Tensor, true,
          "Each character's Mel mean [characters, F], made by the model (a Time Distributed with as many units as "
          "the Mel node has bins)."},
         {"Frames", PinType::Tensor, true,
          "The recordings' Mel frames [frames, F]: the Data Loader's audio pin through the Mel node."}},
        {{"Durations", PinType::Tensor, false,
          "Frames per character [characters], whole numbers, 0 after the text: to the Length Regulators' Durations "
          "and the duration loss's Targets."}},
        {},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::DurationAverage, NodeCategory::Layers, "Duration Average", ICON_FA_WAVE_SQUARE,
        {"duration_average", "duration average", "average", "pitch", "durations", "speech", "tts", "fastpitch",
         "fastspeech"}, 0, false,
        "Averages the recordings' pitch over each character's frames: Values and Weights [frames] -> [characters, 1]",
        "One pitch per character (FastPitch): for each character, the average of the Values over its frames, counting "
        "each frame by its Weights (voiced or not), and 0 for a character without a voiced frame. Training, "
        "Evaluate and Run Test read the recordings' pitch; Speak has no recording and reads Predicted, the pitch "
        "head's value, in its place. The output is a value per character again, so the layers after it read the text's "
        "lengths. Lead it through a layer that makes it as wide as the encodings, Add it to them, and give the sum to "
        "the decoder's Length Regulator; it is also the Targets of the pitch head's loss. No gradient flows through "
        "it. One batched matmul on the run's device.",
        "Pitch -> Duration Average (Durations = the aligner's, Predicted = the pitch head) -> Conv1D (as wide as the "
        "encodings, padding same) -> Add with the encodings -> the decoder's Length Regulator; the pitch head -> MSE "
        "Loss (weight 0.1) with this node's output as Targets",
        {{"Values", PinType::Tensor, true,
          "The recordings' pitch, one value per Mel frame [frames, 1]: the Pitch node's Pitch output."},
         {"Weights", PinType::Tensor, false,
          "How much each frame counts [frames, 1]: the Pitch node's Voiced output, so unvoiced frames stay out. "
          "Without it every frame counts, the unvoiced ones as average pitch."},
         {"Durations", PinType::Tensor, true,
          "Frames per character [characters], whole numbers: a Monotonic Alignment's Durations (Align mode) or the "
          "Data Loader's durations pin (durations From a column)."},
         {"Predicted", PinType::Tensor, false,
          "A pitch head's prediction [characters] or [characters, 1] (Time Distributed, 1 unit), made from the text "
          "before the Add. Read by Speak only; without it the model trains and cannot speak."}},
        {{"Average", PinType::Tensor, true,
          "One value per character [characters, 1], 0 after the text: to the layer before the Add and to the pitch "
          "loss's Targets."}},
        {},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::LinearAttention, NodeCategory::Attention, "Linear Attention", ICON_FA_BULLSEYE,
        {"attention", "linear_attention", "linear-attention", "kernel attention", "transformer"}, 0, false,
        "Trainable self-attention whose cost grows linearly with sequence length",
        "Self-attention without softmax (Katharopoulos et al. 2020): per head, "
        "out_i = phi(q_i) . sum_j phi(k_j) v_j^T / (phi(q_i) . sum_j phi(k_j) + eps), with learned "
        "projections W_q, W_k, W_v, W_o and phi = elu(x) + 1 or relu(x). Each head summarises keys and values "
        "once, so the cost is O(length x head_dim^2) instead of O(length^2): use it for long sequences where "
        "Multi-Head Attention runs out of memory. Causal attends to earlier positions only (computed as a "
        "masked length x length product). Input and output are [batch, length, embed_dim]. Code export does "
        "not support it yet.",
        "",
        {{"Input", PinType::Tensor, true, "Sequence [batch, length, embed_dim]."}},
        {{"Output", PinType::Tensor, true, "Attention result [batch, length, embed_dim]."}},
        {{"embed_dim", "int", "512", "Feature width of the input sequence", {}, "1-65536",
          "Embedding Dimension", "Attention", true, false},
         {"num_heads", "int", "8", "Number of heads; embed_dim must divide evenly", {}, "1-4096",
          "Attention Heads", "Attention", true, false},
         {"feature_map", "enum", "elu", "Kernel feature map phi: elu = elu(x) + 1 (always positive), relu = max(x, 0)",
          {"elu", "relu"}, "", "Feature Map", "Attention", true, false},
         {"eps", "float", "1e-6", "Added to each normaliser to avoid division by zero", {}, "0.0-1.0",
          "Epsilon", "Advanced", false, true},
         {"causal", "bool", "false", "Attend to the current and earlier positions only. Off: every position. On "
          "padded token rows the padded keys are left out of the sums either way.", {}, "",
          "Causal", "Attention", false, false},
         {"use_bias", "bool", "true", "Enable bias in the Q, K, V and output projections", {}, "",
          "Use Bias", "Advanced", false, true}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::MaxPool2D, NodeCategory::Pooling, "MaxPool2D", ICON_FA_COMPRESS,
        {"maxpool", "pooling"}, 0, false,
        "Keeps the largest value of each pooling window",
        "Reduces height and width by the stride (PyTorch MaxPool2d rules); the channel count "
        "stays. Runs on ArrayFire.", "",
        {{"Input", PinType::Tensor, true, "Image feature map [H, W, C] per sample."}},
        {{"Output", PinType::Tensor, true,
          "Pooled feature map [H', W', C]."}},
        {{"pool_size", "int", "2", "Square pooling-window size", {}, "1-1048576",
          "Pool Size", "Pooling", true, false},
         {"stride", "int", "2", "Spatial pooling stride", {}, "1-1048576",
          "Stride", "Pooling", true, false},
         {"padding", "int", "0", "Cells added on every side before pooling, at most half the pool size "
          "(torch padding). ResNet's first pool is size 3, stride 2, padding 1", {}, "0-524288",
          "Padding", "Pooling", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::AvgPool2D, NodeCategory::Pooling, "AvgPool2D", ICON_FA_COMPRESS,
        {"avgpool", "average", "pooling"}, 0, false,
        "Averages each pooling window",
        "Reduces height and width by the stride (PyTorch AvgPool2d rules); the channel count "
        "stays. Runs on ArrayFire.", "",
        {{"Input", PinType::Tensor, true, "Image feature map [H, W, C] per sample."}},
        {{"Output", PinType::Tensor, true,
          "Pooled feature map [H', W', C]."}},
        {{"pool_size", "int", "2", "Square pooling-window size", {}, "1-1048576",
          "Pool Size", "Pooling", true, false},
         {"stride", "int", "2", "Spatial pooling stride", {}, "1-1048576",
          "Stride", "Pooling", true, false},
         {"padding", "int", "0", "Cells added on every side before pooling, at most half the pool size "
          "(torch padding). ResNet's first pool is size 3, stride 2, padding 1", {}, "0-524288",
          "Padding", "Pooling", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::MaxPool1D, NodeCategory::Pooling, "Max Pool 1D", ICON_FA_COMPRESS,
        {"maxpool", "pooling", "1d", "sequence", "audio", "conv1d"}, 0, false,
        "Keeps the largest value of each window along a sequence's steps: [L, C] -> [L_out, C]",
        "torch.nn.MaxPool1d(pool_size, stride, padding) on [N, C, L]: L_out = floor((L + 2p - pool_size) / "
        "stride) + 1, the channels stay (ceil_mode off). Runs after a Conv1D or on any other sequence; an LSTM, "
        "attention or another layer that reads steps can follow it, and a Dense after a Flatten or Global Avg / "
        "Max Pool. The gradient goes to the first step holding the "
        "window's maximum, as torch. When the batch carries each row's length (Whole clip audio, padded token "
        "rows) a row's windows read only its own steps, so the padding never wins, and its outputs after its "
        "own are 0. Runs on the run's device.",
        "Mel Spectrogram -> Normalize -> Conv1D -> ReLU -> Max Pool 1D -> Conv1D -> Global Max Pool -> Dense",
        {{"Input", PinType::Tensor, true, "[L, C] sequence: a Conv1D's output, the model's input rows, or any layer's steps"}},
        {{"Output", PinType::Tensor, true,
          "[L_out, C] sequence; connect any layer that reads steps, or Flatten or Global Avg / Max Pool before a "
          "Dense"}},
        {{"pool_size", "int", "2", "Window width along the sequence", {}, "1-1048576",
          "Pool Size", "Pooling", true, false},
         {"stride", "int", "2", "Step between windows (torch's default is the pool size)", {}, "1-1048576",
          "Stride", "Pooling", true, false},
         {"padding", "int", "0", "Steps added at each end before pooling, never the maximum, at most half the "
          "pool size (torch padding)", {}, "0-524288", "Padding", "Pooling", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::AvgPool1D, NodeCategory::Pooling, "Avg Pool 1D", ICON_FA_COMPRESS,
        {"avgpool", "average", "pooling", "1d", "sequence", "audio", "conv1d"}, 0, false,
        "Averages each window along a sequence's steps: [L, C] -> [L_out, C]",
        "torch.nn.AvgPool1d(pool_size, stride, padding) on [N, C, L]: L_out = floor((L + 2p - pool_size) / "
        "stride) + 1, the channels stay (ceil_mode off, count_include_pad on: the window's sum over pool_size, "
        "zero padding included). Runs after a Conv1D or on any other sequence; an LSTM, attention or another "
        "layer that reads steps can follow it, and a Dense after a Flatten or Global Avg / Max Pool. When the "
        "batch carries each row's length (Whole clip audio, padded token "
        "rows) a row's windows read only its own steps (the padding counts as zeros, as torch pads the row "
        "alone), and its outputs after its own are 0. Runs on the run's device.",
        "MFCC -> Normalize -> Conv1D -> ReLU -> Avg Pool 1D -> Conv1D -> Global Avg Pool -> Dense",
        {{"Input", PinType::Tensor, true, "[L, C] sequence: a Conv1D's output, the model's input rows, or any layer's steps"}},
        {{"Output", PinType::Tensor, true,
          "[L_out, C] sequence; connect any layer that reads steps, or Flatten or Global Avg / Max Pool before a "
          "Dense"}},
        {{"pool_size", "int", "2", "Window width along the sequence", {}, "1-1048576",
          "Pool Size", "Pooling", true, false},
         {"stride", "int", "2", "Step between windows (torch's default is the pool size)", {}, "1-1048576",
          "Stride", "Pooling", true, false},
         {"padding", "int", "0", "Zero steps added at each end before pooling, at most half the pool size "
          "(torch padding)", {}, "0-524288", "Padding", "Pooling", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::GlobalMaxPool, NodeCategory::Pooling, "Global Max Pool", ICON_FA_COMPRESS,
        {"global", "max", "pooling", "max over time", "sequence", "audio"}, 0, false,
        "Takes each channel's maximum over H and W ([H,W,C] -> [C]), over L ([L,C] -> [C]), or each feature's "
        "maximum over a sequence's steps ([steps,F] -> [F])",
        "torch adaptive_max_pool2d(x, 1).flatten(1) (adaptive_max_pool1d after Conv1D): ends the "
        "convolution section the way Flatten does, with one value per channel. On a sequence (audio features, "
        "an Embedding's token vectors, a recurrent layer that returns its sequences, an attention or Transformer "
        "layer) it takes each feature's maximum over the steps, x.max(dim=1).values; when the batch carries each row's "
        "length (Whole clip audio, padded token rows) only the row's own steps count, so the padding never wins, "
        "whatever it holds. The gradient goes to the first step holding the maximum (as torch.max(dim)); a tie "
        "gives it to the earliest step only. Runs on the run's device.", "",
        {{"Input", PinType::Tensor, true,
          "[H,W,C] feature map, [L,C] sequence from a convolution layer, or a sequence's [steps, features]"}},
        {{"Output", PinType::Tensor, true, "[C] channel maxima ([F] feature maxima); connect a Dense layer"}},
        {}, NodeImplementationStatus::Implemented});

    {
        ParameterDefinition statistics{"statistics", "enum", "mean",
                                       std::string("What each feature gives. Mean: its average. Mean + std "
                                                   "(statistics pooling, x-vector): its average, then its standard "
                                                   "deviation, twice the features, so the Dense after it takes 2F "
                                                   "inputs. The std is the population one, sqrt(variance + ") +
                                           kSequencePoolStdEpsilonText +
                                           "), over the same steps as the mean; a row of one step gives sqrt(" +
                                           kSequencePoolStdEpsilonText +
                                           "). Mean + std pools a sequence or a Conv1D's output, not an [H,W,C] "
                                           "feature map",
                                       {"mean", "mean_std"}, "", "Statistics", "Pooling", false, false};
        statistics.enum_labels = {"Mean", "Mean + std"};
        RegisterNode({NodeType::GlobalAvgPool, NodeCategory::Pooling, "Global Avg Pool", ICON_FA_COMPRESS,
            {"global", "average", "pooling", "mean over time", "statistics pooling", "x-vector", "std", "sequence",
             "audio"}, 0, false,
            "Averages each channel over H and W ([H,W,C] -> [C]), over L ([L,C] -> [C]), or each feature over a "
            "sequence's steps ([steps,F] -> [F], or [2F] with its std)",
            "torch adaptive_avg_pool2d(x, 1).flatten(1): ends the convolution section the way Flatten "
            "does, with one value per channel instead of H x W x C, so the Dense after it needs C inputs. On a "
            "sequence (audio features, an Embedding's token vectors, a recurrent layer that returns its sequences, "
            "an attention or Transformer layer) it averages each feature over the steps, x.mean(dim=1); when the "
            "batch carries each row's length (Whole clip audio, padded token rows) a row's mean is the sum of its "
            "own steps divided by its own length, and the padding is never read (its gradient is 0). Statistics "
            "Mean + std adds each feature's standard deviation over the same steps. Runs on the run's device.",
            "MFCC -> Normalize -> Global Avg Pool (Mean + std) -> Dense",
            {{"Input", PinType::Tensor, true,
              "[H,W,C] feature map from a convolution, pooling or normalisation layer, [L,C] from Conv1D, or a "
              "sequence's [steps, features]"}},
            {{"Output", PinType::Tensor, true,
              "[C] channel averages ([F] feature means; [2F] means then stds with Mean + std); connect a Dense "
              "layer"}},
            {statistics}, NodeImplementationStatus::Implemented});
    }

    {
        ParameterDefinition attention{kAttentionSizeParameter, "int", "128",
                                      "The width of the small layer that weighs the moments. 128 is usual; more tells "
                                      "moments apart more finely and costs more",
                                      {}, "1-65536", "Attention size", "Pooling", false, false};
        ParameterDefinition context{kAttentionContextParameter, "bool", "true",
                                    "Weigh each moment against the clip's own mean and spread, not on its own: the layer "
                                    "then knows what is usual for this clip (the ECAPA-TDNN way)",
                                    {}, "", "Know the whole clip", "Pooling", false, false};
        RegisterNode({NodeType::AttentivePool, NodeCategory::Pooling, "Attentive Pool", ICON_FA_CHART_SIMPLE,
            {"attentive", "attention", "statistics pooling", "asp", "pooling", "mean over time", "std", "speaker",
             "voice", "ecapa", "x-vector", "sequence", "audio"}, 0, false,
            "The mean and the spread of each channel over time, where the model learns which moments count "
            "([steps, C] -> [2C])",
            std::string("Every channel gets its own weight for every step, from a small layer: Dense(attention size), "
            "Tanh, Dense(C), then Softmax over the clip's own steps. Gives the weighted means, then the weighted "
            "stds, sqrt(variance + ") + kSequencePoolStdEpsilonText + "). When the batch carries each row's length "
            "(Whole clip audio, padded token rows) the padding is never read. Global Avg Pool with Mean + std is the "
            "same with every moment weighing the same. Runs on the run's device.",
            "Mel -> Conv1D -> ReLU -> Attentive Pool -> Dense",
            {{"Input", PinType::Tensor, true,
              "[steps, channels]: a Conv1D's output, audio features, token vectors, or a recurrent layer that returns "
              "its sequences"}},
            {{"Output", PinType::Tensor, true, "[2C]: the means, then the stds; connect a Dense layer"}},
            {attention, context}, NodeImplementationStatus::Implemented});
    }

    RegisterNode({NodeType::AdaptiveAvgPool, NodeCategory::Pooling,
        "Adaptive Average Pool", ICON_FA_COMPRESS,
        {"pooling", "adaptive", "average"}, 0, false,
        "Average-pools any [H,W,C] feature map to output_size x output_size",
        "torch.nn.AdaptiveAvgPool2d(output_size): output cell i averages input rows "
        "floor(i x H / s) .. ceil((i + 1) x H / s) - 1 (likewise columns), so any input size gives the "
        "same output size. Stays in the convolution section: Flatten or a global pool still ends it.",
        "",
        {{"Input", PinType::Tensor, true, "[H,W,C] feature map"}},
        {{"Output", PinType::Tensor, true, "[output_size, output_size, C] feature map"}},
        {{"output_size", "int", "1", "Output height and width", {}, "1-1048576",
          "Output Size", "Pooling", true, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ConvTranspose2D, NodeCategory::Upsampling, "ConvTranspose2D", ICON_FA_EXPAND,
        {"convtranspose", "transposed", "convolution", "upsample"}, 0, false,
        "Transposed convolution: learned upsampling",
        "Enlarges the sample by the stride (PyTorch ConvTranspose2d rules: (H-1)*stride - "
        "2*padding + kernel + output_padding) with out_channels channels. The input channel "
        "count comes from the layer before it. Runs on ArrayFire.",
        "",
        {{"Input", PinType::Tensor, true,
          "Image feature map [H, W, C] per sample."}},
        {{"Output", PinType::Tensor, true,
          "Upsampled feature map [H', W', out_channels]."}},
        {{"in_channels", "int", "64", "Expected input channels (the compiler uses the actual count)", {}, "1-1048576",
          "Input Channels", "Transposed Convolution", true, false},
         {"out_channels", "int", "32", "Output channels", {}, "1-1048576",
          "Output Channels", "Transposed Convolution", true, false},
         {"kernel_size", "int", "3", "Square kernel size", {}, "1-1048576",
          "Kernel Size", "Transposed Convolution", true, false},
         {"stride", "int", "2", "Spatial stride (the upsampling factor)", {}, "1-1048576",
          "Stride", "Transposed Convolution", true, false},
         {"padding", "int", "1", "Symmetric input padding", {}, "0-1048576",
          "Padding", "Transposed Convolution", true, false},
         {"output_padding", "int", "1", "Extra size on one side of the output (smaller than the stride)", {}, "0-1048576",
          "Output Padding", "Transposed Convolution", true, false},
         {"use_bias", "bool", "true", "Adds a learned value per output channel. Turn it off when a BatchNorm "
          "follows (the BatchNorm's shift does the same job), as torchvision's ResNet and MobileNet do", {}, "",
          "Bias", "Transposed Convolution", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Upsample, NodeCategory::Upsampling, "Upsample", ICON_FA_EXPAND,
        {"upsample", "resize", "interpolate"}, 0, false,
        "Enlarge the sample by a whole factor",
        "Nearest or bilinear interpolation on ArrayFire; height and width are multiplied by the "
        "scale factor, the channels stay. Interpolation codes: 0=nearest, 1=bilinear.",
        "",
        {{"Input", PinType::Tensor, true,
          "Image feature map [H, W, C] per sample."}},
        {{"Output", PinType::Tensor, true,
          "Upsampled feature map [H*scale, W*scale, C]."}},
        {{"scale_factor", "int", "2", "Positive spatial scale", {}, "1-1048576",
          "Scale Factor", "Upsampling", true, false},
         {"mode", "enum", "0", "Interpolation: 0=nearest, 1=bilinear",
          {"0", "1"}, "", "Interpolation Mode", "Upsampling", true, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::PixelShuffle, NodeCategory::Upsampling, "Pixel Shuffle", ICON_FA_EXPAND,
        {"pixel", "shuffle", "subpixel", "upsample"}, 0, false,
        "Depth to space: trade channels for resolution",
        "Rearranges channels into a larger sample (PyTorch PixelShuffle): the channel count must "
        "be divisible by the square of the upscale factor. Runs on ArrayFire.",
        "",
        {{"Input", PinType::Tensor, true,
          "Image feature map [H, W, C] per sample, C divisible by upscale_factor squared."}},
        {{"Output", PinType::Tensor, true,
          "Feature map [H*r, W*r, C/r^2]."}},
        {{"upscale_factor", "int", "2", "Positive spatial upscale factor", {}, "1-1048576",
          "Upscale Factor", "Upsampling", true, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Flatten, NodeCategory::ShapeOps, "Flatten", ICON_FA_ARROWS_LEFT_RIGHT,
        {"flatten", "reshape"}, 0, false, "Collapse each sample to one feature dimension",
        "On a Conv1D's [L, C] steps the output is one channel after another, torch.flatten(1) of [N, C, L]. It needs "
        "every row to have the same number of steps: on Whole clip audio use a Global Avg / Max Pool. "
        "Padded token rows keep one width, and the steps after a row's own are 0.", "",
        {{"Input", PinType::Tensor, true, "Tensor with one or more sample dimensions"}},
        {{"Output", PinType::Tensor, true, "Tensor with sample dimensions flattened to one"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Reshape, NodeCategory::ShapeOps, "Reshape", ICON_FA_ARROWS_LEFT_RIGHT,
        {"reshape", "view", "shape", "tensor"}, 0, false, "Reshape each sample without changing its element count", "", "",
        {{"Input", PinType::Tensor, true, "Tensor whose sample shape will be changed"}},
        {{"Output", PinType::Tensor, true, "Tensor with the requested sample shape"}},
        {{"shape", "string", "", "Comma-separated target sample dimensions; one dimension may be -1", {}, "", "Target Shape", "Shape", true, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::View, NodeCategory::ShapeOps, "View", ICON_FA_ARROWS_LEFT_RIGHT,
        {"view", "reshape", "shape", "tensor"}, 0, false, "View each sample with a different shape", "", "",
        {{"Input", PinType::Tensor, true, "Tensor whose sample shape will be changed"}},
        {{"Output", PinType::Tensor, true, "Tensor viewed with the requested sample shape"}},
        {{"shape", "string", "", "Comma-separated target sample dimensions; one dimension may be -1", {}, "", "Target Shape", "Shape", true, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Permute, NodeCategory::ShapeOps, "Permute", ICON_FA_SHUFFLE,
        {"permute", "transpose", "axes", "shape", "tensor"}, 0, false, "Reorder every sample dimension", "", "",
        {{"Input", PinType::Tensor, true, "Tensor whose sample dimensions will be reordered"}},
        {{"Output", PinType::Tensor, true, "Tensor with dimensions in the requested order"}},
        {{"dims", "string", "", "Comma-separated dimension order containing every input axis once", {}, "", "Dimension Order", "Shape", true, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Squeeze, NodeCategory::ShapeOps, "Squeeze", ICON_FA_COMPRESS,
        {"squeeze", "shape", "dimension", "tensor"}, 0, false, "Remove singleton sample dimensions", "", "",
        {{"Input", PinType::Tensor, true, "Tensor containing one or more size-one dimensions"}},
        {{"Output", PinType::Tensor, true, "Tensor with selected singleton dimensions removed"}},
        {{"dim", "int", "-1", "Dimension to remove, or -1 to remove all singleton dimensions", {}, "", "Dimension", "Shape"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Unsqueeze, NodeCategory::ShapeOps, "Unsqueeze", ICON_FA_EXPAND,
        {"unsqueeze", "shape", "dimension", "tensor"}, 0, false, "Insert a singleton sample dimension", "", "",
        {{"Input", PinType::Tensor, true, "Tensor whose sample rank will be increased"}},
        {{"Output", PinType::Tensor, true, "Tensor with a size-one dimension inserted"}},
        {{"dim", "int", "0", "Position at which to insert the singleton dimension", {}, "", "Dimension", "Shape"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Split, NodeCategory::ShapeOps, "Split", ICON_FA_CODE_BRANCH,
        {"split", "chunk", "branch", "shape", "tensor"}, 0, false,
        "Split a tensor in two along a sample dimension", "", "",
        {{"Input", PinType::Tensor, true, "Tensor to split"}},
        {{"Output 1", PinType::Tensor, true, "The first split_size entries along dim"},
         {"Output 2", PinType::Tensor, false, "The remaining entries along dim (may stay unconnected)"}},
        {{"split_size", "int", "2", "Entries in Output 1; Output 2 takes the rest", {}, "1-1048576",
          "Split size", "Split", true, false},
         {"dim", "int", "1", "Batched dimension to split (1 = features; 3 = the channels of [batch, height, width, channel] pictures; 0, the batch, is refused)", {}, "",
          "Dimension", "Split", true, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Concatenate, NodeCategory::MergeOps, "Concatenate", ICON_FA_CODE_BRANCH,
        {"concatenate", "concat", "cat", "merge", "tensor"}, 0, false, "Concatenate tensors along a dimension",
        "Word + part-of-speech tagging: a Word Embedding into Input 1 and a POS Embedding into Input 2, both reading "
        "the DataLoader's Data output and feeding only this node, with dim = -1 and the POS column set in the Data "
        "Input's Sequence columns, train as one fused word + POS layer. Any other Concatenate that an Embedding feeds "
        "directly, with no layer between them, is refused, and Properties says what to rewire. "
        "Branches of Conv1D layers join after their global pools or Flatten with dim = 1, or before them with dim = 2 "
        "(the channels side by side, when every branch keeps the same steps of every row). Branches of Conv2D layers join "
        "their channels with dim = 3.",
        "Embedding -> three branches of Conv1D (kernel 3, 4 or 5) -> ReLU -> Global Max Pool -> Concatenate -> Dense",
        {{"Input 1", PinType::Tensor, true, "First input"}, {"Input 2", PinType::Tensor, true, "Second input"},
         {"Input 3+", PinType::Tensor, false, "Optional additional inputs", true, 0, -1}},
        {{"Output", PinType::Tensor, true, "Concatenated"}},
        {{"dim", "int", "1", "Batched dimension the inputs are joined on; they must agree on every other one. 1: the "
          "values of [batch, features] rows, or the steps of [batch, steps, channels]; 2: the channels of steps; 3: the "
          "channels of [batch, height, width, channel] pictures; -1: the last dimension", {}, ""}},
        NodeImplementationStatus::Implemented});

    // Add, Multiply and Average of branches on steps (sequence_paths.cpp
    // SequenceMergeRefusal).
    constexpr const char* kMergeOfSteps =
        "Branches on a sequence's steps need the same steps of every row: Conv1D and pool layers with one stride, and "
        "padding that keeps as many steps in each branch, or Compile refuses the merge and names both. A residual "
        "around a Conv1D: padding 'same', stride 1 and as many filters as its input has channels.";

    RegisterNode({NodeType::Add, NodeCategory::MergeOps, "Add", ICON_FA_PLUS,
        {"add", "sum", "merge", "tensor"}, 0, false, "Add tensors elementwise; inputs of one rank may differ where one is 1 (broadcast as in PyTorch)", kMergeOfSteps, "",
        {{"Input 1", PinType::Tensor, true, "First input"}, {"Input 2", PinType::Tensor, true, "Second input"},
         {"Input 3+", PinType::Tensor, false, "Optional additional inputs", true, 0, -1}},
        {{"Output", PinType::Tensor, true, "Sum"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Multiply, NodeCategory::MergeOps, "Multiply", ICON_FA_XMARK,
        {"multiply", "mul", "product", "merge", "tensor"}, 0, false, "Multiply tensors elementwise; inputs of one rank may differ where one is 1 (broadcast as in PyTorch)", kMergeOfSteps, "",
        {{"Input 1", PinType::Tensor, true, "First input"}, {"Input 2", PinType::Tensor, true, "Second input"},
         {"Input 3+", PinType::Tensor, false, "Optional additional inputs", true, 0, -1}},
        {{"Output", PinType::Tensor, true, "Product"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Average, NodeCategory::MergeOps, "Average", ICON_FA_CALCULATOR,
        {"average", "mean", "merge", "tensor"}, 0, false, "Average tensors elementwise; inputs of one rank may differ where one is 1 (broadcast as in PyTorch)", kMergeOfSteps, "",
        {{"Input 1", PinType::Tensor, true, "First input"}, {"Input 2", PinType::Tensor, true, "Second input"},
         {"Input 3+", PinType::Tensor, false, "Optional additional inputs", true, 0, -1}},
        {{"Output", PinType::Tensor, true, "Average"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorSum, NodeCategory::Analytics, "Tensor Sum", ICON_FA_CALCULATOR,
        {"tensor", "sum", "reduce", "reduction"}, 0, false, "Sum values along sample dimensions", "", "",
        {{"Input", PinType::Tensor, true, "Tensor whose sample dimensions will be reduced"}},
        {{"Output", PinType::Tensor, true, "Reduced tensor with the batch dimension preserved"}},
        {{"dim", "int", "-1", "Sample dimension to reduce, or -1 for all sample values", {}, "", "Dimension", "Reduction"},
         {"keepdim", "bool", "false", "Retain reduced sample dimensions with size one", {}, "", "Keep Dimension", "Reduction"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorMean, NodeCategory::Analytics, "Tensor Mean", ICON_FA_CALCULATOR,
        {"tensor", "mean", "average", "reduce", "reduction"}, 0, false, "Average values along sample dimensions", "", "",
        {{"Input", PinType::Tensor, true, "Tensor whose sample dimensions will be reduced"}},
        {{"Output", PinType::Tensor, true, "Reduced tensor with the batch dimension preserved"}},
        {{"dim", "int", "-1", "Sample dimension to reduce, or -1 for all sample values", {}, "", "Dimension", "Reduction"},
         {"keepdim", "bool", "false", "Retain reduced sample dimensions with size one", {}, "", "Keep Dimension", "Reduction"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorMax, NodeCategory::Analytics, "Tensor Max", ICON_FA_CALCULATOR,
        {"tensor", "max", "maximum", "reduce", "reduction"}, 0, false, "Take the maximum along sample dimensions", "", "",
        {{"Input", PinType::Tensor, true, "Tensor whose sample dimensions will be reduced"}},
        {{"Output", PinType::Tensor, true, "Reduced tensor with the batch dimension preserved"}},
        {{"dim", "int", "-1", "Sample dimension to reduce, or -1 for all sample values", {}, "", "Dimension", "Reduction"},
         {"keepdim", "bool", "false", "Retain reduced sample dimensions with size one", {}, "", "Keep Dimension", "Reduction"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorMin, NodeCategory::Analytics, "Tensor Min", ICON_FA_CALCULATOR,
        {"tensor", "min", "minimum", "reduce", "reduction"}, 0, false, "Take the minimum along sample dimensions", "", "",
        {{"Input", PinType::Tensor, true, "Tensor whose sample dimensions will be reduced"}},
        {{"Output", PinType::Tensor, true, "Reduced tensor with the batch dimension preserved"}},
        {{"dim", "int", "-1", "Sample dimension to reduce, or -1 for all sample values", {}, "", "Dimension", "Reduction"},
         {"keepdim", "bool", "false", "Retain reduced sample dimensions with size one", {}, "", "Keep Dimension", "Reduction"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorProd, NodeCategory::Analytics, "Tensor Prod", ICON_FA_CALCULATOR,
        {"tensor", "prod", "product", "reduce", "reduction"}, 0, false, "Multiply values along sample dimensions", "", "",
        {{"Input", PinType::Tensor, true, "Tensor whose sample dimensions will be reduced"}},
        {{"Output", PinType::Tensor, true, "Reduced tensor with the batch dimension preserved"}},
        {{"dim", "int", "-1", "Sample dimension to reduce, or -1 for all sample values", {}, "", "Dimension", "Reduction"},
         {"keepdim", "bool", "false", "Retain reduced sample dimensions with size one", {}, "", "Keep Dimension", "Reduction"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorVar, NodeCategory::Analytics, "Tensor Var", ICON_FA_CALCULATOR,
        {"tensor", "var", "variance", "reduce", "reduction"}, 0, false, "Compute population variance along sample dimensions", "", "",
        {{"Input", PinType::Tensor, true, "Tensor whose sample dimensions will be reduced"}},
        {{"Output", PinType::Tensor, true, "Population variance with the batch dimension preserved"}},
        {{"dim", "int", "-1", "Sample dimension to reduce, or -1 for all sample values", {}, "", "Dimension", "Reduction"},
         {"keepdim", "bool", "false", "Retain reduced sample dimensions with size one", {}, "", "Keep Dimension", "Reduction"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorStd, NodeCategory::Analytics, "Tensor Std", ICON_FA_CALCULATOR,
        {"tensor", "std", "standard deviation", "reduce", "reduction"}, 0, false, "Compute population standard deviation along sample dimensions", "", "",
        {{"Input", PinType::Tensor, true, "Tensor whose sample dimensions will be reduced"}},
        {{"Output", PinType::Tensor, true, "Population standard deviation with the batch dimension preserved"}},
        {{"dim", "int", "-1", "Sample dimension to reduce, or -1 for all sample values", {}, "", "Dimension", "Reduction"},
         {"keepdim", "bool", "false", "Retain reduced sample dimensions with size one", {}, "", "Keep Dimension", "Reduction"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorBroadcastTo, NodeCategory::ShapeOps, "Tensor Broadcast To", ICON_FA_EXPAND,
        {"tensor", "broadcast", "shape", "expand"}, 0, false, "Broadcast tensor to a target shape", "", "",
        {{"Input", PinType::Tensor, true, "Tensor with dimensions compatible with the target shape"}},
        {{"Output", PinType::Tensor, true, "Tensor broadcast to the target sample shape"}},
        {{"shape", "string", "", "Comma-separated positive target sample dimensions", {}, "", "Target Shape", "Shape", true, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorExpand, NodeCategory::ShapeOps, "Tensor Expand", ICON_FA_EXPAND,
        {"tensor", "expand", "broadcast", "shape"}, 0, false, "Materialize tensor expanded to a target shape", "", "",
        {{"Input", PinType::Tensor, true, "Tensor with dimensions compatible with the target shape"}},
        {{"Output", PinType::Tensor, true, "Materialized tensor expanded to the target sample shape"}},
        {{"shape", "string", "", "Comma-separated positive target sample dimensions", {}, "", "Target Shape", "Shape", true, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorIndexSelect, NodeCategory::ShapeOps, "Tensor Index Select", ICON_FA_LIST_CHECK,
        {"tensor", "index", "select", "gather", "slice"}, 0, false, "Select entries along one dimension by index list", "", "",
        {{"Input", PinType::Tensor, true, "Tensor from which values will be selected"}},
        {{"Output", PinType::Tensor, true, "Tensor containing the selected entries"}},
        {{"dim", "int", "0", "Dimension along which to select", {}, "", "Dimension", "Selection"},
         {"indices", "string", "", "Comma-separated indices; negative indices count from the end", {}, "", "Indices", "Selection", true, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorPow, NodeCategory::Analytics, "Tensor Pow", ICON_FA_CALCULATOR,
        {"tensor", "pow", "power", "elementwise"}, 0, false, "Raise tensor values to a scalar power", "", "",
        {{"Input", PinType::Tensor, true, "Tensor values used as the power base"}},
        {{"Output", PinType::Tensor, true, "Elementwise power result with the same shape"}},
        {{"exponent", "float", "2.0", "Scalar exponent applied to every value", {}, "", "Exponent", "Operation"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorSqrt, NodeCategory::Analytics, "Tensor Sqrt", ICON_FA_CALCULATOR,
        {"tensor", "sqrt", "square root", "elementwise"}, 0, false, "Elementwise square root", "", "",
        {{"Input", PinType::Tensor, true, "Tensor containing non-negative values"}},
        {{"Output", PinType::Tensor, true, "Elementwise square root with the same shape"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorExp, NodeCategory::Analytics, "Tensor Exp", ICON_FA_CALCULATOR,
        {"tensor", "exp", "exponential", "elementwise"}, 0, false, "Elementwise exponential", "", "",
        {{"Input", PinType::Tensor, true, "Input tensor"}},
        {{"Output", PinType::Tensor, true, "Elementwise exponential with the same shape"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorLog, NodeCategory::Analytics, "Tensor Log", ICON_FA_CALCULATOR,
        {"tensor", "log", "natural log", "elementwise"}, 0, false, "Elementwise natural log", "", "",
        {{"Input", PinType::Tensor, true, "Tensor containing positive values"}},
        {{"Output", PinType::Tensor, true, "Elementwise natural logarithm with the same shape"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorAbs, NodeCategory::Analytics, "Tensor Abs", ICON_FA_CALCULATOR,
        {"tensor", "abs", "absolute", "elementwise"}, 0, false, "Elementwise absolute value", "", "",
        {{"Input", PinType::Tensor, true, "Input tensor"}},
        {{"Output", PinType::Tensor, true, "Elementwise absolute value with the same shape"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorSign, NodeCategory::Analytics, "Tensor Sign", ICON_FA_CALCULATOR,
        {"tensor", "sign", "elementwise"}, 0, false, "Elementwise sign", "", "",
        {{"Input", PinType::Tensor, true, "Input tensor"}},
        {{"Output", PinType::Tensor, true, "Elementwise sign values with the same shape"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorClip, NodeCategory::Analytics, "Tensor Clip", ICON_FA_CALCULATOR,
        {"tensor", "clip", "clamp", "elementwise"}, 0, false, "Clip tensor values to a scalar range", "", "",
        {{"Input", PinType::Tensor, true, "Tensor whose values will be clamped"}},
        {{"Output", PinType::Tensor, true, "Clamped tensor with the same shape"}},
        {{"min", "float", "0.0", "Inclusive lower bound", {}, "", "Minimum", "Range"},
         {"max", "float", "1.0", "Inclusive upper bound", {}, "", "Maximum", "Range"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorDot, NodeCategory::Analytics, "Tensor Dot", ICON_FA_CALCULATOR,
        {"tensor", "dot", "vector", "linalg"}, 0, false, "Compute vector or row-wise batch dot product", "", "",
        {{"A", PinType::Tensor, true, "Left 1D vector or [batch, features] tensor"},
         {"B", PinType::Tensor, true, "Right tensor with the same shape and data type as A"}},
        {{"Output", PinType::Tensor, true, "Scalar dot product or one result per batch row"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorBatchMatMul, NodeCategory::Analytics, "Tensor Batch MatMul", ICON_FA_CALCULATOR,
        {"tensor", "batch", "matmul", "matrix", "linalg", "bmm"}, 0, false,
        "Multiply two matrices per sample (torch.bmm)",
        "Per sample A [rows, inner] times B [inner, columns] gives [rows, columns]; A is the first input, B the "
        "second (the order matters). Both usually come from branches of the same graph. Trains: the gradient "
        "goes to both inputs (dA = G B^T, dB = A^T G).", "",
        {{"A", PinType::Tensor, true, "Left matrix per sample [batch, rows, inner]"},
         {"B", PinType::Tensor, true, "Right matrix per sample [batch, inner, columns], same data type"}},
        {{"Output", PinType::Tensor, true, "Batched matrix product [batch, rows, columns]"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorCompare, NodeCategory::Analytics, "Tensor Compare", ICON_FA_CALCULATOR,
        {"tensor", "compare", "greater", "less", "equal", "mask"}, 0, false, "Compare A with a scalar or a second tensor", "", "",
        {{"A", PinType::Tensor, true, "Left operand tensor"},
         {"B", PinType::Tensor, false, "Optional right operand tensor; when connected, Scalar is ignored"}},
        {{"Mask", PinType::Tensor, true, "Zero-or-one comparison mask matching the input shape"}},
        {{"op", "enum", ">", "Comparison applied to A and Scalar or A and B", {">", ">=", "<", "<=", "==", "!="}, "", "Operator", "Comparison"},
         {"scalar", "float", "0.0", "Right operand used when B is not connected", {}, "", "Scalar", "Comparison"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TensorLogicalMask, NodeCategory::Analytics, "Tensor Logical Mask", ICON_FA_CALCULATOR,
        {"tensor", "logical", "mask", "not", "and", "or"}, 0, false, "Invert one mask or combine two masks", "", "",
        {{"A", PinType::Tensor, true, "Left zero-or-nonzero mask"},
         {"B", PinType::Tensor, false, "Optional right mask required by and/or"}},
        {{"Mask", PinType::Tensor, true, "Zero-or-one logical mask matching the input shape"}},
        {{"op", "enum", "not", "Use not with A only; use and/or when B is connected", {"not", "and", "or"}, "", "Operator", "Logical"}},
        NodeImplementationStatus::Implemented});

    RegisterNode(WithPropertiesEditor({NodeType::Embedding, NodeCategory::Layers, "Embedding", ICON_FA_CUBES,
        {"embedding", "lookup", "token", "vocabulary", "pretrained"}, 0, false,
        "Look up trainable dense vectors for exact integer token IDs",
        "Accepts rank-1 or rank-2 token IDs and produces one Float32 vector per "
        "token. The table participates in optimizer updates unless a loaded "
        "pretrained matrix is frozen. Padding produces zeros and receives no gradient.", "",
        {{"Indices", PinType::Tensor, true,
          "Exact integer token IDs [sequence] or [batch, sequence]; Float32, Int32, and Int64 ingress are accepted."}},
        {{"Embeddings", PinType::Tensor, true,
          "Float32 vectors [sequence, embedding_dim] or [batch, sequence, embedding_dim]."}},
        {{"num_embeddings", "int", "10000", "Number of token rows in the lookup table: at least the Text Tokenizer's vocabulary size (its Max vocabulary size, 4 special tokens included, or its vocabulary file's tokens). Fewer is refused when the run starts (and when the graph compiles, if the tokenized table is loaded); compiling warns when it is below the tokenizer's Max vocabulary size. Token tagging and language models set it from the vocabulary built from the data, and the run log says so", {},
          "2-2147483647", "Vocabulary Size", "Shape", true, false},
         {"embedding_dim", "int", "256", "Features in each learned token vector", {},
          "1-2147483647", "Embedding Dimension", "Shape", true, false},
         {"padding_idx", "int", "-1", "Token row forced to zero and excluded from gradients; -1 disables padding. Use the Text Tokenizer's pad value (0 by default): another row is warned when the run starts, since the padding is then learned as a token", {},
          "", "Padding Index", "Lookup", false, false},
         {"max_norm", "float", "0", "Maximum L2 norm applied before lookup; 0 disables clipping", {},
          "0-3.402823e38", "Maximum Norm", "Lookup", false, true},
         {"freeze", "bool", "false", "Do not update a loaded pretrained table", {},
          "", "Freeze Loaded Weights", "Weights", false, false},
         {"weights_file", "file", "", "Optional whitespace-delimited Float32 matrix with num_embeddings rows and embedding_dim columns", {},
          "", "Pretrained Weights", "Weights", false, false},
         {"init_mode", "enum", "normal", "Starter-matrix mode used only by Build, Save, and Use in the configuration dialog", {"normal", "uniform", "one_hot"},
          "", "Starter Initialization", "Starter Matrix", false, true, ParameterConsumption::UiOnly},
         {"output_weights_file", "file", "", "Destination used only when the dialog builds a starter matrix", {},
          "", "Starter Matrix Output", "Starter Matrix", false, true, ParameterConsumption::UiOnly}},
        NodeImplementationStatus::Implemented}, NodePropertiesEditor::Dialog));
}

// =============================================================================
// Activation Nodes
// =============================================================================
void NodeMetadataRegistry::InitializeActivationNodes() {
    RegisterNode({NodeType::ReLU, NodeCategory::Activation, "ReLU", ICON_FA_BOLT,
        {"relu", "activation"}, 0, false, "ReLU activation", "", "",
        {{"Input", PinType::Tensor, true, "Input"}},
        {{"Output", PinType::Tensor, true, "Activated"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Sigmoid, NodeCategory::Activation, "Sigmoid", ICON_FA_BOLT,
        {"sigmoid", "logistic"}, 0, false,
        "Sigmoid activation: each value squeezed to 0..1",
        "As the last operation before BCE with Logits it is left out of the trained model (the loss applies the "
        "sigmoid itself); BCE Loss needs it right before; before Cross Entropy or Focal Loss it is warned (they "
        "apply softmax themselves).",
        "",
        {{"Input", PinType::Tensor, true, "Input"}},
        {{"Output", PinType::Tensor, true, "Activated"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Softmax, NodeCategory::Activation, "Softmax", ICON_FA_BOLT,
        {"softmax", "probability"}, 0, false,
        "Softmax activation: a probability distribution over the last axis",
        "As the last operation before Cross Entropy or Focal Loss it is left out of the trained model (the loss "
        "applies softmax itself); a Softmax inside the model stays. Softmax then Tensor Log gives the "
        "log-probabilities NLL Loss takes. Over one output it is always 1, and the graph is refused.",
        "",
        {{"Input", PinType::Tensor, true, "Input"}},
        {{"Output", PinType::Tensor, true, "Probabilities"}},
        {},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::GELU, NodeCategory::Activation, "GELU", ICON_FA_BOLT,
        {"gelu", "gaussian"}, 0, false, "GELU activation", "", "",
        {{"Input", PinType::Tensor, true, "Input"}},
        {{"Output", PinType::Tensor, true, "Activated"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Tanh, NodeCategory::Activation, "Tanh", ICON_FA_BOLT,
        {"tanh", "hyperbolic"}, 0, false, "Tanh activation", "", "",
        {{"Input", PinType::Tensor, true, "Input"}},
        {{"Output", PinType::Tensor, true, "Activated"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::LeakyReLU, NodeCategory::Activation, "Leaky ReLU", ICON_FA_BOLT,
        {"leaky", "relu"}, 0, false, "Leaky ReLU", "", "",
        {{"Input", PinType::Tensor, true, "Input"}},
        {{"Output", PinType::Tensor, true, "Activated"}},
        {{"negative_slope", "float", "0.01", "Non-negative slope for negative inputs", {}, "0-3.402823e38"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ELU, NodeCategory::Activation, "ELU", ICON_FA_BOLT,
        {"elu", "activation"}, 0, false, "Exponential linear unit", "", "",
        {{"Input", PinType::Tensor, true, "Input"}},
        {{"Output", PinType::Tensor, true, "Activated"}},
        {{"alpha", "float", "1.0", "Positive negative-saturation scale", {}, ">0"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::SELU, NodeCategory::Activation, "SELU", ICON_FA_BOLT,
        {"selu", "activation", "self-normalizing"}, 0, false, "Scaled exponential linear unit",
        "scale * (x if x > 0 else alpha * (exp(x) - 1)) with the fixed constants of Klambauer et al. "
        "(PyTorch SELU); keeps activations self-normalising in deep Dense stacks.", "",
        {{"Input", PinType::Tensor, true, "Input"}},
        {{"Output", PinType::Tensor, true, "Activated"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::PReLU, NodeCategory::Activation, "PReLU", ICON_FA_BOLT,
        {"prelu", "parametric", "relu", "activation"}, 0, false, "ReLU with a learned negative slope",
        "max(0, x) + a * min(0, x) with a learned (PyTorch PReLU): one shared slope, or one per feature "
        "of the input's dimension 1 ([batch, features] rows). Inside a convolution section only the "
        "shared slope applies.", "",
        {{"Input", PinType::Tensor, true, "Input"}},
        {{"Output", PinType::Tensor, true, "Activated"}},
        {{"num_parameters", "int", "1", "1 = one shared slope; otherwise one slope per input feature",
          {}, "1-1048576", "Slopes", "PReLU", true, false},
         {"init", "float", "0.25", "Initial value of every slope", {}, "", "Initial slope", "PReLU", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Swish, NodeCategory::Activation, "Swish", ICON_FA_BOLT,
        {"swish", "activation", "silu"}, 0, false, "Swish activation", "", "",
        {{"Input", PinType::Tensor, true, "Input"}},
        {{"Output", PinType::Tensor, true, "Activated"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Mish, NodeCategory::Activation, "Mish", ICON_FA_BOLT,
        {"mish", "activation"}, 0, false, "Mish activation", "", "",
        {{"Input", PinType::Tensor, true, "Input"}},
        {{"Output", PinType::Tensor, true, "Activated"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ReLU6, NodeCategory::Activation, "ReLU6", ICON_FA_BOLT,
        {"relu6", "relu 6", "capped relu", "activation", "mobilenet"}, 0, false,
        "ReLU6 activation: min(max(x, 0), 6)",
        "ReLU with a ceiling: 0 below 0, x up to 6, 6 above. "
        "MobileNetV1 and MobileNetV2 use it after every convolution. Same as torch.nn.ReLU6.",
        "Conv2D -> BatchNorm -> ReLU6",
        {{"Input", PinType::Tensor, true, "Input"}},
        {{"Output", PinType::Tensor, true, "A value between 0 and 6"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Hardsigmoid, NodeCategory::Activation, "Hardsigmoid", ICON_FA_BOLT,
        {"hardsigmoid", "hard sigmoid", "h-sigmoid", "activation", "gate", "mobilenet"}, 0, false,
        "Hardsigmoid activation: relu6(x + 3) / 6",
        "A sigmoid made of straight pieces: 0 below -3, 1 above 3, (x + 3) / 6 between. "
        "Cheap to compute; MobileNetV3 uses it as the gate of its Squeeze-Excitation blocks. Same as torch.nn.Hardsigmoid. "
        "As the last operation before BCE with Logits it is left out of the trained model, as a Sigmoid is.",
        "Dense -> Hardsigmoid",
        {{"Input", PinType::Tensor, true, "Input"}},
        {{"Output", PinType::Tensor, true, "A value between 0 and 1"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Hardswish, NodeCategory::Activation, "Hardswish", ICON_FA_BOLT,
        {"hardswish", "hard swish", "h-swish", "activation", "mobilenet"}, 0, false,
        "Hardswish activation: x * relu6(x + 3) / 6",
        "Swish with its sigmoid replaced by a straight piece: 0 below -3, x above 3, x * (x + 3) / 6 between. "
        "Cheap to compute; MobileNetV3 and EfficientNet-Lite use it. Same as torch.nn.Hardswish.",
        "Conv2D -> BatchNorm -> Hardswish",
        {{"Input", PinType::Tensor, true, "Input"}},
        {{"Output", PinType::Tensor, true, "Activated"}},
        {}, NodeImplementationStatus::Implemented});
}

// =============================================================================
// Training Nodes
// =============================================================================
void NodeMetadataRegistry::InitializeTrainingNodes() {
    // MSE, L1, Smooth L1 and Huber Loss read each row's length (TOFIX251
    // 251.14): their reduction over a padded target, and log(1 + target).
    ParameterDefinition regression_reduction{
        "reduction", "enum", "mean",
        "mean: the average of every value; on a padded target (a Sound or a Number list pin) the "
        "average over each row's real steps only, as PyTorch's masked mean. sum: the sum of the same values. none: "
        "a value each, which training refuses (it needs one number)",
        {"mean", "sum", "none"}, ""};
    ParameterDefinition regression_targets{
        cyxwiz::kLossTargetsParameter, "enum", "as_is",
        "What the loss compares the predictions with: the targets as they are, or log(1 + target), taken on the "
        "device when each batch is read. log(1 + target) is only for frames counted for each character: a Number "
        "list counted in a sound, or a Monotonic Alignment's Durations (as log frames long and short ones weigh "
        "alike); Compile refuses it on any other target. "
        "MAE and RMSE are then in the same log units",
        {"as_is", cyxwiz::kLossTargetsLog1p}, ""};
    regression_targets.display_name = "Targets";
    regression_targets.enum_labels = {"As they are", "log(1 + target)"};

    RegisterNode({NodeType::MSELoss, NodeCategory::Training, "MSE Loss", ICON_FA_CHART_LINE,
        {"mse", "loss", "regression", "criterion", "objective", "optimization"},
        0, false, "Squared-error loss for same-shaped numeric predictions and targets. On images or audio the targets are the numbers of the labels CSV, or of class folders named by numbers (7, 21); folders named by words are refused. A padded target (a Sound or a Number list pin of the Data Loader) is averaged over each row's real steps only", "", "",
        {{"Predictions", PinType::Tensor, true, "Numeric model predictions"},
         {"Targets", PinType::Labels, true, "Same-shaped numeric target values. A pin of the Data Loader that the model reads too (the Data of a table or a picture set, a Numbers or a Picture pin) makes the model learn its own input: no label is needed, and Run Test gives each row its error. A Sound or a Number list pin, padded after each row's steps, is read over each row's real steps only: the prediction gives the same values a step (or one more axis of size 1)"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {regression_reduction, regression_targets},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::CrossEntropyLoss, NodeCategory::Training, "CrossEntropy / Token CE", ICON_FA_CHART_PIE,
        {"crossentropy", "cross entropy", "ce", "classification", "multiclass",
         "token loss", "sequence", "ner", "criterion", "objective",
         "optimization", "loss"},
        0, false,
        "Class or token-level cross-entropy loss", "", "",
        {{"Logits", PinType::Tensor, true, "Raw class scores (logits) [N,C] or token scores [N,T,C]. Cross Entropy applies softmax itself: a Softmax right before it is left out of the trained model (the compile report says so on the Softmax), a Sigmoid before it is warned, and Softmax then Tensor Log trains the same. At least two outputs"},
         {"Labels", PinType::Labels, true, "Class labels [N] or token labels [N,T]"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {{"reduction", "enum", "mean", "Reduction", {"mean", "sum", "none"}, ""},
         {"ignore_index", "int", "-100", "Target id the loss skips (-100, as PyTorch). Token tagging and language models: the padded tags, and the positions without a next token, hold this id, and the token accuracy and entity scores leave it out. One value for the padding, the loss and the metrics: it replaces the NER Sequence Builder's or the Data Loader's own ignore_index", {}, ""},
         {"label_smoothing", "float", "0.0", "Label smoothing", {}, ""},
         {"class_weight", "enum", "none", "Class weight mode. none: every class counts the same. manual: the Manual per-class weights, one per class output. balanced: n / (K x n_c) from the Train part's class counts (n Train rows, K class outputs, n_c rows of class c), worked out once when the run starts, for every kind of data (tables in memory or on disk, sparse sets, images, audio). The Local Debug step and the Smoke Run use the run's weights, from the Train part of their data; Run Test uses the weights of the run that trained the model (a loaded checkpoint's are worked out again from the training data's Train part). The weighted loss divides by the weight sum (PyTorch's class-index mean), with a One-Hot node too. A class with no Train rows, or data with no class labels to count, stops the run with the reason", {"none", "manual", "balanced"}, ""},
         {"class_weights", "string", "", "Manual per-class weights, one per class output in class order, e.g. [1, 4] (class_weight manual)", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::FocalLoss, NodeCategory::Training, "Focal Loss", ICON_FA_CHART_PIE,
        {"focal", "focal loss", "classification", "multiclass", "imbalanced",
         "class imbalance", "criterion", "objective", "optimization", "loss"},
        0, false,
        "Focal loss for imbalanced multiclass classification logits", "", "",
        {{"Logits", PinType::Tensor, true, "Raw class scores (logits) [N,C]. Focal Loss applies softmax itself: a Softmax right before it is left out of the trained model (the compile report says so on the Softmax), and a Sigmoid before it is warned. At least two outputs"},
         {"Labels", PinType::Labels, true, "Class labels [N]"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {{"reduction", "enum", "mean", "Reduction", {"mean", "sum", "none"}, ""},
         {"alpha", "float", "0.25", "Class imbalance scale", {}, ""},
        {"gamma", "float", "2.0", "Focusing parameter", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::SoftDiceLoss, NodeCategory::Training, "Soft Dice Loss", ICON_FA_CHART_PIE,
        {"soft dice", "dice", "dice loss", "segmentation", "mask",
         "class imbalance", "criterion", "objective", "optimization", "loss"},
        0, false,
        "Soft Dice loss for probability masks and same-shaped Float32 targets", "", "",
        {{"Predictions", PinType::Tensor, true, "Probability mask predictions"},
         {"Targets", PinType::Labels, true, "Same-shaped Float32 target masks"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {{"reduction", "enum", "mean", "Reduction", {"mean", "sum", "none"}, ""},
         {"smooth", "float", "1.0", "Smoothing constant", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TverskyLoss, NodeCategory::Training, "Tversky Loss", ICON_FA_CHART_PIE,
        {"tversky", "tversky loss", "segmentation", "mask", "dice",
         "false positive", "false negative", "class imbalance", "criterion",
         "objective", "optimization", "loss"},
        0, false,
        "Tversky loss for imbalanced probability masks and same-shaped Float32 targets", "", "",
        {{"Predictions", PinType::Tensor, true, "Probability mask predictions"},
         {"Targets", PinType::Labels, true, "Same-shaped Float32 target masks"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {{"reduction", "enum", "mean", "Reduction", {"mean", "sum", "none"}, ""},
         {"alpha", "float", "0.5", "False-positive penalty", {}, ""},
         {"beta", "float", "0.5", "False-negative penalty", {}, ""},
         {"smooth", "float", "1.0", "Smoothing constant", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::JaccardLoss, NodeCategory::Training, "Jaccard / IoU Loss", ICON_FA_CHART_PIE,
        {"jaccard", "jaccard loss", "iou", "iou loss", "intersection over union",
         "segmentation", "mask", "criterion", "objective", "optimization", "loss"},
        0, false,
        "Jaccard/IoU loss for probability masks and same-shaped Float32 targets", "", "",
        {{"Predictions", PinType::Tensor, true, "Probability mask predictions"},
         {"Targets", PinType::Labels, true, "Same-shaped Float32 target masks"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {{"reduction", "enum", "mean", "Reduction", {"mean", "sum", "none"}, ""},
         {"smooth", "float", "1.0", "Smoothing constant", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::BCELoss, NodeCategory::Training, "BCE Loss", ICON_FA_CHART_PIE,
        {"bce", "binary", "binary cross entropy", "classification", "criterion",
         "objective", "optimization", "loss"},
        0, false, "Binary cross-entropy loss for probability predictions", "", "",
        {{"Predictions", PinType::Tensor, true, "Probabilities 0..1, one per row, or one for each value of the targets: put a Sigmoid right before the loss. Raw scores (a layer, Tanh, ReLU) and log-probabilities are refused when the graph compiles; for raw scores use BCE with Logits"},
         {"Targets", PinType::Labels, true, "A row of numbers or a picture of the Data Loader with every value between 0 and 1, the model's own input too, compared value by value; or binary targets, one per row: a label column of 0 / 1 (or probabilities between 0 and 1) is read as it is; exactly two other whole values (1 / 2, -1 / +1) are numbered 0 and 1 in number order; two texts (no / yes) in sorted order. Anything else (a third value, a value outside 0..1 that is not one of two whole values) stops the run naming the values (PyTorch's BCE refuses a target outside [0, 1])"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {{"reduction", "enum", "mean", "Reduction", {"mean", "sum", "none"}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::BCEWithLogits, NodeCategory::Training, "BCE with Logits", ICON_FA_CHART_PIE,
        {"bce", "bcewithlogits", "binary", "binary cross entropy", "logits",
         "classification", "criterion", "objective", "optimization", "loss"},
        0, false,
        "Numerically stable binary cross-entropy loss for logits", "", "",
        {{"Logits", PinType::Tensor, true, "Raw scores (logits), one per row, or one for each value of the targets. BCE with Logits applies the sigmoid itself: a Sigmoid or Hardsigmoid right before it is left out of the trained model (the compile report says so on that node); Softmax then Tensor Log is refused"},
         {"Targets", PinType::Labels, true, "A row of numbers or a picture of the Data Loader with every value between 0 and 1, the model's own input too, compared value by value; or binary targets, one per row: a label column of 0 / 1 (or probabilities between 0 and 1) is read as it is; exactly two other whole values (1 / 2, -1 / +1) are numbered 0 and 1 in number order; two texts (no / yes) in sorted order. Anything else (a third value, a value outside 0..1 that is not one of two whole values) stops the run naming the values"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {{"reduction", "enum", "mean", "Reduction", {"mean", "sum", "none"}, ""},
         {"pos_weight", "float", "1.0", "Positive-class weight", {}, ""},
         {"label_smoothing", "float", "0.0", "Trains on target x (1 - e) + e / 2 instead of hard 0 / 1 targets (the two-class form of CrossEntropy label smoothing); 0 turns it off", {}, "0-0.99"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::L1Loss, NodeCategory::Training, "L1 Loss", ICON_FA_CHART_LINE,
        {"l1", "mae", "mean absolute error", "absolute", "regression",
         "criterion", "objective", "optimization", "loss"},
        0, false, "Absolute-error loss for same-shaped regression values. A padded target (a Sound or a Number list pin of the Data Loader) is averaged over each row's real steps only", "", "",
        {{"Predictions", PinType::Tensor, true, "Numeric model predictions"},
         {"Targets", PinType::Labels, true, "Same-shaped numeric target values. A pin of the Data Loader that the model reads too (the Data of a table or a picture set, a Numbers or a Picture pin) makes the model learn its own input: no label is needed, and Run Test gives each row its error. A Sound or a Number list pin, padded after each row's steps, is read over each row's real steps only: the prediction gives the same values a step (or one more axis of size 1)"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {regression_reduction, regression_targets},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::SmoothL1Loss, NodeCategory::Training, "Smooth L1 Loss", ICON_FA_CHART_LINE,
        {"smooth l1", "smoothl1", "huber", "regression", "robust",
         "criterion", "objective", "optimization", "loss"},
        0, false, "Smooth L1 loss for robust regression. A padded target (a Sound or a Number list pin of the Data Loader) is averaged over each row's real steps only", "", "",
        {{"Predictions", PinType::Tensor, true, "Numeric model predictions"},
         {"Targets", PinType::Labels, true, "Same-shaped numeric target values. A pin of the Data Loader that the model reads too (the Data of a table or a picture set, a Numbers or a Picture pin) makes the model learn its own input: no label is needed, and Run Test gives each row its error. A Sound or a Number list pin, padded after each row's steps, is read over each row's real steps only: the prediction gives the same values a step (or one more axis of size 1)"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {regression_reduction, regression_targets,
         {"beta", "float", "1.0", "Quadratic-to-linear transition width", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::HuberLoss, NodeCategory::Training, "Huber Loss", ICON_FA_CHART_LINE,
        {"huber", "smooth l1", "smoothl1", "regression", "robust",
         "criterion", "objective", "optimization", "loss"},
        0, false, "Huber loss implemented by the equivalent Smooth L1 objective. A padded target (a Sound or a Number list pin of the Data Loader) is averaged over each row's real steps only", "", "",
        {{"Predictions", PinType::Tensor, true, "Numeric model predictions"},
         {"Targets", PinType::Labels, true, "Same-shaped numeric target values. A pin of the Data Loader that the model reads too (the Data of a table or a picture set, a Numbers or a Picture pin) makes the model learn its own input: no label is needed, and Run Test gives each row its error. A Sound or a Number list pin, padded after each row's steps, is read over each row's real steps only: the prediction gives the same values a step (or one more axis of size 1)"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {regression_reduction, regression_targets,
         {"beta", "float", "1.0", "Huber delta / Smooth L1 transition width", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::NLLLoss, NodeCategory::Training, "NLL Loss", ICON_FA_CHART_PIE,
        {"nll", "negative log likelihood", "log likelihood", "classification",
         "multiclass", "criterion", "objective", "optimization", "loss"},
        0, false, "Negative log-likelihood loss for log-probability inputs", "", "",
        {{"Log Probabilities", PinType::Tensor, true, "Log-probabilities: put Softmax then Tensor Log right before the loss. Raw scores, a Sigmoid or a Softmax alone are refused when the graph compiles; Cross Entropy does the same maths on raw scores. At least two outputs"},
         {"Labels", PinType::Labels, true, "Class labels"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {{"reduction", "enum", "mean", "Reduction", {"mean", "sum", "none"}, ""},
         {"ignore_index", "int", "-100", "Target id the loss skips (-100, as PyTorch). Token tagging: the padded tags hold this id and the token accuracy and entity scores leave it out. One value for the padding, the loss and the metrics: it replaces the NER Sequence Builder's or the Data Loader's own ignore_index", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::PreferencePairLoss, NodeCategory::Training, "Preference Loss (DPO)", ICON_FA_CHART_PIE,
        {"preference", "dpo", "rlhf", "pairs", "chosen", "rejected",
         "language model", "criterion", "objective", "optimization", "loss"},
        0, false,
        "Preference tuning (DPO) for language models: trains on token-window pairs from the Tokenizer's Rejected column, scoring the chosen answer against the rejected one, each relative to a frozen reference model.", "", "",
        {{"Logits", PinType::Tensor, true, "Token scores [N,T,C] of the chosen window; the rejected window is read from the same batch"},
         {"Labels", PinType::Labels, true, "Next-token targets [N,T] of the chosen window; the batch carries the rejected half"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {{"beta", "float", "0.1", "How strongly the policy may move from the reference model: the loss is -log sigmoid(beta * margin), margin = (log p_policy(chosen) - log p_reference(chosen)) - (log p_policy(rejected) - log p_reference(rejected)), summed over each answer's tokens.", {}, ""},
         {"reference_checkpoint", "string", "", "Checkpoint folder of the frozen reference model (the SFT model). Empty = the Data Loader's Initialize from checkpoint, which is the model this run starts from.", {}, ""},
         {"ignore_index", "int", "-100", "Target id the loss skips (-100, as PyTorch). The padded targets and the prompt positions hold this id, so only the answer's tokens count. One value for the padding, the loss and the metrics: it replaces the Data Loader's own ignore_index", {}, ""}},
        NodeImplementationStatus::Implemented});

    // Time to event (TOFIX269 269.1): the Data Input's Label column is the
    // time, its Event column the event; one log risk per row from the model.
    ParameterDefinition cox_ties{
        "ties", "enum", "breslow",
        "How rows with the same time share a risk set: Breslow's approximation, as lifelines and the PyTorch "
        "reference use (every row still at risk at that time is in it)",
        {"breslow"}, "", "Ties"};
    cox_ties.enum_labels = {"Breslow"};
    ParameterDefinition cox_strata{
        "strata_column", "column", "",
        "Optional. The C-index is scored inside each group of this column, then averaged (for example a site, "
        "region or cohort column); the loss itself is unchanged. The column is read by row from the table the "
        "rows come from; give it the Group role to keep it out of the features",
        {}, "", "Strata column"};
    RegisterNode({NodeType::CoxLoss, NodeCategory::Training, "Cox Loss", ICON_FA_CHART_LINE,
        {"cox", "time to event", "survival", "censored", "hazard", "risk", "c-index", "concordance",
         "criterion", "objective", "optimization", "loss"},
        0, false,
        "Time to event (also called survival analysis): the negative Cox partial log-likelihood, Breslow ties, mean "
        "over the batch's events. Risk sets are the batch: each row is compared only with rows in its own batch, so "
        "use large batches (the whole training set for a few thousand rows). A batch with no event adds nothing; the "
        "Training Dashboard counts them. The best epoch is the one with the highest validation C-index. The loss reads "
        "times as 32-bit numbers: times within about 1 part in 16 million of each other (timestamps in seconds, say) "
        "count as tied; the C-index reads them in 64-bit", "", "",
        {{"Predictions", PinType::Tensor, true, "One value per row [N,1]: the log risk (higher = the event expected sooner), no activation"},
         {"Targets", PinType::Labels, true, "Time-to-event target [N,2]: the Data Input's Label column (the time, a number above 0) and its Event column (1 = the event happened, 0 = censored). A table's rows only (not images, audio, recordings or token sequences), each with both values"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {cox_ties, cox_strata},
        NodeImplementationStatus::Implemented});

    // Noise removal (TOFIX251 251.21d): both compare a sound with the clean
    // clip, each clip over its own samples.
    const char* const clean_targets =
        "The clean clips: the same wire that feeds the Audio Augmentation (the Data Loader's Data pin, or the Voice "
        "Activity's when the graph has one). They come at the level of what the model hears, without its noise and "
        "its room";
    const char* const cleaned_sound = "The cleaned sound [samples, 1]: the Apply Mask's output";
    RegisterNode({NodeType::SISDRLoss, NodeCategory::Training, "SI-SDR Loss", ICON_FA_CHART_LINE,
        {"si-sdr", "sisdr", "si-snr", "sdr", "signal to distortion", "noise", "denoise", "speech enhancement",
         "separation", "audio", "sound", "loss"},
        0, false,
        "How far the clean sound stands above everything else in the prediction",
        "Scale-invariant signal to distortion ratio (Le Roux et al. 2019), in dB with a minus sign, so lower is better: "
        "-12 means the clean sound stands 12 dB above the noise and the faults that are left. One value for each clip "
        "over its own samples, then the mean, each clip counting once. It does not see how loud the prediction is, so "
        "add a Multi-Resolution STFT Loss, or the level can drift. A silent clean clip counts 0. For a model that takes "
        "noise out of recordings: its Targets are the clean clips.",
        "Data Loader -> Audio Augmentation -> Spectrogram -> Normalize -> GRU -> Time Distributed -> Sigmoid -> Apply "
        "Mask -> SI-SDR Loss, its Targets from the Data Loader",
        {{"Prediction", PinType::Tensor, true, cleaned_sound}, {"Targets", PinType::Labels, true, clean_targets}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {{cyxwiz::kZeroMeanParameter, "bool", "false",
          "Takes each clip's mean off both sounds before they are compared, for recordings with a constant offset. Off: "
          "they are compared as they are",
          {}, "", "Remove each clip's mean first", "Loss"}},
        NodeImplementationStatus::Implemented});
    const cyxwiz::StftLossSettings stft_defaults;
    std::vector<ParameterDefinition> stft_parameters{
        {"convergence_weight", "float", "1",
         "How much the shape of the spectrum counts: the size of the difference between the two spectrograms, as a share "
         "of the clean one's size. 0 leaves it out",
         {}, ">=0", "Shape of the spectrum", "Loss"},
        {"magnitude_weight", "float", "1",
         "How much the log magnitudes count: the mean distance between the logarithms of the two spectrograms, in which "
         "quiet sounds count as much as loud ones. 0 leaves it out",
         {}, ">=0", "Log magnitude", "Loss"}};
    for (const cyxwiz::StftLossSettings::Resolution& resolution : stft_defaults.resolutions) {
        const std::string name = resolution.name;
        const auto number = [](float value) { return std::to_string(static_cast<int>(value)); };
        stft_parameters.push_back({resolution.window, "float", number(resolution.window_ms),
                                   name + " resolution: how long each frame is, in milliseconds, at most 1000. A short "
                                          "one tells when a sound happens, a long one which notes it holds",
                                   {}, ">0", name + " window (ms)", "Resolutions"});
        stft_parameters.push_back({resolution.hop, "float", number(resolution.hop_ms),
                                   name + " resolution: from one frame's start to the next, in milliseconds, at most the "
                                          "window",
                                   {}, ">0", name + " hop (ms)", "Resolutions"});
    }
    RegisterNode({NodeType::MultiResolutionStftLoss, NodeCategory::Training, "Multi-Resolution STFT Loss",
        ICON_FA_CHART_AREA,
        {"stft", "multi-resolution", "spectral", "spectrogram", "convergence", "noise", "denoise", "speech enhancement",
         "vocoder", "audio", "sound", "loss"},
        0, false,
        "How far the spectrograms of prediction and clean sound are apart, at three window lengths at once",
        "Multi-resolution STFT loss (Parallel WaveGAN, Yamamoto et al. 2020): at each of three resolutions the size of "
        "the difference between the two spectrograms as a share of the clean one's, plus the mean distance between their "
        "logarithms; a clip's loss is the mean over the three. It hears the level and the shape of the spectrum, which "
        "an SI-SDR Loss does not, so the two are used together, this one at a weight of about 0.5. One value for each "
        "clip over its own samples, then the mean. Clips must be longer than half of the longest FFT.",
        "Data Loader -> Audio Augmentation -> Spectrogram -> Normalize -> GRU -> Time Distributed -> Sigmoid -> Apply "
        "Mask -> SI-SDR Loss and Multi-Resolution STFT Loss (weight 0.5), the Targets of both from the Data Loader",
        {{"Prediction", PinType::Tensor, true, cleaned_sound}, {"Targets", PinType::Labels, true, clean_targets}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        std::move(stft_parameters),
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Adam, NodeCategory::Training, "Adam", ICON_FA_GRADUATION_CAP,
        {"adam", "optimizer", "optimization", "training"}, 0, false,
        "Adaptive moment estimation optimizer", "", "",
        {{"Loss", PinType::Loss, true, "The training loss used for backpropagation. Link every loss of the graph: it trains on their sum, each times its weight (one backward pass, one optimizer step)", false, 0, gui::PIN_UNLIMITED}},
        {{"State", PinType::Optimizer, false, "Optional optimizer-state handle"}},
        {{"learning_rate", "float", "0.001", "Positive parameter-update step size", {}, ""},
         {"beta1", "float", "0.9", "First-moment decay coefficient in [0, 1)", {}, ""},
         {"beta2", "float", "0.999", "Second-moment decay coefficient in [0, 1)", {}, ""},
         {"epsilon", "float", "1e-8", "Positive denominator stability constant", {}, ""},
         {"lr_schedule", "enum", "none", "Learning-rate schedule over optimizer updates. none: constant learning_rate. warmup_cosine (the usual LLM recipe): rise linearly from 0 to learning_rate over warmup_ratio of the updates, then follow a cosine down to min_lr_ratio x learning_rate. warmup_linear: linear decay instead. warmup_constant: warmup, then constant. one_cycle (torch OneCycleLR, the usual CNN recipe with SGD): a cosine from learning_rate / 25 up to learning_rate over warmup_ratio of the updates (0.3 is usual), then a cosine down to learning_rate / 250,000; min_lr_ratio is not used.", {"none", "warmup_cosine", "warmup_linear", "warmup_constant", "one_cycle"}, "",
          "LR Schedule", "Schedule", false, false},
         {"warmup_ratio", "float", "0.02", "Fraction of all optimizer updates used for linear warmup (0.01-0.05 is typical). With one_cycle: the share of the updates the rate rises over (0.3 is usual).", {}, "0.0-0.99",
          "Warmup Ratio", "Schedule", false, false},
         {"min_lr_ratio", "float", "0.1", "Where the decay ends, as a fraction of learning_rate (0.1 is common).", {}, "0.0-1.0",
          "Minimum LR Ratio", "Schedule", false, false},
         {"grad_clip_norm", "float", "0", "Clip gradients by their global L2 norm before each update (1.0 is the usual LLM value); 0 = off. Language-model (sequence) training shows the norm in its training log.", {}, "0.0-1000000.0",
          "Gradient Clip Norm", "Schedule", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::SGD, NodeCategory::Training, "SGD", ICON_FA_GRADUATION_CAP,
        {"sgd", "stochastic gradient descent", "optimizer", "optimization", "training"},
        0, false, "Stochastic gradient descent with momentum, Nesterov and weight decay", "", "",
        {{"Loss", PinType::Loss, true, "The training loss used for backpropagation. Link every loss of the graph: it trains on their sum, each times its weight (one backward pass, one optimizer step)", false, 0, gui::PIN_UNLIMITED}},
        {{"State", PinType::Optimizer, false, "Optional optimizer-state handle"}},
        {{"learning_rate", "float", "0.01", "Positive parameter-update step size", {}, ""},
         {"momentum", "float", "0.9", "Momentum coefficient in [0, 1)", {}, ""},
         {"nesterov", "bool", "false", "Nesterov momentum: step along gradient + momentum x velocity (the look-ahead form). "
          "Needs momentum above 0. The usual choice for CNNs trained with SGD.", {}, "", "Nesterov"},
         {"weight_decay", "float", "0", "L2 weight decay added to the gradient (weight_decay x weight); 0.0001 to 0.0005 "
          "is usual for CNNs. 0 = off.", {}, "", "Weight Decay"},
         {"weight_decay_exclude", "enum", "none", "Parameters that skip weight decay. norms_and_biases: every 1-D tensor - "
          "biases and normalization scales. none: decay everything (torch.optim.SGD's default). A Paired Embeddings' "
          "learned scale and bias never decay.",
          {"none", "norms_and_biases"}, "", "Weight Decay Exclude", "Schedule", false, false},
         {"lr_schedule", "enum", "none", "Learning-rate schedule over optimizer updates. none: constant learning_rate. warmup_cosine (the usual LLM recipe): rise linearly from 0 to learning_rate over warmup_ratio of the updates, then follow a cosine down to min_lr_ratio x learning_rate. warmup_linear: linear decay instead. warmup_constant: warmup, then constant. one_cycle (torch OneCycleLR, the usual CNN recipe with SGD): a cosine from learning_rate / 25 up to learning_rate over warmup_ratio of the updates (0.3 is usual), then a cosine down to learning_rate / 250,000; min_lr_ratio is not used.", {"none", "warmup_cosine", "warmup_linear", "warmup_constant", "one_cycle"}, "",
          "LR Schedule", "Schedule", false, false},
         {"warmup_ratio", "float", "0.02", "Fraction of all optimizer updates used for linear warmup (0.01-0.05 is typical). With one_cycle: the share of the updates the rate rises over (0.3 is usual).", {}, "0.0-0.99",
          "Warmup Ratio", "Schedule", false, false},
         {"min_lr_ratio", "float", "0.1", "Where the decay ends, as a fraction of learning_rate (0.1 is common).", {}, "0.0-1.0",
          "Minimum LR Ratio", "Schedule", false, false},
         {"grad_clip_norm", "float", "0", "Clip gradients by their global L2 norm before each update (1.0 is the usual LLM value); 0 = off. Language-model (sequence) training shows the norm in its training log.", {}, "0.0-1000000.0",
          "Gradient Clip Norm", "Schedule", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::AdamW, NodeCategory::Training, "AdamW", ICON_FA_GRADUATION_CAP,
        {"adamw", "adam", "weight decay", "optimizer", "optimization", "training"},
        0, false, "Adam optimizer with decoupled weight decay", "", "",
        {{"Loss", PinType::Loss, true, "The training loss used for backpropagation. Link every loss of the graph: it trains on their sum, each times its weight (one backward pass, one optimizer step)", false, 0, gui::PIN_UNLIMITED}},
        {{"State", PinType::Optimizer, false, "Optional optimizer-state handle"}},
        {{"learning_rate", "float", "0.001", "Positive parameter-update step size", {}, ""},
         {"beta1", "float", "0.9", "First-moment decay coefficient in [0, 1)", {}, ""},
         {"beta2", "float", "0.999", "Second-moment decay coefficient in [0, 1)", {}, ""},
         {"epsilon", "float", "1e-8", "Positive denominator stability constant", {}, ""},
         {"weight_decay", "float", "0.01", "Non-negative decoupled weight-decay coefficient", {}, ""},
         {"lr_schedule", "enum", "none", "Learning-rate schedule over optimizer updates. none: constant learning_rate. warmup_cosine (the usual LLM recipe): rise linearly from 0 to learning_rate over warmup_ratio of the updates, then follow a cosine down to min_lr_ratio x learning_rate. warmup_linear: linear decay instead. warmup_constant: warmup, then constant. one_cycle (torch OneCycleLR, the usual CNN recipe with SGD): a cosine from learning_rate / 25 up to learning_rate over warmup_ratio of the updates (0.3 is usual), then a cosine down to learning_rate / 250,000; min_lr_ratio is not used.", {"none", "warmup_cosine", "warmup_linear", "warmup_constant", "one_cycle"}, "",
          "LR Schedule", "Schedule", false, false},
         {"warmup_ratio", "float", "0.02", "Fraction of all optimizer updates used for linear warmup (0.01-0.05 is typical). With one_cycle: the share of the updates the rate rises over (0.3 is usual).", {}, "0.0-0.99",
          "Warmup Ratio", "Schedule", false, false},
         {"min_lr_ratio", "float", "0.1", "Where the decay ends, as a fraction of learning_rate (0.1 is common).", {}, "0.0-1.0",
          "Minimum LR Ratio", "Schedule", false, false},
         {"grad_clip_norm", "float", "0", "Clip gradients by their global L2 norm before each update (1.0 is the usual LLM value); 0 = off. Language-model (sequence) training shows the norm in its training log.", {}, "0.0-1000000.0",
          "Gradient Clip Norm", "Schedule", false, false},
         {"weight_decay_exclude", "enum", "none", "Parameters that skip weight decay. norms_and_biases (standard for transformers): every 1-D tensor - biases and normalization scales. norms_biases_embeddings: also token and learned-position embedding tables and a Cyx Transformer Decoder's step embedding. none: decay everything (previous behaviour). A Paired Embeddings' learned scale and bias never decay.", {"none", "norms_and_biases", "norms_biases_embeddings"}, "",
          "Weight Decay Exclude", "Schedule", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::RMSprop, NodeCategory::Training, "RMSprop", ICON_FA_GRADUATION_CAP,
        {"rmsprop", "optimizer", "adaptive", "optimization", "training"},
        0, false, "Adaptive optimizer using a moving average of squared gradients", "", "",
        {{"Loss", PinType::Loss, true, "The training loss used for backpropagation. Link every loss of the graph: it trains on their sum, each times its weight (one backward pass, one optimizer step)", false, 0, gui::PIN_UNLIMITED}},
        {{"State", PinType::Optimizer, false, "Optional optimizer-state handle"}},
        {{"learning_rate", "float", "0.001", "Positive parameter-update step size", {}, ""},
         {"alpha", "float", "0.99", "Squared-gradient moving-average coefficient in [0, 1)", {}, ""},
         {"epsilon", "float", "1e-8", "Positive denominator stability constant", {}, ""},
         {"momentum", "float", "0.0", "Momentum coefficient in [0, 1)", {}, ""},
         {"lr_schedule", "enum", "none", "Learning-rate schedule over optimizer updates. none: constant learning_rate. warmup_cosine (the usual LLM recipe): rise linearly from 0 to learning_rate over warmup_ratio of the updates, then follow a cosine down to min_lr_ratio x learning_rate. warmup_linear: linear decay instead. warmup_constant: warmup, then constant. one_cycle (torch OneCycleLR, the usual CNN recipe with SGD): a cosine from learning_rate / 25 up to learning_rate over warmup_ratio of the updates (0.3 is usual), then a cosine down to learning_rate / 250,000; min_lr_ratio is not used.", {"none", "warmup_cosine", "warmup_linear", "warmup_constant", "one_cycle"}, "",
          "LR Schedule", "Schedule", false, false},
         {"warmup_ratio", "float", "0.02", "Fraction of all optimizer updates used for linear warmup (0.01-0.05 is typical). With one_cycle: the share of the updates the rate rises over (0.3 is usual).", {}, "0.0-0.99",
          "Warmup Ratio", "Schedule", false, false},
         {"min_lr_ratio", "float", "0.1", "Where the decay ends, as a fraction of learning_rate (0.1 is common).", {}, "0.0-1.0",
          "Minimum LR Ratio", "Schedule", false, false},
         {"grad_clip_norm", "float", "0", "Clip gradients by their global L2 norm before each update (1.0 is the usual LLM value); 0 = off. Language-model (sequence) training shows the norm in its training log.", {}, "0.0-1000000.0",
          "Gradient Clip Norm", "Schedule", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Adagrad, NodeCategory::Training, "Adagrad", ICON_FA_GRADUATION_CAP,
        {"adagrad", "ada grad", "optimizer", "adaptive", "optimization", "training"},
        0, false, "Per-parameter adaptive learning rates from accumulated squared gradients", "", "",
        {{"Loss", PinType::Loss, true, "The training loss used for backpropagation. Link every loss of the graph: it trains on their sum, each times its weight (one backward pass, one optimizer step)", false, 0, gui::PIN_UNLIMITED}},
        {{"State", PinType::Optimizer, false, "Optional optimizer-state handle"}},
        {{"learning_rate", "float", "0.01", "Positive initial parameter-update step size", {}, ""},
         {"epsilon", "float", "1e-10", "Positive denominator stability constant", {}, ""},
         {"lr_schedule", "enum", "none", "Learning-rate schedule over optimizer updates. none: constant learning_rate. warmup_cosine (the usual LLM recipe): rise linearly from 0 to learning_rate over warmup_ratio of the updates, then follow a cosine down to min_lr_ratio x learning_rate. warmup_linear: linear decay instead. warmup_constant: warmup, then constant. one_cycle (torch OneCycleLR, the usual CNN recipe with SGD): a cosine from learning_rate / 25 up to learning_rate over warmup_ratio of the updates (0.3 is usual), then a cosine down to learning_rate / 250,000; min_lr_ratio is not used.", {"none", "warmup_cosine", "warmup_linear", "warmup_constant", "one_cycle"}, "",
          "LR Schedule", "Schedule", false, false},
         {"warmup_ratio", "float", "0.02", "Fraction of all optimizer updates used for linear warmup (0.01-0.05 is typical). With one_cycle: the share of the updates the rate rises over (0.3 is usual).", {}, "0.0-0.99",
          "Warmup Ratio", "Schedule", false, false},
         {"min_lr_ratio", "float", "0.1", "Where the decay ends, as a fraction of learning_rate (0.1 is common).", {}, "0.0-1.0",
          "Minimum LR Ratio", "Schedule", false, false},
         {"grad_clip_norm", "float", "0", "Clip gradients by their global L2 norm before each update (1.0 is the usual LLM value); 0 = off. Language-model (sequence) training shows the norm in its training log.", {}, "0.0-1000000.0",
          "Gradient Clip Norm", "Schedule", false, false}},
        NodeImplementationStatus::Implemented});

    const std::vector<ParameterDefinition> optimizer_schedule = {
         {"lr_schedule", "enum", "none", "Learning-rate schedule over optimizer updates. none: constant learning_rate. warmup_cosine (the usual LLM recipe): rise linearly from 0 to learning_rate over warmup_ratio of the updates, then follow a cosine down to min_lr_ratio x learning_rate. warmup_linear: linear decay instead. warmup_constant: warmup, then constant. one_cycle (torch OneCycleLR, the usual CNN recipe with SGD): a cosine from learning_rate / 25 up to learning_rate over warmup_ratio of the updates (0.3 is usual), then a cosine down to learning_rate / 250,000; min_lr_ratio is not used.", {"none", "warmup_cosine", "warmup_linear", "warmup_constant", "one_cycle"}, "",
          "LR Schedule", "Schedule", false, false},
         {"warmup_ratio", "float", "0.02", "Fraction of all optimizer updates used for linear warmup (0.01-0.05 is typical). With one_cycle: the share of the updates the rate rises over (0.3 is usual).", {}, "0.0-0.99",
          "Warmup Ratio", "Schedule", false, false},
         {"min_lr_ratio", "float", "0.1", "Where the decay ends, as a fraction of learning_rate (0.1 is common).", {}, "0.0-1.0",
          "Minimum LR Ratio", "Schedule", false, false},
         {"grad_clip_norm", "float", "0", "Clip gradients by their global L2 norm before each update (1.0 is the usual LLM value); 0 = off. Language-model (sequence) training shows the norm in its training log.", {}, "0.0-1000000.0",
          "Gradient Clip Norm", "Schedule", false, false}
    };
    const auto add_optimizer = [&](NodeType type, const char* name, const char* description,
                                   const char* rate, std::vector<ParameterDefinition> settings,
                                   std::vector<std::string> keywords = {}) {
        keywords.insert(keywords.end(), {name, "optimizer", "optimization", "training"});
        settings.insert(settings.begin(), ParameterDefinition{
            "learning_rate", "float", rate, "Positive parameter-update step size"});
        settings.insert(settings.end(), optimizer_schedule.begin(), optimizer_schedule.end());
        RegisterNode({type, NodeCategory::Training, name, ICON_FA_GRADUATION_CAP,
            std::move(keywords), 0, false, description, "", "",
            {{"Loss", PinType::Loss, true, "The training loss used for backpropagation. Link every loss of the graph: it trains on their sum, each times its weight (one backward pass, one optimizer step)", false, 0, gui::PIN_UNLIMITED}},
            {{"State", PinType::Optimizer, false, "Optional optimizer-state handle"}},
            std::move(settings), NodeImplementationStatus::Implemented});
    };
    add_optimizer(NodeType::NAdam, "NAdam", "Nesterov-accelerated Adam optimizer", "0.002",
        {{"beta1", "float", "0.9", "First-moment decay coefficient in [0, 1)"},
         {"beta2", "float", "0.999", "Second-moment decay coefficient in [0, 1)"},
         {"epsilon", "float", "1e-8", "Positive denominator stability constant"}},
        {"nesterov adam", "adam"});
    add_optimizer(NodeType::Adadelta, "Adadelta",
        "Scale updates using running averages of squared gradients and squared updates.", "1.0",
        {{"rho", "float", "0.9", "Decay of both running averages in [0, 1)"},
         {"epsilon", "float", "1e-6", "Positive stability constant added before taking square roots"}},
        {"adaptive delta"});
    add_optimizer(NodeType::LAMB, "LAMB",
        "Scale Adam updates by the ratio of each parameter tensor's norm to its update norm.", "0.001",
        {{"beta1", "float", "0.9", "First-moment decay coefficient in [0, 1)"},
         {"beta2", "float", "0.999", "Second-moment decay coefficient in [0, 1)"},
         {"epsilon", "float", "1e-6", "Positive denominator stability constant"},
         {"weight_decay", "float", "0.01", "Nonnegative weight decay applied before trust scaling"}},
        {"layer-wise adaptive moments", "large batch"});
    for (const auto type : {NodeType::Lion, NodeType::Adamax, NodeType::RAdam, NodeType::Adafactor,
                            NodeType::Muon, NodeType::ASGD, NodeType::Rprop, NodeType::LARS}) {
        const auto& spec = GetDenseOptimizerSpec(DenseOptimizerType(type).value());
        std::vector<ParameterDefinition> settings;
        settings.reserve(spec.fields.size() + 1 + optimizer_schedule.size());
        for (const auto& field : spec.fields) {
            const bool steps = std::string_view(field.key) == "ns_steps";
            settings.push_back({field.key, steps ? "int" : "float", field.initial, field.help, {},
                                steps ? "1-10" : "", field.label});
        }
        add_optimizer(type, spec.name, spec.description, spec.rate, std::move(settings));
    }

    // Learning-rate schedulers (TOFIX140 A3): fed by the optimizer's State
    // output; GraphCompiler turns the one on the training optimizer into
    // TrainingConfiguration::scheduler and TrainingExecutor steps it after
    // each epoch (Reduce LR: after each validated epoch) and checkpoints it.
    const PortDefinition scheduler_input{"Optimizer", PinType::Optimizer, true,
                                        "The training optimizer's State output; this scheduler sets its learning rate"};
    RegisterNode({NodeType::StepLR, NodeCategory::Training, "Step LR", ICON_FA_GRADUATION_CAP,
        {"step", "scheduler", "learning rate", "decay"}, 0, false,
        "Multiplies the learning rate by gamma every step_size epochs",
        "torch.optim.lr_scheduler.StepLR: lr = learning_rate x gamma^floor(epoch / step_size), stepped after each completed epoch.", "",
        {scheduler_input}, {},
        {{"step_size", "int", "10", "Epochs between decays", {}, "1-1000000", "Step size", "Schedule"},
         {"gamma", "float", "0.1", "Factor applied at each decay", {}, "0.0-1000000.0", "Gamma", "Schedule"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::CosineAnnealing, NodeCategory::Training, "Cosine LR", ICON_FA_WAVE_SQUARE,
        {"cosine", "annealing", "scheduler", "learning rate"}, 0, false,
        "Anneals the learning rate along a cosine to eta_min over T_max epochs",
        "torch.optim.lr_scheduler.CosineAnnealingLR: lr = eta_min + (learning_rate - eta_min) x (1 + cos(pi x epoch / T_max)) / 2, stepped after each completed epoch.", "",
        {scheduler_input}, {},
        {{"T_max", "int", "100", "Epochs from learning_rate down to eta_min (usually the run's epoch count)", {}, "1-1000000", "T max", "Schedule"},
         {"eta_min", "float", "0.0", "Lowest learning rate", {}, "0.0-1000000.0", "Minimum learning rate", "Schedule"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ReduceOnPlateau, NodeCategory::Training, "Reduce LR", ICON_FA_GRADUATION_CAP,
        {"plateau", "reduce", "scheduler", "learning rate"}, 0, false,
        "Cuts the learning rate when the validation loss stops improving",
        "torch.optim.lr_scheduler.ReduceLROnPlateau(mode='min', threshold_mode='abs', cooldown=0) on the validation loss, stepped after each epoch that ran validation. Needs validation data.", "",
        {scheduler_input}, {},
        {{"factor", "float", "0.1", "Factor applied when the loss plateaus", {}, "0.0-0.999999", "Factor", "Schedule"},
         {"patience", "int", "10", "Validated epochs without improvement before a cut", {}, "0-1000000", "Patience", "Schedule"},
         {"threshold", "float", "0.0001", "Smallest decrease of the validation loss that counts as improvement (absolute)", {}, "0.0-1000000.0", "Threshold", "Schedule"},
         {"min_lr", "float", "0.0", "Learning rate floor", {}, "0.0-1000000.0", "Minimum learning rate", "Schedule"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ExponentialLR, NodeCategory::Training, "Exponential LR", ICON_FA_GRADUATION_CAP,
        {"exponential", "scheduler", "learning rate", "decay"}, 0, false,
        "Multiplies the learning rate by gamma after every epoch",
        "torch.optim.lr_scheduler.ExponentialLR: lr = learning_rate x gamma^epoch, stepped after each completed epoch.", "",
        {scheduler_input}, {},
        {{"gamma", "float", "0.95", "Factor applied after each epoch", {}, "0.0-1000000.0", "Gamma", "Schedule"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::WarmupScheduler, NodeCategory::Training, "Warmup LR", ICON_FA_GRADUATION_CAP,
        {"warmup", "linear", "scheduler", "learning rate"}, 0, false,
        "Ramps the learning rate up linearly over the first epochs",
        "torch.optim.lr_scheduler.LinearLR(start_factor, end_factor=1.0, total_iters=warmup_epochs): lr = learning_rate x (start_factor + (1 - start_factor) x min(epoch / warmup_epochs, 1)), stepped after each completed epoch. For per-update warmup with decay, use the optimizer's lr_schedule instead.", "",
        {scheduler_input}, {},
        {{"warmup_epochs", "int", "5", "Epochs to reach learning_rate", {}, "1-1000000", "Warmup epochs", "Schedule"},
         {"start_factor", "float", "0.1", "First epoch's learning rate as a fraction of learning_rate (above 0, at most 1)", {}, "0.000001-1.0", "Start factor", "Schedule"}},
        NodeImplementationStatus::Implemented});

    // Regularization penalties (TOFIX140 A4): wired between the loss and the
    // optimizer (Loss -> L2 -> Optimizer). GraphCompiler turns the one on the
    // training loss into TrainingConfiguration::regularization and
    // TrainingExecutor adds the penalty's gradient to every optimizer step.
    const PortDefinition penalty_input{"Loss", PinType::Loss, true,
                                       "The training loss output"};
    const PortDefinition penalty_output{"Loss", PinType::Loss, true,
                                        "The loss plus the penalty; connect it to the optimizer's Loss input"};
    RegisterNode({NodeType::L1Regularization, NodeCategory::Regularization, "L1 Regularization", ICON_FA_GRADUATION_CAP,
        {"l1", "lasso", "penalty", "regularization"}, 0, false,
        "Adds lambda x the sum of absolute parameter values to the loss",
        "loss = loss + lambda x sum(|w|) over every trainable parameter (weights and biases), as in PyTorch's "
        "loss + lam * sum(p.abs().sum() for p in model.parameters()). A Paired Embeddings' learned scale and bias are "
        "left out. Its gradient lambda x sign(w) joins every "
        "optimizer step before gradient clipping. The reported training loss is the data loss without the penalty.", "",
        {penalty_input}, {penalty_output},
        {{"lambda", "float", "0.01", "Penalty strength", {}, "0.0-1000000.0", "Lambda", "Penalty"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::L2Regularization, NodeCategory::Regularization, "L2 Regularization", ICON_FA_GRADUATION_CAP,
        {"l2", "ridge", "penalty", "regularization"}, 0, false,
        "Adds lambda x the sum of squared parameter values to the loss",
        "loss = loss + lambda x sum(w^2) over every trainable parameter (weights and biases), as in PyTorch's "
        "loss + lam * sum(p.pow(2).sum() for p in model.parameters()). A Paired Embeddings' learned scale and bias are "
        "left out. Its gradient 2 x lambda x w joins every "
        "optimizer step before gradient clipping. With SGD this equals the optimizer's weight_decay = 2 x lambda; "
        "with Adam the penalty passes through the moment estimates, and AdamW's weight_decay is decoupled, so "
        "they differ. The reported training loss is the data loss without the penalty.", "",
        {penalty_input}, {penalty_output},
        {{"lambda", "float", "0.01", "Penalty strength", {}, "0.0-1000000.0", "Lambda", "Penalty"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ElasticNet, NodeCategory::Regularization, "Elastic Net", ICON_FA_GRADUATION_CAP,
        {"elasticnet", "elastic net", "penalty", "regularization"}, 0, false,
        "Adds a mix of the L1 and L2 penalties to the loss",
        "loss = loss + lambda x (l1_ratio x sum(|w|) + (1 - l1_ratio) x sum(w^2)) over every trainable parameter "
        "(weights and biases; a Paired Embeddings' learned scale and bias are left out). l1_ratio 1 is L1 Regularization, "
        "0 is L2 Regularization. The gradient joins every "
        "optimizer step before gradient clipping. The reported training loss is the data loss without the penalty.", "",
        {penalty_input}, {penalty_output},
        {{"lambda", "float", "0.01", "Penalty strength", {}, "0.0-1000000.0", "Lambda", "Penalty"},
         {"l1_ratio", "float", "0.5", "Share of the L1 term (0 to 1); the rest is L2", {}, "0.0-1.0", "L1 ratio", "Penalty"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Output, NodeCategory::Training, "Output", ICON_FA_ARROW_RIGHT,
        {"output", "final", "predictions", "classes"}, 0, false,
        "Declare the model or training workflow output",
        "Acts as an identity marker: place it after the optimizer as the "
        "terminal training node, or between the final model tensor and a loss "
        "when an explicit prediction relay is useful. It does not add a layer. "
        "The class count validates classification output width; the preceding "
        "model layer still owns the actual projection.",
        "",
        {{"Input", PinType::Tensor, true,
          "Final model tensor or terminal optimizer state."}},
        {{"Predictions", PinType::Tensor, false,
          "Optional identity relay for the final model tensor."}},
        {{"num_classes", "int", "10",
          "Expected classification output width: the last layer's units. At least the label's classes: fewer is refused when the run starts (and when the graph compiles, for a table in memory or an image folder); more trains, and an output no row has is never chosen", {}, "1-1048576",
          "Classes", "Output", false, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::PairDatasetBuilder, NodeCategory::Training, "Pair Dataset Builder", ICON_FA_CODE_BRANCH,
        {"metric", "learning", "pair", "siamese", "embedding"}, 0, false,
        "Turns each batch of class-labelled rows into same-class and different-class pairs",
        "For every row of a batch it picks a partner from the same batch, using the Data node's label column as "
        "the class id: rows take a same-class partner and an other-class partner in turn (the other kind when "
        "one is missing). The model then sees the stacked batch [firsts; seconds] and runs once over it, so one "
        "encoder embeds both sides; the pair labels (similar or not) go to the loss. Picks depend on the "
        "DataLoader seed, epoch, batch and row only, so runs replay. Mining 'hard' instead passes the batch "
        "through and the loss takes, for every row, its farthest same-class row and its closest other-class "
        "row from the embeddings. Needs a Contrastive or Cosine Embedding Loss.", "",
        {{"Data", PinType::Tensor, true, "Class-labelled feature rows from the Data node"}},
        {{"Pairs", PinType::Tensor, true, "Stacked [firsts; seconds] rows (random) or the batch (hard)"}},
        {{"mining", "enum", "random", "How partners are picked: random in-batch picks, or the hardest ones "
          "from the embeddings", {"random", "hard"}, "", "Mining", "Sampling"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TripletDatasetBuilder, NodeCategory::Training, "Triplet Dataset Builder", ICON_FA_CODE_BRANCH,
        {"metric", "learning", "triplet", "siamese", "embedding"}, 0, false,
        "Turns each batch of class-labelled rows into anchor, positive and negative rows",
        "For every row of a batch it picks a positive from the other rows of the same class and a negative "
        "from the rows of other classes, using the Data node's label column as the class id. The model then sees "
        "the stacked batch [anchors; positives; negatives] and runs once over it, so one encoder (one set of "
        "weights) embeds all three. Rows whose class has no other row in the batch are not anchors; a batch "
        "with no triplet is skipped. Picks depend on the DataLoader seed, epoch, batch and row only, so runs "
        "replay. Mining 'hard' or 'semi_hard' instead passes the batch through and the loss picks from the "
        "embeddings: hard = for every row its farthest same-class and closest other-class row; semi_hard = for "
        "every same-class pair, the closest other-class row farther away than the pair (FaceNet). Needs a "
        "Triplet Loss.", "",
        {{"Data", PinType::Tensor, true, "Class-labelled feature rows from the Data node"}},
        {{"Triplets", PinType::Tensor, true, "Stacked [anchors; positives; negatives] rows (random) or the batch"}},
        {{"mining", "enum", "random", "How positives and negatives are picked: random in-batch picks, or hard / "
          "semi-hard ones from the embeddings", {"random", "hard", "semi_hard"}, "", "Mining", "Sampling"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ContrastiveLoss, NodeCategory::Training, "Contrastive Loss", ICON_FA_SCALE_BALANCED,
        {"metric", "learning", "contrastive", "siamese", "embedding", "criterion", "objective", "loss"}, 0, false,
        "Pulls same-class pairs together and pushes other pairs at least a margin apart",
        "loss = mean over pairs of d^2 for a same-class pair and max(0, margin - d)^2 otherwise, d the Euclidean "
        "distance between the two embeddings. Splits the stacked [firsts; seconds] embeddings from the Pair "
        "Dataset Builder. Accuracy calls a pair similar when d < margin / 2.", "",
        {{"Embeddings", PinType::Tensor, true, "Stacked [2P, D] embeddings from the encoder"},
         {"Class IDs", PinType::Labels, true, "Class ids from the Data node's label column"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {{"margin", "float", "1.0", "Distance other-class pairs are pushed beyond", {}, "0.0-1000000.0",
          "Margin", "Loss"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::CosineEmbeddingLoss, NodeCategory::Training, "Cosine Embedding Loss", ICON_FA_SCALE_BALANCED,
        {"metric", "learning", "cosine", "siamese", "embedding", "criterion", "objective", "loss"}, 0, false,
        "Turns same-class pairs to the same direction and other pairs below a cosine margin",
        "loss = mean over pairs of 1 - cos(a, b) for a same-class pair and max(0, cos(a, b) - margin) otherwise "
        "(torch.nn.functional.cosine_embedding_loss). Splits the stacked [firsts; seconds] embeddings from the "
        "Pair Dataset Builder. Accuracy calls a pair similar when cos(a, b) > (1 + margin) / 2.", "",
        {{"Embeddings", PinType::Tensor, true, "Stacked [2P, D] embeddings from the encoder"},
         {"Class IDs", PinType::Labels, true, "Class ids from the Data node's label column"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {{"margin", "float", "0.0", "Cosine above which other-class pairs are penalised", {}, "-1.0-1.0",
          "Margin", "Loss"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TripletLoss, NodeCategory::Training, "Triplet Loss", ICON_FA_SCALE_BALANCED,
        {"metric", "learning", "triplet", "embedding", "criterion", "objective", "loss"}, 0, false,
        "Pulls same-class embeddings together and pushes other classes at least a margin further away",
        "loss = mean over triplets of max(0, d(a, p) - d(a, n) + margin), d the Euclidean distance "
        "(torch.nn.functional.triplet_margin_loss, p = 2). Splits the stacked [anchors; positives; negatives] "
        "embeddings from the Triplet Dataset Builder and returns their gradient stacked the same way. Accuracy "
        "is the triplet accuracy: the share of triplets with d(a, p) < d(a, n).", "",
        {{"Embeddings", PinType::Tensor, true, "Stacked [3T, D] embeddings from the encoder"},
         {"Class IDs", PinType::Labels, true, "Class ids from the Data node's label column"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {{"margin", "float", "1.0", "How much further a negative must be than the positive", {}, ">0",
          "Margin", "Loss"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::AngularMarginLoss, NodeCategory::Training, "Angular Margin Loss", ICON_FA_SCALE_BALANCED,
        {"angular", "margin", "aam", "aam-softmax", "arcface", "speaker", "voice", "cosine", "embedding", "criterion",
         "objective", "loss"}, 0, false,
        "Cross entropy where the right class has to win by an angle, not just win",
        "With a the angle between the row and its class: loss = cross entropy with scale x cos(a + margin) for the "
        "right class and scale x cos(angle) for every other (ArcFace, also called AAM-Softmax). Past pi - margin, "
        "where cos(a + margin) would rise again, the right class gets scale x (cos(a) - margin x sin(margin)). The "
        "scale is the Cosine Dense's. The margin starts at 0 and grows straight up to its value over the first "
        "epochs; validation always reads the whole margin, so its values compare from epoch to epoch. A resumed run "
        "goes on with the margin of its own epoch. Accuracy is the plain one, without the margin.",
        "... -> Cosine Dense -> Angular Margin Loss -> Adam",
        {{"Predictions", PinType::Tensor, true, "[classes] per row, from a Cosine Dense"},
         {"Targets", PinType::Labels, true, "Class ids from the Data node's label"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {{kMarginParameter, "float", "0.2",
          "The angle the right class has to win by, in radians: 0.2 is 11 degrees, the usual value for voices; 0.5 is "
          "used for faces. 0 is plain cross entropy", {}, "0.0-1.57", "Margin", "Loss"},
         {kMarginGrowParameter, "int", "10",
          "The epoch the margin has grown to its value by. The first epoch has none, so a new model learns the classes "
          "first. 0 or 1: the whole margin from the start", {}, "0-1000000", "Grow over (epochs)", "Loss"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::MatchingPairsLoss, NodeCategory::Training, "Matching Pairs Loss", ICON_FA_SCALE_BALANCED,
        {"matching", "pairs", "contrastive", "clip", "siglip", "clap", "infonce", "two encoders", "search", "retrieval",
         "text", "audio", "criterion", "objective", "loss"}, 0, false,
        "Teaches two encoders which rows belong together: each row against every other row of its batch",
        "Row i of A belongs to row i of B, and the other rows of the batch are its wrong answers. Softmax form (CLIP): "
        "the mean of two cross entropies over the scores, each row of A finding its partner among the rows of B and "
        "the other way round; a model that guesses has a loss of ln(batch size). Sigmoid form (SigLIP): every pair on "
        "its own, matching or not. The form is the Paired Embeddings'. Rows with the same text are the same item: they "
        "are no wrong answers for each other and are left out. A larger batch is a harder and better task, and its "
        "memory grows with the square of the batch. It trains alone: a graph with this loss has no other. The run "
        "has no accuracy. Its mean recall says how often a row finds its own item among the first 1, 5 and 10 of the "
        "other side, over the whole Validation or Test part; the best epoch and early stopping follow it. Read it beside "
        "the number of rows and what luck gives, which is more in a small part.",
        "two encoders -> Paired Embeddings -> Matching Pairs Loss -> AdamW",
        {{"Predictions", PinType::Tensor, true, "Both sides, from a Paired Embeddings"},
         {"Same item", PinType::Labels, true, "The Data Loader's text: rows whose text is the same are the same item"}},
        {{"Loss", PinType::Loss, true, "Loss value"}},
        {}, NodeImplementationStatus::Implemented});

    // Where the metric-learning side nodes read from.
    constexpr const char* kEmbeddingsPinHelp =
        "One row of numbers per data row: the encoder output of a Pair / Triplet Dataset Builder graph, or any layer of "
        "a classification graph that gives one row of numbers, such as the Dense before the Cosine Dense";
    ParameterDefinition pairs{kPairsParameter, "enum", kPairsAll,
                              "Which recordings are compared. Every pair of the part: each row of the validation or test "
                              "part with every other, up to 4096 rows; gives the equal error rate, which needs no "
                              "threshold. Within each batch: a row with one other row of its batch, against the typed "
                              "threshold",
                              {kPairsWithinBatch, kPairsAll}, "", "Pairs", "Metrics"};
    pairs.enum_labels = {"Within each batch", "Every pair of the part"};
    pairs.absent_value = kPairsWithinBatch;  // graphs saved before the choice
    ParameterDefinition compare{kCompareParameter, "enum", kCompareCosine,
                                "Cosine: how alike the directions are, 1 = the same. Distance: how far apart the two rows "
                                "of numbers are, 0 = the same",
                                {kCompareDistance, kCompareCosine}, "", "Compare by", "Metrics"};
    compare.enum_labels = {"Distance", "Cosine"};
    compare.absent_value = kCompareDistance;
    RegisterNode({NodeType::PairMetrics, NodeCategory::Training, "Pair Metrics", ICON_FA_USER_GROUP,
        {"metric", "learning", "pair", "metrics", "verification", "evaluation", "equal error rate", "eer", "speaker",
         "voice"}, 0, false,
        "Measures how well a model tells same-class pairs from other pairs",
        "Side node on any layer that gives one row of numbers per data row: the encoder output of a Pair / Triplet "
        "Dataset Builder graph, or a layer in the middle of a classification graph (the model runs up to it). At "
        "every validated epoch (validation rows), at the end of training (held-out test rows) and in the Test step. "
        "Every pair of the part: every row is compared with every other, and it reports the equal error rate (where "
        "the share of same-class pairs refused equals the share of other pairs accepted), its threshold and the "
        "detection cost (P 0.01). Within each batch: each row is paired with a same-class or an other-class row of "
        "its batch in turn (seeded by the Data Loader seed), and a pair is called similar when its distance is at "
        "most the threshold, or its cosine at least; it reports the pair accuracy and the mean distance or cosine of "
        "same-class and of other-class pairs. By distance, Cosine Embedding models are measured on L2-normalised "
        "embeddings.", "",
        {{"Embeddings", PinType::Tensor, true, kEmbeddingsPinHelp},
         {"Class IDs", PinType::Labels, true, "Class ids from the Data node's label column"}},
        {},
        {pairs, compare,
         {"threshold", "float", "0.5",
          "At or below this distance a pair is called the same. Compared by cosine: at or above this cosine",
          {}, "-1.0-1000000.0", "Threshold", "Metrics"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::RetrievalMetrics, NodeCategory::Training, "Retrieval Metrics", ICON_FA_CHART_LINE,
        {"metric", "learning", "retrieval", "metrics", "recall", "mrr", "evaluation"}, 0, false,
        "Measures how well a metric model finds rows of the same class among their nearest neighbours",
        "Side node on any layer that gives one row of numbers per data row: the encoder output of a Pair / Triplet "
        "Dataset Builder graph, or a layer in the middle of a classification graph. At every validated epoch "
        "(validation rows), at the end of training (held-out test rows) and in the Test step, every row is a "
        "query against all the other rows (leave-one-out, Euclidean distance; up to 4096 rows): Recall@k is "
        "the share of queries with a same-class row among their k nearest, MRR the mean of 1 / rank of the "
        "first same-class row, 1-NN agreement the share whose nearest row is of their class. Cosine "
        "Embedding models are measured on L2-normalised embeddings.", "",
        {{"Embeddings", PinType::Tensor, true, kEmbeddingsPinHelp},
         {"Class IDs", PinType::Labels, true, "Class ids from the Data node's label column"}},
        {},
        {{"k", "int", "10", "How many nearest rows Recall@k looks at", {}, "1-1000", "k", "Metrics"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::EmbeddingOutput, NodeCategory::Training, "Embedding Output", ICON_FA_CUBE,
        {"metric", "learning", "embedding", "output", "export", "parquet"}, 0, false,
        "Writes the trained encoder's embeddings of a partition to a Parquet file",
        "Side node on any layer that gives one row of numbers per data row: the encoder output of a Pair / Triplet "
        "Dataset Builder graph, or a layer in the middle of a classification graph. After training, every row "
        "of the chosen partition (all, train, validation or test) goes through the trained model once, up to that "
        "layer, and "
        "the file gets one row per data row: columns e0 .. e(D-1) and, with metadata, the class id, the "
        "partition and the row's position in it. A relative path is taken from the project folder. Load the "
        "file with a Data Input to plot it (a 2-D embedding is a scatter coloured by class).", "",
        {{"Embeddings", PinType::Tensor, true, kEmbeddingsPinHelp},
         {"Class IDs", PinType::Labels, true, "Class ids from the Data node's label column"}},
        {},
        {{"file_path", "string", "exports/embeddings.parquet", "Parquet file to write (relative: in the project)", {},
          "", "File", "Output"},
         {"partition", "enum", "all", "Which rows to embed", {"all", "train", "validation", "test"}, "",
          "Rows", "Output"},
         {"include_metadata", "bool", "true", "Add the class id, partition and row columns", {}, "",
          "Metadata", "Output"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::PairScoreOutput, NodeCategory::Training, "Pair Score Output", ICON_FA_CHART_LINE,
        {"metric", "learning", "pair", "score", "output", "verification", "serving"}, 0, false,
        "Sets how the trained model scores pairs when it is served",
        "Side node on any layer that gives one row of numbers per data row: the encoder output of a Pair / Triplet "
        "Dataset Builder graph, or a layer in the middle of a classification graph. Its score mode and "
        "threshold are saved with the trained model; the local inference server's /v1/pair-score uses them "
        "when a request gives no score_mode, and answers same / different: same when the distance is at most "
        "the threshold (distance), the negative distance at least -threshold (negative_distance), or the "
        "cosine similarity at least the threshold (cosine_similarity). Pair Metrics shows which threshold "
        "separates same-class from other-class pairs.", "",
        {{"Embeddings", PinType::Tensor, true, kEmbeddingsPinHelp}},
        {},
        {{"score_mode", "enum", "distance", "What a pair's score is",
          {"distance", "negative_distance", "cosine_similarity"}, "", "Score", "Serving"},
         {"threshold", "float", "0.5", "Where same / different is decided (see the help)", {}, "", "Threshold",
          "Serving"}},
        NodeImplementationStatus::Implemented});

    // Several losses in one graph (TOFIX251 251.15): every built-in loss has a
    // weight, first in its settings; the graph trains on the sum of its losses,
    // each times its weight. The optimizers' Loss pin takes a link from each.
    ParameterDefinition loss_weight{
        cyxwiz::kLossWeightParameter, "float", "1",
        "What this loss counts in the total the graph trains on: the sum of its losses, each times its weight, "
        "with one backward pass and one optimizer step. A number above 0; at 1 a graph with this loss alone trains "
        "as before, at another weight it trains and reports weight x loss. The Training Dashboard shows the total and "
        "each loss's own value (not times its weight). A resume refuses a changed weight",
        {}, "", "Weight"};
    for (auto& [type, metadata] : metadata_)
        if (cyxwiz::IsBuiltInLossNodeType(type)) {
            // Beside the loss's own settings when those are in a group.
            loss_weight.group = metadata.parameters.empty() ? std::string() : metadata.parameters.front().group;
            metadata.parameters.insert(metadata.parameters.begin(), loss_weight);
        }
}

// =============================================================================
// DNN Nodes
// =============================================================================
void NodeMetadataRegistry::InitializeDNNNodes() {
    RegisterNode({NodeType::DNNModelLoad, NodeCategory::DNN, "Model Loader", ICON_FA_DOWNLOAD,
        {"dnn", "model", "load"}, 0, false, "Load pre-trained model", "", "",
        {}, {{"Model", PinType::Parameters, true, "Model"}},
        {{"model_path", "file", "", "Model file", {}, "*.onnx"}},
        NodeImplementationStatus::Template, "Blocked"});

    RegisterNode({NodeType::DNNDetect, NodeCategory::DNN, "Object Detector", ICON_FA_CROSSHAIRS,
        {"detect", "yolo", "object"}, 0, false, "Object detection", "", "",
        {{"Image", PinType::Tensor, true, "Image"}, {"Model", PinType::Parameters, true, "Model"}},
        {{"Detections", PinType::Dataset, true, "Detections"}},
        {{"confidence", "float", "0.5", "Threshold", {}, ""}},
        NodeImplementationStatus::Template, "Blocked"});

    RegisterNode({NodeType::PretrainedYOLO, NodeCategory::DNN, "YOLOv4", ICON_FA_CROSSHAIRS,
        {"yolo", "detection"}, 0, false, "YOLOv4 detector", "", "",
        {{"Image", PinType::Tensor, true, "Image"}},
        {{"Detections", PinType::Dataset, true, "Detections"}},
        {{"confidence", "float", "0.5", "Threshold", {}, ""}},
        NodeImplementationStatus::Template, "Blocked"});
}

// =============================================================================
// Text Nodes
// =============================================================================
void NodeMetadataRegistry::InitializeTextNodes() {
    RegisterNode({NodeType::TextCleanNode, NodeCategory::TextProcessing, "Text Clean", ICON_FA_ERASER,
        {"clean", "text", "normalize", "lowercase", "html"}, 0, false,
        "Clean one text column; optional parsed HTML preserves source text, entities and paragraph boundaries",
        "Legacy mode keeps existing behavior. Parsed HTML requires Remove HTML on, Lowercase and special-character normalization off. Appends cleaned text, HTML title and versioned policy; original columns remain unchanged. Optional paired comment markers exclude surrounding navigation. No scripts are executed or URLs fetched.", "",
        {{"Text", PinType::Dataset, true, "Input text table"}},
        {{"Cleaned", PinType::Dataset, true, "Input table plus cleaned text column"}},
        {{"text_column", "string", "", "Text column", {}, ""},
         {"lowercase", "bool", "true", "Lowercase text", {}, ""},
         {"remove_html", "bool", "true", "Remove HTML tags", {}, ""},
         {"html_mode", "enum", "legacy_tags", "HTML handling: legacy tag regex or optional parsed body with entities and paragraph boundaries", {"legacy_tags", "parsed_html"}, ""},
         {"html_begin_comment", "string", "", "Parsed HTML: exact opening comment text (without delimiters); supply both markers or neither", {}, ""},
         {"html_end_comment", "string", "", "Parsed HTML: exact closing comment text; missing/duplicate markers fail", {}, ""},
         {"remove_special_chars", "bool", "true", "Remove punctuation and symbols (letters and digits of every script stay)", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode(WithPropertiesEditor({NodeType::TextTokenizer, NodeCategory::TextProcessing, "Tokenizer", ICON_FA_ALIGN_LEFT,
        {"tokenize", "text", "nlp", "vocabulary", "padding"}, 0, false,
        "Tokenize text, build/load vocabulary, and pad/truncate sequences", "", "",
        {{"Text", PinType::Dataset, true, "Text"}},
        {{"Tokens", PinType::Dataset, true, "Token table: the token id columns and the label, for Data Split"}},
        {{"tokenizer_type", "enum", "1", "Mode (3: Byte BPE; 4: WordPiece; 5/6: optional SentencePiece; Byte BPE lowercase=false)", {"0", "1", "2", "3", "4", "5", "6"}, ""},
         {"text_col", "string", "", "Text column", {}, "Required for encoding and round-trip modes; ignored by decode mode."},
         {"output_mode", "enum", "wide", "Token output", {"wide", "causal_windows", "decode", "roundtrip"}, ""},
         {"document_id_col", "string", "", "Unique document ID column (windows)", {}, ""},
         {"split_col", "string", "split", "Source split column (windows)", {}, ""},
         {"target_text_col", "string", "",
          "Supervised fine-tuning (causal_windows output only). Each row becomes one training window: the Text column (the prompt), then this column (the answer) plus EOS. The loss counts only the answer's tokens, so the model learns to answer the prompt instead of learning to repeat it. Needs an existing vocabulary file; a row longer than one window stops the run with its document id. Empty = ordinary windows where every token is a target.",
          {}, "", "Response column"},
         {"rejected_text_col", "string", "",
          "Preference tuning (with the Response column). Each row becomes one pair: the prompt with the Response column as the chosen answer, and the prompt with this column as the rejected answer, kept together in one row. A preference loss then scores the two against each other. Empty = ordinary supervised windows.",
          {}, "", "Rejected column"},
         {"token_ids_col", "string", "token_ids", "Token ID list column (decode)", {}, "String column containing IDs separated by spaces or commas; decode mode falls back to tok_0..tok_n when absent."},
         {"label_col", "string", "", "Label column", {}, ""},
         {"max_length", "int", "256", "Max sequence length", {}, ""},
         {"lowercase", "bool", "true", "Convert text to lowercase", {}, ""},
         {"padding", "bool", "true", "Pad short sequences", {}, ""},
         {"truncation", "bool", "true", "Truncate long sequences", {}, ""},
         {"min_word_freq", "int", "2", "Minimum token frequency", {}, ""},
         {"max_vocab_size", "int", "10000", "Vocabulary cap: the most tokens the vocabulary keeps, its 4 special tokens ([PAD], [UNK], [BOS], [EOS]) included, so ids run from 0 to this - 1. The Embedding that reads the ids needs at least this many rows (num_embeddings); compiling warns when it has fewer, and the run checks the real vocabulary when it starts", {}, ""},
         {"vocab_file", "string", "", "Vocabulary file", {}, ""},
         {"pad_value", "int", "0",
          "Padding token id: the id after each row's tokens, up to Max length (the vocabulary's [PAD], 0, by default). Training counts "
          "each row's real tokens up to its first pad, so a row with a token after a pad (padded at the front, or a "
          "pad inside the text) stops the run with its row, and a row of pads only reads as one token. It cannot be "
          "a real token's id (such as [UNK]'s): that value is refused, since padding and the token would read the "
          "same; use the vocabulary's pad id or an id no token has.", {}, ""},
         {"vocab_build_if_missing", "bool", "false", "Build and save a missing vocabulary", {}, ""},
         {"source_csv", "file", "", "Optional corpus used by the vocabulary builder", {}, "*.csv", "", "", false, false,
          ParameterConsumption::UiOnly}},
        NodeImplementationStatus::Implemented}, NodePropertiesEditor::Dialog));

    RegisterNode(WithPropertiesEditor({NodeType::TextVocabulary, NodeCategory::TextProcessing, "Vocabulary (legacy)", ICON_FA_LIST_UL,
        {"vocabulary", "vocab", "legacy"}, 0, false,
        "Legacy folded config node; use Tokenizer vocabulary settings for new graphs", "", "",
        {{"Text", PinType::Dataset, true, "Text"}},
        {{"Vocab", PinType::Parameters, true, "Vocabulary"}},
        {{"max_words", "int", "10000", "Max words", {}, ""}},
        NodeImplementationStatus::Deprecated, "Folded into TextTokenizer"}, NodePropertiesEditor::Dialog));

    RegisterNode(WithPropertiesEditor({NodeType::TextPadding, NodeCategory::TextProcessing, "Padding (legacy)", ICON_FA_ARROWS_LEFT_RIGHT,
        {"pad", "sequence", "legacy"}, 0, false,
        "Legacy folded config node; use Tokenizer padding settings for new graphs", "", "",
        {{"Tokens", PinType::Tensor, true, "Tokens"}},
        {{"Padded", PinType::Tensor, true, "Padded"}},
        {{"max_length", "int", "128", "Max length", {}, ""}},
        NodeImplementationStatus::Deprecated, "Folded into TextTokenizer"}, NodePropertiesEditor::Dialog));

    RegisterNode(WithPropertiesEditor({NodeType::NERSequenceBuilder, NodeCategory::TextProcessing, "NER Sequence Builder", ICON_FA_TAG,
        {"ner", "sequence", "builder", "token", "tagging"}, 0, false,
        "Build token-level sequence samples for NER. Training reads each sentence up to its length (the padding "
        "is always masked), and so do Run Test, the Studio Debugger and a served model", "", "",
        {{"Rows", PinType::Dataset, true, "Already-tokenized token/POS/tag rows"}},
        {{"Sequence Samples", PinType::Tensor, true, "word_ids, optional pos_ids, tag_ids; each sentence's length (its padding is masked)"}},
        {{"token_column", "string", "tokens", "Token column", {}, ""},
         {"pos_column", "string", "", "Optional POS column", {}, ""},
         {"tag_column", "string", "ner_tags", "NER tag column", {}, ""},
         {"sentence_id_column", "string", "", "Optional sentence id column", {}, ""},
         {"max_sequence_length", "int", "0", "Max sequence length (0 = infer)", {}, ""},
         {"ignore_index", "int", "-100", "Tag id the padded positions hold. Training uses the loss's ignore_index instead when the Cross Entropy or NLL loss sets one (one value for the padding, the loss and the metrics; the run log says so); this value when the loss sets none, and in the Data Studio preview table", {}, ""}},
        NodeImplementationStatus::Implemented}, NodePropertiesEditor::Custom));

    RegisterNode(WithPropertiesEditor({NodeType::TokenVocabulary, NodeCategory::TextProcessing, "Token Vocabulary", ICON_FA_BOOK,
        {"token", "vocabulary", "ner", "sequence"}, 0, false,
        "Build deterministic token id vocabulary for sequence tagging", "", "",
        {{"Tokens", PinType::Dataset, true, "Token sequences"}},
        {{"Token Vocabulary", PinType::Parameters, true, "value,id vocabulary table"}},
        {{"min_freq", "int", "1", "Minimum frequency", {}, ""},
         {"max_vocab_size", "int", "0", "Max vocab size (0 = unlimited)", {}, ""},
         {"lowercase", "bool", "true", "Lowercase tokens", {}, ""},
         {"pad_token", "string", "[PAD]", "Padding token", {}, ""},
         {"unk_token", "string", "[UNK]", "Unknown token", {}, ""}},
        NodeImplementationStatus::Implemented}, NodePropertiesEditor::Custom));

    RegisterNode(WithPropertiesEditor({NodeType::POSVocabulary, NodeCategory::TextProcessing, "POS Vocabulary", ICON_FA_BOOK,
        {"pos", "part-of-speech", "vocabulary", "ner"}, 0, false,
        "Build deterministic POS id vocabulary for sequence tagging", "", "",
        {{"POS Tags", PinType::Dataset, true, "POS tag sequences"}},
        {{"POS Vocabulary", PinType::Parameters, true, "value,id vocabulary table"}},
        {{"min_freq", "int", "1", "Minimum frequency", {}, ""},
         {"max_vocab_size", "int", "0", "Max vocab size (0 = unlimited)", {}, ""},
         {"lowercase", "bool", "false", "Lowercase POS tags", {}, ""},
         {"pad_token", "string", "[PAD]", "Padding token", {}, ""},
         {"unk_token", "string", "[UNK]", "Unknown token", {}, ""}},
        NodeImplementationStatus::Implemented}, NodePropertiesEditor::Custom));

    RegisterNode(WithPropertiesEditor({NodeType::NERTagVocabulary, NodeCategory::TextProcessing, "NER Tag Vocabulary", ICON_FA_TAG,
        {"ner", "tag", "bio", "vocabulary"}, 0, false,
        "Build deterministic BIO tag vocabulary for sequence tagging", "", "",
        {{"NER Tags", PinType::Dataset, true, "NER tag sequences"}},
        {{"NER Tag Vocabulary", PinType::Parameters, true, "value,id BIO tag vocabulary table"}},
        {{"outside_tag", "string", "O", "Outside tag label", {}, ""},
         {"bio_scheme", "enum", "BIO", "Tag scheme", {"BIO"}, ""}},
        NodeImplementationStatus::Implemented}, NodePropertiesEditor::Custom));

    RegisterNode(WithPropertiesEditor({NodeType::SequenceTagOutput, NodeCategory::TextProcessing, "Sequence Tag Output", ICON_FA_TAG,
        {"sequence", "tag", "output", "ner", "decode"}, 0, false,
        "Declare token-level sequence tagger output and decode metadata", "", "",
        {{"Token Logits", PinType::Tensor, true, "Per-token logits [batch, seq_len, num_tags]"}},
        {{"Predictions", PinType::Tensor, false, "Token-level prediction tensor"}},
        {{"num_tags", "int", "0", "Number of BIO tags (0 = infer)", {}, ""},
         {"tag_vocab_file", "string", "", "Tag vocabulary file", {}, ""},
         {"decode_scheme", "enum", "BIO", "Decode scheme", {"BIO"}, ""}},
        NodeImplementationStatus::Implemented}, NodePropertiesEditor::Custom));
}

// =============================================================================
// Time Series Nodes
// =============================================================================
void NodeMetadataRegistry::InitializeTimeSeriesNodes() {
    // Check step (data_studio_design.md 5.3; TOFIX148 D4, one check model):
    // row counts, allowed values, unique, not empty, range; stop on failure.
    RegisterNode({NodeType::RowCountCheck, NodeCategory::DataTransform,
        "Check", ICON_FA_CHECK_DOUBLE,
        {"check", "count", "rows", "expect", "quality", "allowed", "unique", "empty", "range"}, 0, false,
        "Stop the run unless the data holds: a row count, allowed values, unique, not empty or a range", "", "",
        {{"Data", PinType::Dataset, true, "Input table"}},
        {{"Data", PinType::Dataset, true, "The same table, when the check passes"}},
        {{"check_name", "string", "", "Label shown when the check fails", {}, ""},
         {"check", "enum", "row_count", "What is checked",
          {"row_count", "allowed_values", "unique", "not_empty", "range"}, ""},
         {"expected_rows", "string", "", "Exact number of rows expected", {}, ""},
         {"min_rows", "string", "", "Fewest rows allowed", {}, ""},
         {"max_rows", "string", "", "Most rows allowed", {}, ""},
         {"count_true_column", "string", "",
          "Count only rows where this boolean column is true", {}, ""},
         {"count_column", "string", "", "Count only rows where this column equals count_value", {}, ""},
         {"count_value", "string", "", "Value to match in count_column (compared as text)", {}, ""},
         {"column", "string", "", "allowed_values, not_empty, range: the column checked", {}, ""},
         {"columns", "string", "", "unique: the columns whose values must not repeat (comma list)", {}, ""},
         {"allowed", "string", "", "allowed_values: the values allowed (comma list, compared as text)", {}, ""},
         {"min_value", "string", "", "range: the smallest value allowed", {}, ""},
         {"max_value", "string", "", "range: the largest value allowed", {}, ""},
         {"on_failure", "enum", "stop", "What a failed check does", {"stop"}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TimeSeriesSegment, NodeCategory::TimeSeries,
        "Time Integrity & Segments", ICON_FA_CLOCK,
        {"timestamp", "integrity", "gap", "segment"}, 0, false,
        "Validate ordered timestamps and assign continuous segment IDs", "", "",
        {{"Data", PinType::Dataset, true, "Input time-ordered table"}},
        {{"Segmented", PinType::Dataset, true,
          "Input table plus segment and time-delta metadata"}},
        {{"timestamp_col", "string", "", "Timestamp column", {}, ""},
         {"gap_threshold_seconds", "float", "30",
          "Start a new segment at deltas greater than or equal to this value",
          {}, ""},
         {"segment_col", "string", "__segment_id",
          "Output continuous-segment column", {}, ""},
         {"delta_col", "string", "__time_delta_seconds",
          "Output seconds-since-previous-row column", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TimeSeriesWindow, NodeCategory::TimeSeries, "Sliding Window", ICON_FA_CHART_LINE,
        {"window", "sliding", "sequence"}, 0, false, "Create sliding windows", "", "",
        {{"Data", PinType::Dataset, true, "Input time-ordered table"}},
        {{"Windowed", PinType::Dataset, true, "Windowed table with x_* features, ordered y targets, and hidden target bounds"}},
        {{"value_col", "string", "", "Numeric source/target column", {}, ""},
         {"feature_cols", "string", "", "Extra numeric feature columns to window", {}, ""},
         {"time_col", "string", "", "Optional numeric time column", {}, ""},
         {"segment_col", "string", "", "Optional int64 segment column; windows cannot cross segment boundaries", {}, ""},
         {"input_width", "int", "12", "Lookback steps per sample", {}, ""},
         {"label_width", "int", "1", "Ordered forecast target steps", {}, ""},
         {"shift", "int", "1", "Forecast offset", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TimeSeriesFeatures, NodeCategory::TimeSeries, "TS Features", ICON_FA_SLIDERS,
        {"features", "lag", "rolling"}, 0, false, "Extract TS features", "", "",
        {{"Data", PinType::Dataset, true, "Input time-ordered table"}},
        {{"Enriched", PinType::Dataset, true, "Input table plus lag and rolling feature columns"}},
        {{"value_col", "string", "", "Numeric column to featurize", {}, ""},
         {"lag_values", "string", "", "Lag values", {}, ""},
         {"rolling_windows", "string", "", "Rolling window sizes", {}, ""},
         {"rolling_aggregations", "string", "mean", "Rolling aggregations", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TimeSeriesLag, NodeCategory::TimeSeries, "TS Lag", ICON_FA_CHART_LINE,
        {"lag", "lagged", "time", "series"}, 0, false, "Add lag columns for one numeric time-series column", "", "",
        {{"Data", PinType::Dataset, true, "Input time-ordered table"}},
        {{"Lagged", PinType::Dataset, true, "Input table plus lag feature columns"}},
        {{"columns", "string", "", "Numeric column to lag", {}, ""},
         {"lag_periods", "string", "1", "Comma-separated lag periods", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TimeSeriesSplit, NodeCategory::TimeSeries, "TS Split", ICON_FA_SCISSORS,
        {"split", "train", "test"}, 0, false, "Chronological split", "", "",
        {{"Data", PinType::Dataset, true, "Input time-ordered table"}},
        {{"Partitioned", PinType::Dataset, true, "Input table plus __partition__ split column"}},
        {{"train_ratio", "float", "0.8", "Train ratio", {}, ""},
         {"val_ratio", "float", "0.1", "Validation ratio", {}, ""},
         {"test_ratio", "float", "0.1", "Test ratio", {}, ""},
         {"boundary_policy", "enum", "targets_within_partition", "Window boundary policy", {"targets_within_partition", "window_rows"}, ""},
         {"train_end_source_row", "int", "-1", "Exclusive Train source-row boundary (-1 uses ratios)", {}, ""},
         {"val_end_source_row", "int", "-1", "Exclusive Validation source-row boundary (-1 uses ratios)", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::SeasonalNaive, NodeCategory::TimeSeries, "Seasonal Naive", ICON_FA_REPEAT,
        {"seasonal", "naive", "baseline", "forecast", "rolling"}, 0, false,
        "Repeat the latest seasonal cycle as a deterministic forecast baseline", "", "",
        {{"Windowed", PinType::Dataset, true, "Sliding Window output with x_* history and ordered y targets"}},
        {{"Predictions", PinType::Dataset, true, "Long-form actual/prediction rows for filtering and Regression Metrics. An empty feature list in a later step leaves prediction and error out"}},
        {{"seasonal_period", "int", "1", "Observations in one seasonal cycle", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::LogTransform, NodeCategory::Preprocessing, "Log Transform", ICON_FA_CHART_LINE,
        {"log", "log1p", "log10", "log2", "skew", "stabilize", "time", "series"}, 0, false,
        "log(x) or log(1 + x) of number columns",
        "Takes the log of each chosen column in base e, 10 or 2, to pull in a long right tail or steady exponential growth. "
        "log(1 + x) keeps zeros; plain log needs values above 0.", "",
        {{"Data", PinType::Dataset, true, "Input table"}},
        {{"Transformed", PinType::Dataset, true, "Input table with the columns transformed"}},
        {{"columns", "string", "", "Columns to transform (empty = numeric auto-detect, except the columns earlier model steps added)", {}, ""},
         {"label_col", "string", "", "Label column to exclude", {}, ""},
         {"exclude_columns", "string", "", "Additional columns to exclude from numeric auto-detect (comma-separated)", {}, ""},
         {"base", "enum", "natural", "Log base: e (natural), 10 or 2", {"natural", "log10", "log2"}, ""},
         {"use_log1p", "bool", "true", "log(1 + x): keeps zeros; values must be above -1. Off: log(x), values above 0", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Differencing, NodeCategory::TimeSeries, "Differencing", ICON_FA_MINUS,
        {"difference", "differencing", "lag", "stationary", "time", "series"}, 0, false,
        "Difference a numeric column by lag and order", "", "",
        {{"Data", PinType::Dataset, true, "Input table"}},
        {{"Differenced", PinType::Dataset, true, "Shortened table after differencing"}},
        {{"value_col", "string", "", "Numeric column to difference", {}, ""},
         {"lag", "int", "1", "Lag", {}, ""},
         {"order", "int", "1", "Differencing order", {}, ""}},
        NodeImplementationStatus::Implemented});
}

// =============================================================================
// Audio Nodes
// =============================================================================
namespace {

// The parameters of the Spectrogram, Mel Spectrogram and MFCC nodes, read by
// ReadAudioFeatureNode (audio_features.h). Their defaults are torchaudio's,
// and librosa's for what torchaudio does not have.
std::vector<ParameterDefinition> AudioFeatureParameters(gui::NodeType type) {
    const bool mel = type != gui::NodeType::Spectrogram;
    const bool mfcc = type == gui::NodeType::MFCC;
    const char* frames = "Frames";
    const char* bands = "Mel bands";
    const char* values = "Values";
    std::vector<ParameterDefinition> parameters;
    if (mfcc)
        parameters.push_back({"n_mfcc", "int", "40",
            "Coefficients kept of the type-2 orthonormal DCT of each frame's mel bands: the model's inputs per "
            "frame. At most N Mels",
            {}, ">0", "N MFCC", values});
    parameters.push_back({"n_fft", "int", "400",
        "FFT size in samples: a frame's frequencies are the sample rate / n_fft apart, up to half the sample rate. "
        "With Centre frames and reflected ends, a clip must be longer than half of it",
        {}, ">1", "N FFT", frames});
    parameters.push_back({"win_length", "int", "0",
        "Samples of the clip each frame looks at, at most N FFT (shorter: zeros on both sides). 0 = N FFT",
        {}, ">=0", "Window length", frames});
    parameters.push_back({"hop_length", "int", "0",
        "Samples from one frame to the next: with Centre frames a clip gives 1 + samples / hop of them. 0 = half the "
        "window",
        {}, ">=0", "Hop length", frames});
    ParameterDefinition window{"window", "enum", "hann",
        "The weight of each sample in a frame, periodic as torch.hann_window and torch.hamming_window make them. "
        "Rectangular: every sample counts the same",
        {"hann", "hamming", "rectangular"}, "", "Window", frames};
    window.enum_labels = {"Hann", "Hamming", "Rectangular"};
    parameters.push_back(std::move(window));
    parameters.push_back({"center", "bool", "true",
        "Each frame is centred on its sample: the clip's ends are padded by half of N FFT. Off: the first frame "
        "starts at the first sample, and only whole frames count",
        {}, "", "Centre frames", frames});
    ParameterDefinition pad{"pad_mode", "enum", "reflect",
        "What the padding at the clip's ends holds (Centre frames only): the clip mirrored, zeros, or its first and "
        "last sample repeated",
        {"reflect", "constant", "replicate"}, "", "Padding", frames, false, true};
    pad.enum_labels = {"Reflection", "Zeros", "Edge sample"};
    parameters.push_back(std::move(pad));
    parameters.push_back({"preemphasis", "float", "0",
        "Lifts the high frequencies of the clip; speech commonly uses 0.97. 0 = off. Each sample loses this share of "
        "the one before it (torchaudio's preemphasis), over the clip's own samples, before anything else is computed: "
        "the extra values per frame read the lifted clip too. Speak cannot make sound from a Mel made with it",
        {}, "0-1", "Pre-emphasis", "Before the frames"});
    if (mel) {
        parameters.push_back({"n_mels", "int", "128",
            mfcc ? "Mel bands each frame is summed into before the DCT. More than N FFT can tell apart leaves bands "
                   "without a frequency, and Compile warns"
                 : "Mel bands each frame is summed into: the model's inputs per frame. More than N FFT can tell apart "
                   "leaves bands without a frequency, and Compile warns",
            {}, ">0", "N Mels", bands});
        parameters.push_back({"fmin", "float", "0", "The lowest band's lower edge in Hz", {}, ">=0", "F min (Hz)", bands});
        parameters.push_back({"fmax", "float", "0",
            "The highest band's upper edge in Hz. 0 = half the sample rate, the highest frequency a recording holds",
            {}, ">=0", "F max (Hz)", bands});
        ParameterDefinition scale{"mel_scale", "enum", "htk",
            "The formula that spaces the bands. HTK: 2595 log10(1 + f / 700), torchaudio's default. Slaney: even "
            "steps up to 1 kHz and logarithmic above, librosa's default",
            {"htk", "slaney"}, "", "Mel scale", bands};
        scale.enum_labels = {"HTK", "Slaney"};
        parameters.push_back(std::move(scale));
        ParameterDefinition norm{"mel_norm", "enum", "none",
            "None: every band's filter peaks at 1. Slaney: each is divided by its width in Hz, so wide bands do not "
            "weigh more; librosa's default",
            {"none", "slaney"}, "", "Mel norm", bands};
        norm.enum_labels = {"None", "Slaney"};
        parameters.push_back(std::move(norm));
    }
    ParameterDefinition power{"power", "enum", "2",
        "What a frequency's size is before the bands and the scale: its power (the squared magnitude) or its magnitude",
        {"2", "1"}, "", "Power", values};
    power.enum_labels = {"Power", "Magnitude"};
    parameters.push_back(std::move(power));
    ParameterDefinition scale{"scale", "enum", "db",
        mfcc ? "What the DCT reads. dB: 10 log10 of the mel energies (torchaudio's MFCC). Natural log: ln of them"
             : "dB: 10 log10 of the power, 20 log10 of the magnitude (torchaudio's AmplitudeToDB). Natural log: ln. "
               "Linear: the values as they are, where a few loud ones cover the rest. PCEN evens out loudness over "
               "time, instead of a logarithm: each band is divided by its own recent loudness, so a quiet recording "
               "and a steady hum change it little (Wang et al. 2017). Speak cannot make sound from PCEN values",
        {"db", "log"}, "", mfcc ? "Mel input" : "Scale", values};
    scale.enum_labels = {"dB", "Natural log"};
    if (!mfcc) {
        scale.enum_values.insert(scale.enum_values.end(), {"linear", "pcen"});
        scale.enum_labels.insert(scale.enum_labels.end(), {"Linear", "PCEN"});
    }
    parameters.push_back(std::move(scale));
    if (!mfcc) {
        // Shown with PCEN only (properties_parameter_rules.cpp).
        parameters.push_back({"pcen_gain", "float", "0.98",
            "PCEN only. 1 takes the loudness out, 0 leaves it: the power its recent loudness is raised to before a "
            "band is divided by it",
            {}, "0-10", "Gain", values});
        parameters.push_back({"pcen_bias", "float", "2",
            "PCEN only. Added before the root and taken off after it: higher, and small values are squeezed less",
            {}, "0-1000", "Bias", values});
        parameters.push_back({"pcen_power", "float", "0.5",
            "PCEN only. The root that squeezes what is left: 0.5 is the square root, lower squeezes more. Above 0",
            {}, "0-10", "PCEN power", values});
        parameters.push_back({"pcen_time_constant", "float", "0.4",
            "PCEN only. How long the loudness is averaged over, in seconds, looking back only. It starts at each "
            "clip's first frame (librosa starts as if every value before the clip had been 1)",
            {}, ">0", "Time constant (s)", values});
        parameters.push_back({"pcen_epsilon", "float", "0.000001",
            "PCEN only. What counts as silence, as an energy: well under it nothing is lifted. Very quiet recordings "
            "may need less",
            {}, ">0", "Epsilon", values});
    }
    parameters.push_back({"top_db", "float", "80",
        "dB only: values further below the clip's loudest are raised to this distance, so near-silence does not "
        "stretch the range. 0 = no limit",
        {}, ">=0", "Top dB", values});
    parameters.push_back({"floor", "float", "1e-10",
        "dB and natural log: smaller values are raised to this one first, since the log of 0 is minus infinity",
        {}, ">0", "Floor", values, false, true});
    // The line under them says what the model reads (properties_presentation.cpp).
    const char* extra = "Extra values per frame";
    const std::string beside =
        " One value a frame on this node's own frames, after the values above and their deltas; it has no deltas of its "
        "own. Normalize Per bin or Per clip scales it by its own mean and std, and an Audio Augmentation's frequency "
        "mask leaves it (librosa's)";
    parameters.push_back({"rms", "bool", "false",
        "How loud the frame is: the root of the mean square of its samples." + beside, {}, "", "Loudness (RMS)", extra});
    parameters.push_back({"zero_crossings", "bool", "false",
        "The share of the frame's samples where the sound changes sign: high for hiss and s sounds, low for a hum." +
            beside,
        {}, "", "Zero crossings", extra});
    parameters.push_back({"spectral_centroid", "bool", "false",
        "The mean frequency of the frame's magnitude spectrum in Hz: how bright it sounds." + beside +
            ". In Hz: put a Normalize Per bin after this node",
        {}, "", "Spectral centroid", extra});
    parameters.push_back({"spectral_bandwidth", "bool", "false",
        "How far the frequencies spread around the spectral centroid, in Hz: small for a clear tone, large for noise." +
            beside + ". In Hz: put a Normalize Per bin after this node",
        {}, "", "Spectral bandwidth", extra});
    parameters.push_back({"spectral_rolloff", "bool", "false",
        "The frequency in Hz below which the Rolloff share of the frame's magnitude lies." + beside +
            ". In Hz: put a Normalize Per bin after this node",
        {}, "", "Spectral rolloff", extra});
    parameters.push_back({"rolloff_share", "float", "0.85",
        "The frequency below which this share of the sound lies: above 0 and below 1. Read with Spectral rolloff only",
        {}, "0-1", "Rolloff share", extra});
    const char* deltas_group = "Deltas";
    const std::string what = mfcc ? "coefficient" : mel ? "band" : "frequency bin";
    ParameterDefinition deltas{"deltas", "enum", "none",
        "Each " + what + "'s change over time, appended after the values above (torchaudio's compute_deltas): "
        "Delta doubles the values per frame, Delta and delta-delta (the deltas' own change) triples them; 13 MFCCs "
        "with both give the classic 39 values a frame of speech models. Each clip's own frames: at its first and last "
        "frame the frame itself is repeated past the end, never the padding of a shorter clip. Computed before "
        "Normalize, so Per bin fits every value and Per clip takes the values, the deltas and the delta-deltas each by "
        "their own mean and std. An Audio Augmentation's frequency mask removes the same band from all three (the "
        "Engine's rule: torchaudio has none for masking stacked deltas)",
        {"none", "delta", "delta_delta"}, "", "Deltas", deltas_group};
    deltas.enum_labels = {"None", "Delta", "Delta and delta-delta"};
    parameters.push_back(std::move(deltas));
    parameters.push_back({"delta_win_length", "int", "5",
        "Frames each delta reads, odd, 3 to 99: d(t) = sum over k = 1 .. N of k (c(t + k) - c(t - k)) / (2 sum k^2), "
        "N = (window - 1) / 2. 5 (torchaudio's and the usual speech setting) reads 2 frames either side; a wider "
        "window gives smoother, slower deltas. The delta-deltas use the same window",
        {}, "3-99", "Delta window", deltas_group});
    return parameters;
}

// ReadAudioFeatureNode's of a Kaldi Filterbank: the defaults are Kaldi's and
// torchaudio.compliance.kaldi.fbank's, without dither.
std::vector<ParameterDefinition> KaldiFilterbankParameters() {
    const char* frames = "Frames";
    const char* bands = "Mel bands";
    const char* values = "Values";
    ParameterDefinition window{"window", "enum", "povey",
        "The weight of each sample in a frame, symmetric as Kaldi makes it. Povey: Kaldi's own, a Hann window raised to "
        "0.85. Rectangular: every sample counts the same",
        {"povey", "hann", "hamming", "rectangular"}, "", "Window", frames};
    window.enum_labels = {"Povey", "Hann", "Hamming", "Rectangular"};
    ParameterDefinition spectrum{"spectrum", "enum", "power",
        "What a frequency's size is before the bands: its power (the squared magnitude) or its magnitude",
        {"power", "magnitude"}, "", "Spectrum", values};
    spectrum.enum_labels = {"Power", "Magnitude"};
    ParameterDefinition samples{"sample_scale", "enum", "as_recorded",
        "Models trained with Kaldi read samples as 16-bit numbers: choose Times 32768 to give such a model the values "
        "it learned from. As recorded: the Engine's samples, -1 to 1; with the logarithm every value is then lower "
        "by the same number",
        {"as_recorded", "sixteen_bit"}, "", "Sample scale", values};
    samples.enum_labels = {"As recorded (-1 to 1)", "Times 32768 (Kaldi models)"};
    return {
        {"frame_length_ms", "float", "25", "How long a frame is, in milliseconds, cut to whole samples", {}, ">0",
         "Frame length (ms)", frames},
        {"frame_shift_ms", "float", "10", "From one frame's start to the next, in milliseconds, cut to whole samples",
         {}, ">0", "Frame shift (ms)", frames},
        window,
        {"preemphasis", "float", "0.97",
         "Lifts the high frequencies within each frame. 0 = off. Each sample loses this share of the one before it", {},
         "0-1", "Pre-emphasis", frames},
        {"remove_dc_offset", "bool", "true", "Takes each frame's mean off it first, so a constant offset of the "
         "recording does not reach the lowest band", {}, "", "Remove each frame's mean", frames},
        {"snip_edges", "bool", "true",
         "Only frames that lie in the clip whole: 1 + (samples - frame) / shift of them. Off: a frame for every shift, "
         "the clip mirrored at its ends",
         {}, "", "Only whole frames", frames},
        {"round_to_power_of_two", "bool", "true",
         "Zeros after each frame up to the next power of two before the Fourier transform, as Kaldi does. Off: a "
         "transform as long as the frame, which must then have an even number of samples",
         {}, "", "FFT length to a power of two", frames},
        {"n_mels", "int", "23", "Mel bands each frame is summed into: the model's inputs per frame, 4 or more. Speech "
         "models trained with Kaldi often use 80", {}, ">=4", "Bands", bands},
        {"fmin", "float", "20", "The lowest band's lower edge in Hz", {}, ">=0", "Lowest frequency (Hz)", bands},
        {"fmax", "float", "0",
         "The highest band's upper edge in Hz. 0 = half the sample rate; below 0, this far under it, as Kaldi reads it",
         {}, "", "Highest frequency (Hz)", bands},
        spectrum,
        {"log", "bool", "true", "The natural logarithm of each band, with Kaldi's floor of 1.19e-7. Off: the energies "
         "as they are", {}, "", "Logarithm", values},
        samples};
}

// ReadAudioFeatureNode's of Chroma: the defaults are librosa's chroma_stft,
// but for the tuning, which librosa guesses from each clip.
std::vector<ParameterDefinition> ChromaParameters() {
    const char* frames = "Frames";
    const char* classes = "Pitch classes";
    ParameterDefinition window{"window", "enum", "hann", "The weight of each sample in a frame, periodic as "
        "torch.hann_window and torch.hamming_window make them. Rectangular: every sample counts the same",
        {"hann", "hamming", "rectangular"}, "", "Window", frames};
    window.enum_labels = {"Hann", "Hamming", "Rectangular"};
    return {
        {"n_fft", "int", "2048",
         "FFT size in samples: a frame's frequencies are the sample rate / n_fft apart. Low notes lie close together, "
         "so use a long one: 2048 at 22050 Hz tells notes apart from about 180 Hz up",
         {}, ">1", "N FFT", frames},
        {"win_length", "int", "0", "Samples of the clip each frame looks at, at most N FFT (shorter: zeros on both "
         "sides). 0 = N FFT", {}, ">=0", "Window length", frames},
        {"hop_length", "int", "512", "Samples from one frame to the next: with Centre frames a clip gives 1 + samples / "
         "hop of them. 0 = half the window", {}, ">=0", "Hop length", frames},
        window,
        {"center", "bool", "true", "Each frame is centred on its sample: the clip is mirrored past its ends by half of "
         "N FFT. Off: the first frame starts at the first sample, and only whole frames count", {}, "",
         "Centre frames", frames},
        {"n_chroma", "int", "12", "12 = the notes of an octave, C first: the model's inputs per frame. 24 or 36 tell "
         "quarter tones and finer apart. At most 1024", {}, "1-1024", "Classes", classes},
        {"tuning", "float", "0", "How far the music is from A = 440 Hz, in classes: 0.5 is half a class higher. The same "
         "for every recording", {}, "", "Tuning", classes}};
}

// ReadAudioAugmentationNode's: the steps on the waveforms, then the masks.
std::vector<ParameterDefinition> AudioAugmentationParameters() {
    ParameterDefinition rooms{"rooms", "enum", "recorded",
                              "Recorded: one of the Rooms pin's recordings per clip. Made: an echo that dies away, drawn "
                              "per clip",
                              {"recorded", "made"}, "", "Rooms", "Room"};
    rooms.enum_labels = {"Recorded: the Rooms pin", "Made by the Engine"};
    ParameterDefinition applies_to{
        kAppliesToParameter, "enum", kAudioAppliesToWords[0],
        "Train: the model hears Validation and Test as recorded. Train, Validation and Test: a Validation or Test clip "
        "is changed too, drawn once for the clip whatever the run's seed, so it sounds the same every epoch and every run. A "
        "model that takes noise out needs it: without it there is no noise to take out of those clips",
        {kAudioAppliesToWords.begin(), kAudioAppliesToWords.end()}, "", "Applies to", "Clips"};
    applies_to.enum_labels = {"Train", "Train, Validation and Test"};
    return {
        applies_to,
        {"gain_probability", "float", "0.5", "The chance a clip gets a gain. 0 = never", {}, "0-1",
         "Gain probability", "Gain"},
        {"gain_min_db", "float", "-6", "The lowest gain drawn, in dB (negative: quieter)", {}, "-60-60", "Gain min (dB)",
         "Gain"},
        {"gain_max_db", "float", "6", "The highest gain drawn, in dB", {}, "-60-60", "Gain max (dB)", "Gain"},
        {"noise_probability", "float", "0.5", "The chance a clip gets Gaussian noise. 0 = never. A silent clip "
         "gets none (no SNR can be measured)", {}, "0-1", "Gaussian noise probability", "Gaussian noise"},
        {"snr_min_db", "float", "10", "The lowest signal-to-noise ratio drawn, in dB over the clip's own samples "
         "(lower: louder noise)", {}, "-30-100", "SNR min (dB)", "Gaussian noise"},
        {"snr_max_db", "float", "30", "The highest signal-to-noise ratio drawn, in dB", {}, "-30-100", "SNR max (dB)",
         "Gaussian noise"},
        {"recorded_noise_probability", "float", "0.5", "The chance a clip gets a piece of a noise recording. "
         "0 = never", {}, "0-1", "Recorded noise probability", "Recorded noise"},
        {"recorded_snr_min_db", "float", "5", "The loudest noise: how far the clip stands above it", {}, "-30-100",
         "Recorded noise SNR min (dB)", "Recorded noise"},
        {"recorded_snr_max_db", "float", "25", "The quietest noise", {}, "-30-100", "Recorded noise SNR max (dB)",
         "Recorded noise"},
        rooms,
        {"room_probability", "float", "0.5", "The chance a clip gets a room's echo. 0 = never", {}, "0-1",
         "Room probability", "Room"},
        {"echo_min_s", "float", "0.2", "The time the echo takes to fall by 60 dB", {}, "0.01-10",
         "Room echo length min (s)", "Room"},
        {"echo_max_s", "float", "0.8", "The time the echo takes to fall by 60 dB", {}, "0.01-10",
         "Room echo length max (s)", "Room"},
        {"direct_min_db", "float", "0", "How far the voice itself stands above its echo. Lower: further from the "
         "microphone", {}, "-30-60", "Room direct sound min (dB)", "Room"},
        {"direct_max_db", "float", "12", "How far the voice itself stands above its echo. Lower: further from the "
         "microphone", {}, "-30-60", "Room direct sound max (dB)", "Room"},
        {"freq_mask_probability", "float", "0.5", "The chance a clip gets its frequency masks. 0 = never", {},
         "0-1", "Frequency mask probability", "Frequency masks"},
        {"freq_masks", "int", "1", "Frequency masks a clip gets: bands of bins set to 0 in every frame. With the "
         "feature node's Deltas, each band is set to 0 in the values and at the same bins of the deltas and "
         "delta-deltas (the Engine's rule: torchaudio has none for it), so the band is gone from all three. The "
         "Extra values per frame are no bins and stay", {}, "0-10",
         "Frequency masks", "Frequency masks"},
        {"freq_mask_bins", "int", "10", "The widest band, in bins (mel bands, frequency bins or coefficients; "
         "with Deltas, the feature's own bins, never the deltas appended to them); the width is drawn from 0 to this",
         {}, "1-4096", "Frequency mask bins", "Frequency masks"},
        {"time_mask_probability", "float", "0.5", "The chance a clip gets its time masks. 0 = never", {}, "0-1",
         "Time mask probability", "Time masks"},
        {"time_masks", "int", "1", "Time masks a clip gets: runs of frames set to 0 in every bin, inside the clip's "
         "own frames", {}, "0-10", "Time masks", "Time masks"},
        {"time_mask_frames", "int", "20", "The longest run, in frames (at most the clip's own frames); the length is "
         "drawn from 0 to this", {}, "1-100000", "Time mask frames", "Time masks"}};
}

// ReadVoiceActivityNode's.
std::vector<ParameterDefinition> VoiceActivityParameters() {
    const char* silence = "Silence";
    ParameterDefinition remove{"remove", "enum", "ends",
        "Ends: only before the first sound and after the last. All: pauses inside the clip too", {"ends", "all"}, "",
        "Remove", silence};
    remove.enum_labels = {"Silence at the ends", "All silence"};
    return {
        remove,
        {"threshold", "float", "0.4", "How far a frame must stand above the clip's own background. Higher: more counts "
         "as silence", {}, ">0", "Threshold", silence},
        {"hold_ms", "float", "100", "Sound this close to a kept part is kept too, so soft beginnings and ends stay", {},
         "0-60000", "Hold (ms)", silence},
        {"shortest_ms", "float", "60", "Anything shorter, such as a click, counts as silence", {}, "0-60000",
         "Shortest sound (ms)", silence},
        {"range_db", "float", "60", "How far below the clip's loudest part the background may lie", {}, "1-120",
         "Range (dB)", silence}};
}

// ReadEvenLevelNode's.
std::vector<ParameterDefinition> EvenLevelParameters() {
    const char* level = "Level";
    return {
        {"level_db", "float", "-23", "The level every recording is brought to: the root mean square of its samples, in dB of "
         "full scale", {}, "-60-0", "Level (dB)", level},
        {"peak_db", "float", "-1", "No sample goes above this. A recording with loud peaks stays below the level for it, so "
         "nothing is clipped", {}, "-60-0", "Peak limit (dB)", level},
        {"most_gain_db", "float", "40", "No recording is raised by more than this, so one with nothing in it does not become "
         "a loud hiss", {}, "0-120", "Most gain (dB)", level}};
}

}  // namespace

void NodeMetadataRegistry::InitializeAudioNodes() {
    RegisterNode({NodeType::Spectrogram, NodeCategory::Audio, "Spectrogram", ICON_FA_CHART_AREA,
        {"spectrogram", "stft", "audio", "frequency"}, 0, false,
        "The frequencies of every clip over time: a short-time Fourier transform, its power or magnitude, in dB by "
        "default. Computed on the training device as torchaudio computes it, once when training starts into the "
        "project's prepared audio set (on every batch with Random (Train) or an Audio Augmentation's gain, noise or echo), and read by Train, "
        "Run Test and Local Debug; a pipeline run does not compute it. The model reads [frames, n_fft / 2 + 1] per clip"
        " (2 or 3 times as many values with Deltas, one more for each of the Extra values per frame); each clip's own frames, the frames after a shorter clip's 0 and its length carried with the batch. "
        "Nothing scales them: put a Normalize after this node (Per bin or Per clip) to centre and scale them. Linked from a Sound pin of a table with its output unlinked, "
        "the model does not read it: its settings give the frames a Number list is counted in", "", "",
        {{"Waveform", PinType::Tensor, true, "Waveform"}},
        {{"Spectrogram", PinType::Tensor, true, "[batch, frames, n_fft / 2 + 1] (x 2 or x 3 with deltas, + extra values)"}},
        AudioFeatureParameters(NodeType::Spectrogram),
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::MelSpectrogram, NodeCategory::Audio, "Mel Spectrogram", ICON_FA_CHART_AREA,
        {"mel", "spectrogram", "audio", "speech"}, 0, false,
        "Every clip's spectrogram summed into mel bands, which are narrow at low frequencies and wide at high ones as "
        "hearing is, in dB by default. Computed on the training device as torchaudio computes it, once when training "
        "starts into the project's prepared audio set (on every batch with Random (Train) or an Audio Augmentation's gain, noise or echo), "
        "and read by Train, Run Test and Local Debug; a pipeline run does not compute it. The model reads [frames, n_mels] per clip"
        " (2 or 3 times as many values with Deltas, one more for each of the Extra values per frame); each clip's own frames, the frames after a shorter clip's 0 and its length carried with the batch. "
        "Nothing scales them: put a Normalize after this node (Per bin or Per clip) to centre and scale them. Linked from a Sound pin of a table with its output unlinked, "
        "the model does not read it: its settings give the frames a Number list is counted in", "", "",
        {{"Waveform", PinType::Tensor, true, "Waveform"}},
        {{"MelSpec", PinType::Tensor, true, "[batch, frames, n_mels] (x 2 or x 3 with deltas, + extra values)"}},
        AudioFeatureParameters(NodeType::MelSpectrogram),
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::MFCC, NodeCategory::Audio, "MFCC", ICON_FA_WAVE_SQUARE,
        {"mfcc", "cepstral", "audio", "speech"}, 0, false,
        "Every clip's mel-frequency cepstral coefficients: the discrete cosine transform of each frame's mel bands in "
        "dB, a short description of the sound's shape. Computed on the training device as torchaudio computes them, "
        "once when training starts into the project's prepared audio set (on every batch with Random (Train) or an "
        "Audio Augmentation's gain, noise or echo), and read by Train, Run Test and Local Debug; a pipeline run does not compute them. The model reads [frames, n_mfcc] per "
        "clip (2 or 3 times as many values with Deltas: 13 MFCCs with deltas and delta-deltas give 39; one more for each of the Extra values per frame); each clip's own frames, the frames after a shorter clip's 0 and its length carried with the batch. "
        "Nothing scales them: put a Normalize after this node (Per bin or Per clip) to centre and scale them. Linked from a Sound pin of a table with its output unlinked, "
        "the model does not read it: its settings give the frames a Number list is counted in", "", "",
        {{"Waveform", PinType::Tensor, true, "Waveform"}},
        {{"MFCC", PinType::Tensor, true, "[batch, frames, n_mfcc] (x 2 or x 3 with deltas, + extra values)"}},
        AudioFeatureParameters(NodeType::MFCC),
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::KaldiFilterbank, NodeCategory::Audio, "Kaldi Filterbank", ICON_FA_CHART_AREA,
        {"kaldi", "fbank", "filterbank", "mel", "audio", "speech", "log mel"}, 0, false,
        "Mel bands as the Kaldi speech toolkit computes them",
        "The log mel energies most speech models trained with Kaldi, ESPnet or WeNet read (torchaudio's "
        "compliance.kaldi.fbank). It is not a Mel Spectrogram with other settings: frames are set in milliseconds and "
        "start with the clip, each loses its mean and is pre-emphasised by itself, the window is Povey's, and the bands "
        "lie on Kaldi's own mel scale. Use it to match such a model; for a new one a Mel Spectrogram does as well. "
        "Computed on the training device, once when training starts into the project's prepared audio set (on every "
        "batch with Random (Train) or an Audio Augmentation's gain, noise or echo), and read by Train, Run Test and Local "
        "Debug. Kaldi's random dither is left out: the same clip always gives the same values. The model reads "
        "[frames, bands] per clip, each clip's own frames. Nothing scales them: put a Normalize after this node (Per "
        "bin or Per clip). A Pitch node cannot be measured beside it, and Speak makes sound from a Mel Spectrogram "
        "only.",
        "Data Loader -> Kaldi Filterbank -> Normalize (Per bin) -> Conv1D or LSTM",
        {{"Waveform", PinType::Tensor, true, "Waveform"}},
        {{"Filterbank", PinType::Tensor, true, "[batch, frames, bands]"}},
        KaldiFilterbankParameters(),
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Chroma, NodeCategory::Audio, "Chroma", ICON_FA_CHART_AREA,
        {"chroma", "chromagram", "music", "harmony", "chord", "key", "note", "pitch class"}, 0, false,
        "How much of each note of the octave a frame holds",
        "Every frequency of a frame's power spectrum is counted for the nearest notes, the same note in every octave "
        "together, and the frame is divided by its largest value (librosa's chroma_stft): 12 values from 0 to 1 that "
        "say which notes sound, not how loud or in which octave. For chords, keys and cover songs; it says little about "
        "speech. librosa guesses the tuning from each recording; here Tuning is a setting, so a clip's values never "
        "depend on its batch. Computed on the training device, once when training starts into the project's prepared "
        "audio set (on every batch with Random (Train) or an Audio Augmentation's gain, noise or echo), and read by Train, Run "
        "Test and Local Debug. The model reads [frames, classes] per clip, each clip's own frames; a silent frame is 0.",
        "Data Loader -> Chroma -> Conv1D or LSTM -> Global Avg Pool -> Dense",
        {{"Waveform", PinType::Tensor, true, "Waveform"}},
        {{"Chroma", PinType::Tensor, true, "[batch, frames, classes]"}},
        ChromaParameters(),
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::MelToAudio, NodeCategory::Audio, "Mel to Audio", ICON_FA_VOLUME_HIGH,
        {"mel", "audio", "sound", "speech", "speak", "tts", "griffin-lim", "vocoder", "synthesis"}, 0, false,
        "Turns the model's Mel frames into sound",
        "Names the output of a speech model that is its Mel, and how Speak turns that Mel into sound: the Mel node's "
        "scale (and a Normalize) undone, the frequencies found back from the Mel bands, then Griffin-Lim finds a "
        "phase that fits (torchaudio's, momentum included). Wire it from the layer whose loss reads the Data Loader's "
        "audio pin. The Mel's own settings come from the Mel Spectrogram node. It takes no part in training: no loss "
        "reads it, and a run's results and speed are the same with and without it. A model with one output trained "
        "against the recordings speaks without this node; with two, it says which one to hear.",
        "Text Embedding -> Length Regulator -> Time Distributed (Mel bins) -> L1 Loss on the audio, and the same Time "
        "Distributed -> Mel to Audio",
        {{"Mel", PinType::Tensor, true,
          "The Mel frames the model makes [frames, bins]: the layer trained against the recordings' Mel."}},
        {},
        {{"griffin_lim_steps", "int", "32",
          "How often Griffin-Lim corrects the phase, 0 or more. More: closer to the Mel, slower. Speak starts from it; "
          "training does not read it.",
          {}, ">=0", "Griffin-Lim steps", "Sound"},
         {"momentum", "float", "0.99",
          "How far each Griffin-Lim step carries on from the one before, 0 to below 1. 0 is the plain Griffin-Lim. "
          "Speak starts from it; training does not read it.",
          {}, "0.0-0.999", "Momentum", "Sound"},
         {"refine_steps", "int", "50",
          "Steps that fit the frequencies to the Mel bands before Griffin-Lim; 0 = off. Speak starts from it; training "
          "does not read it.",
          {}, ">=0", "Mel refinement", "Sound"}},
        NodeImplementationStatus::Implemented});

    ParameterDefinition pitch_scale{"normalization", "enum", "per_speaker",
        "Per speaker: each speaker's pitch by their own mean and std, so the value says how the voice moves and the "
        "speaker embedding says how high it is (wire the speaker pin). Whole set: one mean and std for every "
        "recording. A speaker without a voiced Train recording takes the whole set's.",
        {"per_speaker", "whole_set"}, "", "Normalization", "Normalization"};
    pitch_scale.enum_labels = {"Per speaker", "Whole set"};
    RegisterNode({NodeType::Pitch, NodeCategory::Audio, "Pitch", ICON_FA_WAVE_SQUARE,
        {"pitch", "f0", "fundamental frequency", "voiced", "melody", "speech", "tts", "yin", "fastpitch"}, 0, false,
        "Measures the pitch of the recordings, one value per Mel frame, and which frames have one",
        "For a table of texts and their recordings. A text says neither the melody nor the voice's height, so a model without pitch "
        "learns the average of all the ways a sentence can be said, and its Mel is blurred. This node measures the "
        "recordings' fundamental frequency (YIN's difference function, then the likeliest path through each "
        "recording) on the frames of the Mel node on the same audio pin, once, on the training device, into the "
        "project's prepared audio set. The model reads (ln Hz - mean) / std of the voiced frames and 0 for the "
        "others; mean and std come from the voiced frames of the Train recordings only, and are kept with the "
        "checkpoint. Its outputs go to a Duration Average, which gives one value per character: Speak has no "
        "recording, so no other layer may read them.",
        "Data Loader (audio) -> Pitch -> Duration Average (Values and Weights) -> Conv1D -> Add with the encodings -> "
        "the decoder's Length Regulator",
        {{"Waveform", PinType::Tensor, true, "The Data Loader's audio pin, which a Mel Spectrogram reads too."}},
        {{"Pitch", PinType::Tensor, true,
          "[frames, 1]: each frame's normalized pitch, 0 where unvoiced. To a Duration Average's Values."},
         {"Voiced", PinType::Tensor, false,
          "[frames, 1]: 1 where the frame has a pitch, 0 elsewhere. To the same Duration Average's Weights."}},
        {{"fmin", "float", "65",
          "The lowest pitch looked for, in Hz, at least 1. 65 suits speech; a much lower value takes longer to "
          "measure and lets a deep voice's half pitch in.",
          {}, ">=1", "Lowest pitch (Hz)", "Range"},
         {"fmax", "float", "600",
          "The highest pitch looked for, in Hz: above the lowest and at most a quarter of the recordings' sample "
          "rate. 600 suits speech; singing and small children may need more.",
          {}, ">=1", "Highest pitch (Hz)", "Range"},
         {"voicing_threshold", "float", "0.3",
          "How regular a frame must be to count as voiced, above 0 and below 1. Lower: only very regular frames "
          "have a pitch. Higher: breathy and noisy frames get one too.",
          {}, "0-1", "Voicing threshold", "Range"},
         pitch_scale},
        NodeImplementationStatus::Implemented});

    ParameterDefinition mask_kind{cyxwiz::kMaskKindParameter, "enum", "magnitude",
        "Magnitude: one value for each frequency, how much of it to keep; the sound keeps its phase. Complex: two values "
        "for each frequency (a real and an imaginary part), which can also mend the phase and need a stronger model",
        {"magnitude", "complex"}, "", "Kind", "Mask"};
    mask_kind.enum_labels = {"Magnitude", "Complex"};
    RegisterNode({NodeType::ApplyMask, NodeCategory::Audio, "Apply Mask", ICON_FA_TABLE,
        {"mask", "noise", "denoise", "noise removal", "speech enhancement", "separation", "stft", "istft", "audio",
         "sound"}, 0, false,
        "Puts the model's mask on the noisy sound's spectrum and turns it back into sound",
        "The last step of a model that takes noise out of recordings. The model gives a mask: for each frame of the "
        "Spectrogram it read, how much of each frequency to keep. This node computes the same Spectrogram of the noisy "
        "Sound, multiplies it by the mask and turns the result back into sound of the same length; the losses compare "
        "that sound with the clean clip. N FFT, window and hop come from the Spectrogram the mask was made from, so "
        "they are set there. The layer before the mask has as many units as the Spectrogram has frequencies (N FFT / 2 + "
        "1), or twice as many for a Complex mask. A hop of a quarter of the window (N FFT 512, hop 128) brings sound "
        "back exactly. No weights; the gradient flows through it into the mask. In Train, Validation, Test, Run Test "
        "and Clean a Recording, on the run's device.",
        "Data Loader -> Audio Augmentation -> Spectrogram -> Normalize -> GRU -> Time Distributed (257 units) -> Sigmoid "
        "-> Apply Mask (Mask); Audio Augmentation -> Apply Mask (Sound)",
        {{"Mask", PinType::Tensor, true,
          "What the model gives for each frame of its Spectrogram [frames, N FFT / 2 + 1], or twice the values for a "
          "Complex mask"},
         {"Sound", PinType::Tensor, true, "The noisy sound the model heard: the Audio Augmentation's output"}},
        {{"Sound", PinType::Tensor, true, "The cleaned sound [samples, 1], as long as the noisy one"}},
        {mask_kind},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::VoiceActivity, NodeCategory::Audio, "Voice Activity", ICON_FA_WAVE_SQUARE,
        {"voice", "activity", "vad", "silence", "trim", "pause", "speech", "audio"}, 0, false,
        "Takes the silence out of the recordings",
        "Finds the frames of each recording in which something stands out from its own background, and leaves the rest "
        "out before a clip is cut from it: of recordings with long silent beginnings, Clip length then takes the "
        "sound and not the silence. It compares the power in 40 mel bands with the quietest tenth of the recording, so "
        "neither the recording's level nor a steady noise matters. It does not tell speech from other sounds: a door "
        "or music counts as sound, and a noise that swings by 8 dB or more does too. A sound that goes on through the "
        "whole recording is its background. A recording with nothing above its background is kept whole, and the "
        "Console says how many there were. Done once for every recording, Train, Validation and Test alike, on the "
        "training device, into the project's prepared audio set. Put it straight after the Data Loader, before an "
        "Audio Augmentation and the feature node. A Number list counted in the recordings refuses it: it "
        "counts the whole recordings.",
        "Data Loader -> Voice Activity -> Mel Spectrogram -> Normalize (Per bin) -> LSTM",
        {{"Waveform", PinType::Tensor, true, "The Data Loader's recordings."}},
        {{"Waveform", PinType::Tensor, true, "The recordings without their silence."}},
        VoiceActivityParameters(),
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::EvenLevel, NodeCategory::Audio, "Even Out the Level", ICON_FA_WAVE_SQUARE,
        {"level", "loudness", "volume", "gain", "normalize", "quiet", "rms", "peak", "recording", "audio"}, 0, false,
        "Brings every recording to one level",
        "Makes each recording louder or softer, by one gain of its own, until its level is the one set here: speakers "
        "recorded at different distances or with other microphones then reach the model alike. The gain is the smallest of "
        "three: what the level asks for, what keeps the loudest sample under the peak limit, and the most gain. So the "
        "sound keeps its shape and nothing is clipped; digital silence stays as it is. The level is measured over the "
        "whole recording, or, after a Voice Activity, over what that leaves of it: a recording that is half silence is "
        "then not raised for its silence. Done once for every recording, Train, Validation and Test alike, on the training "
        "device, into the project's prepared audio set, before a clip is cut from it. Put it straight after the Data "
        "Loader or the Voice Activity, before an Audio Augmentation and the feature node. A gain of the Audio Augmentation "
        "is then drawn around one level.",
        "Data Loader -> Voice Activity -> Even Out the Level -> Mel Spectrogram -> Normalize (Per bin) -> LSTM",
        {{"Waveform", PinType::Tensor, true, "The Data Loader's recordings, or a Voice Activity's."}},
        {{"Waveform", PinType::Tensor, true, "The recordings at one level."}},
        EvenLevelParameters(),
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::AudioAugmentation, NodeCategory::Audio, "Audio Augmentation", ICON_FA_WAND_MAGIC_SPARKLES,
        {"audio", "augmentation", "noise", "gain", "room", "echo", "reverb", "specaugment", "mask"}, 0, false,
        "Changes each clip of a training pass: a gain, a room's echo, a piece of recorded noise and Gaussian "
        "noise, each noise at a signal-to-noise ratio, and SpecAugment frequency and time masks, each with its own "
        "probability per clip (torchaudio's gain, fftconvolve, add_noise and mask_along_axis). Drawn from the run's "
        "seed, the epoch and the clip, so a resumed run draws the same; Validation, Test and Run Test read every clip "
        "unchanged, or with Applies to set to Train, Validation and Test they get one draw per clip that stays the same "
        "for every epoch and run. The fitted Normalize statistics are always of the unchanged clips. The steps before the masks run on each "
        "batch's waveforms before the feature node, so the prepared audio set keeps the recordings' waveforms and the features are computed every batch; masks alone run on the features and keep the "
        "prepared features. The noise and the room recordings come from Data Inputs of their own, wired straight to the "
        "Noise and Rooms pins with no Data Split and no Data Loader between: they are no rows of the run, their labels "
        "and clip length are not read, and they are taken to the run's sample rate. Gain is before noise: on dB "
        "features a gain of g dB moves every value of the clip by g, the top_db floor included (values clamped at the "
        "floor setting excepted), so a per-clip Normalize removes it and a "
        "per-bin one keeps it. Masks run after Normalize and set the masked values to 0: the mean when a per-clip or "
        "per-bin Normalize centres them. Put one after the feature node: without it, 0 is not silence for dB, log or "
        "MFCC features but a loud value (0 dB is a power of 1), and Compile warns. With no feature node the model "
        "reads the raw waveform: the steps on waveforms run on it, and masks (in bins and frames) are refused, "
        "so set both mask probabilities to 0. For a model that takes noise out, its output is the sound the model hears and "
        "Apply Mask cleans, and the wire into its Audio pin, the clip before the noise, goes to the losses' Targets too: "
        "both then have the same gain. Everything runs on the training device", "", "",
        {{"Audio", PinType::Tensor, true, "Waveform"},
         {kNoisePin, PinType::Dataset, false, "Noise recordings for the Recorded noise settings: a Data Input with a "
          "folder of them, wired straight to this pin. Nothing connected: no recorded noise"},
         {kRoomsPin, PinType::Dataset, false, "Room recordings (impulse responses) for the Room settings: a Data Input "
          "with a folder of them, wired straight to this pin. Nothing connected: no recorded rooms"}},
        {{"Augmented", PinType::Tensor, true, "Waveform: the clips of the parts in Applies to changed, the others as they are"}},
        AudioAugmentationParameters(),
        NodeImplementationStatus::Implemented});
}

// =============================================================================
// RL Nodes
// =============================================================================
namespace {

// What the off-policy learners' (SAC, TD3, DQN) shared settings differ in
struct OffPolicyParameterDefaults {
    const char* target_return;
    const char* seeds;         // what the seed draws besides the copies, the weights and the minibatches
    const char* random_steps;  // what the random steps first take
    const char* batch_size;
    const char* learning_rate;
    const char* learning_rate_description;
};

// Their Run and Replay buffer settings and the first updates, Total steps to Discount
std::vector<ParameterDefinition> OffPolicyRunParameters(const OffPolicyParameterDefaults& d) {
    return {{"total_timesteps", "int", "1000000",
             "Environment steps to train for, over all copies (total_timesteps)", {}, "1-1000000000", "Total steps",
             "Run", true},
            {"stop_at_return", "bool", "false", "Stop early once the last 100 episodes average the target", {}, "",
             "Stop at a mean return", "Run"},
            {"target_return", "float", d.target_return, "Mean return of the last 100 episodes that stops the run", {},
             "", "Target return", "Run"},
            {"seed", "int", "1",
             std::string("Seeds the copies, the network weights, ") + d.seeds + " and the minibatches (seed)", {},
             "0-2147483647", "Seed", "Run"},
            {"buffer_size", "int", "1000000", "Steps the replay buffer keeps on the training device (buffer_size)", {},
             "1-100000000", "Buffer size", "Replay buffer", true},
            {"learning_starts", "int", "100",
             std::string("Steps of ") + d.random_steps + " before learning starts (learning_starts)", {},
             "0-1000000000", "Random steps first", "Replay buffer", true},
            {"batch_size", "int", d.batch_size, "Steps in one minibatch drawn from the buffer (batch_size)", {},
             "1-1000000", "Batch size", "Updates", true},
            {"learning_rate", "float", d.learning_rate, d.learning_rate_description, {}, "", "Learning rate", "Updates",
             true},
            {"gamma", "float", "0.99", "Discount of future rewards (gamma)", {}, "0-1", "Discount", "Updates"}};
}

// How often they train: Train every (its default) and Gradient steps
std::vector<ParameterDefinition> OffPolicyTrainParameters(const char* train_freq) {
    return {{"train_freq", "int", train_freq, "Environment steps between updates (train_freq)", {}, "1-1000000",
             "Train every", "Updates"},
            {"gradient_steps", "int", "1", "Gradient steps each time it trains (gradient_steps)", {}, "1-1000000",
             "Gradient steps", "Updates"}};
}

// Their last setting: the observation statistics
ParameterDefinition NormalizeObservationsParameter() {
    return {"normalize_observations", "bool", "false",
            "Running mean and variance of the observations, as VecNormalize (norm_obs)", {}, "", "Observations",
            "Normalise"};
}

// What a run keeps of itself (TOFIX262 RL-3, rl/run_keeping.h): the same four
// settings on every learner. replay: the learner has a replay buffer, which
// its checkpoints hold too.
std::vector<ParameterDefinition> RunKeepingParameters(bool replay) {
    namespace keeping = rl_keeping;
    const auto up_to = [](int least, int most) { return std::to_string(least) + "-" + std::to_string(most); };
    return {{keeping::kSaveEveryMinutes, "int", std::to_string(keeping::kDefaultSaveEveryMinutes),
             "Minutes between two checkpoints of the run. One is written while the run trains, between two updates, "
             "without holding it up; a run that is cut off goes on from the last one. 0: only at Stop and at the "
             "run's end",
             {}, up_to(0, keeping::kMaxSaveEveryMinutes), "Save every (minutes)", "Checkpoints"},
            {keeping::kKeep, "int", std::to_string(keeping::kDefaultKeep),
             std::string("Checkpoints kept in the run's folder: the newest this many stay. Each holds the policy, "
                         "the optimizers, the statistics") +
                 (replay ? ", where the run is and the replay buffer" : " and where the run is") +
                 ". 0: none is written, and a run that is cut off cannot go on",
             {}, up_to(0, keeping::kMaxKeep), "Keep resume checkpoints", "Checkpoints"},
            {keeping::kCompare, "bool", keeping::kDefaultCompare ? "true" : "false",
             "When a run ends by itself and the policy of its highest mean return over 100 episodes is not its last "
             "one, both play the same starts without exploration and the better one is kept. A difference within "
             "chance keeps the last one, which has trained longer. Off, or a run that is stopped: the last policy is "
             "kept",
             {}, "", "Compare best and last", "Checkpoints"},
            {keeping::kCompareStarts, "int", std::to_string(keeping::kDefaultCompareStarts),
             "Starts each of the two policies plays in that comparison", {},
             up_to(keeping::kMinCompareStarts, keeping::kMaxCompareStarts), "Compared on (starts)", "Checkpoints"}};
}

// The parts, in order, as one list
std::vector<ParameterDefinition> Joined(std::initializer_list<std::vector<ParameterDefinition>> parts) {
    std::vector<ParameterDefinition> out;
    for (const auto& part : parts) out.insert(out.end(), part.begin(), part.end());
    return out;
}

}  // namespace

void NodeMetadataRegistry::InitializeLanguageTrainingNodes() {
    using Params = std::vector<ParameterDefinition>;
    using Ports = std::vector<PortDefinition>;
    const auto add = [this](NodeType type, const char* icon, std::string title, Ports inputs,
                            Ports outputs, Params params, std::string help) {
        NodeMetadata m;
        m.type = type;
        m.category = NodeCategory::LanguageTraining;
        m.name = std::move(title);
        m.icon = icon;
        m.keywords = {"language", "training", "rlhf", "llm", std::string(language_graph::Role(type))};
        m.inputs = std::move(inputs);
        m.outputs = std::move(outputs);
        m.parameters = std::move(params);
        m.brief_description = std::move(help);
        m.properties_editor = NodePropertiesEditor::Custom;
        RegisterNode(std::move(m));
    };
    using T = PinType;
    Params decoder = {{"graph", "file"}, {"checkpoint", "directory"}};
    add(NodeType::LanguagePrompts, ICON_FA_COMMENT, "Prompts", {}, {{"Prompts", T::Dataset}},
        {{"prompts", "file"}, {"seed", "int", "286"}},
        "JSONL prompts with unique IDs and a shared template.");
    add(NodeType::LanguagePolicy, ICON_FA_BULLSEYE, "Language policy", {}, {{"Policy", T::Tensor}}, decoder,
        "Train a private copy of this causal decoder.");
    decoder.emplace_back("package", "file");
    add(NodeType::LanguageReference, ICON_FA_SNOWFLAKE, "Frozen reference", {}, {{"Reference", T::Tensor}},
        decoder, "Choose a graph and checkpoint or a frozen package.");
    add(NodeType::LanguageScorer, ICON_FA_STAR, "Reward model", {{"Reference", T::Tensor}},
        {{"Scorer", T::Parameters}}, {{"scorer", "file"}},
        "Use the scorer fitted on this frozen decoder.");
    add(NodeType::LanguageRollouts, ICON_FA_ROTATE, "Rollouts",
        {{"Prompts", T::Dataset},
         {"Policy", T::Tensor},
         {"Reference", T::Tensor},
         {"Scorer", T::Parameters}},
        {{"Batch", T::Dataset}},
        {{"answers", "int", "4"}, {"tokens", "int", "2"}},
        "Collect fresh answers once per cycle. Reserve space for the scorer.");
    add(NodeType::LanguageAdam, ICON_FA_GEARS, "Policy Adam", {}, {{"Adam", T::Optimizer}},
        {{"rate", "float", "0.0001"}},
        "Apply accumulated gradients once per pass.");
    Params common = {{"cycles", "int", "3"},
                     {"passes", "int", "4"},
                     {"microbatch", "int", "4"},
                     {"clip", "float", "0.2"},
                     {"kl", "float", "0.04"}};
    auto pp = common;
    pp.insert(pp.end(), {{"discount", "float", "1"},
                         {"lambda", "float", "0.95"},
                         {"value_clip", "float", "0.02"},
                         {"value_weight", "float", "0.5"},
                         {"normalize", "bool", "true"},
                         {"bootstrap", "bool", "false"},
                         {"context_terminal", "bool", "false"}});
    Ports ins = {{"Batch", T::Dataset}, {"Adam", T::Optimizer}},
          outs = {{"Candidate", T::Parameters}};
    add(NodeType::LanguagePPO, ICON_FA_ARROWS_ROTATE, "Language PPO", ins, outs, pp,
        "Clipped policy and value losses with a persistent value head.");
    common.emplace_back("per_token", "bool", "false");
    add(NodeType::LanguageGRPO, ICON_FA_LAYER_GROUP, "Language GRPO", ins, outs, common,
        "Compare at least two answers per prompt. Normalize before "
        "microbatching.");
    add(NodeType::LanguagePairs, ICON_FA_SCALE_BALANCED, "Human preferences", {}, {{"Pairs", T::Dataset}},
        {{"pairs", "file"}, {"seed", "int", "286"}},
        "Reviewed preference JSONL. Ties and abstentions do not count as "
        "wins.");
    add(NodeType::LanguageFitReward, ICON_FA_CHART_LINE, "Fit reward model",
        {{"Pairs", T::Dataset}, {"Reference", T::Tensor}}, outs,
        {{"epochs", "int", "20"}, {"rate", "float", "0.05"}},
        "Fit a scalar ranking head on frozen features.");
    add(NodeType::LanguageOutput, ICON_FA_FILE_EXPORT, "Training output", outs, {}, {{"folder", "directory"}},
        "Choose a private parent folder. Each run creates its own subfolder.");
}

void NodeMetadataRegistry::InitializeRLNodes() {
    // TOFIX195 S4.3: a PPO graph is Environment -> ordinary layers -> Policy
    // Head / Value Head -> PPO, trained by the Engine (core/rl/ppo_trainer).
    RegisterNode(WithPropertiesEditor({NodeType::RLEnvironment, NodeCategory::RL, "Environment", ICON_FA_CUBE,
        {"environment", "gym", "gymnasium", "rl", "reinforcement", "mujoco", "cartpole"}, 0, false,
        "N copies of an environment to train in",
        "Picks an environment from the ones the Engine and the loaded plugins offer (CartPole-v1 is built in; "
        "the Simulation (MuJoCo) plugin adds InvertedPendulum-v5 and HalfCheetah-v5) and steps several copies "
        "side by side. Its observation feeds the policy and value (or Q) layers; its Environment pin goes to the "
        "learner, PPO, SAC, TD3 or DQN. "
        "The environment's own settings come from its plugin. An environment that takes its task from the graph "
        "(a plugin offers it) is put together from task nodes: wire Observations, Rewards, Ends, Start and Actions "
        "nodes into the five task pins and pick the model they are about; Properties says whether the task fits "
        "the model, and training does not start until it does. Any other environment ignores the task pins.",
        "Environment -> Dense -> Tanh -> Dense -> Tanh -> Policy Head -> PPO",
        {{"Observations", PinType::Task, false,
          "From an Observations node: what the policy observes. Only an environment that takes its task from the "
          "graph reads it."},
         {"Rewards", PinType::Task, false, "From a Rewards node: the terms a step's reward is the sum of."},
         {"Ends", PinType::Task, false, "From an Ends node: what ends an episode."},
         {"Start", PinType::Task, false, "From a Start node: how an episode starts. Optional."},
         {"Actions", PinType::Task, false,
          "From an Actions node: how the policy's actions reach the motors. Optional: without it they go as they are."}},
        {{"Observation", PinType::Tensor, true,
          "What each copy observes, [copies, observation size]: connect it to the first policy and value layers."},
         {"Environment", PinType::Environment, true,
          "The copies themselves: connect it to the Environment of PPO, SAC, TD3 or DQN."}},
        {{"environment", "string", "cyxwiz.builtin:CartPole-v1",
          "The environment, as <provider>:<id> (the built-in ones are cyxwiz.builtin)", {}, "",
          "Environment", "Environment", true},
         {"copies", "int", "8", "Copies stepped side by side; one rollout is copies x steps per copy", {},
          "1-1024", "Copies", "Environment", true},
         // A task from the graph (the task nodes hold its terms; these are the rest of it)
         {"task_model", "string", "",
          "The model the graph's task is about, as its plugin names it. Picked in Properties from the plugin's models",
          {}, "", "Model", "Task"},
         {"task_fields", "multiline", "",
          "The task's own numbers (how many model steps one step takes, the episode limit), as JSON. Set in Properties",
          {}, "", "Task numbers", "Task"},
         {"task_settings", "multiline", "",
          "The task's settings, as a JSON list: named numbers its terms can use instead of typed ones. Set in Properties",
          {}, "", "Task settings", "Task"},
         {"task_about", "multiline", "",
          "What a task opened from a task file says about itself (its name, its description), as JSON. Kept so that "
          "saving it as a task file gives the same task",
          {}, "", "About the task", "Task"}},
        NodeImplementationStatus::Implemented}, NodePropertiesEditor::Custom));

    // The task nodes: each a list of terms for one of the Environment node's task
    // pins. What a term is comes from the plugin behind the environment
    // (ITaskProvider); the node keeps them as JSON text.
    struct TaskNode {
        NodeType type;
        const char* name;
        const char* icon;
        std::vector<std::string> keywords;
        const char* brief;
        const char* help;
        const char* pin;
        bool python = false;  // takes terms written in Python too
    };
    const TaskNode task_nodes[] = {
        {NodeType::TaskObservations, "Observations", ICON_FA_EYE, {"observations", "observe", "sensors", "task", "rl"},
         "What the policy observes, term by term",
         "A list of observation terms (joint positions, a body's velocity, sensor readings ...). The policy's input is "
         "their values, one after the other, in the order of the list. Add and change terms in Properties; each row "
         "ends with how many numbers the term gives on the picked model.",
         "The terms the policy observes: connect it to the Environment's Observations.", true},
        {NodeType::TaskRewards, "Rewards", ICON_FA_TROPHY, {"rewards", "reward", "cost", "task", "rl"},
         "What a step's reward is the sum of",
         "A list of reward terms. A step's reward is the sum of the terms, each times its weight; a cost is a term "
         "with a negative weight. A weight is a typed number or one of the task's settings times a factor. The RL "
         "Training Dashboard shows how much of the return each term gave.",
         "The reward terms: connect it to the Environment's Rewards.", true},
        {NodeType::TaskEnds, "Ends", ICON_FA_STOP, {"ends", "termination", "done", "fall", "task", "rl"},
         "What ends an episode",
         "A list of ending terms (the body tilted too far, a joint out of range ...). The first one that is true ends "
         "the episode as failed; the episode limit ends it as cut. The RL Training Dashboard shows how episodes ended.",
         "The ending terms: connect it to the Environment's Ends.", true},
        {NodeType::TaskStart, "Start", ICON_FA_ROTATE_LEFT, {"start", "reset", "initial", "noise", "task", "rl"},
         "How an episode starts",
         "A list of start terms, applied in order when an episode begins: a keyframe of the model, noise on the "
         "joints, a target drawn at random. Without one, an episode starts from the model's own rest state.",
         "The start terms: connect it to the Environment's Start."},
        {NodeType::TaskActions, "Actions", ICON_FA_GEARS, {"actions", "motors", "actuators", "control", "task", "rl"},
         "How the policy's actions reach the motors",
         "A list of action terms: how a policy output in [-1, 1] becomes a motor command (for example an offset "
         "from a keyframe, times a scale). Without one, the policy's actions go to the motors as they are.",
         "The action terms: connect it to the Environment's Actions."},
    };
    for (const TaskNode& task : task_nodes) {
        RegisterNode(WithPropertiesEditor({task.type, NodeCategory::RL, task.name, task.icon, task.keywords, 0, false,
            task.brief,
            std::string(task.help) + " The kinds of term and their settings come from the plugin behind the "
            "Environment node this feeds" +
            (task.python ? ", and from the Python bundles in the project (More > Make a Python node writes one)" : "") +
            "; the node works with an environment that takes its task from the graph.",
            "Observations, Rewards, Ends, Start, Actions -> Environment -> Dense -> Policy Head -> PPO",
            {},
            {{"Terms", PinType::Task, true, task.pin}},
            {{"terms", "multiline", "",
              "The terms, as a JSON list. Add, order and change them in Properties rather than here", {}, "",
              "Terms", "Task"}},
            NodeImplementationStatus::Implemented}, NodePropertiesEditor::Custom));
    }

    RegisterNode({NodeType::PolicyHead, NodeCategory::RL, "Policy Head", ICON_FA_BULLSEYE,
        {"policy", "actor", "head", "rl", "ppo"}, 0, false,
        "Ends the policy layers: the output layer and the action distribution",
        "Adds the output layer sized from the environment: one logit per choice (categorical) for discrete "
        "actions, one mean per action (Gaussian, with one learned log standard deviation per action) for "
        "continuous ones. Its weights start orthogonal with gain 0.01, as Stable-Baselines3 does. Under SAC it "
        "is a Gaussian squashed by tanh: a mean and a log standard deviation per action, both from the state; "
        "under TD3 a deterministic action, tanh of one output per action (Log std at start is PPO's only). Do "
        "not put a Softmax before it.",
        "Environment -> Dense -> Tanh -> Dense -> Tanh -> Policy Head -> PPO",
        {{"Features", PinType::Tensor, true, "The last policy layer's output (reached from the Environment's Observation)."}},
        {{"Policy", PinType::Tensor, true, "The policy: connect it to the Policy of PPO, SAC or TD3."}},
        {{"log_std_init", "float", "0.0",
          "Starting log standard deviation of every action (continuous actions only)", {}, "",
          "Log std at start", "Gaussian"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ValueHead, NodeCategory::RL, "Value Head", ICON_FA_GAUGE,
        {"value", "critic", "head", "rl", "ppo"}, 0, false,
        "Ends the value layers: one output, the expected return",
        "Adds a one-output layer (orthogonal, gain 1) that estimates the return from a state. The value "
        "layers are separate from the policy layers, as in Stable-Baselines3's MlpPolicy.",
        "Environment -> Dense -> Tanh -> Dense -> Tanh -> Value Head -> PPO",
        {{"Features", PinType::Tensor, true, "The last value layer's output (reached from the Environment's Observation)."}},
        {{"Value", PinType::Tensor, true, "The value estimate: connect it to PPO's Value."}},
        {},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::PPO, NodeCategory::RL, "PPO", ICON_FA_ARROWS_ROTATE,
        {"ppo", "proximal", "policy", "optimization", "reinforcement", "rl", "training"}, 0, false,
        "Proximal Policy Optimization: trains the policy and value layers on the environment",
        "Stable-Baselines3's PPO: collects steps per copy from every copy, estimates advantages with GAE, then "
        "updates both networks for several epochs of minibatches with the clipped objective (Adam, eps 1e-5). "
        "Optionally normalises observations and rewards as VecNormalize does. The defaults are SB3's; "
        "Tuned for loads RL Zoo's values for the environment. "
        "Under the Strict + path policy a run on an NVIDIA GPU (CUDA) is refused before it starts when its networks, its Adam step or one of PPO's steps (sampling, loss, advantages) would not run on the NVIDIA provider. Networks that are not a chain of Dense layers and activations, and networks whose calls are larger than the fused kernels are faster for (a size Verify measures on your GPU), run on ArrayFire by design and are not refused.",
        "Environment -> ... -> Policy Head / Value Head -> PPO",
        {{"Policy", PinType::Tensor, true, "From the Policy Head."},
         {"Environment", PinType::Environment, true, "From the Environment's Environment pin."},
         {"Value", PinType::Tensor, true, "From the Value Head."}},
        {{"Trained policy", PinType::Parameters, true, "The trained policy and value networks."}},
        Joined({{{"total_timesteps", "int", "100000", "Environment steps to train for, over all copies (total_timesteps)", {},
          "1-1000000000", "Total steps", "Run", true},
         {"stop_at_return", "bool", "false", "Stop early once the last 100 episodes average the target", {}, "",
          "Stop at a mean return", "Run"},
         {"target_return", "float", "475", "Mean return of the last 100 episodes that stops the run", {}, "",
          "Target return", "Run"},
         {"seed", "int", "1", "Seeds the copies, the network weights, the actions and the minibatches (seed)", {},
          "0-2147483647", "Seed", "Run"},
         {"n_steps", "int", "2048", "Steps from every copy in one rollout (n_steps)", {}, "1-1000000",
          "Steps per copy", "Rollout", true},
         {"gamma", "float", "0.99", "Discount of future rewards (gamma)", {}, "0-1", "Discount", "Rollout"},
         {"gae_lambda", "float", "0.95", "GAE lambda: bias against variance of the advantages (gae_lambda)", {}, "0-1",
          "GAE lambda", "Rollout"},
         {"n_epochs", "int", "10", "Passes over each rollout (n_epochs)", {}, "1-1000", "Epochs", "Update", true},
         {"batch_size", "int", "64", "Steps in one minibatch (batch_size)", {}, "1-1000000", "Minibatch size",
          "Update", true},
         {"learning_rate", "float", "0.0003", "Adam's learning rate, eps 1e-5 (learning_rate)", {}, "",
          "Learning rate", "Update", true},
         {"clip_range", "float", "0.2", "How far one update may move the policy (clip_range)", {}, "",
          "Clip range", "Update"},
         {"clip_range_vf", "float", "0", "Clip of the value change; 0 is off (clip_range_vf)", {}, "",
          "Value clip", "Update"},
         {"ent_coef", "float", "0", "Weight of the entropy bonus (ent_coef)", {}, "", "Entropy weight", "Update"},
         {"vf_coef", "float", "0.5", "Weight of the value loss (vf_coef)", {}, "", "Value weight", "Update"},
         {"max_grad_norm", "float", "0.5", "Clip of the gradient norm over both networks; 0 is off (max_grad_norm)",
          {}, "", "Max gradient norm", "Update"},
         {"normalize_advantage", "bool", "true", "Normalise the advantages of each minibatch (normalize_advantage)",
          {}, "", "Normalise advantages", "Update"},
         {"normalize_observations", "bool", "false",
          "Running mean and variance of the observations, as VecNormalize (norm_obs)", {}, "", "Observations",
          "Normalise"},
         {"normalize_rewards", "bool", "false",
          "Rewards scaled by the running deviation of the return, as VecNormalize (norm_reward)", {}, "", "Rewards",
          "Normalise"}},
                RunKeepingParameters(false)}),
        NodeImplementationStatus::Implemented});

    // TOFIX216: a SAC graph is Environment -> ordinary layers -> Policy Head /
    // Q Head -> SAC, trained by the Engine's SAC (core/rl/sac_trainer).
    RegisterNode({NodeType::QHead, NodeCategory::RL, "Q Head", ICON_FA_SCALE_BALANCED,
        {"q", "critic", "head", "rl", "sac", "td3", "dqn", "twin"}, 0, false,
        "Ends the Q layers: the value of an action in a state",
        "Adds the output layer that estimates the return of taking an action in a state. Under SAC or TD3 it has "
        "one output: the action joins the first Q layer's input (observation and action side by side), and the "
        "learner builds two Q networks of this shape plus a slowly following target copy of each, as "
        "Stable-Baselines3 does. Under DQN it has one output per choice of action, from the observation alone, "
        "and DQN keeps a target copy of it.",
        "Environment -> Dense -> ReLU -> Dense -> ReLU -> Q Head -> SAC, TD3 or DQN",
        {{"Features", PinType::Tensor, true, "The last Q layer's output (reached from the Environment's Observation)."}},
        {{"Q", PinType::Tensor, true, "The Q estimate: connect it to the Q of SAC, TD3 or DQN."}},
        {},
        NodeImplementationStatus::Implemented});

    ParameterDefinition ent_coef_mode{"ent_coef_mode", "enum", "learned",
        "Learned: the entropy weight is tuned toward the target entropy (ent_coef=\"auto\"); Fixed: it stays at "
        "Weight", {"learned", "fixed"}, "", "Entropy weight", "Exploration (entropy)"};
    ent_coef_mode.enum_labels = {"Learned", "Fixed"};
    ParameterDefinition target_entropy_mode{"target_entropy_mode", "enum", "auto",
        "Minus the actions (target_entropy=\"auto\"), or a number you type", {"auto", "typed"}, "",
        "Target entropy", "Exploration (entropy)"};
    target_entropy_mode.enum_labels = {"Minus the actions", "Typed"};
    RegisterNode({NodeType::SAC, NodeCategory::RL, "SAC", ICON_FA_ARROWS_ROTATE,
        {"sac", "soft", "actor", "critic", "off-policy", "replay", "reinforcement", "rl", "training"}, 0, false,
        "Soft Actor-Critic: trains the policy and twin Q networks from a replay buffer",
        "Stable-Baselines3's SAC for continuous actions: keeps the last steps in a replay buffer on the training "
        "device, and after the random steps first updates the twin Q networks, the policy (a tanh-squashed "
        "Gaussian) and the entropy weight from minibatches drawn from it, with Polyak-averaged target Q networks. "
        "The defaults are SB3's; Tuned for loads RL Zoo's values for the environment. "
        "Under the Strict + path policy a run on an NVIDIA GPU (CUDA) is refused before it starts when its networks or its Adam step would not run on the NVIDIA provider. Networks that are not a chain of Dense layers and activations, and networks whose calls are larger than the fused kernels are faster for (a size Verify measures on your GPU), run on ArrayFire by design and are not refused.",
        "Environment -> ... -> Policy Head / Q Head -> SAC",
        {{"Policy", PinType::Tensor, true, "From the Policy Head."},
         {"Environment", PinType::Environment, true, "From the Environment's Environment pin."},
         {"Q", PinType::Tensor, true, "From the Q Head."}},
        {{"Trained policy", PinType::Parameters, true, "The trained policy and Q networks."}},
        Joined({OffPolicyRunParameters({"4000", "the actions", "uniform random actions", "256", "0.0003",
                                        "Adam's learning rate for the policy, the Q networks and the entropy weight "
                                        "(learning_rate)"}),
                {{"tau", "float", "0.005", "How far the target Q networks move toward the Q networks each time (tau)",
                  {}, "0-1", "Target update", "Updates"}},
                OffPolicyTrainParameters("1"),
                {{"target_update_interval", "int", "1",
                  "Gradient steps between target updates (target_update_interval)", {}, "1-1000000", "Target every",
                  "Updates"},
                 ent_coef_mode,
                 {"ent_coef", "float", "1.0",
                  "The entropy weight's start when learned, else its fixed value (ent_coef)", {}, "", "Weight",
                  "Exploration (entropy)"},
                 target_entropy_mode,
                 {"target_entropy", "float", "-1",
                  "The entropy the learned weight aims for, when typed (target_entropy)", {}, "", "Target",
                  "Exploration (entropy)"},
                 NormalizeObservationsParameter()},
                RunKeepingParameters(true)}),
        NodeImplementationStatus::Implemented});

    // TOFIX216 TD3: the same graph shape as SAC's, a deterministic actor,
    // trained by the Engine's TD3 (core/rl/td3_trainer).
    ParameterDefinition action_noise{"action_noise", "enum", "normal",
        "Gaussian: noise of Noise std added to the policy's actions after the random steps (NormalActionNoise, as "
        "RL Zoo trains TD3); None: the policy's own actions (Stable-Baselines3's default)",
        {"normal", "none"}, "", "Action noise", "Exploration (noise)"};
    action_noise.enum_labels = {"Gaussian", "None"};
    RegisterNode({NodeType::TD3, NodeCategory::RL, "TD3", ICON_FA_ARROWS_ROTATE,
        {"td3", "twin", "delayed", "ddpg", "actor", "critic", "off-policy", "replay", "reinforcement", "rl",
         "training"}, 0, false,
        "Twin Delayed DDPG: trains a deterministic policy and twin Q networks from a replay buffer",
        "Stable-Baselines3's TD3 for continuous actions: keeps the last steps in a replay buffer on the training "
        "device, and after the random steps updates the twin Q networks every step and the policy (a tanh "
        "action) every Policy every steps from minibatches drawn from it, with Polyak-averaged target networks "
        "and smoothed target actions. It explores with Gaussian noise on its actions. The defaults are SB3's "
        "except the noise (RL Zoo's 0.1); Tuned for loads RL Zoo's values for the environment. "
        "Under the Strict + path policy a run on an NVIDIA GPU (CUDA) is refused before it starts when its networks or its Adam step would not run on the NVIDIA provider. Networks that are not a chain of Dense layers and activations, and networks whose calls are larger than the fused kernels are faster for (a size Verify measures on your GPU), run on ArrayFire by design and are not refused.",
        "Environment -> ... -> Policy Head / Q Head -> TD3",
        {{"Policy", PinType::Tensor, true, "From the Policy Head."},
         {"Environment", PinType::Environment, true, "From the Environment's Environment pin."},
         {"Q", PinType::Tensor, true, "From the Q Head."}},
        {{"Trained policy", PinType::Parameters, true, "The trained policy and Q networks."}},
        Joined({OffPolicyRunParameters({"4000", "the noise", "uniform random actions", "256", "0.001",
                                        "Adam's learning rate for the policy and the Q networks (learning_rate)"}),
                {{"tau", "float", "0.005",
                  "How far the target policy and Q networks move toward theirs at each policy update (tau)", {}, "0-1",
                  "Target update", "Updates"}},
                OffPolicyTrainParameters("1"),
                {{"policy_delay", "int", "2",
                  "Q network updates for each policy update; the targets move with the policy (policy_delay)", {},
                  "1-1000000", "Policy every", "Updates"},
                 {"actor_warmup_updates", "int", "0",
                  "Increase the actor learning rate linearly over this many policy updates while the critics learn. "
                  "Use 0 for a constant rate. Count actor updates after exploration, not environment steps.", {},
                  "0-1000000000", "Actor warm-up", "Updates"},
                 action_noise,
                 {"action_noise_std", "float", "0.1",
                  "The noise's standard deviation, on the actions scaled to [-1, 1] (NormalActionNoise sigma)", {}, "",
                  "Noise std", "Exploration (noise)"},
                 {"target_policy_noise", "float", "0.2",
                  "Noise on the target policy's actions when the Q targets are computed (target_policy_noise)", {},
                  "", "Noise", "Target smoothing"},
                 {"target_noise_clip", "float", "0.5", "That noise clipped to plus or minus this (target_noise_clip)",
                  {}, "", "Clipped at", "Target smoothing"},
                 NormalizeObservationsParameter()},
                RunKeepingParameters(true)}),
        NodeImplementationStatus::Implemented});

    // TOFIX216 DQN: a Q Head and the Environment, no Policy Head (the policy is
    // the greedy choice), trained by the Engine's DQN (core/rl/dqn_trainer).
    RegisterNode({NodeType::DQN, NodeCategory::RL, "DQN", ICON_FA_ARROWS_ROTATE,
        {"dqn", "deep q-network", "q-learning", "epsilon", "greedy", "off-policy", "replay", "reinforcement", "rl",
         "training"}, 0, false,
        "Deep Q-Network: trains a Q network over a choice of actions from a replay buffer",
        "Stable-Baselines3's DQN for environments with a choice of actions: keeps the last steps in a replay buffer "
        "on the training device and, after the random steps, updates the Q network every Train every steps from "
        "minibatches drawn from it toward the best target Q of the next state (Huber loss, the gradients' norm "
        "clipped), moving a target network to it every Target every steps. The policy picks the choice with the "
        "highest Q value; while training it picks at random a share of the time (epsilon), falling from Start to "
        "End over the first part of the run. The defaults are SB3's; Tuned for loads RL Zoo's values for the "
        "environment. "
        "Under the Strict + path policy a run on an NVIDIA GPU (CUDA) is refused before it starts when its networks or its Adam step would not run on the NVIDIA provider. Networks that are not a chain of Dense layers and activations, and networks whose calls are larger than the fused kernels are faster for (a size Verify measures on your GPU), run on ArrayFire by design and are not refused.",
        "Environment -> ... -> Q Head -> DQN",
        {{"Q", PinType::Tensor, true, "From the Q Head."},
         {"Environment", PinType::Environment, true, "From the Environment's Environment pin."}},
        {{"Trained policy", PinType::Parameters, true, "The trained Q network."}},
        Joined({OffPolicyRunParameters({"475", "the exploration", "random choices", "32", "0.0001",
                                        "Adam's learning rate for the Q network (learning_rate)"}),
                OffPolicyTrainParameters("4"),
                {{"target_update_interval", "int", "10000",
                  "Environment steps between updates of the target network (target_update_interval)", {},
                  "1-1000000000", "Target every", "Updates"},
                 {"tau", "float", "1.0",
                  "How far the target network moves toward the Q network at each target update: 1 copies it (tau)",
                  {}, "0-1", "Target update", "Updates"},
                 {"max_grad_norm", "float", "10",
                  "The gradients' overall norm is clipped to this before each step (max_grad_norm)", {}, "",
                  "Max gradient norm", "Updates"},
                 {"exploration_initial_eps", "float", "1.0",
                  "Share of random choices at the start (exploration_initial_eps)", {}, "0-1", "Start",
                  "Exploration (epsilon)"},
                 {"exploration_final_eps", "float", "0.05",
                  "Share of random choices once it has fallen (exploration_final_eps)", {}, "0-1", "End",
                  "Exploration (epsilon)"},
                 {"exploration_fraction", "float", "0.1",
                  "Share of the run over which the random choices fall from Start to End (exploration_fraction)", {},
                  "0-1", "Over", "Exploration (epsilon)"},
                 NormalizeObservationsParameter()},
                RunKeepingParameters(true)}),
        NodeImplementationStatus::Implemented});
}

// =============================================================================
// Export Nodes
// =============================================================================
void NodeMetadataRegistry::InitializeExportNodes() {
    RegisterNode({NodeType::ExportCSV, NodeCategory::DataSources, "Export CSV", ICON_FA_FILE_EXPORT,
        {"export", "csv", "save"}, 0, false, "Export Arrow table to CSV file", "", "",
        {{"Table", PinType::Dataset, true, "Table"}}, {},
        {{"file_path", "file", "", "Output file", {}, "*.csv"},
         {"path_base", "enum", "project", "Where a relative output path is resolved: project (the project folder, like Data Input paths) or exports (the project exports folder; graphs saved before 2026-09-24 load with this). An empty path always writes to the exports folder.", {"project", "exports"}, "", "Relative To", "Output", false, true}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ExportParquet, NodeCategory::DataSources, "Export Parquet", ICON_FA_FILE_EXPORT,
        {"export", "parquet"}, 0, false, "Export Arrow table to Parquet file", "", "",
        {{"Table", PinType::Dataset, true, "Table"}}, {},
        {{"file_path", "file", "", "Output file", {}, "*.parquet"},
         {"path_base", "enum", "project", "Where a relative output path is resolved: project (the project folder, like Data Input paths) or exports (the project exports folder; graphs saved before 2026-09-24 load with this). An empty path always writes to the exports folder.", {"project", "exports"}, "", "Relative To", "Output", false, true}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ExportJSON, NodeCategory::DataSources, "Export JSON", ICON_FA_FILE_EXPORT,
        {"export", "json"}, 0, false, "Export Arrow table to JSON file", "", "",
        {{"Table", PinType::Dataset, true, "Table"}}, {},
        {{"file_path", "file", "", "Output file", {}, "*.json"},
         {"path_base", "enum", "project", "Where a relative output path is resolved: project (the project folder, like Data Input paths) or exports (the project exports folder; graphs saved before 2026-09-24 load with this). An empty path always writes to the exports folder.", {"project", "exports"}, "", "Relative To", "Output", false, true}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ExportSQL, NodeCategory::DataSources, "Export SQL (planned)", ICON_FA_DATABASE,
        {"export", "sql", "database"}, 0, false, "SQL database export is not implemented in PipelineExecutor", "", "",
        {{"Table", PinType::Dataset, true, "Table"}}, {},
        {{"connection", "string", "", "Connection string", {}, ""}},
        NodeImplementationStatus::Template, "Blocked"});

    RegisterNode({NodeType::ExportExcel, NodeCategory::DataSources, "Export Excel (planned)", ICON_FA_FILE_EXCEL,
        {"export", "excel", "xlsx", "spreadsheet"}, 0, false, "Excel export is not implemented in PipelineExecutor", "", "",
        {{"Table", PinType::Dataset, true, "Table"}}, {},
        {{"file_path", "file", "", "Output file", {}, "*.xlsx"},
         {"sheet_name", "string", "Sheet1", "Sheet name", {}, ""}},
        NodeImplementationStatus::Template, "Blocked"});
}

// =============================================================================
// KNIME-Style Table Manipulation Nodes
// =============================================================================
void NodeMetadataRegistry::InitializeKNIMENodes() {
    RegisterNode({NodeType::RowToColumnNames, NodeCategory::DataTransform, "Row to Column Names", ICON_FA_TH,
        {"header", "column names", "promote row"}, 0, false,
        "Promote a row to column headers", "", "",
        {{"Table", PinType::Dataset, true, "Table"}},
        {{"Table", PinType::Dataset, true, "Table with new headers"}},
        {{"row_index", "int", "0", "Row index to use as headers", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TableSplitter, NodeCategory::DataTransform, "Table Splitter", ICON_FA_SCISSORS,
        {"split", "divide", "partition"}, 0, false,
        "Split table at specified row", "", "",
        {{"Table", PinType::Dataset, true, "Table"}},
        {{"Top", PinType::Dataset, true, "Rows above split"},
         {"Bottom", PinType::Dataset, true, "Rows below split"}},
        {{"split_row", "int", "0", "Row index to split at", {}, ""}},
        NodeImplementationStatus::Template, "Blocked"});

    RegisterNode({NodeType::CellExtractor, NodeCategory::DataTransform, "Cell Extractor", ICON_FA_CROSSHAIRS,
        {"cell", "extract", "value"}, 0, false,
        "Extract value from specific cell", "", "",
        {{"Table", PinType::Dataset, true, "Table"}},
        {{"Value", PinType::Tensor, true, "Extracted value"},
         {"Table", PinType::Dataset, true, "Table passthrough"}},
        {{"row", "int", "0", "Row index", {}, ""},
         {"column", "string", "", "Column name", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::CellUpdater, NodeCategory::DataTransform, "Cell Updater", ICON_FA_PEN,
        {"cell", "update", "modify"}, 0, false,
        "Update value in specific cell", "", "",
        {{"Table", PinType::Dataset, true, "Table"},
         {"Value", PinType::Tensor, false, "New value (optional)"}},
        {{"Table", PinType::Dataset, true, "Updated table"}},
        {{"row", "int", "0", "Row index", {}, ""},
         {"column", "string", "", "Column name", {}, ""},
         {"value", "string", "", "New value (if not using input)", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::TableCropper, NodeCategory::DataTransform, "Table Cropper", ICON_FA_COMPRESS,
        {"crop", "slice", "subset"}, 0, false,
        "Crop table to specified dimensions", "", "",
        {{"Table", PinType::Dataset, true, "Table"}},
        {{"Table", PinType::Dataset, true, "Cropped table"}},
        {{"start_row", "int", "0", "Start row (inclusive)", {}, ""},
         {"end_row", "int", "-1", "End row (-1 for last)", {}, ""},
         {"columns", "string", "", "Columns to keep (comma-separated, empty=all)", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ColumnAppender, NodeCategory::DataTransform, "Column Appender", ICON_FA_TABLE_COLUMNS,
        {"append", "columns", "horizontal"}, 0, false,
        "Append columns from multiple tables", "", "",
        {{"Left", PinType::Dataset, true, "Left table"},
         {"Right", PinType::Dataset, true, "Right table"}},
        {{"Table", PinType::Dataset, true, "Combined table"}},
        {{"suffix", "string", "_right", "Suffix for duplicate columns", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::RowAppender, NodeCategory::DataTransform, "Row Appender", ICON_FA_LAYER_GROUP,
        {"append", "rows", "vertical", "union"}, 0, false,
        "Append rows from multiple tables (UNION)", "", "",
        {{"Top", PinType::Dataset, true, "Top table"},
         {"Bottom", PinType::Dataset, true, "Bottom table"}},
        {{"Table", PinType::Dataset, true, "Combined table"}},
        {{"match_columns", "bool", "true", "Match columns by name", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Unpivot, NodeCategory::DataTransform, "Unpivot", ICON_FA_ROTATE,
        {"unpivot", "melt", "wide to long"}, 0, false,
        "Unpivot wide to long format", "", "",
        {{"Table", PinType::Dataset, true, "Wide table"}},
        {{"Table", PinType::Dataset, true, "Long table"}},
        {{"id_columns", "string", "", "ID columns (comma-separated)", {}, ""},
         {"value_name", "string", "value", "Name for value column", {}, ""},
         {"variable_name", "string", "variable", "Name for variable column", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::StringManipulation, NodeCategory::DataTransform, "String Manipulation", ICON_FA_FONT,
        {"string", "text", "replace", "trim"}, 0, false,
        "String operations on columns", "", "",
        {{"Table", PinType::Dataset, true, "Table"}},
        {{"Table", PinType::Dataset, true, "Table with modified strings"}},
        {{"column", "string", "", "Column to manipulate", {}, ""},
         {"operation", "enum", "trim", "Operation", {"trim", "upper", "lower", "replace", "substring"}, ""},
         {"param1", "string", "", "Parameter 1 (find/start)", {}, ""},
         {"param2", "string", "", "Parameter 2 (replace/length)", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::MathFormula, NodeCategory::DataTransform, "Math Formula", ICON_FA_CALCULATOR,
        {"math", "formula", "calculate"}, 0, false,
        "Apply math formula to create/modify columns", "", "",
        {{"Table", PinType::Dataset, true, "Table"}},
        {{"Table", PinType::Dataset, true, "Table with new column"}},
        {{"output_column", "string", "result", "Output column name", {}, ""},
         {"formula", "string", "", "Formula (e.g., col1 + col2 * 2)", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::RuleEngine, NodeCategory::DataTransform, "Rule Engine", ICON_FA_SCALE_BALANCED,
        {"rule", "if", "condition", "case"}, 0, false,
        "Apply if-then-else rules to create/modify columns", "", "",
        {{"Table", PinType::Dataset, true, "Table"}},
        {{"Table", PinType::Dataset, true, "Table with rule result"}},
        {{"output_column", "string", "result", "Output column name", {}, ""},
         {"rules", "string", "", "Rules (one per line: condition => value)", {}, ""},
         {"default_value", "string", "NULL", "Default value if no rule matches", {}, ""}},
        NodeImplementationStatus::Implemented});
}

// =============================================================================
// Utility Nodes
// =============================================================================
void NodeMetadataRegistry::InitializeUtilityNodes() {
    RegisterNode({NodeType::Lambda, NodeCategory::Utility, "Lambda", ICON_FA_CODE,
        {"lambda", "custom", "function"}, 0, false,
        "Blocked custom tensor function retained for saved-graph compatibility",
        "No expression evaluator, model layer, PipelineExecutor operator, or "
        "sandboxed execution owner is registered for this node.", "",
        {{"Input", PinType::Tensor, true, "Input tensor"}},
        {{"Output", PinType::Tensor, true, "Uncomputed tensor output"}},
        {{"function", "string", "lambda x: x",
          "Historical function text; not executed while the node is blocked", {}, ""}},
        NodeImplementationStatus::Template});

    RegisterNode({NodeType::Identity, NodeCategory::Utility, "Identity", ICON_FA_EQUALS,
        {"identity", "passthrough", "table"}, 0, false,
        "Pass an Arrow table through unchanged",
        "PipelineOperatorFactory owns this Data Studio table operation. The output "
        "retains the input table's rows, columns, schema, and values.", "",
        {{"Table", PinType::Dataset, true, "Input Arrow table"}},
        {{"Table", PinType::Dataset, true, "The same Arrow table, unchanged"}},
        {}, NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Constant, NodeCategory::Utility, "Constant", ICON_FA_HASHTAG,
        {"constant", "value", "simulation", "scalar"}, 0, false,
        "Emit a fixed scalar value on every simulation tick",
        "GraphExecutor owns this bounded scalar source. It is not a trainable "
        "parameter or a PipelineExecutor Tensor source.", "",
        {}, {{"Value", PinType::Tensor, true, "Scalar simulation value"}},
        {{"value", "float", "1.0", "Finite scalar output", {}, "",
          "Value", "Signal"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Parameter, NodeCategory::Utility, "Parameter", ICON_FA_CIRCLE_DOT,
        {"parameter", "constant", "trainable"}, 0, false,
        "Blocked standalone trainable parameter retained for saved-graph compatibility",
        "No model-registration, initialization, gradient, optimizer, checkpoint, or "
        "graph execution owner is registered for a standalone Parameter node.", "",
        {}, {{"Parameter", PinType::Tensor, true, "Unregistered parameter tensor"}},
        {{"shape", "string", "256", "Historical parameter shape", {}, ""},
         {"init", "enum", "xavier", "Historical initialization policy",
          {"xavier", "zeros", "ones", "normal", "uniform"}, ""},
         {"requires_grad", "bool", "true", "Historical gradient intent", {}, ""}},
        NodeImplementationStatus::Template});

    RegisterNode(WithPropertiesEditor({NodeType::SignalSlider, NodeCategory::Signal, "Signal Slider", ICON_FA_SLIDERS,
        {"slider", "control", "input", "simulation", "scalar"}, 0, false,
        "Interactively emit one scalar value during simulation",
        "Properties publishes live value changes to GraphExecutor. The value "
        "must remain inside the configured finite range.", "",
        {}, {{"Value", PinType::Tensor, true, "Scalar simulation value"}},
        {{"value", "float", "0.0", "Current scalar output", {}, "",
          "Value", "Signal"},
         {"min", "float", "-1.0", "Minimum selectable value", {}, "",
          "Minimum", "Range"},
         {"max", "float", "1.0", "Maximum selectable value", {}, "",
          "Maximum", "Range"}},
        NodeImplementationStatus::Implemented}, NodePropertiesEditor::Custom));

    RegisterNode(WithPropertiesEditor({NodeType::SineWave, NodeCategory::Signal, "Sine Wave", ICON_FA_WAVE_SQUARE,
        {"signal", "sine", "wave", "simulation"}, 0, false,
        "Emit amplitude * sin(2*pi*frequency*time + phase) + offset",
        "GraphExecutor evaluates this finite scalar source using simulation "
        "time in seconds and phase in radians.", "",
        {}, {{"Signal", PinType::Tensor, true, "Scalar sine-wave sample"}},
        {{"amplitude", "float", "1.0", "Wave amplitude", {}, "", "Amplitude", "Wave"},
         {"frequency", "float", "1.0", "Frequency in hertz", {}, "", "Frequency (Hz)", "Wave"},
         {"phase", "float", "0.0", "Phase in radians", {}, "", "Phase (rad)", "Wave"},
         {"offset", "float", "0.0", "Constant output offset", {}, "", "Offset", "Wave"}},
        NodeImplementationStatus::Implemented}, NodePropertiesEditor::Custom));

    RegisterNode(WithPropertiesEditor({NodeType::StepSignal, NodeCategory::Signal, "Step Signal", ICON_FA_ARROW_RIGHT,
        {"signal", "step", "simulation"}, 0, false,
        "Switch from an initial scalar to a final scalar at the step time",
        "GraphExecutor evaluates the initial value before step_time seconds and "
        "the final value at and after that time.", "",
        {}, {{"Signal", PinType::Tensor, true, "Scalar step-signal sample"}},
        {{"step_time", "float", "1.0", "Transition time in seconds", {}, ">= 0", "Step time (s)", "Step"},
         {"initial_value", "float", "0.0", "Value before the transition", {}, "", "Initial value", "Step"},
         {"final_value", "float", "1.0", "Value at and after the transition", {}, "", "Final value", "Step"}},
        NodeImplementationStatus::Implemented}, NodePropertiesEditor::Custom));

    RegisterNode(WithPropertiesEditor({NodeType::RampSignal, NodeCategory::Signal, "Ramp Signal", ICON_FA_ARROW_TREND_UP,
        {"signal", "ramp", "simulation"}, 0, false,
        "Linearly interpolate between two scalar values over a duration",
        "GraphExecutor starts at start_value when simulation time is zero, "
        "reaches end_value at duration seconds, and then holds it.", "",
        {}, {{"Signal", PinType::Tensor, true, "Scalar ramp-signal sample"}},
        {{"start_value", "float", "0.0", "Value at time zero", {}, "", "Start value", "Ramp"},
         {"end_value", "float", "1.0", "Value at the end of the ramp", {}, "", "End value", "Ramp"},
         {"duration", "float", "5.0", "Positive ramp duration in seconds", {}, "> 0", "Duration (s)", "Ramp"}},
        NodeImplementationStatus::Implemented}, NodePropertiesEditor::Custom));

    RegisterNode(WithPropertiesEditor({NodeType::SignalScope, NodeCategory::Signal, "Signal Scope", ICON_FA_CHART_LINE,
        {"scope", "plot", "monitor", "simulation", "scalar"}, 0, false,
        "Plot one connected scalar signal from the live simulation",
        "Properties reads the connected input value and simulation timestamp "
        "from GraphExecutor. It does not synthesize preview data.", "",
        {{"Signal", PinType::Tensor, true, "Connected scalar simulation signal"}}, {},
        {{"window_size", "int", "500", "Maximum retained samples", {}, "10-100000", "Window size", "Display", false, false,
          ParameterConsumption::UiOnly},
         {"auto_scale", "bool", "true", "Automatically fit the value axis", {}, "", "Auto scale", "Display", false, false,
          ParameterConsumption::UiOnly}},
        NodeImplementationStatus::Implemented}, NodePropertiesEditor::Custom));

    // ===== Signal Processing Nodes (Phase 4) =====
    RegisterNode({NodeType::FFTNode, NodeCategory::Signal, "FFT", ICON_FA_WAVE_SQUARE,
        {"fft", "fourier", "frequency", "spectrum"}, 0, false, "One-sided spectrum of a column",
        "The one-sided spectrum of one numeric column as a new table of n / 2 + 1 rows: frequency, period, amplitude "
        "(2 |X| / sum of the window, the amplitude of a tone), phase, power density (scipy periodogram), real and imag "
        "(numpy.fft.rfft of the windowed, mean-removed signal). A branch for looking at a signal: the row count changes, so training does not read it.", "",
        {{"Data", PinType::Dataset, true, "Input table containing the signal column"}},
        {{"Spectrum", PinType::Dataset, true, "frequency, period, amplitude, phase, power_density, real, imag"}},
        {{"signal_col", "string", "", "Numeric signal column", {}, "", "", "", true, false},
         {"sample_rate", "float", "1.0", "Samples per second (per unit, per row) for the frequency axis", {}, "> 0"},
         {"window", "dropdown", "hann", "The window applied first (periodic, as scipy.signal.get_window)", {"hann", "hamming", "blackman", "boxcar"}, ""},
         {"remove_mean", "bool", "true", "Take the mean out before the transform", {}, ""},
         {"remove_trend", "bool", "false", "Take a least-squares line out first (a trending signal otherwise puts its whole length on top)", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::IFFTNode, NodeCategory::Signal, "IFFT", ICON_FA_WAVE_SQUARE,
        {"ifft", "inverse", "fourier"}, 0, false, "The FFT node's table back to a signal",
        "Rebuilds the signal from the FFT node's real and imag columns (numpy.fft.irfft) as a new table with one column, "
        "signal, of `samples` rows (0: the even length 2 (bins - 1)). What comes back is the signal the FFT node transformed: "
        "windowed and mean-removed as it was.", "",
        {{"Spectrum", PinType::Dataset, true, "The FFT node's table (real, imag)"}},
        {{"Signal", PinType::Dataset, true, "One column, signal"}},
        {{"samples", "int", "0", "The length of the signal the spectrum came from (0: 2 (bins - 1))", {}, ">= 0"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::FilterDesigner, NodeCategory::Signal, "Filter Designer", ICON_FA_FILTER,
        {"filter", "fir", "firwin", "lowpass", "highpass", "bandpass"}, 0, false, "Design and apply an FIR filter",
        "A windowed-sinc FIR filter (scipy.signal.firwin) designed from the settings and applied zero-phase (centred; the rows "
        "beyond the ends repeat the edge value) to one numeric column, added as <column>_filtered beside every input column.", "",
        {{"Data", PinType::Dataset, true, "Input table containing the signal column"}},
        {{"Filtered", PinType::Dataset, true, "Input table plus <signal_col>_filtered"}},
        {{"signal_col", "string", "", "Numeric signal column", {}, "", "", "", true, false},
         {"filter_type", "dropdown", "lowpass", "Filter type", {"lowpass", "highpass", "bandpass", "bandstop"}, ""},
         {"cutoff", "float", "0.1", "The cutoff, per second at the sample rate (below Nyquist)", {}, "> 0 and below sample_rate / 2"},
         {"cutoff_high", "float", "0", "Upper cutoff required by bandpass and bandstop", {}, "Greater than cutoff for band filters"},
         {"sample_rate", "float", "1.0", "Samples per second (per unit, per row)", {}, "> 0"},
         {"taps", "int", "31", "Coefficients; odd for highpass and bandstop", {}, ">= 3"},
         {"window", "dropdown", "hamming", "The window of the sinc (symmetric)", {"hamming", "hann", "blackman", "boxcar"}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::WaveletTransform, NodeCategory::Signal, "Wavelet Transform", ICON_FA_WATER,
        {"wavelet", "dwt", "denoise", "parts"}, 0, false, "Discrete wavelet parts of a column",
        "pywt.wavedec of one numeric column (symmetric mode): each part brought back to the rows and added beside every input "
        "column as <column>_A<level> and <column>_D<level> .. <column>_D1, plus <column>_denoised when the details are "
        "thresholded (soft or hard, at the universal threshold or the one typed).", "",
        {{"Data", PinType::Dataset, true, "Input table containing the signal column"}},
        {{"Parts", PinType::Dataset, true, "Input table plus the part columns (and the denoised column)"}},
        {{"signal_col", "string", "", "Numeric signal column", {}, "", "", "", true, false},
         {"wavelet", "dropdown", "db4", "PyWavelets' filters", {"haar", "db1", "db2", "db3", "db4", "db5", "db6", "db7", "db8", "sym2", "sym3", "sym4", "sym5", "sym6", "sym7", "sym8", "coif1", "coif2", "coif3", "coif4", "coif5"}, ""},
         {"level", "int", "3", "Levels (at most pywt.dwt_max_level for the rows and the wavelet)", {}, ">= 1"},
         {"denoise", "dropdown", "off", "Threshold the details and add <column>_denoised", {"off", "soft", "hard"}, ""},
         {"threshold", "float", "0", "0: the universal threshold sigma sqrt(2 ln n), sigma from the finest details", {}, ">= 0"}},
        NodeImplementationStatus::Implemented});

    // ===== Text Analytics Nodes (Phase 4) =====
    RegisterNode({NodeType::TFIDFVectorizer, NodeCategory::TextProcessing, "TF-IDF", ICON_FA_ALIGN_LEFT,
        {"tfidf", "vectorizer", "text"}, 0, false, "TF-IDF text vectorization",
        "Convert a text column into dense Arrow or immutable sparse CSR TF-IDF features. Sparse training is supported for a final vectorizer feeding a Dense-first, non-sequence model and densifies only the selected batch at Tensor ingress.", "",
        {{"Text", PinType::Dataset, true, "Text data (column of strings)"}},
        {{"Vectors", PinType::Dataset, true, "Dense Arrow columns or immutable sparse CSR features with optional y labels; fitted state preserves the term-to-column mapping"},
         {"State", PinType::State, false, "The fitted values (vocabulary and its IDF weights)"}},
        {{"text_col", "string", "", "Text column", {}, "Required string/large_string column to vectorize.", "", "", true, false},
         {"label_col", "string", "", "Label column", {}, "Optional label column copied to output as y."},
         {"max_features", "int", "2000", "Max vocabulary size: the dense output width cap. Memory scales as rows x max_features x float32 before temporary materializer overhead.", {}, "1-2147483647"},
         {"min_df", "int", "1", "Min document frequency", {}, "Keep terms appearing in at least this many documents."},
         {"use_idf", "bool", "true", "Use IDF", {}, "Apply inverse-document-frequency weighting."},
         {"smooth_idf", "bool", "true", "Smooth IDF", {}, "Use smoothed IDF to avoid zero-division and soften rare-term weights."},
         {"norm", "dropdown", "l2", "Row normalization", {"l1", "l2", "none"}, "Normalize each output feature row."},
         {"ngram_range", "dropdown", "1,1", "N-gram range: Canonical minimum,maximum n-gram sizes. Larger ranges increase vocabulary planning and dense output cost.", {"1,1", "1,2", "1,3", "2,2", "2,3", "3,3"}, ""},
         {"stop_words", "dropdown", "english", "Stop words", {"english", "none"}, "Use none for sentiment tasks where negation words such as 'not' matter."},
         {"output_format", "dropdown", "dense", "Output format: Dense publishes Arrow feature columns. Sparse publishes immutable host CSR and is supported only as the final preprocessing output before a Dense-first, non-sequence training path; batches are densified at Tensor ingress.", {"dense", "sparse"}, ""},
         {"operation_mode", "enum", "fit_transform", "Fit + Transform fits on these rows and hands the fitted values on its State output. Transform Only applies values fitted elsewhere (a linked State, or a state file) and never fits", {"fit_transform", "transform_only"}, "", "Mode", ""},
         {"state_path", "file", "", "Transform Only without a linked State: fitted values saved by another project or an earlier run (.cyxstate.json)", {}, "*.cyxstate.json", "State file", "Fitted state"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::CountVectorizer, NodeCategory::TextProcessing, "Count Vectorizer", ICON_FA_LIST_OL,
        {"count", "bow", "bag", "words"}, 0, false, "Bag-of-words vectorization",
        "Convert a text column into dense Arrow or immutable sparse CSR count/binary features. Sparse training is supported for a final vectorizer feeding a Dense-first, non-sequence model and densifies only the selected batch at Tensor ingress.", "",
        {{"Text", PinType::Dataset, true, "Text data"}},
        {{"Vectors", PinType::Dataset, true, "Dense Arrow columns or immutable sparse CSR features with optional y labels; fitted state preserves the term-to-column mapping"},
         {"State", PinType::State, false, "The fitted values (vocabulary)"}},
        {{"text_col", "string", "", "Text column", {}, "Required string/large_string column to vectorize.", "", "", true, false},
         {"label_col", "string", "", "Label column", {}, "Optional label column copied to output as y."},
         {"max_features", "int", "2000", "Max vocabulary size: the dense output width cap. Memory scales as rows x max_features x float32 before temporary materializer overhead.", {}, "1-2147483647"},
         {"norm", "dropdown", "l2", "Row normalization", {"l1", "l2", "none"}, "Normalize each output feature row."},
         {"ngram_range", "dropdown", "1,1", "N-gram range: Canonical minimum,maximum n-gram sizes. Larger ranges increase vocabulary planning and dense output cost.", {"1,1", "1,2", "1,3", "2,2", "2,3", "3,3"}, ""},
         {"stop_words", "dropdown", "english", "Stop words", {"english", "none"}, "Use none for sentiment tasks where negation words such as 'not' matter."},
         {"binary", "bool", "false", "Binary counts: When true, output term presence instead of term frequency before optional row normalization.", {}, ""},
         {"output_format", "dropdown", "dense", "Output format: Dense publishes Arrow feature columns. Sparse publishes immutable host CSR and is supported only as the final preprocessing output before a Dense-first, non-sequence training path; batches are densified at Tensor ingress.", {"dense", "sparse"}, ""},
         {"operation_mode", "enum", "fit_transform", "Fit + Transform fits on these rows and hands the fitted values on its State output. Transform Only applies values fitted elsewhere (a linked State, or a state file) and never fits", {"fit_transform", "transform_only"}, "", "Mode", ""},
         {"state_path", "file", "", "Transform Only without a linked State: fitted values saved by another project or an earlier run (.cyxstate.json)", {}, "*.cyxstate.json", "State file", "Fitted state"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::SentimentAnalyzer, NodeCategory::TextProcessing, "Sentiment Analysis", ICON_FA_FACE_SMILE,
        {"sentiment", "opinion", "polarity", "vader"}, 0, false, "Sentiment analysis",
        "Score each text row with VADER (its lexicon and rules: negation, boosters, capitals, but, emoticons, emojis) "
        "and add the scores beside the columns, so the label and the split stay.", "",
        {{"Text", PinType::Dataset, true, "Input table containing text"}},
        {{"Sentiment", PinType::Dataset, true,
          "The input plus <text_col>_compound, _positive, _neutral, _negative and <text_col>_sentiment"}},
        {{"text_col", "string", "", "Text column", {}, "", "", "", true, false}},
        NodeImplementationStatus::Implemented});

    // ===== Utility Tools (Phase 4) =====
    RegisterNode({NodeType::CalculatorNode, NodeCategory::Utility, "Calculator", ICON_FA_CALCULATOR,
        {"calculator", "math", "compute"}, 0, false, "Math expression calculator",
        "Evaluate mathematical expressions with variables.", "",
        {{"Variables", PinType::Dataset, false, "Input variables (optional)"}},
        {{"Result", PinType::Dataset, true, "Computed result"}},
        {{"expression", "string", "2 + 2", "Math expression", {}, ""},
         {"precision", "int", "6", "Decimal precision", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::UnitConverter, NodeCategory::Utility, "Unit Converter", ICON_FA_SCALE_BALANCED,
        {"unit", "convert", "conversion"}, 0, false, "Unit conversion utility",
        "Convert between different units of measurement.", "",
        {{"Value", PinType::Dataset, true, "Input value"}},
        {{"Converted", PinType::Dataset, true, "Converted value"}},
        {{"category", "enum", "length", "Unit category", {"length", "mass", "temperature", "time", "area", "volume"}, ""},
         {"from_unit", "string", "m", "From unit", {}, ""},
         {"to_unit", "string", "ft", "To unit", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::RegexTester, NodeCategory::Utility, "Regex Tester", ICON_FA_CODE,
        {"regex", "regular", "expression", "pattern"}, 0, false, "Regular expression tester",
        "Test and apply regex patterns to text.", "",
        {{"Text", PinType::Dataset, true, "Input text"}},
        {{"Matches", PinType::Dataset, true, "Match results"}, {"Groups", PinType::Dataset, true, "Capture groups"}},
        {{"pattern", "string", ".*", "Regex pattern", {}, ""},
         {"flags", "string", "", "Flags (i=ignorecase, m=multiline)", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::JSONPathExtractor, NodeCategory::Utility, "JSONPath", ICON_FA_CODE_BRANCH,
        {"json", "jsonpath", "extract"}, 0, false, "The value at a path in each row's JSON",
        "Reads one value from the JSON text of each row: keys by dots, array items by [n] "
        "(\"$.user.name\", \"items[0].price\"). A row without that value gives an empty cell; "
        "text values lose their quotes, objects and arrays stay JSON. The same paths as "
        "Tools > Utilities > JSON.", "",
        {{"JSON", PinType::Dataset, true, "JSON data"}},
        {{"Result", PinType::Dataset, true, "Extracted values"}},
        {{"path", "string", "$.value", "Keys by dots, array items by [n], e.g. $.user.name or items[0].price", {}, ""}},
        NodeImplementationStatus::Implemented});
}

// =============================================================================
// Linear Algebra Nodes (Tool-to-Node Migration)
// =============================================================================
void NodeMetadataRegistry::InitializeLinearAlgebraNodes() {
    // TOFIX129 D9: fitted on the Train rows, mapped on the device with the
    // backend's LinearAlgebra (test_fit_on_train_rows against scikit-learn).
    RegisterNode({NodeType::TruncatedSVD, NodeCategory::Analytics, "Truncated SVD", ICON_FA_COMPRESS,
        {"svd", "truncated", "singular", "lsa", "latent", "semantic", "dimensionality", "reduce"}, 0, false,
        "Reduce number columns to their k strongest directions",
        "The singular value decomposition of the Train rows, uncentred (scikit-learn's TruncatedSVD): each row becomes x V_k, Float32 svd_0..svd_{k-1} alone (with the label as y and the split carried) or beside the input with Keep columns. Uncentred, so it suits word counts and TF-IDF columns (latent semantic analysis); for centred directions use PCA. Each component's largest weight is positive.", "",
        {{"Data", PinType::Dataset, true, "Input table containing numeric features"}},
        {{"Transformed", PinType::Dataset, true, "svd_* (and y), or the input with svd_* beside it"},
         {"State", PinType::State, false, "The fitted values (components)"}},
        {{"feature_cols", "string", "", "Comma-separated numeric features; empty auto-detects numeric columns", {}, "", "Feature columns", "Columns"},
         {"label_col", "string", "", "Optional label column passed through as y and excluded from automatic features", {}, "", "Label column", "Columns"},
         {"n_components", "int", "2", "The directions kept", {}, "1-2147483647"},
         {"keep_columns", "bool", "false", "Keep the input columns and add svd_* beside them", {}, ""},
         {"operation_mode", "enum", "fit_transform", "Fit + Transform fits on these rows and hands the fitted values on its State output. Transform Only applies values fitted elsewhere (a linked State, or a state file) and never fits", {"fit_transform", "transform_only"}, "", "Mode", ""},
         {"state_path", "file", "", "Transform Only without a linked State: fitted values saved by another project or an earlier run (.cyxstate.json)", {}, "*.cyxstate.json", "State file", "Fitted state"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Whitening, NodeCategory::Analytics, "Whitening", ICON_FA_TABLE_CELLS,
        {"whitening", "whiten", "zca", "pca", "decorrelate", "sphering", "covariance"}, 0, false,
        "Decorrelate number columns and scale them to unit variance",
        "Centred on the Train rows' means, then rotated onto the directions of their covariance and divided by each direction's standard deviation (n - 1). PCA whitening (scikit-learn's PCA(whiten=True)) outputs white_0.. for the n_components strongest directions (0: every one); ZCA rotates back onto the columns (<column>_white), the whitened data closest to the input. Epsilon is added to each variance before its root; a direction with no variance needs it above 0.", "",
        {{"Data", PinType::Dataset, true, "Input table containing numeric features"}},
        {{"Transformed", PinType::Dataset, true, "white_* or <column>_white (and y), or beside the input"},
         {"State", PinType::State, false, "The fitted values (means and the whitening matrix)"}},
        {{"feature_cols", "string", "", "Comma-separated numeric features; empty auto-detects numeric columns", {}, "", "Feature columns", "Columns"},
         {"label_col", "string", "", "Optional label column passed through as y and excluded from automatic features", {}, "", "Label column", "Columns"},
         {"method", "enum", "pca", "PCA whitening (directions) or ZCA (back onto the columns)", {"pca", "zca"}, "", "Method"},
         {"n_components", "int", "0", "PCA whitening: the directions kept; 0 keeps every one", {}, "0-2147483647"},
         {"epsilon", "float", "0", "Added to each variance before its square root", {}, ""},
         {"keep_columns", "bool", "false", "Keep the input columns and add the whitened columns beside them", {}, ""},
         {"operation_mode", "enum", "fit_transform", "Fit + Transform fits on these rows and hands the fitted values on its State output. Transform Only applies values fitted elsewhere (a linked State, or a state file) and never fits", {"fit_transform", "transform_only"}, "", "Mode", ""},
         {"state_path", "file", "", "Transform Only without a linked State: fitted values saved by another project or an earlier run (.cyxstate.json)", {}, "*.cyxstate.json", "State file", "Fitted state"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::LinearSolve, NodeCategory::Analytics, "Linear Solve", ICON_FA_SQUARE_ROOT_VARIABLE,
        {"solve", "linear", "system", "least", "squares", "lstsq", "ax=b", "matrix"}, 0, false,
        "Solve A x = b from table columns",
        "A is the A columns of the Data input; b is the b columns of the b input (a second table, lined up row by row: the same row count, no missing value) or of the same table. Square A of full rank: the one solution; otherwise least squares, the shortest of the best x (Method decides). Fitted on the Train rows when a Data Split marks them. Output: one row per column of A (column, then x_<b column>). Tools > Linear Algebra shows the same with its sentence and checks.", "",
        {{"Data", PinType::Dataset, true, "The table holding A's columns"}, {"b", PinType::Dataset, false, "A second table holding b's columns, row for row with A"}},
        {{"x", PinType::Dataset, true, "One row per column of A: column, x_<b column>"}},
        {{"a_cols", "string", "", "Comma-separated columns of A; empty: every number column but b's", {}, "", "A columns", "Columns"},
         {"b_cols", "string", "", "Comma-separated columns of b (in the b input, or in the same table)", {}, "", "b columns", "Columns", true},
         {"method", "enum", "auto", "auto: the one solution for a square A of full rank, else least squares", {"auto", "solve", "least_squares"}, "", "Method"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::LinearProjection, NodeCategory::Analytics, "Linear Projection", ICON_FA_TABLE_CELLS,
        {"projection", "project", "matrix", "multiply", "loadings", "transform", "linear"}, 0, false,
        "Multiply every row by a matrix from a second table",
        "The Matrix input's number columns are the outputs; its rows weigh the data's columns, in order, or as its text column names them (a matrix exported from Tools > Linear Algebra or another run's loadings). The Matrix table is a parameter of this step, not training rows. Outputs Float32 columns named after the matrix's (with Prefix) alone, with the label as y and the split carried, or beside the input with Keep columns.", "",
        {{"Data", PinType::Dataset, true, "Input table containing numeric features"}, {"Matrix", PinType::Dataset, true, "The matrix: one row per data column, one column per output"}},
        {{"Transformed", PinType::Dataset, true, "The outputs (and y), or the input with them beside it"}},
        {{"feature_cols", "string", "", "Comma-separated data columns, one per matrix row; empty: every number column but the label (or the matrix's names)", {}, "", "Feature columns", "Columns"},
         {"label_col", "string", "", "Optional label column passed through as y", {}, "", "Label column", "Columns"},
         {"prefix", "string", "", "Put before each output column's name", {}, "", "Prefix"},
         {"keep_columns", "bool", "false", "Keep the input columns and add the outputs beside them", {}, ""}},
        NodeImplementationStatus::Implemented});
}

// =============================================================================
// Time Series Analysis Nodes (Tool-to-Node Migration)
// =============================================================================
void NodeMetadataRegistry::InitializeTimeSeriesAnalysisNodes() {
    // TOFIX129 D6: the figures match statsmodels (test_computation_truth_time_series);
    // Data Studio's Explore > Series and Forecast tabs add these nodes.
    RegisterNode({NodeType::TimeSeriesDecomposition, NodeCategory::TimeSeries, "Decomposition", ICON_FA_LAYER_GROUP,
        {"decomposition", "trend", "seasonal", "residual", "stl"}, 0, false,
        "Split a series into trend, seasonal and residual columns (STL, or classical with empty edges)", "", "",
        {{"Data", PinType::Dataset, true, "Input table"}},
        {{"Decomposed", PinType::Dataset, true, "Input table plus trend / seasonal / residual"}},
        {{"signal_col", "string", "", "Numeric signal column", {}, ""},
         {"period", "int", "-1", "Seasonal period (-1 finds it from the detrended periodogram)", {}, ""},
         {"algorithm", "dropdown", "stl", "Algorithm", {"stl", "classical"}, ""},
         {"method", "dropdown", "additive", "Classical composition", {"additive", "multiplicative"}, ""},
         {"seasonal_window", "int", "7", "STL seasonal window (odd, >= 3)", {}, ""},
         {"robust", "bool", "false", "STL robustness iterations", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ACFNode, NodeCategory::TimeSeries, "ACF", ICON_FA_CHART_BAR,
        {"acf", "autocorrelation", "correlogram", "ljung", "box", "time", "series"}, 0, false,
        "Autocorrelation by lag with its Bartlett band and the Ljung-Box white-noise test", "", "",
        {{"Data", PinType::Dataset, true, "Input table"}},
        {{"ACF", PinType::Dataset, true, "Lag table: acf, confidence bounds, significant, Ljung-Box Q and p"}},
        {{"signal_col", "string", "", "Numeric signal column", {}, ""},
         {"max_lag", "int", "-1", "Maximum lag (-1: min(n/2, 40))", {}, ""},
         {"confidence", "float", "0.95", "Confidence of the band", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::PACFNode, NodeCategory::TimeSeries, "PACF", ICON_FA_CHART_BAR,
        {"pacf", "partial", "autocorrelation", "time", "series"}, 0, false,
        "Partial autocorrelation by lag (Durbin-Levinson) with its band", "", "",
        {{"Data", PinType::Dataset, true, "Input table"}},
        {{"PACF", PinType::Dataset, true, "Lag table: pacf, confidence bounds, significant"}},
        {{"signal_col", "string", "", "Numeric signal column", {}, ""},
         {"max_lag", "int", "-1", "Maximum lag (-1: min(n/2, 40))", {}, ""},
         {"confidence", "float", "0.95", "Confidence of the band", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::StationarityTest, NodeCategory::TimeSeries, "Stationarity Test", ICON_FA_SCALE_BALANCED,
        {"stationarity", "adf", "kpss", "unit", "root", "test", "differencing"}, 0, false,
        "ADF and KPSS on the series and its first and second differences, with the suggested differencing", "", "",
        {{"Data", PinType::Dataset, true, "Input table"}},
        {{"Results", PinType::Dataset, true, "One row per differencing: statistics, p-values, lags, stationary, suggested_differencing"}},
        {{"signal_col", "string", "", "Numeric signal column", {}, ""},
         {"regression", "dropdown", "c", "Around a level (c) or a trend (ct)", {"c", "ct"}, ""},
         {"max_lags", "int", "-1", "ADF maximum lags (-1: 12 (n/100)^0.25, chosen by AIC)", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::SeasonalityDetector, NodeCategory::TimeSeries, "Seasonality Detector", ICON_FA_CALENDAR,
        {"seasonality", "period", "detect", "frequency", "periodogram"}, 0, false,
        "Candidate seasonal periods of the detrended periodogram, ranked by their share of the power", "", "",
        {{"Data", PinType::Dataset, true, "Input table"}},
        {{"Periods", PinType::Dataset, true, "period, share, harmonic_of, is_primary, has_seasonality, strength"}},
        {{"signal_col", "string", "", "Numeric signal column", {}, ""},
         {"min_period", "int", "2", "Minimum period", {}, ""},
         {"max_period", "int", "-1", "Maximum period (-1: a quarter of the rows, so a season repeats four times)", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ARIMAForecaster, NodeCategory::TimeSeries, "ARIMA", ICON_FA_CHART_LINE,
        {"arima", "forecast", "prediction", "time", "series"}, 0, false,
        "ARIMA(p, d, q) by exact maximum likelihood: fitted and residual columns, and future rows with forecast / low / high", "", "",
        {{"Data", PinType::Dataset, true, "Input table"}},
        {{"Forecast", PinType::Dataset, true, "Input rows plus fitted / residual, then horizon rows with forecast / low / high. An empty feature list in a later step leaves the added columns out"}},
        {{"signal_col", "string", "", "Numeric signal column", {}, ""},
         {"time_col", "string", "", "Date or numeric column continued over the future rows", {}, ""},
         {"p", "int", "-1", "AR order (-1 chooses by AIC)", {}, ""},
         {"d", "int", "-1", "Differencing (-1: from the stationarity tests)", {}, ""},
         {"q", "int", "-1", "MA order (-1 chooses by AIC)", {}, ""},
         {"horizon", "int", "12", "Future rows (0: the in-sample fit only)", {}, ""},
         {"level", "float", "0.95", "Prediction interval level", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::ExponentialSmoothing, NodeCategory::TimeSeries, "Exp. Smoothing", ICON_FA_CHART_LINE,
        {"exponential", "smoothing", "holt", "winters", "forecast"}, 0, false,
        "Simple, Holt or Holt-Winters smoothing: fitted and residual columns, and future rows with forecast / low / high", "", "",
        {{"Data", PinType::Dataset, true, "Input table"}},
        {{"Forecast", PinType::Dataset, true, "Input rows plus fitted / residual, then horizon rows with forecast / low / high. An empty feature list in a later step leaves the added columns out"}},
        {{"signal_col", "string", "", "Numeric signal column", {}, ""},
         {"time_col", "string", "", "Date or numeric column continued over the future rows", {}, ""},
         {"method", "dropdown", "holt_winters", "Method", {"simple", "holt", "holt_winters"}, ""},
         {"seasonal", "dropdown", "additive", "Holt-Winters season", {"additive", "multiplicative"}, ""},
         {"period", "int", "-1", "Holt-Winters period (-1 finds it)", {}, ""},
         {"damped", "bool", "false", "Damped trend (Holt)", {}, ""},
         {"alpha", "float", "-1", "Level weight (-1 estimates it)", {}, ""},
         {"beta", "float", "-1", "Trend weight (-1 estimates it)", {}, ""},
         {"gamma", "float", "-1", "Season weight (-1 estimates it)", {}, ""},
         {"horizon", "int", "12", "Future rows (0: the in-sample fit only)", {}, ""},
         {"level", "float", "0.95", "Prediction interval level", {}, ""}},
        NodeImplementationStatus::Implemented});
}

// =============================================================================
// Statistics Nodes (Tool-to-Node Migration)
// =============================================================================
void NodeMetadataRegistry::InitializeStatisticsNodes() {
    RegisterNode({NodeType::HypothesisTest, NodeCategory::Analytics, "Hypothesis Test", ICON_FA_FLASK,
        {"hypothesis", "test", "ttest", "anova", "chi", "square", "statistics"}, 0, false,
        "Statistical hypothesis test",
        "Answers one question about the data on the device (as Data Studio > Explore > Tests): two groups, paired columns, "
        "several groups, one column vs a value, or two categories. Its output is one row: the test, statistic, df, p, "
        "the estimate and its CI, the effect size, the rows used and whether it is significant, with the answer in words.", "",
        {{"Data", PinType::Dataset, true, "Data"}},
        {{"Results", PinType::Dataset, false, "One row: the test's figures and its answer"}},
        {{"question", "enum", "two_groups", "What to test", {"two_groups", "paired", "several_groups", "one_value", "two_categories"}, "", "Question", "Test"},
         {"values", "string", "", "The number column (paired: the first one)", {}, "", "Values", "Columns"},
         {"groups", "string", "", "The column that splits the rows into groups (two categories: the rows)", {}, "", "Split by", "Columns"},
         {"second", "string", "", "Paired or two columns: the second number column; two categories: the columns", {}, "", "Second column", "Columns"},
         {"two_columns", "bool", "false", "Two groups given as two number columns instead of a group column", {}, "", "Two columns", "Columns"},
         {"variances", "enum", "unequal", "Welch (unequal) or Student / classic (equal)", {"unequal", "equal"}, "", "Variances", "Test"},
         {"alpha", "float", "0.05", "Significance level; the CI is at 1 - alpha", {}, "0.001-0.5", "Alpha", "Test"},
         {"value", "float", "0", "One column vs a value: the value the mean is compared with", {}, "", "Compared with", "Test"}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::DistributionFitter, NodeCategory::Analytics, "Distribution Fitter", ICON_FA_CHART_AREA,
        {"distribution", "fit", "normal", "exponential", "probability"}, 0, false,
        "Fit Probability Distribution", "", "",
        {{"Data", PinType::Dataset, true, "Data"}},
        {{"Parameters", PinType::Dataset, false, "Parameters"}},
        {{"distribution", "dropdown", "normal", "Distribution", {"normal", "uniform", "exponential", "lognormal", "poisson", "gamma"}, ""}},
        NodeImplementationStatus::Template});
}

// =============================================================================
// Visualization Nodes: the Plot node and the Dashboard node. Both inspect
// the data at their place in the graph; training skips them.
// =============================================================================
void NodeMetadataRegistry::InitializeVisualizationNodes() {
    // One Plot node (TOFIX134 P2, owner D2 revision): the plot type is picked
    // in its window. It plots the data at its position (the node result
    // lane runs only the nodes above it); it is not a pipeline step and
    // training skips it.
    RegisterNode({NodeType::Plot, NodeCategory::Visualization, "Plot",
        ICON_FA_CHART_SIMPLE,
        {"plot", "chart", "graph", "visualize", "histogram", "scatter", "line", "bar", "pie", "box",
         "violin", "heatmap", "area", "step", "stem", "error", "distribution", "image", "gallery",
         "before", "after", "decision", "boundary", "classifier", "network", "trained model"},
        0, false,
        "A chart of the data at this point; double-click to open it and pick the plot type.",
        "Connect any table: a Data Input, a transform or an evaluation node. Only the nodes above "
        "the plot run, in the background; nodes that run only inside training cannot be plotted "
        "yet and the node says so. On images it shows pictures: on an image-folder Data Input a "
        "gallery (a page at a time, by class), on an image step a few samples before and after "
        "it; File list gives the images' list as a table. On a classic classifier's Model output "
        "(SVM, KNN, Logistic Regression, Naive Bayes, the tree models) it draws the decision "
        "boundary: the model run on a grid over two features, with the test rows of a Classic "
        "Model Predictor linked from the same Model output on top and the wrong ones ringed. On a "
        "network's output layer (the layer linked into the loss) or its Output node it draws the "
        "decision boundary of the trained model (the last one trained, or a loaded checkpoint): each "
        "grid point goes through the model's own Normalize, the rows of its last Run Test go on top; "
        "before a test, a sample of the training rows. A middle layer, an image model, a regressor or "
        "a sequence model is refused with the reason (a Projector shows how a layer places the rows). "
        "The Model window's Decision boundary tab (Tools > Evaluation > Decision Boundary) draws the "
        "same boundary without a node, and its Put it on the canvas adds this node on the output layer. "
        "The plot type, columns and labels are saved in the node; the data is read again, never "
        "saved in the graph.",
        "",
        {{"Data", PinType::Tensor, false,
          "The table to plot, a classifier's Model output, or a network's output layer (their decision boundary)"}},
        {},
        {{"plot_spec", "string", "",
          "Plot settings (set in the Plot window, or taken from the Model window's Decision boundary "
          "when it put the node on the canvas): the type, columns and labels; for a decision boundary "
          "(a classifier's Model output or a network's output layer) the view, shading, X and Y features, "
          "what the other features are held at, the grid and the rows on top (Run Test's rows for a "
          "network)",
          {}, ""}},
        NodeImplementationStatus::Implemented});

    // The Dashboard node (TOFIX134 P3, approved board 13): the same window
    // family as Plot, starting with an automatic layout of the data at its
    // position; widgets are KPIs, tables and every plot type.
    RegisterNode({NodeType::Dashboard, NodeCategory::Visualization, "Dashboard",
        ICON_FA_TABLE_COLUMNS,
        {"dashboard", "kpi", "overview", "profile", "explore", "eda", "summary", "report", "widgets", "filter"},
        0, false,
        "A dashboard of the data at this point; double-click to open it.",
        "Connect any table. The dashboard starts with an automatic layout from the data's profile and "
        "column roles (the target, a card per column, correlations, and the files themselves when a column names pictures or "
        "sounds); add, remove and arrange widgets, and "
        "click a bar to filter every widget. The layout and filters are saved in the node; the data is read "
        "again, never saved in the graph.",
        "",
        {{"Data", PinType::Tensor, false, "The table to look at"}},
        {},
        {{"dashboard_spec", "string", "", "Dashboard layout (set in the Dashboard window)", {}, ""}},
        NodeImplementationStatus::Implemented});
}

// =============================================================================
// Optimization Nodes (Tool-to-Node Migration)
// =============================================================================
void NodeMetadataRegistry::InitializeOptimizationNodes() {
    RegisterNode({NodeType::PortfolioWeights, NodeCategory::Analytics, "Portfolio Weights", ICON_FA_SQUARE_ROOT_VARIABLE,
        {"portfolio", "markowitz", "weights", "allocation", "risk", "returns", "quadratic", "qp", "optimization"}, 0, false,
        "The least risky mix of assets from a table of their returns",
        "One column per asset, one row per period (returns). The means and the covariance come from the Train rows when a Data Split marks them, else every row; the weights minimize the variance of the mix with the weights summing to 1, earning at least Target return a period (empty: the minimum-variance mix), with no weight below 0 when Long only (a convex quadratic program, solved by HiGHS). Output: one row per asset: asset, weight, mean_return, sd, risk_share (its share of the mix's variance). Tools > Optimization and Calculus > Quadratic shows the same with its sentence.", "",
        {{"Data", PinType::Dataset, true, "Returns: one column per asset, one row per period"}},
        {{"Weights", PinType::Dataset, true, "One row per asset: asset, weight, mean_return, sd, risk_share"}},
        {{"asset_cols", "string", "", "Comma-separated asset columns; empty: every number column", {}, "", "Asset columns", "Columns"},
         {"target_return", "string", "", "The least mean return a period the mix must earn; empty: none (the minimum-variance mix)", {}, "", "Target return"},
         {"long_only", "bool", "true", "No weight below 0 (no short positions)", {}, "", "Long only"}},
        NodeImplementationStatus::Implemented});
}

// =============================================================================
// Additional Text Processing Nodes (Tool-to-Node Migration)
// =============================================================================
void NodeMetadataRegistry::InitializeAdditionalTextNodes() {
    // Also register existing enum entries that weren't registered
    RegisterNode({NodeType::GMMCluster, NodeCategory::Analytics, "GMM Clustering", ICON_FA_CHART_PIE,
        {"gmm", "gaussian", "mixture", "clustering", "soft"}, 0, false,
        "Assign rows using a Gaussian mixture model",
        "Fits a Gaussian mixture to selected numeric features and appends Int32 cluster_id; with Probabilities on, also probability_0..k-1 (each row's chance of each component). Rows missing a feature get nulls.", "",
        {{"Data", PinType::Dataset, true, "Input table containing numeric features"}},
        {{"Clustered", PinType::Dataset, true, "Input table plus cluster_id"}},
        {{"feature_cols", "string", "", "Comma-separated numeric features; empty auto-detects numeric columns except the columns earlier model steps added", {}, "", "Feature columns", "Columns"},
         {"label_col", "string", "", "Optional label column excluded from automatic feature detection", {}, "", "Label column", "Columns"},
         {"n_components", "int", "3", "Number of mixture components", {}, "1-2147483647"},
         {"covariance_type", "enum", "full", "Covariance model", {"full", "tied", "diag", "spherical"}, ""},
         {"max_iter", "int", "100", "Maximum fit iterations", {}, "1-2147483647"},
         {"tol", "float", "0.001", "Convergence tolerance", {}, ""},
         {"n_init", "int", "1", "Independent initializations", {}, "1-2147483647"},
         {"seed", "int", "0", "Random seed; 0 selects nondeterministic initialization", {}, "0-2147483647"},
         {"standardise", "bool", "false", "Scale each feature to z-scores before fitting (Explore > Groups does)", {}, ""},
         {"probabilities", "bool", "false", "Also add probability_0..k-1, each row's chance of each component", {}, ""}},
        NodeImplementationStatus::Implemented});

    RegisterNode({NodeType::Convolution1D, NodeCategory::Signal, "Convolution 1D", ICON_FA_WAVE_SQUARE,
        {"convolution", "1d", "signal", "filter", "kernel", "moving average"}, 0, false,
        "Apply a kernel to a column", "Convolves one numeric column with the kernel, zero-phase (centred; the rows beyond the ends repeat the edge value), "
        "and adds the result as <column>_filtered beside every input column.", "",
        {{"Data", PinType::Dataset, true, "Input table containing the signal column"}},
        {{"Convolved", PinType::Dataset, true, "Input table plus <signal_col>_filtered"}},
        {{"signal_col", "string", "", "Numeric signal column", {}, "", "", "", true, false},
         {"kernel", "string", "0.25,0.5,0.25", "Required comma-separated finite kernel taps", {}, "", "", "", true, false}},
        NodeImplementationStatus::Implemented});

    RegisterNode(WithPropertiesEditor({NodeType::WordEmbeddings, NodeCategory::TextProcessing, "Word Embeddings", ICON_FA_CUBE,
        {"embeddings", "word2vec", "glove", "fasttext", "vectors", "pretrained", "nlp"}, 0, false,
        "Word vectors from a pretrained file or trained with word2vec, GloVe or fastText",
        "Reads GloVe / fastText / word2vec vectors (.txt, .vec, .bin) and fastText models (.bin), or trains word2vec "
        "(skip-gram or CBOW), GloVe or fastText (word2vec with character n-grams) on a text column on the selected "
        "device, lines them up with a vocabulary (the Text Tokenizer's vocabulary file; with fastText, tokens without "
        "a vector are built from their n-grams) and saves them for an Embedding layer to load. Optionally adds each "
        "row's mean word vector as columns.", "",
        {{"Text", PinType::Dataset, true, "Table with the text column (for training and row vectors)"}},
        {{"Vectors", PinType::Dataset, false, "word, v_0 .. v_{d-1}: one row per vocabulary token, in token-id order (also saved; an Embedding layer loads the file)"},
         {"Rows", PinType::Dataset, false, "The input plus emb_0 .. emb_{d-1}, each row's mean word vector (with Row vectors on)"}},
        {{"source", "enum", "pretrained", "Pretrained vector file, or train word2vec, GloVe or fastText on the text column", {"pretrained", "word2vec", "glove", "fasttext"}, "", "Source", "Source"},
         {"vectors_file", "file", "", "Pretrained vectors: GloVe .txt, fastText / word2vec .vec, word2vec .bin, fastText model .bin", {}, "*.txt;*.vec;*.bin", "Vector file", "Source"},
         {"max_words", "int", "0", "Read at most this many words of the file (0: all)", {}, "", "Read at most", "Source"},
         {"text_col", "string", "", "Text column to train on and to average for row vectors", {}, "", "Text column", "Source"},
         {"vocab_file", "file", "", "Vocabulary to line the vectors up with (the Text Tokenizer's vocabulary file); empty keeps the vectors' own words", {}, "*.txt", "Vocabulary file", "Vocabulary"},
         {"lowercase_fallback", "bool", "true", "Look a token up in lowercase when it is not found as written", {}, "", "Match lowercase", "Vocabulary"},
         {"missing", "enum", "zeros", "Rows of tokens without a vector: zeros, or random at the vectors' spread", {"zeros", "random"}, "", "Missing words", "Vocabulary"},
         {"unknown", "enum", "mean", "The unknown token's row: the mean vector, or as a missing word", {"mean", "missing"}, "", "Unknown token", "Vocabulary"},
         {"seed", "int", "0", "Seed of the random rows of missing words", {}, "", "Random seed", "Vocabulary"},
         {"unseen_words", "enum", "pieces", "fastText: tokens without a vector (with a letter or digit) built from their character n-grams, or treated as missing words", {"pieces", "missing"}, "", "Words not trained", "Vocabulary"},
         {"architecture", "enum", "skipgram", "word2vec and fastText model: skip-gram predicts the context from a word, CBOW a word from its context", {"skipgram", "cbow"}, "", "Model", "word2vec"},
         {"vector_size", "int", "100", "Values per word vector (word2vec, GloVe and fastText)", {}, "", "Vector size", "Training"},
         {"window", "int", "5", "Largest distance between a word and its context", {}, "", "Window", "word2vec"},
         {"min_count", "int", "5", "Words seen fewer times are left out (word2vec, GloVe and fastText)", {}, "", "Minimum count", "Training"},
         {"negative", "int", "5", "Noise words per example (negative sampling)", {}, "", "Negative samples", "word2vec"},
         {"epochs", "int", "5", "Passes over the text", {}, "", "Epochs", "word2vec"},
         {"sample", "float", "1e-3", "Down-sampling threshold for frequent words (0: off)", {}, "", "Down-sampling", "word2vec", false, true},
         {"alpha", "float", "0.025", "Starting learning rate", {}, "", "Learning rate", "word2vec", false, true},
         {"min_alpha", "float", "0.0001", "Learning rate at the end", {}, "", "Final learning rate", "word2vec", false, true},
         {"batch_size", "int", "2048", "Examples per device step (word2vec and fastText)", {}, "", "Batch", "word2vec", false, true},
         {"train_seed", "int", "1", "Seed of the initial vectors and the sampling (word2vec, GloVe and fastText); the same seed repeats a run", {}, "", "Seed", "Training"},
         {"glove_window", "int", "10", "GloVe: largest distance between two counted words (a pair d apart counts 1/d)", {}, "", "Window", "GloVe"},
         {"glove_epochs", "int", "25", "GloVe: passes over the word pairs", {}, "", "Epochs", "GloVe"},
         {"x_max", "float", "100", "GloVe: pairs seen more often all weigh the same", {}, "", "Count cap", "GloVe", false, true},
         {"weighting_power", "float", "0.75", "GloVe: weight of rarer pairs, (count / x_max) to this power", {}, "", "Weighting power", "GloVe", false, true},
         {"glove_learning_rate", "float", "0.05", "GloVe: AdaGrad learning rate", {}, "", "Learning rate", "GloVe", false, true},
         {"glove_batch", "int", "8192", "GloVe: word pairs per device step", {}, "", "Batch", "GloVe", false, true},
         {"min_n", "int", "3", "fastText: shortest character n-gram of \"<word>\"", {}, "", "Pieces from", "fastText"},
         {"max_n", "int", "6", "fastText: longest character n-gram", {}, "", "Pieces to", "fastText"},
         {"bucket", "int", "2000000", "fastText: rows the n-grams are hashed into (4 x vector size bytes each on the device)", {}, "", "Buckets", "fastText", false, true},
         {"vectors_path", "file", "", "Where the vectors are saved (word2vec .vec text); empty saves them in the project's artifacts", {}, "*.vec", "Save vectors", "Outputs"},
         {"row_vectors", "bool", "false", "Also output each row's mean word vector as columns emb_0 .. emb_{d-1} (Rows pin)", {}, "", "Row vectors", "Outputs"}},
        NodeImplementationStatus::Implemented}, NodePropertiesEditor::Dialog));

    RegisterNode({NodeType::NamedEntityRecognizer, NodeCategory::TextProcessing, "NER", ICON_FA_TAG,
        {"ner", "named", "entity", "recognition", "nlp"}, 0, false,
        "Named Entity Recognition", "", "",
        {{"Text", PinType::Dataset, true, "Text"}},
        {{"Entities", PinType::Dataset, false, "Entities"}},
        {},
        NodeImplementationStatus::Template});
}


} // namespace cyxwiz
