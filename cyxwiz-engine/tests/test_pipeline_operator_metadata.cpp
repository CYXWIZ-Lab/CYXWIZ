#include "../src/core/node_executors/pipeline_operator_factory.h"
#include "../src/core/node_metadata_registry.h"
#include "../src/core/fitted_state_link.h"
#include "../src/core/dense_optimizer_node.h"
#include "../src/core/data_convert_formats.h"
#include "../src/core/activation_codegen_contract.h"
#include "../src/core/pipeline_runtime_capabilities.h"
#include "../src/core/simulation_runtime_capabilities.h"
#include "../src/gui/node_import_guardrails.h"
#include "../src/gui/properties_contract.h"
#include "../src/gui/properties_truth.h"
#include <cyxwiz/layers/transformer.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

constexpr gui::NodeType kOptimizerTypes[] = {
    gui::NodeType::SGD, gui::NodeType::Adam, gui::NodeType::AdamW, gui::NodeType::RMSprop,
    gui::NodeType::Adagrad, gui::NodeType::NAdam, gui::NodeType::Adadelta, gui::NodeType::LAMB,
    gui::NodeType::Lion, gui::NodeType::Adamax, gui::NodeType::RAdam, gui::NodeType::Adafactor,
    gui::NodeType::Muon, gui::NodeType::ASGD, gui::NodeType::Rprop, gui::NodeType::LARS,
};

std::string TypeId(gui::NodeType type) {
    return std::to_string(static_cast<int>(type));
}

bool HasInput(const cyxwiz::NodeMetadata* meta,
              const std::string& name,
              bool required) {
    if (!meta) return false;
    for (const auto& input : meta->inputs) {
        if (input.name == name && input.required == required) {
            return true;
        }
    }
    return false;
}

bool HasInputType(const cyxwiz::NodeMetadata* meta,
                  const std::string& name,
                  gui::PinType type) {
    if (!meta) return false;
    for (const auto& input : meta->inputs) {
        if (input.name == name && input.type == type) {
            return true;
        }
    }
    return false;
}

bool HasOutputType(const cyxwiz::NodeMetadata* meta,
                   const std::string& name,
                   gui::PinType type) {
    if (!meta) return false;
    for (const auto& output : meta->outputs) {
        if (output.name == name && output.type == type) {
            return true;
        }
    }
    return false;
}

bool HasParameter(const cyxwiz::NodeMetadata* meta,
                  const std::string& name) {
    if (!meta) return false;
    for (const auto& param : meta->parameters) {
        if (param.name == name) {
            return true;
        }
    }
    return false;
}

bool ParameterMatches(const cyxwiz::NodeMetadata* meta,
                      const std::string& name,
                      const std::string& type,
                      const std::string& default_value) {
    if (!meta) return false;
    for (const auto& param : meta->parameters) {
        if (param.name == name) {
            return param.type == type && param.default_value == default_value;
        }
    }
    return false;
}

bool HasEnumValue(const cyxwiz::NodeMetadata* meta,
                  const std::string& param_name,
                  const std::string& enum_value) {
    if (!meta) return false;
    for (const auto& param : meta->parameters) {
        if (param.name != param_name) continue;
        for (const auto& value : param.enum_values) {
            if (value == enum_value) {
                return true;
            }
        }
    }
    return false;
}

bool ContainsString(const std::vector<std::string>& values,
                    const std::string& expected) {
    return std::find(values.begin(), values.end(), expected) != values.end();
}

bool ContainsString(const std::set<std::string>& values,
                    const std::string& expected) {
    return values.find(expected) != values.end();
}

bool ContainsNodeType(const std::vector<gui::NodeType>& values,
                      gui::NodeType expected) {
    return std::find(values.begin(), values.end(), expected) != values.end();
}

bool SearchContainsType(cyxwiz::NodeMetadataRegistry& metadata,
                        const std::string& query,
                        gui::NodeType expected) {
    const auto results = metadata.Search(query, true);
    return std::any_of(
        results.begin(),
        results.end(),
        [expected](const cyxwiz::NodeMetadata* meta) {
            return meta != nullptr && meta->type == expected;
        });
}

const cyxwiz::ParameterDefinition* FindParameter(
    const cyxwiz::NodeMetadata* meta,
    const std::string& name) {
    if (!meta) return nullptr;
    for (const auto& param : meta->parameters) {
        if (param.name == name) {
            return &param;
        }
    }
    return nullptr;
}

const cyxwiz::SupportAxisDefinition* FindSupportAxis(
    const cyxwiz::NodeMetadata* meta,
    const std::string& name) {
    if (!meta) return nullptr;
    for (const auto& axis : meta->support_axes) {
        if (axis.name == name) {
            return &axis;
        }
    }
    return nullptr;
}

void CheckSupportAxis(const cyxwiz::NodeMetadata* meta,
                      const std::string& name,
                      const std::string& value,
                      bool supported,
                      const std::string& context) {
    const auto* axis = FindSupportAxis(meta, name);
    Check(axis != nullptr, "missing support axis " + name + ": " + context);
    Check(axis->value == value,
          "support axis " + name + " has wrong value for " + context +
              ": " + axis->value);
    Check(axis->supported == supported,
          "support axis " + name + " has wrong supported flag for " +
              context);
}

void CheckSupportAxisReasonContains(const cyxwiz::NodeMetadata* meta,
                                    const std::string& name,
                                    const std::string& expected,
                                    const std::string& context) {
    const auto* axis = FindSupportAxis(meta, name);
    Check(axis != nullptr, "missing support axis " + name + ": " + context);
    Check(!axis->reason.empty(),
          "support axis " + name + " is missing its reason for " + context);
    if (!expected.empty()) {
        Check(axis->reason.find(expected) != std::string::npos,
              "support axis " + name + " reason is incomplete for " + context);
    }
}

std::string FrontendSupportBlockReasonFromAxes(
    const cyxwiz::NodeMetadata* meta) {
    if (!meta) return {};
    const auto* support_state = FindSupportAxis(meta, "Support State");
    if (support_state && support_state->value == "blocked" &&
        !support_state->reason.empty()) {
        return support_state->reason;
    }
    for (const auto& axis : meta->support_axes) {
        if (!axis.supported && !axis.reason.empty()) {
            return axis.reason;
        }
    }
    return {};
}

bool IsExecutableRuntimeSupportMode(
    cyxwiz::PipelineRuntimeSupportMode mode) {
    return mode == cyxwiz::PipelineRuntimeSupportMode::OperatorBacked ||
           mode == cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor;
}

int RuntimeOwnerCount(const cyxwiz::PipelineRuntimeSupport& support) {
    int owners = 0;
    if (support.implementation_owner ==
        cyxwiz::PipelineRuntimeImplementationOwner::PipelineOperatorFactory) {
        ++owners;
    }
    if (support.implementation_owner ==
        cyxwiz::PipelineRuntimeImplementationOwner::PipelineExecutor) {
        ++owners;
    }
    if (support.implementation_owner ==
        cyxwiz::PipelineRuntimeImplementationOwner::None) {
        ++owners;
    }
    return owners;
}

void CheckRuntimeModeOwnerCompatibility(
    const cyxwiz::PipelineRuntimeSupport& support,
    const std::string& context) {
    switch (support.mode) {
    case cyxwiz::PipelineRuntimeSupportMode::OperatorBacked:
        Check(support.implementation_owner ==
                  cyxwiz::PipelineRuntimeImplementationOwner::
                      PipelineOperatorFactory,
              "operator-backed runtime should be owned by "
              "PipelineOperatorFactory: " +
                  context);
        return;
    case cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor:
        Check(support.implementation_owner ==
                  cyxwiz::PipelineRuntimeImplementationOwner::PipelineExecutor,
              "legacy runtime should be owned by PipelineExecutor: " +
                  context);
        return;
    case cyxwiz::PipelineRuntimeSupportMode::FailClosed:
        Check(support.implementation_owner ==
                  cyxwiz::PipelineRuntimeImplementationOwner::None,
              "fail-closed runtime should not have an execution owner: " +
                  context);
        return;
    case cyxwiz::PipelineRuntimeSupportMode::Unknown:
        Check(support.implementation_owner ==
                  cyxwiz::PipelineRuntimeImplementationOwner::Unknown,
              "unknown runtime should keep owner unknown: " + context);
        return;
    }
}

void CheckRuntimeOwnerContract(
    const cyxwiz::PipelineRuntimeSupport& support,
    cyxwiz::PipelineRuntimeSupportMode expected_mode,
    cyxwiz::PipelineRuntimeImplementationOwner expected_owner,
    const std::string& context) {
    Check(support.mode == expected_mode,
          "runtime support mode drift: " + context);
    Check(support.implementation_owner == expected_owner,
          "runtime implementation owner drift: " + context);
    Check(RuntimeOwnerCount(support) == 1,
          "runtime support should resolve exactly one implementation owner: " +
              context);
    Check(support.implementation_owner !=
              cyxwiz::PipelineRuntimeImplementationOwner::Unknown,
          "runtime support should not leave owner unknown: " + context);
    CheckRuntimeModeOwnerCompatibility(support, context);
}

bool IsSupportedPropertiesParameterType(const std::string& type) {
    static const std::set<std::string> supported = {
        "bool",
        "channels",
        "column",
        "directory",
        "dropdown",
        "enum",
        "file",
        "fixed",
        "float",
        "folder",
        "int",
        "kernel",
        "multiline",
        "password",
        "string",
        "text",
    };
    return supported.find(type) != supported.end();
}

std::optional<gui::NodeType> ResolveMetadataNodeTypeForRuntimeName(
    const char* legacy_type_name) {
    if (!legacy_type_name) {
        return std::nullopt;
    }
    const auto support =
        cyxwiz::ResolvePipelineRuntimeSupport(legacy_type_name);
    if (support.metadata_node_type.has_value()) {
        return support.metadata_node_type;
    }
    return support.node_type;
}

bool ShouldAuditRuntimeParametersAgainstMetadata(
    cyxwiz::NodeMetadataRegistry& metadata,
    const char* legacy_type_name,
    const cyxwiz::NodeMetadata*& out_meta,
    bool metadata_renderer_only = true) {
    if (const auto* alias =
            cyxwiz::ResolvePipelineLegacyAliasDecision(
                legacy_type_name ? legacy_type_name : "")) {
        if (alias->decision ==
            cyxwiz::PipelineLegacyAliasDecision::HiddenCompatibilityAlias) {
            out_meta = nullptr;
            return false;
        }
    }

    const auto node_type = ResolveMetadataNodeTypeForRuntimeName(legacy_type_name);
    if (!node_type.has_value()) {
        out_meta = nullptr;
        return false;
    }

    out_meta = metadata.GetMetadata(*node_type);
    if (!out_meta || out_meta->status != cyxwiz::NodeImplementationStatus::Implemented) {
        return false;
    }

    return !metadata_renderer_only ||
           gui::properties_contract::ClassifyPanelContractPath(
               out_meta->type, out_meta) ==
               gui::properties_contract::PanelContractPath::MetadataRenderer;
}

// Parameter names say what they are; "C" is allowed as scikit-learn's own
// name for inverse regularisation (Logistic Regression, SVM).
bool IsDescriptiveParameterName(const std::string& name) {
    return name.size() > 1 || name == "C";
}

void CheckMetadataHasRuntimeParameter(
    cyxwiz::NodeMetadataRegistry& metadata,
    const char* legacy_type_name,
    const char* parameter_name,
    const char* capability_kind,
    bool metadata_renderer_only = true) {
    Check(parameter_name != nullptr && IsDescriptiveParameterName(parameter_name),
          std::string("runtime parameter name is too weak: ") +
              (legacy_type_name ? legacy_type_name : "(null)"));

    const cyxwiz::NodeMetadata* meta = nullptr;
    if (!ShouldAuditRuntimeParametersAgainstMetadata(
            metadata, legacy_type_name, meta, metadata_renderer_only)) {
        return;
    }

    Check(HasParameter(meta, parameter_name),
          std::string("metadata-rendered node is missing ") +
              capability_kind + " runtime parameter " +
              legacy_type_name + "." + parameter_name +
              " in " + TypeId(meta->type));
    const auto* parameter = FindParameter(meta, parameter_name);
    Check(parameter == nullptr ||
              parameter->consumption ==
                  cyxwiz::ParameterConsumption::Runtime,
          std::string("runtime capability points at a UI-only parameter: ") +
              legacy_type_name + "." + parameter_name);
}

bool IsBoolAllowedValues(const std::vector<const char*>& values) {
    return values.size() == 2 &&
           std::find(values.begin(), values.end(), std::string("true")) !=
               values.end() &&
           std::find(values.begin(), values.end(), std::string("false")) !=
               values.end();
}

bool IsMetadataEnumType(const std::string& type) {
    return type == "enum" || type == "dropdown";
}

bool IsCommaSeparatedIntegerMetadataType(const std::string& type) {
    return type == "string" || type == "text" || type == "multiline";
}

void CheckMetadataAllowedParameterShape(
    cyxwiz::NodeMetadataRegistry& metadata,
    const cyxwiz::PipelineAllowedParameterValuesRuntimeCapability& capability) {
    CheckMetadataHasRuntimeParameter(
        metadata,
        capability.legacy_type_name,
        capability.parameter_name,
        "allowed-value");

    const cyxwiz::NodeMetadata* meta = nullptr;
    if (!ShouldAuditRuntimeParametersAgainstMetadata(
            metadata, capability.legacy_type_name, meta)) {
        return;
    }

    const auto* param = FindParameter(meta, capability.parameter_name);
    Check(param != nullptr,
          std::string("metadata-rendered node is missing allowed-value "
                      "runtime parameter ") +
              capability.legacy_type_name + "." + capability.parameter_name);

    const bool bool_values = IsBoolAllowedValues(capability.allowed_values);
    if (bool_values && param->type == "bool") {
        Check(param->default_value.empty() ||
                  param->default_value == capability.default_value,
              std::string("metadata bool default drifts from runtime: ") +
                  capability.legacy_type_name + "." +
                  capability.parameter_name);
        return;
    }

    Check(IsMetadataEnumType(param->type),
          std::string("runtime allowed-value parameter should render as enum "
                      "or bool: ") +
              capability.legacy_type_name + "." + capability.parameter_name +
              " metadata type " + param->type);
    std::set<std::string> runtime_values;
    for (const char* value : capability.allowed_values) {
        Check(value != nullptr && runtime_values.insert(value).second,
              std::string("runtime allowed-value capability has a null or "
                          "duplicate value: ") +
                  capability.legacy_type_name + "." +
                  capability.parameter_name);
        Check(ContainsString(param->enum_values, value),
              std::string("metadata enum is missing runtime allowed value: ") +
                  capability.legacy_type_name + "." +
                  capability.parameter_name + "=" + (value ? value : "(null)"));
    }
    Check(param->enum_values.size() == runtime_values.size(),
          std::string("metadata enum advertises values not accepted by "
                      "runtime: ") +
              capability.legacy_type_name + "." +
              capability.parameter_name);
    Check(param->default_value.empty() ||
              param->default_value == capability.default_value,
          std::string("metadata enum default drifts from runtime: ") +
              capability.legacy_type_name + "." + capability.parameter_name +
              " metadata=" + param->default_value +
              " runtime=" +
              (capability.default_value ? capability.default_value : "(null)"));
}

void CheckMetadataIntegerParameterShape(
    cyxwiz::NodeMetadataRegistry& metadata,
    const cyxwiz::PipelineIntegerParameterRuntimeCapability& capability) {
    CheckMetadataHasRuntimeParameter(
        metadata,
        capability.legacy_type_name,
        capability.parameter_name,
        "integer");

    const cyxwiz::NodeMetadata* meta = nullptr;
    if (!ShouldAuditRuntimeParametersAgainstMetadata(
            metadata, capability.legacy_type_name, meta)) {
        return;
    }

    const auto* param = FindParameter(meta, capability.parameter_name);
    Check(param != nullptr,
          std::string("metadata-rendered node is missing integer runtime "
                      "parameter ") +
              capability.legacy_type_name + "." + capability.parameter_name);
    const bool type_matches = capability.comma_separated
                                  ? IsCommaSeparatedIntegerMetadataType(
                                        param->type)
                                  : param->type == "int";
    Check(type_matches,
          std::string("metadata integer parameter has wrong renderer type: ") +
              capability.legacy_type_name + "." + capability.parameter_name +
              " metadata type " + param->type);

    if (!capability.comma_separated && !param->default_value.empty()) {
        try {
            std::size_t consumed = 0;
            const int64_t default_value =
                std::stoll(param->default_value, &consumed);
            Check(consumed == param->default_value.size(),
                  std::string("metadata integer default is not strict: ") +
                      capability.legacy_type_name + "." +
                      capability.parameter_name);
            Check(default_value >= capability.minimum,
                  std::string("metadata integer default is below the runtime "
                              "minimum: ") +
                      capability.legacy_type_name + "." +
                      capability.parameter_name);
            Check(std::find(capability.forbidden_values.begin(),
                            capability.forbidden_values.end(),
                            default_value) ==
                      capability.forbidden_values.end(),
                  std::string("metadata integer default is runtime-forbidden: ") +
                      capability.legacy_type_name + "." +
                      capability.parameter_name);
        } catch (const std::exception&) {
            Check(false,
                  std::string("metadata integer default cannot be parsed: ") +
                      capability.legacy_type_name + "." +
                      capability.parameter_name + "=" +
                      param->default_value);
        }
    }
}

void CheckMetadataFloatParameterShape(
    cyxwiz::NodeMetadataRegistry& metadata,
    const cyxwiz::PipelineFloatParameterRuntimeCapability& capability) {
    CheckMetadataHasRuntimeParameter(
        metadata,
        capability.legacy_type_name,
        capability.parameter_name,
        "float");

    const cyxwiz::NodeMetadata* meta = nullptr;
    if (!ShouldAuditRuntimeParametersAgainstMetadata(
            metadata, capability.legacy_type_name, meta)) {
        return;
    }

    const auto* param = FindParameter(meta, capability.parameter_name);
    Check(param != nullptr,
          std::string("metadata-rendered node is missing float runtime "
                      "parameter ") +
              capability.legacy_type_name + "." + capability.parameter_name);
    Check(param->type == "float",
          std::string("metadata float parameter has wrong renderer type: ") +
              capability.legacy_type_name + "." + capability.parameter_name +
              " metadata type " + param->type);

    if (!param->default_value.empty()) {
        try {
            std::size_t consumed = 0;
            const double default_value =
                std::stod(param->default_value, &consumed);
            Check(consumed == param->default_value.size() &&
                      std::isfinite(default_value),
                  std::string("metadata float default is not a finite strict "
                              "number: ") +
                      capability.legacy_type_name + "." +
                      capability.parameter_name);
            if (capability.minimum.has_value()) {
                const bool valid_minimum = capability.minimum_inclusive
                                               ? default_value >= *capability.minimum
                                               : default_value > *capability.minimum;
                Check(valid_minimum,
                      std::string("metadata float default violates the runtime "
                                  "minimum: ") +
                          capability.legacy_type_name + "." +
                          capability.parameter_name);
            }
            if (capability.maximum.has_value()) {
                const bool valid_maximum = capability.maximum_inclusive
                                               ? default_value <= *capability.maximum
                                               : default_value < *capability.maximum;
                Check(valid_maximum,
                      std::string("metadata float default violates the runtime "
                                  "maximum: ") +
                          capability.legacy_type_name + "." +
                          capability.parameter_name);
            }
        } catch (const std::exception&) {
            Check(false,
                  std::string("metadata float default cannot be parsed: ") +
                      capability.legacy_type_name + "." +
                      capability.parameter_name + "=" +
                      param->default_value);
        }
    }
}

void CheckPropertyTruthInventory(cyxwiz::NodeMetadataRegistry& metadata) {
    const auto& specialized =
        gui::properties_truth::SpecializedTruthCoverageNodeTypes();
    Check(!specialized.empty(),
          "the specialized truth coverage inventory should not be empty");

    for (const auto type : specialized) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr,
              "specialized truth coverage should map to registered metadata: " +
                  TypeId(type));
        Check(meta->status == cyxwiz::NodeImplementationStatus::Implemented,
              "specialized truth coverage should only claim implemented nodes: " +
                  TypeId(type));
    }

    std::vector<std::string> implemented_nodes_missing_contract;
    std::vector<std::string> implemented_params_with_bad_schema;
    std::size_t dialog_only_count = 0;
    std::size_t custom_editor_count = 0;
    std::size_t metadata_rendered_count = 0;
    std::size_t custom_fallback_count = 0;
    std::size_t ui_only_parameter_count = 0;
    std::set<std::string> ui_only_parameters;
    const std::vector<std::string> generated_help_prefixes = {
        "Product support:",
        "Runtime support:",
        "Training backend support:",
        "Training role:",
        "Task guidance:",
        "Workflow lane:",
    };

    const auto all_metadata = metadata.GetAllMetadata();
    for (const auto* meta : all_metadata) {
        if (!meta) continue;

        for (const auto& prefix : generated_help_prefixes) {
            Check(meta->help_text.find(prefix) == std::string::npos,
                  "authored help must not contain generated support text: " +
                      meta->name + " -> " + prefix);
        }

        std::set<std::string> param_names;
        const auto panel_path =
            gui::properties_contract::ClassifyPanelContractPath(
                meta->type, meta);
        for (const auto& param : meta->parameters) {
            if (param.name.empty() ||
                !param_names.insert(param.name).second ||
                !IsSupportedPropertiesParameterType(param.type)) {
                implemented_params_with_bad_schema.push_back(
                    meta->name + "(" + TypeId(meta->type) + "):" +
                    param.name + ":" + param.type);
            }
            if (param.consumption ==
                cyxwiz::ParameterConsumption::UiOnly) {
                ++ui_only_parameter_count;
                ui_only_parameters.insert(
                    TypeId(meta->type) + "." + param.name);
                Check(!param.required,
                      "UI-only parameter must not be runtime-required: " +
                          TypeId(meta->type) + "." + param.name);
                Check(panel_path ==
                          gui::properties_contract::PanelContractPath::DialogOnly ||
                          panel_path ==
                              gui::properties_contract::PanelContractPath::CustomEditor,
                      "UI-only parameter requires an explicit dialog/custom owner: " +
                          TypeId(meta->type) + "." + param.name);
            }
        }

        if (meta->status != cyxwiz::NodeImplementationStatus::Implemented) {
            continue;
        }

        switch (panel_path) {
            case gui::properties_contract::PanelContractPath::DialogOnly:
                ++dialog_only_count;
                Check(gui::properties_contract::IsDialogOnlyPropertiesNode(meta),
                      "dialog-only property path should be explicit: " +
                          TypeId(meta->type));
                break;
            case gui::properties_contract::PanelContractPath::CustomEditor:
                ++custom_editor_count;
                Check(gui::properties_contract::IsCustomPropertiesNode(meta),
                      "custom property path should be explicit: " +
                          TypeId(meta->type));
                break;
            case gui::properties_contract::PanelContractPath::MetadataRenderer:
                ++metadata_rendered_count;
                Check(!meta->parameters.empty(),
                      "metadata-rendered property path requires parameters: " +
                          TypeId(meta->type));
                break;
            case gui::properties_contract::PanelContractPath::CustomFallbackEditor:
                ++custom_fallback_count;
                break;
        }

        const bool has_contract_anchor =
            !meta->parameters.empty() ||
            !meta->inputs.empty() ||
            !meta->outputs.empty() ||
            !meta->support_axes.empty() ||
            gui::properties_truth::HasSpecializedTruthCoverage(meta->type);
        if (!has_contract_anchor) {
            implemented_nodes_missing_contract.push_back(
                meta->name + "(" + TypeId(meta->type) + ")");
        }
    }

    Check(all_metadata.size() == metadata.GetNodeCount(),
          "property truth inventory should visit every metadata node");
    Check(implemented_params_with_bad_schema.empty(),
          "implemented metadata parameters should use unique names and "
          "properties-supported types; first bad entry: " +
              (implemented_params_with_bad_schema.empty()
                   ? std::string()
                   : implemented_params_with_bad_schema.front()));
    Check(implemented_nodes_missing_contract.empty(),
          "implemented metadata nodes should expose at least one property "
          "contract anchor; first missing node: " +
              (implemented_nodes_missing_contract.empty()
                   ? std::string()
                   : implemented_nodes_missing_contract.front()));
    Check(dialog_only_count > 0,
          "property inventory should classify dialog-only nodes");
    Check(custom_editor_count > 0,
          "property inventory should classify custom-editor nodes");
    Check(metadata_rendered_count > 0,
          "property inventory should classify metadata-rendered nodes");
    Check(custom_fallback_count > 0,
          "property inventory should classify custom fallback nodes");
    Check(ui_only_parameter_count > 0,
          "property inventory should contain explicit UI-only parameters");
    const std::set<std::string> expected_ui_only_parameters = {
        TypeId(gui::NodeType::DataInput) + ".configured",
        TypeId(gui::NodeType::DataOutput) + ".configured",
        TypeId(gui::NodeType::DataConvert) + ".configured",
        TypeId(gui::NodeType::DataConvert) + ".status",
        TypeId(gui::NodeType::DataConvert) + ".rows_written",
        TypeId(gui::NodeType::Embedding) + ".init_mode",
        TypeId(gui::NodeType::Embedding) + ".output_weights_file",
        TypeId(gui::NodeType::TextTokenizer) + ".source_csv",
        TypeId(gui::NodeType::SignalScope) + ".window_size",
        TypeId(gui::NodeType::SignalScope) + ".auto_scale",
        // The analysis the dialog last made; training judges the cached
        // analysis for the current images (TOFIX140).
        TypeId(gui::NodeType::QualityAnalyzer) + ".analysis_key",
    };
    Check(ui_only_parameters == expected_ui_only_parameters,
          "UI-only parameter exceptions changed without an ownership audit");

    const std::vector<gui::NodeType> expected_specialized = {
        gui::NodeType::DataInput,
        gui::NodeType::DataOutput,
        gui::NodeType::DataConvert,
        gui::NodeType::DeployToNodeEditorNode,
        gui::NodeType::DataLoader,
        gui::NodeType::DataProfiler,
        gui::NodeType::StandardScaler,
        gui::NodeType::MinMaxScaler,
        gui::NodeType::RobustScaler,
        gui::NodeType::LabelEncoder,
        gui::NodeType::OrdinalEncoder,
        gui::NodeType::TargetEncoder,
        gui::NodeType::OutlierDetector,
        gui::NodeType::TFIDFVectorizer,
        gui::NodeType::CountVectorizer,
        gui::NodeType::TextTokenizer,
        gui::NodeType::RegressionMetricsNode,
        gui::NodeType::ClassificationMetricsNode,
        gui::NodeType::ConfusionMatrixNode,
        gui::NodeType::ROCCurveNode,
        gui::NodeType::PRCurveNode,
        gui::NodeType::Dense,
        gui::NodeType::TimeDistributed,
        gui::NodeType::Dropout,
        gui::NodeType::BatchNorm,
        gui::NodeType::LayerNorm,
        gui::NodeType::ReLU,
        gui::NodeType::Sigmoid,
        gui::NodeType::Softmax,
        gui::NodeType::GELU,
        gui::NodeType::Tanh,
        gui::NodeType::LeakyReLU,
        gui::NodeType::Flatten,
        gui::NodeType::Reshape,
        gui::NodeType::View,
        gui::NodeType::Permute,
        gui::NodeType::Squeeze,
        gui::NodeType::Unsqueeze,
        gui::NodeType::LSTM,
        gui::NodeType::GRU,
        gui::NodeType::RNN,
        gui::NodeType::NERSequenceBuilder,
        gui::NodeType::TokenVocabulary,
        gui::NodeType::POSVocabulary,
        gui::NodeType::NERTagVocabulary,
        gui::NodeType::SequenceTagOutput,
        gui::NodeType::MSELoss,
        gui::NodeType::FocalLoss,
        gui::NodeType::BCELoss,
        gui::NodeType::BCEWithLogits,
        gui::NodeType::L1Loss,
        gui::NodeType::SmoothL1Loss,
        gui::NodeType::HuberLoss,
        gui::NodeType::NLLLoss,
        gui::NodeType::PreferencePairLoss,
        gui::NodeType::CoxLoss,
        gui::NodeType::SISDRLoss,
        gui::NodeType::MultiResolutionStftLoss,
        gui::NodeType::SoftDiceLoss,
        gui::NodeType::TverskyLoss,
        gui::NodeType::JaccardLoss,
        gui::NodeType::Output,
        gui::NodeType::CrossEntropyLoss,
        gui::NodeType::ExportCSV,
        gui::NodeType::ExportParquet,
        gui::NodeType::ExportJSON,
        gui::NodeType::TreeModelPredictor,
    };
    for (const auto type : kOptimizerTypes) {
        Check(ContainsNodeType(specialized, type), "optimizer should expose its settings: " + TypeId(type));
    }
    for (const auto type : expected_specialized) {
        Check(ContainsNodeType(specialized, type),
              "the baseline specialized coverage misses node: " +
                  TypeId(type));
    }

    const std::vector<gui::NodeType> representative_metadata_contracts = {
        gui::NodeType::StandardScaler,
        gui::NodeType::MinMaxScaler,
        gui::NodeType::Dense,
        gui::NodeType::Adam,
        gui::NodeType::MSELoss,
        gui::NodeType::ExportCSV,
        gui::NodeType::DataValidator,
    };
    for (const auto type : representative_metadata_contracts) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr,
              "representative property contract metadata missing: " +
                  TypeId(type));
        Check(!meta->parameters.empty() || !meta->support_axes.empty(),
              "representative property contract should expose metadata "
              "parameters or support truth: " +
                  TypeId(type));
    }

    Check(gui::properties_contract::ClassifyPanelContractPath(
              gui::NodeType::DataInput,
              metadata.GetMetadata(gui::NodeType::DataInput)) ==
              gui::properties_contract::PanelContractPath::DialogOnly,
          "DataInput should stay dialog-only in the side panel");
    Check(gui::properties_contract::ClassifyPanelContractPath(
              gui::NodeType::NERSequenceBuilder,
              metadata.GetMetadata(gui::NodeType::NERSequenceBuilder)) ==
              gui::properties_contract::PanelContractPath::CustomEditor,
          "NERSequenceBuilder should use the custom sequence editor");
    Check(gui::properties_contract::ClassifyPanelContractPath(
              gui::NodeType::SignalScope,
              metadata.GetMetadata(gui::NodeType::SignalScope)) ==
              gui::properties_contract::PanelContractPath::CustomEditor,
          "SignalScope should reach its live custom editor");
    Check(gui::properties_contract::ClassifyPanelContractPath(
              gui::NodeType::DataLoader,
              metadata.GetMetadata(gui::NodeType::DataLoader)) ==
              gui::properties_contract::PanelContractPath::MetadataRenderer,
          "DataLoader should expose metadata-rendered quick parameters");

    const auto* data_loader = metadata.GetMetadata(gui::NodeType::DataLoader);
    Check(data_loader != nullptr,
          "DataLoader must be registered in the modern node catalog");
    const auto* grad_accum_steps =
        FindParameter(data_loader, "grad_accum_steps");
    Check(grad_accum_steps != nullptr,
          "DataLoader must expose gradient accumulation in Properties metadata");
    Check(grad_accum_steps->type == "int" &&
              grad_accum_steps->default_value == "1" &&
              grad_accum_steps->validation == "1-100000",
          "DataLoader Properties metadata must expose the canonical gradient accumulation contract");
    Check(HasInputType(data_loader, "Partitions", gui::PinType::Dataset),
          "DataLoader must consume the resolved Dataset partition contract");
    Check(!HasInputType(data_loader, "Data", gui::PinType::Tensor) &&
              !HasInputType(data_loader, "Labels", gui::PinType::Labels),
          "DataLoader metadata must not expose legacy raw Tensor/Labels inputs");
    Check(HasOutputType(data_loader, "Data", gui::PinType::Tensor) &&
              HasOutputType(data_loader, "Labels", gui::PinType::Labels),
          "DataLoader must expose model-facing batched Data/Labels outputs");
    Check(!HasParameter(data_loader, "pin_memory"),
          "unsupported pin_memory must remain legacy-load truth, not a new-node control");
    Check(gui::properties_contract::ClassifyPanelContractPath(
              gui::NodeType::ReLU,
              metadata.GetMetadata(gui::NodeType::ReLU)) ==
              gui::properties_contract::PanelContractPath::CustomFallbackEditor,
          "parameterless implemented nodes should route to fallback properties");

    const auto* data_split = metadata.GetMetadata(gui::NodeType::DataSplit);
    Check(data_split != nullptr,
          "DataSplit must be registered in the modern node catalog");
    Check(data_split->status == cyxwiz::NodeImplementationStatus::Implemented,
          "DataSplit must remain addable rather than a template entry");
    Check(HasInputType(data_split, "Training Dataset", gui::PinType::Dataset) &&
              HasInputType(data_split, "Validation Dataset", gui::PinType::Dataset) &&
              HasInputType(data_split, "Test Dataset", gui::PinType::Dataset),
          "DataSplit must expose Dataset-oriented role inputs");
    Check(HasOutputType(data_split, "Partitions", gui::PinType::Dataset),
          "DataSplit must expose one resolved partition-set output");
    Check(HasParameter(data_split, "train_ratio") &&
              HasParameter(data_split, "val_ratio") &&
              HasParameter(data_split, "test_ratio") &&
              HasParameter(data_split, "stratified") &&
              HasParameter(data_split, "seed"),
          "DataSplit metadata must match its configuration dialog");
    Check(SearchContainsType(metadata, "data split", gui::NodeType::DataSplit),
          "DataSplit must be discoverable by the modern node search");
    const std::vector<gui::NodeType> expected_supported_catalog_nodes = {
        gui::NodeType::TransformerEncoder,
        gui::NodeType::TransformerDecoder,
        gui::NodeType::CyxTransformerDecoder,  // TOFIX124
        gui::NodeType::PositionalEncoding,
        gui::NodeType::ELU,
        gui::NodeType::Swish,
        gui::NodeType::Mish,
        gui::NodeType::Hardswish,
        gui::NodeType::Hardsigmoid,
        gui::NodeType::ReLU6,
        gui::NodeType::Resize,  // TOFIX140 A1: the image input shape comes from it
        gui::NodeType::PReLU,   // TOFIX140 A2
        gui::NodeType::SELU,    // TOFIX140 A2
    };
    for (const auto type : expected_supported_catalog_nodes) {
        const auto* supported = metadata.GetMetadata(type);
        Check(supported != nullptr,
              "supported catalog node must be discoverable: " + TypeId(type));
        Check(supported->status == cyxwiz::NodeImplementationStatus::Implemented,
              "supported catalog node must not be downgraded to a preview: " + TypeId(type));
        Check(SearchContainsType(metadata, supported->name, type),
              "supported catalog node must be searchable: " + TypeId(type));
    }

    const std::vector<gui::NodeType> expected_catalog_previews = {
        gui::NodeType::PluginCustom,
    };
    for (const auto type : expected_catalog_previews) {
        const auto* preview = metadata.GetMetadata(type);
        Check(preview != nullptr,
              "known catalog preview must be discoverable: " + TypeId(type));
        Check(preview->status == cyxwiz::NodeImplementationStatus::Template,
              "known catalog preview must be visibly unavailable: " + TypeId(type));
        Check(SearchContainsType(metadata, preview->name, type),
              "known catalog preview must be searchable: " + TypeId(type));
    }
    const auto* adam = metadata.GetMetadata(gui::NodeType::Adam);
    Check(adam != nullptr, "Adam metadata should exist");
    Check(HasParameter(adam, "learning_rate"),
          "Adam metadata should expose canonical learning_rate");
    Check(!HasParameter(adam, "lr"),
          "Adam metadata should not expose legacy lr as editable");
    const auto* sgd = metadata.GetMetadata(gui::NodeType::SGD);
    Check(sgd != nullptr, "SGD metadata should exist");
    Check(HasParameter(sgd, "learning_rate"),
          "SGD metadata should expose canonical learning_rate");
    Check(!HasParameter(sgd, "lr"),
          "SGD metadata should not expose legacy lr as editable");
    Check(HasParameter(sgd, "momentum"),
          "SGD metadata should expose runtime-consumed momentum");
    const auto* adamw = metadata.GetMetadata(gui::NodeType::AdamW);
    Check(adamw != nullptr, "AdamW metadata should exist");
    Check(HasParameter(adamw, "weight_decay"),
          "AdamW metadata should expose runtime-consumed weight_decay");
    const auto* batch_norm = metadata.GetMetadata(gui::NodeType::BatchNorm);
    Check(batch_norm != nullptr, "BatchNorm metadata should exist");
    Check(HasParameter(batch_norm, "eps"),
          "BatchNorm metadata should expose compiler-consumed eps");
    Check(!HasParameter(batch_norm, "epsilon"),
          "BatchNorm metadata should not expose legacy epsilon as editable");
    const auto* dense = metadata.GetMetadata(gui::NodeType::Dense);
    Check(dense != nullptr, "Dense metadata should exist");
    Check(!HasParameter(dense, "activation"),
          "Dense metadata should not expose inline activation because "
          "ModelBuilder requires explicit activation nodes");
    const auto* text_clean = metadata.GetMetadata(gui::NodeType::TextCleanNode);
    Check(text_clean != nullptr &&
              !HasParameter(text_clean, "remove_stopwords"),
          "unsupported stopword removal must not be advertised on new Text Clean nodes");

    for (const auto& capability :
         cyxwiz::GetPipelineRequiredParameterRuntimeCapabilities()) {
        for (const char* parameter : capability.required_parameters) {
            CheckMetadataHasRuntimeParameter(
                metadata,
                capability.legacy_type_name,
                parameter,
                "required",
                false);
        }
    }

    for (const auto& capability :
         cyxwiz::GetPipelineAllowedParameterValuesRuntimeCapabilities()) {
        CheckMetadataAllowedParameterShape(metadata, capability);
    }

    for (const auto& capability :
         cyxwiz::GetPipelineIntegerParameterRuntimeCapabilities()) {
        CheckMetadataIntegerParameterShape(metadata, capability);
    }

    for (const auto& capability :
         cyxwiz::GetPipelineFloatParameterRuntimeCapabilities()) {
        CheckMetadataFloatParameterShape(metadata, capability);
    }
}

void CheckMultiHeadAttentionReferenceContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    const auto* meta = metadata.GetMetadata(gui::NodeType::MultiHeadAttention);
    Check(meta != nullptr, "MultiHeadAttention metadata should exist");
    Check(meta->status == cyxwiz::NodeImplementationStatus::Implemented,
          "MultiHeadAttention should remain implemented self-attention");

    Check(HasInput(meta, "Query", true),
          "MultiHeadAttention should require one Query sequence input");
    Check(HasInput(meta, "Key", false),
          "MultiHeadAttention should expose reserved optional Key input");
    Check(HasInput(meta, "Value", false),
          "MultiHeadAttention should expose reserved optional Value input");
    Check(HasInput(meta, "Mask", false),
          "MultiHeadAttention should expose reserved optional Mask input");
    Check(HasOutputType(meta, "Output", gui::PinType::Tensor),
          "MultiHeadAttention should expose its runtime tensor output");
    Check(!HasOutputType(meta, "Attn Weights", gui::PinType::Tensor),
          "MultiHeadAttention must not advertise unmaterialized attention "
          "weights");

    Check(ParameterMatches(meta, "embed_dim", "int", "512"),
          "MultiHeadAttention embed_dim contract should match new-node defaults");
    Check(ParameterMatches(meta, "num_heads", "int", "8"),
          "MultiHeadAttention num_heads contract should match new-node defaults");
    Check(ParameterMatches(meta, "dropout", "float", "0.0"),
          "MultiHeadAttention dropout contract should match ModelBuilder input");
    Check(ParameterMatches(meta, "use_bias", "bool", "true"),
          "MultiHeadAttention use_bias contract should match ModelBuilder input");
    Check(!HasParameter(meta, "batch_first"),
          "MultiHeadAttention must not expose the unused batch_first parameter");
}

void CheckDenseReferenceContract(cyxwiz::NodeMetadataRegistry& metadata) {
    const auto* meta = metadata.GetMetadata(gui::NodeType::Dense);
    Check(meta != nullptr, "Dense metadata should exist");
    Check(meta->category == gui::NodeCategory::Layers,
          "Dense metadata should own its layer category");
    Check(HasInput(meta, "Input", true),
          "Dense metadata should require one input tensor");
    Check(HasOutputType(meta, "Output", gui::PinType::Tensor),
          "Dense metadata should expose one output tensor");
    Check(ParameterMatches(meta, "units", "int", "64"),
          "Dense metadata should own the ordinary units default");
    Check(!HasParameter(meta, "activation"),
          "Dense must require an explicit activation node");
    Check(!HasParameter(meta, "use_bias"),
          "Dense must not expose use_bias while ModelBuilder fixes bias on");
}

void CheckStandardScalerReferenceContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    const auto* meta = metadata.GetMetadata(gui::NodeType::StandardScaler);
    Check(meta != nullptr, "StandardScaler metadata should exist");
    Check(meta->category == gui::NodeCategory::Preprocessing,
          "StandardScaler metadata should own its preprocessing category");
    Check(HasInputType(meta, "Data", gui::PinType::Dataset),
          "StandardScaler should require one table input");
    Check(HasOutputType(meta, "Scaled", gui::PinType::Dataset),
          "StandardScaler should expose one scaled table output");
    Check(meta->parameters.size() == 8,
          "StandardScaler metadata should declare every operator parameter");
    Check(ParameterMatches(meta, "columns", "string", "") &&
              ParameterMatches(meta, "label_col", "string", "") &&
              ParameterMatches(meta, "exclude_columns", "string", "") &&
              ParameterMatches(meta, "with_mean", "bool", "true") &&
              ParameterMatches(meta, "with_std", "bool", "true") &&
              ParameterMatches(meta, "transform_role", "enum", "features") &&
              ParameterMatches(meta, "operation_mode", "enum", "fit_transform") &&
              ParameterMatches(meta, "state_path", "file", "") &&
              !HasParameter(meta, "save_state") && !HasParameter(meta, "state_overwrite"),
          "StandardScaler defaults should match its operator contract");
    CheckSupportAxis(meta, "Implementation Owner", "pipeline_operator_factory",
                     true, "StandardScaler");
}

void CheckTransformerFamilyReferenceContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    for (const auto type : {gui::NodeType::TransformerEncoder,
                            gui::NodeType::TransformerDecoder,
                            gui::NodeType::CyxTransformerDecoder}) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr && meta->IsImplemented(),
              "Transformer block metadata should be executable: " + TypeId(type));
        const char* expected_dropout =
            gui::IsDecoderBlockNode(type) ? "0.0" : "0.1";
        Check(ParameterMatches(meta, "d_model", "int", "512") &&
                  ParameterMatches(meta, "num_heads", "int", "8") &&
                  ParameterMatches(meta, "dim_feedforward", "int", "2048") &&
                  ParameterMatches(meta, "dropout", "float", expected_dropout) &&
                  ParameterMatches(meta, "ffn_dropout", "float", "0.0") &&
                  ParameterMatches(meta, "norm_first", "bool", "false"),
              "Transformer block metadata should expose the six consumed fields: " +
                  TypeId(type));
        Check(!HasParameter(meta, "num_layers") &&
                  !HasParameter(meta, "nhead") &&
                  !HasParameter(meta, "ff_dim") &&
                  !HasParameter(meta, "d_ff"),
              "Transformer block metadata must not expose compatibility aliases: " +
                  TypeId(type));
    }

    // The configurable block choices (tofix112) belong to the decoder only and
    // are dropdowns, so the Properties panel shows every supported value.
    const auto* decoder = metadata.GetMetadata(gui::NodeType::TransformerDecoder);
    const auto* encoder = metadata.GetMetadata(gui::NodeType::TransformerEncoder);
    const auto choices = [](const cyxwiz::NodeMetadata* meta, const std::string& name) {
        for (const auto& param : meta->parameters) {
            if (param.name == name && param.type == "enum") return param.enum_values;
        }
        return std::vector<std::string>{};
    };
    Check(choices(decoder, "norm_type") == std::vector<std::string>{"layer_norm", "rms_norm"} &&
              choices(decoder, "ffn_type") == std::vector<std::string>{"mlp", "gated"} &&
              choices(decoder, "position_encoding") == std::vector<std::string>{"external", "rope", "alibi"} &&
              choices(decoder, "ffn_activation") == cyxwiz::TransformerFfnActivations() &&
              ParameterMatches(decoder, "ffn_bias", "bool", "true") &&
              ParameterMatches(decoder, "rope_base", "float", "10000") &&
              ParameterMatches(decoder, "norm_eps", "float", "0.00001") &&
              choices(decoder, "architecture_preset") ==
                  std::vector<std::string>{"custom", "classic", "gpt2_style", "llama_style"} &&
              choices(decoder, "block_layout") == std::vector<std::string>{"sequential", "parallel"} &&
              ParameterMatches(decoder, "sandwich_norm", "bool", "false") &&
              ParameterMatches(decoder, "num_kv_heads", "int", "0") &&
              ParameterMatches(decoder, "sliding_window", "int", "0") &&
              ParameterMatches(decoder, "attn_logit_softcap", "float", "0") &&
              ParameterMatches(decoder, "residual_init_scale", "float", "1.0") &&
              ParameterMatches(decoder, "rope_fraction", "float", "1.0") &&
              ParameterMatches(decoder, "attention_bias", "bool", "true") &&
              ParameterMatches(decoder, "qk_norm", "bool", "false"),
          "TransformerDecoder should offer every block choice as a dropdown");
    // Every preset name offered by the dropdown has a definition, and back.
    for (const auto& name : choices(decoder, "architecture_preset")) {
        Check(name == "custom" || cyxwiz::TransformerArchitecturePresets().count(name) == 1,
              "architecture preset without definition: " + name);
    }
    Check(cyxwiz::TransformerArchitecturePresets().size() + 1 ==
              choices(decoder, "architecture_preset").size(),
          "every preset definition should be offered in the dropdown");
    for (const auto* name : {"norm_type", "ffn_type", "ffn_activation", "ffn_bias",
                             "position_encoding", "rope_base", "norm_eps",
                             "attention_bias", "qk_norm", "architecture_preset", "rope_fraction",
                             "block_layout", "sandwich_norm", "num_kv_heads", "sliding_window",
                             "attn_logit_softcap", "residual_init_scale"}) {
        Check(!HasParameter(encoder, name),
              std::string("TransformerEncoder rejects block choices and must not offer ") + name);
    }

    {
        // Cyx Transformer Decoder (TOFIX124): every Transformer Decoder setting,
        // same names, types, defaults and order, plus Repeat and Step Signal
        // right after dim_feedforward. Only the Cyx node has those two.
        const auto* cyx = metadata.GetMetadata(gui::NodeType::CyxTransformerDecoder);
        Check(cyx != nullptr && cyx->name == "Cyx Transformer Decoder",
              "Cyx Transformer Decoder should be registered under its name");
        Check(ParameterMatches(cyx, "repeat", "int", "1") &&
                  choices(cyx, "step_signal") ==
                      std::vector<std::string>{"none", "step_embedding", "input_injection"},
              "Cyx Transformer Decoder should offer repeat and step_signal");
        std::vector<std::string> cyx_names;
        for (const auto& param : cyx->parameters) {
            if (param.name == "repeat" || param.name == "step_signal") continue;
            cyx_names.push_back(param.name);
            bool same = false;
            for (const auto& plain : decoder->parameters) {
                same = same || (plain.name == param.name && plain.type == param.type &&
                                plain.default_value == param.default_value &&
                                plain.enum_values == param.enum_values);
            }
            Check(same, "Cyx Transformer Decoder parameter should equal the decoder's: " + param.name);
        }
        std::vector<std::string> decoder_names;
        for (const auto& param : decoder->parameters) decoder_names.push_back(param.name);
        Check(cyx_names == decoder_names, "Cyx Transformer Decoder keeps the decoder's parameters in order");
        const auto position = [&](const std::string& name) {
            for (size_t i = 0; i < cyx->parameters.size(); ++i)
                if (cyx->parameters[i].name == name) return i;
            return cyx->parameters.size();
        };
        Check(position("repeat") == position("dim_feedforward") + 1 &&
                  position("step_signal") == position("repeat") + 1,
              "Repeat and Step Signal sit after dim_feedforward");
        for (const auto* plain : {decoder, encoder}) {
            Check(!HasParameter(plain, "repeat") && !HasParameter(plain, "step_signal"),
                  "only the Cyx Transformer Decoder offers repeat and step_signal");
        }
    }

    {
        // Preset behaviour (tofix112 phase 4): choosing fills the fields, a
        // later edit switches to custom, a hand-edited mismatch fails closed.
        using P = std::map<std::string, std::string>;
        const auto decoder_type = gui::NodeType::TransformerDecoder;
        P params{{"d_model", "8"}, {"num_heads", "2"}, {"architecture_preset", "llama_style"}};
        Check(cyxwiz::ApplyTransformerPresetEdit(decoder_type, params, "architecture_preset") &&
                  params["norm_type"] == "rms_norm" && params["ffn_type"] == "gated" &&
                  params["ffn_activation"] == "silu" && params["ffn_bias"] == "false" &&
                  params["position_encoding"] == "rope" && params["attention_bias"] == "false" &&
                  params["norm_first"] == "true" && params["qk_norm"] == "false",
              "choosing llama_style should fill every block field");
        cyxwiz::TransformerConfiguration resolved_preset;
        Check(!cyxwiz::ResolveTransformerConfiguration(decoder_type, params, resolved_preset) &&
                  resolved_preset.architecture_preset == "llama_style" && !resolved_preset.attention_bias,
              "a filled preset should resolve");
        params["qk_norm"] = "true";
        Check(cyxwiz::ApplyTransformerPresetEdit(decoder_type, params, "qk_norm") &&
                  params["architecture_preset"] == "custom",
              "editing a block field away from the preset should switch to custom");
        Check(!cyxwiz::ResolveInvalidTransformerConfigurationReason(decoder_type, params).has_value(),
              "custom with qk_norm should resolve");
        P same{{"d_model", "8"}, {"num_heads", "2"}, {"architecture_preset", "classic"}};
        Check(!cyxwiz::ApplyTransformerPresetEdit(decoder_type, same, "ffn_bias") &&
                  same["architecture_preset"] == "classic",
              "an edit that still matches the preset keeps it");
        P mismatch{{"d_model", "8"}, {"num_heads", "2"}, {"architecture_preset", "llama_style"},
                   {"norm_type", "layer_norm"}};
        Check(cyxwiz::ResolveInvalidTransformerConfigurationReason(decoder_type, mismatch).has_value(),
              "a preset that does not describe the block must fail closed");
        for (const auto* activation : {"gelu_exact", "squared_relu"}) {
            Check(!cyxwiz::ResolveInvalidTransformerConfigurationReason(
                      decoder_type, P{{"d_model", "8"}, {"num_heads", "2"}, {"ffn_activation", activation}}),
                  std::string("decoder should accept ffn_activation=") + activation);
            cyxwiz::ActivationType type;
            Check(cyxwiz::TransformerFfnActivationFromName(activation, type),
                  std::string("backend should map ffn_activation=") + activation);
        }
        for (const auto& name : cyxwiz::TransformerFfnActivations()) {
            cyxwiz::ActivationType type;
            Check(cyxwiz::TransformerFfnActivationFromName(name, type),
                  "Engine activation without backend mapping: " + name);
        }
        // Groups 2-4 policy.
        const auto invalid = [&](P params) {
            params.emplace("d_model", "16");
            params.emplace("num_heads", "4");
            return cyxwiz::ResolveInvalidTransformerConfigurationReason(decoder_type, params).has_value();
        };
        Check(!invalid({{"position_encoding", "alibi"}}), "decoder accepts alibi");
        Check(!invalid({{"position_encoding", "rope"}, {"rope_fraction", "0.5"}}), "decoder accepts partial rope");
        Check(invalid({{"position_encoding", "rope"}, {"rope_fraction", "0.25"}}),
              "rope_fraction leaving no rotary pair (head width 4) must fail");
        Check(invalid({{"rope_fraction", "0.5"}}), "rope_fraction without rope must fail");
        Check(!invalid({{"num_kv_heads", "2"}}) && !invalid({{"num_kv_heads", "1"}}), "decoder accepts GQA/MQA");
        Check(invalid({{"num_kv_heads", "3"}}), "num_kv_heads must divide num_heads");
        Check(invalid({{"block_layout", "parallel"}}), "parallel needs norm_first");
        Check(!invalid({{"block_layout", "parallel"}, {"norm_first", "true"}}), "parallel pre-norm is valid");
        Check(invalid({{"block_layout", "parallel"}, {"norm_first", "true"}, {"sandwich_norm", "true"}}),
              "parallel with sandwich must fail");
        Check(invalid({{"sandwich_norm", "true"}}), "sandwich needs norm_first");
        Check(invalid({{"sliding_window", "-1"}}) && invalid({{"attn_logit_softcap", "-1"}}) &&
                  invalid({{"residual_init_scale", "0"}}),
              "negative window/softcap and zero init scale must fail");
        P gpt2{{"d_model", "16"}, {"num_heads", "4"}, {"architecture_preset", "gpt2_style"}};
        Check(cyxwiz::ApplyTransformerPresetEdit(decoder_type, gpt2, "architecture_preset") &&
                  gpt2["ffn_activation"] == "gelu" && gpt2["norm_first"] == "true" &&
                  !invalid(gpt2),
              "gpt2_style preset should fill and resolve");
        gpt2["block_layout"] = "parallel";
        Check(cyxwiz::ApplyTransformerPresetEdit(decoder_type, gpt2, "block_layout") &&
                  gpt2["architecture_preset"] == "custom",
              "changing block_layout away from a preset switches to custom");
        // MultiHeadAttention node options.
        const auto attention_invalid = [&](P params) {
            params.emplace("embed_dim", "16");
            params.emplace("num_heads", "4");
            return cyxwiz::ResolveInvalidTransformerConfigurationReason(gui::NodeType::MultiHeadAttention, params)
                .has_value();
        };
        Check(!attention_invalid({{"causal", "true"}, {"position_encoding", "rope"}, {"qk_norm", "true"},
                                  {"num_kv_heads", "2"}}),
              "attention node accepts causal rope qk_norm gqa");
        Check(attention_invalid({{"position_encoding", "alibi"}}) &&
                  attention_invalid({{"sliding_window", "2"}}),
              "attention node alibi and sliding_window need causal");
        const auto* attention_meta = metadata.GetMetadata(gui::NodeType::MultiHeadAttention);
        Check(choices(attention_meta, "position_encoding") == std::vector<std::string>{"none", "rope", "alibi"} &&
                  ParameterMatches(attention_meta, "causal", "bool", "false"),
              "attention node should offer its options");
        P positional_params{{"d_model", "16"}, {"encoding_type", "learned"}};
        Check(!cyxwiz::ResolveInvalidTransformerConfigurationReason(gui::NodeType::PositionalEncoding,
                                                                   positional_params),
              "positional encoding accepts learned");
        positional_params["encoding_type"] = "rotary";
        Check(cyxwiz::ResolveInvalidTransformerConfigurationReason(gui::NodeType::PositionalEncoding,
                                                                  positional_params).has_value(),
              "unknown encoding_type must fail");
        for (const auto* key : {"qk_norm", "attention_bias"}) {
            Check(cyxwiz::ResolveInvalidTransformerConfigurationReason(
                      gui::NodeType::TransformerEncoder,
                      P{{"d_model", "8"}, {"num_heads", "2"}, {key, std::string(key) == "qk_norm" ? "true" : "false"}})
                      .has_value(),
                  std::string("TransformerEncoder must refuse ") + key);
        }
    }

    const auto* positional =
        metadata.GetMetadata(gui::NodeType::PositionalEncoding);
    Check(positional != nullptr && positional->IsImplemented(),
          "PositionalEncoding metadata should be executable");
    Check(ParameterMatches(positional, "d_model", "int", "512") &&
              ParameterMatches(positional, "max_sequence_length", "int", "5000") &&
              ParameterMatches(positional, "encoding_type", "enum", "sinusoidal") &&
              positional->parameters.size() == 3,
          "PositionalEncoding should expose only its three consumed fields");
    Check(!HasParameter(positional, "max_len") &&
              !HasParameter(positional, "dropout"),
          "PositionalEncoding must not expose legacy or ignored fields");

    using Parameters = std::map<std::string, std::string>;
    cyxwiz::TransformerConfiguration resolved;
    Check(!cyxwiz::ResolveTransformerConfiguration(
              gui::NodeType::TransformerEncoder,
              Parameters{{"d_model", "8"}, {"embed_dim", "8"},
                         {"num_heads", "2"}, {"nhead", "2"},
                         {"dim_feedforward", "32"}, {"ff_dim", "32"},
                         {"d_ff", "32"}, {"dropout_rate", "0.25"},
                         {"norm_first", "1"}, {"num_layers", "1"}},
              resolved),
          "equal-valued legacy transformer aliases should remain readable");
    Check(resolved.model_width == 8 && resolved.num_heads == 2 &&
              resolved.feedforward_width == 32 &&
              std::abs(resolved.dropout - 0.25f) < 1e-6f &&
              resolved.norm_first && resolved.ffn_dropout == 0.0f,
          "the shared transformer policy must resolve every accepted alias into construction values");
    for(const auto type:{gui::NodeType::TransformerEncoder,gui::NodeType::TransformerDecoder}) {
        Check(!cyxwiz::ResolveTransformerConfiguration(type,
                  Parameters{{"ffn_dropout","0.25"}},resolved) && resolved.ffn_dropout==0.25f,
              "explicit FFN hidden dropout must reach construction");
        for(const auto* invalid:{"nan","inf","-0.1","1","0.999999999"}) {
            Check(cyxwiz::ResolveInvalidTransformerConfigurationReason(type,
                      Parameters{{"ffn_dropout",invalid}}).has_value(),
                  "invalid FFN dropout must fail closed");
        }
    }
    Check(cyxwiz::ResolveInvalidTransformerConfigurationReason(
              gui::NodeType::TransformerEncoder,
              Parameters{{"d_model", "8"}, {"nhead", "3"}}).has_value(),
          "non-divisible head configurations must fail closed");
    Check(cyxwiz::ResolveInvalidTransformerConfigurationReason(
              gui::NodeType::TransformerEncoder,
              Parameters{{"d_model", "8"}, {"num_layers", "6"}}).has_value(),
          "a transformer node must not pretend to expand num_layers");
    Check(cyxwiz::ResolveInvalidTransformerConfigurationReason(
              gui::NodeType::MultiHeadAttention,
              Parameters{{"embed_dim", "8"}, {"d_model", "12"}}).has_value(),
          "conflicting attention width aliases must fail closed");
    Check(!cyxwiz::ResolveInvalidTransformerConfigurationReason(
              gui::NodeType::PositionalEncoding,
              Parameters{{"d_model", "8"}, {"max_len", "32"},
                         {"max_length", "32"}}),
          "equal-valued positional-length aliases should remain readable");
    Check(cyxwiz::ResolveInvalidTransformerConfigurationReason(
              gui::NodeType::PositionalEncoding,
              Parameters{{"max_len", "32"}, {"max_length", "64"}}).has_value(),
          "conflicting positional-length aliases must fail closed");
}

void CheckUtilityNodeFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    const auto* identity = metadata.GetMetadata(gui::NodeType::Identity);
    Check(identity != nullptr &&
              identity->status == cyxwiz::NodeImplementationStatus::Implemented,
          "Identity should remain implemented by its table operator");
    Check(identity->inputs.size() == 1 && identity->outputs.size() == 1 &&
              HasInputType(identity, "Table", gui::PinType::Dataset) &&
              HasOutputType(identity, "Table", gui::PinType::Dataset),
          "Identity should expose its real Arrow-table passthrough pins");
    Check(identity->parameters.empty(),
          "Identity should not expose parameters its operator does not consume");
    Check(!identity->help_text.empty() && cyxwiz::CanAddNodeToGraph(*identity),
          "Identity should describe and allow its operator-backed table path");
    const auto identity_runtime =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::Identity);
    Check(identity_runtime.mode ==
              cyxwiz::PipelineRuntimeSupportMode::OperatorBacked &&
              identity_runtime.implementation_owner ==
                  cyxwiz::PipelineRuntimeImplementationOwner::PipelineOperatorFactory,
          "Identity runtime truth should resolve to PipelineOperatorFactory");
    CheckSupportAxis(identity, "Implementation Owner",
                     "pipeline_operator_factory", true, "Identity");
    CheckSupportAxis(identity, "Workflow Lane",
                     "data_studio_analytics", true, "Identity");
    Check(cyxwiz::PipelineOperatorFactory::Instance().Create(
              gui::NodeType::Identity) != nullptr,
          "Identity should have a registered pipeline operator");

    const auto check_blocked =
        [&](gui::NodeType type,
            const char* legacy_name,
            std::size_t input_count,
            std::size_t output_count) {
            const auto* meta = metadata.GetMetadata(type);
            Check(meta != nullptr &&
                      meta->status == cyxwiz::NodeImplementationStatus::Template &&
                      meta->badge == "Blocked" &&
                      !cyxwiz::CanAddNodeToGraph(*meta),
                  std::string(legacy_name) +
                      " should remain a blocked compatibility contract");
            Check(meta->inputs.size() == input_count &&
                      meta->outputs.size() == output_count &&
                      !meta->help_text.empty(),
                  std::string(legacy_name) +
                      " should preserve pins and explain its missing owner");
            const auto runtime = cyxwiz::ResolvePipelineRuntimeSupport(type);
            Check(runtime.mode == cyxwiz::PipelineRuntimeSupportMode::FailClosed &&
                      runtime.implementation_owner ==
                          cyxwiz::PipelineRuntimeImplementationOwner::None,
                  std::string(legacy_name) +
                      " should resolve to an unowned fail-closed runtime");
            CheckSupportAxis(meta, "Runtime", "fail_closed", false, legacy_name);
            CheckSupportAxis(meta, "Implementation Owner", "none", false,
                             legacy_name);
            CheckSupportAxis(meta, "Support State", "blocked", false,
                             legacy_name);
            Check(cyxwiz::PipelineOperatorFactory::Instance().Create(type) == nullptr,
                  std::string(legacy_name) +
                      " must not gain a fictional pipeline operator");
        };

    check_blocked(gui::NodeType::Lambda, "Lambda", 1, 1);
    const auto* lambda = metadata.GetMetadata(gui::NodeType::Lambda);
    Check(lambda != nullptr && lambda->parameters.size() == 1 &&
              ParameterMatches(lambda, "function", "string", "lambda x: x"),
          "Lambda should preserve its historical function field only");

    check_blocked(gui::NodeType::Parameter, "Parameter", 0, 1);
    const auto* parameter = metadata.GetMetadata(gui::NodeType::Parameter);
    Check(parameter != nullptr && parameter->parameters.size() == 3 &&
              HasOutputType(parameter, "Parameter", gui::PinType::Tensor) &&
              ParameterMatches(parameter, "shape", "string", "256") &&
              ParameterMatches(parameter, "init", "enum", "xavier") &&
              ParameterMatches(parameter, "requires_grad", "bool", "true"),
          "Parameter should preserve its historical blocked saved-graph contract");
}

void CheckSimulationNodeFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    for (const auto& capability :
         cyxwiz::kBuiltInSimulationRuntimeCapabilities) {
        const auto* meta = metadata.GetMetadata(capability.node_type);
        Check(meta != nullptr &&
                  meta->status ==
                      cyxwiz::NodeImplementationStatus::Implemented &&
                  cyxwiz::CanAddNodeToGraph(*meta),
              std::string(capability.runtime_name) +
                  " should be addable in the simulation lane");
        Check(!meta->help_text.empty(),
              std::string(capability.runtime_name) +
                  " should explain its GraphExecutor contract");
        CheckSupportAxis(meta, "Workflow Lane", "simulation", true,
                         capability.runtime_name);
        CheckSupportAxis(meta, "Simulation Runtime", "supported", true,
                         capability.runtime_name);
        CheckSupportAxis(meta, "Implementation Owner", "graph_executor", true,
                         capability.runtime_name);
        CheckSupportAxis(meta, "Support State", "real", true,
                         capability.runtime_name);
        const auto pipeline =
            cyxwiz::ResolvePipelineRuntimeSupport(capability.node_type);
        Check(pipeline.mode == cyxwiz::PipelineRuntimeSupportMode::FailClosed &&
                  !pipeline.pipeline_executor_supported,
              std::string(capability.runtime_name) +
                  " should remain rejected by PipelineExecutor");
    }

    const auto* constant = metadata.GetMetadata(gui::NodeType::Constant);
    Check(constant && constant->inputs.empty() &&
              HasOutputType(constant, "Value", gui::PinType::Tensor) &&
              constant->parameters.size() == 1 &&
              ParameterMatches(constant, "value", "float", "1.0"),
          "Constant should expose only its scalar simulation value");

    const auto* slider = metadata.GetMetadata(gui::NodeType::SignalSlider);
    Check(slider && slider->inputs.empty() &&
              HasOutputType(slider, "Value", gui::PinType::Tensor) &&
              slider->parameters.size() == 3 &&
              ParameterMatches(slider, "value", "float", "0.0") &&
              ParameterMatches(slider, "min", "float", "-1.0") &&
              ParameterMatches(slider, "max", "float", "1.0"),
          "SignalSlider metadata should match live executor keys and defaults");

    const auto* sine = metadata.GetMetadata(gui::NodeType::SineWave);
    Check(sine && HasOutputType(sine, "Signal", gui::PinType::Tensor) &&
              sine->parameters.size() == 4 &&
              ParameterMatches(sine, "amplitude", "float", "1.0") &&
              ParameterMatches(sine, "frequency", "float", "1.0") &&
              ParameterMatches(sine, "phase", "float", "0.0") &&
              ParameterMatches(sine, "offset", "float", "0.0"),
          "SineWave metadata should match its complete equation");

    const auto* step = metadata.GetMetadata(gui::NodeType::StepSignal);
    Check(step && step->parameters.size() == 3 &&
              ParameterMatches(step, "step_time", "float", "1.0") &&
              ParameterMatches(step, "initial_value", "float", "0.0") &&
              ParameterMatches(step, "final_value", "float", "1.0"),
          "StepSignal metadata should match GraphExecutor parameter keys");

    const auto* ramp = metadata.GetMetadata(gui::NodeType::RampSignal);
    Check(ramp && ramp->parameters.size() == 3 &&
              ParameterMatches(ramp, "start_value", "float", "0.0") &&
              ParameterMatches(ramp, "end_value", "float", "1.0") &&
              ParameterMatches(ramp, "duration", "float", "5.0"),
          "RampSignal metadata should use duration semantics");

    const auto* scope = metadata.GetMetadata(gui::NodeType::SignalScope);
    Check(scope && scope->inputs.size() == 1 && scope->outputs.empty() &&
              HasInputType(scope, "Signal", gui::PinType::Tensor) &&
              scope->parameters.size() == 2 &&
              ParameterMatches(scope, "window_size", "int", "500") &&
              ParameterMatches(scope, "auto_scale", "bool", "true"),
          "SignalScope metadata should describe one live scalar input and its display controls");
}

void CheckDataInputDialogReferenceContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    const auto* meta = metadata.GetMetadata(gui::NodeType::DataInput);
    Check(meta != nullptr, "DataInput metadata should exist");
    Check(gui::properties_contract::ClassifyPanelContractPath(
              gui::NodeType::DataInput, meta) ==
              gui::properties_contract::PanelContractPath::DialogOnly,
          "DataInput dynamic fields should remain dialog-owned");
    Check(meta->category == gui::NodeCategory::DataSources,
          "DataInput metadata should own its data-source category");
    Check(meta->inputs.empty(), "DataInput should not expose static inputs");
    Check(HasOutputType(meta, "Dataset", gui::PinType::Dataset),
          "DataInput should expose one Dataset artifact");
    // 3 bootstrap fields, archive_member (ZIP text-source selection), and
    // column_types and column_reading (the types and the settings chosen on
    // the dialog's Columns tab).
    Check(meta->parameters.size() == 6,
          "DataInput metadata should contain only its static dialog bootstrap fields");
    Check(ParameterMatches(meta, "file_path", "file", "") &&
              ParameterMatches(meta, "file_type", "enum", "auto") &&
              ParameterMatches(meta, "archive_member", "string", "") &&
              ParameterMatches(meta, "column_types", "string", "") &&
              ParameterMatches(meta, "column_reading", "string", "") &&
              ParameterMatches(meta, "configured", "bool", "false"),
          "DataInput metadata should own its dialog bootstrap defaults");
    Check(!HasParameter(meta, "chunk_size") &&
              !HasParameter(meta, "enable_streaming"),
          "DataInput must not seed removed streaming fields");
}

// The CNN stack is a Studio layer since TOFIX140 A1: compiled, built and
// trained on [H,W,C,N] with the PyTorch fixtures of computation_truth.
void CheckSpatialLayerImplementedContract(
    cyxwiz::NodeMetadataRegistry& metadata, gui::NodeType type) {
    const auto* meta = metadata.GetMetadata(type);
    Check(meta != nullptr, "spatial layer metadata should exist: " + TypeId(type));
    Check(meta->status == cyxwiz::NodeImplementationStatus::Implemented &&
              meta->badge.empty() && cyxwiz::CanAddNodeToGraph(*meta),
          "spatial layer must be implemented and addable: " + TypeId(type));
    Check(meta->inputs.size() == 1 && meta->outputs.size() == 1 &&
              HasInputType(meta, "Input", gui::PinType::Tensor) &&
              HasOutputType(meta, "Output", gui::PinType::Tensor),
          "spatial layer keeps its one-in one-out tensor pins: " + TypeId(type));
    CheckSupportAxis(meta, "Training Backend", "allowed", true, TypeId(type));
    CheckSupportAxis(meta, "Compile", "supported", true, TypeId(type));
    CheckSupportAxis(meta, "Training", "supported", true, TypeId(type));
    CheckSupportAxis(meta, "Implementation Owner", "training_backend", true, TypeId(type));
}

void CheckConv2DReferenceContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    CheckSpatialLayerImplementedContract(metadata, gui::NodeType::Conv2D);
    const auto* meta = metadata.GetMetadata(gui::NodeType::Conv2D);
    Check(HasInputType(meta, "Input", gui::PinType::Tensor) &&
              HasOutputType(meta, "Output", gui::PinType::Tensor),
          "Conv2D metadata should preserve its saved-graph pin contract");
    Check(meta->parameters.size() == 6,
          "Conv2D metadata should expose only its preserved layer fields");
    Check(ParameterMatches(meta, "filters", "int", "32") &&
              ParameterMatches(meta, "kernel_size", "int", "3") &&
              ParameterMatches(meta, "stride", "int", "1") &&
              ParameterMatches(meta, "padding", "enum", "same") &&
              ParameterMatches(meta, "use_bias", "bool", "true"),
          "Conv2D metadata defaults should match the preserved graph contract");
    Check(!HasParameter(meta, "activation"),
          "Conv2D must not advertise an unexecuted inline activation");
}

void CheckConvolutionPoolingFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    CheckSpatialLayerImplementedContract(metadata, gui::NodeType::MaxPool2D);
    CheckSpatialLayerImplementedContract(metadata, gui::NodeType::AvgPool2D);
    CheckSpatialLayerImplementedContract(metadata, gui::NodeType::GlobalAvgPool);
    CheckSpatialLayerImplementedContract(metadata, gui::NodeType::Conv1D);
    CheckSpatialLayerImplementedContract(metadata, gui::NodeType::GlobalMaxPool);
    CheckSpatialLayerImplementedContract(metadata, gui::NodeType::AdaptiveAvgPool);
    CheckSpatialLayerImplementedContract(metadata, gui::NodeType::DepthwiseConv2D);
    CheckSpatialLayerImplementedContract(metadata, gui::NodeType::Conv3D);
    CheckSpatialLayerImplementedContract(metadata, gui::NodeType::MaxPool1D);
    CheckSpatialLayerImplementedContract(metadata, gui::NodeType::AvgPool1D);

    for (const auto type : {gui::NodeType::Conv1D,
                            gui::NodeType::Conv3D}) {
        const auto* meta = metadata.GetMetadata(type);
        // Conv1D adds dilation and groups (TOFIX251 251.10b), both 1 by
        // default so a graph saved before them computes as it did.
        const bool conv1d = type == gui::NodeType::Conv1D;
        Check(meta->parameters.size() == (conv1d ? 8u : 6u) &&
                  (!conv1d || (ParameterMatches(meta, "dilation", "int", "1") &&
                               ParameterMatches(meta, "groups", "int", "1"))) &&
                  ParameterMatches(meta, "filters", "int", "32") &&
                  ParameterMatches(meta, "kernel_size", "int", "3") &&
                  ParameterMatches(meta, "stride", "int", "1") &&
                  ParameterMatches(meta, "padding", "enum", "same") &&
                  ParameterMatches(meta, "use_bias", "bool", "true") &&
                  !HasParameter(meta, "activation"),
              "convolution contract keeps exactly its saved fields: " +
                  TypeId(type));
    }

    const auto* depthwise =
        metadata.GetMetadata(gui::NodeType::DepthwiseConv2D);
    Check(depthwise->parameters.size() == 6 &&
              ParameterMatches(depthwise, "use_bias", "bool", "true") &&
              !HasParameter(depthwise, "filters") &&
              ParameterMatches(depthwise, "kernel_size", "int", "3") &&
              ParameterMatches(depthwise, "stride", "int", "1") &&
              ParameterMatches(depthwise, "padding", "enum", "same") &&
              ParameterMatches(depthwise, "depth_multiplier", "int", "1") &&
              !HasParameter(depthwise, "activation"),
          "DepthwiseConv2D takes kernel_size/stride/padding/depth_multiplier; its channels come from the input");

    for (const auto type : {gui::NodeType::MaxPool2D,
                            gui::NodeType::AvgPool2D,
                            gui::NodeType::MaxPool1D,
                            gui::NodeType::AvgPool1D}) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta->parameters.size() == 3 &&
                  ParameterMatches(meta, "pool_size", "int", "2") &&
                  ParameterMatches(meta, "stride", "int", "2") &&
                  ParameterMatches(meta, "padding", "int", "0") &&
                  !HasParameter(meta, "kernel_size"),
              "pooling metadata must use the saved pool_size/stride/padding contract: " +
                  TypeId(type));
    }

    // Global Avg Pool's statistics: mean (as every graph saved before it) or
    // mean + std (TOFIX251 251.10a); Global Max Pool has none.
    const auto* global_avg = metadata.GetMetadata(gui::NodeType::GlobalAvgPool);
    Check(metadata.GetMetadata(gui::NodeType::GlobalMaxPool)->parameters.empty() &&
              global_avg->parameters.size() == 1 && ParameterMatches(global_avg, "statistics", "enum", "mean") &&
              global_avg->parameters.front().enum_values == std::vector<std::string>{"mean", "mean_std"} &&
              global_avg->parameters.front().enum_labels.size() == 2,
          "Global Max Pool has no parameters; Global Avg Pool has statistics, mean or mean_std (default mean)");
    const auto* adaptive = metadata.GetMetadata(gui::NodeType::AdaptiveAvgPool);
    Check(adaptive->parameters.size() == 1 &&
              ParameterMatches(adaptive, "output_size", "int", "1"),
          "AdaptiveAvgPool should preserve its output_size compatibility field");
}

void CheckBlockedUpsamplingFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    for (const auto type : {gui::NodeType::ConvTranspose2D,
                            gui::NodeType::Upsample,
                            gui::NodeType::PixelShuffle}) {
        CheckSpatialLayerImplementedContract(metadata, type);
        Check(metadata.GetMetadata(type)->category == gui::NodeCategory::Upsampling,
              "upsampling layer keeps its category: " + TypeId(type));
    }

    const auto* transpose =
        metadata.GetMetadata(gui::NodeType::ConvTranspose2D);
    Check(transpose->parameters.size() == 8 &&
              ParameterMatches(transpose, "in_channels", "int", "64") &&
              ParameterMatches(transpose, "out_channels", "int", "32") &&
              ParameterMatches(transpose, "kernel_size", "int", "3") &&
              ParameterMatches(transpose, "stride", "int", "2") &&
              ParameterMatches(transpose, "padding", "int", "1") &&
              ParameterMatches(transpose, "output_padding", "int", "1") &&
              ParameterMatches(transpose, "use_bias", "bool", "true") &&
              !HasParameter(transpose, "filters"),
          "ConvTranspose2D metadata must preserve its seven saved fields");

    const auto* upsample = metadata.GetMetadata(gui::NodeType::Upsample);
    Check(upsample->parameters.size() == 2 &&
              ParameterMatches(upsample, "scale_factor", "int", "2") &&
              ParameterMatches(upsample, "mode", "enum", "0") &&
              FindParameter(upsample, "mode")->enum_values ==
                  std::vector<std::string>({"0", "1"}),
          "Upsample metadata must preserve numeric mode compatibility");

    const auto* pixel_shuffle =
        metadata.GetMetadata(gui::NodeType::PixelShuffle);
    Check(pixel_shuffle->parameters.size() == 1 &&
              ParameterMatches(pixel_shuffle, "upscale_factor", "int", "2") &&
              !HasParameter(pixel_shuffle, "scale_factor"),
          "PixelShuffle metadata must use its saved upscale_factor field");
}

void CheckBlockedNormalizationFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    for (const auto type : {gui::NodeType::GroupNorm,
                            gui::NodeType::InstanceNorm}) {
        CheckSpatialLayerImplementedContract(metadata, type);
        Check(metadata.GetMetadata(type)->category == gui::NodeCategory::Normalization,
              "normalization layer keeps its category: " + TypeId(type));
    }

    const auto* group = metadata.GetMetadata(gui::NodeType::GroupNorm);
    Check(group->parameters.size() == 5 &&
              ParameterMatches(group, "num_groups", "int", "32") &&
              ParameterMatches(group, "num_channels", "int", "256") &&
              ParameterMatches(group, "eps", "float", "1e-5") &&
              ParameterMatches(group, "affine", "bool", "true") &&
              !HasParameter(group, "epsilon"),
          "GroupNorm metadata must match its backend constructor and canonical fields");

    const auto* instance = metadata.GetMetadata(gui::NodeType::InstanceNorm);
    Check(instance->parameters.size() == 4 &&
              ParameterMatches(instance, "num_features", "int", "64") &&
              ParameterMatches(instance, "eps", "float", "1e-5") &&
              ParameterMatches(instance, "affine", "bool", "false") &&
              !HasParameter(instance, "epsilon"),
          "InstanceNorm metadata must match its backend constructor and canonical fields");

    std::map<std::string, std::string> saved_group_parameters = {
        {"num_groups", "8"},
        {"num_channels", "64"},
        {"epsilon", "0.0001"},
    };
    cyxwiz::CanonicalizePipelineParameterAliases(
        gui::NodeType::GroupNorm, saved_group_parameters);
    Check(saved_group_parameters.find("epsilon") ==
                  saved_group_parameters.end() &&
              saved_group_parameters["eps"] == "0.0001",
          "saved GroupNorm epsilon should migrate to canonical eps");

    std::map<std::string, std::string> saved_instance_parameters = {
        {"num_features", "32"},
        {"eps", "0.0002"},
        {"epsilon", "0.5"},
    };
    cyxwiz::CanonicalizePipelineParameterAliases(
        gui::NodeType::InstanceNorm, saved_instance_parameters);
    Check(saved_instance_parameters.find("epsilon") ==
                  saved_instance_parameters.end() &&
              saved_instance_parameters["eps"] == "0.0002",
          "canonical InstanceNorm eps should win when both saved keys exist");
}

// The Length Regulator (TOFIX251 251.16): three inputs, Predicted durations
// not required (Speak reads it; training runs without it), one output; its
// two settings; it compiles and trains.
void CheckLengthRegulatorContract(cyxwiz::NodeMetadataRegistry& metadata) {
    const auto* regulator = metadata.GetMetadata(gui::NodeType::LengthRegulator);
    Check(regulator && regulator->status == cyxwiz::NodeImplementationStatus::Implemented &&
              regulator->badge.empty() && cyxwiz::CanAddNodeToGraph(*regulator),
          "Length Regulator is implemented and can be added");
    if (!regulator) return;
    Check(regulator->category == cyxwiz::NodeCategory::Layers, "Length Regulator is a layer (a model node)");
    CheckSupportAxis(regulator, "Compile", "supported", true, TypeId(gui::NodeType::LengthRegulator));
    Check(regulator->inputs.size() == 3 && regulator->inputs[0].name == "Encodings" && regulator->inputs[0].required &&
              regulator->inputs[1].name == "Durations" && regulator->inputs[1].required &&
              regulator->inputs[2].name == "Predicted durations" && !regulator->inputs[2].required,
          "Length Regulator inputs: Encodings, Durations, Predicted durations (not required)");
    Check(regulator->outputs.size() == 1 && regulator->outputs[0].name == "Frames",
          "Length Regulator output: Frames");
    Check(regulator->parameters.size() == 2 && ParameterMatches(regulator, "predicted_form", "enum", "log1p") &&
              ParameterMatches(regulator, "duration_scale", "float", "1.0"),
          "Length Regulator settings: predicted_form (log1p), duration_scale (1.0)");
}

// Monotonic Alignment (TOFIX251 251.16a): two required inputs, Durations out
// (not required: unread, Compile warns), no settings; it compiles and trains.
void CheckMonotonicAlignmentContract(cyxwiz::NodeMetadataRegistry& metadata) {
    const auto* aligner = metadata.GetMetadata(gui::NodeType::MonotonicAlignment);
    Check(aligner && aligner->status == cyxwiz::NodeImplementationStatus::Implemented && aligner->badge.empty() &&
              cyxwiz::CanAddNodeToGraph(*aligner),
          "Monotonic Alignment is implemented and can be added");
    if (!aligner) return;
    Check(aligner->category == cyxwiz::NodeCategory::Layers, "Monotonic Alignment is a layer (a model node)");
    CheckSupportAxis(aligner, "Compile", "supported", true, TypeId(gui::NodeType::MonotonicAlignment));
    Check(aligner->inputs.size() == 2 && aligner->inputs[0].name == "Means" && aligner->inputs[0].required &&
              aligner->inputs[1].name == "Frames" && aligner->inputs[1].required,
          "Monotonic Alignment inputs: Means, Frames");
    Check(aligner->outputs.size() == 1 && aligner->outputs[0].name == "Durations" && !aligner->outputs[0].required,
          "Monotonic Alignment output: Durations (not required)");
    Check(aligner->parameters.empty(), "Monotonic Alignment has no settings");
}

// Pitch and Duration Average (TOFIX251 251.20b): their pins, which of them
// a graph may leave unwired, and Pitch's four settings with their defaults.
void CheckPitchContract(cyxwiz::NodeMetadataRegistry& metadata) {
    const auto* pitch = metadata.GetMetadata(gui::NodeType::Pitch);
    const auto* average = metadata.GetMetadata(gui::NodeType::DurationAverage);
    for (const auto* node : {pitch, average})
        Check(node && node->status == cyxwiz::NodeImplementationStatus::Implemented && node->badge.empty() &&
                  cyxwiz::CanAddNodeToGraph(*node),
              "Pitch and Duration Average are implemented and can be added");
    if (!pitch || !average) return;
    Check(pitch->category == cyxwiz::NodeCategory::Audio && average->category == cyxwiz::NodeCategory::Layers,
          "Pitch is an audio step (no model node), Duration Average a layer");
    CheckSupportAxis(pitch, "Compile", "supported", true, TypeId(gui::NodeType::Pitch));
    CheckSupportAxis(average, "Compile", "supported", true, TypeId(gui::NodeType::DurationAverage));
    Check(pitch->inputs.size() == 1 && pitch->inputs[0].required && pitch->outputs.size() == 2 &&
              pitch->outputs[0].name == "Pitch" && pitch->outputs[0].required && pitch->outputs[1].name == "Voiced" &&
              !pitch->outputs[1].required,
          "Pitch: the recordings in; Pitch and Voiced (not required) out");
    const auto& in = average->inputs;
    Check(in.size() == 4 && in[0].name == "Values" && in[0].required && in[1].name == "Weights" && !in[1].required &&
              in[2].name == "Durations" && in[2].required && in[3].name == "Predicted" && !in[3].required,
          "Duration Average inputs, in the module's order: Values, Weights (optional), Durations, Predicted (optional)");
    Check(average->outputs.size() == 1 && average->outputs[0].required && average->parameters.empty(),
          "Duration Average: one output that something must read, no settings");
    const auto& p = pitch->parameters;
    Check(p.size() == 4 && p[0].name == "fmin" && p[0].default_value == "65" && p[1].name == "fmax" &&
              p[1].default_value == "600" && p[2].name == "voicing_threshold" && p[2].default_value == "0.3" &&
              p[3].name == "normalization" && p[3].default_value == "per_speaker",
          "Pitch settings: 65 to 600 Hz, threshold 0.3, per speaker");
}

// Mel to Audio (TOFIX251 251.18): one required input, no output, three typed
// settings with Speak's defaults.
void CheckMelToAudioContract(cyxwiz::NodeMetadataRegistry& metadata) {
    const auto* sound = metadata.GetMetadata(gui::NodeType::MelToAudio);
    Check(sound && sound->status == cyxwiz::NodeImplementationStatus::Implemented && sound->badge.empty() &&
              cyxwiz::CanAddNodeToGraph(*sound),
          "Mel to Audio is implemented and can be added");
    if (!sound) return;
    Check(sound->category == metadata.GetMetadata(gui::NodeType::MelSpectrogram)->category,
          "Mel to Audio is of the Mel Spectrogram's family");
    CheckSupportAxis(sound, "Compile", "supported", true, TypeId(gui::NodeType::MelToAudio));
    Check(sound->inputs.size() == 1 && sound->inputs[0].name == "Mel" && sound->inputs[0].required &&
              sound->outputs.empty(),
          "Mel to Audio: one required input, Mel, and no output");
    const auto& p = sound->parameters;
    Check(p.size() == 3 && p[0].name == "griffin_lim_steps" && p[0].type == "int" && p[0].default_value == "32" &&
              p[1].name == "momentum" && p[1].type == "float" && p[1].default_value == "0.99" &&
              p[2].name == "refine_steps" && p[2].type == "int" && p[2].default_value == "50",
          "Mel to Audio settings: 32 Griffin-Lim steps, momentum 0.99, 50 refinement steps");
}

// Noise removal (TOFIX251 251.21d): the pins a saved graph names, and the
// settings with their defaults.
void CheckNoiseRemovalContract(cyxwiz::NodeMetadataRegistry& metadata) {
    const auto* mask = metadata.GetMetadata(gui::NodeType::ApplyMask);
    const auto* sisdr = metadata.GetMetadata(gui::NodeType::SISDRLoss);
    const auto* stft = metadata.GetMetadata(gui::NodeType::MultiResolutionStftLoss);
    for (const auto* node : {mask, sisdr, stft}) {
        Check(node && node->status == cyxwiz::NodeImplementationStatus::Implemented && node->badge.empty() &&
                  cyxwiz::CanAddNodeToGraph(*node),
              "Apply Mask, SI-SDR Loss and Multi-Resolution STFT Loss are implemented and can be added");
        if (!node) return;
        CheckSupportAxis(node, "Compile", "supported", true, TypeId(node->type));
        for (const auto& parameter : node->parameters)
            Check(!parameter.description.empty() && !parameter.display_name.empty(),
                  node->name + ": '" + parameter.name + "' has a name on screen and hover text");
    }
    Check(mask->category == metadata.GetMetadata(gui::NodeType::Spectrogram)->category &&
              sisdr->category == metadata.GetMetadata(gui::NodeType::MSELoss)->category &&
              stft->category == sisdr->category,
          "Apply Mask is of the Spectrogram's family, the two losses of the losses'");
    Check(mask->inputs.size() == 2 && mask->inputs[0].name == "Mask" && mask->inputs[0].required &&
              mask->inputs[1].name == "Sound" && mask->inputs[1].required && mask->outputs.size() == 1 &&
              mask->outputs[0].name == "Sound",
          "Apply Mask: Mask and Sound in, Sound out");
    Check(mask->parameters.size() == 1 && mask->parameters[0].name == "mask" &&
              mask->parameters[0].default_value == "magnitude" &&
              mask->parameters[0].enum_values == std::vector<std::string>({"magnitude", "complex"}),
          "Apply Mask has one setting, the mask's kind: its frames are the Spectrogram's");
    for (const auto* loss : {sisdr, stft})
        Check(loss->inputs.size() == 2 && loss->inputs[0].name == "Prediction" && loss->inputs[1].name == "Targets" &&
                  loss->inputs[0].required && loss->inputs[1].required && loss->outputs.size() == 1 &&
                  !loss->parameters.empty() && loss->parameters[0].name == "loss_weight" &&
                  loss->parameters[0].default_value == "1",
              loss->name + ": Prediction and Targets in, Loss out, the weight first");
    Check(sisdr->parameters.size() == 2 && sisdr->parameters[1].name == "zero_mean" &&
              sisdr->parameters[1].default_value == "false",
          "SI-SDR Loss: remove each clip's mean first, off");
    const std::vector<std::pair<std::string, std::string>> want = {
        {"convergence_weight", "1"}, {"magnitude_weight", "1"}, {"short_window_ms", "10"}, {"short_hop_ms", "2"},
        {"middle_window_ms", "25"},  {"middle_hop_ms", "5"},    {"long_window_ms", "50"},  {"long_hop_ms", "10"}};
    std::vector<std::pair<std::string, std::string>> given;
    for (size_t i = 1; i < stft->parameters.size(); ++i)
        given.emplace_back(stft->parameters[i].name, stft->parameters[i].default_value);
    Check(given == want, "Multi-Resolution STFT Loss: windows of 10, 25 and 50 ms every 2, 5 and 10 ms, both weights 1");
}

void CheckAttentionFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    // Cross Attention trains (TOFIX140 Group C): Query over Key / Value.
    const auto* cross = metadata.GetMetadata(gui::NodeType::CrossAttention);
    Check(cross->status == cyxwiz::NodeImplementationStatus::Implemented && cross->badge.empty() &&
              cyxwiz::CanAddNodeToGraph(*cross),
          "Cross Attention is implemented and can be added");
    CheckSupportAxis(cross, "Compile", "supported", true, TypeId(gui::NodeType::CrossAttention));
    Check(cross->inputs.size() == 3 &&
              cross->inputs[0].name == "Query" && cross->inputs[0].required &&
              cross->inputs[1].name == "Key" && cross->inputs[1].required &&
              cross->inputs[2].name == "Value" && cross->inputs[2].required,
          "Cross Attention inputs: Query, Key, Value (torch nn.MultiheadAttention(q, k, v))");
    Check(cross->outputs.size() == 1 && cross->outputs[0].name == "Output" && cross->outputs[0].required,
          "Cross Attention output: the attention result");
    Check(cross->parameters.size() == 5 &&
              ParameterMatches(cross, "embed_dim", "int", "512") &&
              ParameterMatches(cross, "num_heads", "int", "8") &&
              ParameterMatches(cross, "dropout", "float", "0.0") &&
              ParameterMatches(cross, "use_bias", "bool", "true"),
          "Cross Attention settings: embed_dim, num_heads, dropout, use_bias");

    // Linear Attention trains (TOFIX140 Group C): kernel self-attention.
    const auto* linear = metadata.GetMetadata(gui::NodeType::LinearAttention);
    Check(linear->status == cyxwiz::NodeImplementationStatus::Implemented && linear->badge.empty() &&
              cyxwiz::CanAddNodeToGraph(*linear),
          "Linear Attention is implemented and can be added");
    CheckSupportAxis(linear, "Compile", "supported", true, TypeId(gui::NodeType::LinearAttention));
    Check(linear->inputs.size() == 1 && linear->inputs[0].name == "Input" && linear->inputs[0].required &&
              linear->outputs.size() == 1 && linear->outputs[0].name == "Output" && linear->outputs[0].required,
          "Linear Attention: one sequence in, one out (self-attention)");
    Check(linear->parameters.size() == 7 &&
              ParameterMatches(linear, "embed_dim", "int", "512") &&
              ParameterMatches(linear, "num_heads", "int", "8") &&
              ParameterMatches(linear, "feature_map", "enum", "elu") &&
              HasEnumValue(linear, "feature_map", "elu") &&
              HasEnumValue(linear, "feature_map", "relu") &&
              !HasEnumValue(linear, "feature_map", "favor+") &&
              ParameterMatches(linear, "eps", "float", "1e-6") &&
              ParameterMatches(linear, "causal", "bool", "false") &&
              ParameterMatches(linear, "use_bias", "bool", "true"),
          "Linear Attention settings: embed_dim, num_heads, feature_map (elu / relu), eps, causal, use_bias");
}

void CheckImplementedRecurrentConfigurationContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    for (const auto type : {gui::NodeType::LSTM, gui::NodeType::GRU}) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr &&
                  meta->status == cyxwiz::NodeImplementationStatus::Implemented &&
                  cyxwiz::CanAddNodeToGraph(*meta),
              "implemented recurrent node should remain addable: " + TypeId(type));
        Check(meta->inputs.size() == 1 && meta->inputs[0].name == "Input" &&
                  meta->inputs[0].required && meta->outputs.size() == 2 &&
                  meta->outputs[0].name == "Output" && meta->outputs[0].required &&
                  meta->outputs[1].name == "Hidden" && !meta->outputs[1].required,
              "recurrent pins must preserve saved order and optional Hidden compatibility: " +
                  TypeId(type));
        Check(meta->parameters.size() == 7 &&
                  ParameterMatches(meta, "input_size", "int", "0") &&
                  ParameterMatches(meta, "hidden_size", "int", "256") &&
                  ParameterMatches(meta, "num_layers", "int", "1") &&
                  ParameterMatches(meta, "bidirectional", "bool", "false") &&
                  ParameterMatches(meta, "return_sequences", "bool", "false") &&
                  ParameterMatches(meta, "dropout", "float", "0.0"),
              "recurrent metadata must preserve constructor defaults: " + TypeId(type));
        Check(meta->outputs[1].description.find("does not route") !=
                  std::string::npos,
              "legacy Hidden output must disclose missing Engine routing: " +
                  TypeId(type));
    }

    // tofix68 Studio RNN wiring: the simple RNN is an implemented
    // recurrent node computed on ArrayFire. It keeps
    // its 7 saved fields (nonlinearity included) and the optional Hidden
    // pin contract of the other recurrent nodes.
    const auto* rnn = metadata.GetMetadata(gui::NodeType::RNN);
    Check(rnn != nullptr &&
              rnn->status == cyxwiz::NodeImplementationStatus::Implemented &&
              cyxwiz::CanAddNodeToGraph(*rnn),
          "RNN should be an implemented, addable recurrent node");
    Check(rnn->inputs.size() == 1 && rnn->inputs[0].name == "Input" &&
              rnn->inputs[0].required && rnn->outputs.size() == 2 &&
              rnn->outputs[0].name == "Output" && rnn->outputs[0].required &&
              rnn->outputs[1].name == "Hidden" && !rnn->outputs[1].required &&
              rnn->outputs[1].description.find("does not route") !=
                  std::string::npos,
          "RNN pins must match the recurrent pin contract");
    Check(rnn->parameters.size() == 8 &&
              ParameterMatches(rnn, "input_size", "int", "0") &&
              ParameterMatches(rnn, "hidden_size", "int", "256") &&
              ParameterMatches(rnn, "num_layers", "int", "1") &&
              ParameterMatches(rnn, "bidirectional", "bool", "false") &&
              ParameterMatches(rnn, "return_sequences", "bool", "false") &&
              ParameterMatches(rnn, "dropout", "float", "0.0") &&
              ParameterMatches(rnn, "nonlinearity", "enum", "tanh") &&
              !HasParameter(rnn, "activation"),
          "RNN metadata must preserve its saved fields");
    CheckSupportAxis(rnn, "Compile", "supported", true, TypeId(gui::NodeType::RNN));
    CheckSupportAxis(rnn, "Training", "supported", true, TypeId(gui::NodeType::RNN));

    const std::map<std::string, std::string> supported = {
        {"bidirectional", "false"},
        {"dropout", "0.0"},
    };
    Check(!cyxwiz::ResolvePipelineUnsupportedSequentialModelConfigurationReason(
               gui::NodeType::LSTM, supported),
          "unidirectional LSTM with zero dropout should remain supported");
    Check(!cyxwiz::ResolvePipelineUnsupportedSequentialModelConfigurationReason(
               gui::NodeType::RNN, supported),
          "unidirectional RNN with zero dropout should be supported");
    {
        auto rnn_bidirectional = supported;
        rnn_bidirectional["bidirectional"] = "true";
        Check(!cyxwiz::ResolvePipelineUnsupportedSequentialModelConfigurationReason(
                   gui::NodeType::RNN, rnn_bidirectional),
              "split-path bidirectional RNN should be supported");
        auto rnn_activation = supported;
        rnn_activation["nonlinearity"] = "gelu";
        const auto activation_reason =
            cyxwiz::ResolvePipelineUnsupportedSequentialModelConfigurationReason(
                gui::NodeType::RNN, rnn_activation);
        Check(activation_reason &&
                  activation_reason->find("tanh") != std::string::npos,
              "unsupported RNN nonlinearity must fail closed");
        auto rnn_relu = supported;
        rnn_relu["nonlinearity"] = "relu";
        Check(!cyxwiz::ResolvePipelineUnsupportedSequentialModelConfigurationReason(
                   gui::NodeType::RNN, rnn_relu),
              "relu RNN should be supported");
        // Every reader (compile, model build, device request, code export)
        // takes the setting through RnnNonlinearity, so "ReLU" is relu.
        rnn_relu["nonlinearity"] = " ReLU ";
        Check(!cyxwiz::ResolvePipelineUnsupportedSequentialModelConfigurationReason(
                   gui::NodeType::RNN, rnn_relu) &&
                  cyxwiz::RnnNonlinearity(rnn_relu) == "relu",
              "\" ReLU \" passes the check and reads as relu");
        Check(cyxwiz::RnnNonlinearity(supported) == "tanh",
              "no nonlinearity reads as tanh");
        rnn_relu["nonlinearity"] = "";
        Check(cyxwiz::RnnNonlinearity(rnn_relu) == "tanh",
              "an empty nonlinearity reads as tanh");
    }
    Check(!cyxwiz::ResolvePipelineUnsupportedSequentialModelConfigurationReason(
               gui::NodeType::GRU, supported),
          "unidirectional GRU with zero dropout should remain supported");

    auto bidirectional = supported;
    bidirectional["bidirectional"] = "true";
    Check(!cyxwiz::ResolvePipelineUnsupportedSequentialModelConfigurationReason(
               gui::NodeType::LSTM, bidirectional),
          "split-path bidirectional LSTM should be supported");
    Check(!cyxwiz::ResolvePipelineUnsupportedSequentialModelConfigurationReason(
               gui::NodeType::GRU, bidirectional),
          "split-path bidirectional GRU should remain supported");

    auto recurrent_dropout = supported;
    recurrent_dropout["dropout"] = "0.2";
    auto bad_dropout = supported;
    bad_dropout["dropout"] = "1";
    for (const auto type : {gui::NodeType::LSTM, gui::NodeType::GRU,
                            gui::NodeType::RNN}) {
        Check(!cyxwiz::ResolvePipelineUnsupportedSequentialModelConfigurationReason(type, recurrent_dropout),
              "recurrent dropout 0.2 is supported (between stacked layers): " + TypeId(type));
        const auto reason =
            cyxwiz::ResolvePipelineUnsupportedSequentialModelConfigurationReason(type, bad_dropout);
        Check(reason && reason->find("from 0 up to (not including) 1") != std::string::npos,
              "recurrent dropout 1 must fail closed: " + TypeId(type));
    }
}

void CheckDataValidatorReferenceContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    const auto* meta = metadata.GetMetadata(gui::NodeType::DataValidator);
    Check(meta != nullptr, "DataValidator metadata should exist");
    Check(meta->category == gui::NodeCategory::Analytics,
          "DataValidator should be categorized as analytics");
    Check(meta->inputs.size() == 1 &&
              HasInputType(meta, "Data", gui::PinType::Dataset),
          "DataValidator should accept one Data dataset");
    Check(meta->outputs.size() == 1 &&
              HasOutputType(meta, "Issues", gui::PinType::Dataset),
          "DataValidator should expose only its runtime issue report");
    Check(meta->parameters.size() == 3,
          "DataValidator should expose only implemented rule families");
    Check(ParameterMatches(meta, "required_columns", "string", "") &&
              ParameterMatches(meta, "not_null_columns", "string", "") &&
              ParameterMatches(meta, "unique_columns", "string", ""),
          "DataValidator rule fields should match executor inputs");
    Check(!HasParameter(meta, "column_types") &&
              !HasParameter(meta, "value_ranges") &&
              !HasParameter(meta, "regex_patterns"),
          "DataValidator must not advertise unsupported rule families");
}

void CheckDataValidatorOutputMigrationGuard() {
    nlohmann::json legacy_graph = nlohmann::json::object();
    Check(gui::detail::PreserveLegacyDataValidatorOutputs(legacy_graph),
          "unversioned graphs should use legacy DataValidator link migration");

    nlohmann::json modern_graph = {
        {"data_validator_contract_version",
         gui::detail::kCurrentDataValidatorContractVersion}};
    Check(!gui::detail::PreserveLegacyDataValidatorOutputs(modern_graph),
          "current DataValidator graphs should use the truthful output index");

    nlohmann::json malformed_graph = {
        {"data_validator_contract_version", "2"}};
    Check(gui::detail::PreserveLegacyDataValidatorOutputs(malformed_graph),
          "malformed DataValidator versions should fail safe to legacy migration");

    int index = -1;
    nlohmann::json issues_link = {{"from_pin_index", 2}};
    Check(gui::detail::ResolveLegacyDataValidatorOutputPinIndex(
              issues_link, index) && index == 0,
          "legacy DataValidator Issues links should migrate from index 2 to 0");

    for (const int unsupported_index : {0, 1}) {
        nlohmann::json unsupported_link = {
            {"from_pin_index", unsupported_index}};
        Check(!gui::detail::ResolveLegacyDataValidatorOutputPinIndex(
                  unsupported_link, index),
              "legacy DataValidator fake outputs must not become Issues links");
    }
}

void CheckTabularAnalyticsFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    const auto* sample = metadata.GetMetadata(gui::NodeType::SampleRows);
    const auto* counts = metadata.GetMetadata(gui::NodeType::ValueCounts);
    const auto* stats = metadata.GetMetadata(gui::NodeType::DescribeStats);
    const auto* correlation =
        metadata.GetMetadata(gui::NodeType::CorrelationMatrix);

    for (const auto* meta : {sample, counts, stats, correlation}) {
        Check(meta != nullptr, "tabular analytics metadata should exist");
        Check(meta->category == gui::NodeCategory::Analytics,
              "tabular analytics node should use the Analytics category: " +
                  TypeId(meta->type));
        Check(meta->status == cyxwiz::NodeImplementationStatus::Implemented,
              "tabular analytics node should be implemented: " +
                  TypeId(meta->type));
        Check(meta->inputs.size() == 1 &&
                  HasInputType(meta, "Table", gui::PinType::Dataset),
              "tabular analytics node should accept one table dataset: " +
                  TypeId(meta->type));
        Check(cyxwiz::ResolvePipelineRuntimeSupport(meta->type).mode ==
                  cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
              "tabular analytics node should retain its executor owner: " +
                  TypeId(meta->type));
    }

    Check(sample->outputs.size() == 1 &&
              HasOutputType(sample, "Sample", gui::PinType::Dataset) &&
              sample->parameters.size() == 1 &&
              ParameterMatches(sample, "count", "int", "100") &&
              !HasParameter(sample, "n") &&
              !HasParameter(sample, "random_state") &&
              !ContainsString(sample->keywords, "random"),
          "SampleRows should declare deterministic leading-row behavior");

    const auto* count_column = FindParameter(counts, "column");
    Check(counts->outputs.size() == 1 &&
              HasOutputType(counts, "Counts", gui::PinType::Dataset) &&
              counts->parameters.size() == 1 && count_column != nullptr &&
              count_column->required,
          "ValueCounts should require the executor-consumed column");

    Check(stats->outputs.size() == 1 &&
              HasOutputType(stats, "Stats", gui::PinType::Dataset) &&
              stats->parameters.empty() &&
              !HasParameter(stats, "show_percentiles"),
          "DescribeStats should expose its real output without fake options");

    Check(correlation->outputs.size() == 1 &&
              HasOutputType(correlation, "Matrix", gui::PinType::Dataset) &&
              correlation->parameters.empty() &&
              !HasParameter(correlation, "method"),
          "CorrelationMatrix should advertise only implemented Pearson behavior");
}

void CheckEvaluationTableFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    const std::vector<gui::NodeType> types = {
        gui::NodeType::RegressionMetricsNode,
        gui::NodeType::ClassificationMetricsNode,
        gui::NodeType::ConfusionMatrixNode,
        gui::NodeType::ROCCurveNode,
        gui::NodeType::PRCurveNode,
    };
    for (const auto type : types) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr &&
                  meta->category == gui::NodeCategory::Analytics &&
                  meta->status == cyxwiz::NodeImplementationStatus::Implemented,
              "evaluation table node should be implemented Analytics metadata: " +
                  TypeId(type));
        Check(meta->inputs.size() == 1 &&
                  HasInputType(meta, "Data", gui::PinType::Dataset) &&
                  meta->outputs.size() == 1 &&
                  meta->outputs.front().type == gui::PinType::Dataset,
              "evaluation node should use one Dataset table input/output: " +
                  TypeId(type));
        Check(!meta->outputs.front().required,
              "an evaluation node's table need not be read further (an unread required output blocks Train): " +
                  TypeId(type));
        const auto support = cyxwiz::ResolvePipelineRuntimeSupport(type);
        Check(support.mode ==
                  cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
              "evaluation node should retain PipelineExecutor ownership: " +
                  TypeId(type));
    }

    // Test Evaluation (TOFIX157): one test table in, four result tables
    // out, none of which must be read further (an unread required output
    // fails Compile and so blocks Train).
    const auto* evaluation = metadata.GetMetadata(gui::NodeType::TestEvaluationNode);
    Check(evaluation != nullptr && evaluation->category == gui::NodeCategory::Analytics &&
              evaluation->status == cyxwiz::NodeImplementationStatus::Implemented &&
              evaluation->inputs.size() == 1 && HasInputType(evaluation, "Data", gui::PinType::Dataset) &&
              evaluation->outputs.size() == 4,
          "Test Evaluation: one Dataset input, four outputs");
    if (evaluation)
        for (const auto& output : evaluation->outputs)
            Check(output.type == gui::PinType::Dataset && !output.required,
                  "Test Evaluation output is an optional Dataset: " + output.name);
    Check(cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::TestEvaluationNode).mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "Test Evaluation runs in the PipelineExecutor");

    const auto* regression =
        metadata.GetMetadata(gui::NodeType::RegressionMetricsNode);
    const auto* classification =
        metadata.GetMetadata(gui::NodeType::ClassificationMetricsNode);
    const auto* confusion =
        metadata.GetMetadata(gui::NodeType::ConfusionMatrixNode);
    const auto* roc = metadata.GetMetadata(gui::NodeType::ROCCurveNode);
    const auto* pr = metadata.GetMetadata(gui::NodeType::PRCurveNode);

    Check(HasOutputType(regression, "Metrics", gui::PinType::Dataset) &&
              regression->parameters.size() == 3 &&
              FindParameter(regression, "actual_col")->required &&
              FindParameter(regression, "predicted_col")->required &&
              ParameterMatches(regression, "metrics", "string",
                               "mse,rmse,mae,r2"),
          "RegressionMetrics should expose its consumed columns and metrics");
    Check(HasOutputType(classification, "Metrics", gui::PinType::Dataset) &&
              classification->parameters.size() == 3 &&
              FindParameter(classification, "actual_col")->required &&
              FindParameter(classification, "predicted_col")->required &&
              ParameterMatches(classification, "metrics", "string",
                               "accuracy,precision,recall,f1,weighted_f1,count"),
          "ClassificationMetrics should expose its consumed columns and metrics");
    Check(HasOutputType(confusion, "Matrix", gui::PinType::Dataset) &&
              confusion->parameters.size() == 3 &&
              FindParameter(confusion, "actual_col")->required &&
              FindParameter(confusion, "predicted_col")->required &&
              ParameterMatches(confusion, "normalize", "enum", "none") &&
              HasEnumValue(confusion, "normalize", "true") &&
              HasEnumValue(confusion, "normalize", "pred") &&
              HasEnumValue(confusion, "normalize", "all"),
          "ConfusionMatrix should expose only its table-backed normalization contract");
    for (const auto* curve : {roc, pr}) {
        Check(HasOutputType(curve, "Curve", gui::PinType::Dataset) &&
                  curve->parameters.size() == 3 &&
                  FindParameter(curve, "actual_col")->required &&
                  FindParameter(curve, "score_col")->required &&
                  ParameterMatches(curve, "positive_label", "string", "1"),
              "binary evaluation curve should expose its consumed table fields");
    }
}

void CheckEvaluationTableMigrationGuard() {
    nlohmann::json legacy_graph = nlohmann::json::object();
    Check(gui::detail::PreserveLegacyEvaluationTableInputs(legacy_graph),
          "unversioned graphs should use evaluation-table link migration");

    nlohmann::json current_graph = {
        {"evaluation_table_contract_version",
         gui::detail::kCurrentEvaluationTableContractVersion}};
    Check(!gui::detail::PreserveLegacyEvaluationTableInputs(current_graph),
          "current evaluation-table graphs should preserve current links");

    nlohmann::json malformed_graph = {
        {"evaluation_table_contract_version", "invalid"}};
    Check(gui::detail::PreserveLegacyEvaluationTableInputs(malformed_graph),
          "malformed evaluation-table versions should fail closed as legacy");
    Check(gui::detail::IsLegacySplitInputEvaluationNode(
              gui::NodeType::ConfusionMatrixNode) &&
              gui::detail::IsLegacySplitInputEvaluationNode(
                  gui::NodeType::ROCCurveNode) &&
              gui::detail::IsLegacySplitInputEvaluationNode(
                  gui::NodeType::PRCurveNode) &&
              !gui::detail::IsLegacySplitInputEvaluationNode(
                  gui::NodeType::RegressionMetricsNode),
          "only obsolete split-input evaluation nodes should need migration");
}

void CheckSignalProcessingFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    const std::vector<gui::NodeType> types = {
        gui::NodeType::FFTNode,
        gui::NodeType::FilterDesigner,
        gui::NodeType::Convolution1D,
        gui::NodeType::WaveletTransform,
    };
    for (const auto type : types) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr &&
                  meta->category == gui::NodeCategory::Signal &&
                  meta->status == cyxwiz::NodeImplementationStatus::Implemented,
              "signal operator should be implemented Signal metadata: " +
                  TypeId(type));
        Check(meta->inputs.size() == 1 &&
                  meta->inputs.front().type == gui::PinType::Dataset &&
                  meta->outputs.size() == 1 &&
                  meta->outputs.front().type == gui::PinType::Dataset,
              "signal operator should use one Dataset input/output: " +
                  TypeId(type));
        const auto* signal_col = FindParameter(meta, "signal_col");
        Check(signal_col != nullptr && signal_col->required,
              "signal operator should require its consumed signal column: " +
                  TypeId(type));
        const auto support = cyxwiz::ResolvePipelineRuntimeSupport(type);
        Check(support.mode ==
                  cyxwiz::PipelineRuntimeSupportMode::OperatorBacked,
              "signal operator should retain PipelineOperatorFactory ownership: " +
                  TypeId(type));

        auto op = cyxwiz::PipelineOperatorFactory::Instance().Create(type);
        Check(op != nullptr,
              "signal metadata should have a pipeline operator: " +
                  TypeId(type));
        std::map<std::string, std::string> params;
        for (const auto& parameter : meta->parameters) {
            params.emplace(parameter.name, parameter.default_value);
        }
        std::string error;
        Check(!op->Configure(params, error),
              "empty required signal column should fail operator configuration: " +
                  TypeId(type));
        params["signal_col"] = "signal";
        error.clear();
        Check(op->Configure(params, error),
              "signal metadata defaults should configure after selecting a column: " +
                  TypeId(type) + ": " + error);
    }

    const auto* fft = metadata.GetMetadata(gui::NodeType::FFTNode);
    const auto* filter = metadata.GetMetadata(gui::NodeType::FilterDesigner);
    const auto* convolution =
        metadata.GetMetadata(gui::NodeType::Convolution1D);
    Check(fft->parameters.size() == 5 &&
              ParameterMatches(fft, "sample_rate", "float", "1.0") &&
              ParameterMatches(fft, "window", "dropdown", "hann") && HasEnumValue(fft, "window", "boxcar") &&
              ParameterMatches(fft, "remove_mean", "bool", "true") && ParameterMatches(fft, "remove_trend", "bool", "false"),
          "FFT metadata should expose its operator parameters");
    Check(filter->parameters.size() == 7 &&
              ParameterMatches(filter, "filter_type", "dropdown", "lowpass") &&
              HasEnumValue(filter, "filter_type", "highpass") &&
              HasEnumValue(filter, "filter_type", "bandpass") &&
              HasEnumValue(filter, "filter_type", "bandstop") &&
              ParameterMatches(filter, "cutoff", "float", "0.1") &&
              ParameterMatches(filter, "cutoff_high", "float", "0") &&
              ParameterMatches(filter, "sample_rate", "float", "1.0") &&
              ParameterMatches(filter, "taps", "int", "31") &&
              ParameterMatches(filter, "window", "dropdown", "hamming") &&
              !HasParameter(filter, "order"),
          "FilterDesigner metadata should match its operator defaults/options (taps mean taps, a cutoff below Nyquist)");
    Check(convolution->parameters.size() == 2 &&
              FindParameter(convolution, "kernel") != nullptr &&
              FindParameter(convolution, "kernel")->required &&
              ParameterMatches(convolution, "kernel", "string",
                               "0.25,0.5,0.25") &&
              !HasParameter(convolution, "mode"),
          "Convolution1D should not advertise its ignored legacy mode");

    // IFFT and Wavelet Transform are real now (TOFIX129 D7): operator-backed,
    // one Dataset in and out, their settings the operators' own.
    const auto* ifft = metadata.GetMetadata(gui::NodeType::IFFTNode);
    const auto* wavelet = metadata.GetMetadata(gui::NodeType::WaveletTransform);
    Check(ifft != nullptr && ifft->status == cyxwiz::NodeImplementationStatus::Implemented &&
              ifft->inputs.size() == 1 && ifft->outputs.size() == 1 && ParameterMatches(ifft, "samples", "int", "0") &&
              cyxwiz::PipelineOperatorFactory::Instance().Create(gui::NodeType::IFFTNode) != nullptr,
          "IFFT is implemented: one table in, one out, an operator");
    Check(wavelet != nullptr && wavelet->status == cyxwiz::NodeImplementationStatus::Implemented &&
              wavelet->inputs.size() == 1 && wavelet->outputs.size() == 1 && wavelet->parameters.size() == 5 &&
              ParameterMatches(wavelet, "wavelet", "dropdown", "db4") && HasEnumValue(wavelet, "wavelet", "coif5") &&
              ParameterMatches(wavelet, "level", "int", "3") && ParameterMatches(wavelet, "denoise", "dropdown", "off") &&
              ParameterMatches(wavelet, "threshold", "float", "0"),
          "Wavelet Transform is implemented with PyWavelets' names, a level, denoise and threshold");
}

void CheckTextVectorizerSentimentFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    const std::vector<gui::NodeType> types = {
        gui::NodeType::TFIDFVectorizer,
        gui::NodeType::CountVectorizer,
        gui::NodeType::SentimentAnalyzer,
    };
    for (const auto type : types) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr &&
                  meta->category == gui::NodeCategory::TextProcessing &&
                  meta->status == cyxwiz::NodeImplementationStatus::Implemented,
              "text operator should be implemented TextProcessing metadata: " +
                  TypeId(type));
        // A vectorizer also hands its vocabulary on its State output.
        Check(meta->inputs.size() == 1 &&
                  meta->inputs.front().type == gui::PinType::Dataset &&
                  meta->outputs.size() == (cyxwiz::IsFitCapableNode(type) ? 2u : 1u) &&
                  meta->outputs.front().type == gui::PinType::Dataset &&
                  (meta->outputs.size() == 1 || meta->outputs[1].type == gui::PinType::State),
              "text operator should expose its one-table runtime contract: " +
                  TypeId(type));
        const auto* text_col = FindParameter(meta, "text_col");
        Check(text_col != nullptr && text_col->required,
              "text operator should require its consumed text column: " +
                  TypeId(type));
        const auto support = cyxwiz::ResolvePipelineRuntimeSupport(type);
        Check(support.mode ==
                  cyxwiz::PipelineRuntimeSupportMode::OperatorBacked,
              "text operator should retain PipelineOperatorFactory ownership: " +
                  TypeId(type));

        auto op = cyxwiz::PipelineOperatorFactory::Instance().Create(type);
        Check(op != nullptr,
              "text metadata should have a pipeline operator: " + TypeId(type));
        std::map<std::string, std::string> params;
        for (const auto& parameter : meta->parameters) {
            params.emplace(parameter.name, parameter.default_value);
        }
        std::string error;
        Check(!op->Configure(params, error),
              "empty required text column should fail operator configuration: " +
                  TypeId(type));
        params["text_col"] = "text";
        error.clear();
        Check(op->Configure(params, error),
              "text metadata defaults should configure after selecting a column: " +
                  TypeId(type) + ": " + error);
    }

    const auto* tfidf =
        metadata.GetMetadata(gui::NodeType::TFIDFVectorizer);
    const auto* count =
        metadata.GetMetadata(gui::NodeType::CountVectorizer);
    const auto* sentiment =
        metadata.GetMetadata(gui::NodeType::SentimentAnalyzer);
    for (const auto* vectorizer : {tfidf, count}) {
        Check(HasOutputType(vectorizer, "Vectors", gui::PinType::Dataset) &&
                  !HasOutputType(vectorizer, "Vocabulary", gui::PinType::Dataset) &&
                  ParameterMatches(vectorizer, "ngram_range", "dropdown", "1,1") &&
                  HasEnumValue(vectorizer, "ngram_range", "1,3") &&
                  HasEnumValue(vectorizer, "ngram_range", "2,3") &&
                  HasEnumValue(vectorizer, "ngram_range", "3,3") &&
                  !HasParameter(vectorizer, "ngram_min") &&
                  !HasParameter(vectorizer, "ngram_max") &&
                  ParameterMatches(vectorizer, "operation_mode", "enum",
                                   "fit_transform") &&
                  HasEnumValue(vectorizer, "operation_mode",
                               "transform_only") &&
                  ParameterMatches(vectorizer, "output_format", "dropdown",
                                   "dense") &&
                  HasEnumValue(vectorizer, "output_format", "sparse") &&
                  ParameterMatches(vectorizer, "state_path", "file", "") &&
                  !HasParameter(vectorizer, "save_state") &&
                  !HasParameter(vectorizer, "state_overwrite"),
              "vectorizer should expose one output, dense/sparse format, one canonical n-gram control, and fitted-state workflow");

        auto legacy_op =
            cyxwiz::PipelineOperatorFactory::Instance().Create(vectorizer->type);
        Check(legacy_op != nullptr,
              "legacy vectorizer compatibility should retain its operator");
        std::map<std::string, std::string> legacy_params;
        for (const auto& parameter : vectorizer->parameters) {
            if (parameter.name != "ngram_range") {
                legacy_params.emplace(parameter.name, parameter.default_value);
            }
        }
        legacy_params["text_col"] = "text";
        legacy_params["ngram_min"] = "1";
        legacy_params["ngram_max"] = "3";
        std::string legacy_error;
        Check(legacy_op->Configure(legacy_params, legacy_error),
              "saved vectorizer ngram_min/ngram_max aliases should still configure: " +
                  TypeId(vectorizer->type) + ": " + legacy_error);
    }
    Check(tfidf->parameters.size() == 12 &&
              ParameterMatches(tfidf, "min_df", "int", "1") &&
              ParameterMatches(tfidf, "use_idf", "bool", "true") &&
              ParameterMatches(tfidf, "smooth_idf", "bool", "true"),
          "TFIDF metadata should match its materializer fields");
    Check(count->parameters.size() == 10 &&
              ParameterMatches(count, "binary", "bool", "false"),
          "CountVectorizer metadata should match its materializer fields");
    Check(HasOutputType(sentiment, "Sentiment", gui::PinType::Dataset) &&
              sentiment->parameters.size() == 1 &&
              HasParameter(sentiment, "text_col") &&
              !HasParameter(sentiment, "method") &&
              !HasParameter(sentiment, "model"),
          "SentimentAnalyzer is VADER only: text_col, no method, no fake model");
}

void CheckTabularTransformFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    const std::vector<gui::NodeType> types = {
        gui::NodeType::FilterRows,
        gui::NodeType::SelectColumns,
        gui::NodeType::SortRows,
        gui::NodeType::GroupByAggregate,
        gui::NodeType::FillMissingValues,
        gui::NodeType::RemoveDuplicateRows,
        gui::NodeType::RenameColumns,
    };

    for (const auto type : types) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr &&
                  meta->category == gui::NodeCategory::DataTransform &&
                  meta->status == cyxwiz::NodeImplementationStatus::Implemented,
              "tabular transform should have implemented metadata: " +
                  TypeId(type));
        // Missing Value also hands its fill values on its State output.
        Check(meta->inputs.size() == 1 &&
                  meta->inputs.front().type == gui::PinType::Dataset &&
                  meta->outputs.size() == (cyxwiz::IsFitCapableNode(type) ? 2u : 1u) &&
                  meta->outputs.front().type == gui::PinType::Dataset &&
                  (meta->outputs.size() == 1 || meta->outputs[1].type == gui::PinType::State),
              "tabular transform should expose one Dataset input/output: " +
                  TypeId(type));

        const auto support = cyxwiz::ResolvePipelineRuntimeSupport(type);
        CheckRuntimeOwnerContract(
            support,
            cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
            cyxwiz::PipelineRuntimeImplementationOwner::PipelineExecutor,
            "tabular transform " + TypeId(type));
    }

    const auto* filter = metadata.GetMetadata(gui::NodeType::FilterRows);
    const auto* select = metadata.GetMetadata(gui::NodeType::SelectColumns);
    const auto* sort = metadata.GetMetadata(gui::NodeType::SortRows);
    const auto* group =
        metadata.GetMetadata(gui::NodeType::GroupByAggregate);
    const auto* fill =
        metadata.GetMetadata(gui::NodeType::FillMissingValues);
    const auto* dedupe =
        metadata.GetMetadata(gui::NodeType::RemoveDuplicateRows);
    const auto* rename =
        metadata.GetMetadata(gui::NodeType::RenameColumns);
    const auto* join = metadata.GetMetadata(gui::NodeType::JoinTables);

    Check(filter->parameters.size() == 1 &&
              ParameterMatches(filter, "condition", "string", "") &&
              FindParameter(filter, "condition")->required,
          "FilterRows should require the condition consumed by its executor");
    Check(select->parameters.size() == 1 &&
              ParameterMatches(select, "columns", "string", "") &&
              FindParameter(select, "columns")->required,
          "SelectColumns should require its canonical column list");
    Check(sort->parameters.size() == 3 &&
              FindParameter(sort, "columns")->required &&
              ParameterMatches(sort, "order", "enum", "asc") &&
              HasEnumValue(sort, "order", "desc") &&
              FindParameter(sort, "ascending")->advanced,
          "SortRows should expose order and retain ascending only as an advanced compatibility alias");
    Check(group->parameters.size() == 4 &&
              FindParameter(group, "group_columns")->required &&
              FindParameter(group, "aggregations")->required &&
              ParameterMatches(group, "text_order_by", "string", "") &&
              ParameterMatches(group, "text_separator", "string", " ") &&
              !FindParameter(group, "text_order_by")->required &&
              !HasParameter(group, "group_by"),
          "GroupBy should expose only the parameter names consumed by its executor");
    Check(fill->parameters.size() == 6 &&
              ParameterMatches(fill, "value", "string", "0") &&
              !HasParameter(fill, "fill_value"),
          "FillMissing should keep one canonical constant-value control");
    Check(dedupe->parameters.size() == 1 &&
              ParameterMatches(dedupe, "columns", "string", "") &&
              !HasParameter(dedupe, "subset") &&
              !HasParameter(dedupe, "keep"),
          "RemoveDuplicateRows should expose its implemented column scope without ignored controls");
    Check(rename->parameters.size() == 1 &&
              ParameterMatches(rename, "mapping", "string", "") &&
              FindParameter(rename, "mapping")->required &&
              !HasParameter(rename, "rename_map"),
          "RenameColumns should be implemented metadata with one canonical mapping control");
    Check(join != nullptr &&
              join->category == gui::NodeCategory::DataTransform &&
              join->status == cyxwiz::NodeImplementationStatus::Implemented &&
              join->inputs.size() == 2 &&
              HasInputType(join, "Left", gui::PinType::Dataset) &&
              HasInputType(join, "Right", gui::PinType::Dataset) &&
              HasOutputType(join, "Joined", gui::PinType::Dataset),
          "Join should expose two named Dataset inputs and one Dataset output");
    Check(join->parameters.size() == 3 &&
              ParameterMatches(join, "left_on", "string", "") &&
              FindParameter(join, "left_on")->required &&
              ParameterMatches(join, "right_on", "string", "") &&
              FindParameter(join, "right_on")->required &&
              ParameterMatches(join, "join_type", "enum", "inner") &&
              HasEnumValue(join, "join_type", "left") &&
              HasEnumValue(join, "join_type", "right") &&
              HasEnumValue(join, "join_type", "outer") &&
              !HasParameter(join, "on_column"),
          "Join should expose separate canonical keys plus its implemented join modes");
    const auto join_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::JoinTables);
    CheckRuntimeOwnerContract(
        join_support,
        cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
        cyxwiz::PipelineRuntimeImplementationOwner::PipelineExecutor,
        "tabular transform " + TypeId(gui::NodeType::JoinTables));
    Check(join_support.required_input_count.has_value() &&
              *join_support.required_input_count == 2,
          "Join runtime should require exactly two inputs");

    std::map<std::string, std::string> saved_group_parameters = {
        {"group_by", "region"},
        {"aggregations", "COUNT(*) AS rows"},
    };
    cyxwiz::CanonicalizePipelineParameterAliases(
        gui::NodeType::GroupByAggregate, saved_group_parameters);
    Check(saved_group_parameters.find("group_by") ==
                  saved_group_parameters.end() &&
              saved_group_parameters["group_columns"] == "region",
          "saved GroupBy group_by aliases should migrate to the canonical property");

    std::map<std::string, std::string> saved_join_parameters = {
        {"on_column", "record_id"},
        {"join_type", "inner"},
    };
    cyxwiz::CanonicalizePipelineParameterAliases(
        gui::NodeType::JoinTables, saved_join_parameters);
    Check(saved_join_parameters.find("on_column") ==
                  saved_join_parameters.end() &&
              saved_join_parameters["left_on"] == "record_id" &&
              saved_join_parameters["right_on"] == "record_id",
          "saved Join on_column aliases should migrate to both canonical keys");
}

void CheckClusteringFamilyContract(cyxwiz::NodeMetadataRegistry& metadata) {
    const std::vector<gui::NodeType> types = {
        gui::NodeType::KMeansCluster,
        gui::NodeType::DBSCANCluster,
        gui::NodeType::HierarchicalCluster,
        gui::NodeType::GMMCluster,
    };

    for (const auto type : types) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr &&
                  meta->category == gui::NodeCategory::Analytics &&
                  meta->status == cyxwiz::NodeImplementationStatus::Implemented,
              "clustering node should have implemented Analytics metadata: " +
                  TypeId(type));
        Check(meta->inputs.size() == 1 &&
                  HasInputType(meta, "Data", gui::PinType::Dataset) &&
                  meta->outputs.size() == 1 &&
                  HasOutputType(meta, "Clustered", gui::PinType::Dataset),
              "clustering node should expose its input-plus-cluster_id table contract: " +
                  TypeId(type));
        Check(ParameterMatches(meta, "feature_cols", "string", "") &&
                  ParameterMatches(meta, "label_col", "string", ""),
              "clustering node should expose shared feature and label selection: " +
                  TypeId(type));

        const auto support = cyxwiz::ResolvePipelineRuntimeSupport(type);
        CheckRuntimeOwnerContract(
            support,
            cyxwiz::PipelineRuntimeSupportMode::OperatorBacked,
            cyxwiz::PipelineRuntimeImplementationOwner::PipelineOperatorFactory,
            "clustering node " + TypeId(type));

        auto op = cyxwiz::PipelineOperatorFactory::Instance().Create(type);
        Check(op != nullptr,
              "clustering metadata should have a pipeline operator: " +
                  TypeId(type));
        std::map<std::string, std::string> params;
        for (const auto& parameter : meta->parameters) {
            params.emplace(parameter.name, parameter.default_value);
        }
        std::string error;
        Check(op->Configure(params, error),
              "clustering metadata defaults should configure its operator: " +
                  TypeId(type) + ": " + error);
    }

    const auto* kmeans = metadata.GetMetadata(gui::NodeType::KMeansCluster);
    const auto* dbscan = metadata.GetMetadata(gui::NodeType::DBSCANCluster);
    const auto* hierarchical =
        metadata.GetMetadata(gui::NodeType::HierarchicalCluster);
    const auto* gmm = metadata.GetMetadata(gui::NodeType::GMMCluster);

    Check(kmeans->parameters.size() == 9 &&
              ParameterMatches(kmeans, "standardise", "bool", "false") &&
              ParameterMatches(kmeans, "n_clusters", "int", "8") &&
              ParameterMatches(kmeans, "max_iter", "int", "300") &&
              ParameterMatches(kmeans, "init", "enum", "kmeans++") &&
              HasEnumValue(kmeans, "init", "random") &&
              ParameterMatches(kmeans, "n_init", "int", "10") &&
              ParameterMatches(kmeans, "tol", "float", "0.0001") &&
              ParameterMatches(kmeans, "seed", "int", "0") &&
              !HasParameter(kmeans, "random_state"),
          "KMeans metadata should match every consumed operator field");
    Check(dbscan->parameters.size() == 6 &&
              ParameterMatches(dbscan, "standardise", "bool", "false") &&
              ParameterMatches(dbscan, "eps", "float", "0.5") &&
              ParameterMatches(dbscan, "min_samples", "int", "5") &&
              ParameterMatches(dbscan, "metric", "enum", "euclidean") &&
              HasEnumValue(dbscan, "metric", "cosine"),
          "DBSCAN metadata should match every consumed operator field");
    Check(hierarchical->parameters.size() == 6 &&
              ParameterMatches(hierarchical, "standardise", "bool", "false") &&
              ParameterMatches(hierarchical, "n_clusters", "int", "3") &&
              ParameterMatches(hierarchical, "linkage", "enum", "ward") &&
              HasEnumValue(hierarchical, "linkage", "single") &&
              ParameterMatches(hierarchical, "metric", "enum", "euclidean"),
          "Hierarchical metadata should match every consumed operator field");
    Check(gmm->parameters.size() == 10 &&
              ParameterMatches(gmm, "standardise", "bool", "false") &&
              ParameterMatches(gmm, "probabilities", "bool", "false") &&
              ParameterMatches(gmm, "n_components", "int", "3") &&
              ParameterMatches(gmm, "covariance_type", "enum", "full") &&
              HasEnumValue(gmm, "covariance_type", "spherical") &&
              ParameterMatches(gmm, "max_iter", "int", "100") &&
              ParameterMatches(gmm, "tol", "float", "0.001") &&
              ParameterMatches(gmm, "n_init", "int", "1") &&
              ParameterMatches(gmm, "seed", "int", "0"),
          "GMM metadata should match every consumed operator field");
}

void CheckPcaContract(cyxwiz::NodeMetadataRegistry& metadata) {
    const auto* pca = metadata.GetMetadata(gui::NodeType::PCANode);
    Check(pca != nullptr &&
              pca->category == gui::NodeCategory::Analytics &&
              pca->status == cyxwiz::NodeImplementationStatus::Implemented,
          "PCA should have implemented Analytics metadata");
    Check(pca->inputs.size() == 1 &&
              HasInputType(pca, "Data", gui::PinType::Dataset) &&
              pca->outputs.size() == 2 &&
              HasOutputType(pca, "Transformed", gui::PinType::Dataset) &&
              HasOutputType(pca, "State", gui::PinType::State) &&
              !HasOutputType(pca, "Components", gui::PinType::Dataset),
          "PCA should expose only the table its operator materializes");
    Check(pca->parameters.size() == 8 &&
              ParameterMatches(pca, "operation_mode", "enum", "fit_transform") &&
              ParameterMatches(pca, "state_path", "file", "") &&
              ParameterMatches(pca, "keep_columns", "bool", "false") &&
              ParameterMatches(pca, "feature_cols", "string", "") &&
              ParameterMatches(pca, "label_col", "string", "") &&
              ParameterMatches(pca, "n_components", "int", "2") &&
              ParameterMatches(pca, "center", "bool", "true") &&
              ParameterMatches(pca, "scale", "bool", "false") &&
              !HasParameter(pca, "whiten"),
          "PCA metadata should match every consumed operator field (fitted state too) without whitening");

    const auto support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::PCANode);
    CheckRuntimeOwnerContract(
        support,
        cyxwiz::PipelineRuntimeSupportMode::OperatorBacked,
        cyxwiz::PipelineRuntimeImplementationOwner::PipelineOperatorFactory,
        "PCA");

    auto op = cyxwiz::PipelineOperatorFactory::Instance().Create(
        gui::NodeType::PCANode);
    Check(op != nullptr, "PCA metadata should have a pipeline operator");
    std::map<std::string, std::string> params;
    for (const auto& parameter : pca->parameters) {
        params.emplace(parameter.name, parameter.default_value);
    }
    std::string error;
    Check(op->Configure(params, error),
          "PCA metadata defaults should configure its operator: " + error);
}

void CheckClassicalRegressionFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    const std::vector<gui::NodeType> types = {
        gui::NodeType::LinearRegressionNode,
        gui::NodeType::PolynomialRegressionNode,
    };

    for (const auto type : types) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr &&
                  meta->category == gui::NodeCategory::Analytics &&
                  meta->status == cyxwiz::NodeImplementationStatus::Implemented,
              "regression node should have implemented Analytics metadata: " +
                  TypeId(type));
        Check(meta->inputs.size() == 1 &&
                  HasInputType(meta, "Data", gui::PinType::Dataset) &&
                  meta->outputs.size() == 2 &&
                  HasOutputType(meta, "Fitted", gui::PinType::Dataset) &&
                  HasOutputType(meta, "Model", gui::PinType::Parameters),
              "regression fit should expose table and fitted Model outputs: " +
                  TypeId(type));
        Check(FindParameter(meta, "target_col") != nullptr &&
                  FindParameter(meta, "target_col")->required,
              "regression node should require its target column: " +
                  TypeId(type));

        const auto support = cyxwiz::ResolvePipelineRuntimeSupport(type);
        CheckRuntimeOwnerContract(
            support,
            cyxwiz::PipelineRuntimeSupportMode::OperatorBacked,
            cyxwiz::PipelineRuntimeImplementationOwner::PipelineOperatorFactory,
            "regression node " + TypeId(type));

        auto op = cyxwiz::PipelineOperatorFactory::Instance().Create(type);
        Check(op != nullptr,
              "regression metadata should have a pipeline operator: " +
                  TypeId(type));
        std::map<std::string, std::string> params;
        for (const auto& parameter : meta->parameters) {
            params.emplace(parameter.name, parameter.default_value);
        }
        params[type == gui::NodeType::LinearRegressionNode
                   ? "feature_cols"
                   : "feature_col"] = "x";
        params["target_col"] = "y";
        std::string error;
        Check(op->Configure(params, error),
              "regression metadata contract should configure its operator: " +
                  TypeId(type) + ": " + error);
    }

    const auto* linear =
        metadata.GetMetadata(gui::NodeType::LinearRegressionNode);
    const auto* polynomial =
        metadata.GetMetadata(gui::NodeType::PolynomialRegressionNode);
    Check(linear->parameters.size() == 3 &&
              FindParameter(linear, "feature_cols") != nullptr &&
              FindParameter(linear, "feature_cols")->required &&
              ParameterMatches(linear, "fit_intercept", "bool", "true") &&
              FindParameter(linear, "fit_intercept")->group == "Fit Options",
          "LinearRegression metadata should match every consumed operator field");
    Check(polynomial->parameters.size() == 3 &&
              FindParameter(polynomial, "feature_col") != nullptr &&
              FindParameter(polynomial, "feature_col")->required &&
              ParameterMatches(polynomial, "degree", "int", "2") &&
              FindParameter(polynomial, "degree")->validation == "1-6" &&
              FindParameter(polynomial, "degree")->group == "Fit Options",
          "PolynomialRegression metadata should match its 1-6 degree contract");

    const auto* predictor =
        metadata.GetMetadata(gui::NodeType::RegressionModelPredictor);
    Check(predictor != nullptr && predictor->inputs.size() == 2 &&
              HasInputType(predictor, "Data", gui::PinType::Dataset) &&
              HasInputType(predictor, "Model", gui::PinType::Parameters) &&
              HasOutputType(predictor, "Predictions", gui::PinType::Dataset) &&
              ParameterMatches(predictor, "prediction_col", "string", "prediction"),
          "RegressionModelPredictor should consume Data plus the fitted Model artifact");
    const auto predictor_support = cyxwiz::ResolvePipelineRuntimeSupport(
        gui::NodeType::RegressionModelPredictor);
    CheckRuntimeOwnerContract(
        predictor_support,
        cyxwiz::PipelineRuntimeSupportMode::OperatorBacked,
        cyxwiz::PipelineRuntimeImplementationOwner::PipelineOperatorFactory,
        "RegressionModelPredictor");
    Check(predictor_support.required_input_count == 2,
          "RegressionModelPredictor should require Data and Model links");

    const auto* svr = metadata.GetMetadata(gui::NodeType::SVMRegressor);
    Check(svr != nullptr && svr->status == cyxwiz::NodeImplementationStatus::Implemented &&
              svr->inputs.size() == 1 && HasInputType(svr, "Data", gui::PinType::Dataset) &&
              HasOutputType(svr, "Predictions", gui::PinType::Dataset) &&
              HasOutputType(svr, "Model", gui::PinType::Parameters) &&
              svr->parameters.size() == 11 &&
              ParameterMatches(svr, "epsilon", "float", "0.1") &&
              ParameterMatches(svr, "kernel", "enum", "rbf") &&
              ParameterMatches(svr, "gamma", "string", "scale"),
          "SVMRegressor should expose the table contract and every consumed field");
    CheckRuntimeOwnerContract(
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::SVMRegressor),
        cyxwiz::PipelineRuntimeSupportMode::OperatorBacked,
        cyxwiz::PipelineRuntimeImplementationOwner::PipelineOperatorFactory,
        "SVMRegressor");
    auto svr_op = cyxwiz::PipelineOperatorFactory::Instance().Create(gui::NodeType::SVMRegressor);
    std::string svr_error;
    Check(svr_op && svr_op->Configure({{"target_col", "y"}}, svr_error) &&
              !svr_op->Configure({{"target_col", "y"}, {"epsilon", "-0.1"}}, svr_error),
          "SVMRegressor configures from defaults and refuses a negative epsilon");

    // The classic Cox model (TOFIX269 269.2): a time and an event column in,
    // the risk, the Model and the coefficients out.
    const auto* cox = metadata.GetMetadata(gui::NodeType::CoxModel);
    Check(cox != nullptr && cox->status == cyxwiz::NodeImplementationStatus::Implemented &&
              cox->category == gui::NodeCategory::Analytics && cox->inputs.size() == 1 &&
              HasInputType(cox, "Data", gui::PinType::Dataset) && cox->outputs.size() == 3 &&
              HasOutputType(cox, "Predictions", gui::PinType::Dataset) &&
              HasOutputType(cox, "Model", gui::PinType::Parameters) &&
              HasOutputType(cox, "Coefficients", gui::PinType::Dataset) && cox->parameters.size() == 10 &&
              ParameterMatches(cox, "target_col", "column", "") && ParameterMatches(cox, "event_column", "column", "") &&
              ParameterMatches(cox, "penalizer", "float", "0.0") && ParameterMatches(cox, "ties", "enum", "efron") &&
              ParameterMatches(cox, "prediction_col", "string", "risk"),
          "CoxModel should expose the table contract and every consumed field");
    // The penalizer has two parts (TOFIX274 274.3): its label says no longer
    // "(L2)", and the L1 share follows it in the Model group, 0 to 1.
    {
        const auto* penalizer = FindParameter(cox, "penalizer");
        const auto* l1_ratio = FindParameter(cox, "l1_ratio");
        size_t penalizer_at = 0, l1_ratio_at = 0;
        for (size_t i = 0; cox != nullptr && i < cox->parameters.size(); ++i) {
            if (cox->parameters[i].name == "penalizer") penalizer_at = i;
            if (cox->parameters[i].name == "l1_ratio") l1_ratio_at = i;
        }
        Check(penalizer != nullptr && penalizer->display_name == "Penalizer" && penalizer->group == "Model",
              "CoxModel penalizer: expected the label 'Penalizer' in the Model group, found '" +
                  (penalizer ? penalizer->display_name + "' in '" + penalizer->group : std::string("no parameter")) +
                  "'");
        Check(l1_ratio != nullptr && ParameterMatches(cox, "l1_ratio", "float", "0.0") &&
                  l1_ratio->display_name == "L1 share" && l1_ratio->group == "Model" &&
                  l1_ratio->validation == "0.0-1.0" && l1_ratio_at == penalizer_at + 1 &&
                  l1_ratio->description.find("exactly 0") != std::string::npos,
              "CoxModel l1_ratio: expected a float 'L1 share' (default 0.0, 0.0-1.0, Model group) right after the "
              "penalizer, found " +
                  (l1_ratio ? "'" + l1_ratio->display_name + "' of type " + l1_ratio->type + ", default " +
                                  l1_ratio->default_value + ", at " + std::to_string(l1_ratio_at) + " (penalizer at " +
                                  std::to_string(penalizer_at) + ")"
                            : std::string("no parameter")));
    }
    CheckRuntimeOwnerContract(
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::CoxModel),
        cyxwiz::PipelineRuntimeSupportMode::OperatorBacked,
        cyxwiz::PipelineRuntimeImplementationOwner::PipelineOperatorFactory,
        "CoxModel");
    auto cox_op = cyxwiz::PipelineOperatorFactory::Instance().Create(gui::NodeType::CoxModel);
    std::string cox_error;
    Check(cox_op && cox_op->Configure({{"target_col", "t"}, {"event_column", "e"}}, cox_error) &&
              !cox_op->Configure({{"target_col", "t"}}, cox_error) &&
              !cox_op->Configure({{"target_col", "t"}, {"event_column", "e"}, {"penalizer", "-1"}}, cox_error) &&
              !cox_op->Configure({{"target_col", "t"}, {"event_column", "e"}, {"ties", "exact"}}, cox_error) &&
              cox_op->Configure({{"target_col", "t"}, {"event_column", "e"}, {"l1_ratio", "1"}}, cox_error) &&
              !cox_op->Configure({{"target_col", "t"}, {"event_column", "e"}, {"l1_ratio", "1.01"}}, cox_error),
          "CoxModel configures from defaults and with an L1 share of 1, and refuses no event column, a negative "
          "penalizer, unknown ties and an L1 share above 1");
}

// TOFIX145 Group C: the classic ML classifiers are table-path operators like
// the tree family: Data in, Predictions plus the saved Model out.
// The fitted model is always saved, so a graph need not consume the Model pin:
// it is optional, or the compiler fails every graph that only uses Predictions.
bool ModelOutputOptional(const cyxwiz::NodeMetadata* meta) {
    if (!meta) return false;
    for (const auto& output : meta->outputs) {
        if (output.name == "Model") return !output.required;
    }
    return false;
}

void CheckModelOutputsOptional(cyxwiz::NodeMetadataRegistry& metadata) {
    for (const auto type : {gui::NodeType::DecisionTreeClassifier, gui::NodeType::RandomForestClassifier,
                            gui::NodeType::GradientBoostingClassifier, gui::NodeType::NaiveBayesClassifier,
                            gui::NodeType::KNNClassifier, gui::NodeType::LogisticRegressionNode,
                            gui::NodeType::SVMClassifier, gui::NodeType::SVMRegressor,
                            gui::NodeType::CoxModel, gui::NodeType::LinearRegressionNode,
                            gui::NodeType::PolynomialRegressionNode}) {
        Check(ModelOutputOptional(metadata.GetMetadata(type)),
              "a fitted model output should be optional: " + TypeId(type));
    }
}

void CheckClassicMLClassifierFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    const std::vector<gui::NodeType> types = {
        gui::NodeType::NaiveBayesClassifier,
        gui::NodeType::KNNClassifier,
        gui::NodeType::LogisticRegressionNode,
        gui::NodeType::SVMClassifier,
    };
    for (const auto type : types) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr &&
                  meta->category == gui::NodeCategory::Analytics &&
                  meta->status == cyxwiz::NodeImplementationStatus::Implemented &&
                  cyxwiz::CanAddNodeToGraph(*meta),
              "classic ML classifier should be implemented Analytics: " +
                  TypeId(type));
        Check(meta->inputs.size() == 1 &&
                  HasInputType(meta, "Data", gui::PinType::Dataset) &&
                  meta->outputs.size() == 2 &&
                  HasOutputType(meta, "Predictions", gui::PinType::Dataset) &&
                  HasOutputType(meta, "Model", gui::PinType::Parameters),
              "classic ML classifier should expose table-in, predictions + model out: " +
                  TypeId(type));
        Check(FindParameter(meta, "target_col") != nullptr &&
                  FindParameter(meta, "target_col")->required &&
                  ParameterMatches(meta, "feature_cols", "string", "") &&
                  ParameterMatches(meta, "prediction_col", "string", "prediction") &&
                  ParameterMatches(meta, "probability_columns", "bool", "false") &&
                  ParameterMatches(meta, "model_path", "string", ""),
              "classic ML classifier should expose the shared table/artifact fields: " +
                  TypeId(type));
        CheckRuntimeOwnerContract(
            cyxwiz::ResolvePipelineRuntimeSupport(type),
            cyxwiz::PipelineRuntimeSupportMode::OperatorBacked,
            cyxwiz::PipelineRuntimeImplementationOwner::PipelineOperatorFactory,
            "classic ML classifier " + TypeId(type));
        auto op = cyxwiz::PipelineOperatorFactory::Instance().Create(type);
        Check(op != nullptr,
              "classic ML classifier should have a pipeline operator: " + TypeId(type));
        std::map<std::string, std::string> params;
        for (const auto& parameter : meta->parameters) {
            params.emplace(parameter.name, parameter.default_value);
        }
        params["target_col"] = "target";
        std::string error;
        Check(op && op->Configure(params, error),
              "classic ML classifier defaults should configure its operator: " +
                  TypeId(type) + ": " + error);
    }

    const auto* naive_bayes =
        metadata.GetMetadata(gui::NodeType::NaiveBayesClassifier);
    Check(naive_bayes->parameters.size() == 6 &&
              ParameterMatches(naive_bayes, "var_smoothing", "float", "1e-9"),
          "Naive Bayes metadata should match every consumed operator field");
    auto naive_bayes_op = cyxwiz::PipelineOperatorFactory::Instance().Create(
        gui::NodeType::NaiveBayesClassifier);
    std::string error;
    Check(naive_bayes_op &&
              !naive_bayes_op->Configure({{"target_col", "y"}, {"var_smoothing", "-1"}}, error) &&
              error.find("var_smoothing") != std::string::npos,
          "Naive Bayes should refuse a negative var_smoothing");

    const auto* knn = metadata.GetMetadata(gui::NodeType::KNNClassifier);
    Check(knn->parameters.size() == 8 &&
              ParameterMatches(knn, "n_neighbors", "int", "5") &&
              ParameterMatches(knn, "weights", "enum", "uniform") &&
              ParameterMatches(knn, "metric", "enum", "euclidean"),
          "KNN metadata should match every consumed operator field");
    auto knn_op = cyxwiz::PipelineOperatorFactory::Instance().Create(
        gui::NodeType::KNNClassifier);
    Check(knn_op && !knn_op->Configure({{"target_col", "y"}, {"n_neighbors", "0"}}, error) &&
              !knn_op->Configure({{"target_col", "y"}, {"metric", "chebyshev"}}, error),
          "KNN should refuse zero neighbours and an unknown metric");

    const auto* logistic = metadata.GetMetadata(gui::NodeType::LogisticRegressionNode);
    Check(logistic->parameters.size() == 8 &&
              ParameterMatches(logistic, "C", "float", "1.0") &&
              ParameterMatches(logistic, "max_iter", "int", "100") &&
              ParameterMatches(logistic, "tol", "float", "1e-4") &&
              !HasParameter(logistic, "solver"),
          "Logistic metadata should match every consumed operator field");
    auto logistic_op = cyxwiz::PipelineOperatorFactory::Instance().Create(
        gui::NodeType::LogisticRegressionNode);
    Check(logistic_op && !logistic_op->Configure({{"target_col", "y"}, {"C", "0"}}, error) &&
              !logistic_op->Configure({{"target_col", "y"}, {"max_iter", "0"}}, error),
          "Logistic should refuse C = 0 and max_iter = 0");

    const auto* svm = metadata.GetMetadata(gui::NodeType::SVMClassifier);
    Check(svm->parameters.size() == 12 &&
              ParameterMatches(svm, "random_state", "int", "0") &&
              ParameterMatches(svm, "C", "float", "1.0") &&
              ParameterMatches(svm, "kernel", "enum", "rbf") &&
              ParameterMatches(svm, "gamma", "string", "scale") &&
              ParameterMatches(svm, "degree", "int", "3") &&
              ParameterMatches(svm, "coef0", "float", "0.0") &&
              ParameterMatches(svm, "tol", "float", "1e-3"),
          "SVM metadata should match every consumed operator field");
    auto svm_op = cyxwiz::PipelineOperatorFactory::Instance().Create(gui::NodeType::SVMClassifier);
    Check(svm_op && svm_op->Configure({{"target_col", "y"}, {"gamma", "0.5"}}, error) &&
              svm_op->Configure({{"target_col", "y"}, {"gamma", "auto"}}, error) &&
              !svm_op->Configure({{"target_col", "y"}, {"gamma", "fast"}}, error) &&
              !svm_op->Configure({{"target_col", "y"}, {"gamma", "-1"}}, error) &&
              !svm_op->Configure({{"target_col", "y"}, {"kernel", "laplacian"}}, error) &&
              !svm_op->Configure({{"target_col", "y"}, {"random_state", "-1"}}, error),
          "SVM gamma takes scale, auto or a positive number; kernels are sklearn's four; random_state >= 0");
}

// TOFIX140 A3: scheduler nodes compile into TrainingConfiguration::scheduler.
void CheckSchedulerFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    const std::vector<gui::NodeType> types = {
        gui::NodeType::StepLR,
        gui::NodeType::CosineAnnealing,
        gui::NodeType::ReduceOnPlateau,
        gui::NodeType::ExponentialLR,
        gui::NodeType::WarmupScheduler,
    };

    for (const auto type : types) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr &&
                  meta->status == cyxwiz::NodeImplementationStatus::Implemented &&
                  cyxwiz::CanAddNodeToGraph(*meta),
              "scheduler should be implemented and addable: " + TypeId(type));
        Check(meta->inputs.size() == 1 &&
                  HasInputType(meta, "Optimizer", gui::PinType::Optimizer) &&
                  meta->outputs.empty(),
              "scheduler takes the optimizer's State and has no output: " +
                  TypeId(type));
        Check(meta->help_text.find("torch.optim.lr_scheduler") != std::string::npos,
              "scheduler help should name its PyTorch counterpart: " + TypeId(type));

        const auto support =
            cyxwiz::ResolvePipelineTrainingBackendSupport(type);
        Check(support.compile_supported && support.training_supported,
              "scheduler should compile and train: " + TypeId(type));
    }

    const auto* step = metadata.GetMetadata(gui::NodeType::StepLR);
    const auto* cosine =
        metadata.GetMetadata(gui::NodeType::CosineAnnealing);
    const auto* plateau =
        metadata.GetMetadata(gui::NodeType::ReduceOnPlateau);
    const auto* exponential =
        metadata.GetMetadata(gui::NodeType::ExponentialLR);
    const auto* warmup =
        metadata.GetMetadata(gui::NodeType::WarmupScheduler);
    Check(step->parameters.size() == 2 &&
              ParameterMatches(step, "step_size", "int", "10") &&
              ParameterMatches(step, "gamma", "float", "0.1"),
          "StepLR parameters");
    Check(cosine->parameters.size() == 2 &&
              ParameterMatches(cosine, "T_max", "int", "100") &&
              ParameterMatches(cosine, "eta_min", "float", "0.0"),
          "CosineAnnealing parameters");
    Check(plateau->parameters.size() == 4 &&
              ParameterMatches(plateau, "factor", "float", "0.1") &&
              ParameterMatches(plateau, "patience", "int", "10") &&
              ParameterMatches(plateau, "threshold", "float", "0.0001") &&
              ParameterMatches(plateau, "min_lr", "float", "0.0"),
          "ReduceOnPlateau parameters (it watches the validation loss: no mode)");
    Check(exponential->parameters.size() == 1 &&
              ParameterMatches(exponential, "gamma", "float", "0.95"),
          "ExponentialLR parameters");
    Check(warmup->parameters.size() == 2 &&
              ParameterMatches(warmup, "warmup_epochs", "int", "5") &&
              ParameterMatches(warmup, "start_factor", "float", "0.1"),
          "Warmup parameters (torch LinearLR)");
}

void CheckRegularizationFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    const std::vector<gui::NodeType> types = {
        gui::NodeType::L1Regularization,
        gui::NodeType::L2Regularization,
        gui::NodeType::ElasticNet,
    };

    for (const auto type : types) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr &&
                  meta->status == cyxwiz::NodeImplementationStatus::Implemented &&
                  cyxwiz::CanAddNodeToGraph(*meta),
              "regularization should be implemented and addable: " + TypeId(type));
        Check(meta->inputs.size() == 1 &&
                  HasInputType(meta, "Loss", gui::PinType::Loss) &&
                  meta->outputs.size() == 1 &&
                  HasOutputType(meta, "Loss", gui::PinType::Loss),
              "regularization sits between the loss and the optimizer: " +
                  TypeId(type));
        Check(meta->help_text.find("loss = ") != std::string::npos,
              "regularization help should state its PyTorch loss term: " +
                  TypeId(type));

        const auto support =
            cyxwiz::ResolvePipelineTrainingBackendSupport(type);
        Check(support.compile_supported && support.training_supported,
              "regularization should compile and train: " + TypeId(type));
        Check(cyxwiz::PipelineOperatorFactory::Instance().Create(type) == nullptr,
              "regularization is a training term, not a PipelineExecutor operator: " +
                  TypeId(type));
    }

    const auto* l1 = metadata.GetMetadata(gui::NodeType::L1Regularization);
    const auto* l2 = metadata.GetMetadata(gui::NodeType::L2Regularization);
    const auto* elastic = metadata.GetMetadata(gui::NodeType::ElasticNet);
    Check(l1->parameters.size() == 1 &&
              ParameterMatches(l1, "lambda", "float", "0.01"),
          "L1 parameters");
    Check(l2->parameters.size() == 1 &&
              ParameterMatches(l2, "lambda", "float", "0.01") &&
              l2->help_text.find("weight_decay") != std::string::npos,
          "L2 parameters and its relation to weight_decay");
    Check(elastic->parameters.size() == 2 &&
              ParameterMatches(elastic, "lambda", "float", "0.01") &&
              ParameterMatches(elastic, "l1_ratio", "float", "0.5"),
          "Elastic Net parameters");
}

void CheckClassicalTreeFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    const std::vector<gui::NodeType> training_types = {
        gui::NodeType::DecisionTreeClassifier,
        gui::NodeType::RandomForestClassifier,
        gui::NodeType::GradientBoostingClassifier,
    };

    for (const auto type : training_types) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr &&
                  meta->category == gui::NodeCategory::Analytics &&
                  meta->status == cyxwiz::NodeImplementationStatus::Implemented,
              "tree classifier should have implemented Analytics metadata: " +
                  TypeId(type));
        // Data in; Predictions out plus the fitted Model for the Plot node
        // (TOFIX134 P4.7 draws the trees from it).
        Check(meta->inputs.size() == 1 &&
                  HasInputType(meta, "Data", gui::PinType::Dataset) &&
                  meta->outputs.size() == 2 &&
                  HasOutputType(meta, "Predictions", gui::PinType::Dataset) &&
                  HasOutputType(meta, "Model", gui::PinType::Parameters) &&
                  !HasInputType(meta, "Labels", gui::PinType::Labels),
              "tree classifier should expose table-in, predictions + model out: " +
                  TypeId(type));
        Check(FindParameter(meta, "target_col") != nullptr &&
                  FindParameter(meta, "target_col")->required &&
                  ParameterMatches(meta, "feature_cols", "string", "") &&
                  ParameterMatches(meta, "prediction_col", "string", "prediction") &&
                  ParameterMatches(meta, "model_path", "string", ""),
              "tree classifier should expose its shared table/artifact fields: " +
                  TypeId(type));

        const auto support = cyxwiz::ResolvePipelineRuntimeSupport(type);
        CheckRuntimeOwnerContract(
            support,
            cyxwiz::PipelineRuntimeSupportMode::OperatorBacked,
            cyxwiz::PipelineRuntimeImplementationOwner::PipelineOperatorFactory,
            "tree classifier " + TypeId(type));

        auto op = cyxwiz::PipelineOperatorFactory::Instance().Create(type);
        Check(op != nullptr,
              "tree classifier metadata should have a pipeline operator: " +
                  TypeId(type));
        std::map<std::string, std::string> params;
        for (const auto& parameter : meta->parameters) {
            params.emplace(parameter.name, parameter.default_value);
        }
        params["target_col"] = "target";
        std::string error;
        Check(op->Configure(params, error),
              "tree classifier metadata defaults should configure its operator: " +
                  TypeId(type) + ": " + error);
    }

    const auto* decision =
        metadata.GetMetadata(gui::NodeType::DecisionTreeClassifier);
    const auto* forest =
        metadata.GetMetadata(gui::NodeType::RandomForestClassifier);
    const auto* boosting =
        metadata.GetMetadata(gui::NodeType::GradientBoostingClassifier);
    const auto* predictor =
        metadata.GetMetadata(gui::NodeType::TreeModelPredictor);
    Check(decision->parameters.size() == 8 &&
              ParameterMatches(decision, "max_depth", "int", "10") &&
              ParameterMatches(decision, "min_samples_split", "int", "2") &&
              ParameterMatches(decision, "min_samples_leaf", "int", "1") &&
              ParameterMatches(decision, "criterion", "enum", "gini"),
          "DecisionTree metadata should match every consumed operator field");
    Check(forest->parameters.size() == 11 &&
              ParameterMatches(forest, "n_estimators", "int", "100") &&
              ParameterMatches(forest, "max_features", "enum", "sqrt") &&
              ParameterMatches(forest, "seed", "int", "42"),
          "RandomForest metadata should match every consumed operator field");
    Check(boosting->parameters.size() == 16 &&
              ParameterMatches(boosting, "objective", "enum", "classes") &&
              ParameterMatches(boosting, "event_column", "string", "") &&
              FindParameter(boosting, "event_column")->required &&
              ParameterMatches(boosting, "n_estimators", "int", "100") &&
              ParameterMatches(boosting, "learning_rate", "float", "0.1") &&
              ParameterMatches(boosting, "max_depth", "int", "3") &&
              ParameterMatches(boosting, "min_samples_split", "int", "2") &&
              ParameterMatches(boosting, "min_samples_leaf", "int", "1") &&
              ParameterMatches(boosting, "min_child_weight", "float", "1") &&
              ParameterMatches(boosting, "l2", "float", "0") &&
              ParameterMatches(boosting, "subsample", "float", "1") &&
              ParameterMatches(boosting, "colsample", "float", "1") &&
              ParameterMatches(boosting, "seed", "int", "42"),
          "GradientBoosting metadata should match every consumed operator field");
    // Properties groups in the order Model, Columns, Output, Trees, Artifact
    // (a group shows where its first field is), each field with its label.
    {
        const std::vector<std::array<std::string, 3>> expected = {
            {"objective", "Objective", "Model"},
            {"target_col", "Target column", "Columns"},
            {"event_column", "Event column", "Columns"},
            {"feature_cols", "Feature columns", "Columns"},
            {"prediction_col", "Prediction column", "Output"},
            {"n_estimators", "Rounds", "Trees"},
            {"learning_rate", "Learning rate", "Trees"},
            {"max_depth", "Max depth", "Trees"},
            {"min_samples_split", "Min rows to split", "Trees"},
            {"min_samples_leaf", "Min rows in a leaf", "Trees"},
            {"min_child_weight", "Min leaf weight", "Trees"},
            {"l2", "L2 on leaves", "Trees"},
            {"subsample", "Row share per round", "Trees"},
            {"colsample", "Column share per tree", "Trees"},
            {"seed", "Seed", "Trees"},
            {"model_path", "Save model path", "Artifact"},
        };
        Check(boosting->parameters.size() == expected.size(),
              "GradientBoosting metadata lists every field once");
        for (size_t i = 0; i < expected.size() && i < boosting->parameters.size(); ++i) {
            const auto& parameter = boosting->parameters[i];
            Check(parameter.name == expected[i][0] &&
                      parameter.display_name == expected[i][1] &&
                      parameter.group == expected[i][2],
                  "GradientBoosting field " + std::to_string(i) + " should be " +
                      expected[i][0] + " '" + expected[i][1] + "' in " +
                      expected[i][2] + ", not " + parameter.name + " '" +
                      parameter.display_name + "' in " + parameter.group);
        }
        const auto* objective = FindParameter(boosting, "objective");
        Check(objective != nullptr &&
                  objective->enum_values ==
                      std::vector<std::string>{"classes", "numbers", "time_to_event"} &&
                  objective->enum_labels ==
                      std::vector<std::string>{"classes", "numbers", "time to event"},
              "GradientBoosting objective offers classes, numbers and time to event");
    }
    Check(predictor != nullptr && predictor->inputs.size() == 1 &&
              predictor->outputs.size() == 1 &&
              predictor->parameters.size() == 3 &&
              FindParameter(predictor, "model_path") != nullptr &&
              FindParameter(predictor, "model_path")->required &&
              ParameterMatches(predictor, "prediction_col", "string", "prediction"),
          "TreeModelPredictor should expose its required artifact table contract");

    auto predictor_op = cyxwiz::PipelineOperatorFactory::Instance().Create(
        gui::NodeType::TreeModelPredictor);
    std::string predictor_error;
    Check(predictor_op != nullptr &&
              predictor_op->Configure({{"model_path", "model.json"}},
                                      predictor_error),
          "TreeModelPredictor metadata contract should configure its operator: " +
              predictor_error);
}

void CheckClassicalTreeMigrationGuard() {
    const nlohmann::json legacy_graph = nlohmann::json::object();
    Check(gui::detail::PreserveLegacyClassicalTreeTablePins(legacy_graph),
          "unversioned graphs should use classical-tree pin migration");
    const nlohmann::json current_graph = {
        {"classical_tree_table_contract_version",
         gui::detail::kCurrentClassicalTreeTableContractVersion}};
    Check(!gui::detail::PreserveLegacyClassicalTreeTablePins(current_graph),
          "current classical-tree graphs should use truthful table pins");

    int resolved_index = -1;
    Check(gui::detail::ResolveLegacyClassicalTreeOutputPinIndex(
              {{"from_pin_index", 1}}, resolved_index) &&
              resolved_index == 0,
          "legacy tree Predictions output should migrate from index 1 to 0");
    Check(!gui::detail::ResolveLegacyClassicalTreeOutputPinIndex(
              {{"from_pin_index", 0}}, resolved_index),
          "legacy fictional tree Model output must not become Predictions");
}

void CheckStaticCreationAdapter(cyxwiz::NodeMetadataRegistry& metadata) {
    for (const auto* meta : metadata.GetAllMetadata()) {
        Check(meta != nullptr,
              "creation-adapter traversal returned null metadata");
        const auto type = meta->type;
        gui::MLNode created;
        created.type = type;
        int next_pin_id = 100;
        cyxwiz::ApplyStaticNodeMetadataContract(*meta, created, next_pin_id);

        Check(created.category == meta->category,
              "creation adapter category drift: " + TypeId(type));
        Check(created.inputs.size() == meta->inputs.size() &&
                  created.outputs.size() == meta->outputs.size(),
              "creation adapter pin-count drift: " + TypeId(type));
        Check(created.parameters.size() == meta->parameters.size(),
              "creation adapter parameter-count drift: " + TypeId(type));

        for (std::size_t i = 0; i < meta->inputs.size(); ++i) {
            const auto& port = meta->inputs[i];
            const auto& pin = created.inputs[i];
            Check(pin.name == port.name && pin.type == port.type &&
                      pin.is_input && pin.is_required == port.required &&
                      pin.description == port.description,
                  "creation adapter input-pin drift: " + TypeId(type));
        }
        for (std::size_t i = 0; i < meta->outputs.size(); ++i) {
            const auto& port = meta->outputs[i];
            const auto& pin = created.outputs[i];
            Check(pin.name == port.name && pin.type == port.type &&
                      !pin.is_input && pin.is_required == port.required &&
                      pin.description == port.description,
                  "creation adapter output-pin drift: " + TypeId(type));
        }
        for (const auto& parameter : meta->parameters) {
            const auto it = created.parameters.find(parameter.name);
            Check(it != created.parameters.end() &&
                      it->second == parameter.default_value,
                  "creation adapter parameter-default drift: " +
                      TypeId(type) + "." + parameter.name);
        }
    }
}

void CheckPreprocessingScalerEncoderFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    const auto* minmax = metadata.GetMetadata(gui::NodeType::MinMaxScaler);
    // columns, label_col, exclude_columns, min, max + the Mode and the state
    // file (TOFIX129 D2, TOFIX253).
    Check(minmax != nullptr && minmax->parameters.size() == 7,
          "MinMaxScaler should declare every operator parameter");
    Check(ParameterMatches(minmax, "columns", "string", "") &&
              ParameterMatches(minmax, "label_col", "string", "") &&
              ParameterMatches(minmax, "min", "float", "0.0") &&
              ParameterMatches(minmax, "max", "float", "1.0"),
          "MinMaxScaler metadata defaults should match its operator");

    const auto* robust = metadata.GetMetadata(gui::NodeType::RobustScaler);
    Check(robust != nullptr && robust->parameters.size() == 9,
          "RobustScaler should declare every operator parameter");
    Check(ParameterMatches(robust, "columns", "string", "") &&
              ParameterMatches(robust, "label_col", "string", "") &&
              ParameterMatches(robust, "with_centering", "bool", "true") &&
              ParameterMatches(robust, "with_scaling", "bool", "true") &&
              ParameterMatches(robust, "quantile_min", "float", "25") &&
              ParameterMatches(robust, "quantile_max", "float", "75"),
          "RobustScaler metadata defaults should match its operator");
    for (const auto type : {gui::NodeType::MinMaxScaler, gui::NodeType::RobustScaler,
                            gui::NodeType::MaxAbsScaler, gui::NodeType::QuantileTransform,
                            gui::NodeType::PowerTransform}) {
        const auto* fitted = metadata.GetMetadata(type);
        Check(fitted != nullptr && ParameterMatches(fitted, "exclude_columns", "string", "") &&
                  ParameterMatches(fitted, "operation_mode", "enum", "fit_transform") &&
                  ParameterMatches(fitted, "state_path", "file", "") &&
                  !HasParameter(fitted, "save_state") && !HasParameter(fitted, "state_overwrite"),
              "every fitted column transform should declare the fitted-state parameters");
    }
    const auto* quantile = metadata.GetMetadata(gui::NodeType::QuantileTransform);
    Check(ParameterMatches(quantile, "output_distribution", "enum", "uniform") &&
              ParameterMatches(quantile, "n_quantiles", "int", "1000"),
          "QuantileTransform metadata defaults should match its operator");
    const auto* power = metadata.GetMetadata(gui::NodeType::PowerTransform);
    Check(ParameterMatches(power, "family", "enum", "yeo-johnson") &&
              ParameterMatches(power, "lambda_mode", "enum", "auto") &&
              ParameterMatches(power, "lambda", "float", "0"),
          "PowerTransform metadata defaults should match its operator");

    const auto* label = metadata.GetMetadata(gui::NodeType::LabelEncoder);
    const auto* ordinal = metadata.GetMetadata(gui::NodeType::OrdinalEncoder);
    const auto* target = metadata.GetMetadata(gui::NodeType::TargetEncoder);
    const auto* outlier = metadata.GetMetadata(gui::NodeType::OutlierDetector);
    Check(FindParameter(label, "column") != nullptr &&
              FindParameter(label, "column")->required,
          "LabelEncoder should require the column consumed by its operator");
    Check(FindParameter(ordinal, "columns") != nullptr &&
              FindParameter(ordinal, "columns")->required &&
              ParameterMatches(ordinal, "categories", "enum", "auto"),
          "OrdinalEncoder should require columns and expose its supported ordering");
    Check(FindParameter(target, "columns") != nullptr &&
              FindParameter(target, "columns")->required &&
              FindParameter(target, "target_col") != nullptr &&
              FindParameter(target, "target_col")->required &&
              ParameterMatches(target, "smoothing", "float", "1.0"),
          "TargetEncoder should require its categorical and numeric target columns");
    Check(outlier != nullptr && outlier->parameters.size() == 5 &&
              ParameterMatches(outlier, "columns", "string", "all") &&
              ParameterMatches(outlier, "label_col", "string", "") &&
              ParameterMatches(outlier, "method", "dropdown", "iqr") &&
              HasEnumValue(outlier, "method", "zscore") && HasEnumValue(outlier, "method", "modified_z") &&
              ParameterMatches(outlier, "threshold", "float", "1.5") &&
              ParameterMatches(outlier, "action", "dropdown", "flag") &&
              HasEnumValue(outlier, "action", "clip") && HasEnumValue(outlier, "action", "remove"),
          "OutlierDetector metadata should match its flag / clip / remove operator contract");

    const auto configure_defaults = [](const cyxwiz::NodeMetadata* meta,
                                       bool expected) {
        auto op = cyxwiz::PipelineOperatorFactory::Instance().Create(meta->type);
        Check(op != nullptr,
              "preprocessing metadata should have a pipeline operator: " +
                  TypeId(meta->type));
        std::map<std::string, std::string> params;
        for (const auto& parameter : meta->parameters) {
            params.emplace(parameter.name, parameter.default_value);
        }
        std::string error;
        Check(op->Configure(params, error) == expected,
              "preprocessing metadata defaults disagree with operator validation: " +
                  TypeId(meta->type));
    };

    configure_defaults(minmax, true);
    configure_defaults(robust, true);
    configure_defaults(label, false);
    configure_defaults(ordinal, false);
    configure_defaults(target, false);
    configure_defaults(outlier, true);
}

void CheckCoreLayerFamilyContract(cyxwiz::NodeMetadataRegistry& metadata) {
    const auto* output = metadata.GetMetadata(gui::NodeType::Output);
    Check(output != nullptr && output->inputs.size() == 1 &&
              output->outputs.size() == 1 &&
              HasInputType(output, "Input", gui::PinType::Tensor) &&
              HasOutputType(output, "Predictions", gui::PinType::Tensor) &&
              !output->outputs.front().required,
          "Output should preserve its terminal input and optional identity relay");
    Check(ParameterMatches(output, "num_classes", "int", "10") &&
              !HasParameter(output, "classes"),
          "Output metadata should own canonical num_classes without seeding its legacy alias");

    const auto* softmax = metadata.GetMetadata(gui::NodeType::Softmax);
    Check(softmax != nullptr && !HasParameter(softmax, "dim"),
          "Softmax must not expose a dimension ignored by SoftmaxModule");

    const auto* batch_norm = metadata.GetMetadata(gui::NodeType::BatchNorm);
    Check(ParameterMatches(batch_norm, "eps", "float", "1e-5") &&
              ParameterMatches(batch_norm, "momentum", "float", "0.1"),
          "BatchNorm metadata should match GraphCompiler parameter keys");
    Check(!HasParameter(batch_norm, "epsilon"),
          "BatchNorm must not seed the legacy epsilon spelling on new nodes");

    const auto* layer_norm = metadata.GetMetadata(gui::NodeType::LayerNorm);
    Check(ParameterMatches(layer_norm, "normalized_shape", "string", "") &&
              ParameterMatches(layer_norm, "eps", "float", "1e-5") &&
              ParameterMatches(layer_norm, "elementwise_affine", "bool", "true"),
          "LayerNorm metadata should match ModelBuilder's automatic shape contract");

    cyxwiz::NormalizationRegularizationConfiguration resolved;
    Check(!cyxwiz::ResolveNormalizationRegularizationConfiguration(
               gui::NodeType::Dropout, {{"rate", "0"}}, resolved) &&
              resolved.dropout_rate == 0.0f,
          "Dropout policy should preserve an explicit zero rate");
    Check(!cyxwiz::ResolveNormalizationRegularizationConfiguration(
               gui::NodeType::BatchNorm,
               {{"eps", "0.001"}, {"epsilon", "1e-3"},
                {"momentum", "0"}},
               resolved) &&
              std::fabs(resolved.epsilon - 0.001f) < 1e-8f &&
              resolved.momentum == 0.0f,
          "BatchNorm policy should accept equal epsilon aliases and preserve zero momentum");
    for (auto type : {gui::NodeType::BatchNorm, gui::NodeType::LayerNorm}) {
        for (const char* key : {"eps", "epsilon"}) {
            const auto error = cyxwiz::ResolveInvalidNormalizationRegularizationConfigurationReason(
                type, {{key, "1e-50"}});
            Check(error && error->find("Float32") != std::string::npos,
                  "a positive epsilon must stay positive after narrowing");
        }
        Check(!cyxwiz::ResolveNormalizationRegularizationConfiguration(type, {}, resolved) &&
                  resolved.epsilon == 1e-5f,
              "default normalization epsilon stays unchanged");
    }
    for (const char* value : {"1e-50", "0.9999999999"}) {
        Check(cyxwiz::ResolveInvalidNormalizationRegularizationConfigurationReason(
                  gui::NodeType::BatchNorm, {{"momentum", value}}).has_value() &&
                  cyxwiz::ResolveInvalidNormalizationRegularizationConfigurationReason(
                      gui::NodeType::Dropout, {{"rate", value}}).has_value(),
              "interior momentum and dropout rates must stay inside (0, 1) in Float32");
    }
    Check(!cyxwiz::ResolveNormalizationRegularizationConfiguration(
               gui::NodeType::BatchNorm, {{"momentum", "1"}, {"eps", "1e-30"}}, resolved) &&
              resolved.momentum == 1.0f && resolved.epsilon == 1e-30f,
          "explicit unit momentum and a small representable epsilon stay valid");
    Check(!cyxwiz::ResolveNormalizationRegularizationConfiguration(
               gui::NodeType::Dropout, {{"rate", "1"}}, resolved) && resolved.dropout_rate == 1.0f,
          "explicit unit dropout stays valid");
    Check(cyxwiz::ResolveInvalidNormalizationRegularizationConfigurationReason(
              gui::NodeType::BatchNorm,
              {{"eps", "1e-5"}, {"epsilon", "1e-4"}}).has_value(),
          "BatchNorm policy should reject conflicting epsilon aliases");
    Check(!cyxwiz::ResolveNormalizationRegularizationConfiguration(
               gui::NodeType::LayerNorm,
               {{"normalized_shape", "4, 8"},
                {"elementwise_affine", "false"}},
               resolved) &&
              !resolved.automatic_normalized_shape &&
              resolved.normalized_shape == std::vector<int>({4, 8}) &&
              !resolved.elementwise_affine,
          "LayerNorm policy should resolve exact trailing dimensions and affine state");
    Check(cyxwiz::ResolveInvalidNormalizationRegularizationConfigurationReason(
              gui::NodeType::LayerNorm,
              {{"normalized_shape", "4,-1"}}).has_value(),
          "LayerNorm policy should reject non-positive explicit dimensions");
}

void CheckShapeOperationFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    for (const auto type : {
             gui::NodeType::Reshape,
             gui::NodeType::View,
         }) {
        const auto* meta = metadata.GetMetadata(type);
        const auto* shape = FindParameter(meta, "shape");
        Check(shape != nullptr && shape->type == "string" &&
                  shape->default_value.empty() && shape->required,
              "Reshape/View should require a shape instead of seeding a "
              "rank-specific default: " + TypeId(type));
    }

    const auto* permute = metadata.GetMetadata(gui::NodeType::Permute);
    const auto* dims = FindParameter(permute, "dims");
    Check(dims != nullptr && dims->type == "string" &&
              dims->default_value.empty() && dims->required,
          "Permute should require an input-rank-specific dimension order");

    Check(ParameterMatches(metadata.GetMetadata(gui::NodeType::Squeeze),
                           "dim", "int", "-1"),
          "Squeeze should default to the compiler's all-singleton policy");
    Check(ParameterMatches(metadata.GetMetadata(gui::NodeType::Unsqueeze),
                           "dim", "int", "0"),
          "Unsqueeze should default to inserting the leading sample axis");

    for (const auto type : {
             gui::NodeType::TensorBroadcastTo,
             gui::NodeType::TensorExpand,
         }) {
        const auto* shape =
            FindParameter(metadata.GetMetadata(type), "shape");
        Check(shape != nullptr && shape->type == "string" &&
                  shape->default_value.empty() && shape->required,
              "broadcast shape operation should require a target shape: " +
                  TypeId(type));
    }

    const auto* index_select =
        metadata.GetMetadata(gui::NodeType::TensorIndexSelect);
    const auto* indices = FindParameter(index_select, "indices");
    Check(ParameterMatches(index_select, "dim", "int", "0") &&
              indices != nullptr && indices->type == "string" &&
              indices->default_value.empty() && indices->required,
          "TensorIndexSelect should expose a safe dimension and required indices");
}

void CheckTensorMathFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    for (const auto type : {
             gui::NodeType::TensorSum,
             gui::NodeType::TensorMean,
             gui::NodeType::TensorMax,
             gui::NodeType::TensorMin,
             gui::NodeType::TensorProd,
             gui::NodeType::TensorVar,
             gui::NodeType::TensorStd,
         }) {
        const auto* meta = metadata.GetMetadata(type);
        Check(ParameterMatches(meta, "dim", "int", "-1") &&
                  ParameterMatches(meta, "keepdim", "bool", "false"),
              "tensor reduction metadata should match compiler and "
              "ModelBuilder defaults: " + TypeId(type));
    }

    Check(ParameterMatches(metadata.GetMetadata(gui::NodeType::TensorPow),
                           "exponent", "float", "2.0"),
          "TensorPow metadata should match ModelBuilder's exponent default");

    const auto* clip = metadata.GetMetadata(gui::NodeType::TensorClip);
    Check(ParameterMatches(clip, "min", "float", "0.0") &&
              ParameterMatches(clip, "max", "float", "1.0"),
          "TensorClip metadata should match compiler and ModelBuilder bounds");

    for (const auto type : {
             gui::NodeType::TensorSqrt,
             gui::NodeType::TensorExp,
             gui::NodeType::TensorLog,
             gui::NodeType::TensorAbs,
             gui::NodeType::TensorSign,
         }) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr && meta->parameters.empty(),
              "parameter-free unary tensor node should not seed unused "
              "properties: " + TypeId(type));
    }
}

void CheckTensorFanInFamilyContract(
    cyxwiz::NodeMetadataRegistry& metadata) {
    const auto* dot = metadata.GetMetadata(gui::NodeType::TensorDot);
    Check(dot != nullptr && dot->IsImplemented() &&
              cyxwiz::CanAddNodeToGraph(*dot) &&
              HasInput(dot, "A", true) && HasInput(dot, "B", true) &&
              HasOutputType(dot, "Output", gui::PinType::Tensor) &&
              dot->parameters.empty(),
          "TensorDot should expose its implemented two-input graph contract");

    const auto* batch_matmul =
        metadata.GetMetadata(gui::NodeType::TensorBatchMatMul);
    Check(batch_matmul != nullptr && !batch_matmul->IsTemplate() &&
              batch_matmul->badge.empty() &&
              cyxwiz::CanAddNodeToGraph(*batch_matmul) &&
              HasInput(batch_matmul, "A", true) &&
              HasInput(batch_matmul, "B", true) &&
              HasOutputType(batch_matmul, "Output", gui::PinType::Tensor) &&
              batch_matmul->parameters.empty(),
          "TensorBatchMatMul should expose its implemented two-input graph "
          "contract");

    const auto* compare = metadata.GetMetadata(gui::NodeType::TensorCompare);
    Check(compare != nullptr && HasInput(compare, "A", true) &&
              HasInput(compare, "B", false) &&
              HasOutputType(compare, "Mask", gui::PinType::Tensor) &&
              ParameterMatches(compare, "op", "enum", ">") &&
              ParameterMatches(compare, "scalar", "float", "0.0") &&
              HasEnumValue(compare, "op", ">") &&
              HasEnumValue(compare, "op", "==") &&
              HasEnumValue(compare, "op", "!="),
          "TensorCompare should expose scalar and optional tensor modes");

    const auto* logical =
        metadata.GetMetadata(gui::NodeType::TensorLogicalMask);
    Check(logical != nullptr && HasInput(logical, "A", true) &&
              HasInput(logical, "B", false) &&
              HasOutputType(logical, "Mask", gui::PinType::Tensor) &&
              ParameterMatches(logical, "op", "enum", "not") &&
              HasEnumValue(logical, "op", "not") &&
              HasEnumValue(logical, "op", "and") &&
              HasEnumValue(logical, "op", "or"),
          "TensorLogicalMask should expose unary and optional binary modes");
}

void CheckLossFamilyContract(cyxwiz::NodeMetadataRegistry& metadata) {
    for (const auto type : {
             gui::NodeType::MSELoss,
             gui::NodeType::CrossEntropyLoss,
             gui::NodeType::FocalLoss,
             gui::NodeType::SoftDiceLoss,
             gui::NodeType::TverskyLoss,
             gui::NodeType::JaccardLoss,
             gui::NodeType::BCELoss,
             gui::NodeType::BCEWithLogits,
             gui::NodeType::L1Loss,
             gui::NodeType::SmoothL1Loss,
             gui::NodeType::HuberLoss,
             gui::NodeType::NLLLoss,
         }) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr && meta->IsImplemented() &&
                  cyxwiz::CanAddNodeToGraph(*meta),
              "executable loss should be addable: " + TypeId(type));
        Check(meta->inputs.size() == 2 && meta->outputs.size() == 1 &&
                  meta->inputs[0].type == gui::PinType::Tensor &&
                  meta->inputs[0].required &&
                  meta->inputs[1].type == gui::PinType::Labels &&
                  meta->inputs[1].required &&
                  meta->outputs[0].type == gui::PinType::Loss &&
                  meta->outputs[0].required,
              "loss pins should expose prediction, semantic target, and loss roles: " +
                  TypeId(type));
        Check(ParameterMatches(meta, "reduction", "enum", "mean") &&
                  HasEnumValue(meta, "reduction", "mean") &&
                  HasEnumValue(meta, "reduction", "sum") &&
                  HasEnumValue(meta, "reduction", "none"),
              "loss reduction should match the backend contract: " +
                  TypeId(type));
    }

    const auto* cross_entropy =
        metadata.GetMetadata(gui::NodeType::CrossEntropyLoss);
    Check(HasInputType(cross_entropy, "Logits", gui::PinType::Tensor) &&
              HasInputType(cross_entropy, "Labels", gui::PinType::Labels) &&
              ParameterMatches(cross_entropy, "ignore_index", "int", "-100") &&
              ParameterMatches(cross_entropy, "label_smoothing", "float", "0.0") &&
              ParameterMatches(cross_entropy, "class_weight", "enum", "none") &&
              ParameterMatches(cross_entropy, "class_weights", "string", ""),
          "CrossEntropy should expose the compiler and backend-owned options");

    // The Preference Loss: chosen-window logits and targets in, one loss out;
    // one mean over the pairs, so no reduction.
    const auto* preference =
        metadata.GetMetadata(gui::NodeType::PreferencePairLoss);
    Check(preference != nullptr && preference->IsImplemented() &&
              cyxwiz::CanAddNodeToGraph(*preference) &&
              HasInputType(preference, "Logits", gui::PinType::Tensor) &&
              HasInputType(preference, "Labels", gui::PinType::Labels) &&
              preference->outputs.size() == 1 &&
              preference->outputs[0].type == gui::PinType::Loss &&
              ParameterMatches(preference, "beta", "float", "0.1") &&
              ParameterMatches(preference, "reference_checkpoint", "string", "") &&
              ParameterMatches(preference, "ignore_index", "int", "-100"),
          "Preference Loss should expose beta, the reference checkpoint and ignore_index");

    const auto* focal = metadata.GetMetadata(gui::NodeType::FocalLoss);
    Check(HasInputType(focal, "Logits", gui::PinType::Tensor) &&
              HasInputType(focal, "Labels", gui::PinType::Labels) &&
              ParameterMatches(focal, "alpha", "float", "0.25") &&
              ParameterMatches(focal, "gamma", "float", "2.0"),
          "FocalLoss should expose logit/class-label semantics and defaults");

    const auto* bce_logits =
        metadata.GetMetadata(gui::NodeType::BCEWithLogits);
    Check(HasInputType(bce_logits, "Logits", gui::PinType::Tensor) &&
              ParameterMatches(bce_logits, "pos_weight", "float", "1.0") &&
              ParameterMatches(bce_logits, "label_smoothing", "float", "0.0"),
          "BCEWithLogits should expose its stable-logit and weighting contract");

    Check(ParameterMatches(metadata.GetMetadata(gui::NodeType::SmoothL1Loss),
                           "beta", "float", "1.0") &&
              ParameterMatches(metadata.GetMetadata(gui::NodeType::HuberLoss),
                               "beta", "float", "1.0"),
          "SmoothL1 and its Huber alias should expose the consumed transition width");
    Check(ParameterMatches(metadata.GetMetadata(gui::NodeType::NLLLoss),
                           "ignore_index", "int", "-100") &&
              HasInputType(metadata.GetMetadata(gui::NodeType::NLLLoss),
                           "Log Probabilities", gui::PinType::Tensor),
          "NLLLoss should expose log-probability input and ignore-index semantics");
}

void CheckOptimizerFamilyContract(cyxwiz::NodeMetadataRegistry& metadata) {
    for (const auto type : kOptimizerTypes) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr && meta->IsImplemented() &&
                  cyxwiz::CanAddNodeToGraph(*meta),
              "executable optimizer should be addable: " + TypeId(type));
        Check(meta->inputs.size() == 1 && meta->outputs.size() == 1 &&
                  meta->inputs[0].name == "Loss" &&
                  meta->inputs[0].type == gui::PinType::Loss &&
                  meta->inputs[0].required &&
                  meta->outputs[0].name == "State" &&
                  meta->outputs[0].type == gui::PinType::Optimizer &&
                  !meta->outputs[0].required,
              "optimizer pins should expose one loss input and optional state output: " +
                  TypeId(type));
        Check(HasParameter(meta, "learning_rate") && HasParameter(meta, "lr_schedule") &&
                  HasParameter(meta, "warmup_ratio") && HasParameter(meta, "min_lr_ratio") &&
                  HasParameter(meta, "grad_clip_norm"),
              "optimizer exposes rate, schedule and clipping controls: " + TypeId(type));
        if (const auto dense = cyxwiz::DenseOptimizerType(type)) {
            const auto& spec = cyxwiz::GetDenseOptimizerSpec(*dense);
            Check(ParameterMatches(meta, "learning_rate", "float", spec.rate),
                  "optimizer default rate matches the backend: " + TypeId(type));
            for (const auto& field : spec.fields) {
                const bool iterations = std::string(field.key) == "ns_steps";
                Check(ParameterMatches(meta, field.key, iterations ? "int" : "float", field.initial),
                      "optimizer field matches backend: " + TypeId(type) + " " + field.key);
            }
        }
    }

    Check(ParameterMatches(metadata.GetMetadata(gui::NodeType::SGD),
                           "learning_rate", "float", "0.01") &&
              ParameterMatches(metadata.GetMetadata(gui::NodeType::SGD),
                               "momentum", "float", "0.9") &&
              ParameterMatches(metadata.GetMetadata(gui::NodeType::SGD),
                               "weight_decay", "float", "0") &&
              ParameterMatches(metadata.GetMetadata(gui::NodeType::SGD),
                               "nesterov", "bool", "false"),
          "SGD metadata should match the backend constructor contract");

    for (const auto type : {gui::NodeType::Adam, gui::NodeType::NAdam}) {
        const auto* meta = metadata.GetMetadata(type);
        Check(ParameterMatches(meta, "beta1", "float", "0.9") &&
                  ParameterMatches(meta, "beta2", "float", "0.999") &&
                  ParameterMatches(meta, "epsilon", "float", "1e-8"),
              "Adam-family moments should match backend defaults: " +
                  TypeId(type));
    }
    Check(ParameterMatches(metadata.GetMetadata(gui::NodeType::NAdam),
                           "learning_rate", "float", "0.002"),
          "NAdam should expose its backend learning-rate default");

    const auto* adamw = metadata.GetMetadata(gui::NodeType::AdamW);
    Check(ParameterMatches(adamw, "epsilon", "float", "1e-8") &&
              ParameterMatches(adamw, "weight_decay", "float", "0.01"),
          "AdamW should expose all backend-consumed options");

    const auto* rmsprop = metadata.GetMetadata(gui::NodeType::RMSprop);
    Check(ParameterMatches(rmsprop, "alpha", "float", "0.99") &&
              ParameterMatches(rmsprop, "epsilon", "float", "1e-8") &&
              ParameterMatches(rmsprop, "momentum", "float", "0.0"),
          "RMSprop should expose all backend-consumed options");

    const auto* adagrad = metadata.GetMetadata(gui::NodeType::Adagrad);
    Check(ParameterMatches(adagrad, "learning_rate", "float", "0.01") &&
              ParameterMatches(adagrad, "epsilon", "float", "1e-10") &&
              !HasParameter(adagrad, "lr_decay"),
          "Adagrad should not advertise unsupported learning-rate decay");

    const auto* adadelta = metadata.GetMetadata(gui::NodeType::Adadelta);
    Check(ParameterMatches(adadelta, "learning_rate", "float", "1.0") &&
              ParameterMatches(adadelta, "rho", "float", "0.9") &&
              ParameterMatches(adadelta, "epsilon", "float", "1e-6"),
          "Adadelta exposes its direct constructor defaults");

    const auto* lamb = metadata.GetMetadata(gui::NodeType::LAMB);
    Check(ParameterMatches(lamb, "learning_rate", "float", "0.001") &&
              ParameterMatches(lamb, "beta1", "float", "0.9") &&
              ParameterMatches(lamb, "beta2", "float", "0.999") &&
              ParameterMatches(lamb, "epsilon", "float", "1e-6") &&
              ParameterMatches(lamb, "weight_decay", "float", "0.01") &&
              !HasParameter(lamb, "weight_decay_exclude"),
          "LAMB exposes its supported parameters");
}

void CheckDenseActivationCodegenContract() {
    const gui::NodeType activations[] = {
        gui::NodeType::ReLU,
        gui::NodeType::LeakyReLU,
        gui::NodeType::ELU,
        gui::NodeType::GELU,
        gui::NodeType::Swish,
        gui::NodeType::Mish,
        gui::NodeType::Hardswish,
        gui::NodeType::Hardsigmoid,
        gui::NodeType::ReLU6,
        gui::NodeType::Sigmoid,
        gui::NodeType::Tanh,
        gui::NodeType::Softmax,
    };
    for (const auto type : activations) {
        for (const auto target : {
                 gui::ActivationCodegenTarget::PyTorch,
                 gui::ActivationCodegenTarget::TensorFlow,
                 gui::ActivationCodegenTarget::Keras,
                 gui::ActivationCodegenTarget::PyCyxWiz}) {
            const auto generated = gui::BuildActivationCodegen(
                target, type, {}, "input_value");
            Check(generated.handled && !generated.error &&
                      !generated.expression.empty(),
                  "every executable activation should have one codegen contract");
            Check(target == gui::ActivationCodegenTarget::Keras ||
                      generated.expression.find("self.layer") ==
                          std::string::npos,
                  "functional activation export must not consume a stateful layer slot");
        }
    }

    const std::map<std::string, std::string> leaky_parameters = {
        {"negative_slope", "0.2"},
    };
    const auto leaky = gui::BuildActivationCodegen(
        gui::ActivationCodegenTarget::PyTorch,
        gui::NodeType::LeakyReLU,
        leaky_parameters);
    Check(leaky.expression.find("negative_slope=0.2") != std::string::npos,
          "PyTorch activation export should preserve LeakyReLU slope");

    const std::map<std::string, std::string> elu_parameters = {
        {"alpha", "0.25"},
    };
    const auto elu = gui::BuildActivationCodegen(
        gui::ActivationCodegenTarget::PyCyxWiz,
        gui::NodeType::ELU,
        elu_parameters);
    Check(elu.expression.find("cx.elu") != std::string::npos &&
              elu.expression.find("alpha=0.25") != std::string::npos,
          "PyCyxWiz activation export should include ELU and preserve alpha");

    cyxwiz::DenseActivationConfiguration configuration;
    Check(cyxwiz::ResolveDenseActivationConfiguration(
              gui::NodeType::Dense, {{"units", "7"}}, configuration) ==
              std::nullopt && configuration.dense_units == 7,
          "shared Dense policy should resolve the persisted output width");
    Check(cyxwiz::ResolveDenseActivationConfiguration(
              gui::NodeType::Dense, {{"units", "0"}}, configuration)
              .has_value(),
          "shared Dense policy should reject zero output width");
}

} // namespace

int main() {
    auto& metadata = cyxwiz::NodeMetadataRegistry::Instance();
    metadata.Initialize();

    CheckPropertyTruthInventory(metadata);
    CheckMultiHeadAttentionReferenceContract(metadata);
    CheckTransformerFamilyReferenceContract(metadata);
    CheckDenseReferenceContract(metadata);
    CheckStandardScalerReferenceContract(metadata);
    CheckUtilityNodeFamilyContract(metadata);
    CheckSimulationNodeFamilyContract(metadata);
    CheckDataInputDialogReferenceContract(metadata);
    CheckConv2DReferenceContract(metadata);
    CheckConvolutionPoolingFamilyContract(metadata);
    CheckBlockedUpsamplingFamilyContract(metadata);
    CheckBlockedNormalizationFamilyContract(metadata);
    CheckAttentionFamilyContract(metadata);
    CheckLengthRegulatorContract(metadata);
    CheckMonotonicAlignmentContract(metadata);
    CheckMelToAudioContract(metadata);
    CheckNoiseRemovalContract(metadata);
    CheckPitchContract(metadata);
    CheckImplementedRecurrentConfigurationContract(metadata);
    CheckDataValidatorReferenceContract(metadata);
    CheckDataValidatorOutputMigrationGuard();
    CheckTabularAnalyticsFamilyContract(metadata);
    CheckEvaluationTableFamilyContract(metadata);
    CheckEvaluationTableMigrationGuard();
    CheckSignalProcessingFamilyContract(metadata);
    CheckTextVectorizerSentimentFamilyContract(metadata);
    CheckTabularTransformFamilyContract(metadata);
    CheckClusteringFamilyContract(metadata);
    CheckPcaContract(metadata);
    CheckClassicalRegressionFamilyContract(metadata);
    CheckClassicMLClassifierFamilyContract(metadata);
    CheckModelOutputsOptional(metadata);
    CheckSchedulerFamilyContract(metadata);
    CheckRegularizationFamilyContract(metadata);
    CheckClassicalTreeFamilyContract(metadata);
    CheckClassicalTreeMigrationGuard();
    CheckStaticCreationAdapter(metadata);
    CheckPreprocessingScalerEncoderFamilyContract(metadata);
    CheckCoreLayerFamilyContract(metadata);
    CheckShapeOperationFamilyContract(metadata);
    CheckTensorMathFamilyContract(metadata);
    CheckTensorFanInFamilyContract(metadata);
    CheckLossFamilyContract(metadata);
    CheckOptimizerFamilyContract(metadata);
    CheckDenseActivationCodegenContract();

    {
        const auto* data_input = metadata.GetMetadata(gui::NodeType::DataInput);
        Check(data_input != nullptr, "DataInput metadata should exist");
        Check(ContainsString(data_input->keywords, "csv"),
              "DataInput metadata should keep CSV keyword");
        Check(ContainsString(data_input->keywords, "tsv"),
              "DataInput metadata should keep TSV keyword");
        Check(ContainsString(data_input->keywords, "parquet"),
              "DataInput metadata should keep Parquet keyword");
        Check(ContainsString(data_input->keywords, "feather"),
              "DataInput metadata should keep Feather keyword");
        Check(ContainsString(data_input->keywords, "arrow"),
              "DataInput metadata should keep Arrow keyword");
        Check(!ContainsString(data_input->keywords, "json"),
              "DataInput metadata should not advertise JSON runtime input");
        Check(!ContainsString(data_input->keywords, "excel"),
              "DataInput metadata should not advertise Excel runtime input");
        Check(!ContainsString(data_input->keywords, "hdf5"),
              "DataInput metadata should not advertise HDF5 runtime input");
        Check(HasOutputType(data_input, "Dataset", gui::PinType::Dataset),
              "DataInput metadata must expose one Dataset artifact output");
        Check(!HasOutputType(data_input, "Data", gui::PinType::Tensor) &&
                  !HasOutputType(data_input, "Labels", gui::PinType::Labels),
              "DataInput metadata must not expose legacy Tensor/Labels outputs");

        const auto* file_path = FindParameter(data_input, "file_path");
        Check(file_path != nullptr,
              "DataInput metadata should keep file_path parameter");
        Check(file_path->validation.find("*.csv") != std::string::npos &&
                  file_path->validation.find("*.tsv") != std::string::npos &&
                  file_path->validation.find("*.parquet") != std::string::npos &&
                  file_path->validation.find("*.feather") != std::string::npos &&
                  file_path->validation.find("*.arrow") != std::string::npos &&
                  file_path->validation.find("*.ipc") != std::string::npos,
              "DataInput file filter should list runtime-supported tabular formats");
        Check(file_path->validation.find("*.json") == std::string::npos &&
                  file_path->validation.find("*.xlsx") == std::string::npos &&
                  file_path->validation.find("*.hdf5") == std::string::npos,
              "DataInput file filter should not advertise unsupported runtime formats");

        const auto* file_type = FindParameter(data_input, "file_type");
        Check(file_type != nullptr,
              "DataInput metadata should expose canonical file_type selector");
        Check(FindParameter(data_input, "type") == nullptr,
              "DataInput metadata should not recreate the legacy type alias");
        Check(file_type->default_value == "auto",
              "DataInput file_type should default to runtime auto detection");
        Check(ContainsString(file_type->enum_values, "csv") &&
                  ContainsString(file_type->enum_values, "tsv") &&
                  ContainsString(file_type->enum_values, "parquet") &&
                  ContainsString(file_type->enum_values, "feather") &&
                  ContainsString(file_type->enum_values, "arrow") &&
                  ContainsString(file_type->enum_values, "ipc"),
              "DataInput file_type enum should list runtime-supported formats");
        Check(!ContainsString(file_type->enum_values, "json") &&
                  !ContainsString(file_type->enum_values, "excel") &&
                  !ContainsString(file_type->enum_values, "hdf5"),
              "DataInput file_type enum should not advertise unsupported runtime formats");

        const auto source_type_axes =
            cyxwiz::ResolvePipelineAllowedParameterValues("DataInput");
        auto source_type_axis = std::find_if(
            source_type_axes.begin(),
            source_type_axes.end(),
            [](const cyxwiz::PipelineAllowedParameterValuesRuntimeCapability&
                   capability) {
                return std::string(capability.parameter_name) == "source_type";
            });
        Check(source_type_axis != source_type_axes.end(),
              "DataInput runtime support should expose source_type limits");
        const std::vector<std::string> source_type_values(
            source_type_axis->allowed_values.begin(),
            source_type_axis->allowed_values.end());
        Check(source_type_values == std::vector<std::string>({"file"}),
              "DataInput source_type should allow file only (image folders train from the image registry)");
        Check(!ContainsString(source_type_values, "ml_dataset"),
              "DataInput source_type should not advertise ml_dataset without a runtime owner");
    }

    {
        struct SequenceMetadataCase {
            gui::NodeType type;
            std::string name;
            std::string required_parameter;
        };

        const SequenceMetadataCase cases[] = {
            {gui::NodeType::NERSequenceBuilder, "NER Sequence Builder",
             "token_column"},
            {gui::NodeType::TokenVocabulary, "Token Vocabulary", "min_freq"},
            {gui::NodeType::POSVocabulary, "POS Vocabulary", "min_freq"},
            {gui::NodeType::NERTagVocabulary, "NER Tag Vocabulary",
             "outside_tag"},
            {gui::NodeType::SequenceTagOutput, "Sequence Tag Output",
             "num_tags"},
        };

        for (const auto& node_case : cases) {
            const auto* meta = metadata.GetMetadata(node_case.type);
            Check(meta != nullptr,
                  "sequence metadata missing: " + node_case.name);
            Check(meta->status == cyxwiz::NodeImplementationStatus::Implemented,
                  "sequence metadata should be implemented: " +
                      node_case.name);
            Check(meta->badge != "Blocked",
                  "sequence metadata should not be blocked: " +
                      node_case.name);
            Check(HasParameter(meta, node_case.required_parameter),
                  "sequence metadata missing required parameter: " +
                      node_case.name);
            Check(meta->brief_description.find("sequence") !=
                      std::string::npos ||
                      meta->brief_description.find("vocabulary") !=
                          std::string::npos,
                  "sequence metadata should describe its task: " +
                      node_case.name);
            if (node_case.type != gui::NodeType::SequenceTagOutput) {
                CheckSupportAxis(meta, "Pipeline Executor", "supported", true,
                                 node_case.name);
            }
        }

        Check(HasOutputType(metadata.GetMetadata(gui::NodeType::TokenVocabulary),
                            "Token Vocabulary", gui::PinType::Parameters),
              "TokenVocabulary should expose a Parameters output");
        Check(HasOutputType(metadata.GetMetadata(gui::NodeType::POSVocabulary),
                            "POS Vocabulary", gui::PinType::Parameters),
              "POSVocabulary should expose a Parameters output");
        Check(HasOutputType(metadata.GetMetadata(gui::NodeType::NERTagVocabulary),
                            "NER Tag Vocabulary", gui::PinType::Parameters),
              "NERTagVocabulary should expose a Parameters output");
        Check(HasOutputType(metadata.GetMetadata(gui::NodeType::SequenceTagOutput),
                            "Predictions", gui::PinType::Tensor),
              "SequenceTagOutput should expose a Tensor output");
    }

    {
        Check(ParameterMatches(
                  metadata.GetMetadata(gui::NodeType::ContrastiveLoss),
                  "margin", "float", "1.0") &&
                  ParameterMatches(
                      metadata.GetMetadata(gui::NodeType::CosineEmbeddingLoss),
                      "margin", "float", "0.0") &&
                  ParameterMatches(
                      metadata.GetMetadata(gui::NodeType::TripletLoss),
                      "margin", "float", "1.0"),
              "metric-learning losses should preserve their distinct margins");
        // Embedding Output writes a file after training; Pair Score Output's
        // settings are saved with the model for /v1/pair-score (TOFIX140 A5).
        for (const auto type : {gui::NodeType::EmbeddingOutput, gui::NodeType::PairScoreOutput}) {
            const auto* meta = metadata.GetMetadata(type);
            Check(meta != nullptr &&
                      meta->status == cyxwiz::NodeImplementationStatus::Implemented &&
                      meta->badge.empty() && cyxwiz::CanAddNodeToGraph(*meta) && meta->outputs.empty() &&
                      HasInputType(meta, "Embeddings", gui::PinType::Tensor),
                  "Embedding / Pair Score Output: implemented sinks on the encoder output");
            const auto support = cyxwiz::ResolvePipelineTrainingBackendSupport(type);
            Check(support.compile_supported && support.training_supported,
                  "Embedding / Pair Score Output compile into the training configuration");
        }
        Check(ParameterMatches(metadata.GetMetadata(gui::NodeType::EmbeddingOutput),
                               "file_path", "string", "exports/embeddings.parquet") &&
                  ParameterMatches(metadata.GetMetadata(gui::NodeType::EmbeddingOutput),
                                   "partition", "enum", "all") &&
                  ParameterMatches(metadata.GetMetadata(gui::NodeType::EmbeddingOutput),
                                   "include_metadata", "bool", "true"),
              "Embedding Output: file, partition and metadata settings");
        Check(ParameterMatches(metadata.GetMetadata(gui::NodeType::PairScoreOutput),
                               "score_mode", "enum", "distance") &&
                  ParameterMatches(metadata.GetMetadata(gui::NodeType::PairScoreOutput),
                                   "threshold", "float", "0.5"),
              "Pair Score Output: score mode and threshold");

        // Pair and triplet metric learning train (TOFIX140 A5): the builders
        // stack in-batch pairs / triplets by class id and the losses split
        // them.
        for (const auto type : {gui::NodeType::PairDatasetBuilder,
                                gui::NodeType::TripletDatasetBuilder,
                                gui::NodeType::ContrastiveLoss,
                                gui::NodeType::CosineEmbeddingLoss,
                                gui::NodeType::TripletLoss}) {
            const auto* meta = metadata.GetMetadata(type);
            Check(meta != nullptr &&
                      meta->status == cyxwiz::NodeImplementationStatus::Implemented &&
                      meta->badge.empty() && cyxwiz::CanAddNodeToGraph(*meta),
                  "metric-learning training nodes should be implemented and addable");
            const auto support = cyxwiz::ResolvePipelineTrainingBackendSupport(type);
            Check(support.compile_supported && support.training_supported,
                  "metric-learning training nodes should compile and train");
        }
        for (const auto& [type, output] :
             {std::pair{gui::NodeType::PairDatasetBuilder, "Pairs"},
              std::pair{gui::NodeType::TripletDatasetBuilder, "Triplets"}}) {
            const auto* builder = metadata.GetMetadata(type);
            Check(builder->parameters.size() == 1 &&
                      ParameterMatches(builder, "mining", "enum", "random") &&
                      HasInputType(builder, "Data", gui::PinType::Tensor) &&
                      HasOutputType(builder, output, gui::PinType::Tensor),
                  "the Pair / Triplet Dataset Builder takes the Data tensor; its one setting is mining");
        }
        for (const auto type : {gui::NodeType::ContrastiveLoss,
                                gui::NodeType::CosineEmbeddingLoss,
                                gui::NodeType::TripletLoss}) {
            const auto* loss = metadata.GetMetadata(type);
            Check(HasInputType(loss, "Embeddings", gui::PinType::Tensor) &&
                      HasInputType(loss, "Class IDs", gui::PinType::Labels),
                  "metric losses take the stacked embeddings and the class ids");
        }
        // Pair / Retrieval Metrics measure the trained encoder: side sinks.
        for (const auto type : {gui::NodeType::PairMetrics, gui::NodeType::RetrievalMetrics}) {
            const auto* meta = metadata.GetMetadata(type);
            Check(meta != nullptr &&
                      meta->status == cyxwiz::NodeImplementationStatus::Implemented &&
                      meta->badge.empty() && cyxwiz::CanAddNodeToGraph(*meta) &&
                      meta->outputs.empty() &&
                      HasInputType(meta, "Embeddings", gui::PinType::Tensor) &&
                      HasInputType(meta, "Class IDs", gui::PinType::Labels),
                  "Pair / Retrieval Metrics: implemented sinks beside the model");
            const auto support = cyxwiz::ResolvePipelineTrainingBackendSupport(type);
            Check(support.compile_supported && support.training_supported,
                  "Pair / Retrieval Metrics compile into the training evaluation");
        }
        const auto* pair_metrics = metadata.GetMetadata(gui::NodeType::PairMetrics);
        Check(pair_metrics->parameters.size() == 3 && ParameterMatches(pair_metrics, "pairs", "enum", "all") &&
                  ParameterMatches(pair_metrics, "compare_by", "enum", "cosine") &&
                  ParameterMatches(pair_metrics, "threshold", "float", "0.5"),
              "Pair Metrics: a new node compares every pair of the part by cosine");
        const auto* retrieval_metrics = metadata.GetMetadata(gui::NodeType::RetrievalMetrics);
        Check(retrieval_metrics->parameters.size() == 1 && ParameterMatches(retrieval_metrics, "k", "int", "10"),
              "Retrieval Metrics: k");

        // Speaker recognition (TOFIX251 251.21e): two layers and a loss.
        for (const auto type : {gui::NodeType::AttentivePool, gui::NodeType::CosineDense,
                                gui::NodeType::AngularMarginLoss}) {
            const auto* meta = metadata.GetMetadata(type);
            Check(meta != nullptr && meta->status == cyxwiz::NodeImplementationStatus::Implemented &&
                      meta->badge.empty() && cyxwiz::CanAddNodeToGraph(*meta) && meta->outputs.size() == 1,
                  "the speaker nodes should be implemented and addable: " + TypeId(type));
            const auto support = cyxwiz::ResolvePipelineTrainingBackendSupport(type);
            Check(support.compile_supported && support.training_supported,
                  "the speaker nodes should compile and train: " + TypeId(type));
        }
        const auto* pool = metadata.GetMetadata(gui::NodeType::AttentivePool);
        Check(ParameterMatches(pool, "attention_size", "int", "128") && ParameterMatches(pool, "context", "bool", "true"),
              "Attentive Pool: attention size and context");
        const auto* cosine = metadata.GetMetadata(gui::NodeType::CosineDense);
        Check(ParameterMatches(cosine, "classes", "enum", "train") && ParameterMatches(cosine, "scale", "float", "30.0"),
              "Cosine Dense: one output for each Train class, scale 30");
        const auto* margin = metadata.GetMetadata(gui::NodeType::AngularMarginLoss);
        Check(HasInputType(margin, "Predictions", gui::PinType::Tensor) &&
                  ParameterMatches(margin, "margin", "float", "0.2"),
              "Angular Margin Loss: margin 0.2");

        // Two encoders that learn matching pairs (TOFIX222): a layer and its loss.
        for (const auto type : {gui::NodeType::PairedEmbeddings, gui::NodeType::MatchingPairsLoss}) {
            const auto* meta = metadata.GetMetadata(type);
            Check(meta != nullptr && meta->status == cyxwiz::NodeImplementationStatus::Implemented &&
                      meta->badge.empty() && cyxwiz::CanAddNodeToGraph(*meta) && meta->inputs.size() == 2 &&
                      meta->outputs.size() == 1,
                  "the matching pairs nodes should be implemented and addable: " + TypeId(type));
            const auto support = cyxwiz::ResolvePipelineTrainingBackendSupport(type);
            Check(support.compile_supported && support.training_supported,
                  "the matching pairs nodes should compile and train: " + TypeId(type));
        }
        const auto* pairs = metadata.GetMetadata(gui::NodeType::PairedEmbeddings);
        Check(HasInputType(pairs, "A", gui::PinType::Tensor) && HasInputType(pairs, "B", gui::PinType::Tensor) &&
                  ParameterMatches(pairs, "form", "enum", "sigmoid") &&
                  ParameterMatches(pairs, "start_scale", "float", "10.0") &&
                  ParameterMatches(pairs, "start_bias", "float", "-10.0"),
              "Paired Embeddings: Sigmoid, from a scale of 10 and a bias of -10");
        const auto* matching = metadata.GetMetadata(gui::NodeType::MatchingPairsLoss);
        Check(HasInputType(matching, "Predictions", gui::PinType::Tensor) &&
                  HasInputType(matching, "Same item", gui::PinType::Labels),
              "Matching Pairs Loss: the pairs and the same item");
    }

    {
        const auto* data_output = metadata.GetMetadata(gui::NodeType::DataOutput);
        Check(data_output != nullptr, "DataOutput metadata should exist");
        const auto* file_type = FindParameter(data_output, "file_type");
        Check(file_type != nullptr,
              "DataOutput metadata should expose runtime output format selector");
        Check(file_type->default_value == "csv",
              "DataOutput file_type should default to CSV");
        Check(ContainsString(file_type->enum_values, "csv") &&
                  ContainsString(file_type->enum_values, "parquet"),
              "DataOutput file_type enum should list runtime-supported output formats");
        Check(!ContainsString(file_type->enum_values, "json") &&
                  !ContainsString(file_type->enum_values, "excel"),
              "DataOutput file_type enum should not advertise unsupported exporters");

        const auto* export_csv = metadata.GetMetadata(gui::NodeType::ExportCSV);
        Check(export_csv != nullptr, "ExportCSV metadata should exist");
        Check(export_csv->brief_description.find("Arrow table") != std::string::npos,
              "ExportCSV metadata should describe the real Arrow-table export path");

        const auto* export_json = metadata.GetMetadata(gui::NodeType::ExportJSON);
        Check(export_json != nullptr, "ExportJSON metadata should exist");
        Check(export_json->brief_description.find("Arrow table") != std::string::npos,
              "ExportJSON metadata should describe the real Arrow-table export path");

        const auto* export_parquet = metadata.GetMetadata(gui::NodeType::ExportParquet);
        Check(export_parquet != nullptr, "ExportParquet metadata should exist");
        Check(export_parquet->brief_description.find("Arrow table") != std::string::npos,
              "ExportParquet metadata should describe the real Arrow-table export path");

        const auto* export_sql = metadata.GetMetadata(gui::NodeType::ExportSQL);
        Check(export_sql != nullptr, "ExportSQL metadata should exist");
        Check(export_sql->status == cyxwiz::NodeImplementationStatus::Template,
              "ExportSQL metadata should remain blocked until SQL export is real");
        Check(export_sql->name.find("planned") != std::string::npos &&
                  export_sql->brief_description.find("not implemented") != std::string::npos,
              "ExportSQL metadata should visibly say the export is planned/not implemented");

        const auto* export_excel = metadata.GetMetadata(gui::NodeType::ExportExcel);
        Check(export_excel != nullptr, "ExportExcel metadata should exist");
        Check(export_excel->status == cyxwiz::NodeImplementationStatus::Template,
              "ExportExcel metadata should remain blocked until Excel export is real");
        Check(export_excel->name.find("planned") != std::string::npos &&
                  export_excel->brief_description.find("not implemented") != std::string::npos,
              "ExportExcel metadata should visibly say the export is planned/not implemented");

        const auto* data_profiler = metadata.GetMetadata(gui::NodeType::DataProfiler);
        Check(data_profiler != nullptr, "DataProfiler metadata should exist");
        Check(!HasParameter(data_profiler, "minimal"),
              "DataProfiler metadata should not expose minimal until the executor consumes it");
    }

    auto& factory = cyxwiz::PipelineOperatorFactory::Instance();
    const auto supported = factory.GetSupportedTypes();
    Check(!supported.empty(), "PipelineOperatorFactory should register operators");

    {
        std::set<std::string> operator_names;
        for (const auto& capability : cyxwiz::GetPipelineOperatorRuntimeCapabilities()) {
            Check(operator_names.insert(capability.legacy_type_name).second,
                  std::string("duplicate operator runtime capability: ") +
                      capability.legacy_type_name);
        }

        std::set<std::string> fail_closed_names;
        for (const auto& capability : cyxwiz::GetPipelineFailClosedRuntimeCapabilities()) {
            Check(fail_closed_names.insert(capability.legacy_type_name).second,
                  std::string("duplicate fail-closed runtime capability: ") +
                      capability.legacy_type_name);
        }

        std::set<std::string> legacy_names;
        for (const auto& capability : cyxwiz::GetPipelineLegacyRuntimeCapabilities()) {
            Check(legacy_names.insert(capability.legacy_type_name).second,
                  std::string("duplicate legacy runtime capability: ") +
                      capability.legacy_type_name);
        }

        std::set<std::string> source_names;
        for (const auto& capability : cyxwiz::GetPipelineSourceRuntimeCapabilities()) {
            Check(source_names.insert(capability.legacy_type_name).second,
                  std::string("duplicate source runtime capability: ") +
                      capability.legacy_type_name);
        }

        std::set<std::string> input_arity_names;
        for (const auto& capability : cyxwiz::GetPipelineInputArityRuntimeCapabilities()) {
            Check(input_arity_names.insert(capability.legacy_type_name).second,
                  std::string("duplicate input-arity runtime capability: ") +
                      capability.legacy_type_name);
        }

        std::set<std::string> required_parameter_names;
        for (const auto& capability :
             cyxwiz::GetPipelineRequiredParameterRuntimeCapabilities()) {
            Check(required_parameter_names.insert(capability.legacy_type_name).second,
                  std::string("duplicate required-parameter runtime capability: ") +
                      capability.legacy_type_name);
        }

        std::set<std::string> allowed_parameter_names;
        for (const auto& capability :
             cyxwiz::GetPipelineAllowedParameterValuesRuntimeCapabilities()) {
            const std::string key =
                std::string(capability.legacy_type_name) + "." +
                capability.parameter_name;
            Check(allowed_parameter_names.insert(key).second,
                  "duplicate allowed-parameter runtime capability: " + key);
        }

        std::set<std::string> integer_parameter_names;
        for (const auto& capability :
             cyxwiz::GetPipelineIntegerParameterRuntimeCapabilities()) {
            const std::string key =
                std::string(capability.legacy_type_name) + "." +
                capability.parameter_name;
            Check(integer_parameter_names.insert(key).second,
                  "duplicate integer-parameter runtime capability: " + key);
        }

        std::set<std::string> float_parameter_names;
        for (const auto& capability :
             cyxwiz::GetPipelineFloatParameterRuntimeCapabilities()) {
            const std::string key =
                std::string(capability.legacy_type_name) + "." +
                capability.parameter_name;
            Check(float_parameter_names.insert(key).second,
                  "duplicate float-parameter runtime capability: " + key);
        }

        std::set<int> unsupported_training_layer_types;
        for (const auto& capability :
             cyxwiz::GetPipelineUnsupportedSequentialModelLayerCapabilities()) {
            const int key = static_cast<int>(capability.node_type);
            Check(unsupported_training_layer_types.insert(key).second,
                  "duplicate unsupported training layer capability: " +
                      TypeId(capability.node_type));
            Check(capability.reason != nullptr &&
                      std::string(capability.reason).size() > 16,
                  "unsupported training layer reason is too weak: " +
                      TypeId(capability.node_type));
            Check(cyxwiz::IsPipelineUnsupportedSequentialModelLayer(
                      capability.node_type),
                  "unsupported training layer capability does not resolve: " +
                      TypeId(capability.node_type));
            const auto support = cyxwiz::ResolvePipelineTrainingBackendSupport(
                capability.node_type);
            Check(support.mode ==
                      cyxwiz::PipelineTrainingBackendSupportMode::
                          UnsupportedSequentialModelLayer,
                  "unsupported training layer should resolve through unified support: " +
                      TypeId(capability.node_type));
            Check(!support.compile_supported && !support.training_supported,
                  "unsupported training layer should block compile/training: " +
                      TypeId(capability.node_type));
            Check(support.reason == capability.reason,
                  "unsupported training layer reason should be shared: " +
                      TypeId(capability.node_type));
        }

        std::set<int> supported_training_types;
        for (const auto& capability :
             cyxwiz::GetPipelineSupportedTrainingBackendCapabilities()) {
            const int key = static_cast<int>(capability.node_type);
            Check(supported_training_types.insert(key).second,
                  "duplicate supported training backend capability: " +
                      TypeId(capability.node_type));
            Check(capability.reason != nullptr &&
                      std::string(capability.reason).size() > 16,
                  "supported training backend reason is too weak: " +
                      TypeId(capability.node_type));
            Check(cyxwiz::IsPipelineSupportedTrainingBackendNode(
                      capability.node_type),
                  "supported training backend capability does not resolve: " +
                      TypeId(capability.node_type));
            Check(!cyxwiz::IsPipelineUnsupportedSequentialModelLayer(
                      capability.node_type),
                  "supported training backend should not overlap unsupported lists: " +
                      TypeId(capability.node_type));
            const auto support = cyxwiz::ResolvePipelineTrainingBackendSupport(
                capability.node_type);
            Check(support.mode ==
                      cyxwiz::PipelineTrainingBackendSupportMode::Allowed,
                  "supported training backend should resolve as allowed: " +
                      TypeId(capability.node_type));
            Check(support.compile_supported && support.training_supported,
                  "supported training backend should allow compile/training: " +
                      TypeId(capability.node_type));
            Check(support.reason == capability.reason,
                  "supported training backend reason should be shared: " +
                      TypeId(capability.node_type));
        }
    }

    for (const auto& capability : cyxwiz::GetPipelineOperatorRuntimeCapabilities()) {
        const std::string name = capability.legacy_type_name;
        CheckRuntimeOwnerContract(
            cyxwiz::ResolvePipelineRuntimeSupport(name),
            cyxwiz::PipelineRuntimeSupportMode::OperatorBacked,
            cyxwiz::PipelineRuntimeImplementationOwner::PipelineOperatorFactory,
            "operator capability " + name);
    }

    for (const auto& capability : cyxwiz::GetPipelineLegacyRuntimeCapabilities()) {
        const std::string name = capability.legacy_type_name;
        CheckRuntimeOwnerContract(
            cyxwiz::ResolvePipelineRuntimeSupport(name),
            cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
            cyxwiz::PipelineRuntimeImplementationOwner::PipelineExecutor,
            "legacy capability " + name);
    }

    for (const auto& capability : cyxwiz::GetPipelineFailClosedRuntimeCapabilities()) {
        const std::string name = capability.legacy_type_name;
        CheckRuntimeOwnerContract(
            cyxwiz::ResolvePipelineRuntimeSupport(name),
            cyxwiz::PipelineRuntimeSupportMode::FailClosed,
            cyxwiz::PipelineRuntimeImplementationOwner::None,
            "fail-closed capability " + name);
    }

    struct ExpectedAliasDecision {
        const char* alias;
        const char* canonical;
        gui::NodeType canonical_type;
        cyxwiz::PipelineLegacyAliasDecision decision;
    };
    const std::vector<ExpectedAliasDecision> expected_alias_decisions = {
        {"SaveDataset", "DataOutput", gui::NodeType::DataOutput,
         cyxwiz::PipelineLegacyAliasDecision::HiddenCompatibilityAlias},
        {"DeployToNodeEditor", "DeployToNodeEditorNode",
         gui::NodeType::DeployToNodeEditorNode,
         cyxwiz::PipelineLegacyAliasDecision::HiddenCompatibilityAlias},
        {"TextClean", "TextCleanNode", gui::NodeType::TextCleanNode,
         cyxwiz::PipelineLegacyAliasDecision::NormalizeToCanonical},
        {"TextTokenize", "TextTokenizer", gui::NodeType::TextTokenizer,
         cyxwiz::PipelineLegacyAliasDecision::HiddenCompatibilityAlias},
        {"TextVectorize", "CountVectorizer", gui::NodeType::CountVectorizer,
         cyxwiz::PipelineLegacyAliasDecision::HiddenCompatibilityAlias},
        {"TSWindow", "TimeSeriesWindow", gui::NodeType::TimeSeriesWindow,
         cyxwiz::PipelineLegacyAliasDecision::HiddenCompatibilityAlias},
        {"TSFeatures", "TimeSeriesFeatures", gui::NodeType::TimeSeriesFeatures,
         cyxwiz::PipelineLegacyAliasDecision::HiddenCompatibilityAlias},
        {"TSLag", "TimeSeriesLag", gui::NodeType::TimeSeriesLag,
         cyxwiz::PipelineLegacyAliasDecision::NormalizeToCanonical},
        {"TSDiff", "Differencing", gui::NodeType::Differencing,
         cyxwiz::PipelineLegacyAliasDecision::HiddenCompatibilityAlias},
        {"PolynomialFeatures", "PolynomialFeaturesNode",
         gui::NodeType::PolynomialFeaturesNode,
         cyxwiz::PipelineLegacyAliasDecision::NormalizeToCanonical},
        {"Binning", "BinningNode", gui::NodeType::BinningNode,
         cyxwiz::PipelineLegacyAliasDecision::NormalizeToCanonical},
    };
    std::set<std::string> observed_alias_decisions;
    for (const auto& expected : expected_alias_decisions) {
        const auto* decision =
            cyxwiz::ResolvePipelineLegacyAliasDecision(expected.alias);
        Check(decision != nullptr,
              std::string("missing alias retirement decision: ") +
                  expected.alias);
        Check(observed_alias_decisions.insert(expected.alias).second,
              std::string("duplicate expected alias decision fixture: ") +
                  expected.alias);
        Check(std::string(decision->canonical_type_name) == expected.canonical,
              std::string("alias canonical target drift: ") + expected.alias);
        Check(decision->canonical_node_type == expected.canonical_type,
              std::string("alias canonical node type drift: ") +
                  expected.alias);
        Check(decision->decision == expected.decision,
              std::string("alias retirement decision drift: ") +
                  expected.alias);
        Check(decision->reason != nullptr &&
                  std::string(decision->reason).size() > 16,
              std::string("alias decision reason is too weak: ") +
                  expected.alias);
        Check(cyxwiz::IsPipelineLegacyRuntimeNode(expected.alias),
              std::string("alias decision should point to a legacy runtime alias: ") +
                  expected.alias);
        Check(cyxwiz::ResolvePipelineRuntimeSupport(
                  decision->canonical_node_type).mode !=
                  cyxwiz::PipelineRuntimeSupportMode::Unknown,
              std::string("alias canonical target must resolve runtime support: ") +
                  expected.alias);
    }
    Check(observed_alias_decisions.size() ==
              cyxwiz::GetPipelineLegacyAliasDecisionCapabilities().size(),
          "alias decision table should contain only expected Track 22 aliases");

    const std::set<std::string> retirement_priority_aliases = {
        "SaveDataset",
        "DeployToNodeEditor",
        "TextClean",
        "TextTokenize",
        "TextVectorize",
        "TSWindow",
        "TSFeatures",
        "TSLag",
        "TSDiff",
        "PolynomialFeatures",
        "Binning",
    };
    std::set<std::string> observed_retirement_priority_aliases;
    for (const auto& capability : cyxwiz::GetPipelineLegacyRuntimeCapabilities()) {
        const std::string name = capability.legacy_type_name;
        if (!ContainsString(retirement_priority_aliases, name)) {
            continue;
        }
        observed_retirement_priority_aliases.insert(name);
        Check(!cyxwiz::IsPipelineOperatorRuntimeNode(name),
              "retirement-priority alias should not be operator-backed yet: " +
                  name);
        Check(!cyxwiz::IsPipelineFailClosedRuntimeNode(name),
              "retirement-priority alias should not be fail-closed: " + name);
        const auto support = cyxwiz::ResolvePipelineRuntimeSupport(name);
        CheckRuntimeOwnerContract(
            support,
            cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
            cyxwiz::PipelineRuntimeImplementationOwner::PipelineExecutor,
            name);
        Check(support.node_type.has_value(),
              "retirement-priority alias should resolve typed metadata before plan construction: " +
                  name);
    }
    for (const auto& alias : retirement_priority_aliases) {
        Check(ContainsString(observed_retirement_priority_aliases, alias),
              "missing retirement-priority alias baseline: " + alias);
    }

    for (auto type : supported) {
        auto op = factory.Create(type);
        Check(op != nullptr, "factory returned null for type " + TypeId(type));

        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr, "missing metadata for factory type " + TypeId(type));
        Check(meta->status == cyxwiz::NodeImplementationStatus::Implemented,
              "factory type " + TypeId(type) + " is not marked implemented");
        Check(meta->category != gui::NodeCategory::Unknown,
              "factory type " + TypeId(type) + " has unknown category");

        const auto support = cyxwiz::ResolvePipelineRuntimeSupport(type);
        Check(support.mode == cyxwiz::PipelineRuntimeSupportMode::OperatorBacked,
              "factory type missing central operator-backed runtime support: " +
                  TypeId(type));
        Check(support.operator_type.has_value() && *support.operator_type == type,
              "factory type resolves to wrong operator runtime type: " +
                  TypeId(type));
        Check(support.implementation_owner ==
                  cyxwiz::PipelineRuntimeImplementationOwner::
                      PipelineOperatorFactory,
              "factory type should be owned by PipelineOperatorFactory: " +
                  TypeId(type));
        Check(support.materializer_arrow_table_supported,
              "factory type should advertise Arrow materializer support: " +
                  TypeId(type));
    }

    for (const auto& capability : cyxwiz::GetPipelineOperatorRuntimeCapabilities()) {
        Check(!cyxwiz::IsPipelineLegacyRuntimeNode(capability.legacy_type_name),
              std::string("operator-backed runtime name is also legacy-dispatched: ") +
                  capability.legacy_type_name);
        Check(!cyxwiz::IsPipelineFailClosedRuntimeNode(capability.legacy_type_name),
              std::string("operator-backed runtime name is also fail-closed: ") +
                  capability.legacy_type_name);
        Check(factory.HasOperator(capability.node_type),
              std::string("runtime capability has no factory operator: ") +
                  capability.legacy_type_name);
        auto resolved = cyxwiz::ResolvePipelineOperatorRuntimeType(
            capability.legacy_type_name);
        Check(resolved.has_value(),
              std::string("runtime capability does not resolve: ") +
                  capability.legacy_type_name);
        Check(*resolved == capability.node_type,
              std::string("runtime capability resolves to wrong type: ") +
                  capability.legacy_type_name);
        const auto support = cyxwiz::ResolvePipelineRuntimeSupport(
            capability.legacy_type_name);
        Check(support.mode == cyxwiz::PipelineRuntimeSupportMode::OperatorBacked,
              std::string("runtime support mode is not operator-backed: ") +
                  capability.legacy_type_name);
        Check(support.fail_mode == cyxwiz::PipelineRuntimeFailMode::Real,
              std::string("operator-backed runtime should advertise real fail mode: ") +
                  capability.legacy_type_name);
        Check(support.operator_type.has_value() &&
                  *support.operator_type == capability.node_type,
              std::string("runtime support operator type mismatch: ") +
                  capability.legacy_type_name);
        Check(support.node_type.has_value() &&
                  *support.node_type == capability.node_type,
              std::string("runtime support node type mismatch: ") +
                  capability.legacy_type_name);
        const auto runtime_node_type =
            cyxwiz::ResolvePipelineRuntimeNodeType(capability.legacy_type_name);
        Check(runtime_node_type.has_value() &&
                  *runtime_node_type == capability.node_type,
              std::string("runtime name should resolve to operator node type: ") +
                  capability.legacy_type_name);
        const auto enum_support =
            cyxwiz::ResolvePipelineRuntimeSupport(capability.node_type);
        Check(enum_support.mode ==
                  cyxwiz::PipelineRuntimeSupportMode::OperatorBacked,
              std::string("operator node type should resolve support by enum: ") +
                  capability.legacy_type_name);
        Check(support.materializer_arrow_table_supported,
              std::string("operator-backed runtime should be Arrow-materializer capable: ") +
                  capability.legacy_type_name);
        Check(support.pipeline_executor_supported,
              std::string("operator-backed runtime should be pipeline-executor supported: ") +
                  capability.legacy_type_name);
        Check(support.implementation_owner ==
                  cyxwiz::PipelineRuntimeImplementationOwner::
                      PipelineOperatorFactory,
              std::string("operator-backed runtime should be owned by PipelineOperatorFactory: ") +
                  capability.legacy_type_name);
        Check(support.materializer_storage_support ==
                  cyxwiz::PipelineMaterializerStorageSupport::ArrowTableOnly,
              std::string("operator-backed runtime should advertise Arrow-only materializer scope: ") +
                  capability.legacy_type_name);
        const auto* meta = metadata.GetMetadata(capability.node_type);
        Check(meta != nullptr,
              std::string("operator-backed runtime metadata missing: ") +
                  capability.legacy_type_name);
        Check(meta->status == cyxwiz::NodeImplementationStatus::Implemented,
              std::string("operator-backed real runtime metadata should be implemented: ") +
                  capability.legacy_type_name);
        Check(meta->badge != "Blocked",
              std::string("operator-backed real runtime metadata should not be blocked: ") +
                  capability.legacy_type_name);
        CheckSupportAxis(
            meta,
            "Runtime",
            cyxwiz::PipelineRuntimeSupportModeName(support.mode),
            true,
            capability.legacy_type_name);
        CheckSupportAxis(
            meta,
            "Fail Mode",
            cyxwiz::PipelineRuntimeFailModeName(support.fail_mode),
            true,
            capability.legacy_type_name);
        CheckSupportAxis(
            meta,
            "Pipeline Executor",
            "supported",
            true,
            capability.legacy_type_name);
        CheckSupportAxis(
            meta,
            "Materializer",
            cyxwiz::PipelineMaterializerStorageSupportName(
                support.materializer_storage_support),
            true,
            capability.legacy_type_name);
        CheckSupportAxis(
            meta,
            "Implementation Owner",
            cyxwiz::PipelineRuntimeImplementationOwnerName(
                support.implementation_owner),
            true,
            capability.legacy_type_name);
        CheckSupportAxis(
            meta,
            "Support State",
            "real",
            true,
            capability.legacy_type_name);
    }

    const std::set<std::string> allowed_untyped_fail_closed_names = {
        // Legacy canvas aliases with no one-to-one metadata node. The current
        // typed metadata entries are DataSplit and DataInput.
        "TrainTestSplit",
    };

    for (const auto& capability : cyxwiz::GetPipelineFailClosedRuntimeCapabilities()) {
        Check(!cyxwiz::IsPipelineOperatorRuntimeNode(capability.legacy_type_name),
              std::string("fail-closed runtime name is also operator-backed: ") +
                  capability.legacy_type_name);
        Check(!cyxwiz::IsPipelineLegacyRuntimeNode(capability.legacy_type_name),
              std::string("fail-closed runtime name is also legacy-dispatched: ") +
                  capability.legacy_type_name);
        Check(cyxwiz::ResolvePipelineFailClosedReason(capability.legacy_type_name) != nullptr,
              std::string("fail-closed runtime name does not resolve: ") +
                  capability.legacy_type_name);
        Check(capability.reason != nullptr && std::string(capability.reason).size() > 8,
              std::string("fail-closed runtime reason is too weak: ") +
                  capability.legacy_type_name);
        const std::string fail_closed_reason =
            capability.reason != nullptr ? capability.reason : "";
        Check(fail_closed_reason.find("is still a") == std::string::npos &&
                  fail_closed_reason.find("is still an") == std::string::npos,
              std::string("fail-closed runtime reason should describe current hard-fail state: ") +
                  capability.legacy_type_name);
        const auto support = cyxwiz::ResolvePipelineRuntimeSupport(
            capability.legacy_type_name);
        Check(support.mode == cyxwiz::PipelineRuntimeSupportMode::FailClosed,
              std::string("runtime support mode is not fail-closed: ") +
                  capability.legacy_type_name);
        Check(support.fail_mode == cyxwiz::PipelineRuntimeFailMode::HardFail,
              std::string("fail-closed runtime should advertise hard-fail mode: ") +
                  capability.legacy_type_name);
        Check(support.fail_closed_reason != nullptr,
              std::string("runtime support fail-closed reason missing: ") +
                  capability.legacy_type_name);
        auto expected_metadata_type = capability.metadata_node_type;
        if (!expected_metadata_type.has_value()) {
            expected_metadata_type = capability.node_type;
        }
        if (!expected_metadata_type.has_value()) {
            Check(allowed_untyped_fail_closed_names.count(
                      capability.legacy_type_name) > 0,
                  std::string("fail-closed runtime should be typed unless it is a documented legacy alias: ") +
                      capability.legacy_type_name);
        }
        Check(support.metadata_node_type == expected_metadata_type,
              std::string("runtime support fail-closed metadata node mismatch: ") +
                  capability.legacy_type_name);
        Check(support.node_type == capability.node_type,
              std::string("runtime support fail-closed node type mismatch: ") +
                  capability.legacy_type_name);
        const auto runtime_node_type =
            cyxwiz::ResolvePipelineRuntimeNodeType(capability.legacy_type_name);
        Check(runtime_node_type == expected_metadata_type,
              std::string("fail-closed runtime name should resolve typed metadata: ") +
                  capability.legacy_type_name);
        Check(!support.materializer_arrow_table_supported,
              std::string("fail-closed runtime should not be Arrow-materializer capable: ") +
                  capability.legacy_type_name);
        Check(!support.pipeline_executor_supported,
              std::string("fail-closed runtime should not be pipeline-executor supported: ") +
                  capability.legacy_type_name);
        Check(support.implementation_owner ==
                  cyxwiz::PipelineRuntimeImplementationOwner::None,
              std::string("fail-closed runtime should advertise no implementation owner: ") +
                  capability.legacy_type_name);
        Check(support.materializer_storage_support ==
                  cyxwiz::PipelineMaterializerStorageSupport::None,
              std::string("fail-closed runtime should not advertise materializer scope: ") +
                  capability.legacy_type_name);
        if (expected_metadata_type.has_value()) {
            const auto* meta = metadata.GetMetadata(*expected_metadata_type);
            if (meta != nullptr) {
                const std::string reason =
                    capability.reason != nullptr ? capability.reason : "";
                if (capability.blocks_metadata_status) {
                    Check(meta->status == cyxwiz::NodeImplementationStatus::Template,
                          std::string("blocked fail-closed metadata should not be implemented: ") +
                              capability.legacy_type_name);
                    Check(meta->badge == "Blocked",
                          std::string("blocked fail-closed metadata should carry blocked badge: ") +
                              capability.legacy_type_name);
                    CheckSupportAxis(
                        meta,
                        "Support State",
                        "blocked",
                        false,
                        capability.legacy_type_name);
                } else {
                    const auto* support_state = FindSupportAxis(meta, "Support State");
                    Check(support_state != nullptr,
                          std::string("missing support axis Support State: ") +
                              capability.legacy_type_name);
                    Check(support_state->value == "partial" ||
                              support_state->value == "real",
                          std::string("non-blocking fail-closed metadata should keep partial or real support state: ") +
                              capability.legacy_type_name);
                    Check(support_state->supported,
                          std::string("non-blocking fail-closed metadata should keep supported state: ") +
                              capability.legacy_type_name);
                }
                CheckSupportAxis(
                    meta,
                    "Runtime",
                    cyxwiz::PipelineRuntimeSupportModeName(support.mode),
                    false,
                    capability.legacy_type_name);
                CheckSupportAxis(
                    meta,
                    "Fail Mode",
                    cyxwiz::PipelineRuntimeFailModeName(support.fail_mode),
                    false,
                    capability.legacy_type_name);
                CheckSupportAxis(
                    meta,
                    "Pipeline Executor",
                    "unsupported",
                    false,
                    capability.legacy_type_name);
                CheckSupportAxis(
                    meta,
                    "Materializer",
                    cyxwiz::PipelineMaterializerStorageSupportName(
                        support.materializer_storage_support),
                    false,
                    capability.legacy_type_name);
                if (capability.blocks_metadata_status) {
                    const auto* implementation_owner =
                        FindSupportAxis(meta, "Implementation Owner");
                    Check(implementation_owner != nullptr,
                          std::string("missing support axis Implementation Owner: ") +
                              capability.legacy_type_name);
                    Check(implementation_owner->value ==
                              cyxwiz::PipelineRuntimeImplementationOwnerName(
                                  support.implementation_owner) ||
                              implementation_owner->value == "training_backend",
                          std::string("fail-closed metadata should keep runtime owner or stronger training owner: ") +
                              capability.legacy_type_name);
                }
                CheckSupportAxisReasonContains(
                    meta,
                    "Runtime",
                    reason,
                    capability.legacy_type_name);
            }
        }
    }

    for (const auto& capability : cyxwiz::GetPipelineLegacyRuntimeCapabilities()) {
        Check(!cyxwiz::IsPipelineOperatorRuntimeNode(capability.legacy_type_name),
              std::string("legacy runtime name is also operator-backed: ") +
                  capability.legacy_type_name);
        Check(!cyxwiz::IsPipelineFailClosedRuntimeNode(capability.legacy_type_name),
              std::string("legacy runtime name is also fail-closed: ") +
                  capability.legacy_type_name);
        const auto support = cyxwiz::ResolvePipelineRuntimeSupport(
            capability.legacy_type_name);
        Check(support.mode == cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
              std::string("runtime support mode is not legacy executor: ") +
                  capability.legacy_type_name);
        Check(support.fail_mode == cyxwiz::PipelineRuntimeFailMode::Real,
              std::string("legacy-dispatched runtime should advertise real fail mode: ") +
                  capability.legacy_type_name);
        Check(support.node_type == capability.node_type,
              std::string("legacy-dispatched runtime node type mismatch: ") +
                  capability.legacy_type_name);
        Check(capability.node_type.has_value(),
              std::string("legacy runtime must resolve typed metadata, not "
                          "string-only dispatch: ") +
                  capability.legacy_type_name);
        const auto runtime_node_type =
            cyxwiz::ResolvePipelineRuntimeNodeType(capability.legacy_type_name);
        Check(runtime_node_type == capability.node_type,
              std::string("legacy runtime name should resolve typed metadata: ") +
                  capability.legacy_type_name);
        Check(!support.materializer_arrow_table_supported,
              std::string("legacy-dispatched runtime should not claim Arrow materializer support: ") +
                  capability.legacy_type_name);
        Check(support.pipeline_executor_supported,
              std::string("legacy-dispatched runtime should be pipeline-executor supported: ") +
                  capability.legacy_type_name);
        Check(support.implementation_owner ==
                  cyxwiz::PipelineRuntimeImplementationOwner::PipelineExecutor,
              std::string("legacy-dispatched runtime should be owned by PipelineExecutor: ") +
                  capability.legacy_type_name);
        Check(support.materializer_storage_support ==
                  cyxwiz::PipelineMaterializerStorageSupport::None,
              std::string("legacy-dispatched runtime should not advertise materializer scope: ") +
                  capability.legacy_type_name);
        if (capability.node_type.has_value()) {
            const auto* meta = metadata.GetMetadata(*capability.node_type);
            if (meta != nullptr) {
                const auto* runtime_axis = FindSupportAxis(meta, "Runtime");
                const bool canonical_operator_metadata =
                    runtime_axis != nullptr &&
                    runtime_axis->value == "operator_backed";
                if (!canonical_operator_metadata) {
                    CheckSupportAxis(
                        meta,
                        "Runtime",
                        cyxwiz::PipelineRuntimeSupportModeName(support.mode),
                        true,
                        capability.legacy_type_name);
                    CheckSupportAxis(
                        meta,
                        "Materializer",
                        cyxwiz::PipelineMaterializerStorageSupportName(
                            support.materializer_storage_support),
                        false,
                        capability.legacy_type_name);
                    CheckSupportAxis(
                        meta,
                        "Implementation Owner",
                        cyxwiz::PipelineRuntimeImplementationOwnerName(
                            support.implementation_owner),
                        true,
                        capability.legacy_type_name);
                }
                CheckSupportAxis(
                    meta,
                    "Fail Mode",
                    cyxwiz::PipelineRuntimeFailModeName(support.fail_mode),
                    true,
                    capability.legacy_type_name);
                CheckSupportAxis(
                    meta,
                    "Pipeline Executor",
                    "supported",
                    true,
                    capability.legacy_type_name);
                CheckSupportAxis(
                    meta,
                    "Support State",
                    "real",
                    true,
                    capability.legacy_type_name);
            }
        }
    }

    Check(std::string(cyxwiz::PipelineRuntimeSupportModeName(
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor)) ==
              "legacy_executor",
          "runtime support mode name for legacy executor is stable");
    Check(std::string(cyxwiz::PipelineRuntimeSupportModeName(
              cyxwiz::PipelineRuntimeSupportMode::OperatorBacked)) ==
              "operator_backed",
          "runtime support mode name for operator-backed is stable");
    Check(std::string(cyxwiz::PipelineRuntimeSupportModeName(
              cyxwiz::PipelineRuntimeSupportMode::FailClosed)) ==
              "fail_closed",
          "runtime support mode name for fail-closed is stable");

    Check(std::string(cyxwiz::PipelineRuntimeFailModeName(
              cyxwiz::PipelineRuntimeFailMode::Real)) == "real",
          "runtime fail-mode name for real is stable");
    Check(std::string(cyxwiz::PipelineRuntimeFailModeName(
              cyxwiz::PipelineRuntimeFailMode::HardFail)) == "hard_fail",
          "runtime fail-mode name for hard_fail is stable");
    Check(std::string(cyxwiz::PipelineRuntimeFailModeName(
              cyxwiz::PipelineRuntimeFailMode::Simulated)) == "simulated",
          "runtime fail-mode name for simulated is stable");
    Check(std::string(cyxwiz::PipelineRuntimeFailModeName(
              cyxwiz::PipelineRuntimeFailMode::Passthrough)) == "passthrough",
          "runtime fail-mode name for passthrough is stable");

    Check(std::string(cyxwiz::PipelineRuntimeImplementationOwnerName(
              cyxwiz::PipelineRuntimeImplementationOwner::None)) == "none",
          "runtime implementation owner name for none is stable");
    Check(std::string(cyxwiz::PipelineRuntimeImplementationOwnerName(
              cyxwiz::PipelineRuntimeImplementationOwner::PipelineExecutor)) ==
              "pipeline_executor",
          "runtime implementation owner name for pipeline executor is stable");
    Check(std::string(cyxwiz::PipelineRuntimeImplementationOwnerName(
              cyxwiz::PipelineRuntimeImplementationOwner::
                  PipelineOperatorFactory)) == "pipeline_operator_factory",
          "runtime implementation owner name for operator factory is stable");

    Check(std::string(cyxwiz::PipelineMaterializerStorageSupportName(
              cyxwiz::PipelineMaterializerStorageSupport::None)) == "none",
          "materializer storage support name for none is stable");
    Check(std::string(cyxwiz::PipelineMaterializerStorageSupportName(
              cyxwiz::PipelineMaterializerStorageSupport::ArrowTableOnly)) ==
              "arrow_table_only",
          "materializer storage support name for ArrowTableOnly is stable");
    Check(std::string(cyxwiz::PipelineMaterializerStorageSupportName(
              cyxwiz::PipelineMaterializerStorageSupport::StreamingOperatorsOnly)) ==
              "streaming_operators_only",
          "materializer storage support name for StreamingOperatorsOnly is stable");

    Check(std::string(cyxwiz::ResolvePipelineRuntimeLegacyTypeName(
              gui::NodeType::FilterRows)) == "FilterRows",
          "legacy runtime enum lookup for FilterRows is stable");
    Check(cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::FilterRows).mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "FilterRows enum support should resolve to legacy executor");
    Check(std::string(cyxwiz::ResolvePipelineRuntimeLegacyTypeName(
              gui::NodeType::RemoveDuplicateRows)) == "RemoveDuplicateRows",
          "runtime enum lookup for RemoveDuplicateRows should prefer canonical spelling");
    Check(cyxwiz::ResolvePipelineRuntimeSupport(
              gui::NodeType::RemoveDuplicateRows).mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "RemoveDuplicateRows enum support should resolve to legacy executor");
    const auto canonical_dedup_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("RemoveDuplicateRows");
    Check(canonical_dedup_type.has_value() &&
              *canonical_dedup_type == gui::NodeType::RemoveDuplicateRows,
          "canonical RemoveDuplicateRows runtime name should resolve to typed metadata");
    const auto legacy_dedup_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("RemoveDuplicates");
    Check(legacy_dedup_type.has_value() &&
              *legacy_dedup_type == gui::NodeType::RemoveDuplicateRows,
          "legacy RemoveDuplicates runtime name should remain an executable alias");
    Check(std::string(cyxwiz::ResolvePipelineRuntimeLegacyTypeName(
              gui::NodeType::BinningNode)) == "BinningNode",
          "runtime enum lookup for BinningNode should prefer canonical spelling");
    Check(cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::BinningNode).mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "BinningNode enum support should resolve to legacy executor");
    const auto canonical_binning_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("BinningNode");
    Check(canonical_binning_type.has_value() &&
              *canonical_binning_type == gui::NodeType::BinningNode,
          "canonical BinningNode runtime name should resolve to typed metadata");
    const auto legacy_binning_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("Binning");
    Check(legacy_binning_type.has_value() &&
              *legacy_binning_type == gui::NodeType::BinningNode,
          "legacy Binning runtime name should remain an executable alias");
    Check(std::string(cyxwiz::ResolvePipelineRuntimeLegacyTypeName(
              gui::NodeType::PolynomialFeaturesNode)) == "PolynomialFeaturesNode",
          "runtime enum lookup for PolynomialFeaturesNode should prefer canonical spelling");
    Check(cyxwiz::ResolvePipelineRuntimeSupport(
              gui::NodeType::PolynomialFeaturesNode).mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "PolynomialFeaturesNode enum support should resolve to legacy executor");
    const auto canonical_polynomial_features_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("PolynomialFeaturesNode");
    Check(canonical_polynomial_features_type.has_value() &&
              *canonical_polynomial_features_type ==
                  gui::NodeType::PolynomialFeaturesNode,
          "canonical PolynomialFeaturesNode runtime name should resolve to typed metadata");
    const auto legacy_polynomial_features_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("PolynomialFeatures");
    Check(legacy_polynomial_features_type.has_value() &&
              *legacy_polynomial_features_type ==
                  gui::NodeType::PolynomialFeaturesNode,
          "legacy PolynomialFeatures runtime name should remain an executable alias");
    Check(std::string(cyxwiz::ResolvePipelineRuntimeLegacyTypeName(
              gui::NodeType::TimeSeriesLag)) == "TimeSeriesLag",
          "runtime enum lookup for TimeSeriesLag should prefer canonical spelling");
    Check(cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::TimeSeriesLag).mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "TimeSeriesLag enum support should resolve to legacy executor");
    const auto canonical_ts_lag_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("TimeSeriesLag");
    Check(canonical_ts_lag_type.has_value() &&
              *canonical_ts_lag_type == gui::NodeType::TimeSeriesLag,
          "canonical TimeSeriesLag runtime name should resolve to typed metadata");
    const auto legacy_ts_lag_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("TSLag");
    Check(legacy_ts_lag_type.has_value() &&
              *legacy_ts_lag_type == gui::NodeType::TimeSeriesLag,
          "legacy TSLag runtime name should remain an executable alias");
    const auto legacy_ts_window_support =
        cyxwiz::ResolvePipelineRuntimeSupport("TSWindow");
    Check(legacy_ts_window_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "legacy TSWindow runtime name should remain legacy-executor routed");
    Check(legacy_ts_window_support.node_type.has_value() &&
              *legacy_ts_window_support.node_type ==
                  gui::NodeType::TimeSeriesWindow,
          "legacy TSWindow runtime name should resolve to TimeSeriesWindow metadata");
    const auto legacy_ts_window_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("TSWindow");
    Check(legacy_ts_window_type.has_value() &&
              *legacy_ts_window_type == gui::NodeType::TimeSeriesWindow,
          "legacy TSWindow runtime name should remain an executable alias");
    const auto legacy_ts_features_support =
        cyxwiz::ResolvePipelineRuntimeSupport("TSFeatures");
    Check(legacy_ts_features_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "legacy TSFeatures runtime name should remain legacy-executor routed");
    Check(legacy_ts_features_support.node_type.has_value() &&
              *legacy_ts_features_support.node_type ==
                  gui::NodeType::TimeSeriesFeatures,
          "legacy TSFeatures runtime name should resolve to TimeSeriesFeatures metadata");
    const auto legacy_ts_features_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("TSFeatures");
    Check(legacy_ts_features_type.has_value() &&
              *legacy_ts_features_type == gui::NodeType::TimeSeriesFeatures,
          "legacy TSFeatures runtime name should remain an executable alias");
    const auto legacy_ts_diff_support =
        cyxwiz::ResolvePipelineRuntimeSupport("TSDiff");
    Check(legacy_ts_diff_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "legacy TSDiff runtime name should remain legacy-executor routed");
    Check(legacy_ts_diff_support.node_type.has_value() &&
              *legacy_ts_diff_support.node_type == gui::NodeType::Differencing,
          "legacy TSDiff runtime name should resolve to Differencing metadata");
    const auto legacy_ts_diff_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("TSDiff");
    Check(legacy_ts_diff_type.has_value() &&
              *legacy_ts_diff_type == gui::NodeType::Differencing,
          "legacy TSDiff runtime name should remain an executable alias");
    const auto legacy_text_vectorize_support =
        cyxwiz::ResolvePipelineRuntimeSupport("TextVectorize");
    Check(legacy_text_vectorize_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "legacy TextVectorize runtime name should remain legacy-executor routed");
    Check(legacy_text_vectorize_support.node_type.has_value() &&
              *legacy_text_vectorize_support.node_type ==
                  gui::NodeType::CountVectorizer,
          "legacy TextVectorize runtime name should resolve to CountVectorizer metadata");
    const auto legacy_text_vectorize_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("TextVectorize");
    Check(legacy_text_vectorize_type.has_value() &&
              *legacy_text_vectorize_type == gui::NodeType::CountVectorizer,
          "legacy TextVectorize runtime name should remain an executable alias");
    const auto legacy_text_tokenize_support =
        cyxwiz::ResolvePipelineRuntimeSupport("TextTokenize");
    Check(legacy_text_tokenize_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "legacy TextTokenize runtime name should remain legacy-executor routed");
    Check(legacy_text_tokenize_support.node_type.has_value() &&
              *legacy_text_tokenize_support.node_type ==
                  gui::NodeType::TextTokenizer,
          "legacy TextTokenize runtime name should resolve to TextTokenizer metadata");
    const auto legacy_text_tokenize_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("TextTokenize");
    Check(legacy_text_tokenize_type.has_value() &&
              *legacy_text_tokenize_type == gui::NodeType::TextTokenizer,
          "legacy TextTokenize runtime name should remain an executable alias");
    Check(std::string(cyxwiz::ResolvePipelineRuntimeLegacyTypeName(
              gui::NodeType::TextCleanNode)) == "TextCleanNode",
          "runtime enum lookup for TextCleanNode should prefer canonical spelling");
    Check(cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::TextCleanNode).mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "TextCleanNode enum support should resolve to legacy executor");
    const auto canonical_text_clean_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("TextCleanNode");
    Check(canonical_text_clean_type.has_value() &&
              *canonical_text_clean_type == gui::NodeType::TextCleanNode,
          "canonical TextCleanNode runtime name should resolve to typed metadata");
    const auto legacy_text_clean_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("TextClean");
    Check(legacy_text_clean_type.has_value() &&
              *legacy_text_clean_type == gui::NodeType::TextCleanNode,
          "legacy TextClean runtime name should remain an executable alias");
    const auto legacy_save_dataset_support =
        cyxwiz::ResolvePipelineRuntimeSupport("SaveDataset");
    Check(legacy_save_dataset_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "legacy SaveDataset runtime name should remain legacy-executor routed");
    Check(legacy_save_dataset_support.node_type.has_value() &&
              *legacy_save_dataset_support.node_type == gui::NodeType::DataOutput,
          "legacy SaveDataset runtime name should resolve to DataOutput metadata");
    const auto legacy_save_dataset_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("SaveDataset");
    Check(legacy_save_dataset_type.has_value() &&
              *legacy_save_dataset_type == gui::NodeType::DataOutput,
          "legacy SaveDataset runtime name should remain an executable alias");
    Check(std::string(cyxwiz::ResolvePipelineRuntimeLegacyTypeName(
              gui::NodeType::DeployToNodeEditorNode)) == "DeployToNodeEditorNode",
          "runtime enum lookup for DeployToNodeEditorNode should prefer canonical spelling");
    Check(cyxwiz::ResolvePipelineRuntimeSupport(
              gui::NodeType::DeployToNodeEditorNode).mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "DeployToNodeEditorNode enum support should resolve to legacy executor");
    const auto canonical_deploy_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("DeployToNodeEditorNode");
    Check(canonical_deploy_type.has_value() &&
              *canonical_deploy_type == gui::NodeType::DeployToNodeEditorNode,
          "canonical DeployToNodeEditorNode runtime name should resolve to typed metadata");
    const auto legacy_deploy_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("DeployToNodeEditor");
    Check(legacy_deploy_type.has_value() &&
              *legacy_deploy_type == gui::NodeType::DeployToNodeEditorNode,
          "legacy DeployToNodeEditor runtime name should remain an executable alias");
    Check(std::string(cyxwiz::ResolvePipelineRuntimeLegacyTypeName(
               gui::NodeType::PCANode)) == "PCANode",
          "operator runtime enum lookup for PCANode should prefer canonical spelling");
    Check(cyxwiz::ResolvePipelineRuntimeSupport("PCA").mode ==
              cyxwiz::PipelineRuntimeSupportMode::OperatorBacked,
          "legacy PCA runtime name should resolve to operator-backed support");
    const auto legacy_pca_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("PCA");
    Check(legacy_pca_type.has_value() &&
              *legacy_pca_type == gui::NodeType::PCANode,
          "legacy PCA runtime name should remain an executable alias");
    const auto legacy_parquet_input_support =
        cyxwiz::ResolvePipelineRuntimeSupport("ParquetInput");
    Check(legacy_parquet_input_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "legacy ParquetInput runtime name should resolve to legacy executor");
    Check(legacy_parquet_input_support.node_type.has_value() &&
              *legacy_parquet_input_support.node_type == gui::NodeType::DataInput,
          "legacy ParquetInput runtime name should resolve to DataInput metadata");
    const auto legacy_parquet_input_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("ParquetInput");
    Check(legacy_parquet_input_type.has_value() &&
              *legacy_parquet_input_type == gui::NodeType::DataInput,
          "legacy ParquetInput runtime name should remain an executable alias");
    const auto cell_extractor_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::CellExtractor);
    Check(cell_extractor_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "CellExtractor enum support should resolve to legacy executor");
    const auto cell_extractor_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("CellExtractor");
    Check(cell_extractor_type.has_value() &&
              *cell_extractor_type == gui::NodeType::CellExtractor,
          "CellExtractor runtime name should resolve typed metadata");
    const auto cell_updater_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::CellUpdater);
    Check(cell_updater_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "CellUpdater enum support should resolve to legacy executor");
    const auto cell_updater_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("CellUpdater");
    Check(cell_updater_type.has_value() &&
              *cell_updater_type == gui::NodeType::CellUpdater,
          "CellUpdater runtime name should resolve typed metadata");
    const auto row_appender_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::RowAppender);
    Check(row_appender_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "RowAppender enum support should resolve to legacy executor");
    const auto row_appender_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("RowAppender");
    Check(row_appender_type.has_value() &&
              *row_appender_type == gui::NodeType::RowAppender,
          "RowAppender runtime name should resolve typed metadata");
    const auto column_appender_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::ColumnAppender);
    Check(column_appender_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "ColumnAppender enum support should resolve to legacy executor");
    const auto column_appender_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("ColumnAppender");
    Check(column_appender_type.has_value() &&
              *column_appender_type == gui::NodeType::ColumnAppender,
          "ColumnAppender runtime name should resolve typed metadata");
    const auto unpivot_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::Unpivot);
    Check(unpivot_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "Unpivot enum support should resolve to legacy executor");
    const auto unpivot_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("Unpivot");
    Check(unpivot_type.has_value() && *unpivot_type == gui::NodeType::Unpivot,
          "Unpivot runtime name should resolve typed metadata");
    const auto export_json_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::ExportJSON);
    Check(export_json_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "ExportJSON enum support should resolve to legacy executor");
    const auto export_json_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("ExportJSON");
    Check(export_json_type.has_value() &&
              *export_json_type == gui::NodeType::ExportJSON,
          "ExportJSON runtime name should resolve typed metadata");
    const auto export_parquet_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::ExportParquet);
    Check(export_parquet_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "ExportParquet enum support should resolve to legacy executor");
    const auto export_parquet_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("ExportParquet");
    Check(export_parquet_type.has_value() &&
              *export_parquet_type == gui::NodeType::ExportParquet,
          "ExportParquet runtime name should resolve typed metadata");
    const auto rule_engine_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::RuleEngine);
    Check(rule_engine_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "RuleEngine enum support should resolve to legacy executor");
    const auto rule_engine_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("RuleEngine");
    Check(rule_engine_type.has_value() &&
              *rule_engine_type == gui::NodeType::RuleEngine,
          "RuleEngine runtime name should resolve typed metadata");
    const auto unit_converter_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::UnitConverter);
    Check(unit_converter_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "UnitConverter enum support should resolve to legacy executor");
    const auto unit_converter_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("UnitConverter");
    Check(unit_converter_type.has_value() &&
              *unit_converter_type == gui::NodeType::UnitConverter,
          "UnitConverter runtime name should resolve typed metadata");
    const auto calculator_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::CalculatorNode);
    Check(calculator_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "CalculatorNode enum support should resolve to legacy executor");
    const auto calculator_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("CalculatorNode");
    Check(calculator_type.has_value() &&
              *calculator_type == gui::NodeType::CalculatorNode,
          "CalculatorNode runtime name should resolve typed metadata");
    const auto json_path_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::JSONPathExtractor);
    Check(json_path_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "JSONPathExtractor enum support should resolve to legacy executor");
    const auto json_path_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("JSONPathExtractor");
    Check(json_path_type.has_value() &&
              *json_path_type == gui::NodeType::JSONPathExtractor,
          "JSONPathExtractor runtime name should resolve typed metadata");
    const auto regex_tester_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::RegexTester);
    Check(regex_tester_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "RegexTester enum support should resolve to legacy executor");
    const auto regex_tester_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("RegexTester");
    Check(regex_tester_type.has_value() &&
              *regex_tester_type == gui::NodeType::RegexTester,
          "RegexTester runtime name should resolve typed metadata");
    const auto data_profiler_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::DataProfiler);
    Check(data_profiler_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "DataProfiler enum support should resolve to legacy executor");
    const auto data_profiler_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("DataProfiler");
    Check(data_profiler_type.has_value() &&
              *data_profiler_type == gui::NodeType::DataProfiler,
          "DataProfiler runtime name should resolve typed metadata");
    const auto regression_metrics_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::RegressionMetricsNode);
    Check(regression_metrics_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "RegressionMetricsNode enum support should resolve to legacy executor");
    const auto regression_metrics_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("RegressionMetricsNode");
    Check(regression_metrics_type.has_value() &&
              *regression_metrics_type == gui::NodeType::RegressionMetricsNode,
          "RegressionMetricsNode runtime name should resolve typed metadata");
    const auto* regression_metrics_meta =
        metadata.GetMetadata(gui::NodeType::RegressionMetricsNode);
    Check(regression_metrics_meta != nullptr,
          "RegressionMetricsNode metadata should exist");
    Check(regression_metrics_meta->status ==
              cyxwiz::NodeImplementationStatus::Implemented,
          "RegressionMetricsNode metadata should be implemented");
    const auto classification_metrics_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::ClassificationMetricsNode);
    Check(classification_metrics_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "ClassificationMetricsNode enum support should resolve to legacy executor");
    const auto classification_metrics_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("ClassificationMetricsNode");
    Check(classification_metrics_type.has_value() &&
              *classification_metrics_type == gui::NodeType::ClassificationMetricsNode,
          "ClassificationMetricsNode runtime name should resolve typed metadata");
    const auto* classification_metrics_meta =
        metadata.GetMetadata(gui::NodeType::ClassificationMetricsNode);
    Check(classification_metrics_meta != nullptr,
          "ClassificationMetricsNode metadata should exist");
    Check(classification_metrics_meta->status ==
              cyxwiz::NodeImplementationStatus::Implemented,
          "ClassificationMetricsNode metadata should be implemented");
    const auto confusion_matrix_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::ConfusionMatrixNode);
    Check(confusion_matrix_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "ConfusionMatrixNode enum support should resolve to legacy executor");
    const auto confusion_matrix_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("ConfusionMatrixNode");
    Check(confusion_matrix_type.has_value() &&
              *confusion_matrix_type == gui::NodeType::ConfusionMatrixNode,
          "ConfusionMatrixNode runtime name should resolve typed metadata");
    const auto* confusion_matrix_meta =
        metadata.GetMetadata(gui::NodeType::ConfusionMatrixNode);
    Check(confusion_matrix_meta != nullptr,
          "ConfusionMatrixNode metadata should exist");
    Check(confusion_matrix_meta->status ==
              cyxwiz::NodeImplementationStatus::Implemented,
          "ConfusionMatrixNode metadata should be implemented");
    const auto roc_curve_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::ROCCurveNode);
    Check(roc_curve_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "ROCCurveNode enum support should resolve to legacy executor");
    const auto roc_curve_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("ROCCurveNode");
    Check(roc_curve_type.has_value() &&
              *roc_curve_type == gui::NodeType::ROCCurveNode,
          "ROCCurveNode runtime name should resolve typed metadata");
    const auto* roc_curve_meta =
        metadata.GetMetadata(gui::NodeType::ROCCurveNode);
    Check(roc_curve_meta != nullptr,
          "ROCCurveNode metadata should exist");
    Check(roc_curve_meta->status ==
              cyxwiz::NodeImplementationStatus::Implemented,
          "ROCCurveNode metadata should be implemented");
    const auto pr_curve_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::PRCurveNode);
    Check(pr_curve_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "PRCurveNode enum support should resolve to legacy executor");
    const auto pr_curve_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("PRCurveNode");
    Check(pr_curve_type.has_value() &&
              *pr_curve_type == gui::NodeType::PRCurveNode,
          "PRCurveNode runtime name should resolve typed metadata");
    const auto* pr_curve_meta =
        metadata.GetMetadata(gui::NodeType::PRCurveNode);
    Check(pr_curve_meta != nullptr,
          "PRCurveNode metadata should exist");
    Check(pr_curve_meta->status ==
              cyxwiz::NodeImplementationStatus::Implemented,
          "PRCurveNode metadata should be implemented");
    const auto data_validator_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::DataValidator);
    Check(data_validator_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "DataValidator enum support should resolve to legacy executor");
    const auto data_validator_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("DataValidator");
    Check(data_validator_type.has_value() &&
              *data_validator_type == gui::NodeType::DataValidator,
          "DataValidator runtime name should resolve typed metadata");
    const auto* data_validator_meta =
        metadata.GetMetadata(gui::NodeType::DataValidator);
    Check(data_validator_meta != nullptr,
          "DataValidator metadata should exist");
    Check(data_validator_meta->status ==
              cyxwiz::NodeImplementationStatus::Implemented,
          "DataValidator metadata should be implemented");
    const auto sample_rows_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::SampleRows);
    Check(sample_rows_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "SampleRows enum support should resolve to legacy executor");
    const auto sample_rows_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("SampleRows");
    Check(sample_rows_type.has_value() &&
              *sample_rows_type == gui::NodeType::SampleRows,
          "SampleRows runtime name should resolve typed metadata");
    const auto value_counts_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::ValueCounts);
    Check(value_counts_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "ValueCounts enum support should resolve to legacy executor");
    const auto value_counts_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("ValueCounts");
    Check(value_counts_type.has_value() &&
              *value_counts_type == gui::NodeType::ValueCounts,
          "ValueCounts runtime name should resolve typed metadata");
    const auto describe_stats_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::DescribeStats);
    Check(describe_stats_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "DescribeStats enum support should resolve to legacy executor");
    const auto describe_stats_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("DescribeStats");
    Check(describe_stats_type.has_value() &&
              *describe_stats_type == gui::NodeType::DescribeStats,
          "DescribeStats runtime name should resolve typed metadata");
    const auto correlation_matrix_support =
        cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::CorrelationMatrix);
    Check(correlation_matrix_support.mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "CorrelationMatrix enum support should resolve to legacy executor");
    const auto correlation_matrix_type =
        cyxwiz::ResolvePipelineRuntimeNodeType("CorrelationMatrix");
    Check(correlation_matrix_type.has_value() &&
              *correlation_matrix_type == gui::NodeType::CorrelationMatrix,
          "CorrelationMatrix runtime name should resolve typed metadata");
    Check(std::string(cyxwiz::ResolvePipelineRuntimeLegacyTypeName(
              gui::NodeType::CSVFile)) == "FileInput",
          "legacy runtime enum lookup for CSVFile is stable");
    Check(cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::CSVFile).mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "CSVFile enum support should resolve to legacy executor");
    Check(std::string(cyxwiz::ResolvePipelineRuntimeLegacyTypeName(
              gui::NodeType::ExcelFile)) == "ExcelInput",
          "fail-closed runtime enum lookup for ExcelFile is stable");
    Check(cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::ExcelFile).mode ==
              cyxwiz::PipelineRuntimeSupportMode::FailClosed,
          "ExcelFile enum support should resolve to fail-closed");
    const auto* excel_file_meta = metadata.GetMetadata(gui::NodeType::ExcelFile);
    if (excel_file_meta != nullptr) {
        Check(excel_file_meta->status == cyxwiz::NodeImplementationStatus::Template,
              "ExcelFile metadata should be blocked until Excel loading is real");
    }
    Check(std::string(cyxwiz::ResolvePipelineRuntimeLegacyTypeName(
              gui::NodeType::JSONFile)) == "JSONFile",
          "fail-closed runtime enum lookup for JSONFile is stable");
    Check(cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::JSONFile).mode ==
              cyxwiz::PipelineRuntimeSupportMode::FailClosed,
          "JSONFile enum support should resolve to fail-closed");
    const auto* json_file_meta = metadata.GetMetadata(gui::NodeType::JSONFile);
    if (json_file_meta != nullptr) {
        Check(json_file_meta->status == cyxwiz::NodeImplementationStatus::Template,
              "JSONFile metadata should be blocked until JSON loading is real");
    }
    // TOFIX101 package C: SQLQuery is the SQL step (contract 1), run by the
    // pipeline executor in a restricted DuckDB connection.
    Check(std::string(cyxwiz::ResolvePipelineRuntimeLegacyTypeName(
              gui::NodeType::SQLQuery)) == "SQLQuery",
          "runtime enum lookup for SQLQuery is stable");
    Check(cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::SQLQuery).mode ==
              cyxwiz::PipelineRuntimeSupportMode::LegacyExecutor,
          "SQLQuery resolves to the pipeline executor's SQL step");
    const auto* sql_query_meta = metadata.GetMetadata(gui::NodeType::SQLQuery);
    if (sql_query_meta != nullptr) {
        Check(sql_query_meta->status == cyxwiz::NodeImplementationStatus::Implemented,
              "SQLQuery metadata reports the implemented SQL step");
    }
    Check(std::string(cyxwiz::ResolvePipelineRuntimeLegacyTypeName(
              gui::NodeType::RESTAPISource)) == "RESTAPISource",
          "fail-closed runtime enum lookup for RESTAPISource is stable");
    Check(cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::RESTAPISource).mode ==
              cyxwiz::PipelineRuntimeSupportMode::FailClosed,
          "RESTAPISource enum support should resolve to fail-closed");
    const auto* rest_api_meta = metadata.GetMetadata(gui::NodeType::RESTAPISource);
    if (rest_api_meta != nullptr) {
        Check(rest_api_meta->status == cyxwiz::NodeImplementationStatus::Template,
              "RESTAPISource metadata should be blocked until REST loading is real");
    }
    Check(std::string(cyxwiz::ResolvePipelineRuntimeLegacyTypeName(
              gui::NodeType::ExportSQL)) == "ExportSQL",
          "fail-closed runtime enum lookup for ExportSQL is stable");
    Check(cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::ExportSQL).mode ==
              cyxwiz::PipelineRuntimeSupportMode::FailClosed,
          "ExportSQL enum support should resolve to fail-closed");
    Check(std::string(cyxwiz::ResolvePipelineRuntimeLegacyTypeName(
              gui::NodeType::StandardScaler)) == "StandardScaler",
          "operator runtime enum lookup for StandardScaler is stable");
    Check(cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::StandardScaler).mode ==
              cyxwiz::PipelineRuntimeSupportMode::OperatorBacked,
          "StandardScaler enum support should resolve to operator-backed");
    Check(std::string(cyxwiz::ResolvePipelineRuntimeLegacyTypeName(
              gui::NodeType::SVMClassifier)) == "SVMClassifier",
          "operator runtime enum lookup for SVMClassifier is stable");
    Check(cyxwiz::ResolvePipelineRuntimeSupport(gui::NodeType::SVMClassifier).mode ==
              cyxwiz::PipelineRuntimeSupportMode::OperatorBacked,
          "SVMClassifier enum support should resolve to operator-backed");
    const gui::NodeType additional_fail_closed_enum_cases[] = {
        gui::NodeType::FeatureImportanceNode,
        gui::NodeType::Normalize,
        gui::NodeType::OneHotEncode,
        gui::NodeType::Spectrogram,
        gui::NodeType::MelSpectrogram,
        gui::NodeType::MFCC,
        gui::NodeType::KaldiFilterbank,
        gui::NodeType::Chroma,
        gui::NodeType::VoiceActivity,
        gui::NodeType::EvenLevel,
        gui::NodeType::ReLU,
        gui::NodeType::Sigmoid,
        gui::NodeType::Tanh,
        gui::NodeType::Softmax,
        gui::NodeType::GELU,
        gui::NodeType::LeakyReLU,
        gui::NodeType::ELU,
        gui::NodeType::Swish,
        gui::NodeType::Mish,
        gui::NodeType::Hardswish,
        gui::NodeType::Hardsigmoid,
        gui::NodeType::ReLU6,
        gui::NodeType::MSELoss,
        gui::NodeType::CrossEntropyLoss,
        gui::NodeType::BCELoss,
        gui::NodeType::BCEWithLogits,
        gui::NodeType::L1Loss,
        gui::NodeType::SmoothL1Loss,
        gui::NodeType::HuberLoss,
        gui::NodeType::NLLLoss,
        gui::NodeType::PreferencePairLoss,
        gui::NodeType::CoxLoss,
        gui::NodeType::SISDRLoss,
        gui::NodeType::MultiResolutionStftLoss,
        gui::NodeType::SoftDiceLoss,
        gui::NodeType::TverskyLoss,
        gui::NodeType::JaccardLoss,
        gui::NodeType::SGD,
        gui::NodeType::Adam,
        gui::NodeType::AdamW,
        gui::NodeType::Add,
        gui::NodeType::Multiply,
        gui::NodeType::Average,
        gui::NodeType::Constant,
        gui::NodeType::Lambda,
        gui::NodeType::Reshape,
        gui::NodeType::View,
        gui::NodeType::Permute,
        gui::NodeType::Split,
        gui::NodeType::Squeeze,
        gui::NodeType::Unsqueeze,
        gui::NodeType::TensorAbs,
        gui::NodeType::TensorClip,
        gui::NodeType::TensorExp,
        gui::NodeType::TensorLog,
        gui::NodeType::TensorPow,
        gui::NodeType::TensorSign,
        gui::NodeType::TensorSqrt,
        gui::NodeType::TensorMean,
        gui::NodeType::TensorSum,
        gui::NodeType::TensorMax,
        gui::NodeType::TensorMin,
        gui::NodeType::TensorProd,
        gui::NodeType::TensorStd,
        gui::NodeType::TensorVar,
        gui::NodeType::TensorDot,
        gui::NodeType::TensorBatchMatMul,
        gui::NodeType::TensorBroadcastTo,
        gui::NodeType::TensorExpand,
        gui::NodeType::TensorIndexSelect,
        gui::NodeType::TensorLogicalMask,
        gui::NodeType::SignalSlider,
        gui::NodeType::SineWave,
        gui::NodeType::StepSignal,
        gui::NodeType::RampSignal,
        gui::NodeType::SignalScope,
        gui::NodeType::QualityAnalyzer,
        gui::NodeType::TableSplitter,
        gui::NodeType::ExportExcel,
        gui::NodeType::NamedEntityRecognizer,
        gui::NodeType::ImageFolderDataset,
        gui::NodeType::AugmentationPreset,
        gui::NodeType::TSVFile,
        gui::NodeType::TXTFile,
        gui::NodeType::ARFFFile,
        gui::NodeType::FeatherFile,
        gui::NodeType::ArrowIPCFile,
        gui::NodeType::NumPyFile,
        gui::NodeType::ImageCSVDataset,
        gui::NodeType::StreamingDataset,
        gui::NodeType::FashionMNISTDataset,
        gui::NodeType::CIFAR100Dataset,
        gui::NodeType::TimeSeriesCSV,
        gui::NodeType::TextCorpusDataset,
    };
    for (const auto type : additional_fail_closed_enum_cases) {
        Check(cyxwiz::ResolvePipelineRuntimeLegacyTypeName(type) != nullptr,
              "typed fail-closed runtime enum should resolve legacy name: " +
                  TypeId(type));
        Check(cyxwiz::ResolvePipelineRuntimeSupport(type).mode ==
                  cyxwiz::PipelineRuntimeSupportMode::FailClosed,
              "typed fail-closed runtime enum should resolve fail-closed support: " +
                  TypeId(type));
    }

    const gui::NodeType blocked_metadata_cases[] = {
        gui::NodeType::FeatureImportanceNode,
        gui::NodeType::ExportExcel,
        gui::NodeType::TableSplitter,
        gui::NodeType::NamedEntityRecognizer,
        gui::NodeType::TSVFile,
        gui::NodeType::TXTFile,
        gui::NodeType::ARFFFile,
        gui::NodeType::FeatherFile,
        gui::NodeType::ArrowIPCFile,
        gui::NodeType::NumPyFile,
        gui::NodeType::ImageCSVDataset,
        gui::NodeType::StreamingDataset,
        gui::NodeType::FashionMNISTDataset,
        gui::NodeType::CIFAR100Dataset,
        gui::NodeType::TimeSeriesCSV,
        gui::NodeType::TextCorpusDataset,
    };
    for (const auto type : blocked_metadata_cases) {
        const auto* meta = metadata.GetMetadata(type);
        if (meta == nullptr) {
            continue;
        }
        Check(meta->status == cyxwiz::NodeImplementationStatus::Template,
              "blocked fail-closed metadata should remain template: " +
                  TypeId(type));
    }

    const gui::NodeType training_contract_fail_closed_cases[] = {
        gui::NodeType::Normalize,
        gui::NodeType::OneHotEncode,
        gui::NodeType::Spectrogram,
        gui::NodeType::MelSpectrogram,
        gui::NodeType::MFCC,
        gui::NodeType::KaldiFilterbank,
        gui::NodeType::Chroma,
        gui::NodeType::VoiceActivity,
        gui::NodeType::EvenLevel,
        gui::NodeType::ReLU,
        gui::NodeType::Sigmoid,
        gui::NodeType::Tanh,
        gui::NodeType::Softmax,
        gui::NodeType::GELU,
        gui::NodeType::LeakyReLU,
        gui::NodeType::ELU,
        gui::NodeType::Swish,
        gui::NodeType::Mish,
        gui::NodeType::Hardswish,
        gui::NodeType::Hardsigmoid,
        gui::NodeType::ReLU6,
        gui::NodeType::MSELoss,
        gui::NodeType::CrossEntropyLoss,
        gui::NodeType::BCELoss,
        gui::NodeType::BCEWithLogits,
        gui::NodeType::L1Loss,
        gui::NodeType::SmoothL1Loss,
        gui::NodeType::HuberLoss,
        gui::NodeType::NLLLoss,
        gui::NodeType::PreferencePairLoss,
        gui::NodeType::CoxLoss,
        gui::NodeType::SISDRLoss,
        gui::NodeType::MultiResolutionStftLoss,
        gui::NodeType::SoftDiceLoss,
        gui::NodeType::TverskyLoss,
        gui::NodeType::JaccardLoss,
        gui::NodeType::SGD,
        gui::NodeType::Adam,
        gui::NodeType::AdamW,
        gui::NodeType::Add,
        gui::NodeType::Multiply,
        gui::NodeType::Average,
        gui::NodeType::Constant,
        gui::NodeType::Lambda,
        gui::NodeType::Reshape,
        gui::NodeType::View,
        gui::NodeType::Permute,
        gui::NodeType::Split,
        gui::NodeType::Squeeze,
        gui::NodeType::Unsqueeze,
        gui::NodeType::TensorAbs,
        gui::NodeType::TensorClip,
        gui::NodeType::TensorExp,
        gui::NodeType::TensorLog,
        gui::NodeType::TensorPow,
        gui::NodeType::TensorSign,
        gui::NodeType::TensorSqrt,
        gui::NodeType::TensorMean,
        gui::NodeType::TensorSum,
        gui::NodeType::TensorMax,
        gui::NodeType::TensorMin,
        gui::NodeType::TensorProd,
        gui::NodeType::TensorStd,
        gui::NodeType::TensorVar,
        gui::NodeType::TensorDot,
        gui::NodeType::TensorBatchMatMul,
        gui::NodeType::TensorBroadcastTo,
        gui::NodeType::TensorExpand,
        gui::NodeType::TensorIndexSelect,
        gui::NodeType::TensorLogicalMask,
        gui::NodeType::SignalSlider,
        gui::NodeType::SineWave,
        gui::NodeType::StepSignal,
        gui::NodeType::RampSignal,
        gui::NodeType::SignalScope,
    };
    for (const auto type : training_contract_fail_closed_cases) {
        const auto* meta = metadata.GetMetadata(type);
        if (meta == nullptr) {
            continue;
        }
        Check(meta->status == cyxwiz::NodeImplementationStatus::Implemented ||
                  meta->status == cyxwiz::NodeImplementationStatus::Template,
              "training contract metadata should remain registered while PipelineExecutor fail-closes: " +
                  TypeId(type));
        Check(cyxwiz::ResolvePipelineRuntimeSupport(type).mode ==
                  cyxwiz::PipelineRuntimeSupportMode::FailClosed,
              "training contract node should still fail closed in PipelineExecutor: " +
                  TypeId(type));
    }

    Check(std::string(cyxwiz::PipelineTrainingBackendSupportModeName(
              cyxwiz::PipelineTrainingBackendSupportMode::Allowed)) ==
              "allowed",
          "training backend support mode name for allowed is stable");
    Check(std::string(cyxwiz::PipelineTrainingBackendSupportModeName(
              cyxwiz::PipelineTrainingBackendSupportMode::
                  UnsupportedSequentialModelLayer)) ==
              "unsupported_sequential_model_layer",
          "training backend support mode name for unsupported layer is stable");

    for (const auto& capability : cyxwiz::GetPipelineSourceRuntimeCapabilities()) {
        Check(cyxwiz::IsPipelineSourceRuntimeNode(capability.legacy_type_name),
              std::string("source runtime name does not resolve: ") +
                  capability.legacy_type_name);
        const auto support = cyxwiz::ResolvePipelineRuntimeSupport(
            capability.legacy_type_name);
        Check(support.mode != cyxwiz::PipelineRuntimeSupportMode::Unknown,
              std::string("source runtime name has unknown support: ") +
                  capability.legacy_type_name);
        Check(support.source_node,
              std::string("source runtime support should carry source-node axis: ") +
                  capability.legacy_type_name);
    }

    for (const auto& capability : cyxwiz::GetPipelineInputArityRuntimeCapabilities()) {
        const auto required_count = cyxwiz::ResolvePipelineRequiredInputCount(
            capability.legacy_type_name);
        Check(required_count.has_value(),
              std::string("input arity runtime name does not resolve: ") +
                  capability.legacy_type_name);
        Check(*required_count == capability.required_input_count,
              std::string("input arity runtime count mismatch: ") +
                  capability.legacy_type_name);
        const auto support = cyxwiz::ResolvePipelineRuntimeSupport(
            capability.legacy_type_name);
        Check(support.mode != cyxwiz::PipelineRuntimeSupportMode::Unknown,
              std::string("input arity runtime name has unknown support: ") +
                  capability.legacy_type_name);
        Check(support.required_input_count.has_value() &&
                  *support.required_input_count ==
                      capability.required_input_count,
              std::string("runtime support should carry input-arity axis: ") +
                  capability.legacy_type_name);
        Check(capability.required_input_count > 1,
              std::string("input arity override should only list multi-input nodes: ") +
                  capability.legacy_type_name);
    }

    // Track 22 Phase 5 validation checklist:
    // - every new executable Data Studio node must put static required
    //   parameters, enum values, integer bounds, and float bounds in central
    //   runtime capability tables;
    // - those static validation facts must resolve to exactly one executable
    //   runtime owner before SQL/operator execution can run;
    // - routing tests must include at least one representative bad-schema case
    //   for each newly supported executable node.
    for (const auto& capability :
         cyxwiz::GetPipelineRequiredParameterRuntimeCapabilities()) {
        const auto required_parameters = cyxwiz::ResolvePipelineRequiredParameters(
            capability.legacy_type_name);
        Check(!required_parameters.empty(),
              std::string("required-parameter runtime name does not resolve: ") +
                  capability.legacy_type_name);
        Check(required_parameters.size() == capability.required_parameters.size(),
              std::string("required-parameter count mismatch: ") +
                  capability.legacy_type_name);
        const auto support = cyxwiz::ResolvePipelineRuntimeSupport(
            capability.legacy_type_name);
        Check(support.mode != cyxwiz::PipelineRuntimeSupportMode::Unknown,
              std::string("required-parameter runtime name has unknown support: ") +
                  capability.legacy_type_name);
        Check(IsExecutableRuntimeSupportMode(support.mode),
              std::string("required-parameter runtime name is not executable: ") +
                  capability.legacy_type_name);
        Check(support.required_parameters.size() ==
                  capability.required_parameters.size(),
              std::string("runtime support should carry required-parameter axis: ") +
                  capability.legacy_type_name);
        for (const char* parameter : capability.required_parameters) {
            Check(parameter != nullptr && IsDescriptiveParameterName(parameter),
                  std::string("required parameter name is too weak: ") +
                      capability.legacy_type_name);
        }
    }

    for (const auto& capability :
         cyxwiz::GetPipelineAllowedParameterValuesRuntimeCapabilities()) {
        const auto allowed_parameters =
            cyxwiz::ResolvePipelineAllowedParameterValues(
                capability.legacy_type_name);
        Check(!allowed_parameters.empty(),
              std::string("allowed-parameter runtime name does not resolve: ") +
                  capability.legacy_type_name);
        const auto support = cyxwiz::ResolvePipelineRuntimeSupport(
            capability.legacy_type_name);
        Check(support.mode != cyxwiz::PipelineRuntimeSupportMode::Unknown,
              std::string("allowed-parameter runtime name has unknown support: ") +
                  capability.legacy_type_name);
        Check(IsExecutableRuntimeSupportMode(support.mode),
              std::string("allowed-parameter runtime name is not executable: ") +
                  capability.legacy_type_name);
        auto supported_axis = std::find_if(
            support.allowed_parameter_values.begin(),
            support.allowed_parameter_values.end(),
            [&capability](
                const cyxwiz::PipelineAllowedParameterValuesRuntimeCapability&
                    runtime_capability) {
                return std::string(runtime_capability.parameter_name) ==
                       capability.parameter_name;
            });
        Check(supported_axis != support.allowed_parameter_values.end(),
              std::string("runtime support should carry allowed-parameter axis: ") +
                  capability.legacy_type_name + "." + capability.parameter_name);
        Check(capability.parameter_name != nullptr &&
                  IsDescriptiveParameterName(capability.parameter_name),
              std::string("allowed parameter name is too weak: ") +
                  capability.legacy_type_name);
        Check(capability.default_value != nullptr,
              std::string("allowed parameter default is missing: ") +
                  capability.legacy_type_name);
        Check(!capability.allowed_values.empty(),
              std::string("allowed parameter value list is empty: ") +
                  capability.legacy_type_name);
    }

    for (const auto& capability :
         cyxwiz::GetPipelineIntegerParameterRuntimeCapabilities()) {
        const auto integer_parameters =
            cyxwiz::ResolvePipelineIntegerParameters(capability.legacy_type_name);
        Check(!integer_parameters.empty(),
              std::string("integer-parameter runtime name does not resolve: ") +
                  capability.legacy_type_name);
        const auto support = cyxwiz::ResolvePipelineRuntimeSupport(
            capability.legacy_type_name);
        Check(support.mode != cyxwiz::PipelineRuntimeSupportMode::Unknown,
              std::string("integer-parameter runtime name has unknown support: ") +
                  capability.legacy_type_name);
        Check(IsExecutableRuntimeSupportMode(support.mode),
              std::string("integer-parameter runtime name is not executable: ") +
                  capability.legacy_type_name);
        auto supported_axis = std::find_if(
            support.integer_parameters.begin(),
            support.integer_parameters.end(),
            [&capability](
                const cyxwiz::PipelineIntegerParameterRuntimeCapability&
                    runtime_capability) {
                return std::string(runtime_capability.parameter_name) ==
                           capability.parameter_name &&
                       runtime_capability.minimum == capability.minimum &&
                       runtime_capability.comma_separated ==
                           capability.comma_separated;
            });
        Check(supported_axis != support.integer_parameters.end(),
              std::string("runtime support should carry integer-parameter axis: ") +
                  capability.legacy_type_name + "." + capability.parameter_name);
        Check(capability.parameter_name != nullptr &&
                  IsDescriptiveParameterName(capability.parameter_name),
              std::string("integer parameter name is too weak: ") +
                  capability.legacy_type_name);
    }

    for (const auto& capability :
         cyxwiz::GetPipelineFloatParameterRuntimeCapabilities()) {
        const auto float_parameters =
            cyxwiz::ResolvePipelineFloatParameters(capability.legacy_type_name);
        Check(!float_parameters.empty(),
              std::string("float-parameter runtime name does not resolve: ") +
                  capability.legacy_type_name);
        const auto support = cyxwiz::ResolvePipelineRuntimeSupport(
            capability.legacy_type_name);
        Check(support.mode != cyxwiz::PipelineRuntimeSupportMode::Unknown,
              std::string("float-parameter runtime name has unknown support: ") +
                  capability.legacy_type_name);
        Check(IsExecutableRuntimeSupportMode(support.mode),
              std::string("float-parameter runtime name is not executable: ") +
                  capability.legacy_type_name);
        auto supported_axis = std::find_if(
            support.float_parameters.begin(),
            support.float_parameters.end(),
            [&capability](
                const cyxwiz::PipelineFloatParameterRuntimeCapability&
                    runtime_capability) {
                return std::string(runtime_capability.parameter_name) ==
                           capability.parameter_name &&
                       runtime_capability.minimum == capability.minimum &&
                       runtime_capability.maximum == capability.maximum &&
                       runtime_capability.minimum_inclusive ==
                           capability.minimum_inclusive &&
                       runtime_capability.maximum_inclusive ==
                           capability.maximum_inclusive;
            });
        Check(supported_axis != support.float_parameters.end(),
              std::string("runtime support should carry float-parameter axis: ") +
                  capability.legacy_type_name + "." + capability.parameter_name);
        Check(capability.parameter_name != nullptr &&
                  IsDescriptiveParameterName(capability.parameter_name),
              std::string("float parameter name is too weak: ") +
                  capability.legacy_type_name);
        const bool range_has_bound =
            capability.minimum.has_value() || capability.maximum.has_value();
        const bool range_order_is_valid =
            !capability.minimum.has_value() ||
            !capability.maximum.has_value() ||
            *capability.maximum >= *capability.minimum;
        Check(range_has_bound && range_order_is_valid,
              std::string("float parameter range is invalid: ") +
                  capability.legacy_type_name + "." + capability.parameter_name);
    }

    const std::vector<gui::NodeType> supported_model_nodes = {
        gui::NodeType::Dense,
        gui::NodeType::Dropout,
        gui::NodeType::BatchNorm,
        gui::NodeType::LSTM,
        gui::NodeType::GRU,
        gui::NodeType::RNN,
        gui::NodeType::Embedding,
        gui::NodeType::ReLU,
        gui::NodeType::LeakyReLU,
        gui::NodeType::ELU,
        gui::NodeType::GELU,
        gui::NodeType::Swish,
        gui::NodeType::Mish,
        gui::NodeType::Hardswish,
        gui::NodeType::Hardsigmoid,
        gui::NodeType::ReLU6,
        gui::NodeType::Sigmoid,
        gui::NodeType::Tanh,
        gui::NodeType::Softmax,
    };
    for (auto type : supported_model_nodes) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr, "missing supported model metadata for type " + TypeId(type));
        Check(meta->status == cyxwiz::NodeImplementationStatus::Implemented,
              "supported model type " + TypeId(type) + " should be marked implemented");
        const auto support = cyxwiz::ResolvePipelineTrainingBackendSupport(type);
        Check(support.mode == cyxwiz::PipelineTrainingBackendSupportMode::Allowed,
              "supported model type should be allowed by training backend support: " +
                  TypeId(type));
        Check(support.compile_supported && support.training_supported,
              "supported model type should not be blocked by training backend support: " +
                  TypeId(type));
        Check(cyxwiz::IsPipelineSupportedTrainingBackendNode(type),
              "supported model type should be named in central training support: " +
                  TypeId(type));
        CheckSupportAxis(
            meta,
            "Training Backend",
            cyxwiz::PipelineTrainingBackendSupportModeName(
                cyxwiz::PipelineTrainingBackendSupportMode::Allowed),
            true,
            TypeId(type));
        CheckSupportAxis(meta, "Compile", "supported", true, TypeId(type));
        CheckSupportAxis(meta, "Training", "supported", true, TypeId(type));
        CheckSupportAxis(meta, "Implementation Owner", "training_backend", true, TypeId(type));
        CheckSupportAxis(meta, "Support State", "real", true, TypeId(type));
        if (FindSupportAxis(meta, "Workflow Lane") != nullptr) {
            CheckSupportAxis(meta, "Workflow Lane", "deep_learning", true, TypeId(type));
        }
    }

    Check(std::string(cyxwiz::PipelineTrainingSupportRoleName(
              cyxwiz::PipelineTrainingSupportRole::ModelLayer)) == "model_layer",
          "training role name for model layer is stable");
    Check(std::string(cyxwiz::PipelineTrainingSupportRoleName(
              cyxwiz::PipelineTrainingSupportRole::Activation)) == "activation",
          "training role name for activation is stable");
    Check(std::string(cyxwiz::PipelineTrainingSupportRoleName(
              cyxwiz::PipelineTrainingSupportRole::Loss)) == "loss",
          "training role name for loss is stable");
    Check(std::string(cyxwiz::PipelineTrainingSupportRoleName(
              cyxwiz::PipelineTrainingSupportRole::Optimizer)) == "optimizer",
          "training role name for optimizer is stable");
    Check(std::string(cyxwiz::PipelineTrainingSupportRoleName(
              cyxwiz::PipelineTrainingSupportRole::DataSource)) ==
              "data_source",
          "training role name for data source is stable");
    Check(std::string(cyxwiz::PipelineTrainingSupportRoleName(
              cyxwiz::PipelineTrainingSupportRole::Preprocessing)) ==
              "preprocessing",
          "training role name for preprocessing is stable");
    Check(std::string(cyxwiz::PipelineTrainingSupportRoleName(
              cyxwiz::PipelineTrainingSupportRole::TrainingControl)) ==
              "training_control",
          "training role name for training control is stable");

    struct TrainingRoleCase {
        gui::NodeType node_type;
        const char* role;
    };
    std::vector<TrainingRoleCase> training_role_cases = {
        {gui::NodeType::Dense, "model_layer"},
        {gui::NodeType::Dropout, "model_layer"},
        {gui::NodeType::BatchNorm, "model_layer"},
        {gui::NodeType::LSTM, "model_layer"},
        {gui::NodeType::GRU, "model_layer"},
        {gui::NodeType::RNN, "model_layer"},
        {gui::NodeType::Embedding, "model_layer"},
        {gui::NodeType::Flatten, "model_layer"},
        {gui::NodeType::TimeDistributed, "model_layer"},
        {gui::NodeType::ReLU, "activation"},
        {gui::NodeType::Sigmoid, "activation"},
        {gui::NodeType::Tanh, "activation"},
        {gui::NodeType::Softmax, "activation"},
        {gui::NodeType::LeakyReLU, "activation"},
        {gui::NodeType::ELU, "activation"},
        {gui::NodeType::GELU, "activation"},
        {gui::NodeType::Swish, "activation"},
        {gui::NodeType::Mish, "activation"},
        {gui::NodeType::Hardswish, "activation"},
        {gui::NodeType::Hardsigmoid, "activation"},
        {gui::NodeType::ReLU6, "activation"},
        {gui::NodeType::MSELoss, "loss"},
        {gui::NodeType::CrossEntropyLoss, "loss"},
        {gui::NodeType::BCELoss, "loss"},
        {gui::NodeType::BCEWithLogits, "loss"},
        {gui::NodeType::L1Loss, "loss"},
        {gui::NodeType::SmoothL1Loss, "loss"},
        {gui::NodeType::HuberLoss, "loss"},
        {gui::NodeType::NLLLoss, "loss"},
        {gui::NodeType::PreferencePairLoss, "loss"},
        {gui::NodeType::CoxLoss, "loss"},
        {gui::NodeType::SISDRLoss, "loss"},
        {gui::NodeType::MultiResolutionStftLoss, "loss"},
        {gui::NodeType::SoftDiceLoss, "loss"},
        {gui::NodeType::TverskyLoss, "loss"},
        {gui::NodeType::JaccardLoss, "loss"},
    };
    for (const auto type : kOptimizerTypes) training_role_cases.push_back({type, "optimizer"});
    for (const auto& role_case : training_role_cases) {
        const auto* meta = metadata.GetMetadata(role_case.node_type);
        Check(cyxwiz::IsPipelineSupportedTrainingRoleNode(role_case.node_type),
              "training role should be centralized for type " +
                  TypeId(role_case.node_type));
        Check(meta != nullptr,
              "training role metadata should be registered for type " +
                  TypeId(role_case.node_type));
        CheckSupportAxis(
            meta,
            "Training Role",
            role_case.role,
            true,
            TypeId(role_case.node_type));
        if (std::string(role_case.role) == "model_layer") {
            CheckSupportAxis(
                meta,
                "Model Builder",
                "supported",
                true,
                TypeId(role_case.node_type));
        } else if (std::string(role_case.role) == "activation") {
            CheckSupportAxis(
                meta,
                "Activation",
                "supported",
                true,
                TypeId(role_case.node_type));
        } else if (std::string(role_case.role) == "loss") {
            CheckSupportAxis(
                meta,
                "Loss",
                "supported",
                true,
                TypeId(role_case.node_type));
        } else if (std::string(role_case.role) == "optimizer") {
            CheckSupportAxis(
                meta,
                "Optimizer",
                "supported",
                true,
                TypeId(role_case.node_type));
        }
        CheckSupportAxis(
            meta,
            "Implementation Owner",
            "training_backend",
            true,
            TypeId(role_case.node_type));
        CheckSupportAxis(
            meta,
            "Compile",
            "supported",
            true,
            TypeId(role_case.node_type));
        CheckSupportAxis(
            meta,
            "Training",
            "supported",
            true,
            TypeId(role_case.node_type));
        CheckSupportAxisReasonContains(
            meta, "Training Role", "", TypeId(role_case.node_type));
    }

    const auto* linear_regression_meta =
        metadata.GetMetadata(gui::NodeType::LinearRegressionNode);
    Check(linear_regression_meta != nullptr, "LinearRegression metadata should exist");
    CheckSupportAxis(
        linear_regression_meta,
        "Workflow Lane",
        "classic_ml",
        true,
        "LinearRegression");
    CheckSupportAxisReasonContains(
        linear_regression_meta, "Workflow Lane", "classical ML",
        "LinearRegression");

    const auto* polynomial_regression_meta =
        metadata.GetMetadata(gui::NodeType::PolynomialRegressionNode);
    Check(polynomial_regression_meta != nullptr, "PolynomialRegression metadata should exist");
    CheckSupportAxis(
        polynomial_regression_meta,
        "Workflow Lane",
        "classic_ml",
        true,
        "PolynomialRegression");
    CheckSupportAxisReasonContains(
        polynomial_regression_meta, "Workflow Lane", "classical ML",
        "PolynomialRegression");

    const auto* decision_tree_meta =
        metadata.GetMetadata(gui::NodeType::DecisionTreeClassifier);
    Check(decision_tree_meta != nullptr, "DecisionTree metadata should exist");
    Check(decision_tree_meta->status == cyxwiz::NodeImplementationStatus::Implemented,
          "DecisionTree metadata should be implemented");
    Check(decision_tree_meta->badge != "Blocked",
          "DecisionTree metadata should not be blocked");
    Check(HasInputType(decision_tree_meta, "Data", gui::PinType::Dataset),
          "DecisionTree should expose a table input");
    Check(HasOutputType(decision_tree_meta, "Predictions", gui::PinType::Dataset),
          "DecisionTree should expose a table prediction output");
    Check(HasParameter(decision_tree_meta, "target_col") &&
              HasParameter(decision_tree_meta, "feature_cols") &&
              HasParameter(decision_tree_meta, "prediction_col") &&
              HasParameter(decision_tree_meta, "model_path") &&
              HasParameter(decision_tree_meta, "max_depth") &&
              HasParameter(decision_tree_meta, "min_samples_split") &&
              HasParameter(decision_tree_meta, "min_samples_leaf") &&
              HasParameter(decision_tree_meta, "criterion"),
          "DecisionTree should expose classifier properties in metadata");
    Check(HasEnumValue(decision_tree_meta, "criterion", "gini") &&
              HasEnumValue(decision_tree_meta, "criterion", "entropy"),
          "DecisionTree criterion should expose supported split criteria");
    CheckSupportAxis(
        decision_tree_meta,
        "Workflow Lane",
        "classic_ml",
        true,
        "DecisionTreeClassifier");
    CheckSupportAxisReasonContains(
        decision_tree_meta, "Workflow Lane", "classical ML",
        "DecisionTreeClassifier");

    const auto* random_forest_meta =
        metadata.GetMetadata(gui::NodeType::RandomForestClassifier);
    Check(random_forest_meta != nullptr, "RandomForest metadata should exist");
    Check(random_forest_meta->status == cyxwiz::NodeImplementationStatus::Implemented,
          "RandomForest metadata should be implemented");
    Check(random_forest_meta->badge != "Blocked",
          "RandomForest metadata should not be blocked");
    Check(HasInputType(random_forest_meta, "Data", gui::PinType::Dataset),
          "RandomForest should expose a table input");
    Check(HasOutputType(random_forest_meta, "Predictions", gui::PinType::Dataset),
          "RandomForest should expose a table prediction output");
    Check(HasParameter(random_forest_meta, "target_col") &&
              HasParameter(random_forest_meta, "feature_cols") &&
              HasParameter(random_forest_meta, "prediction_col") &&
              HasParameter(random_forest_meta, "model_path") &&
              HasParameter(random_forest_meta, "n_estimators") &&
              HasParameter(random_forest_meta, "max_depth") &&
              HasParameter(random_forest_meta, "min_samples_split") &&
              HasParameter(random_forest_meta, "min_samples_leaf") &&
              HasParameter(random_forest_meta, "criterion") &&
              HasParameter(random_forest_meta, "max_features") &&
              HasParameter(random_forest_meta, "seed"),
          "RandomForest should expose classifier properties in metadata");
    Check(HasEnumValue(random_forest_meta, "criterion", "gini") &&
              HasEnumValue(random_forest_meta, "criterion", "entropy"),
          "RandomForest criterion should expose supported split criteria");
    Check(HasEnumValue(random_forest_meta, "max_features", "sqrt") &&
              HasEnumValue(random_forest_meta, "max_features", "log2") &&
              HasEnumValue(random_forest_meta, "max_features", "all"),
          "RandomForest max_features should expose supported feature modes");
    CheckSupportAxis(
        random_forest_meta,
        "Workflow Lane",
        "classic_ml",
        true,
        "RandomForestClassifier");
    CheckSupportAxisReasonContains(
        random_forest_meta, "Workflow Lane", "classical ML",
        "RandomForestClassifier");

    const auto* gradient_boosting_meta =
        metadata.GetMetadata(gui::NodeType::GradientBoostingClassifier);
    Check(gradient_boosting_meta != nullptr,
          "GradientBoosting metadata should exist");
    Check(gradient_boosting_meta->status ==
              cyxwiz::NodeImplementationStatus::Implemented,
          "GradientBoosting metadata should be implemented");
    Check(gradient_boosting_meta->badge != "Blocked",
          "GradientBoosting metadata should not be blocked");
    Check(HasInputType(gradient_boosting_meta, "Data", gui::PinType::Dataset),
          "GradientBoosting should expose a table input");
    Check(HasOutputType(gradient_boosting_meta, "Predictions",
                        gui::PinType::Dataset),
          "GradientBoosting should expose a table prediction output");
    Check(HasParameter(gradient_boosting_meta, "target_col") &&
              HasParameter(gradient_boosting_meta, "feature_cols") &&
              HasParameter(gradient_boosting_meta, "prediction_col") &&
              HasParameter(gradient_boosting_meta, "model_path") &&
              HasParameter(gradient_boosting_meta, "n_estimators") &&
              HasParameter(gradient_boosting_meta, "learning_rate") &&
              HasParameter(gradient_boosting_meta, "max_depth") &&
              HasParameter(gradient_boosting_meta, "min_samples_split") &&
              HasParameter(gradient_boosting_meta, "min_samples_leaf"),
          "GradientBoosting should expose classifier properties in metadata");
    CheckSupportAxis(
        gradient_boosting_meta,
        "Workflow Lane",
        "classic_ml",
        true,
        "GradientBoostingClassifier");
    CheckSupportAxisReasonContains(
        gradient_boosting_meta, "Workflow Lane", "classical ML",
        "GradientBoostingClassifier");

    const auto* tree_predictor_meta =
        metadata.GetMetadata(gui::NodeType::TreeModelPredictor);
    Check(tree_predictor_meta != nullptr,
          "TreeModelPredictor metadata should exist");
    Check(tree_predictor_meta->status ==
              cyxwiz::NodeImplementationStatus::Implemented,
          "TreeModelPredictor metadata should be implemented");
    Check(tree_predictor_meta->badge != "Blocked",
          "TreeModelPredictor metadata should not be blocked");
    Check(HasInputType(tree_predictor_meta, "Data", gui::PinType::Dataset),
          "TreeModelPredictor should expose a table input");
    Check(HasOutputType(tree_predictor_meta, "Predictions",
                        gui::PinType::Dataset),
          "TreeModelPredictor should expose a table prediction output");
    Check(HasParameter(tree_predictor_meta, "model_path") &&
              HasParameter(tree_predictor_meta, "feature_cols") &&
              HasParameter(tree_predictor_meta, "prediction_col"),
          "TreeModelPredictor should expose inference properties in metadata");
    CheckSupportAxis(
        tree_predictor_meta,
        "Workflow Lane",
        "classic_ml",
        true,
        "TreeModelPredictor");
    CheckSupportAxisReasonContains(
        tree_predictor_meta, "Workflow Lane", "classical ML",
        "TreeModelPredictor");

    for (auto type : {
             gui::NodeType::StandardScaler,
             gui::NodeType::TimeSeriesWindow,
             gui::NodeType::TextTokenizer,
             gui::NodeType::KMeansCluster,
         }) {
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr,
              "Data Studio analytics lane metadata should exist for type " +
                  TypeId(type));
        CheckSupportAxis(
            meta,
            "Workflow Lane",
            "data_studio_analytics",
            true,
            TypeId(type));
        CheckSupportAxisReasonContains(
            meta, "Workflow Lane", "Data Studio analytics", TypeId(type));
    }

    const auto* mse_loss_meta = metadata.GetMetadata(gui::NodeType::MSELoss);
    Check(mse_loss_meta != nullptr, "MSELoss metadata should exist");
    CheckSupportAxis(mse_loss_meta, "Task Type", "regression", true, "MSELoss");
    CheckSupportAxisReasonContains(
        mse_loss_meta, "Task Type", "numeric targets", "MSELoss");

    const auto* cross_entropy_meta =
        metadata.GetMetadata(gui::NodeType::CrossEntropyLoss);
    Check(cross_entropy_meta != nullptr, "CrossEntropyLoss metadata should exist");
    Check(cross_entropy_meta->name.find("Token CE") != std::string::npos,
          "CrossEntropyLoss metadata should advertise token CE use");
    Check(HasParameter(cross_entropy_meta, "ignore_index"),
          "CrossEntropyLoss metadata should expose ignore_index for padded token labels");
    CheckSupportAxis(
        cross_entropy_meta,
        "Task Type",
        "multiclass_classification",
        true,
        "CrossEntropyLoss");
    CheckSupportAxisReasonContains(
        cross_entropy_meta, "Task Type", "class labels", "CrossEntropyLoss");

    Check(SearchContainsType(metadata, "bce", gui::NodeType::BCELoss),
          "searching bce should find BCE Loss metadata");
    Check(SearchContainsType(metadata, "bce", gui::NodeType::BCEWithLogits),
          "searching bce should find BCE with Logits metadata");
    Check(SearchContainsType(metadata, "binary", gui::NodeType::BCELoss),
          "searching binary should find BCE Loss metadata");
    Check(SearchContainsType(metadata, "binary", gui::NodeType::BCEWithLogits),
          "searching binary should find BCE with Logits metadata");
    Check(SearchContainsType(metadata, "negative log likelihood", gui::NodeType::NLLLoss),
          "searching negative log likelihood should find NLL Loss metadata");
    Check(SearchContainsType(metadata, "dpo", gui::NodeType::PreferencePairLoss),
          "searching dpo should find Preference Loss metadata");
    Check(SearchContainsType(metadata, "preference", gui::NodeType::PreferencePairLoss),
          "searching preference should find Preference Loss metadata");
    Check(SearchContainsType(metadata, "soft dice", gui::NodeType::SoftDiceLoss),
          "searching soft dice should find Soft Dice Loss metadata");
    Check(SearchContainsType(metadata, "segmentation", gui::NodeType::SoftDiceLoss),
          "searching segmentation should find Soft Dice Loss metadata");
    Check(SearchContainsType(metadata, "tversky", gui::NodeType::TverskyLoss),
          "searching tversky should find Tversky Loss metadata");
    Check(SearchContainsType(metadata, "segmentation", gui::NodeType::TverskyLoss),
          "searching segmentation should find Tversky Loss metadata");
    Check(SearchContainsType(metadata, "jaccard", gui::NodeType::JaccardLoss),
          "searching jaccard should find Jaccard Loss metadata");
    Check(SearchContainsType(metadata, "iou", gui::NodeType::JaccardLoss),
          "searching iou should find Jaccard Loss metadata");
    Check(SearchContainsType(metadata, "segmentation", gui::NodeType::JaccardLoss),
          "searching segmentation should find Jaccard Loss metadata");
    Check(SearchContainsType(metadata, "accuracy", gui::NodeType::ClassificationMetricsNode),
          "searching accuracy should find Classification Metrics metadata");
    Check(SearchContainsType(metadata, "f1", gui::NodeType::ClassificationMetricsNode),
          "searching f1 should find Classification Metrics metadata");
    Check(SearchContainsType(metadata, "optimization", gui::NodeType::Adam),
          "searching optimization should find training optimizer metadata");
    Check(SearchContainsType(metadata, "optimization", gui::NodeType::CrossEntropyLoss),
          "searching optimization should find training loss metadata");

    const auto* time_distributed_meta =
        metadata.GetMetadata(gui::NodeType::TimeDistributed);
    Check(time_distributed_meta != nullptr,
          "TimeDistributed metadata should exist");
    Check(time_distributed_meta->name.find("Dense") != std::string::npos,
          "TimeDistributed metadata should expose the token dense head label");
    Check(time_distributed_meta->brief_description.find("token-classifier") !=
              std::string::npos,
          "TimeDistributed metadata should explain the token classifier role");
    Check(HasOutputType(time_distributed_meta, "Output", gui::PinType::Tensor),
          "TimeDistributed metadata should expose tensor logits output");
    Check(time_distributed_meta->inputs.size() == 1 &&
              time_distributed_meta->inputs[0].required &&
              time_distributed_meta->parameters.size() == 2 &&
              ParameterMatches(time_distributed_meta, "units", "int", "128") &&
              ParameterMatches(time_distributed_meta, "tie_embedding", "bool", "false") &&
              time_distributed_meta->help_text.find("not a generic wrapper") !=
                  std::string::npos,
          "TimeDistributed should expose only its concrete Dense sequence-head contract");

    const auto* embedding_meta =
        metadata.GetMetadata(gui::NodeType::Embedding);
    Check(embedding_meta != nullptr &&
              embedding_meta->status ==
                  cyxwiz::NodeImplementationStatus::Implemented &&
              embedding_meta->inputs.size() == 1 &&
              embedding_meta->inputs[0].name == "Indices" &&
              embedding_meta->inputs[0].type == gui::PinType::Tensor &&
              embedding_meta->outputs.size() == 1 &&
              embedding_meta->outputs[0].name == "Embeddings",
          "Embedding metadata should expose the executable rank-aware Tensor pins");
    Check(embedding_meta->parameters.size() == 8 &&
              ParameterMatches(embedding_meta, "num_embeddings", "int", "10000") &&
              ParameterMatches(embedding_meta, "embedding_dim", "int", "256") &&
              ParameterMatches(embedding_meta, "padding_idx", "int", "-1") &&
              ParameterMatches(embedding_meta, "max_norm", "float", "0") &&
              ParameterMatches(embedding_meta, "freeze", "bool", "false") &&
              ParameterMatches(embedding_meta, "weights_file", "file", "") &&
              ParameterMatches(embedding_meta, "init_mode", "enum", "normal") &&
              ParameterMatches(embedding_meta, "output_weights_file", "file", "") &&
              !HasParameter(embedding_meta, "embedding_weights_file"),
          "Embedding metadata should centralize runtime and dialog fields without persisting its legacy alias");

    const std::map<std::string, std::string> valid_embedding = {
        {"num_embeddings", "100"},
        {"embedding_dim", "16"},
        {"padding_idx", "0"},
        {"max_norm", "0"},
    };
    Check(!cyxwiz::ResolveInvalidSequenceProjectionConfigurationReason(
               gui::NodeType::Embedding, valid_embedding),
          "valid Embedding configuration should pass the shared policy");
    auto invalid_padding = valid_embedding;
    invalid_padding["padding_idx"] = "100";
    Check(cyxwiz::ResolveInvalidSequenceProjectionConfigurationReason(
              gui::NodeType::Embedding, invalid_padding).has_value(),
          "Embedding padding outside the vocabulary should fail closed");
    const std::map<std::string, std::string> conflicting_head = {
        {"units", "4"}, {"out_features", "5"}};
    Check(cyxwiz::ResolveInvalidSequenceProjectionConfigurationReason(
              gui::NodeType::TimeDistributed, conflicting_head).has_value(),
          "conflicting TimeDistributed width aliases should fail closed");

    // TOFIX134 P2: the Plot node replaced Bar Chart and the plot templates.
    const auto* plot_meta = metadata.GetMetadata(gui::NodeType::Plot);
    Check(plot_meta != nullptr, "Plot metadata should exist");
    Check(plot_meta->status == cyxwiz::NodeImplementationStatus::Implemented,
          "Plot should be an implemented UI workflow node");
    CheckSupportAxis(plot_meta, "Implementation Owner", "ui_only", true, "Plot");
    CheckSupportAxis(plot_meta, "Support State", "partial", true, "Plot");
    Check(cyxwiz::CanAddNodeToGraph(*plot_meta),
          "frontend blocked state for UI-only partial nodes should come from support_axes");
    CheckSupportAxisReasonContains(
        plot_meta, "Implementation Owner", "UI/panel workflow surface",
        "Plot");
    for (const auto retired : {gui::NodeType::BarChart, gui::NodeType::LinePlot, gui::NodeType::VisualizeData}) {
        Check(metadata.GetMetadata(retired) == nullptr,
              "retired plot node types are not registered: " + TypeId(retired));
    }
    Check(metadata.GetMetadata(gui::NodeType::TensorReshape) == nullptr,
          "retired Tensor Reshape (the Reshape node replaced it) is not registered");
    Check(metadata.GetMetadata(gui::NodeType::HDF5Dataset) == nullptr,
          "retired HDF5 Reader (Data Input replaced it) is not registered");
    for (const auto retired : {gui::NodeType::AudioInput, gui::NodeType::AudioFolderDataset}) {
        Check(metadata.GetMetadata(retired) == nullptr,
              "retired audio source nodes (Data Input replaced them) are not registered: " + TypeId(retired));
    }
    Check(metadata.GetMetadata(gui::NodeType::HuggingFaceDataset) == nullptr,
          "the removed Hugging Face Dataset node is not registered");
    Check(metadata.GetMetadata(gui::NodeType::KaggleDataset) == nullptr,
          "the removed Kaggle Dataset node is not registered");
    Check(metadata.GetMetadata(gui::NodeType::Bidirectional) == nullptr,
          "retired Bidirectional (the recurrent layers' bidirectional setting replaced it) is not registered");
    Check(metadata.GetMetadata(gui::NodeType::SelfAttention) == nullptr,
          "retired Self Attention (Multi-Head Attention replaced it) is not registered");
    Check(metadata.GetMetadata(gui::NodeType::SharedEncoder) == nullptr &&
              metadata.GetMetadata(gui::NodeType::SiameseBranch) == nullptr,
          "retired Shared Encoder / Siamese Branch (metric-learning losses run the model once over the "
          "stacked batch) are not registered");
    for (const auto retired : {gui::NodeType::GymEnvironment, gui::NodeType::ReplayBufferNode,
                               gui::NodeType::PolicyNetwork, gui::NodeType::ValueNetwork, gui::NodeType::RLTraining}) {
        Check(metadata.GetMetadata(retired) == nullptr,
              "retired RL sketch nodes (the PPO graph replaced them) are not registered: " + TypeId(retired));
    }

    const auto* standard_scaler_meta =
        metadata.GetMetadata(gui::NodeType::StandardScaler);
    Check(standard_scaler_meta != nullptr,
          "StandardScaler metadata should exist for frontend support-axis guard");
    CheckSupportAxis(standard_scaler_meta, "Support State", "real", true,
                     "StandardScaler");
    Check(cyxwiz::CanAddNodeToGraph(*standard_scaler_meta),
          "frontend should not block real operator-backed nodes when support_axes are supported");

    for (const auto& capability :
         cyxwiz::GetPipelineFailClosedRuntimeCapabilities()) {
        auto expected_metadata_type = capability.metadata_node_type;
        if (!expected_metadata_type.has_value()) {
            expected_metadata_type = capability.node_type;
        }
        if (!expected_metadata_type.has_value()) {
            continue;
        }
        const auto* meta = metadata.GetMetadata(*expected_metadata_type);
        if (!meta) {
            Check(!capability.metadata_node_type.has_value(),
                  std::string("missing explicitly mapped fail-closed metadata for runtime name ") +
                      capability.legacy_type_name);
            continue;
        }
        if (capability.blocks_metadata_status) {
            Check(meta->status == cyxwiz::NodeImplementationStatus::Template,
                  std::string("fail-closed runtime metadata should not be marked implemented: ") +
                      capability.legacy_type_name);
            Check(meta->badge == "Blocked",
                  std::string("fail-closed runtime metadata should carry blocked badge: ") +
                      capability.legacy_type_name);
        } else {
            Check(meta->status == cyxwiz::NodeImplementationStatus::Implemented ||
                      meta->status == cyxwiz::NodeImplementationStatus::Template,
                  std::string("non-blocking fail-closed runtime metadata should stay registered: ") +
                      capability.legacy_type_name);
        }
        CheckSupportAxis(
            meta,
            "Runtime",
            "fail_closed",
            false,
            capability.legacy_type_name);
        const auto* runtime_axis = FindSupportAxis(meta, "Runtime");
        Check(runtime_axis != nullptr &&
                  capability.reason != nullptr &&
                  runtime_axis->reason.find(capability.reason) !=
                      std::string::npos,
              std::string("fail-closed runtime support axis should expose reason: ") +
                  capability.legacy_type_name);
        CheckSupportAxis(
            meta,
            "Pipeline Executor",
            "unsupported",
            false,
            capability.legacy_type_name);
        if (capability.blocks_metadata_status) {
            CheckSupportAxis(
                meta,
                "Support State",
                "blocked",
                false,
                capability.legacy_type_name);
        } else {
            const auto* support_state = FindSupportAxis(meta, "Support State");
            Check(support_state != nullptr,
                  std::string("missing support axis Support State: ") +
                      capability.legacy_type_name);
            Check(support_state->value == "partial" ||
                      support_state->value == "real",
                  std::string("non-blocking fail-closed runtime metadata should keep partial or real support state: ") +
                      capability.legacy_type_name);
            Check(support_state->supported,
                  std::string("non-blocking fail-closed runtime metadata should keep supported state: ") +
                      capability.legacy_type_name);
        }
        if (capability.blocks_metadata_status || meta->IsTemplate() ||
            meta->badge == "Blocked") {
            Check(!cyxwiz::CanAddNodeToGraph(*meta),
                  std::string("globally blocked fail-closed metadata should not be addable: ") +
                      capability.legacy_type_name);
        } else {
            Check(cyxwiz::CanAddNodeToGraph(*meta),
                  std::string("lane-specific PipelineExecutor limitations should not block another executable lane: ") +
                      capability.legacy_type_name);
        }
        Check(!FrontendSupportBlockReasonFromAxes(meta).empty(),
              std::string("frontend blocked reason should be available from fail-closed support_axes: ") +
                  capability.legacy_type_name);
    }

    for (const auto& capability :
         cyxwiz::GetPipelineUnsupportedSequentialModelLayerCapabilities()) {
        const auto type = capability.node_type;
        const auto* meta = metadata.GetMetadata(type);
        Check(meta != nullptr,
              "missing unsupported training metadata for type " + TypeId(type));
        Check(meta->status == cyxwiz::NodeImplementationStatus::Template,
              "unsupported training type " + TypeId(type) +
                  " should not be marked implemented");
        Check(meta->badge == "Blocked",
              "unsupported training type " + TypeId(type) +
                  " should carry blocked badge");
        CheckSupportAxis(
            meta,
            "Training Backend",
            cyxwiz::PipelineTrainingBackendSupportModeName(
                cyxwiz::PipelineTrainingBackendSupportMode::
                    UnsupportedSequentialModelLayer),
            false,
            TypeId(type));
        CheckSupportAxis(meta, "Model Builder", "unsupported", false, TypeId(type));
        CheckSupportAxis(meta, "Compile", "unsupported", false, TypeId(type));
        CheckSupportAxis(meta, "Training", "unsupported", false, TypeId(type));
        CheckSupportAxis(meta, "Implementation Owner", "training_backend", true, TypeId(type));
        CheckSupportAxis(meta, "Support State", "blocked", false, TypeId(type));
        Check(!cyxwiz::CanAddNodeToGraph(*meta),
              "frontend should block unsupported training nodes from support_axes: " +
                  TypeId(type));
        Check(!FrontendSupportBlockReasonFromAxes(meta).empty(),
              "frontend should find unsupported training reason from support_axes: " +
                  TypeId(type));
        const auto* training_axis = FindSupportAxis(meta, "Training Backend");
        Check(training_axis != nullptr &&
                  capability.reason != nullptr &&
                  training_axis->reason.find(capability.reason) !=
                      std::string::npos,
              "unsupported training type " + TypeId(type) +
                  " should expose reason on structured support axis");
    }

    const auto* compare = metadata.GetMetadata(gui::NodeType::TensorCompare);
    Check(compare != nullptr, "missing TensorCompare metadata");
    Check(HasInput(compare, "A", true),
          "TensorCompare should expose required A input");
    Check(HasInput(compare, "B", false),
          "TensorCompare should expose optional B input");
    Check(HasEnumValue(compare, "op", "=="),
          "TensorCompare should expose tensor compare operators");

    const auto* logical = metadata.GetMetadata(gui::NodeType::TensorLogicalMask);
    Check(logical != nullptr, "missing TensorLogicalMask metadata");
    Check(HasInput(logical, "A", true),
          "TensorLogicalMask should expose required A input");
    Check(HasInput(logical, "B", false),
          "TensorLogicalMask should expose optional B input");
    Check(HasEnumValue(logical, "op", "not"),
          "TensorLogicalMask should keep unary not");
    Check(HasEnumValue(logical, "op", "and") &&
          HasEnumValue(logical, "op", "or"),
          "TensorLogicalMask should expose binary and/or");

    const auto* ts_window = metadata.GetMetadata(gui::NodeType::TimeSeriesWindow);
    Check(ts_window != nullptr, "missing TimeSeriesWindow metadata");
    Check(HasInputType(ts_window, "Data", gui::PinType::Dataset),
          "TimeSeriesWindow should expose Dataset input");
    Check(HasOutputType(ts_window, "Windowed", gui::PinType::Dataset),
          "TimeSeriesWindow should expose one windowed Dataset output");
    Check(HasParameter(ts_window, "value_col") &&
          HasParameter(ts_window, "feature_cols") &&
          HasParameter(ts_window, "time_col") &&
          HasParameter(ts_window, "input_width") &&
          HasParameter(ts_window, "label_width") &&
          HasParameter(ts_window, "shift"),
          "TimeSeriesWindow should expose canonical operator parameters");

    const auto* ts_features = metadata.GetMetadata(gui::NodeType::TimeSeriesFeatures);
    Check(ts_features != nullptr, "missing TimeSeriesFeatures metadata");
    Check(HasInputType(ts_features, "Data", gui::PinType::Dataset),
          "TimeSeriesFeatures should expose Dataset input");
    Check(HasOutputType(ts_features, "Enriched", gui::PinType::Dataset),
          "TimeSeriesFeatures should expose one enriched Dataset output");
    Check(HasParameter(ts_features, "value_col") &&
          HasParameter(ts_features, "lag_values") &&
          HasParameter(ts_features, "rolling_windows") &&
          HasParameter(ts_features, "rolling_aggregations"),
          "TimeSeriesFeatures should expose canonical operator parameters");

    const auto* ts_split = metadata.GetMetadata(gui::NodeType::TimeSeriesSplit);
    Check(ts_split != nullptr, "missing TimeSeriesSplit metadata");
    Check(HasInputType(ts_split, "Data", gui::PinType::Dataset),
          "TimeSeriesSplit should expose Dataset input");
    Check(HasOutputType(ts_split, "Partitioned", gui::PinType::Dataset),
          "TimeSeriesSplit should expose one partitioned Dataset output");
    Check(HasParameter(ts_split, "train_ratio") &&
          HasParameter(ts_split, "val_ratio") &&
          HasParameter(ts_split, "test_ratio"),
          "TimeSeriesSplit should expose train/val/test ratio parameters");

    const auto pacf_support = cyxwiz::ResolvePipelineRuntimeSupport("PACFNode");
    const auto* pacf_metadata = metadata.GetMetadata(gui::NodeType::PACFNode);
    Check(pacf_metadata && HasParameter(pacf_metadata, "max_lag") &&
              !HasParameter(pacf_metadata, "lags"),
          "PACF legacy alias must not become a duplicate GUI property");
    for (const char* key : {"max_lag", "lags"}) {
        for (const char* value : {"-2", "0", "1.5", "bad", "", "9223372036854775808"}) {
            std::string error;
            Check(!cyxwiz::ValidatePipelineRuntimeParameterCapabilities(
                      "PACFNode", {{key, value}}, {}, pacf_support.integer_parameters,
                      {}, "pipeline", error) &&
                      error.find(std::string("PACFNode ") + key) != std::string::npos,
                  std::string("PACF preflight must reject invalid ") + key + "=" + value);
        }
        for (const char* value : {"-1", "1", "12"}) {
            std::string error;
            Check(cyxwiz::ValidatePipelineRuntimeParameterCapabilities(
                      "PACFNode", {{key, value}}, {}, pacf_support.integer_parameters,
                      {}, "pipeline", error),
                  std::string("PACF preflight must accept valid ") + key + "=" + value);
        }
    }

    const auto* convert = metadata.GetMetadata(gui::NodeType::DataConvert);
    Check(convert && HasParameter(convert, "excel_sheet"), "DataConvert must declare persisted worksheet selection");
    Check(HasParameter(convert, "excel_start_column"), "DataConvert must declare persisted start column");
    gui::MLNode convert_node{};
    convert_node.type = gui::NodeType::DataConvert;
    convert_node.parameters["excel_sheet"] = "Named Sheet";
    convert_node.parameters["excel_start_column"] = "AA";
    const auto convert_truth = gui::properties_truth::ResolveNodeTruth(convert_node);
    bool worksheet_truth = false, persisted_truth = false, column_truth = false;
    for (const auto& property : convert_truth.properties) {
        if (property.canonical_key == "excel_sheet")
            worksheet_truth = property.effective_value == "Named Sheet";
        if (property.canonical_key == "excel_start_column")
            column_truth = property.effective_value == "AA";
        if (property.canonical_key == "convert_result")
            persisted_truth = property.message.find("persisted representation") != std::string::npos;
        Check(property.message.find("without reparsing") == std::string::npos,
              "DataConvert properties must not promise source-table reuse for every format");
    }
    Check(worksheet_truth && persisted_truth, "DataConvert property truth must describe sheet selection and persisted results");
    Check(column_truth, "DataConvert property truth must describe selected start column");
    for (const auto direction : {cyxwiz::data_convert::Direction::Input, cyxwiz::data_convert::Direction::Output}) {
        const std::string key = direction == cyxwiz::data_convert::Direction::Input ? "input_format" : "output_format";
        const auto expected = cyxwiz::data_convert::PropertyChoices(direction, cyxwiz::data_convert::kBuildFeatures);
        for (const auto& parameter : convert->parameters)
            if (parameter.name == key) Check(parameter.enum_values == expected, "DataConvert property catalog drift: " + key);
        bool found = false;
        for (const auto& runtime : cyxwiz::GetPipelineAllowedParameterValuesRuntimeCapabilities()) {
            if (std::string(runtime.legacy_type_name) != "DataConvert" || std::string(runtime.parameter_name) != key) continue;
            found = true;
            Check(std::vector<std::string>(runtime.allowed_values.begin(), runtime.allowed_values.end()) == expected,
                  "DataConvert runtime/property catalog disagreement: " + key);
        }
        Check(found, "DataConvert runtime format constraint must exist: " + key);
    }
    // Execute Pipeline on a training graph runs the data steps and leaves
    // the training nodes to training.
    for (const auto type : {gui::NodeType::DataInput, gui::NodeType::StandardScaler, gui::NodeType::MinMaxScaler})
        Check(!cyxwiz::IsTrainingOnlyNode(type), "a data step runs in the data pipeline");
    for (const auto type : {gui::NodeType::DataSplit, gui::NodeType::DataLoader, gui::NodeType::Dense,
                            gui::NodeType::ReLU, gui::NodeType::CrossEntropyLoss, gui::NodeType::Adam,
                            gui::NodeType::Output})
        Check(cyxwiz::IsTrainingOnlyNode(type), "a training node is left to training");
    // A column transform's output is kept between runs unless it saves its
    // fitted values; Use saved values puts the file in the key (TOFIX178 0.5).
    {
        auto& operators = cyxwiz::PipelineOperatorFactory::Instance();
        std::string error;
        auto fit = operators.Create(gui::NodeType::StandardScaler);
        Check(fit && fit->Configure({{"columns", "a"}}, error) && fit->IsCacheable(),
              "a scaler that fits is kept: " + error);
        auto saving = operators.Create(gui::NodeType::StandardScaler);
        Check(saving->Configure({{"columns", "a"}, {"state_path", "s.cyxstate.json"}}, error) &&
                  !saving->IsCacheable(),
              "a scaler that saves its fitted values is not kept: " + error);
        auto saved = operators.Create(gui::NodeType::StandardScaler);
        std::vector<cyxwiz::PipelineOperatorCacheDependency> dependencies;
        Check(saved->Configure({{"columns", "a"}, {"operation_mode", "transform_only"},
                                {"state_path", "s.cyxstate.json"}}, error) &&
                  saved->IsCacheable() && saved->CollectCacheDependencies(dependencies, error) &&
                  dependencies.size() == 1 && dependencies[0].path == "s.cyxstate.json",
              "Use saved values is kept with the values file in the key: " + error);
    }
    // The compiler's every-row answer is the operators' own (TOFIX178 S0-g5).
    for (const auto type : cyxwiz::PipelineOperatorFactory::Instance().GetSupportedTypes()) {
        const auto op = cyxwiz::PipelineOperatorFactory::Instance().Create(type);
        Check(op && op->LearnsFromEveryRow() == cyxwiz::PipelineStepLearnsFromEveryRow(type),
              "PipelineStepLearnsFromEveryRow disagrees with operator " + (op ? op->GetName() : std::string("?")));
        // A fit pass learns from the Train rows (a split that cannot be made
        // then stops the run), and no step learns both ways.
        Check(!op || !op->NeedsFitPass() || cyxwiz::PipelineStepLearnsFromTrainRows(type),
              "PipelineStepLearnsFromTrainRows misses operator " + (op ? op->GetName() : std::string("?")));
        Check(!(cyxwiz::PipelineStepLearnsFromEveryRow(type) && cyxwiz::PipelineStepLearnsFromTrainRows(type)),
              "a step learns from every row and from the Train rows: " + (op ? op->GetName() : std::string("?")));
    }
    // The tree models fit on the Train rows (TOFIX274 274.2a), as the Cox
    // Model does; the other classic models and the clustering steps still
    // learn from every row.
    for (const auto type : {gui::NodeType::DecisionTreeClassifier, gui::NodeType::RandomForestClassifier,
                            gui::NodeType::GradientBoostingClassifier, gui::NodeType::CoxModel}) {
        const auto op = cyxwiz::PipelineOperatorFactory::Instance().Create(type);
        Check(op && !op->LearnsFromEveryRow() && !cyxwiz::PipelineStepLearnsFromEveryRow(type) &&
                  cyxwiz::PipelineStepLearnsFromTrainRows(type),
              "a tree model or the Cox Model learns from the Train rows: " + TypeId(type));
    }
    for (const auto type : {gui::NodeType::KMeansCluster, gui::NodeType::DBSCANCluster,
                            gui::NodeType::HierarchicalCluster, gui::NodeType::GMMCluster,
                            gui::NodeType::TSNENode, gui::NodeType::UMAPNode,
                            gui::NodeType::LinearRegressionNode, gui::NodeType::PolynomialRegressionNode,
                            gui::NodeType::NaiveBayesClassifier, gui::NodeType::KNNClassifier,
                            gui::NodeType::LogisticRegressionNode, gui::NodeType::SVMClassifier,
                            gui::NodeType::SVMRegressor}) {
        Check(cyxwiz::PipelineStepLearnsFromEveryRow(type) && !cyxwiz::PipelineStepLearnsFromTrainRows(type),
              "still learns from every row: " + TypeId(type));
    }
    std::cout << "Pipeline operator metadata drift guard passed\n";
    return 0;
}
