#include "../core/audio_features.h"
#include "../core/fitted_state_link.h"
#include "../core/frozen_layers.h"
#include "../core/graph_label_column.h"
#include "../core/image_cv_steps.h"
#include "../core/matching_pairs.h"
#include "properties_parameter_rules.h"
#include "../core/normalize_statistics.h"
#include "../core/parameter_visibility.h"
#include "../core/rl/run_keeping.h"
#include "../core/speaker_layers.h"
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <set>

namespace gui::properties_rules {

bool TryParseDoubleStrict(const std::string& text, double& value) {
    if (text.empty()) {
        return false;
    }

    char* end = nullptr;
    value = std::strtod(text.c_str(), &end);
    return end != text.c_str() && end && *end == '\0' && std::isfinite(value);
}

// Keep the entered magnitude until the same Float32 validation as training.
// Six significant digits can turn a valid beta just below one into one.
std::string FormatOptimizerSetting(double value) {
    char text[64];
    const auto result = std::to_chars(text, text + sizeof(text), value, std::chars_format::general);
    return std::string(text, result.ptr);
}

bool TryParseIntStrict(const std::string& text, int& value) {
    if (text.empty()) {
        return false;
    }

    char* end = nullptr;
    errno = 0;  // On Windows, long and int have the same range.
    long parsed = std::strtol(text.c_str(), &end, 10);
    if (errno == ERANGE || end != text.c_str() + text.size()) {
        return false;
    }
    if (parsed < std::numeric_limits<int>::min() || parsed > std::numeric_limits<int>::max()) {
        return false;
    }
    value = static_cast<int>(parsed);
    return true;
}

NumericRange ParseNumericRange(const std::string& validation) {
    NumericRange range;
    if (validation.empty()) {
        return range;
    }

    const size_t dash_pos = validation.find('-', 1);
    if (dash_pos == std::string::npos || dash_pos + 1 >= validation.size()) {
        return range;
    }

    double min_value = 0.0;
    double max_value = 0.0;
    if (!TryParseDoubleStrict(validation.substr(0, dash_pos), min_value) ||
        !TryParseDoubleStrict(validation.substr(dash_pos + 1), max_value) ||
        min_value > max_value) {
        return range;
    }

    range.min_value = min_value;
    range.max_value = max_value;
    range.has_range = true;
    return range;
}

namespace {

bool IsDialogOwnedNode(NodeType type) {
    switch (type) {
        case NodeType::DataInput:
        case NodeType::DataOutput:
            return true;
        default:
            return false;
    }
}

bool IsInternalParameterName(const std::string& name) {
    if (!name.empty() && name[0] == '_') {
        return true;
    }

    static const std::set<std::string> internal_params = {
        "configured",
        "data_loaded",
        "loaded_backend",
        "loaded_cols",
        "loaded_memory_bytes",
        "loaded_rows",
        "audit_errors",
        "audit_warnings",
        "audit_status",
        "file_category",
        "source_type"
    };
    return internal_params.count(name) > 0;
}

} // namespace

bool ShouldHideGenericParameter(
    const MLNode& node,
    const cyxwiz::ParameterDefinition& param) {
    const NodeType type = node.type;
    // A field that follows another (parameter_visibility.h).
    if (!cyxwiz::ParameterShownFor(type, param.name, node.parameters)) {
        return true;
    }

    if (IsInternalParameterName(param.name)) {
        return true;
    }

    if (IsDialogOwnedNode(type) &&
        (param.name == "dataset_name" ||
         param.name == "file_path" ||
         param.name == "folder_path" ||
         param.type == "file")) {
        return true;
    }

    if (type == NodeType::Normalize) {
        // One pair for every value, or a row per channel (TOFIX178 1.4);
        // per bin and per clip (TOFIX251 251.7) take no typed values, nor
        // does from the training rows (TOFIX253 Part B), measured at the run.
        const auto it = node.parameters.find("statistics");
        const bool same = it == node.parameters.end() || it->second.empty() || it->second == "same";
        const bool channels = !same && (it->second == "per_channel" || it->second == "imagenet");
        const bool training = !same && it->second == "training";
        if (param.name == "mean" || param.name == "std") return !same;
        if (param.name == "channel_mean" || param.name == "channel_std") return !channels;
        if (param.name == "per") return !training;
        if (param.name == "statistics_source") return true;  // shown under the channel rows
    }

    if (param.name == cyxwiz::frozen::kStatistics) {
        // What a frozen BatchNorm does with its statistics: only asked of a frozen node.
        const auto it = node.parameters.find(cyxwiz::frozen::kFrozen);
        return it == node.parameters.end() || it->second != "true";
    }

    if (type == NodeType::CyxTransformerDecoder && param.name == "step_signal") {
        // Step Signal only matters when the block repeats (TOFIX124 mockup).
        // A hand-set signal with Repeat 1 stays visible so it can be cleared.
        const auto repeat = node.parameters.find("repeat");
        const bool repeats = repeat != node.parameters.end() && std::atoi(repeat->second.c_str()) > 1;
        const auto signal = node.parameters.find("step_signal");
        const bool none = signal == node.parameters.end() || signal->second.empty() || signal->second == "none";
        return !repeats && none;
    }

    if (cyxwiz::IsAudioFeatureNode(type)) {
        // PCEN's numbers with PCEN, Top dB with dB, the share with the
        // rolloff (TOFIX251 251.21c mockup). An MFCC has only dB and the log.
        const auto text = [&node](const char* name) {
            const auto it = node.parameters.find(name);
            return it == node.parameters.end() ? std::string() : it->second;
        };
        if (param.name.rfind("pcen_", 0) == 0) return text("scale") != cyxwiz::kAudioPcenWord;
        if (param.name == "top_db") return !text("scale").empty() && text("scale") != "db";
        if (param.name == "rolloff_share") return text("spectral_rolloff") != "true";
    }

    if (type == NodeType::TD3 && param.name == "action_noise_std") {
        // The noise's std: only with Gaussian noise
        const auto it = node.parameters.find("action_noise");
        return it != node.parameters.end() && it->second == "none";
    }

    if (type == NodeType::SAC && param.name == "target_entropy") {
        // The typed target entropy: only when the mode asks for one (auto is shown as a fact)
        const auto it = node.parameters.find("target_entropy_mode");
        return it == node.parameters.end() || it->second != "typed";
    }

    if ((type == NodeType::PPO || type == NodeType::SAC || type == NodeType::TD3 || type == NodeType::DQN) &&
        param.name == cyxwiz::rl_keeping::kCompareStarts) {
        // The starts best and last are compared on: only when they are compared (as Compile reads it)
        const auto it = node.parameters.find(cyxwiz::rl_keeping::kCompare);
        return it != node.parameters.end() && !it->second.empty() && it->second != "true";
    }

    if (type == NodeType::SqueezeExcitation) {
        // Reduction or the typed width: the row the chosen mode reads.
        const auto it = node.parameters.find("width_mode");
        const bool exact = it != node.parameters.end() && it->second == "exact";
        if (param.name == "reduction") return exact;
        if (param.name == "squeeze_channels") return !exact;
    }

    // Only the rows the chosen mode reads (speaker_layers.h): a typed number of
    // classes, a typed threshold's pairs, and Stratified of a split that keeps
    // neither classes nor the rows of a column together.
    if (type == NodeType::CosineDense && param.name == cyxwiz::kCosineClassCountParameter) {
        const auto it = node.parameters.find(cyxwiz::kCosineClassesParameter);
        return it == node.parameters.end() || it->second != cyxwiz::kCosineClassesTyped;
    }
    // The Softmax form has no bias; without a form it is the Sigmoid (matching_pairs.h).
    if (type == NodeType::PairedEmbeddings && param.name == cyxwiz::kPairStartBiasParameter) {
        const auto it = node.parameters.find(cyxwiz::kPairFormParameter);
        return it != node.parameters.end() && it->second == cyxwiz::kPairFormWords.front();
    }
    if (type == NodeType::DataSplit && param.name == "stratified")
        return cyxwiz::SplitsWholeClasses(node.parameters) || !cyxwiz::DeclaredColumn(node, cyxwiz::kSplitGroupColumnParameter).empty();
    if (type == NodeType::PairMetrics && param.name == "threshold") return cyxwiz::ComparesEveryPair(node.parameters);

    if (type == NodeType::AdvancedAugment) {
        // Only the chosen method's fields (TOFIX178 1.6b).
        static const std::map<std::string, std::set<std::string>> fields = {
            {"num_ops", {"randaugment"}},
            {"magnitude", {"randaugment"}},
            {"policy", {"autoaugment"}},
            {"magnitude_bins", {"trivialaugment"}},
            {"severity", {"augmix"}},
            {"mixture_width", {"augmix"}},
            {"chain_depth", {"augmix"}},
            {"alpha", {"mixup", "cutmix", "augmix"}},
            {"cutout_size", {"cutout"}},
            {"scale_min", {"random_erasing"}},
            {"scale_max", {"random_erasing"}},
            {"ratio_min", {"random_erasing"}},
            {"ratio_max", {"random_erasing"}},
            {"value", {"cutout", "random_erasing"}},
        };
        const auto it = node.parameters.find("method");
        const std::string method = it == node.parameters.end() || it->second.empty() ? "cutout" : it->second;
        if (const auto field = fields.find(param.name); field != fields.end()) return field->second.count(method) == 0;
    }

    if (type == NodeType::ImageEdges) {
        // Only the rows the chosen method reads; Direction for a custom kernel
        // only when it is used as x and y.
        static const std::map<std::string, std::set<std::string>> fields = {
            {"custom_kernel", {"custom"}},
            {"custom_use", {"custom"}},
            {"direction", {"sobel", "scharr", "custom"}},
            {"threshold1", {"canny"}},
            {"threshold2", {"canny"}},
            {"kernel_size", {"sobel", "laplacian", "log"}},
            {"sigma", {"log", "dog"}},
            {"sigma2", {"dog"}},
        };
        const auto it = node.parameters.find("method");
        const std::string method = it == node.parameters.end() || it->second.empty() ? "canny" : it->second;
        if (param.name == "direction" && method == "custom") {
            const auto use = node.parameters.find("custom_use");
            return use != node.parameters.end() && use->second == "single";
        }
        if (const auto field = fields.find(param.name); field != fields.end()) return field->second.count(method) == 0;
    }

    if ((type == NodeType::LSTM ||
         type == NodeType::GRU ||
         type == NodeType::RNN) &&
        param.name == "input_size") {
        return true;
    }

    // A node that fits saves its values itself (TOFIX253): the state file is
    // for Transform Only, and hides while a State is linked (Properties).
    if (cyxwiz::IsFitCapableNode(type) && param.name == "state_path") {
        return !cyxwiz::IsTransformOnly(node.parameters);
    }

    return false;
}

std::vector<std::pair<std::string, std::string>> FileParameterFilters(
    const cyxwiz::ParameterDefinition& param) {
    std::string extensions;
    size_t start = 0;
    while (start <= param.validation.size()) {
        const size_t end = std::min(param.validation.find(';', start), param.validation.size());
        std::string pattern = param.validation.substr(start, end - start);
        while (!pattern.empty() && pattern.front() == ' ') pattern.erase(pattern.begin());
        while (!pattern.empty() && pattern.back() == ' ') pattern.pop_back();
        if (pattern.rfind("*.", 0) == 0 && pattern.size() > 2) {
            extensions += (extensions.empty() ? "" : ",") + pattern.substr(2);
        }
        start = end + 1;
    }
    std::vector<std::pair<std::string, std::string>> filters;
    if (!extensions.empty()) filters.emplace_back("Supported files", extensions);
    filters.emplace_back("All Files", "*");
    return filters;
}

bool ValidateParameter(
    const std::string& value,
    const cyxwiz::ParameterDefinition& param,
    std::string& error) {
    if (param.type == "fixed" && value != param.default_value) {
        error = "Unsupported value; expected " + param.default_value;
        return false;
    }

    if (value.empty()) {
        if (param.required) {
            error = "Required";
            return false;
        }
        return true;
    }

    if (param.type == "kernel") {
        cyxwiz::FilterKernel kernel;
        return cyxwiz::ReadKernel(value, kernel, error);
    }

    if (param.type == "channels") {
        std::vector<float> values;
        if (!cyxwiz::ParseChannelValues(value, values)) {
            error = "One number per channel, separated by commas";
            return false;
        }
        if (param.validation == ">0" &&
            std::any_of(values.begin(), values.end(), [](float v) { return !(v > 0.0f); })) {
            error = "Each value must be > 0";
            return false;
        }
        return true;
    }

    if (param.type == "int") {
        int v = 0;
        if (!TryParseIntStrict(value, v)) {
            error = "Invalid integer";
            return false;
        }

        NumericRange range = ParseNumericRange(param.validation);
        if (range.has_range) {
            if (v < static_cast<int>(range.min_value)) {
                error = "Value must be >= " + std::to_string(static_cast<int>(range.min_value));
                return false;
            }
            if (v > static_cast<int>(range.max_value)) {
                error = "Value must be <= " + std::to_string(static_cast<int>(range.max_value));
                return false;
            }
        }
    } else if (param.type == "float") {
        double v = 0.0;
        if (!TryParseDoubleStrict(value, v)) {
            error = "Invalid number";
            return false;
        }

        NumericRange range = ParseNumericRange(param.validation);
        if (range.has_range) {
            if (v < range.min_value) {
                error = "Value must be >= " + std::to_string(range.min_value);
                return false;
            }
            if (v > range.max_value) {
                error = "Value must be <= " + std::to_string(range.max_value);
                return false;
            }
        }
    } else if ((param.type == "enum" || param.type == "dropdown") && !param.enum_values.empty()) {
        bool found = false;
        for (const auto& ev : param.enum_values) {
            if (ev == value) {
                found = true;
                break;
            }
        }
        if (!found) {
            error = "Invalid option";
            return false;
        }
    }

    return true;
}

} // namespace gui::properties_rules
