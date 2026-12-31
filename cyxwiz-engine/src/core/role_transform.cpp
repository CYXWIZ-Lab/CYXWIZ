#include "role_transform.h"

#include "batch_uploads.h"
#include "class_label_range.h"
#include "classification_decision.h"
#include "dataset_partitions.h"
#include "graph_compiler.h"
#include "regression_target_transform.h"
#include "training_batcher_setup.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace cyxwiz {

namespace {

// The loss as messages name it.
std::string LossName(const TrainingConfiguration& config) {
    return config.loss_type == gui::NodeType::HuberLoss ? std::string("Huber") : config.GetLossName();
}

// `text` as a whole finite number, or false.
bool NumberOf(const std::string& text, double& value) {
    if (text.empty()) return false;
    char* end = nullptr;
    value = std::strtod(text.c_str(), &end);
    return end == text.c_str() + text.size() && std::isfinite(value);
}

}  // namespace

TargetForm RunTargetForm(const TrainingConfiguration& config) {
    if (UsesValueTargets(config)) return TargetForm::Float;
    // The Pair / Triplet Dataset Builder groups rows by their class id.
    if (config.metric_sampling != MetricSampling::None) return TargetForm::ClassIndex;
    if (UsesScalarBinaryTargets(config.loss_type)) return TargetForm::Float;
    // mixup / cutmix mix the targets of two items: probabilities, not classes.
    if (config.image_augmentation.mix != image::BatchMix::None) return TargetForm::OneHot;
    if (UsesClassIndexTargets(config.loss_type)) return TargetForm::ClassIndex;
    return TargetForm::OneHot;
}

std::vector<std::string> KeptOutColumns(const TrainingConfiguration& config) {
    std::vector<std::string> columns = config.excluded_feature_columns;
    const std::string& weight = config.loader.weight_column;
    if (!weight.empty() && std::find(columns.begin(), columns.end(), weight) == columns.end()) columns.push_back(weight);
    return columns;
}

void DropLoaderSettings(TrainingConfiguration& config) {
    config.excluded_feature_columns = KeptOutColumns(config);
    config.loader = {};
}

RoleTransform BuildRoleTransform(const TrainingConfiguration& config, std::shared_ptr<const LabelPolicy> labels) {
    RoleTransform transform;
    transform.labels = std::move(labels);
    transform.form = RunTargetForm(config);
    if (transform.form == TargetForm::OneHot) transform.classes = RunClassOutputs(config);
    transform.target_width = RegressionTargetWidth(config);
    if (UsesTimeToEventTargets(config)) {
        transform.target_width = 2;
        transform.event_column = config.target.event_column;
    }
    if (config.preprocessing.has_normalization) {
        transform.normalize = true;
        transform.statistics = config.preprocessing.norm_statistics;
        transform.norm_mean = config.preprocessing.norm_mean;
        transform.norm_std = config.preprocessing.norm_std;
        transform.channel_mean = config.preprocessing.norm_channel_mean;
        transform.channel_std = config.preprocessing.norm_channel_std;
        transform.per_column = config.preprocessing.norm_per_column;
        if (transform.per_column) transform.norm_columns = config.preprocessing.norm_channel_names;
    }
    transform.excluded_columns = KeptOutColumns(config);
    transform.token_padding = config.token_padding;
    return transform;
}

std::string RoleTransformChange(const RoleTransform& trained, const RoleTransform& now) {
    if (trained.form != now.form)
        return "the targets the loss reads changed (class indices, one-hot rows or values)";
    if (trained.classes != now.classes)
        return "the One-Hot node's class count is now " + std::to_string(now.classes) + "; the model trained with " +
               std::to_string(trained.classes);
    if (trained.target_width != now.target_width)
        return "the target's width is now " + std::to_string(now.target_width) + "; the model trained with " +
               std::to_string(trained.target_width);
    if (trained.event_column != now.event_column)
        return "the event column is now '" + now.event_column + "'; the model trained with '" + trained.event_column +
               "'";
    if (trained.normalize != now.normalize || trained.norm_mean != now.norm_mean || trained.norm_std != now.norm_std ||
        trained.channel_mean != now.channel_mean || trained.channel_std != now.channel_std ||
        trained.per_column != now.per_column)
        return "the Normalize node's settings changed";
    if (trained.normalize && trained.statistics != now.statistics)
        return "the Normalize node's statistics are now " + now.statistics + "; the model trained with " +
               trained.statistics;
    if (trained.excluded_columns != now.excluded_columns)
        return "the columns kept out of the features (the Data Input's roles, the Data Loader's Weight column) changed";
    const bool trained_pad = trained.token_padding.has_value(), now_pad = now.token_padding.has_value();
    if (trained_pad != now_pad || (trained_pad && trained.token_padding->pad_id != now.token_padding->pad_id))
        return "the Text Tokenizer's pad id changed";
    return {};
}

RoleTransform ItemRoleTransform(const TrainingConfiguration& config, std::shared_ptr<const LabelPolicy> labels,
                                const std::vector<std::string>& class_names, const std::string& data_kind) {
    RoleTransform transform = BuildRoleTransform(config, std::move(labels));
    // A binary loss reads each item's class number as its 0 / 1 target: two
    // classes, or the run would train a third class as the target 2.
    if (UsesScalarBinaryTargets(config.loss_type) && !UsesContinuousTargetMetrics(config) && !class_names.empty()) {
        const std::string refusal = BinaryLossClassCountRefusal("the " + data_kind + " dataset", class_names);
        if (!refusal.empty()) throw std::runtime_error(refusal);
    }
    if (transform.form != TargetForm::Float || !UsesContinuousTargetMetrics(config)) return transform;
    // One number per item: the labels give one value each.
    if (transform.target_width > 1)
        throw std::runtime_error(LossName(config) + " on " + data_kind + " data reads one number per " + data_kind +
                                 " item, but the model has " + std::to_string(transform.target_width) +
                                 " outputs: give the last layer one unit");
    std::string not_numbers;
    size_t not_number_count = 0;
    for (const auto& name : class_names) {
        double value = 0.0;
        if (NumberOf(name, value)) {
            transform.class_values.push_back(static_cast<float>(value));
        } else if (not_number_count++ < 3) {
            not_numbers += (not_numbers.empty() ? "'" : ", '") + name + "'";
        }
    }
    if (class_names.empty() || not_number_count > 0)
        throw std::runtime_error(
            LossName(config) + " reads a number per " + data_kind + " item, but the " + data_kind +
            " dataset's labels are " +
            (class_names.empty() ? std::string("missing")
                                 : "class names (" + not_numbers + (not_number_count > 3 ? ", ..." : "") +
                                       "), not numbers") +
            ": give the " + data_kind + " items a labels CSV with a number column, or train with a class loss "
            "such as Cross Entropy");
    return transform;
}

std::vector<std::string> RunClassNames(const LabelPolicy* labels, const std::vector<std::string>& class_names) {
    if (!labels || labels->item_classes.empty()) return class_names;
    std::vector<std::string> names(class_names.size());
    for (size_t c = 0; c < class_names.size(); ++c) {
        const auto run = static_cast<size_t>(labels->RunClassOf(static_cast<int>(c)));
        if (run < names.size()) names[run] = class_names[c];
    }
    return names;
}

Tensor ItemTargets(const RoleTransform& transform, const std::vector<int>& classes, const char* batcher) {
    const size_t n = classes.size();
    if (transform.form == TargetForm::ClassIndex && transform.labels && !transform.labels->item_classes.empty()) {
        // Whole classes apart: the set's class numbers become the run's.
        std::vector<int32_t> targets(n);
        for (size_t i = 0; i < n; ++i) targets[i] = transform.labels->RunClassOf(classes[i]);
        return HostBatchTensor(batcher, "labels", {n}, targets.data(), DataType::Int32);
    }
    if (transform.form == TargetForm::ClassIndex) {
        // HostBatchTensor copies the values into tensor-owned storage.
        if constexpr (std::is_same_v<int, int32_t>) {
            return HostBatchTensor(batcher, "labels", {n}, classes.data(), DataType::Int32);
        } else {
            std::vector<int32_t> targets(classes.begin(), classes.end());
            return HostBatchTensor(batcher, "labels", {n}, targets.data(), DataType::Int32);
        }
    }
    if (transform.form == TargetForm::OneHot) {
        const size_t width = transform.classes;
        std::vector<float> targets(n * width, 0.0f);
        for (size_t i = 0; i < n; ++i) {
            CheckClassLabelInWidth(batcher, classes[i], width);
            targets[i * width + static_cast<size_t>(classes[i])] = 1.0f;
        }
        return HostBatchTensor(batcher, "labels", {n, width}, targets.data());
    }
    std::vector<float> targets(n);
    for (size_t i = 0; i < n; ++i) {
        const int c = classes[i];
        if (transform.class_values.empty()) {
            targets[i] = static_cast<float>(c);
        } else if (c >= 0 && static_cast<size_t>(c) < transform.class_values.size()) {
            targets[i] = transform.class_values[static_cast<size_t>(c)];
        } else {
            throw std::runtime_error(std::string(batcher) + ": label " + std::to_string(c) +
                                     " has no number (the labels have " +
                                     std::to_string(transform.class_values.size()) + ")");
        }
    }
    return HostBatchTensor(batcher, "labels", {n, 1}, targets.data());
}

RoleTransform SuppliedRoleTransform(TrainingConfiguration& config, const RoleTransform& train,
                                    const DatasetSourceRef& role, const std::string& role_name) {
    RoleTransform transform = train;
    auto& target = config.regression_target_transform;
    if (!target.enabled || !UsesContinuousTargetMetrics(config)) return transform;
    std::string error;
    if (!ResolveRunTargetTransform(target, config.output_size, error))
        throw std::runtime_error("the target transform could not be read: " + error);
    transform.target_offsets = target.offsets;
    transform.target_scales = target.scales;
    spdlog::warn("TrainingExecutor: the {} dataset '{}' is not joined to the training rows, so the Training "
                 "branch's steps did not transform it: its targets get the Train target transform ({}{}{}) here; "
                 "its features are read as they are",
                 role_name, role.dataset_name, target.operator_name, target.node_name.empty() ? "" : " of ",
                 target.node_name);
    return transform;
}

}  // namespace cyxwiz
