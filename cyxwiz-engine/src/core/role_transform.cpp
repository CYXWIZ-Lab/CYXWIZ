#include "role_transform.h"

#include "batch_uploads.h"
#include "class_label_range.h"
#include "classification_decision.h"
#include "dataset_partitions.h"
#include "graph_compiler.h"
#include "regression_target_transform.h"
#include "training_batcher_setup.h"

#include <spdlog/spdlog.h>

#include <cmath>
#include <cstdlib>
#include <stdexcept>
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
    if (UsesContinuousTargetMetrics(config)) return TargetForm::Float;
    // The Pair / Triplet Dataset Builder groups rows by their class id.
    if (config.metric_sampling != MetricSampling::None) return TargetForm::ClassIndex;
    if (UsesScalarBinaryTargets(config.loss_type)) return TargetForm::Float;
    // mixup / cutmix mix the targets of two items: probabilities, not classes.
    if (config.image_augmentation.mix != image::BatchMix::None) return TargetForm::OneHot;
    if (UsesClassIndexTargets(config.loss_type)) return TargetForm::ClassIndex;
    return TargetForm::OneHot;
}

RoleTransform BuildRoleTransform(const TrainingConfiguration& config, std::shared_ptr<const LabelPolicy> labels) {
    RoleTransform transform;
    transform.labels = std::move(labels);
    transform.form = RunTargetForm(config);
    if (transform.form == TargetForm::OneHot) transform.classes = RunClassOutputs(config);
    transform.target_width = RegressionTargetWidth(config);
    if (config.preprocessing.has_normalization) {
        transform.normalize = true;
        transform.norm_mean = config.preprocessing.norm_mean;
        transform.norm_std = config.preprocessing.norm_std;
        transform.channel_mean = config.preprocessing.norm_channel_mean;
        transform.channel_std = config.preprocessing.norm_channel_std;
    }
    transform.excluded_columns = config.excluded_feature_columns;
    transform.token_padding = config.token_padding;
    return transform;
}

RoleTransform ItemRoleTransform(const TrainingConfiguration& config, std::shared_ptr<const LabelPolicy> labels,
                                const std::vector<std::string>& class_names, const std::string& data_kind) {
    RoleTransform transform = BuildRoleTransform(config, std::move(labels));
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

Tensor ItemTargets(const RoleTransform& transform, const std::vector<int>& classes, const char* batcher) {
    const size_t n = classes.size();
    if (transform.form == TargetForm::ClassIndex) {
        std::vector<int32_t> targets(classes.begin(), classes.end());
        return HostBatchTensor(batcher, "labels", {n}, targets.data(), DataType::Int32);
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
