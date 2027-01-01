#include "role_transform.h"

#include "batch_uploads.h"
#include "class_label_range.h"
#include "classification_decision.h"
#include "column_role_exclusions.h"
#include "dataset_partitions.h"
#include "graph_compiler.h"
#include "normalize_divisor.h"
#include "regression_target_transform.h"
#include "training_batcher_setup.h"

#include <spdlog/spdlog.h>

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace cyxwiz {

namespace {

// The loss as messages name it.
std::string LossName(const TrainingConfiguration& config) {
    return config.loss_type == gui::NodeType::HuberLoss ? std::string("Huber") : config.GetLossName();
}

// Parse at source precision, then check the actual training target range.
bool NumberOf(const std::string& text, float& value) {
    if (text.empty()) return false;
    char* end = nullptr;
    errno = 0;
    const double parsed = std::strtod(text.c_str(), &end);
    if (errno == ERANGE || end != text.c_str() + text.size() ||
        !(std::abs(parsed) <= (std::numeric_limits<float>::max)())) return false;
    value = static_cast<float>(parsed);
    return parsed == 0.0 || value != 0.f;
}

}  // namespace

TargetForm RunTargetForm(const TrainingConfiguration& config) {
    if (config.target.origin == TargetOrigin::Input) return TargetForm::None;
    if (UsesValueTargets(config)) return TargetForm::Float;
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
    transform.excluded_columns = config.excluded_feature_columns;
    transform.token_padding = config.token_padding;
    return transform;
}

std::string RoleTransformChange(const RoleTransform& trained, const RoleTransform& now) {
    if (trained.form != now.form)
        return "the targets the loss reads changed (class indices, one-hot rows, values, or the rows the model reads)";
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
    if (trained.normalize && trained.per_column) {
        if ((!trained.norm_columns.empty() && trained.norm_columns.size() != trained.channel_mean.size()) ||
            (!now.norm_columns.empty() && now.norm_columns.size() != now.channel_mean.size()))
            return "Normalize needs one name per feature column when names are supplied";
        if (const auto change = ColumnNamesChange(trained.norm_columns, now.norm_columns); !change.empty())
            return change;
    }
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
    transform.class_values.reserve(class_names.size());
    for (const auto& name : class_names) {
        float value = 0.0f;
        if (NumberOf(name, value)) {
            transform.class_values.push_back(value);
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
                                       "), which must be finite numbers within Float32 range") +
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
    if (transform.form == TargetForm::None) return {};
    const bool mapped = transform.labels && !transform.labels->item_classes.empty();
    if constexpr (std::is_same_v<int, int32_t>) {
        if (transform.form == TargetForm::ClassIndex && !mapped)
            return HostBatchTensor(batcher, "labels", {n}, classes.data(), DataType::Int32);
    }

    // Fill the tensor-owned host storage instead of a second dense buffer.
    // A split by whole classes renumbers the Train classes in both forms.
    Tensor targets;
    if (transform.form == TargetForm::ClassIndex) {
        targets = Tensor({n}, DataType::Int32);
        auto* output = targets.MutableData<int32_t>();
        for (size_t i = 0; i < n; ++i)
            output[i] = mapped ? transform.labels->RunClassOf(classes[i]) : classes[i];
    } else if (transform.form == TargetForm::OneHot) {
        const size_t width = transform.classes;
        OneHotElements(batcher, n, width);
        targets = Tensor({n, width}, DataType::Float32);
        auto* output = targets.MutableData<float>();  // the inactive cells are zero
        for (size_t i = 0; i < n; ++i) {
            const int c = mapped ? transform.labels->RunClassOf(classes[i]) : classes[i];
            CheckClassLabelInWidth(batcher, c, width);
            output[i * width + static_cast<size_t>(c)] = 1.0f;
        }
    } else {
        targets = Tensor({n, 1}, DataType::Float32);
        auto* output = targets.MutableData<float>();
        for (size_t i = 0; i < n; ++i) {
            const int c = classes[i];
            if (transform.class_values.empty()) {
                CheckClassLabelInWidth(batcher, c, 2);  // binary targets are 0 or 1
                output[i] = static_cast<float>(c);
            } else if (c >= 0 && static_cast<size_t>(c) < transform.class_values.size()) {
                output[i] = transform.class_values[static_cast<size_t>(c)];
            } else {
                throw std::runtime_error(std::string(batcher) + ": label " + std::to_string(c) +
                                         " has no number (the labels have " +
                                         std::to_string(transform.class_values.size()) + ")");
            }
        }
    }
    RecordBatchUpload(batcher, "labels", BatchUploadReason::Batch, targets.Shape(), targets.GetDataType());
    return targets;
}

RoleTransform SuppliedRoleTransform(TrainingConfiguration& config, const RoleTransform& train,
                                    const DatasetSourceRef& role, const std::string& role_name) {
    RoleTransform transform = train;
    // Its own label, when no loss reads one, is no input either.
    if (config.target.origin == TargetOrigin::Input && !role.label_column.empty())
        KeepOutColumn(role.label_column, transform.excluded_columns);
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
