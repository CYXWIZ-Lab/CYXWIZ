#pragma once

// The run's role transform (TOFIX242 2.4d, TRN-04): what every role's batcher
// does to its rows' targets and features, decided once per run by one rule
// (BuildRoleTransform) and put on each batcher by its one SetRoleTransform:
// a table in memory or on disk and its supplied roles, a sparse set, images,
// audio, the Smoke Run's table. It replaces the batchers' six setters and the
// per-kind copies of the rule.
//
// The target form follows the loss, whatever data the rows come from:
// - Float [B, W]: a continuous loss (MSE, L1, Smooth L1, Huber, an extension
//   with continuous targets) reads the target's value(s); a binary loss
//   (BCE, BCEWithLogits) its 0 / 1. Images and audio: the class's number from
//   the labels (owner Q18); class names that are no numbers are refused.
// - ClassIndex int32 [B]: every class-index loss (Cross Entropy, NLL, Focal)
//   and pair / triplet class ids, whatever the graph holds (owner Q15): the
//   One-Hot node only states the class count, and a weighted Cross Entropy
//   divides by the weight sum (PyTorch's class-index mean).
// - OneHot float [B, K]: probability targets: a batch mix (mixup, cutmix)
//   mixes them; other class losses (Dice, Tversky, Jaccard, extension
//   categorical losses) read a row per class.

#include "label_policy.h"
#include "token_lengths.h"

#include <cyxwiz/tensor.h>

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

struct TrainingConfiguration;
struct DatasetSourceRef;

enum class TargetForm {
    ClassIndex,  // int32 [B]: the class of each row
    OneHot,      // float [B, K]: a 1 at each row's class
    Float,       // float [B, W]: the target's value(s)
};

struct RoleTransform {
    // The run's label policy (null when it reads no class label from the
    // data): every label cell becomes its class through it.
    std::shared_ptr<const LabelPolicy> labels;
    TargetForm form = TargetForm::ClassIndex;
    // OneHot: the row width (the One-Hot node's count, else the outputs).
    size_t classes = 0;
    // Float on a table: the continuous target's columns, the label and
    // <label>_1 ... <label>_{W-1}; 0 for a binary target (the label alone).
    // A time-to-event target: 2, the label (the time) and `event_column`.
    size_t target_width = 0;
    // A time-to-event target (TOFIX269 269.1): the event column, read as the
    // target's second column; empty for every other target.
    std::string event_column;
    // Float on images or audio: the number of each class (its name); empty:
    // the class number (a binary loss's 0 / 1).
    std::vector<float> class_values;
    // A fitted target transform on the targets, (value - offset) / scale per
    // target column (a supplied role the steps did not transform, owner Q20);
    // empty: none.
    std::vector<double> target_offsets;
    std::vector<double> target_scales;
    // The Normalize node: (x - mean) / std, or one pair per image channel.
    // Audio features also "per_bin" (the run's fitted statistics, a
    // FittedStep) and "per_clip" (each clip's own real frames). `per_column`:
    // From the training rows, Per: Each column (TOFIX270 gap 20), the pairs
    // in channel_mean / channel_std one per feature column of a table; only
    // then does a table batcher read them, so typed channel values never
    // reach a table.
    bool normalize = false;
    std::string statistics = "same";
    float norm_mean = 0.0f;
    float norm_std = 1.0f;
    std::vector<float> channel_mean;
    std::vector<float> channel_std;
    bool per_column = false;
    // Each column: the feature columns the pairs were measured on, in order
    // (empty when not known); a table batcher refuses other names.
    std::vector<std::string> norm_columns;
    // Columns kept out of the features (KeptOutColumns).
    std::vector<std::string> excluded_columns;
    // The Text Tokenizer's pad id when the features are its token columns:
    // the batcher counts each row's real tokens (Batch::lengths, TOFIX242
    // 2.5d). Unset: no lengths.
    std::optional<TokenPadding> token_padding;

    // A target value with the target transform applied (target column
    // `column`).
    float Target(double value, size_t column) const {
        if (column >= target_scales.size()) return static_cast<float>(value);
        return static_cast<float>((value - target_offsets[column]) / target_scales[column]);
    }
};

// The target form of a run's loss (above).
TargetForm RunTargetForm(const TrainingConfiguration& config);

// The columns that are no input of the model: those the Data Input's roles keep
// out (ID, Group, Weight, Ignore ...), and the Data Loader's Weight column.
std::vector<std::string> KeptOutColumns(const TrainingConfiguration& config);

// Takes the Data Loader's settings off a run that reads its rows as they are (a
// table tested whole, a check); its Weight column stays out of the inputs.
void DropLoaderSettings(TrainingConfiguration& config);

// The run's role transform: the target form of its loss, the Normalize node,
// the excluded columns, and `labels` (the run's label policy, null when it
// reads no class label).
RoleTransform BuildRoleTransform(const TrainingConfiguration& config, std::shared_ptr<const LabelPolicy> labels);

// The role transform of an image or audio set whose classes are
// `class_names` (in class order): a continuous loss reads each class's name
// as its number (an image CSV's ages 7 / 21 / 35, owner Q18). Throws
// std::runtime_error, naming the loss and `data_kind`, when a name is no
// number (class folders) or the model has more than one output to fill; and
// when a binary loss (BCE) reads other than two classes
// (BinaryLossClassCountRefusal, the compile's message).
RoleTransform ItemRoleTransform(const TrainingConfiguration& config, std::shared_ptr<const LabelPolicy> labels,
                                const std::vector<std::string>& class_names, const std::string& data_kind);

// An image or audio set's class names (by its own class number) in the order of
// the run's class numbers: whole classes apart, the Train classes first
// (LabelPolicy::item_classes); otherwise as they are.
std::vector<std::string> RunClassNames(const LabelPolicy* labels, const std::vector<std::string>& class_names);

// The targets of image or audio items whose classes are `classes`, in the
// transform's form: int32 [N] class indices, one-hot rows [N, K] (a class
// outside the K outputs refused), or float [N, 1] (each class's number, or
// the class number for a binary loss). `batcher` names the batcher in the
// copy budget and in messages.
Tensor ItemTargets(const RoleTransform& transform, const std::vector<int>& classes, const char* batcher);

// What differs between the role transform a model trained with and the one
// a graph gives now (the target form, the One-Hot count, the target width,
// Normalize, the columns kept out of the features, the token pad id); empty
// when nothing does. Run Test on a loaded checkpoint refuses a graph that
// would read its rows otherwise than the model trained on.
std::string RoleTransformChange(const RoleTransform& trained, const RoleTransform& now);

// The role transform of a supplied Validation or Test dataset that is not
// joined to the training rows (`role_name`: "Validation" or "Test"): Train's
// (`train`), and for a continuous target with a fitted target transform that
// transform on its targets, since the Training branch's steps did not run on
// its rows (owner Q20, until they do), with a warning naming the role. The
// configuration's target transform is resolved here, once (the executor then
// reads it as resolved). Throws std::runtime_error with the reason.
RoleTransform SuppliedRoleTransform(TrainingConfiguration& config, const RoleTransform& train,
                                    const DatasetSourceRef& role, const std::string& role_name);

}  // namespace cyxwiz
