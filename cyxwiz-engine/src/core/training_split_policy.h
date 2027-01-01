#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

// One training of a cross-validation (TOFIX272 272.1): the pipeline run marks
// the source rows by the fold plan (cross_validation_folds.h) instead of the
// split: 0 the fold's training rows, 1 its validation part, 2 the rows it
// holds out. The graph's own test rows (the split's partition 2) are left
// out of the table, so the steps learn from the fold's training rows alone
// and no reader of the marks changes.
struct TrainingSplitFold {
    int folds = 5;
    int repeat = 0;  // 0-based
    int fold = 0;    // 0-based
    uint32_t seed = 42;
    std::string stratify_column;   // the folds keep its classes' shares; empty: not stratified
    // The validation part keeps this column's shares (time to event: the
    // event, even when the folds are not stratified); empty: the folds'.
    std::string validation_stratify_column;
    double validation_share = 0.0;  // of the fold's training rows; 0: no validation part
    std::vector<int> given_folds;   // 1 .. folds per row used, instead of drawn folds
    std::vector<std::vector<int>> given_validation;  // each fold's validation part (positions in the rows used)
};

// How a training graph's Data Split divides the rows (TOFIX178 S0-g2): the
// pipeline run marks each source row's partition ("__partition__") before
// the first data step, so the steps that learn from the data (scalers,
// vectorizers, encoders) learn from the Train rows only, and training reads
// the same partition. The shared split rule (split_partitioning.h) with the
// compiler's values: the Split's shares, seed, stratified, its own Shuffle
// (not the Data Loader's, which orders the batches) and Label Column (else
// the Data Input's). Supplied
// Validation / Test inputs (Data Inputs on the Split's pins 1 and 2,
// TOFIX178 S0-g4) are run too: their rows join the training input's rows
// with partition 1 / 2, so the Training branch's steps (fitted on the Train
// rows) transform them as well; a supplied role's share is 0. None when the
// graph has no Data Split, is a time series (its own split marks rows),
// or has a simple ordered split without a fitted step on one source.
// Supplied roles also require a unique training input.
struct TrainingSplitPolicy {
    std::string label_column;
    float train = 0.8f;
    float val = 0.1f;
    float test = 0.1f;
    uint32_t seed = 42;
    bool stratified = false;
    bool shuffle = true;
    int training_input = -1;    // unique training source, or -1 for legacy / multiple inputs
    int validation_input = -1;  // the Data Input on the Split's Validation pin
    int test_input = -1;        // the Data Input on the Split's Test pin
    std::string validation_label_column;  // its label column, renamed to label_column
    std::string test_label_column;
    // The graph's loss reads a continuous target (MSE, L1, Smooth L1,
    // Huber): Stratified then groups the rows by the target's quantile bins
    // (split_partitioning.h QuantileBins, owner Q19), as training does.
    bool continuous_target = false;
    // Stratified by this column's classes instead of the label's: a
    // time-to-event graph (Cox Loss) keeps each part's share of events, by
    // its event column (owner D7, TOFIX272). Empty: the label.
    std::string stratify_column;
    // When the source table lacks stratify_column (a data step makes it: a
    // Rename Columns before a Cox Model), this column instead: the Data
    // Input's own event column (TOFIX272 272.3). Empty: none.
    std::string stratify_fallback_column;
    // The column above, or the label, is the one the graph's model step
    // learns, and neither the Data Split nor the Data Input names one: its
    // shares are kept when the source's rows can say them. A data step may
    // still make the column into what the model reads (text into a number),
    // so a column that cannot be read there leaves the split unstratified
    // instead of stopping the run (TOFIX274 274.2c).
    bool shares_by_model = false;
    // The parts are made of whole classes of label_column (the Data Split's
    // Parts are made of); `stratified` has no say then.
    bool whole_classes = false;
    // The rows of one value of this column of the source stay in one part (the
    // Data Split's Keep together, else the Data Input's Group column);
    // `stratified` has no say then. Empty: none.
    std::string group_column;
    // A cross-validation's fold: the rows are marked by it (see above).
    std::optional<TrainingSplitFold> fold;
    // Train on all rows after a cross-validation (TOFIX272 272.4): the rows
    // are marked by the split, then its validation rows (1) are marked 0 with
    // its training rows, so the steps that learn from the Train rows learn
    // from the whole pool the folds used; its test rows stay 2. A separate
    // Validation input has no place in it.
    bool all_rows = false;
    bool Supplies() const { return validation_input >= 0 || test_input >= 0; }
};

// As carried in the pipeline JSON ("training_split").
inline nlohmann::json TrainingSplitPolicyJson(const TrainingSplitPolicy& policy) {
    nlohmann::json j = {{"label_column", policy.label_column}, {"train", policy.train}, {"val", policy.val},
                        {"test", policy.test}, {"seed", policy.seed}, {"stratified", policy.stratified},
                        {"shuffle", policy.shuffle}};
    if (policy.continuous_target) j["continuous_target"] = true;
    if (policy.training_input >= 0) j["training_input"] = policy.training_input;
    if (policy.whole_classes) j["whole_classes"] = true;
    if (!policy.group_column.empty()) j["group_column"] = policy.group_column;
    if (!policy.stratify_column.empty()) j["stratify_column"] = policy.stratify_column;
    if (!policy.stratify_fallback_column.empty()) j["stratify_fallback_column"] = policy.stratify_fallback_column;
    if (policy.shares_by_model) j["shares_by_model"] = true;
    if (policy.Supplies()) {
        j["validation_input"] = policy.validation_input;
        j["test_input"] = policy.test_input;
        j["validation_label_column"] = policy.validation_label_column;
        j["test_label_column"] = policy.test_label_column;
    }
    if (policy.fold) {
        const auto& f = *policy.fold;
        j["fold"] = {{"folds", f.folds}, {"repeat", f.repeat}, {"fold", f.fold}, {"seed", f.seed},
                     {"stratify_column", f.stratify_column}, {"validation_share", f.validation_share}};
        if (!f.validation_stratify_column.empty()) j["fold"]["validation_stratify_column"] = f.validation_stratify_column;
        if (!f.given_folds.empty()) j["fold"]["given_folds"] = f.given_folds;
        if (!f.given_validation.empty()) j["fold"]["given_validation"] = f.given_validation;
    }
    if (policy.all_rows) j["all_rows"] = true;
    return j;
}

inline std::optional<TrainingSplitPolicy> TrainingSplitPolicyFromJson(const nlohmann::json& pipeline_json) {
    const auto it = pipeline_json.find("training_split");
    if (it == pipeline_json.end() || !it->is_object()) return std::nullopt;
    TrainingSplitPolicy policy;
    policy.label_column = it->value("label_column", std::string());
    policy.train = it->value("train", policy.train);
    policy.val = it->value("val", policy.val);
    policy.test = it->value("test", policy.test);
    policy.seed = it->value("seed", policy.seed);
    policy.stratified = it->value("stratified", policy.stratified);
    policy.shuffle = it->value("shuffle", policy.shuffle);
    policy.continuous_target = it->value("continuous_target", false);
    policy.stratify_column = it->value("stratify_column", std::string());
    policy.stratify_fallback_column = it->value("stratify_fallback_column", std::string());
    policy.shares_by_model = it->value("shares_by_model", false);
    policy.whole_classes = it->value("whole_classes", false);
    policy.group_column = it->value("group_column", std::string());
    policy.training_input = it->value("training_input", policy.training_input);
    policy.validation_input = it->value("validation_input", policy.validation_input);
    policy.test_input = it->value("test_input", policy.test_input);
    policy.validation_label_column = it->value("validation_label_column", std::string());
    policy.test_label_column = it->value("test_label_column", std::string());
    if (const auto f = it->find("fold"); f != it->end() && f->is_object()) {
        TrainingSplitFold fold;
        fold.folds = f->value("folds", fold.folds);
        fold.repeat = f->value("repeat", fold.repeat);
        fold.fold = f->value("fold", fold.fold);
        fold.seed = f->value("seed", fold.seed);
        fold.stratify_column = f->value("stratify_column", std::string());
        fold.validation_stratify_column = f->value("validation_stratify_column", std::string());
        fold.validation_share = f->value("validation_share", 0.0);
        if (const auto given = f->find("given_folds"); given != f->end() && given->is_array())
            fold.given_folds = given->get<std::vector<int>>();
        if (const auto given = f->find("given_validation"); given != f->end() && given->is_array())
            fold.given_validation = given->get<std::vector<std::vector<int>>>();
        policy.fold = std::move(fold);
    }
    policy.all_rows = it->value("all_rows", false);
    return policy;
}

}  // namespace cyxwiz
