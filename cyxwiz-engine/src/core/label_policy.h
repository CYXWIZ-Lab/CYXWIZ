#pragma once

// One label policy per run (TOFIX242 2.4, TAB-04): how a table's or a sparse
// set's label cells become classes, decided once from the Train rows by one
// pass over them, and used by every role's batcher in the fill.
//
// - A class label is a whole number or a text. A fraction (1.9) is no class:
//   refused (it was once truncated to class 1 on tables). Empty cells, NaN
//   and empty texts are missing labels, which the missing-values refusal
//   names with its counts; the pass leaves them to it.
// - Whole numbers already 0..K-1 keep their values. Any other set of whole
//   numbers (1..3, -1 / +1, ids) is numbered in number order from the Train
//   rows, as image CSV labels are, and the numbers are kept as class names
//   (owner Q13). More different values than the model's K class outputs is
//   refused, before anything is counted per class (L11).
// - A binary loss (BCE, BCE with Logits; TOFIX242 2.7d) takes number
//   targets 0..1 as they are (0 / 1 and probabilities, as PyTorch's BCE
//   takes them); exactly two whole values otherwise (1 / 2, -1 / +1) are its
//   two classes, numbered in number order (Q13 for two classes); anything
//   else (a third value, a value outside 0..1 that is not one of two whole
//   values) is refused naming the column and the values (PyTorch's BCELoss
//   refuses a target outside [0, 1]).
// - Texts are numbered in sorted order; texts that are all whole numbers sort
//   as numbers ("1", "2", "10"), as image and audio class names do (L12).
// - The classes come from the Train rows. A Validation or Test value the
//   Train rows do not have is refused at run start, naming the role, the
//   value and its rows (owner Q14). With numbers kept as they are (0..K-1),
//   every class number below K is a class of the model.
// - Whole classes apart (the Data Split's Parts are made of): no class is in
//   two parts, so Validation and Test hold other classes than Train. The
//   Train classes are always numbered 0..K-1 in the order above (never kept as
//   they are), and the other parts' classes from K on in the same order: ids
//   that tell the rows' classes apart, and no class of the model.
//
// PyTorch is the behaviour reference: nn.CrossEntropyLoss takes integer
// class targets only ("expected scalar type Long but found Float") and
// refuses a class outside its outputs ("Target 3 is out of bounds").
//
// Built only for a run whose objective reads a class label from a dataset
// column (training_batcher_setup.h RunLabelMode): runs without labels, graph-
// made targets, continuous targets and RL never get one.

#include <arrow/result.h>
#include <arrow/type_fwd.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cyxwiz {

enum class LabelMode {
    None,          // no class label read from a dataset column
    ClassIndex,    // a class per row: Cross Entropy and the other class losses, pair / triplet class ids
    Binary,        // a binary loss's 0 / 1 target (BCE): a text label's two classes
    SequenceTags,  // a tag per token (token tagging, NER): padded tags hold ignore_index
    CausalLM,      // the next token per position, made from the text: positions without one hold ignore_index
};

struct LabelPolicy {
    LabelMode mode = LabelMode::None;
    std::string column;
    // The model's class outputs; 0 when not known (pair / triplet class ids
    // only group rows). Token tagging: the tags; a causal LM: the tokens.
    size_t num_classes = 0;
    // Token tagging and causal LM (SequenceLabelPolicy, training_batcher_setup.h):
    // the one target id that is no target. The batcher fills the padded tags
    // (and the positions without a next token) with it, the loss skips it and
    // the metrics leave it out. It is the loss's ignore_index when the loss
    // sets one (RunIgnoreIndex, model_builder.h). The class modes do not use
    // it: a row's class is never padding.
    int ignore_index = -100;
    // Class index -> name (texts, or numbers that were renumbered); empty:
    // the numbers are the classes.
    std::vector<std::string> classes;
    // The Train rows of each class; empty when the class count is not known.
    std::vector<uint64_t> train_counts;
    // Train rows without a label (an empty cell, NaN, an empty text), which
    // the missing-values refusal names.
    uint64_t train_missing = 0;
    // Value -> class, when the classes are named.
    std::map<double, int32_t> number_classes;
    std::unordered_map<std::string, int32_t> text_classes;
    // The loss's class weights worked out from train_counts, one per class
    // output (Cross Entropy class_weight=balanced, training_batcher_setup.h
    // RunLabelPolicy); empty when the loss asks for none. Manual weights stay
    // the loss's own setting. The run's loss, the Local Debug step and the
    // Smoke Run read them here (TOFIX242 2.4c, TRN-02, L9).
    std::vector<float> class_weights;
    // Classes the Validation or Test rows hold and the Train rows do not,
    // accepted because the class numbers are kept as they are (owner Q-b1):
    // one warning per part, logged once with the policy.
    std::vector<std::string> warnings;
    // Whole classes apart: the names of the classes only Validation or Test
    // hold, numbered on from `classes` (K, K + 1, ...). Empty for every other
    // run.
    std::vector<std::string> other_classes;
    // Whole classes apart on an image or audio set: the run's class of each of
    // the set's own class numbers (its folders in order). Empty: they are the
    // run's.
    std::vector<int32_t> item_classes;

    // The run's class of an image or audio set's class number.
    int32_t RunClassOf(int item_class) const {
        return item_class >= 0 && static_cast<size_t>(item_class) < item_classes.size()
                   ? item_classes[static_cast<size_t>(item_class)]
                   : item_class;
    }
    // The class names by class number: `classes`, then the other parts' own.
    std::vector<std::string> AllClassNames() const {
        std::vector<std::string> names = classes;
        names.insert(names.end(), other_classes.begin(), other_classes.end());
        return names;
    }

    // The class of a label cell. Throws, naming the column, the value and
    // (when given) the role and row, for a value that is no class of the run.
    int32_t ClassOf(double value, std::string_view role = {}, int64_t row = -1) const;
    int32_t ClassOf(std::string_view text, std::string_view role = {}, int64_t row = -1) const;
};

// A label column as the policy reads its cells (TOFIX242 2.7f): the panels'
// class count (Properties' hint) is the run's, not a second reading.
struct LabelClassSummary {
    size_t distinct = 0;                   // different labels (texts or whole numbers)
    bool fraction = false;                 // a fraction seen: a measurement, not classes
    double first_fraction = 0.0;
    bool more = false;                     // more than the cap of different labels
    std::vector<std::string> class_names;  // in the policy's order (texts sorted, numbers in number order)
};
// Every cell of `column` (one part), keeping at most `cap` different labels.
// Throws for a column type that holds no labels (as the run does).
LabelClassSummary SummarizeLabelClasses(const arrow::ChunkedArray& column, size_t cap = 65536);

// The one pass over the label cells. Each cell belongs to a part: 0 Train,
// 1 Validation, 2 Test; any other part is skipped.
class LabelPass {
public:
    // `outputs`: the model's class outputs (0: not known). `whole_classes`: no
    // class is in two parts (see above): the Validation and Test classes are
    // numbered on from the Train ones instead of refused.
    LabelPass(LabelMode mode, std::string column, size_t outputs, bool whole_classes = false);

    // `parts`: one per cell of the column, or nullptr for all Train.
    void Add(const arrow::ChunkedArray& column, const int8_t* parts = nullptr);
    // Every cell of `chunk` in `part`.
    void Add(const arrow::Array& chunk, int8_t part);
    void Add(const arrow::Array& chunk, const int8_t* parts);

    // The policy from the Train cells, with the Validation and Test cells
    // checked against it (its warnings). Throws std::runtime_error with the
    // reason.
    std::shared_ptr<LabelPolicy> Finish() const;
    // The Validation and Test cells checked against `policy` (a supplied
    // table read against the Train rows' classes). Throws with the reason for
    // a value that is no class of the run; returns a warning per part for a
    // class number below K that the Train rows do not have (kept: the class
    // numbers are the model's outputs, owner Q-b1).
    std::vector<std::string> CheckAgainst(const LabelPolicy& policy) const;
    // The Train cells' labels (SummarizeLabelClasses).
    LabelClassSummary Summary() const;

private:
    struct Part {
        std::map<double, uint64_t> numbers;  // whole values -> rows
        std::map<std::string, uint64_t, std::less<>> texts;
        uint64_t fractions = 0;
        double first_fraction = 0.0;
        // Every number cell's range, fractions too (a binary loss keeps 0..1).
        double low = std::numeric_limits<double>::infinity();
        double high = -std::numeric_limits<double>::infinity();
        uint64_t missing = 0;
        bool more = false;  // more different values than kept
    };
    void AddCell(int8_t part, const arrow::Array& chunk, int64_t i);
    // Whole classes apart: the Validation and Test classes, from K on.
    void NumberOtherClasses(LabelPolicy& policy) const;

    LabelMode mode_;
    std::string column_;
    size_t outputs_;
    bool whole_classes_;
    size_t keep_;  // different values kept per part
    Part parts_[3];
};

// The class of each of `rows` of `column` through `policy`, into out[i]. A
// missing cell (empty, NaN, empty text) gets -1 and is counted in the return
// value; a row outside the column is left as it is. Throws for a value that
// is no class (ClassOf).
int64_t ClassesOfRows(const LabelPolicy& policy, const arrow::ChunkedArray& column, const int64_t* rows, size_t count,
                      int32_t* out, std::string_view role = {});

// `table` with the policy's label column as int32 classes (missing cells
// null): rows numbered once for several runs that share one numbering
// (cross validation's folds).
arrow::Result<std::shared_ptr<arrow::Table>> WithClassColumn(const std::shared_ptr<arrow::Table>& table,
                                                             const LabelPolicy& policy);

}  // namespace cyxwiz
