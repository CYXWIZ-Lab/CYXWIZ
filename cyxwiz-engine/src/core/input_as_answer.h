#pragma once

// A model that learns to give its own input back (TOFIX222): one pin of the
// Data Loader goes to the model and to a loss's Targets. Nothing is read twice:
// the answer is the batch's own rows as the model sees them, after the steps on
// the pin and its Normalize, and a run whose every loss reads them has no label
// (TargetOrigin::Input).
//
// A batch with named parts holds the pin once, for both (pins_compile.h). In a
// batch of Data and Labels the loss names kDataPart.

#include "graph_compiler.h"
#include "pins_compile.h"

#include <cyxwiz/tensor.h>

#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

class IBatcher;  // dataset_batcher.h

inline constexpr const char* kDataPart = "Data";

// Whether the targets of `loss` are rows the model reads too.
bool LearnsItsInput(const TrainingConfiguration& config, const CompiledLoss& loss);
// The same of the run's first loss, whose sums are the run's.
bool LearnsItsInput(const TrainingConfiguration& config);

// Whether a loss may compare the model with the rows of `part` it was given: a
// pin of a table with numbers, pictures or number lists (these when they are all
// of one length, which CompilePins sees), and not the label's.
bool MayAnswerItself(const TrainingConfiguration& config, const std::string& part);

// Whether the answer of `loss` is a row of numbers or a picture of the batch,
// the model's own or another one's: each row then has an error of its own.
bool AnswersWithRows(const TrainingConfiguration& config, const CompiledLoss& loss);

// Whether the run's Normalize scales what the loss learns.
bool NormalizeScales(const TrainingConfiguration& config, const CompiledLoss& loss);

// How the rows a loss compares lie beside the model's: as they are, as one row
// of numbers where the model gives them so, or as the pictures [H, W, C, N] the
// model runs on. None: the loss reads its targets as any other does.
enum class AnswerShape { None, AsTheyAre, Flat, Pictures };
AnswerShape AnswerShapeOf(const TrainingConfiguration& config, size_t loss);

// What the model gives `loss`, in the units of its targets: a BCE with Logits
// compares the Sigmoid of it (`storage` holds that), every other loss as it is.
const Tensor& InTargetUnits(gui::NodeType loss, const Tensor& predictions, Tensor& storage);

// The losses of a batch of Data and Labels whose Targets take the Data, and the
// pin it leaves by.
struct DataAsAnswer {
    int pin = -1;
    PinReach reach;
    std::vector<int> losses;
    explicit operator bool() const { return !losses.empty(); }
    bool Has(int loss) const;
};
// `saved`: the Data Loader's pins, empty when it saves none.
DataAsAnswer FindDataAsAnswer(const gui::MLNode& loader, const SavedPins& saved, const std::vector<gui::MLNode>& nodes,
                              const std::vector<gui::NodeLink>& links, const GraphKinds& kinds);
// Every loss of the graph takes the Data: the run needs no label. The chosen one
// stays out of the rows, as it always does.
void NeedNoLabel(const gui::MLNode& loader, const std::string& label, TrainingConfiguration& config);
// Binds the losses to the Data, and refuses by name what cannot be its own
// answer: rows with steps of their own, a loss that learns classes, a step the
// model sees and the loss does not.
void BindDataAsAnswer(const DataAsAnswer& data, const gui::MLNode& loader, const gui::MLNode& data_input,
                      const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                      TrainingConfiguration& config);
// Why `loss` cannot compare the model with rows of numbers; empty when it can.
std::string ValuesLossRefusal(const gui::MLNode& loss, const CompiledLoss& compiled);

// Once the layers have their shapes, for every loss on rows the model reads, on
// the pictures of a pin, and every BCE on a row of several numbers: the
// prediction has the row's size, which becomes the loss's width, and the values
// are compared as numbers.
void CompileAnswers(const std::vector<gui::MLNode>& nodes, TrainingConfiguration& config);
// A BCE compares shares: refuses a column of `sample`, the table's, that holds
// other values.
void CheckAnswersAreShares(const TableColumnSample& sample, TrainingConfiguration& config);
// The same of every row that `rows` reads from, before the run's first batch: the
// rows the sample left out, and the columns a step made. Empty: every value is a
// share. Throws when a column cannot be read.
std::string AnswerOutsideShares(const IBatcher& rows, const TrainingConfiguration& config);
// Two pins of Numbers that name the same columns hold one row twice: one for the
// model and one for its answer is the same wish as one pin for both.
bool SameNumbers(const std::vector<DataPin>& pins, const std::string& a, const std::string& b);
// Warns where the model can hand its input on as it is: no layer between the
// pin and the prediction is narrower than a row, and nothing disturbs it there.
// `pin`: the Data's (DataAsAnswer); a named part knows its own, and the others
// that hold the same numbers.
void WarnWhereInputPasses(int pin, TrainingConfiguration& config);
// The values of a row the layers let through from `pin` to the prediction of
// loss `loss`, at most `most`; nullopt where a layer's size is not known.
std::optional<size_t> ValuesThrough(const TrainingConfiguration& config, int pin, size_t loss, size_t most);

}  // namespace cyxwiz
