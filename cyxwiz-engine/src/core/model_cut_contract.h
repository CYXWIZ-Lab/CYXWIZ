#pragma once

// The model cut contract: a compiled model's parts and what passes between
// them, for two later users: working out a part's values again instead of
// keeping them (recomputation), and running the parts on several machines. Also
// whether a step's batch may be cut into pieces for such parts (PiecesOfBatch).
//
// A description only. It is worked out from the TrainingConfiguration, builds
// no model, touches no device and changes nothing about training. The memory
// estimate reads it (model_memory_estimate.h). test_model_cut_contract.cpp
// compares the state tables with the models the builder makes, so a layer
// whose parameters change fails there.
//
// What the configuration does not say is left empty (std::nullopt, JSON null)
// and named in `unknown`, never guessed. Not in it: which Dense layers run
// fused (the device's provider decides, dense_chain_plan.h), sparse input (the
// batch decides), memory figures, the seeds (the run draws them), and a chosen
// plan or its machines.
//
// It is as good as the configuration: a graph compiled before its data is
// loaded has the sizes the compiler stands in for them.

#include "graph_model.h"

#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

struct TrainingConfiguration;

// A reader refuses another major version. A minor version adds optional fields
// only; a field a reader must know is listed in the JSON's "required".
inline constexpr int kModelCutContractMajor = 1;
inline constexpr int kModelCutContractMinor = 0;

struct CutState {
    std::string name;  // as SequentialModel::GetState names it ("layer<module>.<parameter>"); the
                       // module's position, so not stable across edits: CutUnit::id is
    ModelStateRole role = ModelStateRole::Trainable;
    DataType dtype = DataType::Float32;
    std::optional<std::vector<size_t>> shape;

    bool operator==(const CutState&) const = default;
};

// The smallest piece that may not be cut: one compiled layer with every module
// the builder makes for it (a decoder block that loops is one unit), or one
// graph operation (a merge, a Split).
struct CutUnit {
    std::string id;          // "node<graph node id>"; "position<i>" when the layer has no node
    bool stable_id = false;  // the id survives edits elsewhere in the graph
    std::string name;
    gui::NodeType type = gui::NodeType::Unknown;
    std::string extension_type_id;  // a plugin or Python layer
    std::string extension_version;

    bool reads_lengths = false;       // each row's real steps
    bool makes_lengths = false;       // gives the lengths later units read (a Length Regulator)
    std::optional<bool> draws_random;        // in a training forward pass; empty: an extension's own code
    std::optional<bool> updates_statistics;  // in a training forward pass (BatchNorm's running values)
    bool rescales_weights = false;    // the forward pass writes its own weights (an Embedding's max norm)

    bool state_known = true;  // false: `state` is empty because only the built layer knows it
    std::vector<CutState> state;
    // The unit whose weight this one reads as its own (a tied output
    // projection: the Embedding).
    std::optional<size_t> tied_to;

    bool operator==(const CutUnit&) const = default;
};

enum class CutValueKind {
    Input,       // the batch's features, read by a later unit too
    Activation,
    Mask,        // 0 / 1 values, no gradient
    Target,      // what a loss compares with
    Lengths      // int32, one per row
};

struct CutValue {
    CutValueKind kind = CutValueKind::Activation;
    std::optional<size_t> from_unit;  // empty: the batch
    size_t output = 0;                // the unit's output pin, by position
    // The batch part it is or, for lengths, whose steps it counts: a named
    // part, "input" (the batch's one input) or "labels".
    std::string part;
    std::optional<DataType> dtype;
    // One sample, as compiled: a padded sequence's steps follow the batch, and
    // the runtime's own layout (images: samples last) is not described.
    std::optional<std::vector<size_t>> sample_shape;
    // Something before the cut trains through it.
    bool gradient_returns = false;
    std::vector<size_t> read_by;  // the units after the cut; a loss reads in its own unit

    bool operator==(const CutValue&) const = default;
};

// Between units before_unit - 1 and before_unit, in execution order.
struct CutPoint {
    size_t before_unit = 0;
    std::vector<CutValue> crossing;

    bool operator==(const CutPoint&) const = default;
};

struct CutLoss {
    std::string label;
    std::string type;  // TrainingConfiguration::LossNameOf
    float weight = 1.0f;
    size_t unit = 0;             // where it can be worked out: its prediction and a made target are there
    size_t prediction_unit = 0;
    std::string target_part;             // "labels", a named part, or empty with target_unit
    std::optional<size_t> target_unit;   // a target made inside the model
    bool reads_target_lengths = false;
    // The rows are compared with each other (pairs, triplets, risk sets), so a
    // batch in pieces gives another loss. Empty: an extension's own code.
    std::optional<bool> needs_whole_batch;
    // Several forward passes a step, and a second, frozen model (Preference Loss).
    bool needs_reference_model = false;

    bool operator==(const CutLoss&) const = default;
};

struct CutStep {
    std::string optimizer;
    float grad_clip_norm = 0.0f;  // over every unit's gradients at once; 0: off
    int grad_accum_steps = 1;
    std::string lr_schedule;      // the optimizer node's
    bool scheduler_node = false;
    float weight_decay = 0.0f;
    std::string weight_decay_exclude;
    float regularization_l1 = 0.0f;
    float regularization_l2 = 0.0f;

    bool operator==(const CutStep&) const = default;
};

struct ModelCutContract {
    int major = kModelCutContractMajor;
    int minor = kModelCutContractMinor;
    // SHA-256 of the layers (types and every setting), how they are linked and
    // the losses. Not the names, the seeds or the step's settings.
    std::string model_fingerprint;
    std::string graph_fingerprint;  // the whole graph's, data included; empty when it is not known
    std::string engine_version;

    std::vector<CutUnit> units;  // execution order
    std::vector<CutPoint> cuts;  // units.size() - 1
    std::vector<CutLoss> losses;
    CutStep step;
    std::vector<std::string> unknown;  // plain sentences

    bool operator==(const ModelCutContract&) const = default;
};

// False with the reason: a reinforcement learning graph, a configuration with
// compile errors, or one whose parts cannot be told apart.
bool DescribeModelCuts(const TrainingConfiguration& config, ModelCutContract& contract, std::string& error);

// The units a layer stack has before compiled layer `layer`, so a cut there is
// the one before that unit (an Output node's layer has no unit).
size_t UnitsBeforeLayer(const TrainingConfiguration& config, size_t layer);

enum class CutVerdict {
    Yes,
    WithCare,  // when the facts in `reasons` are handled
    No
};

struct CutAnswer {
    CutVerdict verdict = CutVerdict::Yes;
    std::vector<std::string> reasons;  // plain words; empty with Yes
};

// May the unit's values be dropped after the forward pass and worked out again
// in the backward pass?
CutAnswer MayRecomputeUnit(const ModelCutContract& contract, size_t unit);

// May the model be cut before this unit, each side on its own machine?
CutAnswer MayCutBetweenMachines(const ModelCutContract& contract, size_t before_unit);

// A step's batch cut into pieces by rows, so that the parts of a model on several
// machines work at the same time: each piece goes through the parts by itself,
// its gradients are added to the step's, and the optimizer steps once.
struct BatchPieces {
    size_t pieces = 1;             // what a batch is cut by; its rows may not fill them all (RowsPerPiece)
    std::string one_piece_reason;  // plain words, when more were asked for and it is 1
};

// What the run's batches are cut by when `asked` pieces are asked for: that
// number, or 1 with the reason.
// cut_layers: the first compiled layer of each part after the first; empty for
// the whole model in one part. Every part asks with all the cuts of the job, so
// all get the same answer. 1 when the result would depend on the pieces
// (running statistics, a loss that compares the batch's rows, code that does not
// say), and when a part before the last cannot run a piece forward a second time
// (MayRecomputeUnit): it keeps one piece's values, and a piece's backward may
// come after another piece's forward.
BatchPieces PiecesOfBatch(const TrainingConfiguration& config, const std::vector<size_t>& cut_layers, size_t asked);

// The rows of every piece but a batch's last, which has the rest: the batch size
// divided by the pieces, rounded up. So 5 rows cut by 4 are 3 pieces (2, 2 and 1),
// and a batch shorter than the run's has fewer pieces of the same size.
size_t RowsPerPiece(size_t batch_size, size_t pieces);

std::string ModelCutContractToJson(const ModelCutContract& contract);

// Refused, naming it: another major version, a field listed in "required"
// that this Engine does not know, a required field that is missing or is not
// what it should be. Any other unknown field is ignored.
bool ModelCutContractFromJson(const std::string& text, ModelCutContract& contract, std::string& error);

}  // namespace cyxwiz
