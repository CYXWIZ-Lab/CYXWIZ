#pragma once

#include "cyxwiz/sequence_lengths.h"
#include "cyxwiz/tensor.h"

#include <arrayfire.h>

#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <vector>

// Device-side sequence plumbing shared by LSTMLayer, GRULayer and the
// recurrent modules. Every helper works on rank-3 semantic ArrayFire arrays
// and keeps the data on the device.
namespace cyxwiz::recurrent_detail {

// Flips a [batch, seq, features] (batch_first) or [seq, batch, features]
// sequence along its time axis.
Tensor ReverseTime(const Tensor& sequence, bool batch_first);
// Joins two rank-3 sequences on the feature axis (first, then second).
Tensor JoinFeatures(const Tensor& first, const Tensor& second);
// Features [offset, offset + width) of a rank-3 sequence.
Tensor SliceFeatures(const Tensor& sequence, size_t offset, size_t width);
// return_sequences=false of a batch-first [batch, seq, features] output, as
// [batch, features]: one direction (`reverse_width` 0) its last step; a
// bidirectional output (`reverse_width` the reverse half's width, the last
// features) its forward half at the last step joined with its reverse half
// at the first step, the step at which the reverse direction has read the
// whole sequence: PyTorch's torch.cat([h_n[-2], h_n[-1]], 1), Keras'
// Bidirectional(return_sequences=False).
// With `lengths` the last step is each row's last real step (PyTorch's
// h_n of a packed sequence).
Tensor FinalStep(const Tensor& sequence, size_t reverse_width, const SequenceLengths* lengths = nullptr);
// Backward of FinalStep: the [batch, features] gradient placed where
// FinalStep read it in a [batch, seq_len, features] sequence, zeros elsewhere.
Tensor ExpandFinalStep(const Tensor& final_step_gradient, size_t seq_len, size_t reverse_width,
                       const SequenceLengths* lengths = nullptr);
// Padded rows: a batch-first [batch, seq, features] sequence with every
// step past its row's length set to 0 (its backward is itself). A select,
// not a product, so a value past the length never reaches the result
// (inf * 0 would be NaN).
Tensor MaskPastLength(const Tensor& sequence, const SequenceLengths& lengths);
// The real steps of a padded batch in time-major order: b8 [seq, batch],
// true at a real step. The ArrayFire recurrences read it once per Forward /
// Backward and freeze each row's state past its length.
af::array ValidSteps(const SequenceLengths& lengths);
// Step t of ValidSteps as a [batch, width] mask (one row per batch row),
// the shape af::select needs beside a [batch, width] state or gradient.
af::array StepRows(const af::array& valid_steps, int t, dim_t width);
// Each row of a batch-first sequence reversed within its length, the pads
// left where they are: what the reverse direction of a packed sequence
// reads. It is its own inverse (and its own backward).
Tensor ReverseWithinLength(const Tensor& sequence, const SequenceLengths& lengths);
// Throws unless `lengths` fit a batch-first [batch, seq, ...] input.
void RequireLengthsFit(const SequenceLengths& lengths, bool batch_first, size_t batch, size_t seq,
                       const char* layer);
// What a level of a one-direction stack reads, for its backward pass: `At(t)`
// is step t's input, [batch, width]. Above the first level, without dropout
// between them, that is the state the level below left after step t, taken
// from its [seq + 1, batch, hidden] states: the cached input is a view of
// them, and indexing a view copies all of it.
struct LevelInput {
    af::array steps;
    int first = 0;
    af::array At(int t) const;
};
LevelInput ReadLevelInput(const std::vector<Tensor>& inputs, const std::vector<Tensor>& hidden_states,
                          const std::vector<Tensor>& dropout_masks, int level);
// Inverted-dropout keep mask (0 or 1 / (1 - p)) of the given shape.
Tensor MakeDropoutMask(const std::vector<size_t>& shape, float dropout);
// State `index` of a stacked [count, batch, hidden] state as [1, batch, hidden].
Tensor StateAt(const Tensor& states, size_t index, const char* what);
// Stacks [1, batch, hidden] states into [count, batch, hidden].
Tensor StackStates(const std::vector<Tensor>& states);

// Bidirectional composition: per level a forward child and a reverse child
// (single-direction, single-layer layers of the same class, same layout).
// The reverse child sees the level input flipped in time and its output is
// flipped back; the two join on the feature axis, forward first (PyTorch).
// With `lengths` (a padded batch) each row is flipped within its length and
// both children read the lengths (their outputs past it are 0). Inter-level
// dropout masks are stored for Backward.
template <typename LayerT>
Tensor BidirectionalForward(const std::vector<std::unique_ptr<LayerT>>& forward_levels,
                            const std::vector<std::unique_ptr<LayerT>>& reverse_levels,
                            const Tensor& input, bool batch_first, float dropout,
                            bool training, std::vector<Tensor>& dropout_masks,
                            const std::shared_ptr<const SequenceLengths>& lengths = nullptr) {
    dropout_masks.clear();
    const auto reverse = [&](const Tensor& sequence) {
        return lengths ? ReverseWithinLength(sequence, *lengths) : ReverseTime(sequence, batch_first);
    };
    Tensor level_input = input;
    for (size_t level = 0; level < forward_levels.size(); ++level) {
        forward_levels[level]->SetSequenceLengths(lengths);
        reverse_levels[level]->SetSequenceLengths(lengths);
        const Tensor forward_output = forward_levels[level]->Forward(level_input);
        const Tensor reverse_output = reverse(reverse_levels[level]->Forward(reverse(level_input)));
        level_input = JoinFeatures(forward_output, reverse_output);
        if (training && dropout > 0.0f && level + 1 < forward_levels.size()) {
            dropout_masks.push_back(MakeDropoutMask(level_input.Shape(), dropout));
            level_input = level_input * dropout_masks.back();
        }
    }
    return level_input;
}

template <typename LayerT>
Tensor BidirectionalBackward(const std::vector<std::unique_ptr<LayerT>>& forward_levels,
                             const std::vector<std::unique_ptr<LayerT>>& reverse_levels,
                             const Tensor& grad_output, bool batch_first, size_t hidden,
                             const std::vector<Tensor>& dropout_masks,
                             const SequenceLengths* lengths = nullptr) {
    const auto reverse = [&](const Tensor& sequence) {
        return lengths ? ReverseWithinLength(sequence, *lengths) : ReverseTime(sequence, batch_first);
    };
    Tensor level_grad = grad_output;
    for (size_t level = forward_levels.size(); level-- > 0;) {
        if (level < dropout_masks.size()) {
            level_grad = level_grad * dropout_masks[level];
        }
        const Tensor dx_forward =
            forward_levels[level]->Backward(SliceFeatures(level_grad, 0, hidden));
        const Tensor dx_reverse =
            reverse(reverse_levels[level]->Backward(reverse(SliceFeatures(level_grad, hidden, hidden))));
        level_grad = dx_forward + dx_reverse;
    }
    return level_grad;
}

// Parameter-map plumbing for a bidirectional layer: child key "layer0_X"
// appears as "layer{level}_X" (forward) or "layer{level}_X_reverse".
template <typename LayerT>
void AppendBidirectionalParameters(std::map<std::string, Tensor>& out, LayerT& child,
                                   size_t level, bool reverse) {
    const std::string prefix = "layer" + std::to_string(level) + "_";
    for (const auto& [key, tensor] : child.GetParameters()) {
        out[prefix + key.substr(7) + (reverse ? "_reverse" : "")] = tensor;
    }
}

template <typename LayerT>
void SetBidirectionalParameters(const std::map<std::string, Tensor>& params, LayerT& child,
                                size_t level, bool reverse) {
    const std::string prefix = "layer" + std::to_string(level) + "_";
    std::map<std::string, Tensor> child_params;
    for (const char* name : {"W_ih", "W_hh", "b_ih", "b_hh"}) {
        const auto it = params.find(prefix + name + (reverse ? "_reverse" : ""));
        if (it != params.end()) child_params[std::string("layer0_") + name] = it->second;
    }
    child.SetParameters(child_params);
}

}  // namespace cyxwiz::recurrent_detail
