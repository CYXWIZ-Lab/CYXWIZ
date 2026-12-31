// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

// Per-row lengths of a padded batch: batch-first [batch, max_length, ...]
// inputs padded at the end, each row holding lengths[b] real steps
// (1 <= lengths[b] <= max_length). A layer that runs along the sequence
// reads them so a padded row trains as
// PyTorch's packed row (pack_padded_sequence) or key-masked row
// (key_padding_mask). The masks and indices are made on the device from the
// lengths, once per batch, when first asked for. After a 1-D convolution or
// pool (SequenceLengthsAfterWindows) a row shorter than the window's span has
// 0 real steps.

#include "api_export.h"
#include "tensor.h"

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace cyxwiz {

class CYXWIZ_API SequenceLengths {
public:
    // `lengths`: int32 [batch]; each in [1, max_length] (0 allowed after
    // windows: a row with no real step; LastIndex is then -1). Throws
    // std::invalid_argument for another shape or type (the values are not
    // read back: their range is the batcher's contract).
    SequenceLengths(Tensor lengths, size_t max_length);

    const Tensor& Lengths() const { return lengths_; }
    size_t Batch() const { return batch_; }
    size_t MaxLength() const { return max_length_; }

    // float32 [batch, max_length]: 1 at a real step, 0 at a pad.
    const Tensor& Valid() const;
    // int32 [batch]: each row's last real step, lengths - 1.
    const Tensor& LastIndex() const;
    // int32 [batch * max_length]: for the batch-first sequence seen as rows
    // [batch * max_length, features] (row b + batch * t, ArrayFire's order),
    // the row that holds step lengths[b] - 1 - t of the same batch row for a
    // real step t, and the row itself for a pad. Gathering by it reverses each
    // row within its length; gathering twice gives the sequence back.
    const Tensor& ReverseIndex() const;

private:
    Tensor lengths_;
    size_t batch_ = 0;
    size_t max_length_ = 0;
    mutable Tensor valid_;
    mutable Tensor last_index_;
    mutable Tensor reverse_index_;
    mutable bool valid_made_ = false;
    mutable bool last_index_made_ = false;
    mutable bool reverse_index_made_ = false;
};

// Where the time axis is in a layer's input.
enum class SequenceTimeAxis {
    BatchFirst,  // [N,T,F]: audio frames, token vectors, a recurrent or attention layer's steps
    TimeFirst,   // [T,F,N]: a 1-D convolution's [L,C,N]
};

// A 1-D window that a convolution or a pool slides along the steps: its
// kernel, stride, zero padding on each side and dilation.
struct SequenceWindow {
    size_t kernel = 1;
    size_t stride = 1;
    size_t padding = 0;
    size_t dilation = 1;
};

// The steps a window gives from `length` steps, as torch.nn.Conv1d /
// MaxPool1d / AvgPool1d (ceil_mode False):
// floor((length + 2 padding - dilation (kernel - 1) - 1) / stride) + 1, and 0
// when the window does not fit. A length of 0 stays 0 (a row with no step left
// gets none back from a later window's padding). Throws std::invalid_argument for a kernel,
// stride or dilation of 0.
CYXWIZ_API size_t SequenceLengthAfterWindow(size_t length, const SequenceWindow& window);

// Each row's length after `windows` in turn, by the rule above, computed on
// the device (no value is read back), with the batch's max_length taken
// through the same windows. Null lengths give null; no windows give `lengths`
// itself. A row shorter than the windows' span gets 0. Throws
// std::invalid_argument when the batch's max_length gives no step.
CYXWIZ_API std::shared_ptr<const SequenceLengths> SequenceLengthsAfterWindows(
    std::shared_ptr<const SequenceLengths> lengths, const std::vector<SequenceWindow>& windows);

// A module that reads the batch's lengths (the built-in recurrent layers'
// modules): the model gives them before every forward; null clears them
// (the batch is not padded). Found with dynamic_cast, so Module itself and
// plugin modules keep their interface. A loss that reads them (the regression
// losses, RegressionLoss) keeps a padded target's lengths for its next
// forwards and backwards, until the next call.
class CYXWIZ_API SequenceLengthReader {
public:
    virtual ~SequenceLengthReader() = default;
    virtual void SetSequenceLengths(std::shared_ptr<const SequenceLengths> lengths) = 0;
};

// The SequenceLengthReader the built-in modules derive from: it keeps the
// lengths for the module's next Forward only and reads them through the 1-D
// windows before the module. The lengths given are those of the model's input
// (or of the sequence a SequenceLengthsMaker starts); SetLengthWindows names
// the convolutions and pools between that sequence and the module, which then
// reads each row's own steps after them (SequenceLengthsAfterWindows).
// Without windows, the default, it reads the lengths as they are given. A row
// that keeps no step: a recurrent module gives it 0 and a zero gradient, and an
// attention module lets none of its steps be read (its output is finite).
class CYXWIZ_API WindowedSequenceLengthReader : public SequenceLengthReader {
public:
    void SetSequenceLengths(std::shared_ptr<const SequenceLengths> lengths) override { lengths_ = std::move(lengths); }
    // The windows before this module, in order.
    void SetLengthWindows(std::vector<SequenceWindow> windows) { windows_ = std::move(windows); }

protected:
    // This Forward's lengths after the windows (null: every step is real).
    // They are spent, also when a window leaves no step and this throws.
    std::shared_ptr<const SequenceLengths> TakeSequenceLengths();

private:
    std::shared_ptr<const SequenceLengths> lengths_;
    std::vector<SequenceWindow> windows_;
};

// A module whose inputs carry the lengths of different sequences (the
// Length Regulator: its tokens', and the frames' it expands them to): the
// model gives slot `slot`'s lengths before each forward, each slot from its
// own padded input; null: that sequence is not padded this forward. Like
// SequenceLengthReader they serve the next forward only. Found with
// dynamic_cast; a module is either this or a SequenceLengthReader.
class CYXWIZ_API SequenceLengthsBySlotReader {
public:
    virtual ~SequenceLengthsBySlotReader() = default;
    virtual size_t SequenceLengthSlots() const = 0;
    // Throws std::out_of_range for a slot at or past SequenceLengthSlots().
    virtual void SetSequenceLengthsAt(size_t slot, std::shared_ptr<const SequenceLengths> lengths) = 0;
};

// A module that makes its output's lengths in its forward, on the device
// (the Length Regulator: each row's frames are the sum of its durations).
// The model hands them to the modules after it that read lengths, before they
// run: its output starts a sequence of its own. Null before the first
// forward.
class CYXWIZ_API SequenceLengthsMaker {
public:
    virtual ~SequenceLengthsMaker() = default;
    virtual std::shared_ptr<const SequenceLengths> MadeSequenceLengths() const = 0;
};

}  // namespace cyxwiz
