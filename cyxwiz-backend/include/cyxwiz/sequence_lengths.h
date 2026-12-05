// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

// Per-row lengths of a padded batch: batch-first [batch, max_length, ...]
// inputs padded at the end, each row holding lengths[b] real steps
// (1 <= lengths[b] <= max_length). A layer that runs along the sequence
// reads them so a padded row trains as
// PyTorch's packed row (pack_padded_sequence) or key-masked row
// (key_padding_mask). The masks and indices are made on the device from the
// lengths, once per batch, when first asked for.
// (Engine 2.0 core, TOFIX242 2.5f, design Q21-Q23.)

#include "api_export.h"
#include "tensor.h"

#include <cstddef>
#include <memory>

namespace cyxwiz {

class CYXWIZ_API SequenceLengths {
public:
    // `lengths`: int32 [batch]; each in [1, max_length]. Throws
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

// A module that reads the batch's lengths (the built-in recurrent layers'
// modules): the model gives them before every forward; null clears them
// (the batch is not padded). Found with dynamic_cast, so Module itself and
// plugin modules keep their interface.
class CYXWIZ_API SequenceLengthReader {
public:
    virtual ~SequenceLengthReader() = default;
    virtual void SetSequenceLengths(std::shared_ptr<const SequenceLengths> lengths) = 0;
};

}  // namespace cyxwiz
