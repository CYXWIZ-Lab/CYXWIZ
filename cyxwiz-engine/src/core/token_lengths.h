#pragma once

// The real tokens of each padded row (TOFIX242 2.5d, design Q22, Q28, Q29):
// Batch::lengths, one int32 per row, counted on the host by the batcher that
// holds the ids. Rows are padded at the end: a row's tokens come first, then
// the pad id up to the row's width. A row of pads only reads as one token
// (its first pad), as PyTorch recipes clamp a length to at least 1.

#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/tensor.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz {

// The padding contract of token ids read from a table: the Text Tokenizer's
// pad id (its pad_value). A run with one counts each row's real tokens into
// Batch::lengths; a table without a tokenizer has none, and no lengths.
struct TokenPadding {
    int64_t pad_id = 0;
};

// A token row with a real id after a pad (padded at the front, or a pad
// inside the text): the run is refused.
class TokenPaddingError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The length of a row of `slots` positions holding `tokens` real tokens:
// min(tokens, slots), and 1 for a row with none.
inline int32_t ClampedTokenLength(size_t tokens, size_t slots) {
    const size_t length = tokens < slots ? tokens : slots;
    return static_cast<int32_t>(length == 0 ? 1 : length);
}

// A table batcher's token lengths: on when the run has a token padding and
// every feature column is a token slot, in order (the Text Tokenizer's
// table). Count reads the batch's host ids; rows of pads only are counted
// and told once, at the end of the batcher's first pass.
class TokenRowLengths {
public:
    // `batcher` names the batcher in messages, `role` its part of the split
    // ("Train", "Validation", "Test").
    void Configure(const std::optional<TokenPadding>& padding, const std::vector<std::string>& feature_names,
                   const char* batcher, const char* role);
    bool Active() const { return padding_.has_value(); }

    // The real tokens of each of `rows` rows of `width` ids (row-major, as a
    // token table stores them: float). Throws TokenPaddingError naming the
    // role and the row (`row_ids`: the dataset rows) when a real id follows a
    // pad: rows must be padded at the end.
    std::vector<int32_t> Count(const float* ids, size_t rows, size_t width, const int64_t* row_ids,
                               bool clamp = true);

    // `lengths` as Batch::lengths: int32 [rows], recorded as the batch's upload.
    Tensor Upload(const std::vector<int32_t>& lengths) const;

    // A pass ended: rows of pads only met in the first pass are told once.
    void EndPass();

private:
    std::optional<TokenPadding> padding_;
    std::string batcher_;
    std::string role_;
    size_t empty_rows_ = 0;
    bool first_pass_done_ = false;
};

// The lengths of token ids a forward is given without a batch's (TOFIX242
// 2.5i: the Studio Debugger, explanations, layer views, the inference
// server): each row's ids before its first `pad_id`, at least 1, counted on
// the device (one compare, a running product along the steps, a sum). `ids`
// are [rows, steps] or a word + POS pair [rows, steps, 2] (the words read).
// The same count as the batchers' for rows padded at the end.
std::shared_ptr<const SequenceLengths> SequenceLengthsFromTokenIds(const Tensor& ids, int64_t pad_id);

}  // namespace cyxwiz
