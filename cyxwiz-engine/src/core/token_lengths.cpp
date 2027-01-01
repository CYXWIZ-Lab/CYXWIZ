#include "token_lengths.h"

#include "batch_uploads.h"

#include <arrayfire.h>
#include <spdlog/spdlog.h>

#include <stdexcept>

namespace cyxwiz {

void TokenRowLengths::Configure(const std::optional<TokenPadding>& padding,
                                const std::vector<std::string>& feature_names, const char* batcher,
                                const char* role) {
    batcher_ = batcher;
    role_ = role;
    padding_.reset();
    if (!padding || feature_names.empty()) return;
    for (size_t i = 0; i < feature_names.size(); ++i)
        if (feature_names[i] != "tok_" + std::to_string(i)) {
            spdlog::info("{}: the features are not only the Text Tokenizer's token columns ('{}' is feature {}), so "
                         "the rows carry no token lengths",
                         batcher_, feature_names[i], i);
            return;
        }
    padding_ = padding;
}

std::vector<int32_t> TokenRowLengths::Count(const float* ids, size_t rows, size_t width, const int64_t* row_ids, bool clamp) {
    std::vector<int32_t> lengths(rows, 1);
    if (!padding_) return lengths;
    const float pad = static_cast<float>(padding_->pad_id);
    for (size_t r = 0; r < rows; ++r) {
        const float* row = ids + r * width;
        size_t tokens = 0;
        while (tokens < width && row[tokens] != pad) ++tokens;
        for (size_t t = tokens + 1; t < width; ++t) {
            if (row[t] == pad) continue;
            const int64_t source_row = row_ids ? row_ids[r] : static_cast<int64_t>(r);
            throw TokenPaddingError(
                batcher_ + ": " + role_ + " row " + std::to_string(source_row) + " has token " +
                std::to_string(static_cast<int64_t>(row[t])) + " at position " + std::to_string(t) +
                " after the pad id " + std::to_string(padding_->pad_id) + " at position " + std::to_string(tokens) +
                (tokens == 0 ? " (padded at the front)" : " (a pad inside the text)") +
                ": rows must be padded at the end; pad the text after its tokens");
        }
        if (tokens == 0) ++empty_rows_;
        lengths[r] = clamp ? ClampedTokenLength(tokens, width) : static_cast<int32_t>(tokens);
    }
    return lengths;
}

Tensor TokenRowLengths::Upload(const std::vector<int32_t>& lengths) const {
    return HostBatchTensor(batcher_.c_str(), "lengths", {lengths.size()}, lengths.data(), DataType::Int32);
}

void TokenRowLengths::EndPass() {
    if (first_pass_done_) return;
    first_pass_done_ = true;
    if (padding_ && empty_rows_ > 0)
        spdlog::warn("{}: {} {} row(s) hold no tokens, only the pad id {}: each reads as one token (its first pad)",
                     batcher_, empty_rows_, role_, padding_->pad_id);
}

std::shared_ptr<const SequenceLengths> SequenceLengthsFromTokenIds(const Tensor& ids, int64_t pad_id) {
    const auto& shape = ids.Shape();
    if (shape.size() != 2 && !(shape.size() == 3 && shape[2] == 2))
        throw std::invalid_argument("token lengths: the ids must be [rows, steps] or [rows, steps, 2] (words + POS)");
    // The semantic array keeps the shape's order: (rows, steps[, 2]).
    af::array words = ids.GetSemanticArray();
    if (shape.size() == 3) words = words(af::span, af::span, 0);
    const af::array real = (words != static_cast<double>(pad_id)).as(s32);
    af::array lengths = af::sum(af::scan(real, 1, AF_BINARY_MUL), 1);
    // An integer second argument selects the reduction axis. Use the
    // scalar overload to clamp each row, including an entirely padded row.
    lengths = af::max(lengths, 1.0).as(s32);
    return std::make_shared<const SequenceLengths>(
        Tensor::FromSemanticArray(af::moddims(lengths, static_cast<dim_t>(shape[0])), {shape[0]}), shape[1]);
}

}  // namespace cyxwiz
