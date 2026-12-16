#pragma once

#include "sequence_tag_metrics.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz {

struct SequenceTagDecodeResponse {
    std::vector<std::vector<int64_t>> tag_ids;
    std::vector<std::vector<std::string>> tag_labels;
    std::vector<size_t> effective_lengths;
};

inline void RequireDeclaredSequenceTagVocabulary(
    bool has_sequence_tag_vocabulary,
    const std::vector<std::string>& id_to_label) {
    if (has_sequence_tag_vocabulary && id_to_label.empty()) {
        throw std::runtime_error(
            "sequence tag vocabulary metadata is declared but missing or empty");
    }
}

// Older packages may declare a time-first layout while the model emits
// batch-first logits. Only equal axes require the declared layout.
inline bool SequenceLogitsBatchFirst(const std::vector<size_t>& shape, size_t rows, bool declared) {
    if (shape.size() != 3 || !shape[0] || !shape[1] || !shape[2])
        throw std::runtime_error("sequence logits need three non-zero dimensions");
    if (shape[0] == rows && shape[1] == rows) return declared;
    if (shape[0] == rows) return true;
    if (shape[1] == rows) return false;
    throw std::runtime_error("sequence logits have no axis matching the input batch size");
}

inline SequenceTagDecodeResponse DecodeSequenceTagIdsForInference(
    const Tensor& predicted_ids,
    const std::vector<std::string>& id_to_label,
    const std::vector<int64_t>& sequence_lengths = {},
    bool batch_first = true) {
    const auto& shape = predicted_ids.Shape();
    if (shape.size() != 2) {
        throw std::runtime_error(
            "predicted sequence tag ids must be shaped [batch, seq]");
    }
    if (predicted_ids.GetDataType() != DataType::Int64 &&
        predicted_ids.GetDataType() != DataType::Int32) {
        throw std::runtime_error("predicted sequence tag ids must be Int64 or Int32");
    }

    const size_t batch = shape[batch_first ? 0 : 1];
    const size_t seq = shape[batch_first ? 1 : 0];
    if (!sequence_lengths.empty() && sequence_lengths.size() != batch) {
        throw std::runtime_error(
            "sequence_lengths length must match decoded tag batch size");
    }

    const auto* ids64 = predicted_ids.GetDataType() == DataType::Int64 ? predicted_ids.ReadData<int64_t>() : nullptr;
    const auto* ids32 = predicted_ids.GetDataType() == DataType::Int32 ? predicted_ids.ReadData<int32_t>() : nullptr;
    SequenceTagDecodeResponse response;
    response.tag_ids.reserve(batch);
    response.tag_labels.reserve(batch);
    response.effective_lengths.reserve(batch);

    for (size_t row = 0; row < batch; ++row) {
        size_t effective_length = seq;
        if (!sequence_lengths.empty()) {
            effective_length = static_cast<size_t>(
                std::max<int64_t>(0, sequence_lengths[row]));
            effective_length = std::min(effective_length, seq);
        }
        response.effective_lengths.push_back(effective_length);

        std::vector<int64_t> row_ids;
        std::vector<std::string> row_labels;
        row_ids.reserve(effective_length);
        row_labels.reserve(effective_length);

        for (size_t col = 0; col < effective_length; ++col) {
            const size_t offset = batch_first ? row * seq + col : col * batch + row;
            const int64_t id = ids64 ? ids64[offset] : ids32[offset];
            row_ids.push_back(id);
            if (id >= 0 && static_cast<size_t>(id) < id_to_label.size()) {
                row_labels.push_back(id_to_label[static_cast<size_t>(id)]);
            } else {
                row_labels.emplace_back();
            }
        }

        response.tag_ids.push_back(std::move(row_ids));
        response.tag_labels.push_back(std::move(row_labels));
    }

    return response;
}

} // namespace cyxwiz
