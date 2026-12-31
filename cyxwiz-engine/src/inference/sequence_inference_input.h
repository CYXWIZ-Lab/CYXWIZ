#pragma once

// Parse the structured /v1/predict input on the host. A flat array is one
// row. Optional POS ids and attention masks follow the word layout exactly.
#include <nlohmann/json.hpp>

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

struct SequenceInferenceInput {
    size_t batch = 0;
    size_t length = 0;
    std::vector<int64_t> word_ids, pos_ids, attention_mask, sequence_lengths;
};

namespace sequence_input_detail {

inline int64_t Integer(const nlohmann::json& value, const char* field) {
    // is_number_integer also returns true for unsigned JSON numbers.
    if (value.is_number_unsigned()) {
        const auto id = value.get<uint64_t>();
        if (id <= static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()))
            return static_cast<int64_t>(id);
    } else if (value.is_number_integer()) {
        return value.get<int64_t>();
    } else if (value.is_number_float()) {
        const double id = value.get<double>();
        // INT64_MAX rounds up to 2^63 when converted to double.
        if (id >= -0x1p63 && id < 0x1p63 && std::trunc(id) == id) return static_cast<int64_t>(id);
    } else if (value.is_string()) {
        std::string_view text = value.get_ref<const std::string&>();
        if (text.size() > 1 && text.front() == '+' && text[1] != '-') text.remove_prefix(1);
        int64_t id = 0;
        const auto end = text.data() + text.size();
        const auto parsed = std::from_chars(text.data(), end, id);
        if (parsed.ec == std::errc{} && parsed.ptr == end) return id;
    }
    throw std::invalid_argument(std::string(field) + " needs whole numbers in the signed Int64 range");
}

inline void Rows(const nlohmann::json& values, const char* field, size_t batch, size_t length,
                 std::vector<int64_t>& data) {
    if (!values.is_array() || values.empty())
        throw std::invalid_argument(std::string(field) + " must be a nonempty array");
    const bool nested = values.front().is_array();
    // Establish all widths before reserving batch * length. An empty first
    // row must never let a later row redefine the width.
    if (nested) {
        if (values.size() != batch)
            throw std::invalid_argument(std::string(field) + " needs one row per input.word_ids row");
        for (const auto& row : values.get_ref<const nlohmann::json::array_t&>())
            if (!row.is_array() || row.size() != length)
                throw std::invalid_argument(std::string(field) + " rows must match input.word_ids width");
    } else if (batch != 1 || values.size() != length) {
        throw std::invalid_argument(std::string(field) + " shape must match input.word_ids");
    }
    if (!length || batch > data.max_size() / length)
        throw std::invalid_argument(std::string(field) + " has an invalid Int64 table size");
    data.reserve(batch * length);
    for (size_t b = 0; b < batch; ++b) {
        const auto& row = nested ? values[b] : values;
        for (const auto& value : row.get_ref<const nlohmann::json::array_t&>())
            data.push_back(Integer(value, field));
    }
}

}  // namespace sequence_input_detail

inline SequenceInferenceInput ParseSequenceInferenceInput(const nlohmann::json& input) {
    if (!input.contains("word_ids") || !input.at("word_ids").is_array() || input.at("word_ids").empty())
        throw std::invalid_argument("input.word_ids must be a nonempty array");
    const auto& words = input.at("word_ids");
    SequenceInferenceInput out;
    const bool nested = words.front().is_array();
    out.batch = nested ? words.size() : 1;
    out.length = nested ? words.front().size() : words.size();
    sequence_input_detail::Rows(words, "input.word_ids", out.batch, out.length, out.word_ids);
    if (input.contains("pos_ids"))
        sequence_input_detail::Rows(input.at("pos_ids"), "input.pos_ids", out.batch, out.length, out.pos_ids);
    if (input.contains("attention_mask")) {
        sequence_input_detail::Rows(input.at("attention_mask"), "input.attention_mask", out.batch, out.length,
                                    out.attention_mask);
        for (int64_t bit : out.attention_mask)
            if (bit != 0 && bit != 1) throw std::invalid_argument("input.attention_mask values must be 0 or 1");
    }
    if (input.contains("sequence_lengths")) {
        // These lengths clip decoded tags per request row, independently
        // of the model's token padding and the logits' batch axis.
        const auto& lengths = input.at("sequence_lengths");
        if (!lengths.is_array() || lengths.size() != out.batch)
            throw std::invalid_argument("input.sequence_lengths needs one length per input row");
        out.sequence_lengths.reserve(out.batch);
        for (const auto& item : lengths.get_ref<const nlohmann::json::array_t&>()) {
            const int64_t length = sequence_input_detail::Integer(item, "input.sequence_lengths");
            if (length < 0 || static_cast<uint64_t>(length) > out.length)
                throw std::invalid_argument("input.sequence_lengths must be between zero and the row width");
            out.sequence_lengths.push_back(length);
        }
    }
    return out;
}

}  // namespace cyxwiz
