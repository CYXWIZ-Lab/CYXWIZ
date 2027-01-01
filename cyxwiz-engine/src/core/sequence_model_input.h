#pragma once

// Whether a graph or a built model fuses word and POS embeddings in its first
// layer (sequence feature fusion): its sequence batches then hold both ids
// side by side, [batch, seq, 2] (SequenceBatcherConfig::pack_pos_ids); and a
// served request's input in the same form.

#include "graph_compiler.h"
#include "sequence_batcher.h"
#include "sequence_length_readers.h"
#include "token_lengths.h"

#include <cyxwiz/sequential.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace cyxwiz {

inline bool IsSequenceFeatureFusionLayer(const CompiledLayer& layer) {
    if (layer.type != gui::NodeType::Concatenate) {
        return false;
    }
    const auto it = layer.parameters.find("sequence_feature_fusion");
    return it != layer.parameters.end() &&
           (it->second == "true" || it->second == "1");
}

inline bool UsesSequenceFeatureFusion(const TrainingConfiguration& config) {
    return std::any_of(config.layers.begin(), config.layers.end(), IsSequenceFeatureFusionLayer);
}

// Only the first module can tell us what the incoming ids index. Do not
// copy embedding weights or guess from a tokenizer's special-token count.
struct SequenceInputLayout {
    bool fusion = false;
    size_t word_count = 0;  // zero means the embedding limit is unknown
    size_t pos_count = 0;
};

inline SequenceInputLayout SequenceInputLayoutOf(const SequentialModel& model) {
    const auto* first = model.GetModule(0);
    if (const auto* fused = dynamic_cast<const SequenceFeatureFusionModule*>(first))
        return {true, fused->WordNumEmbeddings(), fused->PosNumEmbeddings()};
    if (const auto* words = dynamic_cast<const EmbeddingModule*>(first))
        return {false, words->NumEmbeddings(), 0};
    return {};
}

inline void CheckSequenceRequestMask(const std::vector<int64_t>& mask, size_t count) {
    if (mask.empty()) return;
    if (mask.size() != count)
        throw std::invalid_argument("attention_mask must match the token count");
    if (std::any_of(mask.begin(), mask.end(), [](int64_t id) { return id != 0 && id != 1; }))
        throw std::invalid_argument("attention_mask values must be 0 or 1");
}

// A served request's model input (the inference server): the word ids
// [batch, seq], or for a model with word and POS fusion both side by side
// [batch, seq, 2], as training's batches hold them (SequenceBatcher). The
// positions the client's attention mask marks 0 read the pad ids. The ids
// are the request's, already on the host.
inline Tensor SequenceRequestInput(std::vector<int64_t> words, std::vector<int64_t> pos,
                                   const std::vector<int64_t>& mask, size_t batch, size_t length,
                                   int64_t word_pad_id, int64_t pos_pad_id, SequenceInputLayout layout) {
    const bool fusion = layout.fusion;
    const size_t max_tokens = (std::numeric_limits<size_t>::max)() / sizeof(int64_t) / (fusion ? 2 : 1);
    if (batch == 0 || length == 0 || batch > max_tokens / length)
        throw std::invalid_argument("sequence shape must have positive dimensions and fit an Int64 tensor");
    const size_t count = batch * length;
    if (words.size() != count)
        throw std::invalid_argument("word_ids count must match the sequence shape");
    if (fusion && pos.empty())
        throw std::invalid_argument("sequence feature fusion requires POS ids");
    if (!pos.empty() && pos.size() != count)
        throw std::invalid_argument("pos_ids count must match word_ids");
    CheckSequenceRequestMask(mask, count);
    const auto check_id = [](int64_t id, size_t limit, const char* field, size_t index) {
        if (limit && (id < 0 || static_cast<uint64_t>(id) >= limit))
            throw std::invalid_argument(std::string(field) + " at position " + std::to_string(index) +
                                        " must be in [0, " + std::to_string(limit) + ")");
    };
    if (!fusion) {
        if (!mask.empty() || layout.word_count) {
            for (size_t i = 0; i < count; ++i) {
                if (!mask.empty() && mask[i] == 0) words[i] = word_pad_id;
                else check_id(words[i], layout.word_count, "word_ids", i);
            }
        }
        return Tensor({batch, length}, words.data(), DataType::Int64);
    }

    // Write directly in training's PackWordPosIds order. No temporary
    // interleaved copy of the complete batch is needed.
    Tensor input({batch, length, 2}, DataType::Int64);
    auto* out = input.MutableData<int64_t>();
    for (size_t i = 0; i < count; ++i) {
        const bool padded = !mask.empty() && mask[i] == 0;
        if (!padded) {
            check_id(words[i], layout.word_count, "word_ids", i);
            check_id(pos[i], layout.pos_count, "pos_ids", i);
        }
        *out++ = padded ? word_pad_id : words[i];
        *out++ = padded ? pos_pad_id : pos[i];
    }
    return input;
}

// A saved model's lengths contract, served (TOFIX242 2.5i): the modules that
// read padded token rows' lengths and the pad id of their token ids, from the
// .cyxmodel's input contract (ModelManifest::token_pad_id and
// sequence_length_readers). A model saved without it (older files) is served
// without lengths, as it trained. The flags pair by order with the reader
// modules of the model rebuilt from the saved graph by today's builder: a
// contract whose count differs was written for a model built otherwise (for
// example before Conv1D and the pools along a sequence took lengths,
// TOFIX251 251.10b) and is refused with the reason, never paired by guess.
struct ServedSequenceLengths {
    std::vector<size_t> reader_modules;
    std::optional<int64_t> pad_id;

    bool Active() const { return pad_id.has_value() && !reader_modules.empty(); }

    // Before a forward of token ids [rows, steps] (or word + POS
    // [rows, steps, 2]): each row's length, counted from its ids on the device
    // as training counts them, to the reading modules for that forward.
    void Give(SequentialModel& model, const Tensor& ids) const {
        if (!Active()) return;
        const auto lengths = SequenceLengthsFromTokenIds(ids, *pad_id);
        for (const size_t index : reader_modules)
            if (auto* reader = dynamic_cast<SequenceLengthReader*>(model.GetModule(index)))
                reader->SetSequenceLengths(lengths);
    }
};

inline ServedSequenceLengths ServedSequenceLengthsOf(SequentialModel& model, std::optional<int64_t> pad_id,
                                                     const std::vector<bool>& reader_flags) {
    ServedSequenceLengths served;
    if (!pad_id) return served;
    const auto readers =
        SequenceLengthReaderModules(model.Size(), [&model](size_t m) { return model.GetModule(m); });
    if (readers.size() != reader_flags.size())
        throw std::invalid_argument(
            "the model package's lengths contract names " + std::to_string(reader_flags.size()) +
            " layer(s) that take sequence lengths, but its graph builds " + std::to_string(readers.size()) +
            ": the package was saved by an Engine that built this graph otherwise. Save the model again from "
            "its project to serve it");
    for (size_t k = 0; k < readers.size(); ++k)
        if (reader_flags[k]) served.reader_modules.push_back(readers[k]);
    if (!served.reader_modules.empty()) served.pad_id = pad_id;
    return served;
}

// Rows of `width` values each, row-major: the first row with a real value
// after a padded one (is_pad), as "row r", or empty. A served model that
// reads lengths takes rows padded at the end only, as training does.
template <class T, class IsPad>
std::string FirstRowPaddedInside(const std::vector<T>& values, size_t width, IsPad is_pad,
                                 const std::vector<int64_t>& mask = {}) {
    if (width == 0 || width > static_cast<size_t>((std::numeric_limits<int32_t>::max)()) ||
        values.size() % width != 0)
        throw std::invalid_argument("token rows need an equal positive width within the Int32 length limit");
    CheckSequenceRequestMask(mask, values.size());
    const size_t rows = values.size() / width;
    for (size_t row = 0; row < rows; ++row) {
        bool padded = false;
        bool masked = false;
        for (size_t i = 0; i < width; ++i) {
            const size_t index = row * width + i;
            if (!mask.empty() && mask[index] == 0) {
                masked = true;
                continue;  // the request replaces this value with the pad ID
            }
            // A visible position must respect both the mask's suffix and
            // the token prefix the model's length readers will actually see.
            const bool pad = is_pad(values[index]);
            if (masked || (padded && !pad)) return "row " + std::to_string(row);
            padded = pad;
        }
    }
    return {};
}

} // namespace cyxwiz
