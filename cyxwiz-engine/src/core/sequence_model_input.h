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

inline bool ModelUsesSequenceFeatureFusion(const SequentialModel& model) {
    return dynamic_cast<const SequenceFeatureFusionModule*>(
               model.GetModule(0)) != nullptr;
}

// A served request's model input (the inference server): the word ids
// [batch, seq], or for a model with word and POS fusion both side by side
// [batch, seq, 2], as training's batches hold them (SequenceBatcher). The
// positions the client's attention mask marks 0 read the pad ids. The ids
// are the request's, already on the host.
inline Tensor SequenceRequestInput(std::vector<int64_t> words, std::vector<int64_t> pos,
                                   const std::vector<int64_t>& mask, size_t batch, size_t length,
                                   int64_t word_pad_id, int64_t pos_pad_id, bool fusion) {
    for (size_t i = 0; i < mask.size(); ++i) {
        if (mask[i] != 0) continue;
        words[i] = word_pad_id;
        if (!pos.empty()) pos[i] = pos_pad_id;
    }
    if (!fusion) return Tensor({batch, length}, words.data(), DataType::Int64);
    if (pos.empty()) throw std::runtime_error("sequence feature fusion requires POS ids");
    const std::vector<int64_t> packed = PackWordPosIds(words, pos);
    return Tensor({batch, length, 2}, packed.data(), DataType::Int64);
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
    if (!mask.empty() && mask.size() != values.size())
        throw std::invalid_argument("attention_mask must match the token count");
    if (width == 0) return {};
    for (size_t row = 0; row * width < values.size(); ++row) {
        bool padded = false;
        bool masked = false;
        for (size_t i = 0; i < width && row * width + i < values.size(); ++i) {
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
