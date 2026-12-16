#pragma once

// The vocabulary a Text Tokenizer's token ids come from (TOFIX242 2.7e,
// TXT-19), kept in its output table's schema metadata, so the run and the
// compile can check the Embedding that reads the ids (CheckTokenVocabulary,
// training_batcher_setup.h). The keys travel with the table through the
// steps after the tokenizer (the split's partition column keeps them).

#include <arrow/type.h>
#include <arrow/util/key_value_metadata.h>

#include <cstddef>
#include <memory>
#include <optional>
#include <string>

namespace cyxwiz {

inline constexpr const char* kTextTokensVocabularySizeKey = "cyxwiz.text_tokens.vocabulary_size";
inline constexpr const char* kTextTokensPadIdKey = "cyxwiz.text_tokens.pad_id";

struct TextTokenVocabulary {
    size_t size = 0;  // ids run from 0 to size - 1, the special tokens included
    long long pad_id = 0;
};

inline std::shared_ptr<arrow::KeyValueMetadata> TextTokenVocabularyMetadata(size_t size, long long pad_id) {
    auto metadata = std::make_shared<arrow::KeyValueMetadata>();
    metadata->Append(kTextTokensVocabularySizeKey, std::to_string(size));
    metadata->Append(kTextTokensPadIdKey, std::to_string(pad_id));
    return metadata;
}

// The table's token vocabulary; none for a table without the keys (ids made
// elsewhere).
inline std::optional<TextTokenVocabulary> ReadTextTokenVocabulary(const arrow::Schema& schema) {
    const auto metadata = schema.metadata();
    if (!metadata) return std::nullopt;
    const int size_at = metadata->FindKey(kTextTokensVocabularySizeKey);
    if (size_at < 0) return std::nullopt;
    TextTokenVocabulary vocabulary;
    try {
        vocabulary.size = static_cast<size_t>(std::stoull(metadata->value(size_at)));
        const int pad_at = metadata->FindKey(kTextTokensPadIdKey);
        if (pad_at >= 0) vocabulary.pad_id = std::stoll(metadata->value(pad_at));
    } catch (...) {
        return std::nullopt;
    }
    return vocabulary;
}

}  // namespace cyxwiz
