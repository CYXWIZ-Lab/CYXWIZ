#pragma once

// The vocabulary a Text Tokenizer's token ids come from (TOFIX242 2.7e,
// TXT-19), kept in its output table's schema metadata, so the run and the
// compile can check the Embedding that reads the ids (CheckTokenVocabulary,
// training_batcher_setup.h). The keys travel with the table through the
// steps after the tokenizer (the split's partition column keeps them).

#include "split_vocabulary_audit.h"

#include <arrow/type.h>
#include <arrow/util/key_value_metadata.h>

#include <charconv>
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

namespace sample_trace {
inline constexpr const char* kVocabularyAuditKey = "cyxwiz.text_tokens.fit_v1";

inline std::string EncodeVocabularyAudit(const VocabularyAudit& audit) {
    return std::to_string(audit.kind) + "/" + std::to_string(audit.fitted) + "/" + std::to_string(audit.applied);
}

inline VocabularyAudit DecodeVocabularyAudit(const std::string& value) {
    if (value.empty() || value.size() > 42) return {};
    VocabularyAudit audit;
    const char* at = value.data();
    const char* end = at + value.size();
    auto read = [&](auto& number) {
        const auto parsed = std::from_chars(at, end, number);
        at = parsed.ptr;
        return parsed.ec == std::errc{};
    };
    if (!read(audit.kind) || at == end || *at++ != '/' || !read(audit.fitted) ||
        at == end || *at++ != '/' || !read(audit.applied) || at != end ||
        !audit.Available() || EncodeVocabularyAudit(audit) != value)
        return {};
    return audit;
}

inline VocabularyAudit ReadVocabularyAudit(const arrow::Schema& schema, int64_t rows = -1) {
    const auto metadata = schema.metadata();
    if (!metadata || !metadata->Contains(kVocabularyAuditKey) || !ReadTextTokenVocabulary(schema)) return {};
    int64_t index = -1;
    for (int64_t i = 0; i < metadata->size(); ++i) {
        if (metadata->key(i) != kVocabularyAuditKey) continue;
        if (index >= 0) return {}; // conflicting records
        index = i;
    }
    if (index < 0) return {};
    const auto audit = DecodeVocabularyAudit(metadata->value(index));
    // A later filter or append can invalidate the one-input-per-output count.
    if (rows >= 0 && audit.applied >= 0 && audit.applied != rows) return {};
    return audit;
}
} // namespace sample_trace

// Audit metadata is observational. Preserve the exact legacy schema string
// used by materialization and replay, including vocabulary size and pad id.
inline std::string SchemaForTrainingIdentity(const arrow::Schema& schema) {
    if (sample_trace::ReadVocabularyAudit(schema).Available()) {
        auto metadata = schema.metadata()->Copy();
        if (metadata->Delete(sample_trace::kVocabularyAuditKey).ok())
            return schema.WithMetadata(metadata)->ToString(true);
    }
    return schema.ToString(true);
}

}  // namespace cyxwiz
