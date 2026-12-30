#pragma once

#include <cstdint>

namespace cyxwiz::sample_trace {

// Input row counts from the tokenizer that produced this artifact. Never
// infer row identities or final split membership from the counts.
struct VocabularyAudit {
    enum Kind : int { Unknown = 0, Train = 1, Unmarked = 2, External = 3, Stream = 4 };
    int kind = Unknown;
    int64_t fitted = -1;
    int64_t applied = -1;

    bool Valid() const {
        switch (kind) {
        case Unknown: return fitted == -1 && applied == -1;
        case Train: return fitted >= 0 && fitted <= applied;
        case Unmarked: return fitted >= 0 && fitted == applied;
        case External: return fitted == 0 && applied >= -1;
        case Stream: return fitted >= 0 && applied == -1;
        default: return false;
        }
    }
    bool Available() const { return kind != Unknown && Valid(); }
};

inline const char* VocabularyTitle(const VocabularyAudit& audit) {
    switch (audit.kind) {
    case VocabularyAudit::Train: return "Vocabulary fit on marked Train rows";
    case VocabularyAudit::Unmarked: return "Vocabulary fit on all input rows";
    case VocabularyAudit::External: return "Vocabulary loaded from file";
    case VocabularyAudit::Stream: return "Vocabulary fit on streamed batches";
    default: return "Vocabulary fit unavailable";
    }
}

inline const char* VocabularyExplanation(const VocabularyAudit& audit) {
    switch (audit.kind) {
    case VocabularyAudit::Train:
        return "Train markers selected rows at tokenization. Later splits may assign different roles.";
    case VocabularyAudit::Unmarked:
        return "No usable Train markers were present. Check whether rows held out later entered the vocabulary.";
    case VocabularyAudit::External:
        return "The tokenizer used a saved vocabulary. Its original fit rows and split roles are unknown.";
    case VocabularyAudit::Stream:
        return "Counted rows passed to the vocabulary counter. Their final roles and total rows encoded are unknown.";
    default:
        return "No vocabulary fit record was captured.";
    }
}

} // namespace cyxwiz::sample_trace
