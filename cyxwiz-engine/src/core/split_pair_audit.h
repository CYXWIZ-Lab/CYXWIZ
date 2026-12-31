#pragma once

#include <cstdint>

namespace cyxwiz::sample_trace {

// The units differ. The identifier limit applies independently to each
// source, the fallback limit to both sources combined.
inline constexpr int64_t kMaxIdentifierScanRows = 1000000;
inline constexpr int64_t kMaxExactRowScanRows = 20000;

// Persisted codes. Do not store column names, identifiers, file paths or
// the launcher's free-text diagnostics in the debugger recording.
struct PairCheck {
    enum Kind : int {
        Unknown = 0, Derived = 1, Joined = 2, Sequence = 3, NoSchema = 4,
        IdentifierLimit = 5, ExactLimit = 6, Unreadable = 7, MissingId = 8,
        IdentifierClear = 9, ExactClear = 10, IdentifierHit = 11, ExactHit = 12
    };
    int kind = Unknown;
    bool Valid() const { return kind >= Unknown && kind <= ExactHit; }
};

struct PairAudit {
    PairCheck validation{}, test{};  // Each compared to the training source.
    bool Valid() const { return validation.Valid() && test.Valid(); }
    bool Available() const {
        return Valid() && (validation.kind != PairCheck::Unknown || test.kind != PairCheck::Unknown);
    }
};

inline bool PairVerified(const PairCheck& check) {
    return check.kind == PairCheck::IdentifierClear || check.kind == PairCheck::ExactClear;
}

inline const char* PairTitle(const PairCheck& check) {
    switch (check.kind) {
        case PairCheck::Derived: return "Derived split";
        case PairCheck::Joined: return "Prepared together";
        case PairCheck::Sequence: return "Sequence check separate";
        case PairCheck::NoSchema: return "Metadata unavailable";
        case PairCheck::IdentifierLimit:
        case PairCheck::ExactLimit: return "Scan limit reached";
        case PairCheck::Unreadable: return "Scan incomplete";
        case PairCheck::MissingId: return "Missing identifiers";
        case PairCheck::IdentifierClear: return "No shared IDs";
        case PairCheck::ExactClear: return "No exact row matches";
        case PairCheck::IdentifierHit: return "Shared ID";
        case PairCheck::ExactHit: return "Exact row match";
        default: return "No recorded check";
    }
}

inline const char* PairExplanation(const PairCheck& check) {
    switch (check.kind) {
        case PairCheck::Derived:
            return "The partition policy assigns these rows. No independent source scan ran.";
        case PairCheck::Joined:
            return "Preparation joined the supplied rows to the training table. The launcher skipped a separate scan.";
        case PairCheck::Sequence:
            return "Sequence construction owns role checks. Tabular preflight only checked the required columns.";
        case PairCheck::NoSchema:
            return "Missing schema or label information prevented a comparison.";
        case PairCheck::IdentifierLimit:
            return "A source exceeded 1,000,000 rows. The identifier check is inconclusive.";
        case PairCheck::ExactLimit:
            return "No shared ID column and more than 20,000 rows combined. The exact comparison was skipped.";
        case PairCheck::Unreadable:
            return "The scan could not read all required data. Overlap remains unknown.";
        case PairCheck::MissingId:
            return "At least one identifier was null. The available IDs alone cannot rule out overlap.";
        case PairCheck::IdentifierClear:
            return "One shared identifier column was checked across both sources. Other identifiers and content were not compared.";
        case PairCheck::ExactClear:
            return "The fallback compared features and label across both sources. Entity identity remains unknown.";
        case PairCheck::IdentifierHit:
            return "A shared identifier blocked launch before training.";
        case PairCheck::ExactHit:
            return "Matching features and label blocked launch before training.";
        default:
            return "This recording cannot establish whether the sources overlap.";
    }
}

}  // namespace cyxwiz::sample_trace
