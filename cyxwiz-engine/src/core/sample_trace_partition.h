#pragma once

#include "sample_trace_presentation.h"
#include "sha256_digest.h"

namespace cyxwiz::sample_trace {
// Use the same ordered role encoding as prepared Arrow assignments.
inline void RecordPartition(Facts& facts, const void* roles, size_t size) {
    if (!size || size > 4000000) return;
    Sha256Hasher hash;
    std::string error, digest;
    if (hash.Update("cyxwiz.prepared-roles.v1", error) &&
        hash.Update(std::string_view(static_cast<const char*>(roles), size), error) &&
        hash.Finish(digest, error)) facts.membership = std::move(digest);
}
}  // namespace cyxwiz::sample_trace
