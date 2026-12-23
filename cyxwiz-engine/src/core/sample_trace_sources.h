#pragma once

#include "parquet_arrow_batcher.h"
#include "prefetch_batcher.h"
#include <array>

namespace cyxwiz::sample_trace {
using Sources = std::array<const IBatcher*, 3>;
inline const IBatcher* Prepared(const IBatcher* reader) {
    if (const auto* prefetch = dynamic_cast<const PrefetchBatcher*>(reader))
        return prefetch->PreparedSource();
    return reader;
}
inline bool Shares(const IBatcher* a, const IBatcher* b) {
    if (!a || !b) return false;
    if (a == b) return true;
    if (const auto* arrow = dynamic_cast<const ArrowDatasetBatcher*>(a)) {
        const auto* other = dynamic_cast<const ArrowDatasetBatcher*>(b);
        return other && arrow->SharesSource(*other);
    }
    const auto* disk = dynamic_cast<const ParquetArrowBatcher*>(a);
    const auto* other = dynamic_cast<const ParquetArrowBatcher*>(b);
    return disk && other && disk->SharesSource(*other);
}

// Each table reader owns one bucket. The final role may differ from the
// bucket's internal phase. A shared media reader instead owns all parts.
inline int BoundRole(const Sources& readers, const IBatcher* source, size_t index) {
    source = Prepared(source);
    int found = -1;
    for (int r=0; r<3; ++r) {
        const auto* reader = Prepared(readers[r]);
        if (!Shares(source, reader)) continue;
        const auto phase = reader->SourceSamplePart(index);
        if (!phase) continue;
        if (!dynamic_cast<const ArrowDatasetBatcher*>(reader) &&
            !dynamic_cast<const ParquetArrowBatcher*>(reader))
            return *phase == BatcherPhase::Train ? 0 : *phase == BatcherPhase::Val ? 1 : 2;
        if (found >= 0) return -1;  // ambiguous bindings
        found = r;
    }
    return found;
}
}  // namespace cyxwiz::sample_trace
