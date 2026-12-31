#pragma once

namespace cyxwiz {
// Travels with the batch, including through the producer queue. A negative
// measurement means unavailable. Zero helpers means a measured inline gather
// or reuse of an already prepared feature buffer.
struct LoaderSample {
    int node = -1, requested = -1, prefetch = -1;
    int allowed = -1, helpers = -1, columns = -1;
    bool parquet = false, resident = false, prepared = false;
    int capacity = 0, ready = -1;
    float wait_ms = -1, producer_ms = -1, conversion_ms = -1;
};
} // namespace cyxwiz
