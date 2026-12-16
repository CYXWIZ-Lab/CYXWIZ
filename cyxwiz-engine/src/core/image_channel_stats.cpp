#include "image_channel_stats.h"

#include "algorithms/arrayfire_host_materialization.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <set>
#include <string_view>

namespace cyxwiz {

namespace {
constexpr size_t kChunk = 2048;  // images per upload
}

ImageChannelStats MeasureImageChannelStats(const PreparedImageSet& set,
                                           const std::function<void(size_t, size_t)>& progress,
                                           const std::atomic<bool>* cancel) {
    ImageChannelStats stats;
    const size_t channels = set.Channels(), row = set.RowBytes(), total = set.Count();
    if (channels == 0 || row == 0 || total == 0) return stats;
    const std::set<std::string_view> unreadable(set.Unreadable().begin(), set.Unreadable().end());

    std::vector<double> sum(channels, 0.0), squares(channels, 0.0);
    std::vector<size_t> readable;
    std::vector<uint8_t> packed;
    for (size_t begin = 0; begin < total; begin += kChunk) {
        if (cancel && cancel->load()) return {};
        const size_t end = std::min(total, begin + kChunk);
        // Readable chunks are already contiguous in the mapped set. Only
        // compact a chunk when the upload must omit unreadable rows.
        const uint8_t* data = set.Row(begin);
        size_t count = end - begin;
        if (!unreadable.empty()) {
            readable.clear();
            for (size_t i = begin; i < end; ++i) {
                if (!unreadable.contains(set.Files()[i])) readable.push_back(i);
            }
            count = readable.size();
            if (count && count != end - begin) {
                packed.clear();
                packed.reserve(count * row);
                for (size_t i : readable) packed.insert(packed.end(), set.Row(i), set.Row(i) + row);
                data = packed.data();
            }
        }
        if (count) {
            stats.images += count;
            // [channels, pixels]: rows are [H, W, C] with the channel fastest.
            const dim_t pixels = static_cast<dim_t>(count * row / channels);
            const af::array bytes(static_cast<dim_t>(channels), pixels, data);
            const af::array x = bytes.as(f32) / 255.0f;
            // f32 on the device (some devices have no f64), doubles on the host.
            const af::array s = af::sum(x, 1);
            const af::array q = af::sum(x * x, 1);
            std::vector<float> hs(channels), hq(channels);
            MaterializeArrayFireToHost(s, hs.data(), ArrayFireHostSyncCategory::MetricScalarReadback,
                                       "ImageChannelStats::Measure", "arrayfire_aggregate_vector",
                                       "bounded_metric_readback", "per-channel pixel sum");
            MaterializeArrayFireToHost(q, hq.data(), ArrayFireHostSyncCategory::MetricScalarReadback,
                                       "ImageChannelStats::Measure", "arrayfire_aggregate_vector",
                                       "bounded_metric_readback", "per-channel pixel sum of squares");
            for (size_t c = 0; c < channels; ++c) {
                sum[c] += hs[c];
                squares[c] += hq[c];
            }
        }
        if (progress) progress(end, total);
        if (cancel && cancel->load()) return {};
    }
    const double n = static_cast<double>(stats.images) * static_cast<double>(set.Height() * set.Width());
    if (n <= 0.0) return stats;
    for (size_t c = 0; c < channels; ++c) {
        const double mean = sum[c] / n;
        stats.mean.push_back(mean);
        stats.std_dev.push_back(std::sqrt(std::max(0.0, squares[c] / n - mean * mean)));
    }
    return stats;
}

}  // namespace cyxwiz
