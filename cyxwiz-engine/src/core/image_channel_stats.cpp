#include "image_channel_stats.h"

#include "algorithms/arrayfire_host_materialization.h"

#include <arrayfire.h>

#include <algorithm>
#include <cmath>
#include <set>
#include <string_view>

namespace cyxwiz {

namespace {
constexpr size_t kChunk = 2048;              // images per upload
constexpr size_t kChunkBytes = 64ull << 20;  // and their pixels
constexpr unsigned kValues = 256;            // a pixel's: 0 to 255
}

ImageChannelStats MeasureImageChannelStats(const PreparedImageSet& set,
                                           const std::function<void(size_t, size_t)>& progress,
                                           const std::atomic<bool>* cancel) {
    std::vector<size_t> rows(set.Count());
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = i;
    return MeasureImageChannelStats(set, rows, progress, cancel);
}

ImageChannelStats MeasureImageChannelStats(const PreparedImageSet& set, const std::vector<size_t>& rows,
                                           const std::function<void(size_t, size_t)>& progress,
                                           const std::atomic<bool>* cancel) {
    ImageChannelStats stats;
    const size_t channels = set.Channels(), row = set.RowBytes(), total = rows.size();
    if (channels == 0 || row == 0 || total == 0) return stats;
    const std::set<std::string_view> unreadable(set.Unreadable().begin(), set.Unreadable().end());

    std::vector<double> sum(channels, 0.0), squares(channels, 0.0);
    std::vector<size_t> readable;
    std::vector<uint8_t> packed;
    const size_t chunk = std::clamp<size_t>(kChunkBytes / row, 1, kChunk);
    for (size_t begin = 0; begin < total; begin += chunk) {
        if (cancel && cancel->load()) return {};
        const size_t end = std::min(total, begin + chunk);
        // The chunk's readable rows. Consecutive rows are already contiguous
        // in the mapped set and upload in place; only other chunks are packed.
        readable.clear();
        bool contiguous = true;
        for (size_t k = begin; k < end; ++k) {
            const size_t i = rows[k];
            if (i >= set.Count() || (!unreadable.empty() && unreadable.contains(set.Files()[i]))) {
                contiguous = false;
                continue;
            }
            if (!readable.empty() && i != readable.back() + 1) contiguous = false;
            readable.push_back(i);
        }
        const size_t count = readable.size();
        const uint8_t* data = count ? set.Row(readable.front()) : nullptr;
        if (count && !contiguous) {
            packed.clear();
            packed.reserve(count * row);
            for (size_t i : readable) packed.insert(packed.end(), set.Row(i), set.Row(i) + row);
            data = packed.data();
        }
        if (count) {
            stats.images += count;
            // [channels, pixels]: rows are [H, W, C] with the channel fastest.
            const dim_t pixels = static_cast<dim_t>(count * row / channels);
            const af::array bytes(static_cast<dim_t>(channels), pixels, data);
            // How often each value is there, in whole numbers: a float that sums
            // many pixels one after another stops growing at 2^24.
            for (size_t c = 0; c < channels; ++c) {
                const af::array counts = af::histogram(bytes.row(static_cast<int>(c)), kValues, 0.0, kValues);
                std::vector<unsigned> seen(kValues);
                MaterializeArrayFireToHost(counts, seen.data(), ArrayFireHostSyncCategory::MetricScalarReadback,
                                           "ImageChannelStats::Measure", "arrayfire_aggregate_vector",
                                           "bounded_metric_readback", "how often a channel has each value");
                for (size_t v = 0; v < seen.size(); ++v) {
                    const double value = static_cast<double>(v) / 255.0;
                    sum[c] += value * seen[v];
                    squares[c] += value * value * seen[v];
                }
            }
        }
        if (progress) progress(end, total);
        if (cancel && cancel->load()) return {};
    }
    if (stats.images == 0) return stats;
    const double n = static_cast<double>(stats.images) * static_cast<double>(set.Height() * set.Width());
    if (n <= 0.0) return stats;
    for (size_t c = 0; c < channels; ++c) {
        const double mean = sum[c] / n;
        stats.mean.push_back(mean);
        stats.std_dev.push_back(std::sqrt(std::max(0.0, squares[c] / n - mean * mean)));
    }
    return stats;
}

ImageChannelStats CombineImageChannelStats(const ImageChannelStats& a, const ImageChannelStats& b) {
    // One side measured nothing: the other's figures.
    if (a.mean.empty() || a.images == 0) return b;
    if (b.mean.empty() || b.images == 0) return a;
    ImageChannelStats out;
    out.images = a.images + b.images;
    const double wa = static_cast<double>(a.images) / static_cast<double>(out.images), wb = 1.0 - wa;
    for (size_t c = 0; c < a.mean.size() && c < b.mean.size(); ++c) {
        const double mean = wa * a.mean[c] + wb * b.mean[c];
        const double squares = wa * (a.std_dev[c] * a.std_dev[c] + a.mean[c] * a.mean[c]) +
                               wb * (b.std_dev[c] * b.std_dev[c] + b.mean[c] * b.mean[c]);
        out.mean.push_back(mean);
        out.std_dev.push_back(std::sqrt(std::max(0.0, squares - mean * mean)));
    }
    return out;
}

}  // namespace cyxwiz
