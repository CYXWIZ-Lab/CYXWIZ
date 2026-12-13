#include "waveform_batch.h"

#include "batch_uploads.h"

#include <cyxwiz/audio_dsp.h>

#include <arrayfire.h>

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace cyxwiz {

namespace {

// (samples, clips) cut or zero-padded to `length` samples.
af::array FitLength(const af::array& clips, dim_t length) {
    if (clips.dims(0) == length) return clips;
    if (clips.dims(0) > length) return clips(af::seq(0, static_cast<double>(length - 1)), af::span);
    return af::join(0, clips, af::constant(0.0f, length - clips.dims(0), clips.dims(1), f32));
}

}  // namespace

WaveformBatch MakeWaveformBatch(const char* batcher, const std::vector<AudioData>& clips,
                                std::vector<int64_t> row_ids, int sample_rate, int64_t samples) {
    if (clips.empty() || row_ids.size() != clips.size() || samples < 1)
        throw std::invalid_argument("waveform batch: needs clips, a row id for each and a length of at least 1 sample");
    const size_t count = clips.size();
    WaveformBatch batch;
    batch.sample_rate = sample_rate;
    batch.row_ids = std::move(row_ids);

    std::vector<int32_t> lengths(count);
    std::map<int, std::vector<int32_t>> by_rate;  // file rate -> the batch's clips at it
    int64_t longest = 0;                          // samples a clip gives before resampling
    for (size_t i = 0; i < count; ++i) {
        if (clips[i].samples.empty())
            throw std::invalid_argument("waveform batch: '" + clips[i].filepath + "' holds no samples");
        const auto read = static_cast<int64_t>(clips[i].samples.size());
        lengths[i] = static_cast<int32_t>(
            std::min(samples, audio::ResampledLength(read, clips[i].sample_rate, sample_rate)));
        by_rate[clips[i].sample_rate].push_back(static_cast<int32_t>(i));
        longest = std::max(longest, read);
    }
    // A plain host tensor: it goes up when a device computation reads it.
    batch.lengths = Tensor({count}, lengths.data(), DataType::Int32);

    const bool at_rate = by_rate.size() == 1 && by_rate.begin()->first == sample_rate;
    const auto row = static_cast<size_t>(at_rate ? samples : longest);
    std::vector<float> host(count * row, 0.0f);
    for (size_t i = 0; i < count; ++i)
        std::copy_n(clips[i].samples.data(), std::min(row, clips[i].samples.size()), host.data() + i * row);
    if (at_rate) {
        batch.waveform = HostBatchTensor(batcher, "waveforms", {count, row}, host.data());
        return batch;
    }

    const auto B = static_cast<dim_t>(count);
    const auto T = static_cast<dim_t>(samples);
    const af::array uploaded(static_cast<dim_t>(row), B, host.data());
    RecordBatchUpload(batcher, "waveforms", BatchUploadReason::Batch, {count, row}, DataType::Float32);
    af::array waves;
    std::vector<int32_t> position(count);  // where each clip is after the groups are joined
    int32_t placed = 0;
    for (const auto& [rate, members] : by_rate) {
        int64_t read = 0;
        for (const int32_t i : members) {
            read = std::max(read, static_cast<int64_t>(clips[static_cast<size_t>(i)].samples.size()));
            position[static_cast<size_t>(i)] = placed++;
        }
        af::array group = by_rate.size() == 1
                              ? uploaded
                              : af::lookup(uploaded, af::array(static_cast<dim_t>(members.size()), members.data()), 1);
        if (read < group.dims(0)) group = group(af::seq(0, static_cast<double>(read - 1)), af::span);
        group = FitLength(audio::Resample(group, rate, sample_rate), T);
        waves = waves.isempty() ? group : af::join(1, waves, group);
        waves.eval();
    }
    if (by_rate.size() > 1) waves = af::lookup(waves, af::array(B, position.data()), 1);
    // A clip ends at its own length: a longer batchmate's padding put the
    // filter's tail after it.
    const af::array ends(1, B, lengths.data());
    waves = af::select(af::range(af::dim4(T, B), 0, s32) < af::tile(ends, static_cast<unsigned>(T)), waves, 0.0);
    batch.waveform = Tensor::FromRowMajorFlatArray(af::flat(waves), {count, static_cast<size_t>(samples)});
    return batch;
}

}  // namespace cyxwiz
