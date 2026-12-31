#include "waveform_batch.h"

#include "algorithms/arrayfire_host_materialization.h"
#include "algorithms/sequential_mono_reader.h"
#include "batch_uploads.h"
#include "path_text.h"

#include <cyxwiz/audio_dsp.h>

#include <arrayfire.h>

#include <algorithm>
#include <limits>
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

// Column c of `clips` (samples, clips) from its sample skips[c], `length`
// samples, zeros past its end.
af::array FitLengthAfter(const af::array& clips, const std::vector<int32_t>& skips, dim_t length) {
    const dim_t rows = clips.dims(0), count = clips.dims(1);
    if (static_cast<double>(rows) * static_cast<double>(count) >= 2147483647.0)
        throw std::invalid_argument("waveform batch: a group of " + std::to_string(count) + " clips of " +
                                    std::to_string(rows) + " samples is too large to index");
    const af::array from = af::range(af::dim4(length, count), 0, s32) +
                           af::tile(af::array(1, count, skips.data()), static_cast<unsigned>(length));
    const af::array inside = from < static_cast<int>(rows);
    // Mask before adding the column offset. Even a padded lane must
    // stay within the signed index range while the kernel evaluates it.
    const af::array local = af::select(inside, from, 0.0).as(s32);
    const af::array index = local + af::range(af::dim4(length, count), 1, s32) * static_cast<int>(rows);
    const af::array taken = af::moddims(af::lookup(af::flat(clips), af::flat(index)), length, count);
    return af::select(inside, taken, 0.0);
}

}  // namespace

WaveformBatch MakeWaveformBatch(const char* batcher, const std::vector<AudioData>& clips,
                                std::vector<int64_t> row_ids, int sample_rate, int64_t samples,
                                const std::vector<int64_t>& skips) {
    if (clips.empty() || row_ids.size() != clips.size() || samples < 1)
        throw std::invalid_argument("waveform batch: needs clips, a row id for each and a length of at least 1 sample");
    if (!skips.empty() && skips.size() != clips.size())
        throw std::invalid_argument("waveform batch: one skip is needed for each clip");
    const auto skip_of = [&](size_t i) { return skips.empty() ? int64_t{0} : skips[i]; };
    const size_t count = clips.size();
    constexpr auto limit = std::numeric_limits<int32_t>::max();
    if (count > static_cast<size_t>(limit) || samples > limit / static_cast<int64_t>(count))
        throw std::overflow_error("waveform batch: output exceeds the device index range");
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
        if (skip_of(i) > limit - (samples - 1))
            throw std::overflow_error("waveform batch: offset exceeds the device index range");
        const int64_t resampled = audio::ResampledLength(read, clips[i].sample_rate, sample_rate);
        if (skip_of(i) < 0 || skip_of(i) >= resampled || (skip_of(i) > 0 && clips[i].sample_rate == sample_rate))
            throw std::invalid_argument("waveform batch: '" + clips[i].filepath + "' cannot leave out " +
                                        std::to_string(skip_of(i)) + " of its " + std::to_string(resampled) + " samples");
        lengths[i] = static_cast<int32_t>(std::min(samples, resampled - skip_of(i)));
        by_rate[clips[i].sample_rate].push_back(static_cast<int32_t>(i));
        longest = std::max(longest, read);
    }
    // A plain host tensor: it goes up when a device computation reads it.
    batch.lengths = Tensor({count}, lengths.data(), DataType::Int32);

    const bool at_rate = by_rate.size() == 1 && by_rate.begin()->first == sample_rate;
    const auto row = static_cast<size_t>(at_rate ? samples : longest);
    if (row > static_cast<size_t>(limit) / count)
        throw std::overflow_error("waveform batch: input exceeds the device index range");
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
        std::vector<int32_t> group_skips;
        for (const int32_t i : members) group_skips.push_back(static_cast<int32_t>(skip_of(static_cast<size_t>(i))));
        group = audio::Resample(group, rate, sample_rate);
        group = std::any_of(group_skips.begin(), group_skips.end(), [](int32_t s) { return s > 0; })
                    ? FitLengthAfter(group, group_skips, T)
                    : FitLength(group, T);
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

AudioData ReadClipWindow(const std::filesystem::path& file, int file_rate, int64_t first, int64_t samples,
                         int sample_rate, int64_t& skip) {
    const audio::ResampleWindow at = audio::ResampleWindowOf(first, file_rate, sample_rate);
    skip = at.skip;
    return AudioProcessing::ReadAudio(file, at.input_first, samples > 0 ? at.skip + samples : 0, sample_rate);
}

std::vector<float> ReadWholeRecording(const char* reader, const std::filesystem::path& file, const AudioFileFacts& facts,
                                      int sample_rate, const std::function<bool(int done, int count)>& go_on) {
    const std::string name = "'" + PathText(file.filename()) + "'";
    if (!facts.valid) throw std::runtime_error("Cannot read " + name + ": " + facts.error_message);
    if (const std::string error = audio::ValidateResample(facts.sample_rate, sample_rate); !error.empty())
        throw std::runtime_error("Cannot read " + name + " at " + std::to_string(sample_rate) + " Hz: " + error);
    const int64_t all = audio::ResampledLength(facts.frames, facts.sample_rate, sample_rate);
    if (facts.frames < 1 || all < 1) throw std::runtime_error("Empty recording: " + name);
    const int64_t minute = int64_t{60} * sample_rate;
    const int64_t chunks = 1 + (all - 1) / minute;
    std::vector<float> sound;
    if (chunks > std::numeric_limits<int>::max() || static_cast<uint64_t>(all) > sound.max_size())
        throw std::overflow_error("Recording too long to read: " + name);
    const auto minutes = static_cast<int>(chunks);
    if (go_on && !go_on(0, minutes)) return {};

    audio::SequentialMonoReader stream(file, facts);
    sound.reserve(static_cast<size_t>(all));
    std::vector<float> input;
    int64_t input_first = 0;
    for (int done = 0; done < minutes; ++done) {
        if (done > 0 && go_on && !go_on(done, minutes)) return {};
        const int64_t first = done * minute, samples = std::min(minute, all - first);
        const auto offset = sound.size();
        sound.resize(offset + static_cast<size_t>(samples));
        if (facts.sample_rate == sample_rate) {
            stream.Read(std::span<float>(sound).subspan(offset));
            continue;
        }

        // Keep the filter's overlap, including the left context needed for
        // phase alignment. Never reopen the file or seek back into a codec.
        const auto window = audio::ResampleWindowOf(first, facts.sample_rate, sample_rate);
        const auto wanted = std::min(facts.frames - window.input_first,
            audio::ResampleInputLength(window.skip + samples, facts.sample_rate, sample_rate));
        const auto discard = window.input_first - input_first;
        if (discard < 0 || discard > static_cast<int64_t>(input.size()) ||
            wanted < 1 || wanted > std::numeric_limits<int32_t>::max() ||
            window.skip + samples > std::numeric_limits<int32_t>::max())
            throw std::runtime_error("Invalid resampling window for " + name);
        input.erase(input.begin(), input.begin() + static_cast<std::ptrdiff_t>(discard));
        input_first = window.input_first;
        const size_t kept = input.size();
        if (kept > static_cast<size_t>(wanted)) throw std::runtime_error("Invalid resampling overlap for " + name);
        input.resize(static_cast<size_t>(wanted));
        stream.Read(std::span<float>(input).subspan(kept));

        const af::array uploaded(static_cast<dim_t>(input.size()), input.data());
        RecordBatchUpload(reader, "waveforms", BatchUploadReason::Batch, {1, input.size()}, DataType::Float32);
        const auto resampled = audio::Resample(uploaded, facts.sample_rate, sample_rate);
        const af::array part = resampled(af::seq(static_cast<double>(window.skip),
                                                static_cast<double>(window.skip + samples - 1)));
        MaterializeArrayFireToHost(part, sound.data() + offset, ArrayFireHostSyncCategory::OutputMaterialization,
                                   "ReadWholeRecording", "mono_samples", "resampled_recording", reader);
    }
    return sound;
}

}  // namespace cyxwiz
