#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "cyxwiz/audio_processing.h"
#include "cyxwiz/audio_crop.h"
#include "cyxwiz/audio_dsp.h"
#include "arrayfire_host_materialization.h"
#include "sequential_mono_reader.h"
#include <arrayfire.h>
#include <cmath>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>

#ifdef CYXWIZ_HAS_SNDFILE
#include <sndfile.h>
#ifdef CYXWIZ_HAS_OPENSSL
#include <openssl/evp.h>
#endif
#endif

namespace cyxwiz {

namespace dsp = audio;

// ============================================================================
// Audio Loading via libsndfile
// ============================================================================

namespace {

std::string Utf8(const std::filesystem::path& path) {
    const std::u8string text = path.u8string();
    return std::string(text.begin(), text.end());
}

#ifdef CYXWIZ_HAS_SNDFILE
struct SndfileCloser {
    void operator()(SNDFILE* file) const { sf_close(file); }
};
using Sndfile = std::unique_ptr<SNDFILE, SndfileCloser>;

// libsndfile keeps why a file did not open in one place for the whole process,
// and any other thread's open clears it: a failed open is done again alone, and
// its reason kept for the thread that asked.
std::shared_mutex opening;
thread_local std::string not_opened;

// libsndfile's error for `file` (nullptr: this thread's last open that failed),
// without the line break system errors end with.
std::string SndfileError(SNDFILE* file) {
    std::string text = file ? sf_strerror(file) : not_opened;
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) text.pop_back();
    return text;
}

Sndfile Open(const std::filesystem::path& path, int mode, SF_INFO& info) {
    const SF_INFO asked = info;
    const auto open = [&] {
        info = asked;
#ifdef _WIN32
        return Sndfile(sf_wchar_open(path.c_str(), mode, &info));
#else
        return Sndfile(sf_open(path.c_str(), mode, &info));
#endif
    };
    {
        const std::shared_lock<std::shared_mutex> with_others(opening);
        if (Sndfile file = open()) return file;
    }
    const std::unique_lock<std::shared_mutex> alone(opening);
    Sndfile file = open();
    if (!file) not_opened = sf_strerror(nullptr);
    return file;
}

Sndfile OpenForReading(const std::filesystem::path& path, SF_INFO& info) {
    info = SF_INFO{};
    return Open(path, SFM_READ, info);
}
// Decodes up to `wanted` frames from where the file is, a block at a time, and
// hands each frame's channel average to `take`. Returns the frames decoded.
template <typename Take>
int64_t DecodeMono(SNDFILE* file, const SF_INFO& info, int64_t wanted, const Take& take) {
    const auto channels = static_cast<size_t>(info.channels);
    if (wanted <= 0) return 0;
    const size_t block_frames = std::min<size_t>(std::max<size_t>(1, 65536 / channels),
                                                static_cast<size_t>(std::min<int64_t>(wanted, 65536)));
    std::vector<float> block(block_frames * channels);
    int64_t decoded = 0;
    while (decoded < wanted) {
        const sf_count_t got = sf_readf_float(
            file, block.data(), static_cast<sf_count_t>(std::min<int64_t>(static_cast<int64_t>(block_frames), wanted - decoded)));
        if (got <= 0) break;
        if (channels == 1) {
            for (sf_count_t i = 0; i < got; ++i) take(block[static_cast<size_t>(i)]);
            decoded += got;
            continue;
        }
        if (channels == 2) {
            for (size_t i = 0; i < static_cast<size_t>(got) * 2; i += 2)
                take((block[i] + block[i + 1]) * 0.5f);
            decoded += got;
            continue;
        }
        for (size_t frame = 0; frame < static_cast<size_t>(got); ++frame) {
            float sum = 0.0f;
            for (size_t c = 0; c < channels; ++c) sum += block[frame * channels + c];
            take(sum / static_cast<float>(channels));
        }
        decoded += got;
    }
    return decoded;
}

// "16-bit", "32-bit float"; empty for a format whose samples have no width.
std::string SampleFormatWord(int format) {
    switch (format & SF_FORMAT_SUBMASK) {
        case SF_FORMAT_PCM_S8:
        case SF_FORMAT_PCM_U8: return "8-bit";
        case SF_FORMAT_PCM_16: return "16-bit";
        case SF_FORMAT_PCM_24: return "24-bit";
        case SF_FORMAT_PCM_32: return "32-bit";
        case SF_FORMAT_FLOAT: return "32-bit float";
        case SF_FORMAT_DOUBLE: return "64-bit float";
        default: return {};
    }
}

float FullScale(int format) {
    switch (format & SF_FORMAT_SUBMASK) {
        case SF_FORMAT_PCM_S8:
        case SF_FORMAT_PCM_U8: return 127.0f / 128.0f;
        case SF_FORMAT_ULAW: return 32124.0f / 32768.0f;
        case SF_FORMAT_ALAW: return 32256.0f / 32768.0f;
        default: return 1.0f;
    }
}

Sndfile OpenForWriting(const std::filesystem::path& path, SF_INFO info) {
    return Open(path, SFM_WRITE, info);
}

// `samples` as 16-bit values, a block at a time; false when the file takes
// less. A sample beyond full scale is written at full scale and counted.
bool WritePcm16(SNDFILE* file, const std::vector<float>& samples, int64_t& clipped) {
    std::vector<short> block;
    for (size_t first = 0; first < samples.size(); first += block.size()) {
        block.resize(std::min<size_t>(65536, samples.size() - first));
        for (size_t i = 0; i < block.size(); ++i) {
            const float v = samples[first + i];
            if (v > 1.0f || v < -1.0f) ++clipped;
            block[i] = static_cast<short>(std::lrint(std::clamp(v * 32768.0f, -32768.0f, 32767.0f)));
        }
        const auto count = static_cast<sf_count_t>(block.size());
        if (sf_writef_short(file, block.data(), count) != count) return false;
    }
    return true;
}

// A successful codec seek can still return the wrong PCM (e.g. missing
// MP3 bit reservoir history or an Ogg page near EOF). Match a sequential
// decode exactly, discarding the prefix in bounded blocks for these codecs.
bool StartAt(SNDFILE* file, const SF_INFO& info, int64_t first) {
    if (first <= 0) return first == 0;
    const int type = info.format & SF_FORMAT_TYPEMASK;
    if (type != SF_FORMAT_MPEG && type != SF_FORMAT_OGG)
        return sf_seek(file, first, SEEK_SET) == first;
    const auto channels = static_cast<size_t>(info.channels);
    const auto frames = std::max<size_t>(1, 65536 / channels);
    std::vector<float> discard(frames * channels);
    while (first > 0) {
        const auto count = std::min<int64_t>(first, static_cast<int64_t>(frames));
        if (sf_readf_float(file, discard.data(), count) != count) return false;
        first -= count;
    }
    return true;
}

template <typename Consume>
AudioFileFacts Scan(const Sndfile& file, const SF_INFO& info, const Consume& consume) {
    AudioFileFacts facts;
    facts.sample_rate = info.samplerate;
    facts.channels = info.channels;
    double squares = 0.0;
    facts.frames = DecodeMono(file.get(), info, std::numeric_limits<int64_t>::max(),
                              [&](float v) {
                                  consume(v);
                                  squares += static_cast<double>(v) * v;
                              });
    if (facts.frames > 0) facts.rms = std::sqrt(squares / static_cast<double>(facts.frames));
    // libsndfile gives SF_COUNT_MAX for a stream that does not say its length.
    const bool states_length = info.frames != SF_COUNT_MAX && (info.format & SF_FORMAT_TYPEMASK) != SF_FORMAT_MPEG;
    if (sf_error(file.get()) != SF_ERR_NO_ERROR)
        facts.error_message = "decoding stopped after " + std::to_string(facts.frames) + " frames (" + sf_strerror(file.get()) + ")";
    else if (facts.frames == 0)
        facts.error_message = audio::kNoSamples;
    else if (states_length && info.frames != facts.frames)
        facts.error_message = "its header says " + std::to_string(info.frames) + " frames, it holds " + std::to_string(facts.frames);
    else if (!std::isfinite(facts.rms))
        facts.error_message = "it holds samples that are not finite numbers";
    if (!std::isfinite(facts.rms)) facts.rms = 0.0;
    facts.valid = facts.error_message.empty();
    return facts;
}

void FinishRead(AudioData& result, const SF_INFO& info) {
    result.sample_rate = info.samplerate;
    result.original_sample_rate = info.samplerate;
    result.channels = 1;
    result.num_samples = result.samples.size();
    result.duration_seconds = static_cast<float>(result.num_samples) / static_cast<float>(result.sample_rate);
    result.valid = true;
}

AudioData ReadOpened(const Sndfile& file, const SF_INFO& info, AudioData result,
                     int64_t first_frame, int64_t samples, int sample_rate) {
    if (!StartAt(file.get(), info, first_frame)) {
        result.error_message = "Cannot read " + result.filepath + " from frame " + std::to_string(first_frame) +
                               " (its header says " + std::to_string(info.frames) + " frames)";
        return result;
    }
    const int64_t wanted = samples < 1 ? std::numeric_limits<int64_t>::max()
                                       : dsp::ResampleInputLength(samples, info.samplerate,
                                                                  sample_rate > 0 ? sample_rate : info.samplerate);

    // Mono already has the requested layout. Decode straight into its final
    // buffer, in bounded blocks even for unknown or overstated file lengths.
    constexpr int64_t kInitialFrames = 1 << 20;
    const int64_t estimate = info.frames >= first_frame ? info.frames - first_frame : 0;
    if (samples > 0) {
        // Include the mono EOF probe in the reservation. A one-sample
        // resize at the end would otherwise copy the entire decoded clip.
        const int64_t probe = info.channels == 1 ? 1 : 0;
        const int64_t hint = std::min(estimate, kInitialFrames - probe) + probe;
        result.samples.reserve(static_cast<size_t>(std::min(hint, wanted)));
    }
    if (info.channels == 1) {
        int64_t decoded = 0;
        while (decoded < wanted) {
            auto block = std::min<int64_t>(65536, wanted - decoded);
            // Probe one frame beyond the estimate. Short clips do not need
            // a whole 64K buffer, and underreported headers cannot truncate them.
            if (decoded <= estimate && estimate - decoded < block) block = estimate - decoded + 1;
            const size_t start = result.samples.size();
            result.samples.resize(start + static_cast<size_t>(block));
            const auto got = sf_readf_float(file.get(), result.samples.data() + start, block);
            if (got < block) {
                result.samples.resize(start + static_cast<size_t>(std::max<sf_count_t>(0, got)));
                break;
            }
            decoded += got;
        }
    } else {
        DecodeMono(file.get(), info, wanted, [&](float v) { result.samples.push_back(v); });
    }
    if (sf_error(file.get()) != SF_ERR_NO_ERROR) {
        result.error_message = "Decoding " + result.filepath + " stopped after " +
                               std::to_string(result.samples.size()) + " frames (" + SndfileError(file.get()) + ")";
        result.samples.clear();
        return result;
    }
    if (result.samples.empty()) {
        result.error_message = "No audio in " + result.filepath +
                               (first_frame > 0 ? " from frame " + std::to_string(first_frame) : std::string());
        return result;
    }

    FinishRead(result, info);
    return result;
}

using audio::training::VorbisSeekIndex;
constexpr int64_t kSeekFrames = 4096;

bool SeekableVorbis(const SF_INFO& info) {
    return info.seekable && info.sections == 1 && (info.format & SF_FORMAT_TYPEMASK) == SF_FORMAT_OGG &&
           (info.format & SF_FORMAT_SUBMASK) == SF_FORMAT_VORBIS && info.frames > 0 &&
           info.frames <= std::numeric_limits<int32_t>::max();
}

bool DigestMono(const float* samples, size_t count, VorbisSeekIndex::Digest& digest) {
#ifdef CYXWIZ_HAS_OPENSSL
    unsigned int length = 0;
    return EVP_Digest(samples, count * sizeof(float), digest.data(), &length, EVP_sha256(), nullptr) == 1 &&
           length == digest.size();
#else
    (void)samples;
    (void)count;
    (void)digest;
    return false;
#endif
}

// The decoder can report a successful seek and still return a different
// Ogg page. Check every covered mono block, including both partial edges,
// before publishing any of the requested samples.
bool ReadVerifiedBlocks(SNDFILE* file, const SF_INFO& info, const VorbisSeekIndex& index,
                        audio::training::DecodedCrop& crop) {
    const auto& range = crop.range;
    const int64_t start = range.first / kSeekFrames * kSeekFrames;
    const int64_t end = range.first + range.count;
    if (index.frames != range.frames || info.frames != index.frames || info.samplerate != index.rate ||
        index.blocks.size() != static_cast<size_t>(1 + (index.frames - 1) / kSeekFrames) ||
        sf_seek(file, start, SEEK_SET) != start)
        return false;
    std::array<float, kSeekFrames> block;
    auto& samples = crop.audio.samples;
    samples.reserve(static_cast<size_t>(std::min<int64_t>(range.count, 1 << 20)));
    for (int64_t first = start; first < end; first += kSeekFrames) {
        const auto count = std::min(kSeekFrames, index.frames - first);
        size_t used = 0;
        VorbisSeekIndex::Digest digest;
        if (DecodeMono(file, info, count, [&](float v) { block[used++] = v; }) != count ||
            sf_error(file) != SF_ERR_NO_ERROR || !DigestMono(block.data(), used, digest) ||
            digest != index.blocks[static_cast<size_t>(first / kSeekFrames)])
            return false;
        const auto lo = std::max<int64_t>(0, range.first - first);
        const auto hi = std::min(count, end - first);
        samples.insert(samples.end(), block.data() + lo, block.data() + hi);
    }
    return true;
}

template <typename Consume>
AudioFileFacts ScanWithIndex(const Sndfile& file, const SF_INFO& info, const Consume& collect, size_t budget,
                             std::shared_ptr<const VorbisSeekIndex>& index) {
    if (!budget || !SeekableVorbis(info)) return Scan(file, info, collect);
    const auto blocks = static_cast<size_t>(1 + (info.frames - 1) / kSeekFrames);
    if (blocks > std::min<size_t>(budget, 1 << 20) / sizeof(VorbisSeekIndex::Digest))
        return Scan(file, info, collect);

    auto building = std::make_shared<VorbisSeekIndex>();
    building->frames = info.frames;
    building->rate = info.samplerate;
    building->blocks.resize(blocks);
    std::array<float, kSeekFrames> block;
    size_t used = 0, next = 0;
    const auto flush = [&] {
        if (next >= blocks || !DigestMono(block.data(), used, building->blocks[next])) building.reset();
        ++next;
        used = 0;
    };
    const auto facts = Scan(file, info, [&](float v) {
        collect(v);
        if (building) {
            block[used++] = v;
            if (used == block.size()) flush();
        }
    });
    if (building && used) flush();
    if (building && facts.valid && facts.frames == info.frames && next == blocks) index = std::move(building);
    return facts;
}

// A name beside `target` that no other write uses.
std::filesystem::path TemporaryBeside(const std::filesystem::path& target) {
    static std::atomic<unsigned> count{0};
    std::filesystem::path temporary = target;
    temporary += "." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "." +
                 std::to_string(++count) + ".tmp";
    return temporary;
}
#endif  // CYXWIZ_HAS_SNDFILE

}  // namespace

struct audio::SequentialMonoReader::State {
#ifdef CYXWIZ_HAS_SNDFILE
    SF_INFO info{};
    Sndfile file;
    int64_t remaining = 0;
    std::string name;
#endif
};

audio::SequentialMonoReader::SequentialMonoReader(const std::filesystem::path& path, const AudioFileFacts& facts)
    : state_(std::make_unique<State>()) {
#ifdef CYXWIZ_HAS_SNDFILE
    auto& s = *state_;
    s.name = Utf8(path);
    s.file = OpenForReading(path, s.info);
    if (!s.file) throw std::runtime_error("Cannot open " + s.name + ": " + SndfileError(nullptr));
    if (!facts.valid || facts.frames <= 0 || facts.sample_rate <= 0 || facts.channels <= 0 ||
        s.info.channels != facts.channels || s.info.samplerate != facts.sample_rate)
        throw std::runtime_error("Audio format changed since verification: " + s.name);
    s.remaining = facts.frames;
#else
    (void)path;
    (void)facts;
    throw std::runtime_error("Reading audio files requires libsndfile (not available in this build)");
#endif
}

audio::SequentialMonoReader::~SequentialMonoReader() = default;

void audio::SequentialMonoReader::Read(std::span<float> output) {
#ifdef CYXWIZ_HAS_SNDFILE
    auto& s = *state_;
    if (output.empty()) return;
    if (output.size() > static_cast<uint64_t>(s.remaining))
        throw std::out_of_range("Audio read exceeds verified length: " + s.name);
    const auto wanted = static_cast<int64_t>(output.size());
    float* next = output.data();
    const auto got = DecodeMono(s.file.get(), s.info, wanted, [&](float v) { *next++ = v; });
    s.remaining -= got;
    const bool extra = s.remaining == 0 && DecodeMono(s.file.get(), s.info, 1, [](float) {}) != 0;
    if (sf_error(s.file.get()) != SF_ERR_NO_ERROR)
        throw std::runtime_error("Cannot decode " + s.name + ": " + SndfileError(s.file.get()));
    if (got != wanted || extra)
        throw std::runtime_error("Audio length changed since verification: " + s.name);
#else
    (void)output;
    throw std::runtime_error("Reading audio files requires libsndfile (not available in this build)");
#endif
}

namespace {

#ifdef CYXWIZ_HAS_SNDFILE
// What `scan` says of the opened file, or why it cannot be opened.
template <typename ScanFile>
AudioFileFacts CheckOpened(const std::filesystem::path& path, const ScanFile& scan) {
    AudioFileFacts facts;
    std::error_code size_error;
    if (std::filesystem::file_size(path, size_error) == 0 && !size_error) {
        facts.error_message = audio::kNoBytes;
        return facts;
    }
    SF_INFO info;
    const Sndfile file = OpenForReading(path, info);
    if (!file) {
        facts.error_message = "the file cannot be opened as audio (" + SndfileError(nullptr) + ")";
        return facts;
    }
    return scan(file, info);
}
#endif

}  // namespace

AudioFileFacts AudioProcessing::CheckAudio(const std::filesystem::path& filepath) {
#ifdef CYXWIZ_HAS_SNDFILE
    return CheckOpened(filepath, [](const Sndfile& file, const SF_INFO& info) { return Scan(file, info, [](float) {}); });
#else
    (void)filepath;
    AudioFileFacts facts;
    facts.error_message = "reading audio files requires libsndfile (not available in this build)";
    return facts;
#endif  // CYXWIZ_HAS_SNDFILE
}

AudioFileFacts audio::CheckAudio(const std::filesystem::path& path, const std::function<void(const AudioFileStart&)>& start,
                                 const std::function<void(std::span<const float>)>& hear) {
#ifdef CYXWIZ_HAS_SNDFILE
    return CheckOpened(path, [&](const Sndfile& file, const SF_INFO& info) {
        start({info.samplerate, info.channels, info.frames == SF_COUNT_MAX || info.frames < 0 ? -1 : info.frames,
               FullScale(info.format)});
        std::array<float, 4096> block;
        size_t used = 0;
        const AudioFileFacts facts = Scan(file, info, [&](float v) {
            block[used++] = v;
            if (used < block.size()) return;
            hear(block);
            used = 0;
        });
        if (used > 0) hear(std::span<const float>(block.data(), used));
        return facts;
    });
#else
    (void)start;
    (void)hear;
    return AudioProcessing::CheckAudio(path);
#endif  // CYXWIZ_HAS_SNDFILE
}

AudioFileHeader AudioProcessing::ReadAudioHeader(const std::filesystem::path& filepath) {
    AudioFileHeader header;
#ifdef CYXWIZ_HAS_SNDFILE
    SF_INFO info;
    const Sndfile file = OpenForReading(filepath, info);
    if (!file) {
        header.error_message = "the file cannot be opened as audio (" + SndfileError(nullptr) + ")";
        return header;
    }
    header.sample_rate = info.samplerate;
    header.channels = info.channels;
    // libsndfile gives SF_COUNT_MAX for a stream that does not say its length.
    header.frames = info.frames == SF_COUNT_MAX || info.frames < 0 ? -1 : info.frames;
    header.sample_format = SampleFormatWord(info.format);
    header.valid = true;
#else
    (void)filepath;
    header.error_message = "reading audio files requires libsndfile (not available in this build)";
#endif  // CYXWIZ_HAS_SNDFILE
    return header;
}

AudioData audio::training::ReadCrop(const std::filesystem::path& path, const CropRequest& crop,
                                    SourceRange& range) {
    range = {};
    AudioData data;
    data.filepath = Utf8(path);
#ifdef CYXWIZ_HAS_SNDFILE
    SF_INFO info;
    const Sndfile file = OpenForReading(path, info);
    if (!file) {
        data.error_message = "Cannot open audio file: " + data.filepath + " (" + SndfileError(nullptr) + ")";
        return data;
    }
    const auto hz = info.samplerate;
    const bool known = info.frames > 0 && info.frames != SF_COUNT_MAX;
    if (known && !SampleFormatWord(info.format).empty()) {
        // PCM and FLAC can seek on the same handle used for the header.
        range = crop.Range(info.frames, hz);
        return ReadOpened(file, info, std::move(data), range.first, range.count, hz);
    }

    // A compressed stream may only have an estimated frame count. During
    // the existing full validation scan, retain just the anticipated range.
    // Never trust that estimate to reserve a whole file or choose a draw.
    if (known && info.frames <= std::numeric_limits<int32_t>::max()) {
        range = crop.Range(info.frames, hz);
        data.samples.reserve(static_cast<size_t>(std::min<int64_t>(range.count, 1 << 20)));
    }
    int64_t position = 0;
    const auto facts = Scan(file, info, [&](float v) {
        if (position >= range.first && position < range.first + range.count) data.samples.push_back(v);
        ++position;
    });
    if (!facts.valid) {
        data.samples.clear();
        data.error_message = data.filepath + ": " + facts.error_message;
        return data;
    }
    if (range.frames != facts.frames) {
        // Unknown or inaccurate length. Redraw from the verified length
        // and decode from the start to preserve codec history.
        range = crop.Range(facts.frames, hz);
        return AudioProcessing::ReadAudio(path, range.first, range.count, hz);
    }
    FinishRead(data, info);
#else
    (void)crop;
    data.error_message = "Reading audio files requires libsndfile (not available in this build)";
#endif
    return data;
}

std::vector<audio::training::DecodedCrop> audio::training::ReadCrops(
    const std::filesystem::path& path, const std::vector<CropRequest>& crops, int64_t verified_frames) {
    std::shared_ptr<const VorbisSeekIndex> unused;
    return ReadCachedCrops(path, crops, verified_frames, 0, unused);
}

std::vector<audio::training::DecodedCrop> audio::training::ReadCachedCrops(
    const std::filesystem::path& path, const std::vector<CropRequest>& crops, int64_t verified_frames,
    size_t max_index_bytes, std::shared_ptr<const VorbisSeekIndex>& index, bool* used_seek) {
    if (used_seek) *used_seek = false;
    if (!verified_frames) index.reset();
    if (crops.empty()) return {};
    if (verified_frames < 0) throw std::invalid_argument("Negative verified recording length");
#ifdef CYXWIZ_HAS_SNDFILE
    SF_INFO info;
    Sndfile file = OpenForReading(path, info);
    const auto name = Utf8(path);
    if (!file) throw std::invalid_argument("Cannot open " + name + ": " + SndfileError(nullptr));
    const auto hz = info.samplerate;
    std::vector<DecodedCrop> result(crops.size());
    if (info.frames > 0 && info.frames != SF_COUNT_MAX && !SampleFormatWord(info.format).empty()) {
        // PCM and FLAC have accurate seeks. Avoid streaming a long gap.
        for (size_t i = 0; i < crops.size(); ++i) {
            auto& [range, clip] = result[i];
            range = crops[i].Range(info.frames, hz);
            if (i && !range.first && sf_seek(file.get(), 0, SEEK_SET) != 0)
                throw std::invalid_argument("Cannot rewind " + name);
            AudioData data;
            data.filepath = name;
            clip = ReadOpened(file, info, std::move(data), range.first, range.count, hz);
            if (!clip.valid) throw std::invalid_argument(clip.error_message);
            if (static_cast<int64_t>(clip.samples.size()) != range.count)
                throw std::invalid_argument("Incorrect audio range in " + name);
        }
        return result;
    }

    // Keep the public row order. Walk source intervals in start order, so
    // gaps cost only a decoder pass and overlaps feed every requesting row.
    const int64_t frames = verified_frames ? verified_frames : info.frames;
    std::vector<size_t> order;
    int64_t end = 0;
    if (frames > 0 && frames <= std::numeric_limits<int32_t>::max()) {
        order.reserve(crops.size());
        for (size_t i = 0; i < crops.size(); ++i) {
            auto& [range, clip] = result[i];
            range = crops[i].Range(frames, hz);
            clip.filepath = name;
            end = std::max(end, range.first + range.count);
            order.push_back(i);
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return result[a].range.first < result[b].range.first;
        });
    }
    size_t next = 0;
    std::vector<size_t> active;
    int64_t position = 0;
    const auto collect = [&](float v) {
        while (next < order.size() && result[order[next]].range.first == position) {
            const auto i = order[next++];
            const auto hint = std::min<int64_t>(result[i].range.count, 65536);
            result[i].audio.samples.reserve(static_cast<size_t>(hint));
            active.push_back(i);
        }
        // Retire short crops even when nested in much longer ones. Each
        // visit to this loop contributes exactly one requested sample.
        for (size_t j = 0; j < active.size();) {
            auto& [range, clip] = result[active[j]];
            clip.samples.push_back(v);
            if (position + 1 == range.first + range.count) {
                active[j] = active.back();
                active.pop_back();
            } else {
                ++j;
            }
        }
        ++position;
    };
    if (!verified_frames) {
        const auto facts = ScanWithIndex(file, info, collect, max_index_bytes, index);
        if (!facts.valid) throw std::invalid_argument(name + ": " + facts.error_message);
        if (facts.frames != frames) {
            // Unknown duration or a bad VBR estimate. Discard provisional
            // samples before replaying all draws with the measured length.
            file.reset();
            result.clear();
            return ReadCrops(path, crops, facts.frames);
        }
    } else {
        if (order.empty()) throw std::overflow_error("Recording exceeds the window index range");
        if (index && crops.size() == 1 && result.front().range.first >= 4 * kSeekFrames && SeekableVorbis(info)) {
            auto& item = result.front();
            if (ReadVerifiedBlocks(file.get(), info, *index, item)) {
                if (used_seek) *used_seek = true;
            } else {
                file.reset();
                item.audio = AudioProcessing::ReadAudio(path, item.range.first, item.range.count, hz);
                if (!item.audio.valid) throw std::invalid_argument(item.audio.error_message);
            }
        } else if (DecodeMono(file.get(), info, end, collect) != end || sf_error(file.get()) != SF_ERR_NO_ERROR)
            throw std::invalid_argument("Cannot decode requested audio ranges in " + name);
    }
    for (auto& [range, clip] : result) {
        if (static_cast<int64_t>(clip.samples.size()) != range.count)
            throw std::invalid_argument("Incorrect audio range in " + name);
        FinishRead(clip, info);
    }
    return result;
#else
    (void)path;
    (void)max_index_bytes;
    throw std::invalid_argument("Reading audio files requires libsndfile (not available in this build)");
#endif
}

AudioData AudioProcessing::ReadAudio(const std::filesystem::path& filepath, int64_t first_frame,
                                     int64_t samples, int sample_rate) {
    AudioData result;
    result.filepath = Utf8(filepath);
#ifdef CYXWIZ_HAS_SNDFILE
    SF_INFO info;
    const Sndfile file = OpenForReading(filepath, info);
    if (!file) {
        result.error_message = "Cannot open audio file: " + result.filepath + " (" + SndfileError(nullptr) + ")";
        return result;
    }
    return ReadOpened(file, info, std::move(result), first_frame, samples, sample_rate);
#else
    result.error_message = "Reading audio files requires libsndfile (not available in this build)";
    (void)first_frame;
    (void)samples;
    (void)sample_rate;
#endif  // CYXWIZ_HAS_SNDFILE
    return result;
}

AudioData AudioProcessing::LoadAudio(const std::filesystem::path& filepath, int target_sr) {
    AudioData audio = ReadAudio(filepath);
    return audio.valid && target_sr > 0 ? Resample(audio, target_sr) : audio;
}

AudioWriteResult AudioProcessing::WriteAudioFile(const std::filesystem::path& filepath,
                                                 const std::vector<float>& samples, int sample_rate,
                                                 WavFormat format) {
    AudioWriteResult result;
#ifdef CYXWIZ_HAS_SNDFILE
    const std::string cannot = "Cannot write audio file: " + Utf8(filepath) + " (";
    const size_t sample_bytes = format == WavFormat::Pcm16 ? 2 : 4;
    if (samples.empty()) {
        result.error_message = cannot + "there are no samples)";
        return result;
    }
    if (sample_rate < 1) {
        result.error_message = cannot + "the sample rate must be at least 1 Hz, not " +
                               std::to_string(sample_rate) + ")";
        return result;
    }
    // A WAV file counts its bytes in 32 bits, its header's among them.
    if (samples.size() > (std::numeric_limits<uint32_t>::max() - 1024) / sample_bytes) {
        result.error_message = cannot + std::to_string(samples.size()) + " samples are more than a WAV file holds)";
        return result;
    }
    const auto bad = std::find_if(samples.begin(), samples.end(), [](float v) { return !std::isfinite(v); });
    if (bad != samples.end()) {
        result.error_message =
            cannot + "sample " + std::to_string(bad - samples.begin()) + " is not a finite number)";
        return result;
    }

    const std::filesystem::path temporary = TemporaryBeside(filepath);
    std::error_code error;
    const auto fail = [&](const std::string& why) {
        std::filesystem::remove(temporary, error);
        result.clipped = 0;
        result.error_message = cannot + why + ")";
        return result;
    };
    SF_INFO info{};
    info.samplerate = sample_rate;
    info.channels = 1;
    info.format = SF_FORMAT_WAV | (format == WavFormat::Pcm16 ? SF_FORMAT_PCM_16 : SF_FORMAT_FLOAT);
    Sndfile file = OpenForWriting(temporary, info);
    if (!file) return fail(SndfileError(nullptr));
    bool written = false;
    if (format == WavFormat::Pcm16) {
        written = WritePcm16(file.get(), samples, result.clipped);
    } else {
        // Without the PEAK chunk, which holds the time: the same sound gives the same file.
        sf_command(file.get(), SFC_SET_ADD_PEAK_CHUNK, nullptr, SF_FALSE);
        const auto count = static_cast<sf_count_t>(samples.size());
        written = sf_writef_float(file.get(), samples.data(), count) == count;
    }
    const std::string why = SndfileError(file.get());
    if (sf_close(file.release()) != 0 || !written) return fail(written ? "the file could not be finished" : why);
    std::filesystem::rename(temporary, filepath, error);
    if (error) return fail(std::string(error.message()));
    result.valid = true;
#else
    (void)filepath;
    (void)samples;
    (void)sample_rate;
    (void)format;
    result.error_message = "Writing audio files requires libsndfile (not available in this build)";
#endif  // CYXWIZ_HAS_SNDFILE
    return result;
}

// ============================================================================
// Features: the DSP core on the ArrayFire device the calling thread is on
// ============================================================================

namespace {

dsp::AudioFeatureSpec SpecOf(const SpectrogramConfig& config, int sample_rate) {
    dsp::AudioFeatureSpec spec;
    spec.sample_rate = sample_rate;
    spec.n_fft = config.n_fft;
    spec.win_length = std::max(config.win_length, 0);  // 0: n_fft
    spec.hop_length = std::max(config.hop_length, 0);  // 0: half the window
    spec.window = static_cast<dsp::WindowType>(config.window_type);
    spec.center = config.center;
    spec.power = 1.0f;
    return spec;
}

// Mel energies as ln(max(mel, 1e-10)).
dsp::AudioFeatureSpec SpecOf(const MelConfig& config, int sample_rate) {
    dsp::AudioFeatureSpec spec = SpecOf(static_cast<const SpectrogramConfig&>(config), sample_rate);
    spec.n_mels = config.n_mels;
    spec.f_min = config.fmin;
    spec.f_max = config.fmax;
    spec.scale = dsp::FeatureScale::Log;
    spec.floor = 1e-10f;
    return spec;
}

// `compute` ((samples, 1) -> (rows, frames)) on the clip, read back as
// [rows, frames]; `what` names it in an error.
AudioFeatures ComputeFeatures(const AudioData& audio, const dsp::AudioFeatureSpec& spec, const char* what,
                              af::array (*compute)(const af::array&, const dsp::AudioFeatureSpec&)) {
    AudioFeatures out;
    if (!audio.valid || audio.samples.empty()) {
        out.error_message = "Invalid audio data";
        return out;
    }
    try {
        const af::array clip(static_cast<dim_t>(audio.samples.size()), audio.samples.data());
        af::array row_major = af::transpose(compute(clip, spec));
        row_major.eval();
        out.data.resize(static_cast<size_t>(row_major.elements()));
        MaterializeArrayFireToHost(row_major, out.data.data(), ArrayFireHostSyncCategory::OutputMaterialization,
                                   "AudioProcessing features", "row_major_rows_by_frames");
        out.rows = static_cast<int>(row_major.dims(1));
        out.cols = static_cast<int>(row_major.dims(0));
        out.valid = true;
    } catch (const std::invalid_argument& e) {
        out.error_message = e.what();
    } catch (const af::exception& e) {
        out.error_message = std::string(what) + " failed on the ArrayFire device: " + e.what();
    }
    return out;
}

}  // namespace

AudioFeatures AudioProcessing::ComputeSpectrogram(const AudioData& audio, const SpectrogramConfig& config) {
    return ComputeFeatures(audio, SpecOf(config, audio.sample_rate), "The spectrogram", dsp::Spectrogram);
}

AudioFeatures AudioProcessing::ComputeMelSpectrogram(const AudioData& audio, const MelConfig& config) {
    return ComputeFeatures(audio, SpecOf(config, audio.sample_rate), "The mel spectrogram", dsp::MelSpectrogram);
}

AudioFeatures AudioProcessing::ComputeMFCC(const AudioData& audio, const MFCCConfig& config) {
    dsp::AudioFeatureSpec spec = SpecOf(static_cast<const MelConfig&>(config), audio.sample_rate);
    spec.n_mfcc = config.n_mfcc;
    return ComputeFeatures(audio, spec, "MFCC", dsp::Mfcc);
}

// ============================================================================
// Augmentation
// ============================================================================

AudioData AudioProcessing::AddNoise(const AudioData& audio, float snr_db, uint32_t seed) {
    AudioData result = audio;
    if (!audio.valid || audio.samples.empty()) return result;
    // The core's: dsp::AddNoise with dsp::CounterNormal's noise, keyed by the seed.
    try {
        const auto samples = static_cast<dim_t>(audio.samples.size());
        const af::array clip(samples, audio.samples.data());
        const unsigned long long key = seed;
        const int length = static_cast<int>(audio.samples.size());
        af::array noisy = dsp::AddNoise(clip, dsp::CounterNormal(samples, af::array(1, &key)), af::array(1, &snr_db),
                                        af::array(1, &length));
        noisy.eval();
        MaterializeArrayFireToHost(noisy, result.samples.data(), ArrayFireHostSyncCategory::OutputMaterialization,
                                   "AudioProcessing noise", "samples");
    } catch (const std::exception& e) {
        result.valid = false;
        result.error_message = std::string("Adding noise failed: ") + e.what();
    }
    return result;
}

// ============================================================================
// Utility
// ============================================================================

AudioData AudioProcessing::Resample(const AudioData& audio, int target_sr) {
    if (!audio.valid || target_sr == audio.sample_rate) return audio;

    // The DSP core's band-limited resampler (torchaudio's), on the device the
    // calling thread is on.
    AudioData result;
    result.filepath = audio.filepath;
    try {
        const af::array samples(static_cast<dim_t>(audio.samples.size()), audio.samples.data());
        af::array resampled = dsp::Resample(samples, audio.sample_rate, target_sr);
        resampled.eval();
        result.samples.resize(static_cast<size_t>(resampled.elements()));
        MaterializeArrayFireToHost(resampled, result.samples.data(), ArrayFireHostSyncCategory::OutputMaterialization,
                                   "AudioProcessing::Resample", "samples");
    } catch (const std::invalid_argument& e) {
        result.error_message = e.what();
        return result;
    } catch (const af::exception& e) {
        result.error_message = std::string("Resampling failed on the ArrayFire device: ") + e.what();
        return result;
    }
    result.sample_rate = target_sr;
    result.original_sample_rate = audio.original_sample_rate;
    result.channels = 1;
    result.num_samples = result.samples.size();
    result.duration_seconds = static_cast<float>(result.num_samples) / static_cast<float>(target_sr);
    result.valid = true;
    return result;
}

AudioData AudioProcessing::Normalize(const AudioData& audio) {
    if (!audio.valid) return audio;
    AudioData result = audio;

    float max_val = 0.0f;
    for (float s : result.samples) max_val = std::max(max_val, std::abs(s));

    if (max_val > 0.0f) {
        float scale = 1.0f / max_val;
        for (float& s : result.samples) s *= scale;
    }

    return result;
}

AudioData AudioProcessing::TrimSilence(const AudioData& audio, float threshold_db) {
    if (!audio.valid) return audio;

    float peak = 0.0f;
    for (float s : audio.samples) peak = std::max(peak, std::abs(s));
    if (peak == 0.0f) return audio;

    float threshold = peak * std::pow(10.0f, threshold_db / 20.0f);

    size_t start = 0, end = audio.num_samples;
    for (size_t i = 0; i < audio.num_samples; i++) {
        if (std::abs(audio.samples[i]) > threshold) { start = i; break; }
    }
    for (size_t i = audio.num_samples; i > 0; i--) {
        if (std::abs(audio.samples[i - 1]) > threshold) { end = i; break; }
    }

    if (start >= end) return audio;

    AudioData result;
    result.samples.assign(audio.samples.begin() + start, audio.samples.begin() + end);
    result.sample_rate = audio.sample_rate;
    result.original_sample_rate = audio.original_sample_rate;
    result.channels = 1;
    result.num_samples = result.samples.size();
    result.duration_seconds = static_cast<float>(result.num_samples) / result.sample_rate;
    result.filepath = audio.filepath;
    result.valid = true;
    return result;
}

} // namespace cyxwiz
