#include "audio_features.h"

#include "audio_clip_policy.h"
#include "node_value_reader.h"

#include <arrayfire.h>
#include <cyxwiz/audio_training_draws.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string_view>

namespace cyxwiz {

namespace {

using NodeReader = NodeValueReader;

void ReadStftFrames(NodeReader& read, audio::AudioFeatureSpec& spec) {
    read.Whole("n_fft", 2, spec.n_fft);
    read.Whole("win_length", 0, spec.win_length);
    read.Whole("hop_length", 0, spec.hop_length);
    read.Choice("window", kAudioWindowWords, spec.window);
    read.Flag("center", spec.center);
}

std::string ReadKaldiNode(NodeReader read, AudioFeatureOptions& options) {
    audio::KaldiFbankSpec& kaldi = options.kaldi;
    read.Real("frame_length_ms", kaldi.frame_length_ms);
    read.Real("frame_shift_ms", kaldi.frame_shift_ms);
    read.Choice("window", kAudioKaldiWindowWords, kaldi.window);
    read.Real("preemphasis", kaldi.preemphasis);
    read.Flag("remove_dc_offset", kaldi.remove_dc_offset);
    read.Flag("snip_edges", kaldi.snip_edges);
    read.Flag("round_to_power_of_two", kaldi.round_to_power_of_two);
    read.Whole("n_mels", 4, kaldi.n_mels);
    read.Real("fmin", kaldi.f_min);
    read.Real("fmax", kaldi.f_max);
    constexpr std::array<const char*, 2> spectra{"magnitude", "power"};
    int spectrum = kaldi.use_power ? 1 : 0;
    read.Choice("spectrum", spectra, spectrum);
    kaldi.use_power = spectrum == 1;
    read.Flag("log", kaldi.use_log);
    constexpr std::array<const char*, 2> scales{"as_recorded", "sixteen_bit"};
    int scale = 0;
    read.Choice("sample_scale", scales, scale);
    options.kaldi_sixteen_bit = scale == 1;
    return read.error;
}

std::string ReadChromaNode(NodeReader read, audio::AudioFeatureSpec& spec, AudioFeatureOptions& options) {
    spec.n_fft = 2048;
    spec.hop_length = 512;
    ReadStftFrames(read, spec);
    read.Whole("n_chroma", 1, options.chroma_classes);
    if (options.chroma_classes > kMaxChromaClasses)
        read.Refuse("n_chroma", read.Text("n_chroma"), "at most " + std::to_string(kMaxChromaClasses));
    read.Real("tuning", options.chroma_tuning);
    return read.error;
}

}  // namespace

bool IsAudioFeatureNode(::gui::NodeType type) {
    switch (type) {
        case gui::NodeType::Spectrogram:
        case gui::NodeType::MelSpectrogram:
        case gui::NodeType::MFCC:
        case gui::NodeType::KaldiFilterbank:
        case gui::NodeType::Chroma: return true;
        default: return false;
    }
}

std::array<bool, 5> AudioFrameValueFlags(const AudioFrameValues& values) {
    return {values.rms, values.zero_crossings, values.centroid, values.bandwidth, values.rolloff};
}

std::string ReadAudioFeatureNode(const ::gui::MLNode& node, AudioPreprocessingConfig& config) {
    config.has_feature_node = true;
    config.feature_node_id = node.id;
    config.feature_type = node.type == gui::NodeType::Spectrogram       ? AudioFeatureType::Spectrogram
                          : node.type == gui::NodeType::MFCC            ? AudioFeatureType::MFCC
                          : node.type == gui::NodeType::KaldiFilterbank ? AudioFeatureType::KaldiFilterbank
                          : node.type == gui::NodeType::Chroma          ? AudioFeatureType::Chroma
                                                                        : AudioFeatureType::MelSpectrogram;
    config.spec = {};
    config.options = {};
    config.deltas = AudioDeltas::None;
    config.delta_win_length = 5;
    NodeReader read{node.parameters};
    if (config.feature_type == AudioFeatureType::KaldiFilterbank) return ReadKaldiNode(std::move(read), config.options);
    if (config.feature_type == AudioFeatureType::Chroma)
        return ReadChromaNode(std::move(read), config.spec, config.options);
    const bool mfcc = config.feature_type == AudioFeatureType::MFCC;
    audio::AudioFeatureSpec spec;
    spec.scale = audio::FeatureScale::Decibel;
    ReadStftFrames(read, spec);
    read.Choice("pad_mode", kAudioPadWords, spec.pad_mode);
    constexpr std::array<const char*, 2> powers{"1", "2"};
    int power = spec.power == 1.0f ? 0 : 1;
    read.Choice("power", powers, power);
    spec.power = static_cast<float>(power + 1);
    AudioFeatureOptions& options = config.options;
    read.Real("preemphasis", options.preemphasis);
    if (options.preemphasis < 0.0f || options.preemphasis > 1.0f)
        read.Refuse("preemphasis", read.Text("preemphasis"), "from 0 (off) to 1");
    // PCEN stands where ln and dB stand, but it is no scale of one value: it
    // reads the frames before.
    if (const std::string* scale = read.Find("scale"); scale && *scale == kAudioPcenWord) {
        if (mfcc) read.Refuse("scale", *scale, "db or log for MFCC, whose cosine transform is of a logarithm");
        spec.scale = audio::FeatureScale::Linear;
        audio::PcenSpec pcen;
        read.Real("pcen_gain", pcen.gain);
        read.Real("pcen_bias", pcen.bias);
        read.Real("pcen_power", pcen.power);
        read.Real("pcen_time_constant", pcen.time_constant);
        read.Real("pcen_epsilon", pcen.epsilon);
        options.pcen = pcen;
    } else {
        constexpr std::array<const char*, 4> scales{kAudioScaleWords[0], kAudioScaleWords[1], kAudioScaleWords[2],
                                                    kAudioPcenWord};
        if (mfcc) read.Choice("scale", kAudioScaleWords, spec.scale);
        else read.Choice("scale", scales, spec.scale);  // the last is taken above
    }
    AudioFrameValues& values = options.frame_values;
    const std::array<bool*, 5> flags{&values.rms, &values.zero_crossings, &values.centroid, &values.bandwidth,
                                     &values.rolloff};
    for (size_t i = 0; i < flags.size(); ++i) read.Flag(kAudioFrameValueWords[i], *flags[i]);
    read.Real("rolloff_share", values.rolloff_share);
    if (!(values.rolloff_share > 0.0f && values.rolloff_share < 1.0f))
        read.Refuse("rolloff_share", read.Text("rolloff_share"), "above 0 and below 1");
    read.Real("floor", spec.floor);
    read.Real("top_db", spec.top_db);
    if (config.feature_type != AudioFeatureType::Spectrogram) {
        read.Whole("n_mels", 1, spec.n_mels);
        read.Real("fmin", spec.f_min);
        read.Real("fmax", spec.f_max);
        read.Choice("mel_scale", kAudioMelScaleWords, spec.mel_scale);
        read.Choice("mel_norm", kAudioMelNormWords, spec.mel_norm);
    }
    if (mfcc) {
        read.Whole("n_mfcc", 1, spec.n_mfcc);
        if (spec.scale == audio::FeatureScale::Linear) read.Refuse("scale", "linear", "db or log for MFCC");
    }
    config.spec = spec;
    read.Choice("deltas", kAudioDeltaWords, config.deltas);
    if (const std::string* window = read.Find("delta_win_length")) {
        int value = 0;
        if (ReadNodeNumber(*window, value) && value >= kMinDeltaWindow && value <= kMaxDeltaWindow && value % 2 == 1)
            config.delta_win_length = value;
        else
            read.Refuse("delta_win_length", *window,
                        "an odd whole number from " + std::to_string(kMinDeltaWindow) + " to " +
                            std::to_string(kMaxDeltaWindow));
    }
    return read.error;
}

std::string ReadAudioAugmentationNode(const ::gui::MLNode& node, AudioPreprocessingConfig& config) {
    config.has_augmentation = true;
    AudioAugmentationSpec spec;
    NodeReader read{node.parameters};
    const auto text = [&read](const char* name) { return read.Text(name); };
    const auto probability = [&](const char* name, float& out) {
        read.Real(name, out);
        if (out < 0.0f || out > 1.0f) read.Refuse(name, text(name), "a probability from 0 to 1");
    };
    const auto range = [&](const char* low_name, const char* high_name, float& low, float& high) {
        read.Real(low_name, low);
        read.Real(high_name, high);
        if (low > high) read.Refuse(low_name, text(low_name), std::string("at most ") + high_name + " (" + text(high_name) + ")");
    };
    read.Choice(kAppliesToParameter, kAudioAppliesToWords, spec.applies_to);
    probability("gain_probability", spec.gain_probability);
    range("gain_min_db", "gain_max_db", spec.gain_min_db, spec.gain_max_db);
    probability("noise_probability", spec.noise_probability);
    range("snr_min_db", "snr_max_db", spec.snr_min_db, spec.snr_max_db);
    probability("recorded_noise_probability", spec.recorded_noise_probability);
    range("recorded_snr_min_db", "recorded_snr_max_db", spec.recorded_snr_min_db, spec.recorded_snr_max_db);
    const auto multiplier = [&](const char* name, float db) {
        if (!audio::training::ValidDbFactor(db))
            read.Refuse(name, text(name), "a dB value giving a normal Float32 multiplier");
    };
    multiplier("gain_min_db", spec.gain_min_db);
    multiplier("gain_max_db", spec.gain_max_db);
    multiplier("snr_min_db", -spec.snr_min_db);
    multiplier("snr_max_db", -spec.snr_max_db);
    multiplier("recorded_snr_min_db", -spec.recorded_snr_min_db);
    multiplier("recorded_snr_max_db", -spec.recorded_snr_max_db);
    read.Choice("rooms", kAudioRoomsWords, spec.rooms);
    probability("room_probability", spec.room_probability);
    range("echo_min_s", "echo_max_s", spec.echo_min_s, spec.echo_max_s);
    if (!(spec.echo_min_s > 0.0f)) read.Refuse("echo_min_s", text("echo_min_s"), "above 0");
    if (spec.echo_max_s > kMaxMadeEchoSeconds)
        read.Refuse("echo_max_s", text("echo_max_s"), "at most " + std::to_string(static_cast<int>(kMaxMadeEchoSeconds)));
    range("direct_min_db", "direct_max_db", spec.direct_min_db, spec.direct_max_db);
    if (spec.direct_min_db < audio::kMinDirectToEchoDb)
        read.Refuse("direct_min_db", text("direct_min_db"),
                    "at least " + std::to_string(static_cast<int>(audio::kMinDirectToEchoDb)));
    probability("freq_mask_probability", spec.freq_mask_probability);
    read.Whole("freq_masks", 0, spec.freq_masks);
    read.Whole("freq_mask_bins", 1, spec.freq_mask_bins);
    probability("time_mask_probability", spec.time_mask_probability);
    read.Whole("time_masks", 0, spec.time_masks);
    read.Whole("time_mask_frames", 1, spec.time_mask_frames);
    for (const auto& [name, count] : {std::pair<const char*, int>{"freq_masks", spec.freq_masks}, {"time_masks", spec.time_masks}})
        if (count > kMaxAudioMasks) read.Refuse(name, text(name), "at most " + std::to_string(kMaxAudioMasks));
    config.augmentation = spec;
    return read.error;
}

std::string ReadVoiceActivityNode(const ::gui::MLNode& node, AudioPreprocessingConfig& config) {
    AudioVoiceActivity activity;
    audio::VoiceActivitySpec& spec = activity.spec;
    NodeReader read{node.parameters};
    read.Choice("remove", kAudioTrimWords, activity.trim);
    read.Real("threshold", spec.threshold);
    if (!(spec.threshold > 0.0f)) read.Refuse("threshold", read.Text("threshold"), "above 0");
    const auto within = [&read](const char* name, float& out, float low, float high, const char* wanted) {
        read.Real(name, out);
        if (!(out >= low && out <= high)) read.Refuse(name, read.Text(name), wanted);
    };
    within("hold_ms", spec.hold_ms, 0.0f, 60000.0f, "from 0 to 60000");
    within("shortest_ms", spec.shortest_ms, 0.0f, 60000.0f, "from 0 to 60000");
    within("range_db", spec.range_db, 1.0f, 120.0f, "from 1 to 120");
    config.voice_activity = activity;
    return read.error;
}

std::string ReadEvenLevelNode(const ::gui::MLNode& node, AudioPreprocessingConfig& config) {
    AudioLevel level;
    NodeReader read{node.parameters};
    const auto within = [&read](const char* name, float& out, float low, float high, const char* wanted) {
        read.Real(name, out);
        if (!(out >= low && out <= high)) read.Refuse(name, read.Text(name), wanted);
    };
    within("level_db", level.spec.target_db, -60.0f, 0.0f, "from -60 to 0");
    within("peak_db", level.spec.peak_db, -60.0f, 0.0f, "from -60 to 0");
    within("most_gain_db", level.spec.most_gain_db, 0.0f, 120.0f, "from 0 to 120");
    if (level.spec.peak_db < level.spec.target_db)
        read.Refuse("peak_db", read.Find("peak_db") ? read.Text("peak_db") : "-1", "the level or more: no sound has a peak softer than its level");
    config.level = level;
    return read.error;
}

audio::AudioFeatureSpec AudioActivityFrames(int sample_rate) {
    audio::AudioFeatureSpec frames;
    frames.sample_rate = sample_rate;
    frames.win_length = std::max(2, sample_rate / 40);
    frames.hop_length = std::max(1, sample_rate / 100);
    frames.n_fft = 2;
    while (frames.n_fft < frames.win_length) frames.n_fft *= 2;
    return frames;
}

std::string ReadMelToAudioNode(const ::gui::MLNode& node, CompiledMelToAudio& compiled) {
    NodeReader read{node.parameters};
    read.Whole("griffin_lim_steps", 0, compiled.griffin_lim_steps);
    read.Real("momentum", compiled.momentum);
    if (compiled.momentum < 0.0f || compiled.momentum >= 1.0f)
        read.Refuse("momentum", *read.Find("momentum"), "0 or more and below 1");
    read.Whole("refine_steps", 0, compiled.refine_steps);
    return read.error;
}

std::string ReadPitchNode(const ::gui::MLNode& node, AudioPitchConfig& pitch) {
    NodeReader read{node.parameters};
    read.Real("fmin", pitch.spec.f_min);
    read.Real("fmax", pitch.spec.f_max);
    read.Real("voicing_threshold", pitch.spec.threshold);
    if (!(pitch.spec.threshold > 0.0f && pitch.spec.threshold < 1.0f))
        read.Refuse("voicing_threshold", *read.Find("voicing_threshold"), "above 0 and below 1");
    constexpr std::array<const char*, 2> scales{"per_speaker", "whole_set"};
    int scale = pitch.per_speaker ? 0 : 1;
    read.Choice("normalization", scales, scale);
    pitch.per_speaker = scale == 0;
    return read.error;
}

int64_t AudioClipSamples(int sample_rate, float seconds) {
    return std::max<int64_t>(1, static_cast<int64_t>(static_cast<float>(sample_rate) * seconds));
}

audio::AudioFeatureSpec AudioFeatureSpecOf(const AudioPreprocessingConfig& config, int sample_rate) {
    audio::AudioFeatureSpec spec = config.spec;
    spec.sample_rate = sample_rate;
    return spec;
}

audio::KaldiFbankSpec AudioKaldiSpecOf(const AudioFeatureOptions& options, int sample_rate) {
    audio::KaldiFbankSpec kaldi = options.kaldi;
    kaldi.sample_rate = sample_rate;
    return kaldi;
}

int64_t AudioFeatureFrames(const AudioPreprocessingConfig& config, int sample_rate, int64_t samples) {
    return config.feature_type == AudioFeatureType::KaldiFilterbank
               ? audio::KaldiFrameCount(AudioKaldiSpecOf(config.options, sample_rate), samples)
               : audio::FrameCount(AudioFeatureSpecOf(config, sample_rate), samples);
}

int64_t AudioFeatureLeastSamples(const AudioPreprocessingConfig& config, int sample_rate) {
    if (config.feature_type != AudioFeatureType::KaldiFilterbank)
        return MinimumClipSamples(AudioFeatureSpecOf(config, sample_rate));
    const audio::KaldiFbankSpec kaldi = AudioKaldiSpecOf(config.options, sample_rate);
    return std::max(1, kaldi.snip_edges ? kaldi.FrameLength() : kaldi.FrameShift() - kaldi.FrameShift() / 2);
}

int AudioFeatureHop(const AudioPreprocessingConfig& config, int sample_rate) {
    return config.feature_type == AudioFeatureType::KaldiFilterbank
               ? AudioKaldiSpecOf(config.options, sample_rate).FrameShift()
               : AudioFeatureSpecOf(config, sample_rate).HopLength();
}

size_t AudioFeatureBaseBins(const AudioPreprocessingConfig& config) {
    switch (config.feature_type) {
        case AudioFeatureType::Pitch: return 1;
        case AudioFeatureType::MFCC: return static_cast<size_t>(config.spec.n_mfcc);
        case AudioFeatureType::MelSpectrogram: return static_cast<size_t>(config.spec.n_mels);
        case AudioFeatureType::KaldiFilterbank: return static_cast<size_t>(config.options.kaldi.n_mels);
        case AudioFeatureType::Chroma: return static_cast<size_t>(config.options.chroma_classes);
        case AudioFeatureType::Spectrogram:
        case AudioFeatureType::None: break;
    }
    return static_cast<size_t>(config.spec.Bins());
}

size_t AudioFeatureBlocks(const AudioPreprocessingConfig& config) {
    return 1 + static_cast<size_t>(config.deltas);
}

size_t AudioFeatureBins(const AudioPreprocessingConfig& config) {
    return AudioFeatureBaseBins(config) * AudioFeatureBlocks(config) +
           static_cast<size_t>(config.options.frame_values.Count());
}

std::string MelIsNoSound(AudioDeltas deltas, const AudioFeatureOptions& options) {
    if (deltas != AudioDeltas::None) return "adds deltas, which are no sound. Set its Deltas to none";
    if (options.frame_values.Count() > 0)
        return "adds extra values per frame, which are no sound. Turn them off in its Extra values per frame";
    if (options.pcen)
        return "evens out the loudness by PCEN, which cannot be undone. Set its Scale to dB or natural log";
    if (options.preemphasis != 0.0f)
        return "lifts the high frequencies before its frames, and the sound made from it would keep them. Set its "
               "Pre-emphasis to 0";
    return {};
}

AudioPreprocessingConfig PitchFeatureOf(const AudioPreprocessingConfig& config) {
    if (!config.pitch) throw std::invalid_argument("the graph asks for no pitch");
    if (config.feature_type == AudioFeatureType::KaldiFilterbank)
        throw std::invalid_argument("the pitch cannot be measured on a Kaldi Filterbank's frames");
    AudioPreprocessingConfig pitch = config;
    pitch.feature_type = AudioFeatureType::Pitch;
    pitch.deltas = AudioDeltas::None;
    pitch.options = {};
    pitch.has_augmentation = false;
    return pitch;
}

AudioFeatureShape AudioFeatureShapeOf(const AudioPreprocessingConfig& config, int sample_rate, int64_t samples) {
    AudioFeatureShape shape;
    shape.sample_rate = sample_rate;
    shape.samples = samples;
    shape.clip_mode = config.clip_mode;
    if (!config.has_feature_node) {
        // The raw waveform: a step a sample, one value each.
        if (samples < 1) {
            shape.error = std::string(config.clip_mode == AudioClipMode::Whole ? "the longest clip has "
                                                                                : "a clip has ") +
                          "no samples";
            return shape;
        }
        shape.frames = static_cast<size_t>(samples);
        shape.bins = 1;
        return shape;
    }
    const audio::AudioFeatureSpec spec = AudioFeatureSpecOf(config, sample_rate);
    const bool kaldi = config.feature_type == AudioFeatureType::KaldiFilterbank;
    shape.error = kaldi ? audio::ValidateKaldiFbank(AudioKaldiSpecOf(config.options, sample_rate))
                        : audio::ValidateSpec(spec);
    if (shape.error.empty() && config.options.pcen) shape.error = audio::ValidatePcen(*config.options.pcen);
    if (shape.error.empty() && config.feature_type == AudioFeatureType::MFCC && spec.n_mfcc > spec.n_mels)
        shape.error = "n_mfcc (" + std::to_string(spec.n_mfcc) + ") must not be more than n_mels (" +
                      std::to_string(spec.n_mels) + ")";
    if (shape.error.empty() && config.feature_type == AudioFeatureType::Pitch)
        shape.error = config.pitch ? audio::ValidatePitch(config.pitch->spec, sample_rate) : "the pitch has no settings";
    if (!shape.error.empty()) return shape;
    const int64_t frames = AudioFeatureFrames(config, sample_rate, samples);
    if (frames < 1) {
        const bool whole = config.clip_mode == AudioClipMode::Whole;
        const std::string clip = std::string(whole ? "the longest clip is " : "a clip is ") + std::to_string(samples) +
                                 " samples long at " + std::to_string(sample_rate) + " Hz, and ";
        if (kaldi) {
            shape.error = clip + "a frame here needs " + std::to_string(AudioFeatureLeastSamples(config, sample_rate)) +
                          (whole ? ": use a shorter Frame length here"
                                 : ": set a longer Length on the Data Input, or a shorter Frame length here");
            return shape;
        }
        shape.error = clip + "n_fft " + std::to_string(spec.n_fft) + " needs " +
                      (spec.center ? "more than " + std::to_string(spec.n_fft / 2) +
                                         " (half of it is mirrored past each end of the clip)"
                                   : "as many (the frames are not centred)") +
                      (whole ? ": use a smaller n_fft here" : ": set a longer Length on the Data Input, or a smaller n_fft here");
        return shape;
    }
    shape.frames = static_cast<size_t>(frames);
    shape.bins = AudioFeatureBins(config);
    return shape;
}

void ApplyAudioInputShape(const AudioFeatureShape& shape, TrainingConfiguration& config) {
    size_t known = config.input_shape.empty() ? 0 : 1;
    for (const size_t d : config.input_shape) known *= d;
    config.audio_preprocessing.spec.sample_rate = shape.sample_rate;
    config.audio_preprocessing.clip_samples = shape.samples;
    config.audio_preprocessing.clip_mode = shape.clip_mode;
    config.input_size = shape.frames * shape.bins;
    if (config.input_shape.size() != 3 || known != config.input_size) config.input_shape = {shape.frames, shape.bins};
}

std::string EmptyMelBandsWarning(const AudioPreprocessingConfig& config, int sample_rate) {
    if (config.feature_type != AudioFeatureType::MelSpectrogram && config.feature_type != AudioFeatureType::MFCC)
        return {};
    const audio::AudioFeatureSpec spec = AudioFeatureSpecOf(config, sample_rate);
    const int empty = audio::EmptyMelBands(spec);
    if (empty == 0) return {};
    return std::to_string(empty) + " of the " + std::to_string(spec.n_mels) + " mel bands " +
           (empty == 1 ? "holds" : "hold") + " no frequency: n_fft " + std::to_string(spec.n_fft) + " at " +
           std::to_string(sample_rate) + " Hz has " + std::to_string(spec.Bins()) +
           " frequencies, too far apart for bands this narrow. An empty band is the same in every frame: use fewer "
           "mels or a larger n_fft";
}

namespace {

// (samples, clips) -> (samples + pad, clips): each clip's `own[c]` samples, then
// `pad` samples as `mode` pads past an end (torch.nn.functional.pad: Reflect
// mirrors without repeating the last sample, Replicate repeats it), then zeros.
af::array PadClipEnds(const af::array& waves, const std::vector<int32_t>& own, dim_t pad, audio::PadMode mode) {
    const dim_t samples = waves.dims(0), clips = waves.dims(1), length = samples + pad;
    const af::dim4 shape(length, clips);
    const af::array ends = af::tile(af::array(1, clips, own.data()), static_cast<unsigned>(length));
    const af::array at = af::range(shape, 0, s32);
    const af::array column = af::range(shape, 1, s32);
    af::array from = af::select(at < ends, at, mode == audio::PadMode::Reflect ? 2 * (ends - 1) - at : ends - 1);
    from = af::max(af::min(from, af::constant(static_cast<int>(samples - 1), shape, s32)), af::constant(0, shape, s32));
    const af::array taken = af::moddims(af::lookup(af::flat(waves), af::flat(from + column * static_cast<int>(samples))),
                                        length, clips);
    return af::select(at < ends + static_cast<int>(pad), taken, 0.0);
}

}  // namespace

af::array AudioFrameMask(const std::vector<int32_t>& own, int64_t rows, int64_t frames) {
    const auto count = static_cast<dim_t>(own.size());
    const af::array ends = af::moddims(af::array(count, own.data()), 1, 1, count);
    return (af::range(af::dim4(rows, frames, count), 1, s32) <
            af::tile(ends, static_cast<unsigned>(rows), static_cast<unsigned>(frames)))
        .as(f32);
}

af::array ComputeAudioFeatures(const Tensor& waveforms, const std::vector<int32_t>& lengths, int sample_rate,
                               const AudioPreprocessingConfig& config, std::vector<int32_t>& own_frames) {
    const auto& shape = waveforms.Shape();
    if (shape.size() != 2 || waveforms.GetDataType() != DataType::Float32)
        throw std::invalid_argument("audio features: waveforms must be Float32 [clips, samples]");
    const auto clips = static_cast<dim_t>(shape[0]), samples = static_cast<dim_t>(shape[1]);
    if (lengths.size() != static_cast<size_t>(clips))
        throw std::invalid_argument("audio features: one length is needed for each clip");
    const audio::AudioFeatureSpec spec = AudioFeatureSpecOf(config, sample_rate);
    const AudioFeatureOptions& options = config.options;
    const int64_t minimum = AudioFeatureLeastSamples(config, sample_rate);
    if (samples < minimum)
        throw std::invalid_argument("audio features: a batch of " + std::to_string(samples) + " samples is shorter than the " +
                                    std::to_string(minimum) + " a frame needs");
    own_frames.assign(lengths.size(), 0);
    af::array out;
    std::vector<int32_t> own(lengths.size());
    for (size_t c = 0; c < lengths.size(); ++c) {
        own[c] = static_cast<int32_t>(std::clamp<int64_t>(lengths[c], minimum, samples));
        own_frames[c] = static_cast<int32_t>(AudioFeatureFrames(config, sample_rate, own[c]));
    }
    const auto frames = static_cast<dim_t>(AudioFeatureFrames(config, sample_rate, samples));
    if (config.feature_type == AudioFeatureType::KaldiFilterbank) {
        // Framed in blocks of its own, 0 after each clip's own frames.
        af::array clips_in = af::moddims(waveforms.GetRowMajorFlatArray(), samples, clips);
        if (options.kaldi_sixteen_bit) clips_in = clips_in * 32768.0f;
        out = audio::KaldiFbank(clips_in, af::array(clips, own.data()), AudioKaldiSpecOf(options, sample_rate));
        out.eval();
        return out;
    }
    if (config.feature_type == AudioFeatureType::Pitch) {
        if (!config.pitch) throw std::invalid_argument("audio features: the pitch has no settings");
        // Measured in blocks of its own, 0 after each clip's own frames.
        return audio::MeasurePitch(af::moddims(waveforms.GetRowMajorFlatArray(), samples, clips),
                                   af::array(clips, own.data()), spec, config.pitch->spec);
    }
    const dim_t pad = spec.center && spec.pad_mode != audio::PadMode::Constant ? spec.n_fft / 2 : 0;
    // The power spectrum first: frames after a clip's own are zeroed before
    // the scale, so its top dB is over its own frames.
    audio::AudioFeatureSpec power = spec;
    power.scale = audio::FeatureScale::Linear;
    audio::AudioFeatureSpec mfcc_scale = spec;  // torchaudio's MFCC: dB of power, whatever the power
    mfcc_scale.power = 2.0f;
    const bool mfcc = config.feature_type == AudioFeatureType::MFCC;
    const bool mel = mfcc || config.feature_type == AudioFeatureType::MelSpectrogram;
    const bool chroma = config.feature_type == AudioFeatureType::Chroma;
    const AudioFrameValues& extra = options.frame_values;
    // One clip per column is the row-major order of [clips, samples].
    const af::array waves = af::moddims(waveforms.GetRowMajorFlatArray(), samples, clips);
    const dim_t framed = std::max<dim_t>(1, static_cast<dim_t>(audio::FrameCount(spec, samples + pad)) * spec.n_fft);
    const dim_t at_once = std::max<dim_t>(1, (dim_t{1} << 25) / framed);
    for (dim_t first = 0; first < clips; first += at_once) {
        const dim_t last = std::min(clips, first + at_once) - 1;
        const std::vector<int32_t> part_own(own.begin() + first, own.begin() + last + 1);
        const std::vector<int32_t> part_frames(own_frames.begin() + first, own_frames.begin() + last + 1);
        af::array part = at_once >= clips ? waves : waves(af::span, af::seq(static_cast<double>(first), static_cast<double>(last)));
        if (options.preemphasis != 0.0f)  // before the ends are mirrored, over the samples recorded
            part = audio::Preemphasis(part, af::array(last - first + 1, lengths.data() + first), options.preemphasis);
        if (pad > 0) part = PadClipEnds(part, part_own, pad, spec.pad_mode);
        // The frames that start before the clip's padding ends; those after
        // each clip's own become 0.
        const auto own_only = [&](const af::array& rows) -> af::array {
            const af::array cut = rows(af::span, af::seq(0, static_cast<double>(frames - 1)), af::span);
            return cut * AudioFrameMask(part_frames, cut.dims(0), frames);
        };
        af::array spectrum;  // kept for the values measured on it
        if (extra.Spectral()) {
            spectrum = audio::Spectrogram(part, power);
            spectrum.eval();
        }
        const af::array linear = own_only(
            !mel ? (spectrum.isempty() ? audio::Spectrogram(part, power) : spectrum)
                 : spectrum.isempty() ? audio::MelSpectrogram(part, power) : audio::MelScaleSpectrogram(spectrum, power));
        af::array scaled =
            mfcc ? audio::MfccFromMel(
                       audio::ScaleFeatures(linear, spec.scale == audio::FeatureScale::Decibel ? mfcc_scale : spec),
                       spec.n_mfcc)
            : chroma       ? audio::ChromaSpectrogram(linear, spec, options.chroma_classes, options.chroma_tuning)
            : options.pcen ? audio::Pcen(linear, spec, *options.pcen)
                           : audio::ScaleFeatures(linear, spec);
        scaled *= AudioFrameMask(part_frames, scaled.dims(0), frames);
        if (config.deltas != AudioDeltas::None) {
            // Over each clip's own frames, appended after the feature's values.
            const af::array part_lengths(static_cast<dim_t>(part_frames.size()), part_frames.data());
            scaled.eval();
            const af::array delta = audio::ComputeDeltas(scaled, part_lengths, config.delta_win_length);
            scaled = config.deltas == AudioDeltas::DeltaDelta
                         ? af::join(0, scaled, delta, audio::ComputeDeltas(delta, part_lengths, config.delta_win_length))
                         : af::join(0, scaled, delta);
        }
        // Each a row after the feature's values and their deltas.
        const auto add_row = [&](const af::array& row) { scaled = af::join(0, scaled, own_only(row)); };
        if (extra.rms) add_row(audio::RmsEnergy(part, spec));
        if (extra.zero_crossings) add_row(audio::ZeroCrossingRate(part, spec));
        if (extra.Spectral()) {
            const af::array magnitude = spec.power == 2.0f ? af::sqrt(spectrum) : spectrum;
            if (extra.centroid) add_row(audio::SpectralCentroid(magnitude, spec));
            if (extra.bandwidth) add_row(audio::SpectralBandwidth(magnitude, spec));
            if (extra.rolloff) add_row(audio::SpectralRolloff(magnitude, spec, extra.rolloff_share));
        }
        scaled.eval();
        out = first == 0 ? scaled : af::join(2, out, scaled);
    }
    out.eval();
    return out;
}

const char* AudioFeatureName(AudioFeatureType type) {
    switch (type) {
        case AudioFeatureType::Spectrogram: return "Spectrogram";
        case AudioFeatureType::MelSpectrogram: return "MelSpectrogram";
        case AudioFeatureType::MFCC: return "MFCC";
        case AudioFeatureType::Pitch: return "Pitch";
        case AudioFeatureType::KaldiFilterbank: return "KaldiFilterbank";
        case AudioFeatureType::Chroma: return "Chroma";
        case AudioFeatureType::None: break;
    }
    return "None";
}

namespace {

std::string Number(double value) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.9g", value);
    return text;
}

const char* OnOff(bool on) { return on ? "1" : "0"; }

// The options that are on, each named only then: the sets made before them
// keep their keys.
std::string OptionsText(const AudioFeatureOptions& options) {
    std::string text;
    if (options.preemphasis != 0.0f) text += " preemphasis=" + Number(options.preemphasis);
    if (options.pcen) {
        const audio::PcenSpec& p = *options.pcen;
        text += " pcen_gain=" + Number(p.gain) + " pcen_bias=" + Number(p.bias) + " pcen_power=" + Number(p.power) +
                " pcen_time_constant=" + Number(p.time_constant) + " pcen_epsilon=" + Number(p.epsilon);
    }
    const auto values = AudioFrameValueFlags(options.frame_values);
    for (size_t i = 0; i < values.size(); ++i)
        if (values[i]) text += std::string(" add=") + kAudioFrameValueWords[i];
    if (options.frame_values.rolloff) text += " rolloff_share=" + Number(options.frame_values.rolloff_share);
    return text;
}

}  // namespace

std::string SoundNodesRefusal(const AudioPreprocessingConfig& sound) {
    if (!sound.has_feature_node)
        return "it gives sounds, and nothing says what is read of them: link the pin to a Mel Spectrogram (or another feature node). When the model "
               "reads only what is counted in the sound's frames, that node's output can stay unlinked; the raw waveform is not read from a pin";
    return sound.has_augmentation ? kAugmentationBehindAPin : std::string();
}

std::string AudioFeatureText(const AudioPreprocessingConfig& features) {
    const audio::AudioFeatureSpec& s = features.spec;
    if (features.feature_type == AudioFeatureType::Pitch) {
        // Of the Mel only what places the frames: another Mel on the same
        // frames has the same pitch.
        const audio::PitchSpec& p = features.pitch.value().spec;
        return std::string("feature=") + AudioFeatureName(features.feature_type) + " n_fft=" + std::to_string(s.n_fft) +
               " hop=" + std::to_string(s.HopLength()) + " center=" + (s.center ? "1" : "0") +
               " pad=" + kAudioPadWords.at(static_cast<size_t>(s.pad_mode)) + " f_min=" + Number(p.f_min) +
               " f_max=" + Number(p.f_max) + " threshold=" + Number(p.threshold) +
               " pitch_version=" + std::to_string(p.pitch_version);
    }
    if (features.feature_type == AudioFeatureType::KaldiFilterbank) {
        const audio::KaldiFbankSpec& k = features.options.kaldi;
        return std::string("feature=") + AudioFeatureName(features.feature_type) +
               " frame_length_ms=" + Number(k.frame_length_ms) + " frame_shift_ms=" + Number(k.frame_shift_ms) +
               " window=" + kAudioKaldiWindowWords.at(static_cast<size_t>(k.window)) +
               " preemphasis=" + Number(k.preemphasis) + " remove_dc_offset=" + OnOff(k.remove_dc_offset) +
               " round_to_power_of_two=" + OnOff(k.round_to_power_of_two) + " snip_edges=" + OnOff(k.snip_edges) +
               " n_mels=" + std::to_string(k.n_mels) + " f_min=" + Number(k.f_min) + " f_max=" + Number(k.f_max) +
               " power=" + OnOff(k.use_power) + " log=" + OnOff(k.use_log) +
               " sixteen_bit=" + OnOff(features.options.kaldi_sixteen_bit);
    }
    if (features.feature_type == AudioFeatureType::Chroma)
        return std::string("feature=") + AudioFeatureName(features.feature_type) + " n_fft=" + std::to_string(s.n_fft) +
               " win_length=" + std::to_string(s.WinLength()) + " hop=" + std::to_string(s.HopLength()) +
               " window=" + kAudioWindowWords.at(static_cast<size_t>(s.window)) + " center=" + OnOff(s.center) +
               " pad=" + kAudioPadWords.at(static_cast<size_t>(s.pad_mode)) +
               " classes=" + std::to_string(features.options.chroma_classes) +
               " tuning=" + Number(features.options.chroma_tuning);
    const std::string deltas = features.deltas == AudioDeltas::None
                                   ? std::string()
                                   : std::string(" deltas=") + kAudioDeltaWords.at(static_cast<size_t>(features.deltas)) +
                                         " delta_win_length=" + std::to_string(features.delta_win_length);
    return std::string("feature=") + AudioFeatureName(features.feature_type) + " n_fft=" + std::to_string(s.n_fft) +
           " win_length=" + std::to_string(s.WinLength()) + " hop=" + std::to_string(s.HopLength()) +
           " window=" + kAudioWindowWords.at(static_cast<size_t>(s.window)) + " center=" + (s.center ? "1" : "0") +
           " pad=" + kAudioPadWords.at(static_cast<size_t>(s.pad_mode)) + " power=" + Number(s.power) +
           " n_mels=" + std::to_string(s.n_mels) + " f_min=" + Number(s.f_min) + " f_max=" + Number(s.f_max) +
           " mel_scale=" + kAudioMelScaleWords.at(static_cast<size_t>(s.mel_scale)) +
           " mel_norm=" + kAudioMelNormWords.at(static_cast<size_t>(s.mel_norm)) +
           " scale=" + kAudioScaleWords.at(static_cast<size_t>(s.scale)) + " floor=" + Number(s.floor) +
           " top_db=" + Number(s.top_db) + " n_mfcc=" + std::to_string(s.n_mfcc) + deltas + OptionsText(features.options);
}

}  // namespace cyxwiz
