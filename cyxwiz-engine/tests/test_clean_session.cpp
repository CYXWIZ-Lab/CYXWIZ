// The jobs of the window Clean a Recording (clean_session.h; TOFIX251 251.21d):
//
//   - A recording cleaned on a worker, with its stages told: the sound the model
//     itself gives, its waveforms and spectra, and its SI-SDR against a clean
//     recording as the definition counts it.
//   - Noise left in at 0, 100 and between, and another clean recording, without
//     the model running again.
//   - Recordings of another rate, two channels and more than a minute, read a
//     minute at a time as in one go.
//   - A clean recording that is shorter, silent, missing or absent.
//   - Cancel, an error and then a good run.
//   - The spectrum: the right frequency at the right height, two sounds on one
//     scale, a part at a time as in one go.
//   - Save WAV: the file holds the sound at the model's rate.
//
// Checkpoints of the graphs' first weights, no training. Runs on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for.

#include "audio_file_test_util.h"
#include "clean_checkpoint_test_util.h"
#include "model_session_test_util.h"
#include "oracle/training_oracle_test.h"

#include "../src/core/async_task_manager.h"
#include "../src/core/clean_presentation.h"
#include "../src/core/clean_session.h"
#include "../src/core/clip_preview.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/sound_gain.h"
#include "../src/core/sound_spectrum.h"
#include "../src/core/waveform_batch.h"
#include "../src/gui/loaders/data_loader.h"

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/audio_processing.h>

#include <arrayfire.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
namespace audio = cyxwiz::audio;
namespace made_of = cyxwiz::test::clean_checkpoint;
namespace noisy = cyxwiz::test::noise_graph;
using cyxwiz::AudioProcessing;
using cyxwiz::CleanModel;
using cyxwiz::CleanSession;
using cyxwiz::CleanWish;
using cyxwiz::test::Stages;
using noisy::kRate;
using Job = CleanSession::Job;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    std::fflush(stdout);
    if (!condition) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

double Apart(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9;
    double most = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const auto difference = std::fabs(static_cast<double>(a[i]) - b[i]);
        if (!std::isfinite(difference)) return 1e9;
        most = std::max(most, difference);
    }
    return most;
}

// 10 log10(|a s|^2 / |e - a s|^2) over the first `samples`, in float64.
double SiSdr(const std::vector<float>& e, const std::vector<float>& s, size_t samples) {
    double es = 0.0, ss = 0.0, kept = 0.0, rest = 0.0;
    for (size_t i = 0; i < samples; ++i) {
        es += static_cast<double>(e[i]) * s[i];
        ss += static_cast<double>(s[i]) * s[i];
    }
    const double a = es / ss;
    for (size_t i = 0; i < samples; ++i) {
        kept += a * s[i] * a * s[i];
        rest += (e[i] - a * s[i]) * (e[i] - a * s[i]);
    }
    return 10.0 * std::log10(kept / rest);
}

CleanSession::Status Over(const CleanSession& session) {
    Check(cyxwiz::test::JobOver(session), "the job ended within 5 minutes");
    return session.Now();
}

struct Files {
    fs::path checkpoint, noisy, clean;
};

fs::path Written(const fs::path& file, const std::vector<float>& samples, int rate = kRate, int channels = 1) {
    cyxwiz::test::WriteAudio(file, cyxwiz::test::kWav, rate, samples, channels);
    return file;
}

void TestCleans(const Files& files) {
    std::puts("cleaned, and compared");
    Stages stages;
    CleanSession session(stages.Watch());
    Check(Has(session.Clean(files.noisy, {}), "Load a noise removal model first"), "cleaning needs a model");
    Check(session.Load(files.checkpoint).empty() && Over(session).facts != nullptr, "the model loads");
    Check(session.Change({}) == "Clean a recording first", "there is nothing to change yet");
    stages.Take();
    Check(session.Clean(files.noisy, {0.0f, files.clean}).empty() && session.Now().job == Job::Running,
          "a recording is cleaned on a worker");
    const auto now = Over(session);
    Check(now.result && now.run_error.empty(), "and comes " + now.run_error);
    if (!now.result) return;
    const std::vector<std::string> expected = {"Reading the recording", "Cleaning", "Drawing the recording",
                                               "Drawing the cleaned sound", "Reading the clean recording",
                                               "Comparing with the clean recording"};
    Check(stages.Take() == expected, "its stages are told");

    const auto& result = *now.result;
    const auto& recording = *result.recording;
    const auto heard = AudioProcessing::ReadAudio(files.noisy).samples;
    const auto clean = AudioProcessing::ReadAudio(files.clean).samples;
    std::vector<float> by_model;
    const auto model = CleanModel::Load(files.checkpoint);
    model->Clean(heard, model->About().pieces, by_model);
    Check(recording.file == files.noisy && recording.sample_rate == kRate && Apart(*recording.before, heard) == 0.0,
          "at the model's own rate the recording is what the file holds");
    Check(*recording.cleaned == by_model && result.after == recording.cleaned && by_model.size() == heard.size(),
          "the cleaned sound is the model's own, sample for sample as long");
    Check(recording.before_peaks.high == cyxwiz::PeaksOf(heard).high &&
              result.after_peaks.high == cyxwiz::PeaksOf(by_model).high,
          "with its waveforms");
    Check(recording.before_spectrum.height == 129 && recording.before_spectrum.width == result.after_spectrum.width &&
              result.after_spectrum.height == 129,
          "and its spectra, 0 to 4000 Hz in 129 frequencies");
    const auto& with = result.comparison;
    Check(with && with->error.empty() && with->before_db && with->after_db && with->name == "clean.wav" &&
              with->file_rate == kRate && std::fabs(with->compared_seconds - 20000.0 / kRate) < 1e-9,
          "it was compared with the clean recording over all of it");
    if (!with || !with->before_db || !with->after_db) return;
    const double before = SiSdr(heard, clean, clean.size()), after = SiSdr(by_model, clean, clean.size());
    Check(std::fabs(*with->before_db - before) < 1e-2 && std::fabs(*with->after_db - after) < 1e-2,
          "SI-SDR as the definition counts it: " + std::to_string(before) + " dB before, " + std::to_string(after) +
              " after");
}

void TestNoiseLeft(const Files& files, const fs::path& root) {
    std::puts("noise left in");
    Stages stages;
    CleanSession session(stages.Watch());
    session.Load(files.checkpoint);
    Over(session);
    session.Clean(files.noisy, {0.0f, files.clean});
    const auto first = Over(session).result;
    if (!first || !first->comparison || !first->comparison->before_db) {
        Check(false, "a cleaned recording to change");
        return;
    }
    const auto change = [&](const CleanWish& wish) {
        stages.Take();
        const std::string refused = session.Change(wish);
        const auto now = Over(session);
        Check(refused.empty() && now.run_error.empty() && now.result && now.result->wish == wish &&
                  now.result->recording == first->recording,
              std::to_string(wish.noise_left) + " %, of the same recording " + refused + now.run_error);
        for (const std::string& stage : stages.Take())
            Check(stage != "Cleaning" && stage != "Reading the recording", "no model run: " + stage);
        return now.result;
    };
    const auto quarter = change({25.0f, files.clean});
    const auto &before = *first->recording->before, &cleaned = *first->recording->cleaned;
    std::vector<float> expected(before.size());
    for (size_t i = 0; i < expected.size(); ++i)
        expected[i] = static_cast<float>(cleaned[i] + 0.25 * (static_cast<double>(before[i]) - cleaned[i]));
    Check(Apart(*quarter->after, expected) < 1e-6, "25: the cleaned sound with a quarter of what was taken out put back");
    const auto clean = AudioProcessing::ReadAudio(files.clean).samples;
    Check(quarter->comparison && quarter->comparison->after_db &&
              std::fabs(*quarter->comparison->after_db - SiSdr(expected, clean, clean.size())) < 1e-2 &&
              *quarter->comparison->before_db == *first->comparison->before_db,
          "and it is that sound that is compared");
    Check(quarter->after_peaks.peak != first->after_peaks.peak && quarter->after_spectrum.values != first->after_spectrum.values,
          "and drawn");
    const auto all = change({100.0f, files.clean});
    Check(all->after == all->recording->before && *all->comparison->after_db == *all->comparison->before_db,
          "100: the recording itself, a gain of 0");
    const auto none = change({0.0f, files.clean});
    Check(none->after == none->recording->cleaned, "0: the model's sound itself");

    // Another clean recording, and none.
    const fs::path other = Written(root / "other.wav", cyxwiz::test::Tone(20000, 300.0, kRate));
    const auto against = change({0.0f, other});
    Check(against->after == none->after && against->comparison && against->comparison->name == "other.wav" &&
              *against->comparison->after_db != *none->comparison->after_db,
          "another clean recording: the same sound, other figures");
    Check(!change({0.0f, {}})->comparison, "none: no figures");
}

// Optional paired benchmark. The reference reconstructs a whole sound
// through the public independent-window API, as the original reader did.
void CompareReaders(const fs::path& file, const cyxwiz::AudioFileFacts& facts, int rate,
                    const std::vector<float>& expected) {
    const auto windows = [&] {
        std::vector<float> sound;
        sound.reserve(expected.size());
        const int64_t all = static_cast<int64_t>(expected.size());
        const int64_t minute = int64_t{60} * rate;
        for (int64_t first = 0; first < all; first += minute) {
            const auto count = std::min(minute, all - first);
            int64_t skip = 0;
            const auto clip = cyxwiz::ReadClipWindow(file, facts.sample_rate, first, count, rate, skip);
            if (!clip.valid) throw std::runtime_error(clip.error_message);
            const auto batch = cyxwiz::MakeWaveformBatch("test", {clip}, {0}, rate, count, {skip});
            const auto* p = batch.waveform.ReadData<float>();
            sound.insert(sound.end(), p, p + count);
        }
        return sound;
    };
    const auto measure = [&](bool sequential) {
        const auto start = std::chrono::steady_clock::now();
        const auto result = sequential ? cyxwiz::ReadWholeRecording("test", file, facts, rate) : windows();
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (Apart(expected, result) > 1e-6) throw std::runtime_error("recording benchmark mismatch");
        return ms;
    };
    measure(false);
    measure(true);
    for (int i = 0; i < 6; ++i) {
        const bool stream_first = i % 2 != 0;
        const auto a = measure(stream_first);
        const auto b = measure(!stream_first);
        std::printf("paired channels=%d rate=%d windows_ms=%.3f sequential_ms=%.3f\n",
                    facts.channels, rate, stream_first ? b : a, stream_first ? a : b);
    }
}

// A different signal in each channel makes channel/stride errors visible.
// Compressed seeks can lose decoder history, including at minute boundaries.
void TestLongCompressed(const fs::path& root, bool benchmark) {
    constexpr int hz = 16000;
    for (const int format : {SF_FORMAT_OGG | SF_FORMAT_VORBIS, cyxwiz::test::kFlac}) {
        const int channels = format == cyxwiz::test::kFlac ? 3 : 2;
        const size_t frames = static_cast<size_t>(hz) * (channels == 3 ? 61 : 183) + 37;
        SF_INFO info{};
        info.channels = channels;
        info.samplerate = hz;
        info.format = format;
        if (!sf_format_check(&info)) continue;
        const auto file = root / (channels == 3 ? "three.flac" : "stereo.ogg");
        std::vector<float> interleaved(frames * channels);
        uint32_t state = 67;
        for (auto& v : interleaved) {
            state = 1664525u * state + 1013904223u;
            v = (static_cast<float>(state >> 16) - 32768.0f) / 65536.0f;
        }
        cyxwiz::test::WriteAudio(file, format, hz, interleaved, channels);
        const auto facts = AudioProcessing::CheckAudio(file);
        const auto full = AudioProcessing::ReadAudio(file);
        Check(facts.valid && facts.channels == channels && full.valid && full.samples.size() == frames,
              "complete multichannel recording");
        if (!facts.valid || !full.valid || full.samples.size() != frames) continue;
        if (channels == 3) {
            double error = 0;
            for (size_t i = 0; i < frames; ++i) {
                const float mean = (interleaved[i * 3] + interleaved[i * 3 + 1] + interleaved[i * 3 + 2]) / 3;
                error = std::max(error, std::fabs(static_cast<double>(mean) - full.samples[i]));
            }
            Check(error <= 1.0 / 32768, "three-channel mean within one PCM step");
        }
        for (int rate : {hz, 8000}) {
            const auto n = audio::ResampledLength(facts.frames, hz, rate);
            const auto once = cyxwiz::MakeWaveformBatch("test", {full}, {0}, rate, n);
            const auto* samples = once.waveform.ReadData<float>();
            int calls = 0;
            const auto start = std::chrono::steady_clock::now();
            const auto parts = cyxwiz::ReadWholeRecording("test", file, facts, rate, [&](int done, int count) {
                return done == calls++ && count == (channels == 3 ? 2 : 4);
            });
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            const std::vector<float> reference(samples, samples + n);
            const auto error = Apart(parts, reference);
            if (benchmark) CompareReaders(file, facts, rate, reference);
            std::printf("compressed channels=%d rate=%d ms=%.3f max_error=%.9g\n", channels, rate, ms, error);
            Check(calls == (channels == 3 ? 2 : 4) && error <= 1e-6, "every minute matches one sequential read");
        }
        const auto rejected = [&](const cyxwiz::AudioFileFacts& stale) {
            try {
                (void)cyxwiz::ReadWholeRecording("test", file, stale, hz);
            } catch (const std::runtime_error&) {
                return true;
            }
            return false;
        };
        auto stale = facts;
        ++stale.frames;
        Check(rejected(stale), "a changed recording cannot be silently padded");
        stale.frames = facts.frames - 1;
        Check(rejected(stale), "a changed recording cannot be silently shortened");
        stale.frames = std::numeric_limits<int64_t>::max();
        Check(rejected(stale), "oversized frame count rejected before allocation");
        stale = facts;
        ++stale.channels;
        Check(rejected(stale), "channel layout rechecked at open");
        Check(cyxwiz::ReadWholeRecording("test", file, facts, hz, [](int part, int) { return part == 0; }).empty(),
              "cancelled compressed read returns no partial audio");
    }
}

void TestReading(const Files& files, const fs::path& root) {
    std::puts("other rates, channels and lengths");
    // 65 s at 11025 Hz in two channels: read in two parts.
    const size_t frames = 65 * 11025;
    const auto voice = made_of::Voice(frames, 11025), other = made_of::Noisy(voice, 0.1f, 5);
    std::vector<float> both(2 * frames);
    for (size_t i = 0; i < frames; ++i) {
        both[2 * i] = voice[i];
        both[2 * i + 1] = other[i];
    }
    const fs::path file = Written(root / "long.wav", both, 11025, 2);
    const auto facts = AudioProcessing::CheckAudio(file);
    const int64_t all = audio::ResampledLength(facts.frames, 11025, kRate);
    std::vector<int> asked;
    const auto parts = cyxwiz::ReadWholeRecording("test", file, facts, kRate, [&](int done, int count) {
        asked.push_back(10 * done + count);
        return true;
    });
    int64_t skip = 0;
    const auto window = cyxwiz::ReadClipWindow(file, 11025, 0, all, kRate, skip);
    const auto once = cyxwiz::MakeWaveformBatch("test", {window}, {0}, kRate, all, {skip});
    const float* values = once.waveform.ReadData<float>();
    const double apart = Apart(parts, std::vector<float>(values, values + all));
    Check(asked == std::vector<int>{2, 12} && parts.size() == static_cast<size_t>(all) && apart < 1e-6,
          "a minute at a time as in one go (" + std::to_string(apart) + " apart)");
    Check(cyxwiz::ReadWholeRecording("test", file, facts, kRate, [](int done, int) { return done == 0; }).empty(),
          "stopped after the first minute: nothing");

    CleanSession session;
    session.Load(files.checkpoint);
    Over(session);
    session.Clean(file, {});
    const auto now = Over(session);
    Check(now.result && now.result->recording->before->size() == static_cast<size_t>(all) &&
              now.result->after->size() == static_cast<size_t>(all) && now.result->recording->pieces == 8 &&
              now.result->recording->file_facts.channels == 2 && now.result->recording->file_facts.sample_rate == 11025,
          "cleaned in 8 pieces, as long as the resampled recording " + now.run_error);
}

void TestCleanRecordings(const Files& files, const fs::path& root) {
    std::puts("clean recordings that do not fit");
    CleanSession session;
    session.Load(files.checkpoint);
    Over(session);
    const auto heard = AudioProcessing::ReadAudio(files.noisy).samples;
    const auto clean = AudioProcessing::ReadAudio(files.clean).samples;

    const fs::path shorter = Written(root / "shorter.wav", {clean.begin(), clean.begin() + 8800});
    session.Clean(files.noisy, {0.0f, shorter});
    auto result = Over(session).result;
    Check(result && result->comparison && result->comparison->before_db &&
              std::fabs(result->comparison->compared_seconds - 8800.0 / kRate) < 1e-9 &&
              std::fabs(*result->comparison->before_db - SiSdr(heard, clean, 8800)) < 1e-2,
          "a shorter one: compared over what both have");
    Check(result && cyxwiz::clean::Compared(*result).notes ==
                        std::vector<std::string>{"The clean recording is 1.10 s long and yours 2.50 s: they are compared "
                                                 "over the first 1.10 s."},
          "and the window says so");

    session.Clean(files.noisy, {0.0f, Written(root / "silent.wav", std::vector<float>(20000, 0.0f))});
    result = Over(session).result;
    Check(result && result->comparison && !result->comparison->before_db && !result->comparison->after_db &&
              result->comparison->error.empty() && cyxwiz::clean::Compared(*result).wrong,
          "a silent one: no figures, and why");

    const fs::path nothing = root / "nothing.wav";
    session.Change({0.0f, nothing});
    result = Over(session).result;
    Check(result && result->comparison && Has(result->comparison->error, "nothing.wav") && !result->after->empty() &&
              session.Now().run_error.empty(),
          "one that is not there: the reason, and the cleaned sound stays" +
              (result && result->comparison ? ": " + result->comparison->error : std::string()));
    session.Change({0.0f, files.clean});
    result = Over(session).result;
    Check(result && result->comparison && result->comparison->after_db, "a good one after it is compared again");

    // The backend's own SI-SDR, with and without each sound's mean.
    std::vector<float> lifted = clean;
    for (float& value : lifted) value += 0.25f;
    const auto plain = cyxwiz::SiSdrOf(lifted, clean, clean.size(), false);
    const auto centred = cyxwiz::SiSdrOf(lifted, clean, clean.size(), true);
    Check(plain && centred && std::fabs(*plain - SiSdr(lifted, clean, clean.size())) < 1e-2 && *centred > *plain + 40.0,
          "a constant added counts, unless the loss takes the mean off");
    Check(!cyxwiz::SiSdrOf(clean, std::vector<float>(clean.size(), 0.25f), clean.size(), true),
          "a constant clean sound is silent then");
}

void TestCancel(const Files& files, const fs::path& root) {
    std::puts("cancel, and errors");
    Stages stages;
    CleanSession session(stages.Watch());
    session.Load(files.checkpoint);
    Over(session);
    session.Clean(files.noisy, {});
    const auto first = Over(session).result;
    const fs::path longer = Written(root / "longer.wav", made_of::Noisy(made_of::Voice(35 * kRate)));
    for (const char* stage : {"Reading the recording", "Cleaning", "Drawing the cleaned"}) {
        stages.Take();
        stages.Arm(stage);
        Check(session.Clean(longer, {}).empty() && stages.Reached(), std::string("cleaning is at: ") + stage);
        session.Cancel();
        stages.Open();
        const auto now = Over(session);
        const auto told = stages.Take();
        Check(first && now.result == first && now.run_error.empty() && now.facts && told.back().rfind(stage, 0) == 0,
              "cancelled there: it goes no further, the sound before stays, and no error");
    }
    Check(session.Clean(longer, {}).empty() && Over(session).result != first &&
              session.Now().result->recording->pieces == 4,
          "then it is cleaned");

    const fs::path text = root / "words.wav";
    std::ofstream(text) << "no sound";
    const auto good = session.Now().result;
    session.Clean(text, {});
    auto now = Over(session);
    Check(Has(now.run_error, "words.wav") && now.result == good && now.facts, "the reason is kept: " + now.run_error);
    session.Clean(files.noisy, {});
    now = Over(session);
    Check(now.run_error.empty() && now.result && now.result != good, "and a good one clears it");
}

// The columns of a sound's own spectrum against the DSP core's in one go.
void TestSpectrum() {
    std::puts("the spectrum");
    // 5000 frames: more than are computed at once.
    const auto sound = made_of::Noisy(cyxwiz::test::Tone(320000, 1000.0, kRate, 0.5));
    auto spec = cyxwiz::clip::FinerSpec(kRate);
    spec.scale = audio::FeatureScale::Linear;
    spec.pad_mode = audio::PadMode::Constant;
    const auto columns = cyxwiz::SpectrumOf(sound, kRate, 6000);
    const af::array once = audio::Spectrogram(af::array(static_cast<dim_t>(sound.size()), sound.data()), spec);
    std::vector<float> whole(static_cast<size_t>(once.elements()));
    once.as(f32).host(whole.data());
    double off = columns.power.size() == whole.size() ? 0.0 : 1e9;
    for (size_t i = 0; i < std::min(whole.size(), columns.power.size()); ++i)
        off = std::max(off, std::fabs(static_cast<double>(whole[i]) - columns.power[i]));
    Check(columns.width == static_cast<size_t>(once.dims(1)) && columns.bins == 129 && off < 1e-4 * columns.highest,
          std::to_string(columns.width) + " frames, a part at a time as in one go (" + std::to_string(off) + " of " +
              std::to_string(columns.highest) + " apart)");

    const auto shown = cyxwiz::SpectrumOf(sound, kRate);
    const auto picture = cyxwiz::SpectrumPictureOf(shown, shown.highest);
    size_t loudest = 0;
    for (size_t row = 0; row < picture.height; ++row)
        if (picture.values[row * picture.width + 100] > picture.values[loudest * picture.width + 100]) loudest = row;
    // 1000 of 4000 Hz: bin 32 of 0..128, 96 rows down from the top.
    Check(picture.width == cyxwiz::kMaxMelPictureWidth && picture.height == 129 && loudest == 96 &&
              *std::max_element(picture.values.begin(), picture.values.end()) == 1.0f,
          "a tone of 1000 Hz a quarter up from the bottom, the loudest at the top of the scale (row " +
              std::to_string(loudest) + ")");
    std::vector<float> quieter = sound;
    for (float& value : quieter) value *= 0.1f;
    const auto below = cyxwiz::SpectrumPictureOf(cyxwiz::SpectrumOf(quieter, kRate), shown.highest);
    const float by = picture.values[96 * picture.width + 100] - below.values[96 * picture.width + 100];
    Check(std::fabs(by - 20.0f / cyxwiz::kSpectrumDecibels) < 1e-3f,
          "a sound a tenth as loud, on the same scale, is 20 dB down (" +
              std::to_string(by * cyxwiz::kSpectrumDecibels) + ")");
    const auto silence = cyxwiz::SpectrumOf(std::vector<float>(100, 0.0f), kRate);
    const auto empty = cyxwiz::SpectrumPictureOf(silence, silence.highest);
    Check(silence.width == 2 && std::all_of(empty.values.begin(), empty.values.end(), [](float v) { return v == 0.0f; }) &&
              cyxwiz::SpectrumOf({}, kRate).width == 0,
          "silence is all at the bottom, and no sound has no picture");
}

void TestSave(const Files& files, const fs::path& root) {
    std::puts("Save WAV");
    CleanSession session;
    session.Load(files.checkpoint);
    Over(session);
    const auto stereo = made_of::Noisy(made_of::Voice(2 * 48000, 48000));
    session.Clean(Written(root / "street.wav", stereo, 48000, 2), {10.0f, {}});
    const auto result = Over(session).result;
    Check(result != nullptr, "a cleaned recording");
    if (!result) return;
    const fs::path file = root / cyxwiz::clean::SuggestedName(result->recording->file);
    const auto written = AudioProcessing::WriteAudioFile(file, *result->after, result->recording->sample_rate);
    const auto read = AudioProcessing::ReadAudio(file);
    Check(written.valid && read.valid && file.filename() == "street_cleaned.wav" && read.sample_rate == kRate &&
              read.samples.size() == result->recording->before->size() && Apart(read.samples, *result->after) <= 1.0 / 32768.0,
          "read back, it is the sound heard, at the model's rate, within one 16-bit step");
    Check(AudioProcessing::CheckAudio(root / "street.wav").sample_rate == 48000, "and the recording is as it was");
}

}  // namespace

int main(int argc, char** argv) {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_clean_session")) return 1;
    const bool benchmark = argc == 2 && std::string(argv[1]) == "--benchmark-recording";
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_clean_session_" +
                           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    cyxwiz::SetProjectCacheRoot(root / "project");
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    try {
        const auto voice = made_of::Voice(20000);
        Files files;
        files.checkpoint = made_of::Made(noisy::NoiseRemovalGraph().g).Save(root);
        files.noisy = Written(root / "noisy.wav", made_of::Noisy(voice));
        files.clean = Written(root / "clean.wav", voice);
        TestCleans(files);
        TestNoiseLeft(files, root);
        TestReading(files, root);
        TestLongCompressed(root, benchmark);
        TestCleanRecordings(files, root);
        TestCancel(files, root);
        TestSpectrum();
        TestSave(files, root);
    } catch (const std::exception& e) {
        Check(false, std::string("threw: ") + e.what());
    }
    cyxwiz::AsyncTaskManager::Instance().Shutdown();
    cyxwiz::SetProjectCacheRoot({});
    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("%s\n", failures ? ("FAILED: " + std::to_string(failures) + " checks").c_str() : "all checks passed");
    return failures ? 1 : 0;
}
