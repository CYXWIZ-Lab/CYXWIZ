// audio::MeasurePitch (cyxwiz/audio_dsp.h) on real speech: the 400 clips of
// examples/datasets/spoken_digits against librosa's pYIN
// (fixtures/audio_pitch_digits_librosa.json from
// computation_truth/reference/generate_audio_pitch_digits_fixtures.py), on the
// device CYXWIZ_TEST_ARRAYFIRE_BACKEND selects. The two are different methods,
// so the test bounds how often they differ: of the frames both call voiced, at
// most 3 % more than 20 % apart; of all frames, at most 10 % voiced in only
// one. The report per speaker shows where they do.

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "oracle_test.h"

#include <cyxwiz/audio_dsp.h>
#include <cyxwiz/audio_processing.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
namespace audio = cyxwiz::audio;

namespace {

constexpr double kFarApart = 0.20;
constexpr double kMostFarApart = 0.03;      // of the frames both call voiced
constexpr double kMostOtherVoicing = 0.10;  // of all frames

struct Count {
    size_t frames = 0, both = 0, high = 0, low = 0, only_ours = 0, only_theirs = 0;

    double FarApart() const { return both > 0 ? static_cast<double>(high + low) / static_cast<double>(both) : 1.0; }
    double OtherVoicing() const {
        return frames > 0 ? static_cast<double>(only_ours + only_theirs) / static_cast<double>(frames) : 1.0;
    }
    void Add(float ours, double theirs) {
        ++frames;
        if (ours != 0.0f && theirs != 0.0) {
            ++both;
            high += ours > theirs * (1.0 + kFarApart) ? 1 : 0;
            low += ours < theirs * (1.0 - kFarApart) ? 1 : 0;
        } else {
            only_ours += ours != 0.0f ? 1 : 0;
            only_theirs += theirs != 0.0 ? 1 : 0;
        }
    }
    void Print(const std::string& name) const {
        std::printf("  %-10s %6zu frames, %5zu voiced in both: %.2f %% far apart (%zu higher, %zu lower); voicing differs on "
                    "%.2f %% (%zu only here, %zu only in pYIN)\n",
                    name.c_str(), frames, both, 100.0 * FarApart(), high, low, 100.0 * OtherVoicing(), only_ours, only_theirs);
    }
};

int Run() {
    std::ifstream file(CYXWIZ_AUDIO_PITCH_DIGITS_FIXTURE);
    if (!file) throw std::runtime_error("the pYIN fixture is missing");
    const json fixture = json::parse(file);
    const std::filesystem::path folder = std::filesystem::path(CYXWIZ_SOURCE_ROOT) / "examples/datasets/spoken_digits";
    audio::AudioFeatureSpec mel;
    mel.sample_rate = fixture.at("sample_rate");
    mel.n_fft = fixture.at("n_fft");
    mel.hop_length = fixture.at("hop");
    audio::PitchSpec pitch;
    pitch.f_min = fixture.at("f_min");
    pitch.f_max = fixture.at("f_max");

    // One batch, padded to the longest clip.
    std::vector<std::vector<float>> clips;
    std::vector<int> lengths;
    size_t longest = 0;
    for (const auto& clip : fixture.at("clips")) {
        const auto sound = cyxwiz::AudioProcessing::ReadAudio(folder / clip.at("file").get<std::string>());
        if (!sound.valid || sound.sample_rate != mel.sample_rate)
            throw std::runtime_error("cannot use " + clip.at("file").get<std::string>() + " " + sound.error_message);
        clips.push_back(sound.samples);
        lengths.push_back(static_cast<int>(sound.samples.size()));
        longest = std::max(longest, sound.samples.size());
    }
    std::vector<float> batch;
    for (auto& clip : clips) {
        clip.resize(longest, 0.0f);
        batch.insert(batch.end(), clip.begin(), clip.end());
    }
    const dim_t count = static_cast<dim_t>(clips.size());
    const af::array measured = audio::MeasurePitch(af::array(static_cast<dim_t>(longest), count, batch.data()),
                                                   af::array(count, lengths.data()), mel, pitch);
    std::vector<float> hz(static_cast<size_t>(measured.elements()));
    measured.host(hz.data());
    const size_t frames = static_cast<size_t>(measured.dims(1));

    Count all;
    std::map<std::string, Count> speakers;
    for (size_t c = 0; c < clips.size(); ++c) {
        const auto& clip = fixture.at("clips")[c];
        const std::string name = clip.at("file");
        const auto theirs = clip.at("hz").get<std::vector<double>>();
        if (static_cast<int64_t>(theirs.size()) != audio::FrameCount(mel, lengths[c]))
            throw std::runtime_error(name + ": pYIN has " + std::to_string(theirs.size()) + " frames");
        const size_t from = name.find('_') + 1;
        Count& speaker = speakers[name.substr(from, name.find('_', from) - from)];
        for (size_t j = 0; j < theirs.size(); ++j) {
            all.Add(hz[c * frames + j], theirs[j]);
            speaker.Add(hz[c * frames + j], theirs[j]);
        }
    }
    for (const auto& [name, speaker] : speakers) speaker.Print(name);
    all.Print("all");
    int failures = 0;
    if (!(all.FarApart() <= kMostFarApart)) {
        ++failures;
        std::printf("FAIL: %.2f %% of the frames both call voiced are more than 20 %% apart, at most %.0f %% may be\n",
                    100.0 * all.FarApart(), 100.0 * kMostFarApart);
    }
    if (!(all.OtherVoicing() <= kMostOtherVoicing)) {
        ++failures;
        std::printf("FAIL: voicing differs on %.2f %% of the frames, at most %.0f %% may\n", 100.0 * all.OtherVoicing(),
                    100.0 * kMostOtherVoicing);
    }
    return failures;
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_oracle_audio_pitch_digits")) return 1;
    try {
        return Run() == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
