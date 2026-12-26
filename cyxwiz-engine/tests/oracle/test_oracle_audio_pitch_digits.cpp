// audio::MeasurePitch (cyxwiz/audio_dsp.h) on real speech: the 400 clips of
// examples/datasets/spoken_digits against librosa's pYIN
// (fixtures/audio_pitch_digits_librosa.json from
// computation_truth/reference/generate_audio_pitch_digits_fixtures.py), on the
// device CYXWIZ_TEST_ARRAYFIRE_BACKEND selects. The two are different methods,
// so the test bounds how often they differ:
//   - of the frames both call voiced, at most 3 % more than 20 % apart;
//   - of the frames pYIN is sure of, at most 10 % voiced here and not there or
//     the other way round, and at most 10 % of either kind.
// Sure: flagged voiced with a probability of 0.5 or more, or flagged unvoiced.
// The rest (over half of the frames) is unclear: counted and printed only.
// The path's costs were chosen on jackson and lucas; george and theo were held
// out, so each pair is judged on its own as well as all four together.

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
constexpr double kMostWrongVoicing = 0.10;  // of the frames pYIN is sure of, and of each kind of them
constexpr double kSure = 0.5;               // pYIN's voiced probability

double Share(size_t part, size_t whole) { return whole > 0 ? static_cast<double>(part) / static_cast<double>(whole) : 1.0; }

struct Count {
    size_t both = 0, high = 0, low = 0;
    size_t voiced = 0, missed = 0;    // surely voiced, and not voiced here
    size_t unvoiced = 0, false_voiced = 0;  // surely unvoiced, and voiced here
    size_t unclear = 0, unclear_voiced = 0;

    void Add(float ours, double theirs, double probability) {
        const bool here = ours != 0.0f, there = theirs != 0.0;
        if (here && there) {
            ++both;
            high += ours > theirs * (1.0 + kFarApart) ? 1 : 0;
            low += ours < theirs * (1.0 - kFarApart) ? 1 : 0;
        }
        if (!there) {
            ++unvoiced;
            false_voiced += here ? 1 : 0;
        } else if (probability >= kSure) {
            ++voiced;
            missed += here ? 0 : 1;
        } else {
            ++unclear;
            unclear_voiced += here ? 1 : 0;
        }
    }
    void Print(const std::string& name) const {
        std::printf("  %-9s %.2f %% of %zu far apart (%zu higher, %zu lower); wrong voicing %.2f %%: %.2f %% of %zu surely "
                    "voiced, %.2f %% of %zu surely unvoiced; %zu unclear, %.0f %% voiced here\n",
                    name.c_str(), 100.0 * Share(high + low, both), both, high, low,
                    100.0 * Share(missed + false_voiced, voiced + unvoiced), 100.0 * Share(missed, voiced), voiced,
                    100.0 * Share(false_voiced, unvoiced), unvoiced, unclear, 100.0 * Share(unclear_voiced, unclear));
    }
    int Judge(const std::string& name) const {
        Print(name);
        int failures = 0;
        const auto at_most = [&](const std::string& what, double share, double bound) {
            if (share <= bound) return;
            ++failures;
            std::printf("FAIL: %s, %s: %.2f %%, at most %.0f %%\n", name.c_str(), what.c_str(), 100.0 * share, 100.0 * bound);
        };
        at_most("frames more than 20 % apart", Share(high + low, both), kMostFarApart);
        at_most("wrong voicing", Share(missed + false_voiced, voiced + unvoiced), kMostWrongVoicing);
        at_most("surely voiced frames missed", Share(missed, voiced), kMostWrongVoicing);
        at_most("surely unvoiced frames voiced", Share(false_voiced, unvoiced), kMostWrongVoicing);
        return failures;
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

    Count tuned, held_out, all;
    std::map<std::string, Count> speakers;
    for (size_t c = 0; c < clips.size(); ++c) {
        const auto& clip = fixture.at("clips")[c];
        const std::string name = clip.at("file");
        const auto theirs = clip.at("hz").get<std::vector<double>>();
        const auto probability = clip.at("voiced_probability").get<std::vector<double>>();
        if (probability.size() != theirs.size() || static_cast<int64_t>(theirs.size()) != audio::FrameCount(mel, lengths[c]))
            throw std::runtime_error(name + ": pYIN has " + std::to_string(theirs.size()) + " frames");
        const size_t from = name.find('_') + 1;
        const std::string who = name.substr(from, name.find('_', from) - from);
        Count& pair = who == "jackson" || who == "lucas" ? tuned : held_out;
        for (size_t j = 0; j < theirs.size(); ++j) {
            for (Count* group : {&speakers[who], &pair, &all}) group->Add(hz[c * frames + j], theirs[j], probability[j]);
        }
    }
    for (const auto& [name, speaker] : speakers) speaker.Print(name);
    return tuned.Judge("tuned") + held_out.Judge("held out") + all.Judge("all");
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
