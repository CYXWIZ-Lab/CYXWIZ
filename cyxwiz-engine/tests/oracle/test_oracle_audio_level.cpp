// Recordings brought to one level (cyxwiz/audio_dsp.h: EvenLevel, ValidateLevel)
// against torch's root mean square and peak in float64 and torchaudio's gain:
// fixtures/audio_level_reference.json from
// computation_truth/reference/generate_audio_level_fixtures.py, on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND selects. Then what must hold whatever the
// reference: nothing after a clip's own samples is read, a clip in a batch is the
// clip alone, long clips are measured right across the edges of the runs they are
// added up in, and a level that cannot be reached by one gain is refused.
//
// Tolerances: gains 2e-5 dB, samples 2e-6 of the loudest.

#include "audio_oracle.h"

using namespace cyxwiz::test::audio_oracle;
namespace audio = cyxwiz::audio;

namespace {

audio::LevelSpec LevelOf(const json& c) { return {c.at("target_db"), c.at("peak_db"), c.at("most_gain_db")}; }

double Db(double amplitude) { return 20.0 * std::log10(amplitude); }

std::vector<float> Clip(const std::vector<float>& all, size_t samples, size_t clip, size_t own) {
    const auto first = all.begin() + static_cast<std::ptrdiff_t>(samples * clip);
    return {first, first + static_cast<std::ptrdiff_t>(own)};
}

void CheckLevels(const json& fixture, const af::array& sounds, const std::vector<int>& lengths) {
    std::cout << "EvenLevel against torch and torchaudio\n";
    const auto samples = static_cast<size_t>(sounds.dims(0));
    for (const json& c : fixture.at("level")) {
        const std::string name = c.at("name");
        af::array gains;
        const af::array out = audio::EvenLevel(sounds, Lengths(lengths), LevelOf(c), &gains);
        Expect(out.dims() == sounds.dims() && gains.elements() == sounds.dims(1), name + ": the batch's shape, a gain per clip");
        const std::vector<float> factor = Host(gains), all = Host(out);
        double worst = 0.0, off = 0.0, after = 0.0;
        for (size_t k = 0; k < lengths.size(); ++k) {
            worst = std::max(worst, std::fabs(Db(factor[k]) - c.at("gain_db").at(k).get<double>()));
            const auto own = static_cast<size_t>(lengths[k]);
            double sum = 0.0, peak = 0.0;
            for (const float v : Clip(all, samples, k, own)) {
                sum += static_cast<double>(v) * v;
                peak = std::max(peak, std::fabs(static_cast<double>(v)));
            }
            if (!c.at("level_db").at(k).is_null()) {
                off = std::max(off, std::fabs(Db(std::sqrt(sum / static_cast<double>(own))) - c.at("level_db").at(k).get<double>()));
                off = std::max(off, std::fabs(Db(peak) - c.at("peak_after_db").at(k).get<double>()));
            } else {
                Expect(peak == 0.0 && factor[k] == 1.0f, name + ": digital silence stays as it is");
            }
            for (size_t i = own; i < samples; ++i) after = std::max(after, std::fabs(static_cast<double>(all[samples * k + i])));
        }
        Within(name + ", gains (dB)", worst, 2e-5);
        Within(name + ", level and peak after (dB)", off, 5e-5);
        Expect(after == 0.0, name + ": zeros after a clip's own samples");
        for (size_t k = 0; k < c.at("waveforms").size(); ++k)
            Within(name + ", samples of clip " + std::to_string(k),
                   Worst(Clip(all, samples, k, static_cast<size_t>(lengths[k])), Floats(c.at("waveforms").at(k))), 2e-6);
    }
}

void CheckAlways(const af::array& sounds, const std::vector<int>& lengths) {
    std::cout << "whatever the reference\n";
    const af::array out = audio::EvenLevel(sounds, Lengths(lengths));
    af::array dirty = sounds.copy();
    dirty(af::seq(lengths[1], af::end), 1) = af::NaN;
    Expect(SameBits(audio::EvenLevel(dirty, Lengths(lengths)), out), "NaN after a clip's own samples is not read");
    Expect(SameBits(audio::EvenLevel(sounds(af::seq(0, lengths[1] - 1), 1), Lengths({lengths[1]})),
                    out(af::seq(0, lengths[1] - 1), 1)),
           "a clip alone is the clip of the batch");
    Expect(SameBits(audio::EvenLevel(sounds, Lengths(lengths).as(f32)), out), "lengths as floats");
    Expect(audio::EvenLevel(sounds, Lengths({0, 0, 0, 0, 0, 0})).dims() == sounds.dims(), "clips without a sample");

    // Twenty minutes at 8 kHz and a second clip of half that: a tone of known
    // level over the edges of every run of samples and group of squares.
    constexpr dim_t kSamples = 9'600'000;
    const af::array i = af::range(af::dim4(kSamples), 0, s32);
    const af::array tone = 0.1f * af::sin((i % 40).as(f32) * static_cast<float>(2.0 * 3.14159265358979 / 40.0));
    af::array gains;
    audio::EvenLevel(af::join(1, tone, tone * 0.01f), Lengths({static_cast<int>(kSamples), static_cast<int>(kSamples / 2)}), {}, &gains);
    const std::vector<float> factor = Host(gains);
    const double level = Db(0.1 / std::sqrt(2.0));
    Within("twenty minutes, gain (dB)", std::fabs(Db(factor.at(0)) - (-23.0 - level)), 1e-3);
    Within("ten of them 40 dB softer, gain (dB)", std::fabs(Db(factor.at(1)) - std::min(40.0, -23.0 - level + 40.0)), 1e-3);
}

void CheckRefusals(const af::array& sounds, const std::vector<int>& lengths) {
    std::cout << "refused by name\n";
    const auto refuse = [&](const char* what, const audio::LevelSpec& level, const char* says) {
        Refused(what, says, [&] { return audio::EvenLevel(sounds, Lengths(lengths), level); });
        Expect(audio::ValidateLevel(level).find(says) != std::string::npos, std::string(what) + ": ValidateLevel says so too");
    };
    refuse("a level above full scale", {1.0f, -1.0f, 40.0f}, "the level must be");
    refuse("a level that is no number", {std::numeric_limits<float>::quiet_NaN(), -1.0f, 40.0f}, "the level must be");
    refuse("a peak above full scale", {-23.0f, 0.5f, 40.0f}, "the peak limit must be");
    refuse("a peak below the level", {-23.0f, -24.0f, 40.0f}, "must not be below the level");
    refuse("a negative most gain", {-23.0f, -1.0f, -1.0f}, "the most a recording is raised");
    Expect(audio::ValidateLevel({}).empty(), "the defaults are allowed");
    Refused("lengths of other clips", "lengths", [&] { return audio::EvenLevel(sounds, Lengths({1, 2})); });
}

}  // namespace

int main() {
    return Main("test_oracle_audio_level", CYXWIZ_AUDIO_LEVEL_FIXTURE, [](const json& fixture) {
        const auto lengths = fixture.at("lengths").get<std::vector<int>>();
        const af::array sounds = Device(fixture.at("sounds"), fixture.at("samples").get<dim_t>(), static_cast<dim_t>(lengths.size()));
        CheckLevels(fixture, sounds, lengths);
        CheckAlways(sounds, lengths);
        CheckRefusals(sounds, lengths);
    });
}
