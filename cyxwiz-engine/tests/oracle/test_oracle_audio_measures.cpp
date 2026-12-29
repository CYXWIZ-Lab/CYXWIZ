// PCEN, chroma and the values per frame (cyxwiz/audio_dsp.h: Pcen,
// ChromaFilterbank, ChromaSpectrogram, RmsEnergy, ZeroCrossingRate,
// SpectralCentroid, SpectralBandwidth, SpectralRolloff) against librosa 1.1:
// fixtures/audio_measures_librosa.json from
// computation_truth/reference/generate_audio_measures_fixtures.py, on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND selects. Then what must hold whatever the
// oracle: the frames are the spectrogram's, silence gives 0, PCEN's smoother
// is the plain recursion however long the clip and never looks ahead.
//
// The tolerances are about ten times the error of the same steps in NumPy's
// float32 (at most 2e-6); a rolloff must be the same bin.

#include "audio_oracle.h"

using namespace cyxwiz::test::audio_oracle;
namespace audio = cyxwiz::audio;

namespace {

constexpr double kValueTolerance = 5e-6;
constexpr double kPcenTolerance = 2e-5;

void CheckWaveform(const json& fixture, const af::array& sounds) {
    std::cout << "RmsEnergy and ZeroCrossingRate\n";
    const dim_t clips = sounds.dims(1);
    for (const json& c : fixture.at("waveform")) {
        const audio::AudioFeatureSpec spec = SpecOf(c);
        const dim_t frames = c.at("frames");
        const std::string name = "n_fft " + std::to_string(spec.n_fft) + ", hop " + std::to_string(spec.hop_length) +
                                 (spec.center ? ", " + c.at("pad_mode").get<std::string>() : ", no center");
        Expect(audio::FrameCount(spec, sounds.dims(0)) == frames, name + ": the spectrogram's frames");
        Compare("rms, " + name, audio::RmsEnergy(sounds, spec), Device(c.at("rms"), 1, frames, clips), kValueTolerance);
        Compare("crossings, " + name, audio::ZeroCrossingRate(sounds, spec),
                Device(c.at("zero_crossing_rate"), 1, frames, clips), kValueTolerance);
    }
}

void CheckSpectral(const json& fixture, dim_t clips) {
    std::cout << "SpectralCentroid, SpectralBandwidth, SpectralRolloff\n";
    for (const json& c : fixture.at("spectral")) {
        const audio::AudioFeatureSpec spec = SpecOf(c);
        const dim_t frames = c.at("frames");
        const af::array s = Device(c.at("spectrogram"), spec.Bins(), frames, clips);
        const std::string name = "n_fft " + std::to_string(spec.n_fft) + " at " + std::to_string(spec.sample_rate) + " Hz";
        Compare("centroid, " + name, audio::SpectralCentroid(s, spec), Device(c.at("centroid"), 1, frames, clips),
                kValueTolerance);
        Compare("bandwidth, " + name, audio::SpectralBandwidth(s, spec), Device(c.at("bandwidth"), 1, frames, clips),
                kValueTolerance);
        for (size_t k = 0; k < c.at("shares").size(); ++k) {
            const float share = c.at("shares").at(k);
            Compare("rolloff " + std::to_string(share) + ", " + name, audio::SpectralRolloff(s, spec, share),
                    Device(c.at("rolloff").at(k), 1, frames, clips), 1e-6);
        }
    }
    audio::AudioFeatureSpec spec;
    const af::array silence = af::constant(0.0f, spec.Bins(), 3);
    Expect(af::allTrue<bool>(audio::SpectralCentroid(silence, spec) == 0.0f) &&
               af::allTrue<bool>(audio::SpectralBandwidth(silence, spec) == 0.0f) &&
               af::allTrue<bool>(audio::SpectralRolloff(silence, spec) == 0.0f) &&
               af::allTrue<bool>(audio::ChromaSpectrogram(silence, spec) == 0.0f),
           "a silent frame must give 0");
}

void CheckChroma(const json& fixture, dim_t clips) {
    std::cout << "ChromaFilterbank and ChromaSpectrogram\n";
    for (const json& c : fixture.at("chroma")) {
        const audio::AudioFeatureSpec spec = SpecOf(c);
        const int classes = c.at("n_chroma");
        const float tuning = c.at("tuning");
        const dim_t frames = c.at("frames");
        const std::string name = std::to_string(classes) + " classes, tuning " + std::to_string(tuning);
        Compare("filterbank, " + name, audio::ChromaFilterbank(spec, classes, tuning),
                Device(c.at("filterbank"), spec.Bins(), classes), kValueTolerance);
        Compare("chroma, " + name,
                audio::ChromaSpectrogram(Device(c.at("spectrogram"), spec.Bins(), frames, clips), spec, classes, tuning),
                Device(c.at("expected"), classes, frames, clips), kValueTolerance);
    }
    // A = 440 Hz is class 9 when C is the first.
    audio::AudioFeatureSpec spec;
    spec.n_fft = 4096;
    const auto step = static_cast<float>(6.283185307179586 * 440.0 / 16000);
    const af::array a440 = af::sin(af::range(af::dim4(16000), 0, f32) * step);
    af::array largest, at;
    af::max(largest, at, audio::ChromaSpectrogram(audio::Spectrogram(a440, spec), spec), 0);
    Expect(af::allTrue<bool>(at == 9u), "440 Hz must be the class A, the tenth from C");
}

audio::PcenSpec PcenOf(const json& s) {
    audio::PcenSpec pcen;
    pcen.gain = s.at("gain");
    pcen.bias = s.at("bias");
    pcen.power = s.at("power");
    pcen.time_constant = s.at("time_constant");
    pcen.epsilon = s.at("epsilon");
    return pcen;
}

void CheckPcen(const json& fixture, dim_t clips) {
    std::cout << "Pcen\n";
    for (const json& c : fixture.at("pcen")) {
        const audio::AudioFeatureSpec spec = SpecOf(c);
        const dim_t rows = c.at("rows"), frames = c.at("frames");
        const af::array energies = Device(c.at("energies"), rows, frames, clips);
        const audio::PcenSpec pcen = PcenOf(c.at("settings"));
        const af::array out = audio::Pcen(energies, spec, pcen);
        Compare(c.at("name"), out, Device(c.at("expected"), rows, frames, clips), kPcenTolerance);
        if (c.at("name") == "defaults") {
            Compare("the struct's own defaults", audio::Pcen(energies, spec), Device(c.at("expected"), rows, frames, clips),
                    kPcenTolerance);
            af::array later = energies.copy();
            later(af::span, af::seq(10, af::end), af::span) = 1e6f;
            const af::seq before(0, 9);
            Compare("frames before a change are not touched by it",
                    audio::Pcen(later, spec, pcen)(af::span, before, af::span), out(af::span, before, af::span), 1e-6);
        }
    }
    // 5000 frames that jump from loud to near silence and back, against the
    // recursion in float64.
    constexpr int kFrames = 5000;
    std::vector<float> energies(kFrames), expected(kFrames);
    for (int f = 0; f < kFrames; ++f)
        energies[static_cast<size_t>(f)] = (f / 700 % 2 == 0 ? 4.0f : 1e-7f) * static_cast<float>(1 + f % 5);
    audio::AudioFeatureSpec spec;
    spec.hop_length = 160;
    const audio::PcenSpec pcen;
    const double t = 0.4 * 16000 / 160, w = (std::sqrt(1 + 4 * t * t) - 1) / (2 * t * t);
    double smooth = energies[0];
    for (size_t f = 0; f < energies.size(); ++f) {
        if (f > 0) smooth = (1 - w) * smooth + w * energies[f];
        expected[f] = static_cast<float>(std::sqrt(energies[f] / std::pow(1e-6 + smooth, 0.98) + 2.0) - std::sqrt(2.0));
    }
    const af::array wanted(1, kFrames, expected.data());
    Compare("5000 frames against the recursion", audio::Pcen(af::array(1, kFrames, energies.data()), spec, pcen), wanted,
            kPcenTolerance);
    // In the short-time limit every frame supplies its own level. A direct
    // subtraction of 1 from sqrt(1+4t^2) instead froze the first level.
    audio::PcenSpec fast;
    fast.time_constant = 1e-13f;
    const float varying[] = {0.125f, 1.0f, 0.0f, 100.0f};
    float independent[4];
    for (int i = 0; i < 4; ++i) {
        const double e = varying[i];
        independent[i] = static_cast<float>(std::sqrt(e / std::pow(1e-6 + e, 0.98) + 2.0) - std::sqrt(2.0));
    }
    Compare("very short time constant follows each frame", audio::Pcen(af::array(1, 4, varying), spec, fast),
            af::array(1, 4, independent), kPcenTolerance);
}

void CheckRefusals(const af::array& sounds) {
    std::cout << "refusals\n";
    audio::AudioFeatureSpec spec;
    const af::array s = audio::Spectrogram(sounds, spec);
    Refused("another n_fft's spectrogram", "the spectrogram has 201 bins", [&] {
        audio::AudioFeatureSpec other = spec;
        other.n_fft = 512;
        return audio::SpectralCentroid(s, other);
    });
    Refused("a complex spectrogram", "real floating-point",
            [&] { return audio::SpectralRolloff(audio::Stft(sounds, spec), spec); });
    Refused("a share of 1", "share must lie between 0 and 1", [&] { return audio::SpectralRolloff(s, spec, 1.0f); });
    Refused("no class", "n_chroma must be 1", [&] { return audio::ChromaSpectrogram(s, spec, 0); });
    Refused("a clip too short for a frame", "too short for n_fft 400",
            [&] { return audio::RmsEnergy(sounds(af::seq(0, 199), af::span), spec); });
    const auto pcen = [&](const std::string& what, const std::string& says,
                          const std::function<void(audio::PcenSpec&)>& change) {
        audio::PcenSpec p;
        change(p);
        Refused(what, says, [&] { return audio::Pcen(s, spec, p); });
    };
    using P = audio::PcenSpec;
    pcen("a power of 0", "PCEN's power must be above 0", [](P& p) { p.power = 0.0f; });
    pcen("a bias below 0", "PCEN's bias", [](P& p) { p.bias = -1.0f; });
    pcen("a time constant of 0", "PCEN's time constant", [](P& p) { p.time_constant = 0.0f; });
    pcen("an epsilon of 0", "PCEN's epsilon", [](P& p) { p.epsilon = 0.0f; });
    pcen("a gain that raises silence past float32", "too large for its epsilon", [](P& p) { p.gain = 6.5f; });
    pcen("a gain that is no number", "PCEN's gain", [](P& p) { p.gain = std::numeric_limits<float>::quiet_NaN(); });
}

}  // namespace

int main() {
    return Main("test_oracle_audio_measures", CYXWIZ_AUDIO_MEASURES_FIXTURE, [](const json& fixture) {
        const af::array sounds = Device(fixture.at("sounds"), fixture.at("samples"), fixture.at("clips").get<dim_t>());
        CheckWaveform(fixture, sounds);
        CheckSpectral(fixture, sounds.dims(1));
        CheckChroma(fixture, sounds.dims(1));
        CheckPcen(fixture, sounds.dims(1));
        CheckRefusals(sounds);
    });
}
