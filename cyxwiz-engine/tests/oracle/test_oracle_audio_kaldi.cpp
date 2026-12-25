// Kaldi's filterbank features and pre-emphasis (cyxwiz/audio_dsp.h: KaldiFbank,
// KaldiFrameCount, Preemphasis) against torchaudio 2.10's compliance.kaldi.fbank
// and functional.preemphasis: fixtures/audio_kaldi_torchaudio.json from
// computation_truth/reference/generate_audio_kaldi_fixtures.py, on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND selects. Then what must hold whatever the
// oracle: silence gives the logarithm's floor, a batch's padding is never read,
// and ten minutes, computed in blocks of frames, give what a short cut of them
// gives within a memory bound.
//
// The tolerances are about ten times the error of the same steps in NumPy's
// float32 (4e-6 for the features: the logarithm of small energies).

#include "audio_oracle.h"

using namespace cyxwiz::test::audio_oracle;
namespace audio = cyxwiz::audio;

namespace {

constexpr double kFbankTolerance = 4e-5;
constexpr double kPreemphasisTolerance = 1e-6;

audio::KaldiFbankSpec KaldiSpecOf(const json& s) {
    audio::KaldiFbankSpec spec;
    spec.sample_rate = s.at("sample_rate");
    spec.frame_length_ms = s.at("frame_length_ms");
    spec.frame_shift_ms = s.at("frame_shift_ms");
    const std::string window = s.at("window");
    spec.window = window == "povey"     ? audio::KaldiWindow::Povey
                  : window == "hann"    ? audio::KaldiWindow::Hann
                  : window == "hamming" ? audio::KaldiWindow::Hamming
                                        : audio::KaldiWindow::Rectangular;
    spec.preemphasis = s.at("preemphasis");
    spec.remove_dc_offset = s.at("remove_dc_offset");
    spec.round_to_power_of_two = s.at("round_to_power_of_two");
    spec.snip_edges = s.at("snip_edges");
    spec.n_mels = s.at("n_mels");
    spec.f_min = s.at("f_min");
    spec.f_max = s.at("f_max");
    spec.use_power = s.at("use_power");
    spec.use_log = s.at("use_log");
    return spec;
}

void CheckFbank(const json& fixture, const af::array& sounds) {
    std::cout << "KaldiFbank against torchaudio.compliance.kaldi.fbank\n";
    const dim_t clips = sounds.dims(1);
    for (const json& c : fixture.at("fbank")) {
        const audio::KaldiFbankSpec spec = KaldiSpecOf(c.at("settings"));
        const dim_t frames = c.at("frames");
        Expect(audio::KaldiFrameCount(spec, sounds.dims(0)) == frames, c.at("name").get<std::string>() + ": frame count");
        Compare(c.at("name"), audio::KaldiFbank(sounds * c.at("scale").get<float>(), spec),
                Device(c.at("expected"), spec.n_mels, frames, clips), kFbankTolerance);
    }
    // The defaults of the struct are the fixture's first case, torchaudio's own.
    const json& first = fixture.at("fbank").at(0);
    Compare("the struct's own defaults", audio::KaldiFbank(sounds, audio::KaldiFbankSpec{}),
            Device(first.at("expected"), 23, first.at("frames").get<dim_t>(), clips), kFbankTolerance);

    const json& c = fixture.at("short");
    const audio::KaldiFbankSpec spec = KaldiSpecOf(c.at("settings"));
    Compare("a clip shorter than a frame, back and forth",
            audio::KaldiFbank(sounds(af::seq(0, c.at("samples").get<int>() - 1), 0), spec),
            Device(c.at("expected"), spec.n_mels, c.at("frames").get<dim_t>()), kFbankTolerance);

    const af::array silence = audio::KaldiFbank(af::constant(0.0f, 1600, 2), audio::KaldiFbankSpec{});
    Compare("silence is ln(1.1920929e-07)", silence, af::constant(-15.942385f, silence.dims(), f32), 1e-6);
}

void CheckLengths(const json& fixture) {
    std::cout << "each clip on its own samples\n";
    const dim_t samples = fixture.at("samples");
    for (const json& c : fixture.at("lengths")) {
        const audio::KaldiFbankSpec spec = KaldiSpecOf(c.at("settings"));
        const std::vector<int> lengths = c.at("lengths");
        const auto clips = static_cast<dim_t>(lengths.size());
        for (size_t k = 0; k < lengths.size(); ++k)
            Expect(audio::KaldiFrameCount(spec, lengths[k]) == c.at("own_frames").at(k).get<int64_t>(),
                   "own frames of clip " + std::to_string(k));
        af::array waves = Device(c.at("waveforms"), samples, clips);
        const af::array expected = Device(c.at("expected"), spec.n_mels, c.at("frames").get<dim_t>(), clips);
        Compare(c.at("name"), audio::KaldiFbank(waves, Lengths(lengths), spec), expected, kFbankTolerance);
        waves(af::seq(lengths[1], af::end), 1) = af::NaN;
        Compare(c.at("name").get<std::string>() + ", NaN after a clip's own samples",
                audio::KaldiFbank(waves, Lengths(lengths), spec), expected, kFbankTolerance);
    }
}

void CheckPreemphasis(const json& fixture, const af::array& sounds) {
    std::cout << "Preemphasis\n";
    const dim_t clips = sounds.dims(1);
    for (const json& c : fixture.at("preemphasis")) {
        const float coefficient = c.at("coefficient");
        Compare("coefficient " + std::to_string(coefficient),
                audio::Preemphasis(sounds, coefficient)(af::seq(0, 399), af::span), Device(c.at("expected"), 400, clips),
                kPreemphasisTolerance);
    }
    Expect(SameBits(audio::Preemphasis(sounds, 0.0f), sounds), "coefficient 0 must change nothing");
    // The batch's padding: its first sample would get -0.97 x the clip's last.
    const std::vector<int> lengths = {100, static_cast<int>(sounds.dims(0))};
    af::array padded = sounds.copy();
    padded(af::seq(100, af::end), 0) = 0.0f;
    const af::array out = audio::Preemphasis(padded, Lengths(lengths));
    Expect(af::allTrue<bool>(out(af::seq(100, af::end), 0) == 0.0f), "the samples after a clip's own must be 0");
    Expect(SameBits(out(af::seq(0, 99), 0), audio::Preemphasis(sounds)(af::seq(0, 99), 0)) &&
               SameBits(out(af::span, 1), audio::Preemphasis(sounds)(af::span, 1)),
           "a clip's own samples must not depend on the lengths");
}

// Ten minutes at 16 kHz: six blocks of 10,485 frames, and ten runs of mirrored
// samples.
void CheckTenMinutes() {
    std::cout << "ten minutes at 16000 Hz\n";
    constexpr dim_t kSamples = 9'600'000, kFrom = 41'900;  // the fourth block ends at 41,940
    const std::vector<unsigned long long> key = {5};
    const af::array clip = audio::CounterNormal(kSamples, af::array(1, key.data()));
    audio::KaldiFbankSpec spec;
    spec.snip_edges = false;
    audio::KaldiFbank(clip(af::seq(0, 15999)), spec).eval();  // compiles the kernels, makes the tables
    af::sync();
    af::deviceGC();
    size_t before = 0, after = 0, buffers = 0, locked = 0, locked_buffers = 0;
    af::deviceMemInfo(&before, &buffers, &locked, &locked_buffers);
    const af::array all = audio::KaldiFbank(clip, spec);
    all.eval();
    af::sync();
    af::deviceMemInfo(&after, &buffers, &locked, &locked_buffers);
    const double megabytes = static_cast<double>(after - before) / (1024.0 * 1024.0);
    std::printf("  %lld frames: %.0f MB of device memory at most\n", static_cast<long long>(all.dims(1)), megabytes);
    Expect(megabytes < 400.0, "ten minutes take " + std::to_string(megabytes) + " MB");  // all frames at once: over 700

    audio::KaldiFbankSpec whole = spec;
    whole.snip_edges = true;  // the same frames, counted from the first sample of the cut
    const dim_t start = kFrom * 160 - 120;
    const af::array cut = audio::KaldiFbank(clip(af::seq(start, start + 160 * 99 + 399)), whole);
    Compare("frames 41,900 .. 41,999 against a cut", all(af::span, af::seq(kFrom, kFrom + 99)), cut, kFbankTolerance);
    const af::array end = audio::KaldiFbank(clip(af::seq(kSamples - 16000, kSamples - 1)), spec);
    Compare("the last 50 frames against the last second", all(af::span, af::seq(static_cast<double>(all.dims(1) - 50), static_cast<double>(all.dims(1) - 1))),
            end(af::span, af::seq(50, 99)), kFbankTolerance);
}

void CheckRefusals(const af::array& sounds) {
    std::cout << "refusals\n";
    const auto with = [&](const std::string& what, const std::string& says,
                          const std::function<void(audio::KaldiFbankSpec&)>& change) {
        audio::KaldiFbankSpec s;
        change(s);
        Refused(what, says, [&] { return audio::KaldiFbank(sounds, s); });
        Expect(audio::KaldiFrameCount(s, sounds.dims(0)) == 0, what + ": no frames");
    };
    using S = audio::KaldiFbankSpec;
    with("a frame of one sample", "frame_length_ms", [](S& s) { s.frame_length_ms = 0.1; });
    with("a frame length that is no number", "frame_length_ms",
         [](S& s) { s.frame_length_ms = std::numeric_limits<double>::quiet_NaN(); });
    with("no shift", "frame_shift_ms", [](S& s) { s.frame_shift_ms = 0.0; });
    with("three mels", "n_mels must be 4", [](S& s) { s.n_mels = 3; });
    with("f_max above half the rate", "f_max (9000", [](S& s) { s.f_max = 9000.0f; });
    with("f_max below f_min", "f_max (0.0", [](S& s) { s.f_max = -8000.0f; });
    with("pre-emphasis above 1", "preemphasis must be 0 .. 1", [](S& s) { s.preemphasis = 1.5f; });
    with("an odd frame without rounding", "is odd", [](S& s) {
        s.sample_rate = 22050;
        s.round_to_power_of_two = false;
    });
    Refused("a clip shorter than a frame", "is too short",
            [&] { return audio::KaldiFbank(sounds(af::seq(0, 398), af::span), S{}); });
    Refused("a pre-emphasis that is no number", "must be a number",
            [&] { return audio::Preemphasis(sounds, std::numeric_limits<float>::quiet_NaN()); });
}

}  // namespace

int main() {
    return Main("test_oracle_audio_kaldi", CYXWIZ_AUDIO_KALDI_FIXTURE, [](const json& fixture) {
        const af::array sounds = Device(fixture.at("sounds"), fixture.at("samples"), fixture.at("clips").get<dim_t>());
        CheckFbank(fixture, sounds);
        CheckLengths(fixture);
        CheckPreemphasis(fixture, sounds);
        CheckTenMinutes();
        CheckRefusals(sounds);
    });
}
