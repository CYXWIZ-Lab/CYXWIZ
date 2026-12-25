// Rooms and recorded noise (cyxwiz/audio_dsp.h: Convolve, AddRoomEcho,
// MakeRoomResponses, RecordingPieces) against torchaudio 2.10's fftconvolve and
// NumPy: fixtures/audio_room_torchaudio.json from
// computation_truth/reference/generate_audio_room_fixtures.py, on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND selects. Then what must hold whatever the
// oracle: the direct sound is the clip bit for bit, a clip's padding neither
// sounds nor changes, the clips of a batch never touch each other, and long clips
// and large batches, which are computed in several blocks, give what one block gives.
//
// The tolerances are about ten times the error of the same steps in NumPy's
// float32 (1.4e-7 for the convolution).

#include "audio_oracle.h"

#include <cstdint>

using namespace cyxwiz::test::audio_oracle;
namespace audio = cyxwiz::audio;

namespace {

constexpr double kConvolveTolerance = 1.5e-6;
constexpr double kMadeTolerance = 1e-5;  // CounterNormal's own: log, sqrt and cos of the device

af::array Keys(unsigned long long first, size_t count) {
    std::vector<unsigned long long> keys(count);
    for (size_t k = 0; k < count; ++k) keys[k] = first + k;
    return af::array(static_cast<dim_t>(count), keys.data());
}

void CheckConvolve(const json& fixture) {
    std::cout << "Convolve against torchaudio.functional.fftconvolve\n";
    for (const json& c : fixture.at("convolve")) {
        const dim_t samples = c.at("samples"), clips = c.at("clips"), taps = c.at("taps");
        Compare(c.at("name"),
                audio::Convolve(Device(c.at("waveforms"), samples, clips),
                                Device(c.at("kernel"), taps, c.at("kernels").get<dim_t>())),
                Device(c.at("expected"), samples + taps - 1, clips), kConvolveTolerance);
    }
    const json& c = fixture.at("convolve").at(1);
    af::array loud = Device(c.at("waveforms"), c.at("samples"), c.at("clips"));
    const af::array kernel = Device(c.at("kernel"), c.at("taps"), c.at("kernels").get<dim_t>());
    loud(af::span, 0) = 0.0f;
    loud(af::span, 1) = 1000.0f * loud(af::span, 1);
    Expect(af::allTrue<bool>(audio::Convolve(loud, kernel)(af::span, 0) == 0.0f),
           "a silent clip beside a loud one must stay exactly 0");
}

void CheckEcho(const json& fixture) {
    std::cout << "AddRoomEcho\n";
    const json& c = fixture.at("echo");
    const dim_t samples = c.at("samples"), taps = c.at("taps");
    const std::vector<int> lengths = c.at("lengths");
    const auto clips = static_cast<dim_t>(lengths.size());
    const af::array x = Device(c.at("waveforms"), samples, clips), h = Device(c.at("responses"), taps, clips);
    const af::array expected = Device(c.at("expected"), samples, clips);
    const af::array out = audio::AddRoomEcho(x, h, Lengths(lengths));
    for (dim_t k = 0; k < clips; ++k) {
        const int own = lengths[static_cast<size_t>(k)];
        const af::seq rows(0, own - 1);
        Compare("clip " + std::to_string(k) + ", " + std::to_string(own) + " own samples", out(rows, static_cast<int>(k)),
                expected(rows, static_cast<int>(k)), kConvolveTolerance);
    }
    Expect(SameBits(out(af::seq(lengths[1], af::end), 1), x(af::seq(lengths[1], af::end), 1)),
           "the samples after a clip's own must stay as they are");
    Compare("one room for all clips", audio::AddRoomEcho(x, h(af::span, 1), Lengths(lengths))(af::seq(0, 450), 1),
            expected(af::seq(0, 450), 1), kConvolveTolerance);

    // No echo: a lone direct sound of any size and place, a response of zeros.
    af::array quiet = af::constant(0.0f, taps, clips, f32);
    quiet(40, 0) = -0.3f;
    quiet(static_cast<int>(taps - 1), 1) = 2.0f;
    Expect(SameBits(audio::AddRoomEcho(x, quiet, Lengths(lengths)), x),
           "a response with nothing after its direct sound must give the clip back bit for bit");
}

void CheckMadeRooms(const json& fixture) {
    std::cout << "MakeRoomResponses\n";
    const json& c = fixture.at("made");
    const dim_t taps = c.at("taps");
    std::vector<audio::MadeRoom> rooms;
    for (size_t r = 0; r < c.at("rt60").size(); ++r) {
        const json& ratio = c.at("direct_to_echo_db").at(r);
        rooms.push_back({c.at("rt60").at(r).get<float>(),
                         ratio.is_null() ? std::numeric_limits<float>::infinity() : ratio.get<float>(),
                         std::stoull(c.at("keys").at(r).get<std::string>())});
    }
    const af::array made = audio::MakeRoomResponses(taps, c.at("sample_rate"), rooms);
    const auto count = static_cast<dim_t>(rooms.size());
    Compare("the formula in float64", made, Device(c.at("expected"), taps, count), kMadeTolerance);
    Expect(af::allTrue<bool>(made(0, af::span) == 1.0f), "a made room's direct sound must be exactly 1");
    for (size_t r = 0; r + 1 < rooms.size(); ++r) {
        const af::array tail = made(af::seq(1, af::end), static_cast<int>(r));
        const double db = -10.0 * std::log10(af::sum<double>(tail * tail));
        Expect(std::fabs(db - rooms[r].direct_to_echo_db) < 1e-3,
               "room " + std::to_string(r) + ": direct to echo " + std::to_string(db) + " dB");
    }
    const std::vector<audio::MadeRoom> one = {rooms[1]};
    Compare("a room made alone", audio::MakeRoomResponses(taps, c.at("sample_rate"), one), made(af::span, 1), 1e-6);
}

void CheckPieces(const json& fixture) {
    std::cout << "RecordingPieces\n";
    const json& c = fixture.at("pieces");
    std::vector<audio::RecordingPiece> pieces;
    for (size_t p = 0; p < c.at("firsts").size(); ++p)
        pieces.push_back({c.at("firsts").at(p).get<int64_t>(), c.at("lengths").at(p).get<int64_t>(),
                          c.at("starts").at(p).get<int64_t>()});
    const std::vector<float> recordings = Floats(c.at("recordings"));
    const af::array held(static_cast<dim_t>(recordings.size()), recordings.data());
    const dim_t samples = c.at("samples");
    Expect(SameBits(audio::RecordingPieces(held, pieces, samples),
                    Device(c.at("expected"), samples, static_cast<dim_t>(pieces.size()))),
           "the pieces must be the recordings' samples bit for bit, round and round");
}

// Sizes that take more than one block of frames, group of clips or run of samples.
void CheckLong() {
    std::cout << "long clips and large batches\n";
    {
        constexpr dim_t kSamples = 5'000'000, kFrom = 4'600'000, kTaps = 100;
        const af::array x = audio::CounterNormal(kSamples, Keys(11, 1));
        const af::array h = audio::CounterNormal(kTaps, Keys(12, 1));
        const af::array whole = audio::Convolve(x, h);
        const af::array part = audio::Convolve(x(af::seq(kFrom - (kTaps - 1), kSamples - 1)), h);
        Compare("Convolve, 5,000,000 samples: the end", whole(af::seq(kFrom, af::end)),
                part(af::seq(kTaps - 1, af::end)), kConvolveTolerance);
    }
    {
        constexpr dim_t kClips = 40, kSamples = 3000, kTaps = 65536;
        const af::array x = audio::CounterNormal(kSamples, Keys(0, kClips));
        const af::array h = audio::CounterNormal(kTaps, Keys(100, kClips));
        const af::array all = audio::Convolve(x, h);
        for (const int c : {0, 31, 32, 39})
            Compare("Convolve, 40 clips of 65,536 taps: clip " + std::to_string(c), all(af::span, c),
                    audio::Convolve(x(af::span, c), h(af::span, c)), kConvolveTolerance);
    }
    constexpr dim_t kSamples = 700'000;
    const std::vector<int> lengths = {static_cast<int>(kSamples), 650'001};
    const af::array x = audio::CounterNormal(kSamples, Keys(0, 2));
    const std::vector<float> heard = Host(x);
    const std::vector<float> tail = {1.0f, 0.0f, 0.0f, 0.5f};
    const std::vector<float> echoed = Host(audio::AddRoomEcho(x, af::array(4, tail.data()), Lengths(lengths)));
    std::vector<float> expected = heard;
    for (size_t c = 0; c < lengths.size(); ++c)
        for (size_t i = 3; i < static_cast<size_t>(lengths[c]); ++i)
            expected[c * kSamples + i] += 0.5f * heard[c * kSamples + i - 3];
    Within("AddRoomEcho, 2 x 700,000 samples", Worst(echoed, expected), kConvolveTolerance);

    // Each sample says where it comes from (exact in float32 below 2^24).
    const af::array counted = af::range(af::dim4(900'000), 0, f32);
    const std::vector<audio::RecordingPiece> pieces = {{0, 400'000, 399'990}, {400'000, 500'000, 7}};
    const std::vector<float> taken = Host(audio::RecordingPieces(counted, pieces, kSamples));
    size_t wrong = 0;
    for (size_t p = 0; p < pieces.size(); ++p)
        for (int64_t i = 0; i < kSamples; ++i)
            wrong += taken[p * kSamples + static_cast<size_t>(i)] !=
                     static_cast<float>(pieces[p].first + (pieces[p].start + i) % pieces[p].length);
    Expect(wrong == 0, "RecordingPieces, 2 x 700,000 samples: " + std::to_string(wrong) + " samples are not theirs");
}

void CheckRefusals() {
    std::cout << "refusals\n";
    const af::array x = af::constant(0.1f, 100, 3), h = af::constant(0.1f, 10, 3), own = Lengths({100, 100, 100});
    Refused("two kernels for three clips", "(taps, 3), one per clip",
            [&] { return audio::Convolve(x, af::constant(0.1f, 10, 2)); });
    Refused("whole-number kernels", "real floating-point", [&] { return audio::Convolve(x, af::constant(1, 10, 3, s32)); });
    Refused("two lengths for three clips", "lengths must hold one value per clip",
            [&] { return audio::AddRoomEcho(x, h, Lengths({100, 100})); });
    Refused("two rooms for three clips", "room responses must be",
            [&] { return audio::AddRoomEcho(x, af::constant(0.1f, 10, 2), own); });
    Refused("an rt60 of 0", "room 1: rt60_seconds must be above 0",
            [] { return audio::MakeRoomResponses(100, 8000, {{0.3f, 0.0f, 1}, {0.0f, 0.0f, 2}}); });
    Refused("a ratio that is no number", "room 0: direct_to_echo_db", [] {
        return audio::MakeRoomResponses(100, 8000, {{0.3f, std::numeric_limits<float>::quiet_NaN(), 1}});
    });
    Refused("an echo past float32", "room 0: direct_to_echo_db must be -100 decibels or more",
            [] { return audio::MakeRoomResponses(100, 8000, {{0.3f, -400.0f, 1}}); });
    Refused("no tap", "1 .. 1048576 taps", [] { return audio::MakeRoomResponses(0, 8000, {{0.3f, 0.0f, 1}}); });
    const af::array recordings = af::constant(0.1f, 50);
    Refused("a recording past the end", "piece 0: the recording of 41 samples from 10",
            [&] { return audio::RecordingPieces(recordings, {{10, 41, 0}}, 5); });
    Refused("a start past the recording", "piece 1: it must start inside its recording, 0 .. 9",
            [&] { return audio::RecordingPieces(recordings, {{0, 10, 0}, {40, 10, 10}}, 5); });
    Refused("no recording", "no recordings", [] { return audio::RecordingPieces(af::array(), {{0, 1, 0}}, 5); });
}

}  // namespace

int main() {
    return Main("test_oracle_audio_room", CYXWIZ_AUDIO_ROOM_FIXTURE, [](const json& fixture) {
        CheckConvolve(fixture);
        CheckEcho(fixture);
        CheckMadeRooms(fixture);
        CheckPieces(fixture);
        CheckLong();
        CheckRefusals();
    });
}
