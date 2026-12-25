// A trained noise removal model that cleans recordings (clean_model.h; TOFIX251
// 251.21d), loaded from a checkpoint folder alone:
//
//   - What the checkpoint says about itself, with no data set loaded.
//   - A recording of any length comes out as long as it went in, from one
//     sample to several pieces.
//   - A model whose mask of a frame comes from that frame alone gives, in
//     pieces, what it gives for the whole recording in one go; and its Normalize
//     scales by the statistics the run kept.
//   - A model made for one clip length gets such clips, a short or last one
//     with silence after it.
//   - The refusals: no noise removal run, nothing kept about the features,
//     another version of them, no statistics; a graph whose recorded noises are
//     not here is not refused.
//   - Stopped before a batch of pieces.
//
// No training: checkpoints of the graphs' first weights. Runs on the device
// CYXWIZ_TEST_ARRAYFIRE_BACKEND asks for.

#include "clean_checkpoint_test_util.h"
#include "speaker_checkpoint_test_util.h"
#include "oracle/training_oracle_test.h"

#include "../src/core/clean_model.h"
#include "../src/core/project_cache_dir.h"
#include "../src/gui/loaders/data_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
namespace made_of = cyxwiz::test::clean_checkpoint;
namespace noisy = cyxwiz::test::noise_graph;
using cyxwiz::CleanModel;
using cyxwiz::SoundPieces;
using made_of::Made;
using noisy::kRate;
using noisy::NoiseRemovalGraph;
using noisy::T;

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
    for (size_t i = 0; i < a.size(); ++i) most = std::max(most, std::fabs(static_cast<double>(a[i]) - b[i]));
    return most;
}

std::vector<float> Cleaned(CleanModel& model, const std::vector<float>& heard, const SoundPieces& pieces) {
    std::vector<float> cleaned;
    if (!model.Clean(heard, pieces, cleaned)) throw std::runtime_error("stopped, and nothing asked it to");
    return cleaned;
}

std::vector<float> Recording(size_t samples) { return made_of::Noisy(made_of::Voice(samples)); }

void Refuses(const Made& made, const fs::path& root, const std::string& words) {
    const fs::path folder = made.Save(root);
    std::string said = "it loaded";
    try {
        (void)CleanModel::Load(folder);
    } catch (const std::exception& e) {
        said = e.what();
    }
    Check(Has(said, words), "refused: " + said + (Has(said, words) ? "" : "\n       expected: " + words));
}

void TestFacts(const fs::path& root) {
    std::puts("what a checkpoint says");
    const auto model = CleanModel::Load(Made(NoiseRemovalGraph().g).Save(root));
    const auto& facts = model->About();
    Check(facts.sample_rate == kRate && facts.input == "Spectrogram" && facts.trained_samples == 2000 &&
              facts.mask_frames && facts.mask_frames->Bins() == 65 && facts.mask_frames->HopLength() == noisy::kHop &&
              !facts.complex_mask && !facts.trained_without_silence,
          "the rate, the feature, the clips and the mask's frames");
    Check(facts.any_length && facts.pieces.piece == 10 * kRate && facts.pieces.step == 9 * kRate,
          "a GRU takes any length: pieces of 10 s that share one second");
    const auto longer = CleanModel::Load(Made(NoiseRemovalGraph().g, {kRate, 15 * kRate}).Save(root));
    Check(longer->About().any_length && longer->About().pieces.piece == 15 * kRate,
          "trained on clips of 15 s: pieces of 15 s");
    noisy::NoiseRemoval complex = NoiseRemovalGraph();
    complex.g.Node(complex.mask).parameters["mask"] = "complex";
    complex.g.Node(complex.head).parameters["units"] = "130";
    complex.g.Node(complex.si_sdr).parameters["zero_mean"] = "true";
    const auto other = CleanModel::Load(Made(complex.g).Save(root));
    Check(other->About().complex_mask && other->About().zero_mean && !facts.zero_mean,
          "a Complex mask, and a loss that takes each clip's mean off");
    const auto whole =
        CleanModel::Load(Made(NoiseRemovalGraph().g, {kRate, 30000, cyxwiz::AudioClipMode::Whole, 4000}).Save(root));
    Check(whole->About().any_length && whole->About().trained_samples == 30000, "trained on whole recordings");
}

void TestLengths(const fs::path& root) {
    std::puts("recordings of every length");
    const auto model = CleanModel::Load(Made(NoiseRemovalGraph().g).Save(root));
    const SoundPieces& own = model->About().pieces;
    bool finite = true, as_long = true, there = true;
    std::string lengths;
    for (const size_t samples : {1, 31, 64, 65, 500, 2000, 79999, 80000, 80001, 80032, 200000}) {
        const auto heard = Recording(samples);
        const auto cleaned = Cleaned(*model, heard, own);
        as_long = as_long && cleaned.size() == samples;
        finite = finite && std::all_of(cleaned.begin(), cleaned.end(), [](float v) { return std::isfinite(v); });
        // A mask of first weights is about a half everywhere: the sound is not lost.
        double in = 0.0, out = 0.0;
        for (const float v : heard) in += static_cast<double>(v) * v;
        for (const float v : cleaned) out += static_cast<double>(v) * v;
        if (samples >= 500) there = there && out > 0.05 * in && out < in;
        lengths += (lengths.empty() ? "" : ", ") + std::to_string(samples);
    }
    Check(as_long, "as long as they went in: " + lengths + " samples");
    Check(finite && there, "and a sound in every one");
    Check(Cleaned(*model, Recording(200000), own) == Cleaned(*model, Recording(200000), own),
          "the same recording gives the same sound");
    std::vector<float> nothing{1.0f};
    Check(model->Clean({}, own, nothing) && nothing.empty(), "no sound gives none");
}

void TestPieces(const fs::path& root) {
    std::puts("in pieces as in one go");
    Made made(made_of::FrameByFrameGraph().g);
    const auto model = CleanModel::Load(made.Save(root));
    // A frame reaches 64 samples to each side of its middle, and what is
    // mirrored past an end 64 more: 128. A quarter of the 800 shared is 200.
    const SoundPieces pieces = SoundPieces::Of(3200, 800, noisy::kHop);
    for (const size_t samples : {3201, 9000, 31234}) {
        const auto heard = Recording(samples);
        const auto whole = Cleaned(*model, heard, SoundPieces::Of(static_cast<int64_t>(samples), 0, 1));
        const auto parts = Cleaned(*model, heard, pieces);
        Check(Apart(parts, whole) < 1e-5, std::to_string(samples) + " samples in " +
                                              std::to_string(pieces.Count(static_cast<int64_t>(samples))) +
                                              " pieces: as in one go (" + std::to_string(Apart(parts, whole)) + " apart)");
    }
    // Too little of it shared, and the seams show.
    const auto heard = Recording(31234);
    const auto whole = Cleaned(*model, heard, SoundPieces::Of(31234, 0, 1));
    const double seams = Apart(Cleaned(*model, heard, SoundPieces::Of(3200, 32, noisy::kHop)), whole);
    Check(seams > 1e-4, "pieces that share 32 samples differ at their ends (" + std::to_string(seams) + ")");

    // The kept statistics scale its input: others give another mask.
    auto& mean = made.state.preparation.fitted_steps.at(0).state.at("mean");
    for (double& value : mean) value += 3.0;
    const auto moved = CleanModel::Load(made.Save(root));
    Check(Apart(Cleaned(*moved, heard, pieces), Cleaned(*model, heard, pieces)) > 1e-4,
          "Normalize scales by the statistics in the checkpoint");
}

void TestOneLength(const fs::path& root) {
    std::puts("a model made for one length");
    const auto model = CleanModel::Load(Made(made_of::FixedLengthGraph().g).Save(root));
    const auto& facts = model->About();
    Check(!facts.any_length && facts.pieces.piece == 2000 && facts.pieces.step == 1472,
          "a Flatten takes the clips it was trained on: pieces of 2000 samples, sharing a quarter of them or a little more");
    bool as_long = true;
    for (const size_t samples : {1, 700, 2000, 2001, 3472, 3473, 12345})
        as_long = as_long && Cleaned(*model, Recording(samples), facts.pieces).size() == samples;
    Check(as_long, "a recording of any length comes out as long as it went in");
    // The silence that fills a short clip is not sound the clip has: its frames
    // are left out, as in training. Silence in the recording itself is heard.
    std::vector<float> ended = Recording(700);
    const auto filled = Cleaned(*model, ended, facts.pieces);
    ended.resize(2000, 0.0f);
    auto silent_end = Cleaned(*model, ended, facts.pieces);
    silent_end.resize(700);
    const double apart = Apart(filled, silent_end);
    Check(apart > 1e-4, "700 samples keep their own length: not as 700 with silence recorded after them (" +
                            std::to_string(apart) + " apart)");
    std::string said;
    try {
        (void)Cleaned(*model, Recording(5000), SoundPieces::Of(3200, 800, noisy::kHop));
    } catch (const std::logic_error& e) {
        said = e.what();
    }
    Check(Has(said, "pieces of 2000 samples only"), "other pieces are a mistake in the code: " + said);
}

void TestRefusals(const fs::path& root) {
    std::puts("what cannot clean");
    // A classifier of recordings: a loss that compares no sound.
    noisy::Graph classes;
    const int data = classes.Add(T::DataInput, "Clips", {{"file_category", "audio"}, {"dataset_name", "words"},
                                                         {"data_loaded", "true"}, {"configured", "true"}});
    const int split = classes.Add(T::DataSplit, "Split");
    const int loader = classes.Add(T::DataLoader, "Loader", {{"batch_size", "4"}, {"epochs", "1"}});
    const int mel = classes.Add(T::MelSpectrogram, "Mel", {{"n_fft", "256"}, {"hop_length", "128"}, {"n_mels", "12"}});
    const int flat = classes.Add(T::Flatten, "Flat");
    const int scores = classes.Add(T::Dense, "Scores", {{"units", "3"}});
    const int loss = classes.Add(T::CrossEntropyLoss, "Loss");
    const int adam = classes.Add(T::Adam, "Adam");
    classes.Link(data, split);
    classes.Link(split, loader);
    classes.Link(loader, mel);
    classes.Link(mel, flat);
    classes.Link(flat, scores);
    classes.Link(scores, loss);
    classes.Link(loader, loss, 1, 1);
    classes.Link(loss, adam);
    Refuses(Made(classes), root,
            "This model cannot clean a recording: it was not trained to take noise out: no loss compares the sound it "
            "gives with a clean one. Choose a run whose loss is SI-SDR or Multi-Resolution STFT on the clean clips");

    // Its graph does not even compile here: the people it was trained on are not loaded.
    namespace people = cyxwiz::test::speaker_checkpoint;
    const fs::path speaker = people::Made(people::SpeakerGraph("voices", people::EveryPair())).Save(root);
    std::string said;
    try {
        (void)CleanModel::Load(speaker);
    } catch (const std::runtime_error& e) {
        said = e.what();
    }
    Check(Has(said, "This model cannot clean a recording: it was not trained to take noise out"),
          "a speaker model: " + said);

    Made old(NoiseRemovalGraph().g);
    ++old.state.preparation.audio->spec.dsp_version;
    Refuses(old, root, "This model cannot clean a recording: this Engine computes audio features by version ");
    Refuses(old, root, "Train again with this Engine");

    Made no_statistics(NoiseRemovalGraph().g);
    no_statistics.state.preparation.fitted_steps.clear();
    Refuses(no_statistics, root, "the statistics of its Normalize (Per bin) were not kept with it: train again");

    Made no_scale(NoiseRemovalGraph().g);
    no_scale.state.preparation.role_transform.reset();
    Refuses(no_scale, root, "how its Normalize scaled the clips was not kept with it: train again");

    Made no_length(NoiseRemovalGraph().g);
    no_length.state.preparation.audio->clip_samples = 0;
    Refuses(no_length, root, "its checkpoint does not say how long its clips were. Train again");

    said.clear();
    try {
        (void)CleanModel::Load(root / "nothing here");
    } catch (const std::exception& e) {
        said = e.what();
    }
    Check(!said.empty(), "no such folder: " + said);

    // Trained with recorded noises alone, whose data set is not loaded here.
    noisy::NoiseRemoval recorded = NoiseRemovalGraph({{"noise_probability", "0"}, {"recorded_noise_probability", "1"}});
    const int noises = recorded.g.Add(T::DataInput, "Noises", {{"file_category", "audio"}, {"dataset_name", "street"},
                                                               {"data_loaded", "true"}, {"configured", "true"}});
    recorded.g.Link(noises, recorded.augment, 0, 1);
    std::string why = "it cleans";
    try {
        const auto model = CleanModel::Load(Made(recorded.g).Save(root));
        if (Cleaned(*model, Recording(3000), model->About().pieces).size() != 3000) why = "another length";
    } catch (const std::exception& e) {
        why = e.what();
    }
    Check(why == "it cleans", "trained with recorded noises that are not here: " + why);
}

void TestStop(const fs::path& root) {
    std::puts("stopped");
    const auto model = CleanModel::Load(Made(NoiseRemovalGraph().g).Save(root));
    const auto heard = Recording(20000);
    const SoundPieces pieces = SoundPieces::Of(2000, 512, noisy::kHop);
    std::vector<std::pair<int, int>> told;
    std::vector<float> cleaned;
    const bool done = model->Clean(heard, pieces, cleaned, {}, [&](const std::string&, int step, int steps) {
        told.push_back({step, steps});
    });
    const auto count = static_cast<int>(pieces.Count(20000));
    bool in_batches = !told.empty() && told.front() == std::pair{0, count};
    for (size_t i = 1; i < told.size(); ++i)
        in_batches = in_batches && told[i].second == count && told[i].first > told[i - 1].first &&
                     told[i].first - told[i - 1].first <= 4;
    Check(done && in_batches && told.size() < static_cast<size_t>(count),
          std::to_string(count) + " pieces in " + std::to_string(told.size()) +
              " batches of 4 at most, the sound of a training batch");
    int asked = 0;
    Check(!model->Clean(heard, pieces, cleaned, [&] { return ++asked == 3; }) && asked == 3,
          "stopped before the third batch");
    std::vector<float> again;
    Check(model->Clean(heard, pieces, again) && again.size() == heard.size(), "and it cleans again after that");
    bool stopped = false;
    try {
        (void)CleanModel::Load(Made(NoiseRemovalGraph().g).Save(root), [] { return true; });
    } catch (const std::exception& e) {
        stopped = Has(e.what(), "Loading was cancelled");
    }
    Check(stopped, "a load can be stopped too");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_clean_model")) return 1;
    const fs::path root = fs::temp_directory_path() /
                          ("cyxwiz_clean_model_" +
                           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
    cyxwiz::SetProjectCacheRoot(root / "project");
    (void)cyxwiz::loaders::All();  // the loaders install the compiler's dataset hooks
    using Test = void (*)(const fs::path&);
    for (const Test test : {TestFacts, TestLengths, TestPieces, TestOneLength, TestRefusals, TestStop}) {
        try {
            test(root);
        } catch (const std::exception& e) {
            Check(false, std::string("threw: ") + e.what());
        }
    }
    cyxwiz::SetProjectCacheRoot({});
    std::error_code ec;
    fs::remove_all(root, ec);
    std::printf("%s\n", failures ? ("FAILED: " + std::to_string(failures) + " checks").c_str() : "all checks passed");
    return failures ? 1 : 0;
}
