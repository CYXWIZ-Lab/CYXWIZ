// The Data Loader's settings on pictures, sounds and a table of recordings and
// texts (split_row_order.h in their batchers): with none of them set, the rows,
// the batches and what is drawn for each row are the ones recorded before the
// settings were read here; class balancing, views, similar lengths, batches by
// length and the batch size to validate do what they say; and batches made
// ahead are the batches read one by one, bit for bit.

#include "media_set_test_util.h"
#include "oracle/training_oracle_test.h"

#include "../src/core/audio_clip_policy.h"
#include "../src/core/audio_dataset_batcher.h"
#include "../src/core/data_types.h"
#include "../src/core/image_dataset_batcher.h"
#include "../src/core/media_training_recipe.h"
#include "../src/core/prefetch_batcher.h"
#include "../src/core/project_cache_dir.h"
#include "../src/core/sound_reader.h"
#include "../src/core/training_checkpoint.h"
#include "../src/core/training_executor.h"

#include <spdlog/sinks/callback_sink.h>
#include <spdlog/spdlog.h>

#include <arrayfire.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
namespace test = cyxwiz::test;
using cyxwiz::BatcherPhase;
using cyxwiz::LoaderSettings;
using cyxwiz::RowOrderSettings;
using test::PassText;

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "[PASS]" : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

// Recorded from the batchers' own orders (commit 849a236ba): batches of 4, a
// quarter to Validation by split seed 5, shuffle seed 17. Each pass's rows, and
// what was drawn for them: a picture flipped, a window's first sample.
struct RecordedPass {
    const char* rows;
    const char* drawn;
};
constexpr size_t kPasses = 8;
const char* const kPassNames[kPasses] = {"the first epoch", "the next", "epoch 1234", "the one after it",
                                         "epoch 9876543210123 resumed after a batch", "the whole of it", "Validation",
                                         "epoch 1234 with Drop last"};
const RecordedPass kPictures[kPasses] = {
    {"10 11 4 13|2 7 12 8|6 3 5", "0 0 1 1|0 1 0 1|1 0 1"},
    {"4 8 13 11|2 5 6 12|7 3 10", "0 1 0 1|0 0 1 0|0 0 0"},
    {"2 3 13 12|11 10 5 8|7 6 4", "0 0 1 0|0 1 1 1|0 0 1"},
    {"10 5 11 2|8 6 7 12|13 3 4", "1 0 0 0|1 0 1 0|1 0 1"},
    {"5 8 10 3|12 13 6", "1 1 1 0|0 0 1"},
    {"7 11 2 4|5 8 10 3|12 13 6", "0 1 0 1|1 1 1 0|0 0 1"},
    {"0 1 9", "0 0 0"},
    {"2 3 13 12|11 10 5 8", "0 0 1 0|0 1 1 1"}};
const RecordedPass kPicturesInOrder[kPasses] = {
    {"2 3 4 5|6 7 8 10|11 12 13", "0 0 1 1|0 1 0 1|1 0 1"},
    {"2 3 4 5|6 7 8 10|11 12 13", "0 1 0 1|0 0 1 0|0 0 0"},
    {"2 3 4 5|6 7 8 10|11 12 13", "0 0 1 0|0 1 1 1|0 0 1"},
    {"2 3 4 5|6 7 8 10|11 12 13", "1 0 0 0|1 0 1 0|1 0 1"},
    {"6 7 8 10|11 12 13", "1 1 1 0|0 0 1"},
    {"2 3 4 5|6 7 8 10|11 12 13", "0 1 0 1|1 1 1 0|0 0 1"},
    {"0 1 9", "0 0 0"},
    {"2 3 4 5|6 7 8 10", "0 0 1 0|0 1 1 1"}};
const RecordedPass kSounds[kPasses] = {
    {"10 12 4 14|0 7 13 8|6 2 5", "768 181 240 150|7 254 58 472|234 967 452"},
    {"4 8 14 12|0 5 6 13|7 2 10", "54 441 41 37|33 264 931 81|204 1298 640"},
    {"0 2 14 13|12 10 5 8|7 6 4", "5 851 489 46|326 451 423 808|60 343 142"},
    {"10 5 12 0|8 6 7 13|14 2 4", "906 344 804 8|615 1083 388 23|444 17 763"},
    {"5 8 10 2|13 14 6", "450 915 373 778|40 306 86"},
    {"7 12 0 4|5 8 10 2|13 14 6", "190 635 14 806|450 915 373 778|40 306 86"},
    {"1 3 9 11", "335 290 155 110"},
    {"0 2 14 13|12 10 5 8", "5 851 489 46|326 451 423 808"}};
const RecordedPass kSoundsInOrder[kPasses] = {
    {"0 2 4 5|6 7 8 10|12 13 14", "7 967 240 452|234 254 472 768|181 58 150"},
    {"0 2 4 5|6 7 8 10|12 13 14", "33 1298 54 264|931 204 441 640|37 81 41"},
    {"0 2 4 5|6 7 8 10|12 13 14", "5 851 142 423|343 60 808 451|326 46 489"},
    {"0 2 4 5|6 7 8 10|12 13 14", "8 17 763 344|1083 388 615 906|804 23 444"},
    {"6 7 8 10|12 13 14", "86 190 915 373|635 40 306"},
    {"0 2 4 5|6 7 8 10|12 13 14", "14 778 806 450|86 190 915 373|635 40 306"},
    {"1 3 9 11", "335 290 155 110"},
    {"0 2 4 5|6 7 8 10", "5 851 142 423|343 60 808 451"}};
const RecordedPass kSpeech[kPasses] = {
    {"4 7 12 0|8 9 6 5|1 2", ""},
    {"4 9 8 7|2 1 12 0|6 5", ""},
    {"0 12 7 8|4 2 6 9|5 1", ""},
    {"6 0 12 4|5 7 8 1|2 9", ""},
    {"6 1 0 9|12 5", ""},
    {"2 7 8 4|6 1 0 9|12 5", ""},
    {"3 10 11", ""},
    {"0 12 7 8|4 2 6 9", ""}};

const cyxwiz::SampleSplitSettings kSplit{0.75f, 0.25f, 0.0f, false, 5};

RowOrderSettings Loader(const std::function<void(RowOrderSettings&)>& set = {}) {
    RowOrderSettings settings;
    settings.batch_size = 4;
    settings.seed = 17;
    if (set) set(settings);
    return settings;
}

// One type of data: what makes its batcher, and what its batches say of a row.
struct Media {
    std::string name;
    std::function<std::shared_ptr<cyxwiz::IBatcher>(const RowOrderSettings&, bool ahead)> make;
    std::function<std::string(const cyxwiz::Batch&, size_t)> say;
    std::vector<int> classes;  // by row: the class it is balanced by
};

struct Sets {
    std::shared_ptr<const cyxwiz::PreparedImageSet> pictures;
    cyxwiz::DataRegistry::ImageDatasetEntry picture_files;
    cyxwiz::DataRegistry::AudioDatasetEntry sounds, whole;
    test::Recordings speech;
};

// The settings come as a run gives them, after the constructor: what it was
// given stays only as the seed of the changes drawn.
std::vector<Media> AllMedia(const Sets& sets) {
    const auto pictures = [&sets](const RowOrderSettings& settings, bool ahead) {
        auto batcher = std::make_shared<cyxwiz::ImageDatasetBatcher>(sets.pictures, 9, kSplit, false, 17);
        batcher->SetRoleTransform(test::ClassIndexTargets());
        cyxwiz::image::ImageOp flip;
        flip.kind = cyxwiz::image::ImageOpKind::HorizontalFlip;
        cyxwiz::image::ImageAugmentation plan;
        plan.ops = {flip};
        batcher->SetImageTransforms(plan);
        batcher->SetLoader(settings);
        batcher->SetReadAhead(ahead);
        return batcher;
    };
    const auto sounds = [&sets](const RowOrderSettings& settings, bool) {
        auto batcher = std::make_shared<cyxwiz::AudioDatasetBatcher>(sets.sounds, cyxwiz::AudioPreprocessingConfig{}, 9,
                                                                     kSplit, false, 17);
        batcher->SetRoleTransform(test::ClassIndexTargets());
        batcher->SetLoader(settings);
        return batcher;
    };
    const auto changed = [&sets](const RowOrderSettings& settings, bool) {
        cyxwiz::AudioPreprocessingConfig mel = test::SmallMel();
        mel.has_augmentation = true;
        mel.augmentation.gain_probability = mel.augmentation.noise_probability = mel.augmentation.freq_mask_probability = 1;
        mel.augmentation.freq_mask_bins = 3;
        auto batcher = std::make_shared<cyxwiz::AudioDatasetBatcher>(sets.whole, mel, 9, kSplit, false, 17);
        batcher->SetRoleTransform(test::ClassIndexTargets());
        batcher->SetLoader(settings);
        return batcher;
    };
    const auto speech = [&sets](const RowOrderSettings& settings, bool) {
        cyxwiz::TrainingConfiguration run = test::RecordingsConfig(
            sets.speech, {test::SmallMel(), settings.batch_size, kSplit, settings.shuffle, settings.seed});
        run.loader = settings.loader;
        run.drop_last = settings.drop_last;
        run.balance_classes = settings.balance_mode != "none";
        run.balance_mode = settings.balance_mode;
        run.balance_target = settings.balance_target;
        run.balance_seed = static_cast<int>(settings.balance_seed);
        const auto batcher = test::BatchesOf(sets.speech, run);
        batcher->PrepareFittedSteps({}, true);
        return batcher;
    };
    std::vector<int> speakers;
    for (size_t row = 0; row < sets.speech.files.size(); ++row) speakers.push_back(row < 7 ? 0 : row < 11 ? 1 : 2);
    return {{"pictures", pictures, test::Flipped, sets.pictures->Labels()},
            {"sounds", sounds, test::WindowStart, sets.sounds.manifest->Labels()},
            {"sounds of their own length, changed", changed, {}, sets.whole.manifest->Labels()},
            {"speech", speech, {}, speakers}};
}

void Begin(cyxwiz::IBatcher& batcher, uint64_t seed) { batcher.BeginEpoch(seed); }

std::vector<PassText> EightPasses(cyxwiz::IBatcher& batcher, const Media& media) {
    std::vector<PassText> passes;
    const auto read = [&] { passes.push_back(test::ReadPass(batcher, media.say)); };
    read();
    batcher.Reset();
    read();
    Begin(batcher, 1234);
    read();
    batcher.Reset();
    read();
    Begin(batcher, 9876543210123ull);
    batcher.SkipBatches(1);
    read();
    Begin(batcher, 9876543210123ull);
    read();
    batcher.SetPhase(BatcherPhase::Val);
    batcher.Reset();
    read();
    batcher.SetPhase(BatcherPhase::Train);
    batcher.SetDropLast(true);
    Begin(batcher, 1234);
    read();
    return passes;
}

void TestAsBefore(const std::vector<Media>& all) {
    const auto compare = [](const Media& media, const RowOrderSettings& settings, const RecordedPass* recorded,
                            const std::string& what) {
        const auto batcher = media.make(settings, false);
        const auto passes = EightPasses(*batcher, media);
        std::string differs;
        for (size_t p = 0; p < kPasses; ++p) {
            if (passes[p].rows != recorded[p].rows || (media.say && passes[p].drawn != recorded[p].drawn))
                differs += std::string(differs.empty() ? "; other in " : ", ") + kPassNames[p];
            if (!passes[p].last_marked) differs += std::string("; the last batch is not marked in ") + kPassNames[p];
        }
        Check(differs.empty(), what + ": the rows, the batches and the changes drawn are the recorded ones" + differs);
    };
    const auto in_order = Loader([](auto& s) { s.shuffle = false; });
    compare(all[0], Loader(), kPictures, "pictures");
    compare(all[0], in_order, kPicturesInOrder, "pictures without shuffle");
    compare(all[1], Loader(), kSounds, "sounds");
    compare(all[1], in_order, kSoundsInOrder, "sounds without shuffle");
    compare(all[2], Loader(), kSounds, "sounds of their own length");
    compare(all[3], Loader(), kSpeech, "speech");
}

std::vector<std::vector<int>> Batches(const std::string& rows) {
    std::vector<std::vector<int>> batches;
    std::istringstream text(rows);
    for (std::string batch; std::getline(text, batch, '|');) {
        batches.emplace_back();
        std::istringstream line(batch);
        for (int row; line >> row;) batches.back().push_back(row);
    }
    return batches;
}

void TestBalancing(const std::vector<Media>& all) {
    const auto balanced = Loader([](auto& s) { s.balance_mode = "oversample"; });
    for (const Media& media : all) {
        const auto count = [&](const RowOrderSettings& settings) {
            const auto batcher = media.make(settings, false);
            Begin(*batcher, 5);
            std::map<int, int> rows;
            for (const auto& batch : Batches(test::ReadPass(*batcher).rows))
                for (const int row : batch) ++rows[media.classes[static_cast<size_t>(row)]];
            return rows;
        };
        const auto before = count(Loader()), after = count(balanced);
        int most = 0;
        bool uneven = false, even = true;
        for (const auto& [c, rows] : before) {
            most = std::max(most, rows);
            uneven = uneven || rows != before.begin()->second;
        }
        for (const auto& [c, rows] : after) even = even && rows == most;
        Check(uneven && even && after.size() == before.size(),
              media.name + ": Balance classes gives every class as many rows as the largest has (" + std::to_string(most) + ")");

        const auto held_out = media.make(balanced, false);
        const auto plain = media.make(Loader(), false);
        for (auto* batcher : {held_out.get(), plain.get()}) {
            batcher->SetPhase(BatcherPhase::Val);
            batcher->Reset();
        }
        Check(test::ReadPass(*held_out).hashes == test::ReadPass(*plain).hashes, media.name + ": Validation is not balanced");
    }
}

void TestViews(const std::vector<Media>& all) {
    for (const Media& media : all) {
        const auto batcher = media.make(Loader([](auto& s) { s.loader.views_per_row = 2; }), false);
        const auto plain = media.make(Loader(), false);
        Begin(*batcher, 6);
        Begin(*plain, 6);
        const auto views = test::ReadPass(*batcher, media.say), once = test::ReadPass(*plain);
        const auto pairs = Batches(views.rows), rows = Batches(once.rows);
        bool beside = pairs.size() == rows.size() && !rows.empty();
        for (size_t b = 0; b < rows.size() && beside; ++b) {
            beside = pairs[b].size() == 2 * rows[b].size();
            for (size_t i = 0; i < rows[b].size() && beside; ++i)
                beside = pairs[b][2 * i] == rows[b][i] && pairs[b][2 * i + 1] == rows[b][i];
        }
        Check(beside, media.name + ": two views are the same row twice, side by side, by its own number");
        if (!media.say) continue;
        const auto drawn = Batches(views.drawn);
        size_t differ = 0, of = 0;
        for (const auto& batch : drawn)
            for (size_t i = 0; i + 1 < batch.size(); i += 2, ++of) differ += batch[i] != batch[i + 1];
        Check(differ > of / 4, media.name + ": each with changes of its own (" + std::to_string(differ) + " of " +
                                   std::to_string(of) + " pairs differ)");
    }
}

// What the run says it trains on.
void TestRowsCounted(const std::vector<Media>& all) {
    for (const Media& media : all) {
        const auto batcher = media.make(Loader([](auto& s) {
            s.loader.rows = cyxwiz::LoaderSettings::Rows::Share;
            s.loader.rows_share = 0.5;
        }), false);
        const auto whole = media.make(Loader(), false);
        const auto read = [](cyxwiz::IBatcher& b) {
            size_t rows = 0;
            for (const auto& batch : Batches(test::ReadPass(b).rows)) rows += batch.size();
            return rows;
        };
        const size_t counted = batcher->GetNumSamples(), rows = read(*batcher), every = read(*whole);
        Check(counted == rows && rows < every && whole->GetNumSamples() == every,
              media.name + ": of half the rows, those are counted (" + std::to_string(counted) + ", " + std::to_string(rows) +
                  " read, of " + std::to_string(every) + ")");
        batcher->SetPhase(BatcherPhase::Val);
        whole->SetPhase(BatcherPhase::Val);
        Check(batcher->GetNumSamples() == whole->GetNumSamples() && whole->GetNumSamples() > 0,
              media.name + ": and every row of Validation");
    }
}

void TestValidationBatchSize(const std::vector<Media>& all) {
    for (const Media& media : all) {
        const auto rows = [&](const RowOrderSettings& settings) {
            const auto batcher = media.make(settings, false);
            batcher->SetPhase(BatcherPhase::Val);
            batcher->Reset();
            return Batches(test::ReadPass(*batcher).rows);
        };
        const auto small = rows(Loader([](auto& s) { s.loader.validation_batch_size = 2; }));
        const auto large = rows(Loader([](auto& s) { s.loader.validation_batch_size = 100; }));
        std::vector<int> joined;
        for (const auto& batch : small) joined.insert(joined.end(), batch.begin(), batch.end());
        Check(small.size() == 2 && small[0].size() == 2 && large.size() == 1 && large[0] == joined &&
                  std::is_sorted(joined.begin(), joined.end()),
              media.name + ": Validation reads every row in file order, in batches of its own size");
    }
}

// The share of a batch's frames that no recording fills.
double Filler(cyxwiz::IBatcher& batcher, size_t& batches, size_t& widest) {
    double held = 0.0, own = 0.0;
    batches = widest = 0;
    while (!batcher.IsEpochComplete()) {
        const cyxwiz::Batch batch = batcher.GetNextBatch();
        const auto* audio = batch.FindField(cyxwiz::kSpeechAudioField);
        const cyxwiz::Tensor& lengths = audio ? audio->lengths : batch.lengths;
        const size_t frames = (audio ? audio->values : batch.data).Shape()[1];
        const int32_t* values = lengths.ReadData<int32_t>();
        for (size_t i = 0; i < batch.size; ++i) own += values[i];
        held += static_cast<double>(frames * batch.size);
        widest = std::max(widest, frames * batch.size);
        ++batches;
    }
    return 1.0 - own / held;
}

void TestLengths(const std::vector<Media>& all, const fs::path& root) {
    for (const size_t m : {size_t{2}, size_t{3}}) {
        size_t batches = 0, widest = 0;
        double mixed = 0.0, similar = 0.0;
        for (uint64_t epoch = 0; epoch < 8; ++epoch) {
            const auto plain = all[m].make(Loader([](auto& s) { s.batch_size = 2; }), false);
            const auto sorted = all[m].make(Loader([](auto& s) { s.batch_size = 2; s.loader.similar_lengths = true; }), false);
            Begin(*plain, epoch);
            Begin(*sorted, epoch);
            mixed += Filler(*plain, batches, widest) / 8;
            similar += Filler(*sorted, batches, widest) / 8;
        }
        Check(similar < 0.9 * mixed, all[m].name + ": similar lengths leaves less filler (" + std::to_string(mixed) + " to " +
                                         std::to_string(similar) + ")");
        // The longest recordings are 0.18 s (sounds) and 0.68 s (speech).
        const double seconds = m == 2 ? 0.3 : 0.9;
        const auto by_length = all[m].make(Loader([&](auto& s) {
            s.batch_size = 100;
            s.loader.batch_by = LoaderSettings::CountBy::Length;
            s.loader.batch_length = seconds;
        }), false);
        Begin(*by_length, 3);
        const size_t counted = by_length->GetNumBatches();
        (void)Filler(*by_length, batches, widest);
        // A frame every 64 samples, and one more at the end of each recording.
        const double limit = seconds * test::kMediaRate / 64.0;
        Check(batches == counted && batches > 2 && widest > limit / 2 && static_cast<double>(widest) <= limit + 100,
              all[m].name + ": Count by Length holds a batch to its seconds (" + std::to_string(widest) + " frames at most, " +
                  std::to_string(std::lround(limit)) + " asked)");
    }

    for (const size_t m : {size_t{0}, size_t{1}}) {
        const auto by_length = Loader([](auto& s) {
            s.loader.batch_by = LoaderSettings::CountBy::Length;
            s.loader.batch_length = 0.05;
        });
        // As Compile says of them: a batch holds batch_size rows.
        const auto batcher = all[m].make(by_length, false), by_rows = all[m].make(Loader(), false);
        Begin(*batcher, 1);
        Begin(*by_rows, 1);
        Check(test::ReadPass(*batcher).rows == test::ReadPass(*by_rows).rows,
              all[m].name + ", all of one size: Count by Length changes nothing");
    }
    std::string refused;
    try {
        (void)all[1].make(Loader([](auto& s) { s.loader.weight_column = "importance"; }), false);
    } catch (const std::exception& e) {
        refused = e.what();
    }
    Check(refused.find("'importance'") != std::string::npos, "sounds have no weight column: " + refused);

    // Six recordings of 1.2 s; in three of them a sound of 0.2 s, else of 1 s.
    for (size_t row = 0; row < 6; ++row) {
        std::vector<float> sound(9600);
        for (size_t t = 0; t < sound.size(); ++t) sound[t] = t % 2 ? 0.0005f : -0.0005f;
        const auto tone = test::Tone(row % 2 ? 1600 : 8000, 400.0 + 50.0 * static_cast<double>(row), test::kMediaRate);
        for (size_t t = 0; t < tone.size(); ++t) sound[800 + t] += tone[t];
        test::WriteAudio(root / "quiet" / (row < 3 ? "a" : "b") / ("r" + std::to_string(row) + ".wav"), test::kWav,
                         test::kMediaRate, sound);
    }
    cyxwiz::DataRegistry::AudioDatasetEntry entry;
    entry.folder_path = root / "quiet";
    entry.labeled_subdirs = true;
    entry.target_sr = test::kMediaRate;
    entry.clip_mode = cyxwiz::AudioClipMode::Whole;
    cyxwiz::LoadAudioManifest(entry);
    cyxwiz::AudioPreprocessingConfig mel = test::SmallMel();
    mel.voice_activity.emplace();
    cyxwiz::AudioDatasetBatcher quiet(entry, mel, 6, {1.0f, 0.0f, 0.0f, false, 5}, true, 17);
    quiet.SetRoleTransform(test::ClassIndexTargets());
    quiet.SetLoader(Loader([](auto& s) {
        s.loader.similar_lengths = true;
        s.loader.batch_by = LoaderSettings::CountBy::Length;
        s.batch_size = 100;
        s.loader.batch_length = 2.0;
    }));
    const size_t of_the_files = quiet.GetNumBatches();
    quiet.PrepareData();
    Check(of_the_files == 6 && quiet.GetNumBatches() == 4,
          "a recording is as long as Voice Activity leaves it: the three short ones share a batch (" +
              std::to_string(of_the_files) + " batches, then " + std::to_string(quiet.GetNumBatches()) + ")");
}

// Everything a run asks of a batcher, in the order it asks: passes to their
// end, one left in the middle, a resume, Validation between two epochs.
std::vector<PassText> RunPasses(cyxwiz::IBatcher& batcher, const Media& media) {
    auto passes = EightPasses(batcher, media);
    Begin(batcher, 77);
    (void)batcher.GetNextBatch();
    Begin(batcher, 78);
    passes.push_back(test::ReadPass(batcher, media.say));
    Begin(batcher, 79);
    (void)batcher.GetNextBatch();
    batcher.SkipBatches(1);
    passes.push_back(test::ReadPass(batcher, media.say));
    Begin(batcher, 80);
    (void)batcher.GetNextBatch();
    batcher.SetPhase(BatcherPhase::Val);
    batcher.Reset();
    passes.push_back(test::ReadPass(batcher, media.say));
    batcher.SetPhase(BatcherPhase::Train);
    Begin(batcher, 81);
    passes.push_back(test::ReadPass(batcher, media.say));
    Begin(batcher, 82);
    (void)batcher.GetNextBatch();  // and the run is stopped here
    return passes;
}

void TestMadeAhead(const std::vector<Media>& all) {
    const auto everything = Loader([](auto& s) {
        s.balance_mode = "weighted_sampler";
        s.loader.views_per_row = 2;
        s.loader.similar_lengths = true;
        s.loader.validation_batch_size = 2;
        s.loader.batches_per_epoch = 5;
    });
    for (const Media& media : all)
        for (const bool settings_on : {false, true}) {
            const RowOrderSettings settings = settings_on ? everything : Loader();
            const auto one_by_one = media.make(settings, false);
            const auto expected = RunPasses(*one_by_one, media);
            const std::string with = settings_on ? " (balanced, two views, five batches an epoch)" : "";
            std::vector<PassText> ahead;
            {
                cyxwiz::PrefetchBatcher prefetch(media.make(settings, true), 2, media.name);
                ahead = RunPasses(prefetch, media);
            }
            std::string differs;
            for (size_t p = 0; p < expected.size(); ++p)
                if (ahead[p] != expected[p]) differs += " " + std::to_string(p);
            Check(differs.empty(), media.name + ": batches made ahead are the batches read one by one, bit for bit" + with + differs);
        }
}

size_t HeldBytes() {
    size_t allocated = 0, buffers = 0, held = 0, held_buffers = 0;
    af::sync();
    af::deviceMemInfo(&allocated, &buffers, &held, &held_buffers);
    return held;
}

// While batches are made ahead the model computes on the same device, and the
// debugger asks the same source for rows of its own.
void TestBesideTheModel(const std::vector<Media>& all) {
    const af::Backend backend = af::getActiveBackend();
    const int device = af::getDevice();
    for (const Media& media : all) {
        const size_t before = HeldBytes();
        {
            const auto one_by_one = media.make(Loader(), false);
            const auto expected = RunPasses(*one_by_one, media);
            const std::vector<size_t> asked = {3, 0};
            const auto rows = one_by_one->GetSourceSamples(asked);
            const uint64_t shown = rows ? test::BatchHash(*rows) : 0;
            std::atomic<int> wrong_steps{0}, wrong_rows{0}, steps{0};
            const auto beside = [&](auto work, std::atomic<int>& wrong, const std::atomic<bool>& over) {
                return std::thread([&, work] {
                    try {
                        af::setBackend(backend);
                        af::setDevice(device);
                        do {
                            wrong += work() ? 0 : 1;
                            ++steps;
                        } while (!over);
                    } catch (const std::exception& e) {
                        std::printf("beside the batches: %s\n", e.what());
                        ++wrong;
                    }
                });
            };
            const auto step = [] {
                const af::array x = af::moddims(af::range(af::dim4(64 * 64)), 64, 64) / 4096.0f;
                return af::sum<float>(af::matmul(x.T(), x)) + af::sum<float>(af::abs(af::fft(x)));
            };
            const float value = step();
            int differ = 0;
            for (int i = 0; i < 5; ++i) {
                cyxwiz::PrefetchBatcher prefetch(media.make(Loader(), true), 3, media.name);
                std::atomic<bool> over{false};
                std::thread model = beside([&] { return step() == value; }, wrong_steps, over);
                std::thread debugger = beside([&] {
                    const auto again = prefetch.GetSourceSamples(asked);
                    return again.has_value() == rows.has_value() && (!again || test::BatchHash(*again) == shown);
                }, wrong_rows, over);
                differ += RunPasses(prefetch, media) != expected;
                over = true;
                model.join();
                debugger.join();
            }
            Check(differ == 0 && wrong_steps == 0 && wrong_rows == 0,
                  media.name + ": made ahead beside a model at work and rows asked for, all three are right (" +
                      std::to_string(differ) + ", " + std::to_string(wrong_steps) + " and " + std::to_string(wrong_rows) +
                      " wrong of 5 rounds and " + std::to_string(steps) + " steps)");
        }
        Check(HeldBytes() == before, media.name + ": nothing stays on the device (" + std::to_string(HeldBytes()) + " bytes, " +
                                         std::to_string(before) + " before)");
    }
}

cyxwiz::TrainingConfiguration RunOf(const std::string& name, std::vector<size_t> input, const fs::path& root) {
    cyxwiz::TrainingConfiguration config;
    config.is_valid = true;
    config.dataset_name = name;
    config.input_shape = std::move(input);
    config.input_size = 1;
    for (const size_t d : config.input_shape) config.input_size *= d;
    config.output_size = 3;
    config.loss_type = gui::NodeType::CrossEntropyLoss;
    config.optimizer_type = gui::NodeType::SGD;
    config.learning_rate = 0.1f;
    config.has_data_split = true;
    config.train_ratio = 0.75f;
    config.val_ratio = 0.25f;
    config.test_ratio = 0.0f;
    config.model_seed = 7;
    config.dataloader_seed = 17;
    config.batch_size = 4;
    config.epochs = 3;
    config.log_interval = 1;
    config.save_best_checkpoint = false;
    config.early_stopping_patience = 0;
    config.strict_execution = true;
    config.checkpoint_dir = (root / "checkpoints" / name).string();
    config.preprocessing.has_onehot = true;
    config.preprocessing.num_classes = 3;
    config.target.required_by_objective = true;
    config.target.origin = cyxwiz::TargetOrigin::DatasetStructure;
    config.dataset_roles.train = {};
    cyxwiz::CompiledLayer flatten, dense;
    flatten.type = gui::NodeType::Flatten;
    dense.type = gui::NodeType::Dense;
    dense.units = 3;
    config.layers = {flatten, dense};
    return config;
}

// The recipes a run is made by: the losses of three epochs, Train's batch by
// batch and Validation's, with batches made ahead and without, on every core and
// on two Worker threads.
void TestRuns(const Sets& sets, const fs::path& root) {
    size_t queues = 0;   // batch queues started, as the log says
    size_t stop_at = 0;  // stopped after so many losses; 0: not
    const auto sink = std::make_shared<spdlog::sinks::callback_sink_mt>([&queues](const spdlog::details::log_msg& line) {
        queues += std::string_view(line.payload.data(), line.payload.size()).find("started async queue") != std::string_view::npos;
    });
    spdlog::default_logger()->sinks().push_back(sink);
    const auto train = [&](const cyxwiz::TrainingRecipe& recipe, cyxwiz::TrainingConfiguration config, int prefetch, int workers = 0) {
        config.num_workers = workers;
        config.prefetch_factor = prefetch;
        queues = 0;
        std::vector<float> losses;
        std::string error;
        const auto executor = recipe.make(std::move(config), 4, error);
        Check(executor != nullptr, "the run is made " + error);
        if (!executor) return losses;
        executor->Train(
            3, 4,
            [&](int, int, int, float loss, float) {
                losses.push_back(loss);
                if (losses.size() == stop_at) executor->Stop();
            },
            [&](int, float loss, float, float val_loss, float, float) { losses.insert(losses.end(), {loss, val_loss}); }, nullptr);
        return losses;
    };
    auto pictures = RunOf("pictures", {4, 4, 3}, root);
    pictures.preprocessing_domain = cyxwiz::PreprocessingDomain::Image;
    pictures.image_preprocessing.resize_mode = cyxwiz::ResizeMode::Exact;
    pictures.image_preprocessing.target_width = pictures.image_preprocessing.target_height = 4;
    auto sounds = RunOf("sounds", {160}, root);
    sounds.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
    const cyxwiz::TrainingRecipe recipes[] = {cyxwiz::ImageTrainingRecipe(sets.picture_files), cyxwiz::AudioTrainingRecipe(sets.sounds)};
    const cyxwiz::TrainingConfiguration* configs[] = {&pictures, &sounds};
    for (size_t i = 0; i < 2; ++i) {
        const std::string name = i ? "a run on sounds" : "a run on pictures";
        const auto plain = train(recipes[i], *configs[i], 0);
        Check(queues == 0, name + ": Prefetch 0, no batches made ahead");
        const auto ahead = train(recipes[i], *configs[i], 2);
        Check(queues >= 6, name + ": Prefetch 2, a queue for each pass over Train and Validation (" + std::to_string(queues) + ")");
        Check(plain.size() == 3 * (3 + 2) && ahead == plain, name + ": the same losses made ahead (" +
                                                                 std::to_string(plain.size()) + " of them)");
        Check(train(recipes[i], *configs[i], 2, 2) == plain, name + ": and with two Worker threads");
        const size_t before = HeldBytes();
        train(recipes[i], *configs[i], 2);
        stop_at = 2;
        const auto stopped = train(recipes[i], *configs[i], 2);
        stop_at = 0;
        Check(stopped.size() >= 2 && stopped.size() < plain.size() && HeldBytes() == before,
              name + ": ended or stopped, it leaves nothing on the device (" + std::to_string(HeldBytes()) + " bytes, " +
                  std::to_string(before) + " before)");
        auto balanced = *configs[i];
        balanced.balance_classes = true;
        balanced.balance_mode = "oversample";
        const auto more = train(recipes[i], balanced, 2);
        Check(more.size() > plain.size() && more == train(recipes[i], balanced, 0),
              name + ": Balance classes adds the rows it draws (" + std::to_string(more.size()) + " losses)");
    }
    spdlog::default_logger()->sinks().pop_back();
}

// Batches cut by length: epochs differ in how many they have, and the
// optimizer's schedule was laid by the first one's. The run goes to its end,
// the rate staying the last one if it takes more steps, and a run resumed at
// an epoch of another number of batches goes on with the same schedule.
void TestScheduleByLength(const Sets& sets, const fs::path& root) {
    auto config = RunOf("whole sounds", {static_cast<size_t>(cyxwiz::AudioSetClipSamples(sets.whole)), 1}, root);
    config.preprocessing_domain = cyxwiz::PreprocessingDomain::Audio;
    config.audio_preprocessing.clip_mode = cyxwiz::AudioClipMode::Whole;
    config.audio_preprocessing.clip_samples = cyxwiz::AudioSetClipSamples(sets.whole);
    config.layers[0].type = gui::NodeType::GlobalAvgPool;
    config.layers[0].input_shape = config.input_shape;
    config.layers[0].output_shape = config.layers[1].input_shape = {1};
    config.layers[1].output_shape = {3};
    config.batch_size = 100;
    config.loader.batch_by = LoaderSettings::CountBy::Length;
    config.loader.batch_length = 0.4;
    config.epochs = 12;
    config.warmup_ratio = 0.25f;
    const auto recipe = cyxwiz::AudioTrainingRecipe(sets.whole);
    struct Ran {
        std::vector<int> batches;   // by epoch
        std::vector<float> losses;  // by epoch
        cyxwiz::TrainingMetrics metrics;
    };
    const auto train = [&](const std::string& schedule, const std::string& folder, const fs::path& resume) {
        auto run = config;
        run.lr_schedule = schedule;
        std::string error;
        Ran ran;
        const auto executor = recipe.make(std::move(run), 100, error);
        Check(executor != nullptr, "the run is made " + error);
        if (!executor) return ran;
        cyxwiz::RunIdentity identity;
        identity.run_id = "by-length";
        executor->SetRunFolder(root / folder);
        executor->EnableResumeCheckpoints(identity, 100);
        if (!resume.empty()) executor->SetResumeFrom(resume);
        executor->Train(
            12, 100,
            [&](int epoch, int, int total, float, float) {
                ran.batches.resize(12);
                ran.batches[static_cast<size_t>(epoch - 1)] = total;
            },
            [&](int, float loss, float, float, float, float) { ran.losses.push_back(loss); }, nullptr);
        ran.metrics = executor->GetMetrics();
        return ran;
    };
    for (const std::string schedule : {"one_cycle", "warmup_cosine"}) {
        const Ran straight = train(schedule, "by_length_" + schedule, {});
        int steps = 0, other = 0;  // `other`: the last epoch of another number of batches than the first
        std::string counts;
        for (size_t e = 0; e < straight.batches.size(); ++e) {
            steps += straight.batches[e];
            counts += " " + std::to_string(straight.batches[e]);
            if (straight.batches[e] != straight.batches[0]) other = static_cast<int>(e) + 1;
        }
        const int laid = straight.batches.empty() ? 0 : 12 * straight.batches[0];
        Check(other > 1 && steps > laid, schedule + ": the epochs have" + counts + " batches, more than 12 times the first's");
        Check(straight.metrics.terminal_status == "completed" && straight.metrics.optimizer_step_count == steps &&
                  straight.metrics.scheduler_step_count == laid,
              schedule + ": the run goes past the schedule's end to its own (" + std::to_string(straight.metrics.optimizer_step_count) +
                  " steps, a schedule of " + std::to_string(straight.metrics.scheduler_step_count) + ") " +
                  straight.metrics.terminal_reason);
        const fs::path from = root / ("by_length_" + schedule) / cyxwiz::TrainingResumeCheckpointName(other, 0);
        const Ran resumed = train(schedule, "by_length_resumed_" + schedule, from);
        const std::vector<float> rest(straight.losses.begin() + std::min<std::ptrdiff_t>(other - 1, std::ssize(straight.losses)),
                                      straight.losses.end());
        Check(resumed.metrics.terminal_status == "completed" && !rest.empty() && resumed.losses == rest &&
                  resumed.metrics.learning_rate == straight.metrics.learning_rate,
              schedule + ": resumed at epoch " + std::to_string(other) + " it goes on as the straight run did " +
                  resumed.metrics.terminal_reason);
    }
}

}  // namespace

int main() {
    if (!test::BeginTrainingOracleTest("test_media_loader")) return 1;
    const fs::path root = fs::temp_directory_path() / "cyxwiz_test_media_loader";
    fs::remove_all(root);
    cyxwiz::SetProjectCacheRoot(root / "project");
    cyxwiz::TypesOfData::Instance().SetReader(cyxwiz::kSoundType, cyxwiz::MakeSoundReader);
    try {
        Sets sets;
        sets.pictures = test::WritePictureSet(root / "pictures", &sets.picture_files);
        sets.sounds = test::WriteSoundSet(root / "sounds", cyxwiz::AudioClipMode::Random, 0.02f);
        sets.whole = test::WriteSoundSet(root / "whole", cyxwiz::AudioClipMode::Whole, 0.0f);
        sets.speech = test::WriteSpeechSet(root / "speech");
        const auto all = AllMedia(sets);
        TestAsBefore(all);
        TestBalancing(all);
        TestViews(all);
        TestValidationBatchSize(all);
        TestRowsCounted(all);
        TestLengths(all, root);
        TestMadeAhead(all);
        TestBesideTheModel(all);
        TestRuns(sets, root);
        TestScheduleByLength(sets, root);
    } catch (const std::exception& e) {
        Check(false, std::string("no exception: ") + e.what());
    }
    std::error_code ignored;
    fs::remove_all(root, ignored);
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
