// A column whose cells name sound files, read by a Sound pin
// (core/sound_reader.h): the batches of a table with the files of a set of
// sounds are that set's, bit for bit, also when an epoch is gone on with; a file
// many rows name is decoded once; a table gives sounds beside numbers, classes,
// texts and another column of sounds; numbers that count something in a sound
// (core/counted_list_reader.h) become its frames whatever they were counted in;
// the pitch of a pin is on the same frames; what cannot be read leaves its rows
// out of their part; how long the rows are is known without the features; and
// who asks for no more than that opens no file and waits for no one who does.

#include "data_column_test_util.h"
#include "media_set_test_util.h"
#include "oracle/oracle_test.h"

#include "core/audio_dataset_batcher.h"
#include "core/missing_values.h"
#include "core/normalize_from_training.h"
#include "core/path_text.h"
#include "core/pins_batcher.h"
#include "core/prepared_audio_set.h"
#include "core/project_cache_dir.h"
#include "core/run_pins.h"
#include "core/sound_reader.h"

#include <arrayfire.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <future>
#include <numeric>
#include <thread>

using namespace cyxwiz;
using namespace data_columns_test;
namespace fs = std::filesystem;
using test::kMediaRate;
using test::SmallMel;

namespace {

fs::path root;
constexpr int kHop = 64;

// A run over the pins of `list`, all of them wired, whose Sound pins go through `mel`.
TrainingConfiguration Run(const std::string& list, const fs::path& folder, ColumnReadings readings = {}, const AudioPreprocessingConfig& mel = SmallMel()) {
    TrainingConfiguration run;
    std::string error;
    if (!ParsePins(list, run.loader_pins.pins, error)) throw std::runtime_error(error);
    int id = 100;
    for (const DataPin& pin : run.loader_pins.pins) {
        CompiledFieldPin field;
        field.name = pin.name;
        field.type = pin.type;
        field.pin_id = id++;
        field.role = FieldRole::Input;
        if (pin.type == kNumbersType) field.sample_shape = {pin.columns.size()};
        run.fields.push_back(field);
        if (pin.type == kSoundType) run.loader_pins.sounds[pin.name].features = mel;
        for (const std::string& column : pin.columns) run.loader_pins.column_types[column] = pin.type;
    }
    if (mel.pitch)
        for (const char* name : {"pitch", "voiced"}) {
            CompiledFieldPin field;
            field.name = name;
            field.role = FieldRole::Input;
            field.made_of = "sound";
            run.fields.push_back(field);
        }
    run.loader_pins.folder = PathText(folder);
    run.loader_pins.readings = std::move(readings);
    run.audio_preprocessing = mel;
    run.batch_size = 4;
    run.shuffle = false;
    run.train_ratio = 1.0f, run.val_ratio = run.test_ratio = 0.0f;
    run.dataset_roles.policy.shuffle = false;
    return run;
}

std::shared_ptr<PinsBatcher> Batcher(const TrainingConfiguration& run, const std::shared_ptr<arrow::Table>& table) {
    std::shared_ptr<const LabelPolicy> labels;
    return MakePinsBatcher(run, table, "", run.batch_size, labels);
}

const BatchField& Part(const Batch& batch, const std::string& name) {
    for (const BatchField& field : batch.fields)
        if (field.name == name) return field;
    throw std::runtime_error("the batch has no part " + name);
}
std::vector<float> Floats(const Tensor& tensor) { return {tensor.Data<float>(), tensor.Data<float>() + tensor.NumElements()}; }
std::vector<int32_t> Ints(const Tensor& tensor) { return {tensor.Data<int32_t>(), tensor.Data<int32_t>() + tensor.NumElements()}; }

std::vector<Batch> Pass(IBatcher& batcher) {
    std::vector<Batch> read;
    while (!batcher.IsEpochComplete()) {
        read.push_back(batcher.GetNextBatch());
        if (!read.back().IsValid()) break;
    }
    return read;
}

// The frames of a recording of `samples`: centred windows every kHop samples.
int32_t Frames(size_t samples) { return static_cast<int32_t>(samples / kHop + 1); }

// The set of 15 sounds, and the same files as a table.
void TestSameAsASet() {
    const fs::path folder = root / "set";
    const DataRegistry::AudioDatasetEntry entry = test::WriteSoundSet(folder, AudioClipMode::Whole, 5.0f);
    std::vector<std::optional<std::string>> files, classes;
    for (const AudioManifestRow& row : entry.manifest->rows) {
        files.push_back(row.path);
        classes.push_back(row.path.substr(0, 1));
    }
    const auto table = TableOf({{"file", Texts(files)}, {"class", Texts(classes)}});
    TrainingConfiguration run = Run("sound: sound(file); class: category(class)", folder);
    run.train_ratio = 0.6f, run.val_ratio = run.test_ratio = 0.2f;
    run.shuffle = run.dataset_roles.policy.shuffle = true;
    TrainingConfiguration of_set = run;
    of_set.preprocessing_domain = PreprocessingDomain::Audio;
    of_set.fields.clear(), of_set.loader_pins = {};
    SampleSplitSettings split = AudioTrainingSplit(run);
    split.stratified = false;
    const auto clips = MakeAudioTrainingBatcher(entry, of_set, 4, split);
    const auto pins = Batcher(run, table);
    (void)clips->PrepareFittedSteps({}, true);
    (void)pins->PrepareFittedSteps({}, true);
    bool same = true;
    size_t batches = 0;
    for (const BatcherPhase phase : {BatcherPhase::Train, BatcherPhase::Val, BatcherPhase::Test}) {
        clips->SetPhase(phase), pins->SetPhase(phase);
        clips->BeginEpoch(5), pins->BeginEpoch(5);
        const std::vector<Batch> a = Pass(*clips), b = Pass(*pins);
        same = same && a.size() == b.size();
        for (size_t i = 0; same && i < a.size(); ++i, ++batches) {
            const BatchField& sound = Part(b[i], "sound");
            same = a[i].row_ids == b[i].row_ids && a[i].data.Shape() == sound.values.Shape() && Floats(a[i].data) == Floats(sound.values) &&
                   Ints(a[i].lengths) == Ints(sound.lengths);
        }
    }
    Check(same && batches >= 5, "a column that names the files of a set of sounds gives that set's batches bit for bit, in " + std::to_string(batches) + " batches");
    Check(!pins->SourceSampleName(9).empty() && pins->SourceSampleName(9) == clips->SourceSampleName(9), "and a row goes by its file's name: " + pins->SourceSampleName(9));

    pins->SetPhase(BatcherPhase::Train);
    pins->BeginEpoch(9);
    const std::vector<Batch> whole = Pass(*pins);
    const auto again = Batcher(run, table);
    again->BeginEpoch(9);
    again->SkipBatches(1);
    const std::vector<Batch> rest = Pass(*again);
    bool goes_on = rest.size() + 1 == whole.size();
    for (size_t i = 0; goes_on && i < rest.size(); ++i) goes_on = test::BatchHash(rest[i]) == test::BatchHash(whole[i + 1]);
    Check(goes_on, "an epoch gone on with after a batch gives the others as they would have been");
}

// Recordings r0 ... of 1000 + 130 * i samples.
constexpr size_t Samples(size_t i) { return 1000 + 130 * i; }
void WriteTones(const fs::path& folder, size_t count) {
    for (size_t i = 0; i < count; ++i)
        test::WriteAudio(folder / ("r" + std::to_string(i) + ".wav"), test::kWav, kMediaRate, test::Tone(Samples(i), 180.0 + 20.0 * static_cast<double>(i), kMediaRate));
}

// A file named three ways by nine rows, sounds beside every other built-in type
// a batch can hold on the host, and two columns of sounds.
void TestBesideOthers() {
    const fs::path folder = root / "beside";
    WriteTones(folder / "wavs", 6);
    std::vector<std::optional<std::string>> files, clean, words;
    std::vector<std::optional<double>> size;
    for (size_t i = 0; i < 9; ++i) {
        const std::string name = "r" + std::to_string(i % 3);
        files.push_back(i < 3 ? "wavs/" + name + ".wav" : i < 6 ? name : " wavs/" + name + " ");
        clean.push_back("wavs/r" + std::to_string(3 + i % 3) + ".wav");
        words.push_back("a " + std::string(1 + i, 'b'));
        size.push_back(0.5 * static_cast<double>(i));
    }
    const auto table = TableOf({{"noisy", Texts(files)}, {"clean", Texts(clean)}, {"words", Texts(words)}, {"size", Reals(size)}});
    const auto sounds = SoundsOfColumn(table->column(0), PathText(folder), kMediaRate);
    Check(sounds->entry.files.size() == 3 && sounds->entry.manifest->rows.size() == 3 && sounds->of_row == std::vector<uint32_t>({0, 1, 2, 0, 1, 2, 0, 1, 2}),
          "nine rows that name three files by path, bare name and without the ending are three files");
    Check(SoundsOfColumn(table->column(0), PathText(folder), kMediaRate) == sounds, "the sounds of a column are looked for once");

    TrainingConfiguration run = Run("sound: sound(noisy); clean: sound(clean); text: text(words); size: numbers(size)", folder);
    AudioPreprocessingConfig wide = SmallMel();
    wide.spec.n_mels = 12;
    run.loader_pins.sounds["clean"].features = wide;
    const auto pins = Batcher(run, table);
    const std::vector<Batch> batches = Pass(*pins);
    bool right = batches.size() == 3;
    for (const Batch& batch : batches) {
        const std::vector<int32_t> own = Ints(Part(batch, "sound").lengths), other = Ints(Part(batch, "clean").lengths);
        for (size_t i = 0; i < batch.size; ++i) {
            const auto row = static_cast<size_t>(batch.row_ids[i]);
            right = right && own[i] == Frames(Samples(row % 3)) && other[i] == Frames(Samples(3 + row % 3)) &&
                    Floats(Part(batch, "size").values)[i] == 0.5f * static_cast<float>(row);
        }
        right = right && Part(batch, "sound").values.Shape().back() == 8 && Part(batch, "clean").values.Shape().back() == 12 &&
                Part(batch, "sound").values.Shape()[1] == static_cast<size_t>(*std::max_element(own.begin(), own.end()));
    }
    Check(right, "two columns of sounds, a text and a number share a batch, each sound with its own feature node and its own frames");
    const auto* set = PreparedSoundsOf(pins->Find("sound"));
    Check(set && set->Count() == 3 && PreparedSoundsOf(pins->Find("text")) == nullptr, "the features of a file are kept once, however many rows name it");

    // Rows that hold the same file hold the same features.
    const Tensor values = Part(batches[0], "sound").values;
    const std::vector<float> flat = Floats(values);
    const size_t row = values.NumElements() / 4;
    Check(std::equal(flat.begin(), flat.begin() + row, flat.begin() + 3 * row) && !std::equal(flat.begin(), flat.begin() + row, flat.begin() + row),
          "and rows that name one file are alike");
}

// The texts "ab", "abc" ... of 2 + i % 3 characters with their lengths in frames.
std::vector<int32_t> FramesEach(size_t i) {
    const int32_t frames = Frames(Samples(i));
    std::vector<int32_t> each(2 + i % 3, 3);
    each.back() = frames - 3 * static_cast<int32_t>(each.size() - 1);
    return each;
}

void TestCounted() {
    const fs::path folder = root / "counted";
    WriteTones(folder, 7);
    std::vector<std::optional<std::string>> files, texts, frames, halves, seconds, milliseconds;
    for (size_t i = 0; i < 7; ++i) {
        files.push_back("r" + std::to_string(i) + ".wav");
        texts.push_back(std::string("abcdef").substr(0, 2 + i % 3));
        std::string a, b, c, d;
        for (const int32_t n : FramesEach(i)) {
            a += std::to_string(n) + " ";
            b += std::to_string(2 * n) + " ";  // frames of half the hop
            c += std::to_string(n * static_cast<double>(kHop) / kMediaRate) + " ";
            d += std::to_string(n * 1000.0 * kHop / kMediaRate) + " ";
        }
        frames.push_back(a), halves.push_back(b), seconds.push_back(c), milliseconds.push_back(d);
    }
    const auto read = [&](const std::vector<std::optional<std::string>>& lists, const std::map<std::string, std::string>& reading, const std::string& list) {
        const auto table = TableOf({{"file", Texts(files)}, {"text", Texts(texts)}, {"lasts", Texts(lists)}});
        const auto pins = Batcher(Run(list, folder, {{"lasts", reading}}), table);
        std::vector<std::vector<int32_t>> rows(7);
        for (const Batch& batch : Pass(*pins)) {
            const BatchField& part = Part(batch, "lasts");
            const std::vector<int32_t> values = Ints(part.values), own = Ints(part.lengths);
            for (size_t i = 0; i < batch.size; ++i) {
                const auto from = values.begin() + static_cast<std::ptrdiff_t>(i * part.values.Shape()[1]);
                rows[static_cast<size_t>(batch.row_ids[i])].assign(from, from + own[i]);
            }
        }
        return rows;
    };
    std::vector<std::vector<int32_t>> each;
    for (size_t i = 0; i < 7; ++i) each.push_back(FramesEach(i));
    const std::string all = "sound: sound(file); text: text(text); lasts: number_list(lasts) as=int32";
    const std::string frames_word = std::to_string(kHop / 2), rate = std::to_string(kMediaRate);
    Check(read(frames, {{"counted_in", "mel_frames"}}, all) == each, "numbers counted in the sound's own frames are read as they are");
    Check(read(halves, {{"counted_in", "frames"}, {"hop", frames_word}, {"rate", rate}}, all) == each, "in frames of another hop they become the sound's");
    Check(read(seconds, {{"counted_in", "seconds"}}, all) == each && read(milliseconds, {{"counted_in", "milliseconds"}}, all) == each, "in seconds and in milliseconds too");
    // The sound is the model's business; the numbers need it all the same.
    const auto table = TableOf({{"file", Texts(files)}, {"text", Texts(texts)}, {"lasts", Texts(frames)}});
    TrainingConfiguration unwired = Run(all, folder, {{"lasts", {{"counted_in", "mel_frames"}}}});
    unwired.fields[0].role = FieldRole::Unwired;
    const auto pins = Batcher(unwired, table);
    const Batch batch = pins->GetNextBatch();
    Check(batch.fields.size() == 2 && Ints(Part(batch, "lasts").lengths) == std::vector<int32_t>({2, 3, 4, 2}), "the numbers are fitted to a pin of sounds that nothing is wired to, which is no part of the batch");

    // Off by one or two frames: the last number takes it. Further off: refused.
    auto off = frames;
    off[2] = "3 3 3 " + std::to_string(Frames(Samples(2)) - 9 + 2);
    auto fitted = each;
    Check(read(off, {{"counted_in", "mel_frames"}}, all) == fitted, "a row two frames off is fitted to its sound");
    off[2] = "3 3 3 " + std::to_string(Frames(Samples(2)) - 9 + 7);
    const std::string refused = Refusal([&] { read(off, {{"counted_in", "mel_frames"}}, all); });
    Check(Has(refused, "Pin 'lasts'") && Has(refused, "row 2 ('r2.wav')") && Has(refused, std::to_string(Frames(Samples(2)) + 7)), "one further off is refused with its row, its file and both numbers: " + refused);

    // Not one number a character: the row leaves its part, the others train.
    auto short_of = frames;
    short_of[1] = "5 5";
    const auto rows = read(short_of, {{"counted_in", "mel_frames"}}, all);
    Check(rows[1].empty() && rows[0] == each[0] && rows[6] == each[6], "a row with two numbers for three characters is left out");
    Check(Has(Refusal([&] { read(frames, {{"counted_in", "minutes"}}, all); }), "'minutes'"), "an unknown unit is refused by its name");
    Check(Has(Refusal([&] { read(frames, {{"counted_in", "frames"}, {"hop", "0"}, {"rate", rate}}, all); }), "hop"), "and so is a hop of 0");
    Check(Has(Refusal([&] { read(frames, {{"counted_in", "mel_frames"}}, "lasts: number_list(lasts) as=int32"); }), "no pin of the Data Loader gives one"),
          "numbers that count in a sound need a pin of sounds");
    Check(read(frames, {}, "lasts: number_list(lasts) as=int32") == each, "without that setting they are only numbers");
}

void TestPitch() {
    const fs::path folder = root / "pitch";
    std::vector<std::optional<std::string>> files, who;
    for (size_t i = 0; i < 8; ++i) {
        const std::string name = "p" + std::to_string(i) + ".wav";
        test::WriteAudio(folder / name, test::kWav, kMediaRate, test::Tone(2400 + 200 * i, i % 2 ? 320.0 : 110.0 + static_cast<double>(i), kMediaRate));
        files.push_back(name);
        who.push_back(i % 2 ? "high" : "low");
    }
    const auto table = TableOf({{"file", Texts(files)}, {"who", Texts(who)}});
    AudioPreprocessingConfig mel = SmallMel();
    mel.pitch.emplace();
    mel.pitch->spec.f_min = 60.0f, mel.pitch->spec.f_max = 500.0f;
    TrainingConfiguration run = Run("sound: sound(file); who: category(who)", folder, {}, mel);
    const auto pins = Batcher(run, table);
    const std::vector<FittedStep> steps = pins->PrepareFittedSteps({}, true);
    const auto* names = FindFittedStep(steps, kCategoryValues, "pitch");
    Check(names && names->text.at("values") == std::vector<std::string>({"high", "low"}) && FindFittedStep(steps, kAudioPitchStatistics, "pitch"),
          "the scale of the pitch and the names it is by are kept with the model");
    const Batch batch = pins->GetNextBatch();
    const BatchField &sound = Part(batch, "sound"), &pitch = Part(batch, "pitch"), &voiced = Part(batch, "voiced");
    Check(pitch.values.Shape() == std::vector<size_t>({4, sound.values.Shape()[1], 1}) && voiced.values.Shape() == pitch.values.Shape() && Ints(pitch.lengths) == Ints(sound.lengths),
          "pitch and voiced have the sound's own frames");
    const std::vector<float> heard = Floats(voiced.values), z = Floats(pitch.values);
    Check(std::accumulate(heard.begin(), heard.end(), 0.0f) > 20.0f && std::all_of(z.begin(), z.end(), [](float v) { return std::abs(v) < 8.0f; }),
          "a tone has a pitch, and 110 and 320 Hz are each scaled by their own speaker");
    // A trained model's: the same batch without a fit, and a refusal without its steps.
    const auto later = Batcher(run, table);
    (void)later->PrepareFittedSteps(steps, false);
    Check(Floats(Part(later->GetNextBatch(), "pitch").values) == z, "a trained model's scale gives the same pitch");
    const std::string untold = Refusal([&] { (void)Batcher(run, table)->PrepareFittedSteps({}, false); });
    Check(Has(untold, "rain it again") || Has(untold, "rain again"), "and a model without one is refused: " + untold);
    // Only the pitch is wired: the pin of the sounds is read for it and is no part.
    run.fields[0].role = FieldRole::Unwired;
    const Batch alone = Batcher(run, table)->GetNextBatch();
    Check(alone.fields.size() == 3 && alone.fields[1].name == "pitch" && Floats(Part(alone, "pitch").values) == z, "the pitch is given when nothing reads the sound itself");
}

// What is not there, no sound, or blank leaves its row; the rest trains.
void TestNotRead() {
    const fs::path folder = root / "lost";
    WriteTones(folder, 6);
    std::ofstream(folder / "broken.wav", std::ios::binary) << "no sound at all";
    const std::vector<std::optional<std::string>> files = {"r0.wav", "gone.wav", "r1.wav", "broken.wav", "  ", "r2.wav", "r3.wav", "r0.wav"};
    const auto table = TableOf({{"file", Texts(files)}});
    const TrainingConfiguration run = Run("sound: sound(file)", folder);
    const auto pins = Batcher(run, table);
    std::vector<int64_t> rows;
    for (const Batch& batch : Pass(*pins)) rows.insert(rows.end(), batch.row_ids.begin(), batch.row_ids.end());
    Check(rows == std::vector<int64_t>({0, 2, 5, 6, 7}), "rows whose file is not there, is damaged or is not named are left out");
    std::string why;
    const auto lost = pins->Find("sound")->RowsNotRead(why);
    Check(lost == std::vector<uint32_t>({1, 3, 4}) && Has(why, "3 rows have no sound that can be read") && Has(why, "'gone.wav', which is not there"), "the first is named: " + why);
    const auto sounds = SoundsOfColumn(table->column(0), PathText(folder), 0);
    Check(Has(WhyNoSound(*sounds, *table->column(0), 3), "row 3") && Has(WhyNoSound(*sounds, *table->column(0), 3), "broken.wav") &&
              Has(WhyNoSound(*sounds, *table->column(0), 4), "names no sound file") && WhyNoSound(*sounds, *table->column(0), 0).empty(),
          "and each of the others says why: " + WhyNoSound(*sounds, *table->column(0), 3));
    Check(pins->GetSourceSamples({5})->size == 1 && Has(Refusal([&] { (void)pins->GetSourceSamples({1}); }), "left out"), "a row that was left out is not read alone either");

    const std::string none = Refusal([&] { (void)Batcher(run, TableOf({{"file", Texts({"gone.wav", "also.wav"})}}))->GetNextBatch(); });
    Check(Has(none, "No row of the Train part can be read") && Has(none, "gone.wav"), "a column without one sound is refused: " + none);

    // Files that come, go and change between two runs of one table.
    test::WriteAudio(folder / "gone.wav", test::kWav, kMediaRate, test::Tone(1500, 200.0, kMediaRate));
    test::WriteAudio(folder / "r1.wav", test::kWav, kMediaRate, test::Tone(4000, 200.0, kMediaRate));
    const auto later = Batcher(run, table);
    const std::vector<Batch> again = Pass(*later);
    Check(again.size() == 2 && again[0].row_ids == std::vector<int64_t>({0, 1, 2, 5}) && Ints(Part(again[0], "sound").lengths)[1] == Frames(1500) &&
              Ints(Part(again[0], "sound").lengths)[2] == Frames(4000),
          "the next run reads the files as they are then");
}

void TestNames() {
    const fs::path folder = root / "names";
    WriteTones(folder / "one", 1);
    WriteTones(folder / "two", 1);
    const TrainingConfiguration run = Run("sound: sound(file)", folder);
    const std::string several = Refusal([&] { (void)Batcher(run, TableOf({{"file", Texts({"r0.wav"})}}))->GetNextBatch(); });
    Check(Has(several, "1 name fits more than one sound file") && Has(several, "one/r0.wav") && Has(several, "two/r0.wav"), "a bare name that fits two files is refused: " + several);
    const std::string nowhere = Refusal([&] { (void)Batcher(Run("sound: sound(file)", {}), TableOf({{"file", Texts({"r0.wav"})}}))->GetNextBatch(); });
    Check(Has(nowhere, "Write whole paths"), "a relative name without a folder is refused");
    const auto whole = Batcher(Run("sound: sound(file)", {}), TableOf({{"file", Texts({PathText(folder / "two" / "r0.wav")})}}));
    Check(whole->GetNextBatch().size == 1, "one row with a whole path is a batch of one");
    Check(Has(Refusal([&] { (void)Batcher(run, TableOf({{"file", Texts({"one/r0.wav", std::nullopt})}}))->GetNextBatch(); }), "file"), "an empty cell is refused with the other missing values");
    TrainingConfiguration plain = run;
    plain.loader_pins.sounds.clear();
    Check(Has(Refusal([&] { (void)Batcher(plain, TableOf({{"file", Texts({"one/r0.wav"})}})); }), "Mel Spectrogram"), "a pin with no feature node behind it says what to put there");
    TrainingConfiguration cut = run;
    cut.loader_pins.pins[0].cut_after = 5;
    Check(Has(Refusal([&] { (void)Batcher(cut, TableOf({{"file", Texts({"one/r0.wav"})}})); }), "read whole"), "sounds are not cut");
}

// Compile asks how long the rows are: nothing is prepared for that.
void TestFormatAlone() {
    const fs::path folder = root / "format";
    WriteTones(folder, 5);
    const auto table = TableOf({{"file", Texts({"r0.wav", "r4.wav", "r1.wav", "r2.wav", "none.wav"})}});
    TrainingConfiguration run = Run("sound: sound(file)", folder);
    (void)SoundsOfColumn(table->column(0), PathText(folder), 0);
    const auto formats = PinFormatsOf(run, table, "");
    Check(formats->problem.empty() && formats->pins[0] && formats->pins[0]->steps && formats->pins[0]->longest == static_cast<size_t>(Frames(Samples(4))) &&
              formats->pins[0]->row == std::vector<size_t>({8}),
          "the longest row and the bands are known before the features are made " + formats->problem);
    Check(formats->rows[0] == 4 && formats->unread.empty(), "the row whose file is not there is not counted");
    Check(!fs::exists(folder / "cache"), "nothing is written beside the files");
    run.loader_pins.sounds["sound"].features.spec.hop_length = 2 * kHop;
    Check(PinFormatsOf(run, table, "")->pins[0]->longest == Samples(4) / (2 * kHop) + 1, "another hop gives another length");
    // The rate of the files when none is set, and another one when it is.
    const auto own = SoundsOfColumn(table->column(0), PathText(folder), 0), half = SoundsOfColumn(table->column(0), PathText(folder), kMediaRate / 2);
    Check(own->entry.target_sr == kMediaRate && half->entry.target_sr == kMediaRate / 2 && SoundFrames(*half, SmallMel())[0] < SoundFrames(*own, SmallMel())[0],
          "sounds are read at their own rate unless another is set");
}

// What is kept of the files an earlier reading decoded.
size_t KeptManifests() {
    size_t kept = 0;
    std::error_code none;
    for (const auto& file : fs::directory_iterator(root / "project" / "cache" / "audio", none)) kept += file.is_regular_file() ? 1 : 0;
    return kept;
}

// Compile asks before anybody has read the files, and while somebody does.
void TestNotReadYet() {
    const fs::path folder = root / "unread";
    WriteTones(folder, 5);
    const auto table = TableOf({{"file", Texts({"r0.wav", "r4.wav", "r1.wav", "r2.wav", "none.wav"})}, {"lasts", Texts({"10 6", "12 12", "9 9", "15 5", "1 1"})}});
    TrainingConfiguration run = Run("sound: sound(file); lasts: number_list(lasts) as=int32", folder, {{"lasts", {{"counted_in", "mel_frames"}}}});
    const uint64_t read = FilesReadSoFar();
    const size_t manifests = KeptManifests();
    auto formats = PinFormatsOf(run, table, "");
    Check(formats->problem.empty() && formats->unread == std::vector<size_t>({0}) && !formats->pins[0] && formats->times[0].rate == 0 && formats->rows[0] == 5,
          "before the files are read the rows of the sounds are not known " + formats->problem);
    Check(formats->pins[1] && formats->pins[1]->OneLength() && formats->pins[1]->longest == 2, "how many numbers count their steps is");
    Check(FilesReadSoFar() == read && KeptManifests() == manifests && !KnownSoundsOfColumn(table->column(0), PathText(folder), 0), "and asking reads none of them");
    run.loader_pins.readings["file"][kSampleRateReading] = std::to_string(kMediaRate);
    formats = PinFormatsOf(run, table, "");
    Check(formats->times[0].rate == kMediaRate && formats->times[0].step > 0.0 && formats->times[0].longest == 0, "a rate that was set is known before the lengths");
    run.loader_pins.readings["file"].clear();

    // One reads, and is held where it says how far it is.
    std::promise<void> started, go_on;
    std::shared_future<void> may_go_on = go_on.get_future().share();
    std::atomic<bool> stop_first{false};
    std::string first_said;
    std::thread first([&] {
        bool told = false;
        first_said = Refusal([&] {
            (void)SoundsOfColumn(table->column(0), PathText(folder), 0, [&](size_t, size_t) {
                if (!told) started.set_value();
                told = true;
                may_go_on.wait();
                return !stop_first;
            });
        });
    });
    started.get_future().wait();
    Check(PinFormatsOf(run, table, "")->unread.size() == 1 && !KnownSoundsOfColumn(table->column(0), PathText(folder), 0), "while another reads them, they are not known, and nobody waits");
    const std::string gave_up = Refusal([&] { (void)SoundsOfColumn(table->column(0), PathText(folder), 0, [](size_t, size_t) { return false; }); });
    Check(gave_up == "stopped", "who waits for them leaves when it is stopped: " + gave_up);
    std::shared_ptr<const ColumnSounds> of_second;
    std::thread second([&] { of_second = SoundsOfColumn(table->column(0), PathText(folder), 0); });
    std::this_thread::sleep_for(std::chrono::milliseconds(120));
    stop_first = true;
    go_on.set_value();
    first.join();
    second.join();
    Check(first_said == "stopped" && of_second && of_second->entry.files.size() == 4, "when the first is stopped, the next one reads them: " + first_said);
    Check(KeptManifests() == manifests + 1, "what the first had decoded is kept");

    formats = PinFormatsOf(run, table, "");
    Check(formats->problem.empty() && formats->unread.empty() && formats->pins[0] && formats->pins[1] && formats->pins[1]->OneLength(),
          "once they are read the same question has an answer " + formats->problem);
    run = Run("sound: sound(file)", folder);
    formats = PinFormatsOf(run, table, "");
    Check(formats->pins[0] && formats->pins[0]->longest == static_cast<size_t>(Frames(Samples(4))) && formats->times[0].rate == kMediaRate, "how long the longest is");

    // The rows that a step left, and rows that name another file.
    const uint64_t now = FilesReadSoFar();
    const auto some = TableOf({{"file", Texts({"r1.wav", "none.wav", "r0.wav", "r1.wav"})}});
    formats = PinFormatsOf(run, some, "");
    Check(formats->pins[0] && formats->pins[0]->longest == static_cast<size_t>(Frames(Samples(1))) && formats->rows[0] == 3 && FilesReadSoFar() == now,
          "some of the same files are known without reading them again");
    Check(PinFormatsOf(run, TableOf({{"file", Texts({"r1.wav", "r3.wav"})}}), "")->unread.size() == 1, "one more file is not");

    // Several that look again at once: a file that is not there makes each of them read.
    // What they find is what was known, so the graph is not compiled again for it.
    std::atomic<int> alike{0};
    (void)SoundsOfColumn(table->column(0), PathText(folder), 0, {}, true);
    const uint64_t known = ColumnCheckSourcesGeneration();
    std::vector<std::thread> lookers;
    for (int i = 0; i < 4; ++i)
        lookers.emplace_back([&] {
            (void)Refusal([&] {
                for (int look = 0; look < 25; ++look) {
                    const auto sounds = SoundsOfColumn(table->column(0), PathText(folder), 0, {}, true);
                    if (sounds->entry.files.size() == 4 && sounds->Of(3) && !sounds->Of(4)) ++alike;
                }
            });
        });
    for (std::thread& looker : lookers) looker.join();
    Check(alike == 100, "several that look again at once find the same: " + std::to_string(alike));
    Check(ColumnCheckSourcesGeneration() == known, "looking again and finding the same is no news for Compile");

    // What could not be read is said again, not read again.
    const auto fits_two = TableOf({{"file", Texts({"r0"})}});
    const std::string why = Refusal([&] { (void)SoundsOfColumn(fits_two->column(0), PathText(folder / ".."), 0); });
    TrainingConfiguration above = Run("sound: sound(file)", folder / "..");
    Check(!why.empty() && Has(PinFormatsOf(above, fits_two, "")->problem, why), "why they cannot be read is said without a new look: " + why);
}

// Rows of one value of the Group column stay in one part of the split.
void TestGroups() {
    std::vector<std::optional<std::string>> who;
    std::vector<std::optional<int64_t>> number;
    for (int64_t i = 0; i < 60; ++i) {
        who.push_back("s" + std::to_string(i % 10));
        number.push_back(i);
    }
    TrainingConfiguration run = Run("n: numbers(n)", {});
    run.train_ratio = 0.6f, run.val_ratio = run.test_ratio = 0.2f;
    run.dataset_roles.policy.shuffle = true;
    run.dataset_roles.policy.group_column = "who";
    const auto parts = RunRowParts(run, TableOf({{"n", Whole(number)}, {"who", Texts(who)}}), "");
    bool together = true;
    for (size_t row = 0; row < parts.size(); ++row) together = together && parts[row] == parts[row % 10];
    Check(together && std::count(parts.begin(), parts.end(), int8_t{1}) > 0 && std::count(parts.begin(), parts.end(), int8_t{2}) > 0, "the rows of one group are in one part");
    const auto same = RunRowParts(run, TableOf({{"n", Whole(number)}, {"who", Names(who)}}), "");
    Check(same == parts, "the same when the groups are held as categories");
    who[7].reset();
    std::string refused;
    try {
        (void)RunRowParts(run, TableOf({{"n", Whole(number)}, {"who", Texts(who)}}), "");
    } catch (const std::exception& e) {
        refused = e.what();
    }
    Check(refused.find("1 row has no value in it (the first is row 8)") != std::string::npos, "a row without a group is refused: " + refused);
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_sound_reader")) return 1;
    root = fs::temp_directory_path() / "cyxwiz_test_sound_reader";
    fs::remove_all(root);
    SetProjectCacheRoot(root / "project");
    TypesOfData::Instance().SetReader(kSoundType, MakeSoundReader);  // as the data registry does, which is not linked here
    try {
        TestSameAsASet();
        TestBesideOthers();
        TestCounted();
        TestPitch();
        TestNotRead();
        TestNames();
        TestFormatAlone();
        TestNotReadYet();
        TestGroups();
    } catch (const std::exception& e) {
        Check(false, std::string("no exception: ") + e.what());
    }
    std::error_code ignored;
    fs::remove_all(root, ignored);
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
