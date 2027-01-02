#include "sound_reader.h"

#include "audio_clip_list.h"
#include "audio_clip_policy.h"
#include "audio_features.h"
#include "data_types.h"
#include "graph_compiler.h"
#include "normalize_from_training.h"  // ColumnCheckSourcesChanged
#include "paired_speech_text.h"
#include "path_text.h"
#include "pitch_statistics_fit.h"
#include "prepared_audio_reader.h"
#include "sound_index.h"  // HearWhileChecking
#include "table_part_reader.h"

#include <arrayfire.h>
#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <filesystem>
#include <list>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace cyxwiz {

namespace {

// The copy budget's name for the sounds' uploads (batch_uploads.h) and the log's.
constexpr const char* kName = "Recordings";

std::shared_ptr<const ColumnSounds> FindSounds(const arrow::ChunkedArray& column, const std::string& folder_name, int rate,
                                               const AudioManifestProgress& progress) {
    auto sounds = std::make_shared<ColumnSounds>();
    const std::vector<std::string_view> names = DifferentNames(column, {}, sounds->of_row);
    const std::filesystem::path folder = PathFromText(folder_name);
    AudioFileFinder finder(folder);
    std::vector<std::string> paths;
    std::vector<uint32_t> path_of(names.size(), kNoName);
    size_t several = 0;
    std::string examples;
    for (size_t i = 0; i < names.size(); ++i) {
        const std::string name(names[i]);
        if (folder_name.empty() && !PathFromText(name).is_absolute())
            throw std::runtime_error("it names the sound '" + name.substr(0, 200) +
                                     "', and the folder of the table's own file, where it is looked for, is not known. Write whole paths.");
        const std::vector<std::filesystem::path> fits = finder.Find(name);
        if (fits.size() > 1) {
            // Picking one would give the row another recording's sound.
            if (++several <= 3) examples += (examples.empty() ? "" : "; ") + finder.Several(name, fits);
        } else if (!fits.empty()) {
            path_of[i] = static_cast<uint32_t>(paths.size());
            paths.push_back(PathText(fits.front().lexically_normal()));
        }
    }
    if (several > 0)
        throw std::runtime_error(std::to_string(several) + (several == 1 ? " name fits" : " names fit") + " more than one sound file, e.g. " + examples +
                                 ". Write each file's path inside the folder of the table's file.");
    std::vector<uint32_t> file_of;
    std::vector<std::string> files = DifferentFiles(std::move(paths), file_of);
    for (uint32_t& of : path_of)
        if (of != kNoName) of = file_of[of];
    for (uint32_t& of : sounds->of_row)
        if (of != kNoName) of = path_of[of];
    for (size_t i = 0; i < names.size(); ++i) sounds->of_name.emplace_back(names[i], path_of[i]);

    DataRegistry::AudioDatasetEntry& entry = sounds->entry;
    entry.folder_path = folder;
    entry.labeled_subdirs = false;
    entry.target_sr = rate;
    entry.clip_mode = AudioClipMode::Whole;
    entry.files.reserve(files.size());
    for (const std::string& file : files) entry.files.push_back(PathFromText(file));
    if (!entry.files.empty()) {
        sounds->heard = std::make_shared<HeardSounds>();
        LoadAudioManifest(entry, progress, HearWhileChecking(sounds->heard));
    }
    return sounds;
}

// The sounds of `column` out of those of another one; null when that one does
// not name them all, or `rate` is the usual one and would be another for these.
std::shared_ptr<const ColumnSounds> AmongThose(const ColumnSounds& known, const arrow::ChunkedArray& column, int rate) {
    if (!known.entry.manifest) return nullptr;
    std::unordered_map<std::string_view, uint32_t> file_of;
    for (const auto& [name, file] : known.of_name) file_of.emplace(name, file);
    auto sounds = std::make_shared<ColumnSounds>();
    auto manifest = std::make_shared<AudioManifest>();
    sounds->entry.folder_path = known.entry.folder_path;
    sounds->entry.target_sr = known.entry.target_sr;
    sounds->entry.clip_mode = known.entry.clip_mode;
    std::vector<uint32_t> place(known.entry.files.size(), kNoName), of_name;
    for (const std::string_view name : DifferentNames(column, {}, sounds->of_row)) {
        const auto found = file_of.find(name);
        if (found == file_of.end()) return nullptr;
        uint32_t file = found->second;
        if (file != kNoName && place[file] == kNoName) {
            place[file] = static_cast<uint32_t>(manifest->rows.size());
            manifest->rows.push_back(known.entry.manifest->rows[file]);
            sounds->entry.files.push_back(known.entry.files[file]);
        }
        of_name.push_back(file == kNoName ? kNoName : place[file]);
    }
    for (uint32_t& of : sounds->of_row)
        if (of != kNoName) of = of_name[of];
    if (rate <= 0 && UsualRate(*manifest) != known.entry.target_sr) return nullptr;
    if (!manifest->rows.empty()) sounds->entry.manifest = std::move(manifest);
    return sounds;
}

bool SameSounds(const std::shared_ptr<const ColumnSounds>& a, const std::shared_ptr<const ColumnSounds>& b) {
    if (!a || !b || a->of_row != b->of_row || !a->entry.manifest != !b->entry.manifest) return false;
    return !a->entry.manifest || a->entry.manifest->fingerprint == b->entry.manifest->fingerprint;
}

// The last few columns whose sounds were asked for. The lock is held to look at
// the list, never while files are: who needs sounds that another caller is
// reading waits for that caller, and who may not wait does not.
class KeptColumns {
public:
    static KeptColumns& Instance() {
        static KeptColumns kept;
        return kept;
    }

    std::shared_ptr<const ColumnSounds> Known(const std::shared_ptr<arrow::ChunkedArray>& column, const std::string& folder, int rate) {
        std::vector<std::shared_ptr<const ColumnSounds>> others;
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            if (const auto one = Find(column, folder, rate); one != kept_.end()) {
                if (!one->problem.empty()) throw std::runtime_error(one->problem);
                if (one->sounds) kept_.splice(kept_.begin(), kept_, one);
                return one->sounds;
            }
            for (const Kept& one : kept_)
                if (one.sounds && one.folder == folder && one.rate == rate) others.push_back(one.sounds);
        }
        const auto names = others.empty() ? nullptr : WithoutDictionary(column);
        for (const auto& known : others)
            if (auto sounds = AmongThose(*known, *names, rate)) return sounds;
        return nullptr;
    }

    std::shared_ptr<const ColumnSounds> Get(const std::shared_ptr<arrow::ChunkedArray>& column, const std::string& folder, int rate,
                                            const AudioManifestProgress& progress, bool look_again) {
        std::shared_ptr<const ColumnSounds> before;
        std::string problem_before;
        std::unique_lock<std::mutex> lock(mutex_);
        for (auto one = Find(column, folder, rate); one != kept_.end(); one = Find(column, folder, rate)) {
            if (const std::shared_ptr<Reading> reading = one->reading) {  // by another caller
                done_.wait_for(lock, std::chrono::milliseconds(50));
                lock.unlock();
                if (progress && !progress(reading->done, reading->total)) throw std::runtime_error("stopped");
                lock.lock();
                continue;
            }
            const std::shared_ptr<const ColumnSounds> sounds = one->sounds;
            if (sounds && !look_again) {
                kept_.splice(kept_.begin(), kept_, one);
                return sounds;
            }
            before = sounds;
            problem_before = one->problem;
            if (sounds) {
                lock.unlock();
                // A file that was not there may be now.
                const bool all_there = std::find(sounds->of_row.begin(), sounds->of_row.end(), kNoName) == sounds->of_row.end();
                if (all_there && AudioManifestChange(sounds->entry).empty()) return sounds;
                lock.lock();
                one = Find(column, folder, rate);
                if (one == kept_.end() || one->reading || one->sounds != sounds) continue;  // another caller looked too
            }
            kept_.erase(one);
            break;
        }

        const auto reading = std::make_shared<Reading>();
        kept_.push_front({column, folder, rate, before, {}, reading});
        const auto one = kept_.begin();  // nobody else takes one out that is being read
        lock.unlock();
        std::shared_ptr<const ColumnSounds> sounds;
        std::string problem;
        std::exception_ptr failed;
        std::atomic<bool> stopped{false};
        try {
            sounds = FindSounds(*WithoutDictionary(column), folder, rate, [&](size_t done, size_t total) {
                reading->done = done, reading->total = total;
                if (progress && !progress(done, total)) stopped = true;
                return !stopped;
            });
        } catch (const std::exception& e) {
            failed = std::current_exception();
            problem = e.what();
        } catch (...) {
            failed = std::current_exception();
            stopped = true;
        }
        lock.lock();
        one->reading = nullptr;
        if (!failed || !stopped) one->sounds = sounds, one->problem = problem;
        else if (!before) kept_.erase(one);
        size_t kept = 0;
        kept_.remove_if([&kept](const Kept& each) { return !each.reading && (each.column.expired() || ++kept > kMost); });
        CountFilesRead();
        lock.unlock();
        done_.notify_all();
        // How long they are is known: the graph on the canvas compiles again.
        // Not when looking again found what was known: see a batch looks each time.
        if (!stopped && (failed ? problem_before.empty() || problem != problem_before : !SameSounds(before, sounds))) ColumnCheckSourcesChanged();
        if (failed) std::rethrow_exception(failed);
        return sounds;
    }

private:
    struct Reading {
        std::atomic<size_t> done{0}, total{0};
    };
    struct Kept {
        std::weak_ptr<arrow::ChunkedArray> column;
        std::string folder;
        int rate = 0;
        std::shared_ptr<const ColumnSounds> sounds;  // null: not read yet
        std::string problem;                         // why they could not be
        std::shared_ptr<Reading> reading;            // not null: they are being read, or looked at again
    };
    static constexpr size_t kMost = 4;

    std::list<Kept>::iterator Find(const std::shared_ptr<arrow::ChunkedArray>& column, const std::string& folder, int rate) {
        return std::find_if(kept_.begin(), kept_.end(),
                            [&](const Kept& one) { return one.column.lock() == column && one.folder == folder && one.rate == rate; });
    }

    std::mutex mutex_;
    std::condition_variable done_;
    std::list<Kept> kept_;  // the last asked for first
};

// A column as texts, whatever it is stored as.
std::shared_ptr<arrow::ChunkedArray> AsTexts(std::shared_ptr<arrow::ChunkedArray> column) {
    column = WithoutDictionary(column);
    if (IsText(*column)) return column;
    const auto texts = arrow::compute::Cast(column, arrow::large_utf8());
    if (!texts.ok()) throw std::runtime_error("the speakers cannot be read as texts: " + texts.status().message());
    return texts->chunked_array();
}

std::vector<size_t> TrainRows(const PartPreparation& preparation, const ColumnSounds& sounds) {
    std::vector<size_t> train;
    for (size_t row = 0; row < sounds.of_row.size(); ++row)
        if (preparation.PartOf(row) == 0 && sounds.Of(row)) train.push_back(row);
    return train;
}

template <typename Row>
std::vector<uint32_t> FilesOf(const ColumnSounds& sounds, std::span<const Row> rows) {
    std::vector<uint32_t> files(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        files[i] = sounds.of_row[rows[i]];
        if (files[i] == kNoName) throw std::logic_error("row " + std::to_string(rows[i]) + " names no sound that is there");
    }
    return files;
}

// A batch's values of the device, (values, frames, rows), as the part's.
Tensor Rows(const std::string& part, const af::array& values, size_t rows, size_t steps, size_t width) {
    if (static_cast<size_t>(values.dims(1)) != steps)
        throw std::logic_error("Pin '" + part + "': " + std::to_string(values.dims(1)) + " frames for a batch of " + std::to_string(steps));
    return Tensor::FromRowMajorFlatArray(af::flat(values), {rows, steps, width});
}

// The pitch of one pin's sounds, which its two parts share.
class SoundsPitch {
public:
    SoundsPitch(const AudioPreprocessingConfig& features, int batch_size, int workers, std::shared_ptr<arrow::ChunkedArray> speakers)
        : features_(features), batch_size_(batch_size), workers_(workers), speakers_(std::move(speakers)) {}

    // `steps`: each file's, which the pitch has too. `part`: whose fitted steps they are.
    void Prepare(std::shared_ptr<const ColumnSounds> sounds, const std::vector<int32_t>& steps, const PartPreparation& preparation,
                 const std::string& part) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (prepared_) return;
        sounds_ = std::move(sounds);
        PreparedAudioReader& reader = reader_.emplace(sounds_->entry, PitchFeatureOf(features_), batch_size_, kName, true);
        reader.SetWorkers(workers_);
        reader.PrepareData(preparation.stopped);
        const PreparedAudioSet& set = *reader.PreparedSet();
        for (size_t i = 0; i < set.Count(); ++i)
            if (set.Length(i) != steps[static_cast<size_t>(set.RowId(i))])
                throw std::runtime_error("the prepared pitch has other frames than the prepared audio");
        FitScale(preparation, part);
        prepared_ = true;
    }

    // The rows' pitch, or where there is one: both are made at once, and a batch
    // that has both asks for them one after the other.
    af::array Of(std::span<const uint32_t> rows, bool voiced) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!std::equal(rows.begin(), rows.end(), rows_.begin(), rows_.end())) {
            rows_.clear();
            std::vector<int32_t> own;
            const af::array hz = reader_->ClipFeatures(FilesOf(*sounds_, rows), {}, own);
            std::vector<PitchStatistics::Part> scale(rows.size());
            for (size_t i = 0; i < rows.size(); ++i) scale[i] = scale_.Of(speaker_of_.empty() ? -1 : speaker_of_[rows[i]]);
            pitch_ = NormalizePitch(hz, scale, voiced_);
            rows_.assign(rows.begin(), rows.end());
        }
        return voiced ? voiced_ : pitch_;
    }

    const PreparedAudioSet* Set() const { return reader_ ? reader_->PreparedSet() : nullptr; }

private:
    // The scale, from the fitted steps of part `part` or fitted now.
    void FitScale(const PartPreparation& preparation, const std::string& part) {
        const std::vector<size_t> train = TrainRows(preparation, *sounds_);
        const auto step_of = [&](const char* kind, const char* what, const auto& fit) {
            if (const FittedStep* step = preparation.fitted ? FindFittedStep(*preparation.fitted, kind, part) : nullptr) return *step;
            if (!preparation.may_fit) throw std::runtime_error(std::string("the model's ") + what + " was not kept with it: train again");
            if (train.empty()) throw std::runtime_error(std::string("the ") + what + " is fitted on the Train rows, and the Train part has none");
            FittedStep step = fit();
            if (preparation.fitted) preparation.fitted->push_back(step);
            return step;
        };
        const bool per_speaker = features_.pitch->per_speaker;
        std::vector<std::string> speakers;  // by id
        std::vector<std::string_view> names;
        std::vector<uint32_t> name_of;  // by row
        const auto texts = per_speaker && speakers_ ? AsTexts(speakers_) : nullptr;
        if (texts) names = DifferentNames(*texts, {}, name_of);
        if (per_speaker) {
            const FittedStep fitted = step_of(kCategoryValues, "list of speakers", [&] {
                std::vector<bool> heard(names.size(), false);
                for (const size_t row : train)
                    if (!name_of.empty() && name_of[row] != kNoName) heard[name_of[row]] = true;
                FittedStep step;
                step.kind = kCategoryValues;
                step.node = part;
                step.fitted_on = train.size();
                std::vector<std::string>& values = step.text["values"];
                for (size_t i = 0; i < names.size(); ++i)
                    if (heard[i]) values.emplace_back(names[i]);
                std::sort(values.begin(), values.end());
                SortClassNames(values);  // by name, not by row: the same ids whatever the table's order
                return step;
            });
            if (const auto values = fitted.text.find("values"); values != fitted.text.end()) speakers = values->second;
        }
        if (!speakers.empty()) {
            std::unordered_map<std::string_view, int32_t> id_of;
            for (size_t i = 0; i < speakers.size(); ++i) id_of.emplace(speakers[i], static_cast<int32_t>(i));
            std::vector<int32_t> id_of_name(names.size(), -1);
            for (size_t i = 0; i < names.size(); ++i)
                if (const auto found = id_of.find(names[i]); found != id_of.end()) id_of_name[i] = found->second;
            speaker_of_.assign(sounds_->of_row.size(), -1);
            for (size_t row = 0; row < name_of.size(); ++row)
                if (name_of[row] != kNoName) speaker_of_[row] = id_of_name[name_of[row]];
        }
        const FittedStep fitted = step_of(kAudioPitchStatistics, "pitch scale", [&] {
            std::vector<int32_t> speaker(train.size(), -1);
            for (size_t i = 0; i < train.size() && !speaker_of_.empty(); ++i) speaker[i] = speaker_of_[train[i]];
            const std::vector<uint32_t> files = FilesOf(*sounds_, std::span<const size_t>(train));
            return PitchStatisticsStep(
                FitPitchStatistics(*reader_, std::vector<size_t>(files.begin(), files.end()), speaker, speakers.size(), preparation.stopped), part, train.size());
        });
        scale_ = PitchStatisticsOf(fitted);
        if (scale_.speakers.size() != speakers.size())
            throw std::runtime_error("the model's pitch scale is for " + std::to_string(scale_.speakers.size()) + " speakers, and this run scales " +
                                     (per_speaker ? std::to_string(speakers.size()) + " speakers" : "the whole set") + ": train again");
        if (speakers.empty()) return;
        constexpr size_t kNamed = 12;
        std::string each;
        for (size_t s = 0; s < std::min(kNamed, speakers.size()); ++s) {
            const PitchStatistics::Part& of = scale_.speakers[s];
            each += (s ? ", " : "") + speakers[s] + (of.frames ? " " + std::to_string(std::lround(std::exp(of.mean))) + " Hz" : " none (scaled as the whole set)");
        }
        if (speakers.size() > kNamed) each += " and " + std::to_string(speakers.size() - kNamed) + " more";
        spdlog::info("{}: the speakers' usual pitch: {}", kName, each);
    }

    const AudioPreprocessingConfig features_;
    const int batch_size_, workers_;
    const std::shared_ptr<arrow::ChunkedArray> speakers_;  // null: no column names them
    std::mutex mutex_;                                     // the audio reader keeps state between calls
    std::shared_ptr<const ColumnSounds> sounds_;
    std::optional<PreparedAudioReader> reader_;  // the same files' pitch, in Hz
    bool prepared_ = false;                      // for every pin that gives it
    PitchStatistics scale_;
    std::vector<int32_t> speaker_of_;  // by row; empty: the whole set's scale
    std::vector<uint32_t> rows_;       // what the next two are of
    af::array pitch_, voiced_;
};

// What the values of the device share: rows of whole recordings.
void SetFrames(PartFormat& format, size_t values) {
    format.steps = true;
    format.row = {values};
    format.multiple = 32;  // PreparedAudioReader::ClipFeatures rounds its frames so
    format.above = 256;
}

class SoundReader final : public TableReader {
public:
    explicit SoundReader(const PartSource& source) : TableReader(source), folder_(source.folder), named_(source.table->column(source.columns.front())) {
        if (!IsText(Column())) RefuseStored(0, "Sound reads the names of sound files");
        if (!source.run) throw std::logic_error(Here() + "a sound is read for a run, which says what is made of it");
        if (const SoundSteps* steps = source.run->loader_pins.SoundsOf(pin_.name)) features_ = steps->features;
        if (const std::string refusal = SoundNodesRefusal(features_); !refusal.empty()) throw std::runtime_error("Pin '" + pin_.name + "': " + refusal);
        if (pin_.cut_after > 0)
            throw std::runtime_error("The pin '" + pin_.name + "' is cut after " + std::to_string(pin_.cut_after) +
                                     " steps, and sounds are read whole: set its Cut after to never.");
        features_.clip_mode = AudioClipMode::Whole;
        rate_ = WholeNumberReading(source.reading, kSampleRateReading).value_or(0);
        batch_size_ = source.run->batch_size;
        workers_ = source.run->num_workers;
        check_ = ShortestTrimmedClipCheck(*source.run, AudioClipMode::Whole, "the pin '" + pin_.name + "' without its silence", pin_.name);
        if (features_.pitch) {
            const PartSource::PinBeside* speakers = nullptr;
            for (const PartSource::PinBeside& pin : source.beside)
                if (pin.pin.type == kCategoryType && !pin.columns.empty() && (!speakers || (pin.wired && !speakers->wired))) speakers = &pin;
            pitch_ = std::make_shared<SoundsPitch>(features_, batch_size_, workers_, speakers ? source.table->column(speakers->columns.front()) : nullptr);
        }
        SetFrames(format_, AudioFeatureBins(features_));
    }

    bool Prepare(const PartPreparation& preparation) override {
        const auto stop = [&] { return preparation.stopped && preparation.stopped(); };
        try {
            sounds_ = preparation.format_only ? KnownSoundsOfColumn(named_, folder_, rate_)
                                              : SoundsOfColumn(named_, folder_, rate_, [&](size_t, size_t) { return !stop(); }, true);
            if (!sounds_) return true;  // Known
            read_.assign(rows_, false);
            bool any = false;
            for (size_t row = 0; row < rows_; ++row)
                if (preparation.Uses(row)) read_[row] = true, any = any || sounds_->Of(row);
            steps_ = SoundFrames(*sounds_, features_);
            reader_.reset();
            if (any && !preparation.format_only) PrepareSounds(preparation);
        } catch (const std::exception& e) {
            if (stop()) return false;
            throw std::runtime_error(Here() + e.what());
        }
        format_.longest = 1;
        for (size_t row = 0; row < rows_; ++row)
            if (read_[row] && sounds_->Of(row)) format_.longest = std::max(format_.longest, static_cast<size_t>(steps_[sounds_->of_row[row]]));
        return !stop();
    }

    bool Known() const override { return sounds_ != nullptr; }

    bool SetNormalize(const RoleTransform& transform) override {
        if (transform.normalize && transform.statistics == "per_clip") throw std::runtime_error("Pin '" + pin_.name + "': " + kSpeechPerClipRefusal);
        normalize_ = std::make_unique<RoleTransform>(transform);
        if (reader_) reader_->SetNormalize(transform);
        return true;
    }

    void Lengths(const BatchRows& batch, int32_t* lengths) const override {
        for (size_t i = 0; i < batch.rows.size(); ++i) {
            const uint32_t file = sounds_->of_row[batch.rows[i]];
            lengths[i] = file == kNoName ? 0 : steps_[file];
        }
    }
    void Write(const BatchRows&, std::span<const int32_t>, size_t, std::byte*, PartScratch&) const override {
        throw std::logic_error("Pin '" + pin_.name + "': sounds are made on the device");
    }
    bool WriteOnDevice(const BatchRows& batch, std::span<const int32_t>, size_t steps, Tensor& values) const override {
        if (!reader_) throw std::logic_error(Here() + "its sounds were not prepared");
        std::lock_guard<std::mutex> lock(mutex_);
        if (reader_->Statistics() == "per_bin" && !reader_->BinStatistics())
            throw std::runtime_error("Normalize scales by the per-bin statistics of the Train recordings, and they were not prepared before the first batch");
        std::vector<int32_t> own;
        const af::array features = reader_->Scale(reader_->ClipFeatures(FilesOf(*sounds_, batch.rows), {}, own), own);
        features.eval();
        values = Rows(pin_.name, features, batch.rows.size(), steps, format_.row.front());
        return true;
    }

    std::span<const uint32_t> Items() const override { return sounds_ ? std::span<const uint32_t>(sounds_->of_row) : std::span<const uint32_t>(); }
    bool CanLoseRows() const override { return true; }
    std::vector<uint32_t> RowsNotRead(std::string& why) const override {
        std::vector<uint32_t> rows;
        for (size_t row = 0; sounds_ && row < rows_; ++row)
            if (read_[row] && !sounds_->Of(row)) rows.push_back(static_cast<uint32_t>(row));
        if (!rows.empty())
            why = Here() + std::to_string(rows.size()) + (rows.size() == 1 ? " row has" : " rows have") + " no sound that can be read: " +
                  WhyNoSound(*sounds_, Column(), rows.front());
        return rows;
    }
    std::string FilesRead() const override { return reader_ ? sounds_->entry.manifest->fingerprint : std::string(); }
    std::string FileOfRow(size_t row) const override {
        return sounds_ && row < rows_ && sounds_->of_row[row] != kNoName ? PathText(sounds_->entry.files[sounds_->of_row[row]]) : std::string();
    }

    TimeOfRows Time(std::span<const int8_t> parts) const override {
        TimeOfRows time;
        if (!sounds_ && rate_ > 0) time.rate = rate_, time.step = AudioFeatureHop(features_, rate_);
        if (!sounds_ || !sounds_->entry.manifest || sounds_->entry.target_sr <= 0) return time;
        time.rate = sounds_->entry.target_sr;
        time.step = AudioFeatureHop(features_, time.rate);
        PartPreparation of;
        of.parts = parts;
        std::vector<bool> counted(sounds_->entry.manifest->rows.size(), false);  // a file many rows name, once
        for (size_t row = 0; row < rows_; ++row) {
            const uint32_t at = sounds_->of_row[row];
            if (!of.Uses(row) || !sounds_->Of(row) || counted[at]) continue;
            counted[at] = true;
            const AudioManifestRow& file = sounds_->entry.manifest->rows[at];
            const int64_t samples = RecordingSamples(file, time.rate);
            time.longest = std::max(time.longest, samples);
            if (time.shortest == 0 || samples < time.shortest) time.shortest = samples;
        }
        return time;
    }
    std::vector<float> Seconds() const override {
        if (!reader_) return {};
        const std::vector<float> of_file = SecondsOfRows(*sounds_->entry.manifest, reader_->PreparedSet(), reader_->StepSeconds());
        std::vector<float> seconds(rows_, 0.0f);
        for (size_t row = 0; row < rows_; ++row)
            if (sounds_->of_row[row] != kNoName) seconds[row] = of_file[sounds_->of_row[row]];
        return seconds;
    }
    std::unique_ptr<PartReader> MakePart(const std::string& name) override;

    const std::shared_ptr<const ColumnSounds>& Sounds() const { return sounds_; }
    const std::vector<int32_t>& FileSteps() const { return steps_; }
    const PreparedAudioSet* Prepared() const { return reader_ ? reader_->PreparedSet() : nullptr; }
    const PreparedAudioSet* PreparedPitch() const { return pitch_ ? pitch_->Set() : nullptr; }

private:
    void PrepareSounds(const PartPreparation& preparation) {
        reader_ = std::make_unique<PreparedAudioReader>(sounds_->entry, features_, batch_size_, kName, true);
        reader_->SetWorkers(workers_);
        reader_->SetPreparedCheck(check_);
        if (normalize_) reader_->SetNormalize(*normalize_);
        reader_->PrepareData(preparation.stopped);
        const PreparedAudioSet& set = *reader_->PreparedSet();
        for (size_t i = 0; i < set.Count(); ++i) steps_[static_cast<size_t>(set.RowId(i))] = set.Length(i);
        // The Normalize node's step, whichever pin it scales: the run gives a new
        // one the node's name, as it does for clips.
        const auto in = [](const std::vector<FittedStep>* steps) { return steps ? FindFittedStep(*steps, kAudioBinStatistics) : nullptr; };
        const FittedStep* const added = in(preparation.fitted);  // by another pin of the same sound
        const FittedStep* const kept = added ? added : in(preparation.given);
        const std::vector<uint32_t> train = FilesOf(*sounds_, std::span<const size_t>(TrainRows(preparation, *sounds_)));
        for (FittedStep& step : reader_->PrepareFittedSteps(kept ? std::vector<FittedStep>{*kept} : std::vector<FittedStep>{}, preparation.may_fit,
                                                            std::vector<size_t>(train.begin(), train.end()), preparation.stopped)) {
            if (added || !preparation.fitted) break;
            preparation.fitted->push_back(std::move(step));
        }
    }

    const std::string folder_;
    const std::shared_ptr<arrow::ChunkedArray> named_;  // the table's own column, which the sounds are kept by
    AudioPreprocessingConfig features_;
    int rate_ = 0, batch_size_ = 1, workers_ = 0;
    std::function<std::string(const PreparedAudioSet&)> check_;
    std::unique_ptr<RoleTransform> normalize_;
    std::shared_ptr<const ColumnSounds> sounds_;
    std::vector<int32_t> steps_;  // by file; 0: it cannot be read
    std::vector<bool> read_;      // by row: the run reads it
    mutable std::mutex mutex_;    // the audio reader keeps state between calls
    std::unique_ptr<PreparedAudioReader> reader_;
    std::shared_ptr<SoundsPitch> pitch_;
};

// One of the two parts of a pin's pitch.
class PitchReader final : public PartReader {
public:
    PitchReader(const PartSource& source, std::string sound, std::shared_ptr<SoundsPitch> pitch, bool voiced)
        : PartReader(source), sound_(std::move(sound)), pitch_(std::move(pitch)), voiced_(voiced) {
        SetFrames(format_, 1);
    }

    std::vector<std::string> Reads() const override { return {sound_}; }
    bool Prepare(const PartPreparation& preparation) override {
        sounds_ = dynamic_cast<const SoundReader*>(preparation.prepared->at(sound_));
        if (!sounds_) throw std::logic_error("Part '" + pin_.name + "': the pin '" + sound_ + "' gives no sounds");
        format_.longest = sounds_->Format().longest;
        if (preparation.format_only || !sounds_->Prepared()) return true;
        try {
            pitch_->Prepare(sounds_->Sounds(), sounds_->FileSteps(), preparation, kSpeechPitchField);
        } catch (const std::exception&) {
            if (preparation.stopped && preparation.stopped()) return false;
            throw;
        }
        return true;
    }
    void Lengths(const BatchRows& batch, int32_t* lengths) const override { sounds_->Lengths(batch, lengths); }
    void Write(const BatchRows&, std::span<const int32_t>, size_t, std::byte*, PartScratch&) const override {
        throw std::logic_error("Part '" + pin_.name + "': a sound's pitch is made on the device");
    }
    bool WriteOnDevice(const BatchRows& batch, std::span<const int32_t>, size_t steps, Tensor& values) const override {
        values = Rows(pin_.name, pitch_->Of(batch.rows, voiced_), batch.rows.size(), steps, 1);
        return true;
    }

private:
    const std::string sound_;
    const std::shared_ptr<SoundsPitch> pitch_;
    const bool voiced_;
    const SoundReader* sounds_ = nullptr;
};

std::unique_ptr<PartReader> SoundReader::MakePart(const std::string& name) {
    if (!pitch_ || (name != kSpeechPitchField && name != kSpeechVoicedField)) return nullptr;
    PartSource part;
    part.pin.name = name;
    part.pin.type = kSoundType;
    return std::make_unique<PitchReader>(part, pin_.name, pitch_, name == kSpeechVoicedField);
}

}  // namespace

std::shared_ptr<const ColumnSounds> SoundsOfColumn(const std::shared_ptr<arrow::ChunkedArray>& column, const std::string& folder, int rate,
                                                   const AudioManifestProgress& progress, bool look_again) {
    return KeptColumns::Instance().Get(column, folder, rate, progress, look_again);
}

std::shared_ptr<const ColumnSounds> KnownSoundsOfColumn(const std::shared_ptr<arrow::ChunkedArray>& column, const std::string& folder, int rate) {
    return KeptColumns::Instance().Known(column, folder, rate);
}

std::string WhyNoSound(const ColumnSounds& sounds, const arrow::ChunkedArray& column, size_t row) {
    if (sounds.Of(row)) return {};
    const std::string at = "row " + std::to_string(row);
    if (row < sounds.of_row.size() && sounds.of_row[row] != kNoName) {
        const AudioManifestRow& file = sounds.entry.manifest->rows[sounds.of_row[row]];
        const bool named = file.unusable.find(file.path.substr(file.path.find_last_of('/') + 1)) != std::string::npos;
        return at + (named ? ": " : " ('" + file.path + "'): ") + file.unusable;
    }
    std::string name;
    if (const auto cell = column.GetScalar(static_cast<int64_t>(row)); cell.ok() && (*cell)->is_valid) name = std::string(TrimmedCell((*cell)->ToString()));
    return at + (name.empty() ? " names no sound file" : " names '" + name.substr(0, 200) + "', which is not there");
}

std::vector<int32_t> SoundFrames(const ColumnSounds& sounds, const AudioPreprocessingConfig& features) {
    std::vector<int32_t> frames(sounds.entry.files.size(), 0);
    const int rate = sounds.entry.target_sr;
    if (!sounds.entry.manifest || rate <= 0) return frames;
    const int64_t least = AudioFeatureLeastSamples(features, rate);
    for (size_t i = 0; i < frames.size(); ++i) {
        const AudioManifestRow& file = sounds.entry.manifest->rows[i];
        if (file.Usable()) frames[i] = static_cast<int32_t>(AudioFeatureFrames(features, rate, std::max(least, RecordingSamples(file, rate))));
    }
    return frames;
}

std::unique_ptr<PartReader> MakeSoundReader(const PartSource& source) { return std::make_unique<SoundReader>(source); }

const PreparedAudioSet* PreparedSoundsOf(const PartReader* reader) {
    const auto* sounds = dynamic_cast<const SoundReader*>(reader);
    return sounds ? sounds->Prepared() : nullptr;
}
const PreparedAudioSet* PreparedPitchOf(const PartReader* reader) {
    const auto* sounds = dynamic_cast<const SoundReader*>(reader);
    return sounds ? sounds->PreparedPitch() : nullptr;
}

}  // namespace cyxwiz
