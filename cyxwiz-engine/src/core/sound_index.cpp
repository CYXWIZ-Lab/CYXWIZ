#include "sound_index.h"

#include "algorithms/sequential_mono_reader.h"
#include "audio_clip_list.h"
#include "data_types.h"
#include "datasets/class_order.h"
#include "path_text.h"
#include "project_cache_dir.h"
#include "sha256_digest.h"
#include "sound_reader.h"
#include "table_part_reader.h"
#include "worker_pool.h"

#include <cyxwiz/audio_processing.h>

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/io/api.h>
#include <arrow/ipc/api.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace cyxwiz {

namespace {

namespace fs = std::filesystem;

constexpr float kFullScale = 0.9999f;  // of the format's own; 16 bits reach 0.99997
constexpr const char* kFormat = "sound_facts_v2";
// A labels file's other column groups the recordings when it has at most this
// many values, each of them twice or more on average.
constexpr size_t kMostCategoryValues = 200;

double Decibels(double value) { return 20.0 * std::log10(value); }  // -infinity for 0

// What is found sample by sample in a file of `frames` samples.
class Listener {
public:
    Listener(const audio::AudioFileStart& file, int64_t frames, SoundFacts& facts)
        : facts_(facts), full_scale_(kFullScale * file.full_scale), piece_(std::max(1, file.sample_rate / 100)), frames_(frames),
          columns_(std::min<int64_t>(frames, kSoundWaveColumns)),
          sums_{static_cast<uint64_t>(file.sample_rate), static_cast<uint64_t>(frames)} {
        low_.fill(0.0f);
        high_.fill(0.0f);
        NextColumn();
    }

    // Every part but the last has an even number of samples.
    void Hear(std::span<const float> samples) {
        Sum(samples);
        for (const float v : samples) {
            if (at_ == column_end_) NextColumn();
            float& low = low_[column_ - 1];
            float& high = high_[column_ - 1];
            if (column_empty_) {
                low = high = v;
                column_empty_ = false;
            } else {
                low = std::min(low, v);
                high = std::max(high, v);
            }
            if (std::abs(v) >= full_scale_) {
                ++run_;
            } else if (run_ > 0) {
                EndRun();
            }
            energy_ += static_cast<double>(v) * v;
            ++at_;
            if (++in_piece_ == piece_) {
                loudness_.push_back(static_cast<float>(energy_ / piece_));
                energy_ = 0.0;
                in_piece_ = 0;
            }
        }
    }

    void Finish() {
        EndRun();
        facts_.clipped = clipped_;
        std::memcpy(facts_.digest.data(), sums_.data(), facts_.digest.size());
        for (int64_t c = 0; c < columns_; ++c)
            facts_.peak = std::max({facts_.peak, std::abs(low_[static_cast<size_t>(c)]), std::abs(high_[static_cast<size_t>(c)])});
        if (facts_.peak > 0.0f) {
            const auto level = [&](float v) { return static_cast<int8_t>(std::lround(127.0f * v / facts_.peak)); };
            for (size_t c = 0; c < static_cast<size_t>(columns_); ++c) {
                facts_.wave[2 * c] = level(low_[c]);
                facts_.wave[2 * c + 1] = level(high_[c]);
            }
        } else {
            facts_.silent_start = frames_;  // all of it
            return;
        }
        const float loudest = loudness_.empty() ? 0.0f : *std::max_element(loudness_.begin(), loudness_.end());
        if (!(loudest > 0.0f)) return;  // shorter than a piece
        const float least = loudest * static_cast<float>(std::pow(10.0, -kSilenceBelowLoudestDb / 10.0));
        const auto sounds = [least](float power) { return power >= least; };
        const auto first = std::find_if(loudness_.begin(), loudness_.end(), sounds);
        const auto last = std::find_if(loudness_.rbegin(), loudness_.rend(), sounds);
        facts_.silent_start = (first - loudness_.begin()) * piece_;
        facts_.silent_end = (last - loudness_.rbegin()) * piece_;
    }

private:
    void NextColumn() {
        if (column_ < columns_) ++column_;
        column_end_ = column_ * frames_ / std::max<int64_t>(1, columns_);
        column_empty_ = true;
    }
    void EndRun() {
        if (run_ >= kClippedRun) clipped_ += run_;
        run_ = 0;
    }
    // Two sums over the samples, two at a time, each in a way of its own: 128
    // bits that say whether two sounds are the same. SHA-256 took longer than
    // the decode.
    void Sum(std::span<const float> samples) {
        const auto add = [this](uint64_t word) {
            sums_[0] = (sums_[0] ^ word) * 0x9E3779B97F4A7C15ull;
            sums_[0] ^= sums_[0] >> 32;
            sums_[1] = (sums_[1] + word) * 0xC2B2AE3D27D4EB4Full;
            sums_[1] ^= sums_[1] >> 29;
        };
        size_t i = 0;
        for (; i + 2 <= samples.size(); i += 2) {
            uint64_t word = 0;
            std::memcpy(&word, &samples[i], sizeof(word));
            add(word);
        }
        if (i < samples.size()) {
            uint32_t word = 0;
            std::memcpy(&word, &samples[i], sizeof(word));
            add(word);
        }
    }

    SoundFacts& facts_;
    const float full_scale_;
    const int piece_;       // samples of 10 ms
    const int64_t frames_;
    const int64_t columns_;
    std::array<float, kSoundWaveColumns> low_, high_;
    int64_t at_ = 0, column_ = 0, column_end_ = 0;
    bool column_empty_ = true;
    int64_t run_ = 0, clipped_ = 0;
    std::array<uint64_t, 2> sums_;
    double energy_ = 0.0;
    int in_piece_ = 0;
    std::vector<float> loudness_;  // the mean square of each whole piece
};

// AudioProcessing::CheckAudio, and `facts` found in the same decode. A file whose
// header gives another length than it has (an MP3) is decoded twice.
AudioFileFacts Hear(const fs::path& file, SoundFacts& facts) {
    AudioFileFacts checked;
    int64_t frames = -1;
    for (int time = 0; time < 2; ++time) {
        facts = {};
        std::optional<Listener> listener;
        checked = audio::CheckAudio(
            file,
            [&](const audio::AudioFileStart& start) {
                if (time == 0) frames = start.frames;
                if (frames > 0) listener.emplace(start, frames, facts);
            },
            [&](std::span<const float> samples) {
                if (listener) listener->Hear(samples);
            });
        facts.sample_rate = checked.sample_rate;
        facts.channels = checked.channels;
        facts.frames = checked.frames;
        facts.rms = checked.rms;
        facts.error = checked.error_message;
        if (!checked.valid) break;
        if (checked.frames == frames) {
            listener->Finish();
            break;
        }
        if (time > 0) facts.error = "its length changed while it was read";
        frames = checked.frames;
    }
    return checked;
}

// Text as the Engine shows it and a table holds it: UTF-8. A labels file in
// another encoding is read as Latin-1, a character a byte.
std::string Utf8(std::string text) {
    if (IsUtf8(text)) return text;
    std::string out;
    out.reserve(text.size() + text.size() / 4);
    for (const char byte : text) {
        const auto c = static_cast<unsigned char>(byte);
        if (c < 0x80) {
            out += byte;
        } else {
            out += static_cast<char>(0xC0 | c >> 6);
            out += static_cast<char>(0x80 | (c & 0x3F));
        }
    }
    return out;
}

// ---- What was kept ----

struct KeptFacts {
    uint64_t bytes = 0;
    int64_t modified = 0;
    SoundFacts facts;
};
using Kept = std::unordered_map<std::string, KeptFacts>;  // by the path inside the folder

// One file per set, named by where the set comes from (`names`: its labels file,
// or its table's column); the rows carry what says whether they still hold. With
// the manifests' extension: both are what the recordings hold, and
// AudioCacheRules keeps them alike.
fs::path KeptPath(const DataRegistry::AudioDatasetEntry& entry, const std::string& names) {
    Sha256Hasher hasher;
    std::string digest, error;
    const std::string source = std::string(kFormat) + '\n' + PathText(entry.folder_path) + '\n' + names;
    if (!hasher.Update(source, error) || !hasher.Finish(digest, error))
        throw std::runtime_error("the sound index's name cannot be computed: " + error);
    return ProjectCacheDir("audio") / ("sounds_" + digest.substr(0, 32) + ".cyxaudio");
}

const std::shared_ptr<arrow::Schema>& KeptSchema() {
    static const auto schema = arrow::schema(
        {arrow::field("path", arrow::utf8()), arrow::field("bytes", arrow::uint64()), arrow::field("modified", arrow::int64()),
         arrow::field("error", arrow::utf8()), arrow::field("sample_rate", arrow::int32()),
         arrow::field("channels", arrow::int32()), arrow::field("frames", arrow::int64()), arrow::field("rms", arrow::float64()),
         arrow::field("peak", arrow::float32()), arrow::field("silent_start", arrow::int64()),
         arrow::field("silent_end", arrow::int64()), arrow::field("clipped", arrow::int64()),
         arrow::field("digest", arrow::fixed_size_binary(16)),
         arrow::field("wave", arrow::fixed_size_binary(2 * kSoundWaveColumns))},
        arrow::key_value_metadata({"format"}, {kFormat}));
    return schema;
}

Kept ReadKept(const fs::path& path) {
    Kept kept;
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) return kept;
    const auto read = [&]() -> arrow::Status {
        ARROW_ASSIGN_OR_RAISE(auto file, arrow::io::ReadableFile::Open(PathText(path)));
        ARROW_ASSIGN_OR_RAISE(auto reader, arrow::ipc::RecordBatchFileReader::Open(file));
        if (!reader->schema()->Equals(*KeptSchema(), /*check_metadata=*/true)) return arrow::Status::Invalid("another format");
        for (int b = 0; b < reader->num_record_batches(); ++b) {
            ARROW_ASSIGN_OR_RAISE(const auto batch, reader->ReadRecordBatch(b));
            ARROW_RETURN_NOT_OK(batch->ValidateFull());
            const auto text = [&](int c) { return std::static_pointer_cast<arrow::StringArray>(batch->column(c)); };
            const auto wide = [&](int c) { return std::static_pointer_cast<arrow::Int64Array>(batch->column(c)); };
            const auto whole = [&](int c) { return std::static_pointer_cast<arrow::Int32Array>(batch->column(c)); };
            const auto fixed = [&](int c) { return std::static_pointer_cast<arrow::FixedSizeBinaryArray>(batch->column(c)); };
            const auto paths = text(0), errors = text(3);
            const auto bytes = std::static_pointer_cast<arrow::UInt64Array>(batch->column(1));
            const auto modified = wide(2), frames = wide(6), start = wide(9), end = wide(10), clipped = wide(11);
            const auto rate = whole(4), channels = whole(5);
            const auto rms = std::static_pointer_cast<arrow::DoubleArray>(batch->column(7));
            const auto peak = std::static_pointer_cast<arrow::FloatArray>(batch->column(8));
            const auto digest = fixed(12), wave = fixed(13);
            kept.reserve(kept.size() + static_cast<size_t>(batch->num_rows()));
            for (int64_t i = 0; i < batch->num_rows(); ++i) {
                KeptFacts& row = kept[paths->GetString(i)];
                row.bytes = bytes->Value(i);
                row.modified = modified->Value(i);
                SoundFacts& facts = row.facts;
                facts.error = errors->GetString(i);
                facts.sample_rate = rate->Value(i);
                facts.channels = channels->Value(i);
                facts.frames = frames->Value(i);
                facts.rms = rms->Value(i);
                facts.peak = peak->Value(i);
                facts.silent_start = start->Value(i);
                facts.silent_end = end->Value(i);
                facts.clipped = clipped->Value(i);
                std::memcpy(facts.digest.data(), digest->GetValue(i), facts.digest.size());
                std::memcpy(facts.wave.data(), wave->GetValue(i), facts.wave.size());
            }
        }
        return arrow::Status::OK();
    };
    if (const arrow::Status status = read(); !status.ok()) {
        kept.clear();
        spdlog::warn("Sound index {} cannot be read ({}); the recordings are read again", PathText(path), status.ToString());
        return kept;
    }
    fs::last_write_time(path, fs::file_time_type::clock::now(), ec);  // in use: the cache removes the oldest
    return kept;
}

// The rows of `rows` (their first row per file) that were read; `written`: their
// files' write times.
void Keep(const fs::path& path, const SoundIndex& index, const std::vector<int64_t>& written, const std::vector<size_t>& rows) {
    fs::path temporary = path;
    temporary += ".tmp." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto write = [&]() -> arrow::Status {
        const auto pool = arrow::default_memory_pool();
        arrow::StringBuilder paths, errors;
        arrow::UInt64Builder bytes;
        arrow::Int64Builder modified, frames, start, end, clipped;
        arrow::Int32Builder rate, channels;
        arrow::DoubleBuilder rms;
        arrow::FloatBuilder peak;
        arrow::FixedSizeBinaryBuilder digest(arrow::fixed_size_binary(16), pool);
        arrow::FixedSizeBinaryBuilder wave(arrow::fixed_size_binary(2 * kSoundWaveColumns), pool);
        for (const size_t r : rows) {
            const SoundFacts& f = index.facts[r];
            ARROW_RETURN_NOT_OK(paths.Append(index.Inside(r)));
            ARROW_RETURN_NOT_OK(bytes.Append(index.bytes[r]));
            ARROW_RETURN_NOT_OK(modified.Append(written[r]));
            ARROW_RETURN_NOT_OK(errors.Append(f.error));
            ARROW_RETURN_NOT_OK(rate.Append(f.sample_rate));
            ARROW_RETURN_NOT_OK(channels.Append(f.channels));
            ARROW_RETURN_NOT_OK(frames.Append(f.frames));
            ARROW_RETURN_NOT_OK(rms.Append(f.rms));
            ARROW_RETURN_NOT_OK(peak.Append(f.peak));
            ARROW_RETURN_NOT_OK(start.Append(f.silent_start));
            ARROW_RETURN_NOT_OK(end.Append(f.silent_end));
            ARROW_RETURN_NOT_OK(clipped.Append(f.clipped));
            ARROW_RETURN_NOT_OK(digest.Append(f.digest.data()));
            ARROW_RETURN_NOT_OK(wave.Append(reinterpret_cast<const uint8_t*>(f.wave.data())));
        }
        std::vector<std::shared_ptr<arrow::Array>> columns;
        for (arrow::ArrayBuilder* builder : std::initializer_list<arrow::ArrayBuilder*>{
                 &paths, &bytes, &modified, &errors, &rate, &channels, &frames, &rms, &peak, &start, &end, &clipped, &digest,
                 &wave}) {
            ARROW_ASSIGN_OR_RAISE(auto column, builder->Finish());
            columns.push_back(std::move(column));
        }
        const auto batch = arrow::RecordBatch::Make(KeptSchema(), static_cast<int64_t>(rows.size()), std::move(columns));
        ARROW_ASSIGN_OR_RAISE(auto stream, arrow::io::FileOutputStream::Open(PathText(temporary)));
        ARROW_ASSIGN_OR_RAISE(auto writer, arrow::ipc::MakeFileWriter(stream, KeptSchema()));
        ARROW_RETURN_NOT_OK(writer->WriteRecordBatch(*batch));
        ARROW_RETURN_NOT_OK(writer->Close());
        return stream->Close();
    };
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    std::string error;
    if (const arrow::Status status = write(); !status.ok()) error = status.ToString();
    if (error.empty()) {
        fs::rename(temporary, path, ec);
        if (ec) error = ec.message();
    }
    if (error.empty()) return;
    fs::remove(temporary, ec);
    // The index in memory is whole; only the next one reads the files again.
    spdlog::warn("Sound index {} was not kept: {}", PathText(path), error);
}

// ---- The columns that group the recordings ----

samples::Category CategoryOf(std::string name, const std::vector<std::string_view>& cells) {
    samples::Category category;
    category.name = std::move(name);
    std::unordered_map<std::string_view, int32_t> index;
    for (const std::string_view cell : cells)
        if (!cell.empty() && index.emplace(cell, 0).second) category.values.emplace_back(cell);
    SortClassNames(category.values);
    for (size_t v = 0; v < category.values.size(); ++v) index.at(category.values[v]) = static_cast<int32_t>(v);
    category.of_row.reserve(cells.size());
    for (const std::string_view cell : cells) category.of_row.push_back(cell.empty() ? -1 : index.at(cell));
    for (std::string& value : category.values) value = Utf8(std::move(value));
    return category;
}

// Whether a labels file's cell can name the file at `path`: with or without its
// extension, and with none, some or more of its folders.
bool Names(std::string_view cell, std::string_view path) {
    const auto take_last = [](std::string_view& text) {
        const size_t slash = text.find_last_of("/\\");
        const std::string_view part = text.substr(slash + 1);  // npos + 1: all of it
        text = slash == std::string_view::npos ? std::string_view() : text.substr(0, slash);
        return part;
    };
    const std::string_view wanted = take_last(cell), file = take_last(path);
    if (!file.starts_with(wanted) || (file.size() > wanted.size() && file[wanted.size()] != '.')) return false;
    while (!cell.empty() && !path.empty())
        if (take_last(cell) != take_last(path)) return false;
    return true;
}

bool SameName(std::string_view a, std::string_view b) { return a.size() == b.size() && samples::Contains(a, b); }

// The class, the group and the speaker the manifest has, then the labels
// file's other columns with few values. `texts`: its text column, when it has
// one that groups nothing.
void ReadCategories(const DataRegistry::AudioDatasetEntry& entry, SoundIndex& index) {
    const AudioManifest& manifest = *index.manifest;
    const size_t count = manifest.rows.size();
    auto& out = index.categories;
    if (!entry.Unlabeled() && !manifest.class_names.empty()) {
        samples::Category& classes = out.emplace_back();
        classes.name = "class";
        for (const std::string& name : manifest.class_names) classes.values.push_back(Utf8(name));
        for (const auto& row : manifest.rows) classes.of_row.push_back(row.label);
    }
    if (!manifest.group_column.empty()) {
        samples::Category& groups = out.emplace_back();
        groups.name = manifest.group_column;
        for (const std::string& name : manifest.group_names) groups.values.push_back(Utf8(name));
        for (const auto& row : manifest.rows) groups.of_row.push_back(row.group);
    }
    if (entry.csv_path.empty()) return;

    // The file as the listing read it: one row of cells per manifest row. One
    // that was changed since says it of other recordings.
    const PairedSpeechHead table = ReadPairedSpeechHead(entry.csv_path, '\0', true, '"', count + 1);
    if (!table.error.empty() || table.rows.size() != count) {
        if (!table.error.empty()) spdlog::debug("Sound index: the labels file's columns are not read: {}", table.error);
        return;
    }
    const auto known = [&](PairedSpeechRole role) { return FindPairedSpeechColumn(table.columns, role, {}); };
    const int files = FindPairedSpeechColumn(table.columns, PairedSpeechRole::Audio, entry.filename_col);
    for (size_t r = 0; r < count && files >= 0; ++r) {
        if (static_cast<size_t>(files) >= table.rows[r].size() || manifest.rows[r].modified == 0) continue;
        const std::string &cell = table.rows[r][static_cast<size_t>(files)], &path = manifest.rows[r].path;
        if (!Names(cell, path) && !Names(GenericPathText(PathFromText(cell).lexically_normal()), path)) return;
    }
    const int text = known(PairedSpeechRole::Text), durations = known(PairedSpeechRole::Durations);
    const int speaker = known(PairedSpeechRole::Speaker);
    // The label column is the one whose cells are the classes: named, or
    // found by the listing.
    const auto is_label = [&](const std::vector<std::string_view>& cells) {
        for (size_t r = 0; r < count; ++r)
            if (const int label = manifest.rows[r].label; label >= 0 && cells[r] != manifest.class_names[static_cast<size_t>(label)])
                return false;
        return true;
    };
    bool label_seen = false;
    const size_t of_manifest = out.size();
    for (size_t c = 0; c < table.columns.size(); ++c) {
        const auto column = static_cast<int>(c);
        if (column == files || column == durations) continue;
        std::vector<std::string_view> cells(count);
        for (size_t r = 0; r < count; ++r)
            if (c < table.rows[r].size()) cells[r] = table.rows[r][c];
        if (!label_seen && is_label(cells)) {
            label_seen = true;
            continue;
        }
        const bool taken = std::any_of(out.begin(), out.end(),
                                       [&](const samples::Category& have) { return SameName(have.name, table.columns[c]); });
        if (taken) continue;
        samples::Category category = CategoryOf(table.columns[c], cells);
        const size_t values = category.values.size();
        if (values >= 2 && (column == speaker || (values <= kMostCategoryValues && values * 2 <= count))) {
            out.push_back(std::move(category));
        } else if (column == text) {
            index.texts.reserve(count);
            for (const std::string_view cell : cells) index.texts.push_back(Utf8(std::string(cell)));
        }
    }
    // No column has the labels that were loaded: the file has others now.
    if (!label_seen) {
        out.resize(of_manifest);
        index.texts.clear();
    }
}

// A table's columns beside the one that names the recordings, a row of `rows`
// per recording.
void ReadTableColumns(const arrow::Table& rows, const std::string& sound, SoundIndex& index) {
    const auto count = static_cast<size_t>(rows.num_rows());
    const std::vector<int64_t> looked_at = SampleRowsOf(count);
    for (int c = 0; c < rows.num_columns(); ++c) {
        const std::string& name = rows.schema()->field(c)->name();
        const auto column = WithoutDictionary(rows.column(c));
        const auto stored = column->type()->id();
        if (name == sound || !(IsText(*column) || stored == arrow::Type::BOOL || arrow::is_integer(stored))) continue;
        const std::vector<TypeChoice> types = TypesOfColumn(SampleColumn(name, rows.column(c), looked_at));
        const std::string type = types.empty() ? std::string() : types.front().type->id;
        const auto texts = arrow::compute::Cast(column, arrow::large_utf8());
        if (!texts.ok()) continue;
        std::vector<std::string_view> cells;
        cells.reserve(count);
        ForEachText(*texts->chunked_array(), {}, [&](int64_t, std::string_view cell) { cells.push_back(TrimmedCell(cell)); });
        samples::Category category = CategoryOf(Utf8(name), cells);
        const size_t values = category.values.size();
        if (values >= 2 && (type == kCategoryType || (values <= kMostCategoryValues && values * 2 <= count))) {
            index.categories.push_back(std::move(category));
        } else if (type == kTextType && index.texts.empty()) {
            index.texts.reserve(count);
            for (const std::string_view cell : cells) index.texts.push_back(Utf8(std::string(cell)));
        }
    }
}

// ---- What the facts say ----

void Judge(SoundIndex& index) {
    const auto& rows = index.manifest->rows;
    const size_t count = rows.size();
    index.checks.assign(count, 0);
    index.copy_of.assign(count, -1);
    struct First8 {
        size_t operator()(const std::array<uint8_t, 16>& digest) const {
            size_t hash = 0;
            std::memcpy(&hash, digest.data(), sizeof(hash));
            return hash;
        }
    };
    std::unordered_map<std::array<uint8_t, 16>, int32_t, First8> first;
    first.reserve(count);
    std::vector<double> levels;
    levels.reserve(count);
    for (size_t r = 0; r < count; ++r) {
        const SoundFacts& f = index.facts[r];
        uint32_t& checks = index.checks[r];
        if (!f.error.empty()) {
            checks = f.error == audio::kNoBytes || f.error == audio::kNoSamples ? kSoundEmpty : kSoundUnreadable;
            continue;
        }
        if (!(f.LevelDb() >= kQuietDb)) checks |= kSoundQuiet;
        else levels.push_back(f.LevelDb());
        if (f.SilenceShare() > kLongSilenceShare) checks |= kSoundLongSilence;
        if (f.clipped > 0) checks |= kSoundClipped;
        const auto [it, added] = first.emplace(f.digest, static_cast<int32_t>(r));
        if (!added && index.Inside(static_cast<size_t>(it->second)) != index.Inside(r)) {
            checks |= kSoundCopy;
            index.copy_of[r] = it->second;
        }
        if (!rows[r].Usable()) checks |= kSoundLeftOut;
    }
    if (!levels.empty()) {
        const auto middle = levels.begin() + static_cast<std::ptrdiff_t>(levels.size() / 2);
        std::nth_element(levels.begin(), middle, levels.end());
        index.usual_level_db = *middle;
    }
}

template <typename Builder, typename Value>
void Append(Builder& builder, bool present, const Value& value) {
    if (present) (void)builder.Append(value);
    else (void)builder.AppendNull();
}

}  // namespace

double SoundFacts::LevelDb() const { return Decibels(rms); }
double SoundFacts::PeakDb() const { return Decibels(peak); }

const std::string& SoundIndex::Inside(size_t row) const {
    const auto file = manifest->file_of.find(row);
    return file == manifest->file_of.end() ? manifest->rows[row].path : file->second;
}

std::string_view SoundIndex::File(size_t row) const {
    const std::string_view path = Inside(row);
    const size_t slash = path.rfind('/');
    return slash == std::string_view::npos ? path : path.substr(slash + 1);
}

SoundFacts ReadSoundFacts(const fs::path& file) {
    SoundFacts facts;
    try {
        Hear(file, facts);
    } catch (const std::exception& e) {
        facts.error = e.what();
    }
    return facts;
}

AudioFileCheck HearWhileChecking(std::shared_ptr<HeardSounds> heard) {
    return [heard = std::move(heard)](const std::string& path, const fs::path& file) {
        SoundFacts facts;
        AudioFileFacts checked = Hear(file, facts);
        const std::lock_guard<std::mutex> lock(heard->mutex);
        heard->facts.insert_or_assign(path, std::move(facts));
        return checked;
    };
}

fs::path SoundIndex::Path(size_t row) const {
    return (folder / PathFromText(Inside(row))).make_preferred();
}

std::string_view SoundIndex::Text(size_t row) const {
    return row < texts.size() ? std::string_view(texts[row]) : std::string_view();
}

std::string SoundIndex::Problem(size_t row) const {
    const std::string& why = manifest->rows[row].unusable;
    return why.empty() ? facts[row].error : why;
}

namespace {

// The index without what the columns say; null when it was stopped.
std::shared_ptr<SoundIndex> HearAll(const DataRegistry::AudioDatasetEntry& entry, const std::string& names,
                                    const SoundIndexProgress& progress, bool again, int threads, HeardSounds* heard) {
    auto index = std::make_shared<SoundIndex>();
    index->folder = entry.folder_path;
    index->manifest = entry.manifest;
    const auto& rows = entry.manifest->rows;
    index->facts.resize(rows.size());

    index->bytes.reserve(rows.size());
    std::vector<int64_t> written;  // each file's write time; 0: not known
    written.reserve(rows.size());
    for (const AudioManifestRow& row : rows) {
        index->bytes.push_back(row.bytes);
        written.push_back(row.modified);
    }
    for (const auto& [r, file] : entry.manifest->file_of) {  // the listing did not look at these
        std::error_code size_error, time_error;
        const fs::path path = index->Path(r);
        const auto bytes = fs::file_size(path, size_error);
        const auto time = fs::last_write_time(path, time_error);
        if (size_error || time_error) continue;
        index->bytes[r] = static_cast<uint64_t>(bytes);
        written[r] = static_cast<int64_t>(time.time_since_epoch().count());
    }

    // Each file once, whatever rows name it; then the ones not heard or kept.
    std::unordered_map<std::string_view, size_t> first;
    first.reserve(rows.size());
    std::vector<size_t> files, to_read;
    for (size_t r = 0; r < rows.size(); ++r)
        if (first.emplace(index->Inside(r), r).second) files.push_back(r);
    // Without a size and a time nothing says that the file is still the same
    // (the listing found none): read every time.
    const auto can_keep = [&](size_t r) { return index->bytes[r] > 0 || written[r] != 0; };
    const fs::path path = KeptPath(entry, names);
    Kept kept = again ? Kept{} : ReadKept(path);
    size_t used = 0;     // of those kept
    bool fresh = false;  // something to keep that was not
    for (const size_t r : files) {
        if (heard) {
            if (const auto it = heard->facts.find(index->Inside(r)); it != heard->facts.end()) {
                index->facts[r] = std::move(it->second);
                fresh = fresh || can_keep(r);
                continue;
            }
        }
        const auto it = kept.find(index->Inside(r));
        if (it != kept.end() && can_keep(r) && it->second.bytes == index->bytes[r] && it->second.modified == written[r]) {
            index->facts[r] = std::move(it->second.facts);
            ++used;
        } else {
            to_read.push_back(r);
            fresh = fresh || can_keep(r);
        }
    }
    const bool outdated = fresh || used != kept.size();  // or files are gone
    kept.clear();
    if (heard) heard->facts.clear();

    std::atomic<bool> stopped{false};
    std::mutex progress_mutex;
    size_t done = 0;
    std::vector<uint8_t> read(rows.size(), 1);
    for (const size_t r : to_read) read[r] = 0;
    if (progress && !progress(0, to_read.size())) stopped = true;
    if (threads <= 0) threads = static_cast<int>(std::clamp(std::thread::hardware_concurrency() / 4, 1u, 4u));
    WorkerPool pool(threads);
    pool.Run(to_read.size(), [&](size_t i) {
        if (stopped) return;
        const size_t r = to_read[i];
        const AudioManifestRow& row = rows[r];
        SoundFacts& facts = index->facts[r];
        facts = ReadSoundFacts(index->Path(r));
        if (row.Usable() && facts.error.empty() &&
            (facts.frames != row.frames || facts.sample_rate != row.sample_rate || facts.channels != row.channels))
            facts.error = "it is another recording than the one that was loaded: press Apply on the Data Input";
        read[r] = 1;
        const std::lock_guard<std::mutex> lock(progress_mutex);
        ++done;
        if (progress && (done % 32 == 0 || done == to_read.size()) && !progress(done, to_read.size())) stopped = true;
    });
    index->files_read = done;
    // Stopped while reading all again: what is kept is more than what was read.
    // A file that can be used and was out of reach just now is read next time.
    if (outdated && !(again && stopped)) {
        std::vector<size_t> have;
        have.reserve(files.size());
        for (const size_t r : files)
            if (read[r] && can_keep(r) && (index->facts[r].error.empty() || !rows[r].Usable())) have.push_back(r);
        Keep(path, *index, written, have);
    }
    if (stopped) return nullptr;
    for (size_t r = 0; r < rows.size(); ++r)
        if (const size_t same = first.at(index->Inside(r)); same != r) {
            index->facts[r] = index->facts[same];
            index->bytes[r] = index->bytes[same];
        }
    return index;
}

}  // namespace

std::shared_ptr<const SoundIndex> BuildSoundIndex(const DataRegistry::AudioDatasetEntry& entry,
                                                  const SoundIndexProgress& progress, bool again, int threads,
                                                  HeardSounds* heard) {
    if (!entry.manifest) throw std::runtime_error("the recordings are not loaded: press Apply on the Data Input");
    auto index = HearAll(entry, PathText(entry.csv_path), progress, again, threads, heard);
    if (!index) return nullptr;
    ReadCategories(entry, *index);
    Judge(*index);
    return index;
}

std::shared_ptr<const SoundIndex> BuildSoundIndex(const TableSounds& sounds, const SoundIndexProgress& progress, bool again, int threads) {
    const auto column = sounds.table ? sounds.table->GetColumnByName(sounds.column) : nullptr;
    if (!column) throw std::runtime_error("the table has no column '" + sounds.column + "' of sounds");
    bool stopped = false;
    std::shared_ptr<const ColumnSounds> found;
    try {
        found = SoundsOfColumn(column, sounds.folder, sounds.sample_rate,
                               [&](size_t done, size_t total) { return !(stopped = stopped || (progress && !progress(done, total))); }, true);
    } catch (const std::exception&) {
        if (stopped) return nullptr;
        throw;
    }

    HeardSounds heard;  // what was found when they were decoded, unless another index took it
    if (found->heard) {
        const std::lock_guard<std::mutex> lock(found->heard->mutex);
        heard.facts.swap(found->heard->facts);
    }

    // Each file, then each name without one, and the first row of each.
    const auto entry = std::make_shared<DataRegistry::AudioDatasetEntry>(found->entry);
    auto manifest = std::make_shared<AudioManifest>(entry->manifest ? *entry->manifest : AudioManifest{});
    const size_t files = manifest->rows.size();
    std::vector<int64_t> first(files, -1);
    const auto names = WithoutDictionary(column);
    if (!IsText(*names)) throw std::runtime_error("the column '" + sounds.column + "' holds no names of files");
    std::unordered_map<std::string_view, size_t> missing;
    ForEachText(*names, {}, [&](int64_t row, std::string_view cell) {
        const uint32_t file = found->of_row[static_cast<size_t>(row)];
        if (file != kNoName) {
            if (first[file] < 0) first[file] = row;
            return;
        }
        cell = TrimmedCell(cell);
        if (cell.empty() || !missing.emplace(cell, manifest->rows.size()).second) return;
        AudioManifestRow& gone = manifest->rows.emplace_back();
        gone.path = std::string(cell);
        gone.unusable = WhyNoSound(*found, *names, static_cast<size_t>(row));
        first.push_back(row);
    });
    for (AudioManifestRow& file : manifest->rows) file.label = -1;
    manifest->class_names.clear();
    entry->manifest = manifest;
    if (manifest->rows.empty()) throw std::runtime_error("no cell of the column '" + sounds.column + "' names a file");

    auto index = HearAll(*entry, "column " + sounds.column, progress, again, threads, again ? nullptr : &heard);
    if (!index) return nullptr;
    index->column = sounds.column;
    index->recordings = entry;
    index->file_of_row = {found, &found->of_row};
    arrow::Int64Builder rows;
    std::shared_ptr<arrow::Array> taken;
    if (auto status = rows.AppendValues(first); !status.ok() || !(status = rows.Finish(&taken)).ok()) throw std::runtime_error(status.ToString());
    const auto beside = arrow::compute::Take(sounds.table, taken);
    if (!beside.ok()) throw std::runtime_error("the table's rows cannot be read: " + beside.status().message());
    ReadTableColumns(*beside->table(), sounds.column, *index);
    Judge(*index);
    return index;
}

const std::vector<samples::Check>& SoundChecks() {
    static const std::vector<samples::Check> checks = {
        {"quiet", "Quiet", "Below -35 dB (RMS), silent recordings included", true},
        {"long_silence", "Long silence",
         "The silence at the start and the end is more than 30 % of the length. Silence is 35 dB or more below the "
         "recording's loudest 10 ms.",
         true},
        {"unreadable", "Cannot be read", "The file is missing, damaged or of a type the Engine does not read", true},
        {"clipped", "Clipped", "Three samples or more in a row at full scale"},
        {"copy", "Exact copy", "The same sound, sample by sample, as a recording before it"},
        {"empty", "Empty", "0 bytes, or a file without a sample"},
        {"left_out", "Left out", "It can be read, but training does not use its row: no label, or listed again"},
    };
    return checks;
}

std::string SoundChecksText(uint32_t checks) {
    std::string text;
    const auto& names = SoundChecks();
    for (size_t c = 0; c < names.size(); ++c)
        if (checks >> c & 1u) text += (text.empty() ? "" : ", ") + names[c].label;
    return text;
}

std::shared_ptr<arrow::Table> SoundIndexTable(const SoundIndex& index) {
    const size_t count = index.Count();
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> columns;
    const auto add = [&](const std::string& name, arrow::ArrayBuilder& builder) {
        // A category of the labels file can have the name of a column here.
        std::string unique = name;
        while (std::any_of(fields.begin(), fields.end(), [&](const auto& f) { return SameName(f->name(), unique); })) unique += "_2";
        std::shared_ptr<arrow::Array> column;
        (void)builder.Finish(&column);
        fields.push_back(arrow::field(unique, builder.type()));
        columns.push_back(std::move(column));
    };
    arrow::StringBuilder path, file, text, found, copy_of;
    arrow::DoubleBuilder seconds, level, peak, silence;
    arrow::Int32Builder rate, channels;
    arrow::Int64Builder clipped, bytes;
    arrow::BooleanBuilder readable;
    bool any_text = false;
    for (size_t r = 0; r < count; ++r) {
        const SoundFacts& f = index.facts[r];
        const bool read = f.error.empty();
        const std::string_view words = index.Text(r);
        any_text = any_text || !words.empty();
        (void)path.Append(PathText(index.Path(r)));
        (void)file.Append(Utf8(std::string(index.File(r))));
        Append(text, !words.empty(), words);
        Append(seconds, read, f.Seconds());
        Append(rate, read, f.sample_rate);
        Append(channels, read, f.channels);
        Append(level, read && f.rms > 0.0, f.LevelDb());
        Append(peak, read && f.peak > 0.0f, f.PeakDb());
        Append(silence, read, f.SilenceShare());
        Append(clipped, read, f.clipped);
        (void)bytes.Append(static_cast<int64_t>(index.bytes[r]));
        (void)readable.Append(read);
        (void)found.Append(SoundChecksText(index.checks[r]));
        const int32_t copy = index.copy_of[r];
        Append(copy_of, copy >= 0, copy >= 0 ? index.Inside(static_cast<size_t>(copy)) : std::string());
    }
    add("path", path);
    add("file", file);
    for (const samples::Category& category : index.categories) {
        const bool classes = &category == &index.categories.front() && category.name == "class";
        arrow::Int32Builder label;
        arrow::StringBuilder value;
        for (const int32_t v : category.of_row) {
            const bool has = v >= 0 && static_cast<size_t>(v) < category.values.size();
            if (classes) Append(label, has, v);
            Append(value, has, has ? category.values[static_cast<size_t>(v)] : std::string());
        }
        if (classes) add("label", label);
        add(classes ? "label_name" : category.name, value);
    }
    if (any_text) add("text", text);
    add("seconds", seconds);
    add("sample_rate", rate);
    add("channels", channels);
    add("level_db", level);
    add("peak_db", peak);
    add("silence", silence);
    add("clipped", clipped);
    add("bytes", bytes);
    add("readable", readable);
    add("found", found);
    add("copy_of", copy_of);
    return arrow::Table::Make(arrow::schema(std::move(fields)), std::move(columns), static_cast<int64_t>(count));
}

}  // namespace cyxwiz
