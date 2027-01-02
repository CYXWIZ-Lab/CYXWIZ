#include "pins_batcher.h"

#include "audio_features.h"
#include "graph_compiler.h"
#include "label_policy.h"
#include "path_text.h"
#include "time_to_event_target.h"
#include "training_batcher_setup.h"

#include <arrow/api.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace cyxwiz {

namespace {

constexpr const char* kName = "PinsBatcher";

std::vector<std::string> NamesOf(const std::vector<std::unique_ptr<PartReader>>& readers) {
    std::vector<std::string> names;
    for (const auto& reader : readers) names.push_back(reader->Pin().name);
    return names;
}

// Rows whose values are equal are one item: its number, by row. Of an item its
// hash and its first row are kept, and two rows of one hash are read again and
// compared: the values of every text would be larger than the texts.
std::vector<int32_t> NumberItems(const PartReader& reader, size_t rows) {
    constexpr size_t kBytesAtOnce = size_t{4} << 20;  // one long row makes no block of thousands as long
    const PartFormat& format = reader.Format();
    PartScratch scratch;
    std::vector<int32_t> lengths, length(1);
    std::vector<std::byte> values, first;
    const auto read = [&](std::span<const uint32_t> of, std::span<const int32_t> steps_of, size_t steps, std::vector<std::byte>& into) {
        into.resize(of.size() * std::max<size_t>(1, steps) * format.RowBytes());
        reader.Write({of}, steps_of, steps, into.data(), scratch);
    };
    const auto text = [](const std::byte* from, size_t bytes) { return std::string_view(reinterpret_cast<const char*>(from), bytes); };
    std::vector<int32_t> numbered(rows);
    std::vector<uint32_t> firsts;                             // each item's first row
    std::unordered_multimap<size_t, int32_t> items_of_hash;
    ForEveryRow(rows, [&](size_t start, const BatchRows& block) {
        const size_t n = block.rows.size();
        if (format.steps) {
            lengths.resize(n);
            reader.Lengths(block, lengths.data());
        }
        for (size_t from = 0, to = 0; from < n; from = to) {
            size_t steps = 0, most = 0;
            for (; to < n; ++to) {
                most = format.steps ? std::max<size_t>({1, steps, static_cast<size_t>(lengths[to])}) : 0;
                if (to > from && (to - from + 1) * std::max<size_t>(1, most) * format.RowBytes() > kBytesAtOnce) break;
                steps = most;
            }
            read(block.rows.subspan(from, to - from), format.steps ? std::span<const int32_t>(lengths).subspan(from, to - from) : std::span<const int32_t>(), steps, values);
            const size_t stride = std::max<size_t>(1, steps) * format.RowBytes();
            for (size_t i = from; i < to; ++i) {
                const std::string_view value = text(values.data() + (i - from) * stride, format.steps ? static_cast<size_t>(lengths[i]) * format.RowBytes() : stride);
                const size_t hash = std::hash<std::string_view>{}(value);
                int32_t item = -1;
                const auto [begin, end] = items_of_hash.equal_range(hash);
                for (auto same = begin; same != end && item < 0; ++same) {
                    const uint32_t row = firsts[static_cast<size_t>(same->second)];
                    const std::span<const uint32_t> one(&row, 1);
                    if (format.steps) {
                        reader.Lengths({one}, length.data());
                        if (length[0] != lengths[i]) continue;
                    }
                    read(one, format.steps ? std::span<const int32_t>(length) : std::span<const int32_t>(), format.steps ? std::max<size_t>(1, static_cast<size_t>(length[0])) : 0, first);
                    if (text(first.data(), value.size()) == value) item = same->second;
                }
                if (item < 0) {
                    item = static_cast<int32_t>(firsts.size());
                    firsts.push_back(static_cast<uint32_t>(start + i));
                    items_of_hash.emplace(hash, item);
                }
                numbered[start + i] = item;
            }
        }
    });
    return numbered;
}

// The class `reader` gives each of `rows`.
std::vector<int> ClassesOfRows(const PartReader& reader, std::span<const uint32_t> rows) {
    PartScratch scratch;
    std::vector<std::byte> values(rows.size() * reader.Format().RowBytes());
    reader.Write({rows}, {}, 0, values.data(), scratch);
    std::vector<int> classes(rows.size());
    const auto read = [&classes](const auto* ids) {
        for (size_t i = 0; i < classes.size(); ++i) classes[i] = static_cast<int>(ids[i]);
    };
    if (reader.Format().dtype == DataType::Int64) read(reinterpret_cast<const int64_t*>(values.data()));
    else if (reader.Format().dtype == DataType::Int32) read(reinterpret_cast<const int32_t*>(values.data()));
    else read(reinterpret_cast<const float*>(values.data()));
    return classes;
}

SampleSplitParts PartsOf(const std::vector<int8_t>& parts) {
    SampleSplitParts of;
    std::vector<size_t>* const each[] = {&of.train, &of.val, &of.test};
    for (size_t part = 0; part < 3; ++part)
        each[part]->reserve(static_cast<size_t>(std::count(parts.begin(), parts.end(), static_cast<int8_t>(part))));
    for (size_t row = 0; row < parts.size(); ++row)
        if (parts[row] >= 0 && parts[row] <= 2) each[parts[row]]->push_back(row);
    return of;
}

}  // namespace

size_t TakeOutRowsNotRead(const PartReaders& readers, std::vector<int8_t>& parts, std::string& first, std::vector<uint32_t>* train) {
    size_t left = 0;
    readers.ForEach([&](const PartReader& reader) {
        std::string why;
        for (const uint32_t row : reader.RowsNotRead(why)) {
            if (parts[row] < 0 || parts[row] > 2) continue;
            if (train && parts[row] == 0) train->push_back(row);
            parts[row] = kNotRead;
            if (left++ == 0) first = why;
        }
    });
    return left;
}

void RefuseRowsWithoutSteps(const PartReaders& readers, const std::vector<std::string>& pins, std::span<const int8_t> parts) {
    std::vector<int32_t> lengths;
    for (const std::string& pin : pins) {
        const PartReader* reader = readers.Find(pin);
        if (!reader || !reader->Format().steps || std::find(readers.Unread().begin(), readers.Unread().end(), pin) != readers.Unread().end()) continue;
        size_t empty = 0, first_empty = 0;
        ForEveryRow(parts.size(), [&](size_t first, const BatchRows& rows) {
            lengths.resize(rows.rows.size());
            reader->Lengths(rows, lengths.data());
            for (size_t i = 0; i < lengths.size(); ++i)
                if (lengths[i] <= 0 && parts[first + i] >= 0 && parts[first + i] <= 2 && empty++ == 0) first_empty = first + i;
        });
        if (empty > 0)
            throw std::runtime_error("Pin '" + pin + "': " + std::to_string(empty) + (empty == 1 ? " row holds" : " rows hold") +
                                     " nothing to read, such as an empty list or a text of spaces, first row " + std::to_string(first_empty) +
                                     ". Leave such rows out before the Data Split (a SQL Query step can), or fix the file.");
    }
}

PinsBatcher::PinsBatcher(PinsSource source)
    : table_(std::move(source.table)),
      parts_(std::move(source.parts)),
      pins_(NamesOf(source.readers)),
      readers_(std::move(source.readers), parts_.size(), std::move(source.asked)),
      column_names_(std::move(source.column_names)),
      class_names_(std::move(source.class_names)),
      labels_(std::move(source.labels)),
      settings_(source.order),
      classes_(std::move(source.classes)),
      check_(std::move(source.check)),
      classes_pin_(std::move(source.classes_pin)),
      label_pin_(std::move(source.label_pin)),
      normalized_(std::move(source.normalized)),
      order_(kName, settings_.batch_size, settings_.shuffle, settings_.seed),
      row_weights_(std::move(source.weights)) {
    order_.SetParts(PartsOf(parts_));
    order_.SetDropLast(settings_.drop_last);
    std::string names;
    for (const std::string& pin : pins_) names += (names.empty() ? "" : ", ") + pin;
    spdlog::info("{}: {} train / {} validation / {} test rows, batch_size={}, pins {}", kName,
                 Part(BatcherPhase::Train).size(), Part(BatcherPhase::Val).size(), Part(BatcherPhase::Test).size(),
                 settings_.batch_size, names);
    // What the pins say of the rows is known once they are prepared.
    if (AsksThePins()) {
        Reset();
    } else {
        ReadRowFacts();
        round_ = 1;
    }
}

PinsBatcher::~PinsBatcher() = default;

void PinsBatcher::Reset() {
    const std::optional<uint64_t> seed = order_.Reset();
    round_ = seed ? *seed : round_ + 1;
    begun_with_ = seed;
    passed_ = 0;
}

bool PinsBatcher::AsksThePins() const { return settings_.ReadsClasses() || settings_.ReadsLengths(); }

void PinsBatcher::SetRoleTransform(const RoleTransform& transform) {
    transform_ = transform;
    if (transform.normalize && !normalized_.empty()) readers_.SetNormalize(normalized_, transform, column_names_);
}

void PinsBatcher::SkipBatches(size_t batches) {
    passed_ += batches;
    PassOver(batches);
}

// What a row draws comes from the epoch and its place, and is made as the
// batches are: a reader that draws is asked for what the skipped ones drew.
void PinsBatcher::PassOver(size_t batches) {
    if (order_.Phase() != BatcherPhase::Train || !readers_.AnyDraws()) return order_.Skip(batches);
    for (; batches > 0 && !order_.Complete(); --batches) {
        const std::span<const uint32_t> rows = order_.BatchRows();
        readers_.PassOver({rows, true, round_, order_.Place()});
        order_.Advance();
    }
}

std::optional<TrainChannelMoments> PinsBatcher::MeasureTrainChannels() const {
    const PartReader* reader = prepared_ && !normalized_.empty() ? readers_.Find(normalized_) : nullptr;
    auto moments = reader ? reader->MeasureChannels(Part(BatcherPhase::Train)) : std::nullopt;
    if (moments) moments->total = Part(BatcherPhase::Train).size() + Part(BatcherPhase::Val).size() + Part(BatcherPhase::Test).size();
    return moments;
}

// The rows a pin could not read (a picture's file is missing or damaged) leave
// their part after the split, so the others stay where it put them.
bool PinsBatcher::LeaveOutRowsNotRead() {
    std::string first;
    std::vector<uint32_t> train;
    const size_t left = TakeOutRowsNotRead(readers_, parts_, first, &train);
    if (left == 0) return false;
    spdlog::warn("{}: {} of {} rows are left out of their part. {}", kName, left, parts_.size(), first);
    const size_t before[] = {Part(BatcherPhase::Train).size(), Part(BatcherPhase::Val).size(), Part(BatcherPhase::Test).size()};
    order_.SetParts(PartsOf(parts_));
    for (const BatcherPhase phase : {BatcherPhase::Train, BatcherPhase::Val, BatcherPhase::Test})
        if (before[static_cast<size_t>(phase)] > 0 && Part(phase).empty())
            throw std::runtime_error(std::string("No row of the ") + BatcherPhaseName(phase) + " part can be read. " + first);
    if (const PartReader* of = labels_ && !labels_->train_counts.empty() && !train.empty() ? readers_.Find(label_pin_) : nullptr) {
        try {
            LeaveOutTrainRows(*labels_, ClassesOfRows(*of, train));
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string(e.what()) + " " + first);
        }
    }
    return true;
}

void PinsBatcher::TellRun(TrainingConfiguration& config) const {
    for (auto& [name, sounds] : config.loader_pins.sounds) {
        const PartReader* const reader = prepared_ ? readers_.Find(name) : nullptr;
        const PartReader::TimeOfRows time = reader ? reader->Time(parts_) : PartReader::TimeOfRows{};
        if (time.rate <= 0) continue;
        if (sounds.shortest == 0)  // Compile, which says it, did not know the rate
            if (const std::string warning = EmptyMelBandsWarning(sounds.features, time.rate); !warning.empty()) spdlog::warn("{}", warning);
        sounds.SetTime(time.rate, time.shortest, time.longest);
        AudioPreprocessingConfig& run = config.audio_preprocessing;  // one pin's
        if (run.feature_node_id != sounds.features.feature_node_id) continue;
        run.spec.sample_rate = sounds.features.spec.sample_rate;
        run.clip_samples = sounds.features.clip_samples;
    }
}

std::vector<FittedStep> PinsBatcher::PrepareFittedSteps(const std::vector<FittedStep>& given, bool may_fit,
                                                        const std::function<bool()>& stopped) {
    if (prepared_) return steps_;
    const auto of_a_pin = [this](const FittedStep& step) {
        return std::find(pins_.begin(), pins_.end(), step.node) != pins_.end() || (classes_ && classes_->Pin().name == step.node);
    };
    steps_.clear();
    std::copy_if(given.begin(), given.end(), std::back_inserter(steps_), of_a_pin);
    PartPreparation preparation;
    preparation.parts = parts_;
    preparation.stopped = stopped;
    preparation.fitted = &steps_;
    preparation.given = &given;
    preparation.may_fit = may_fit;
    const auto whole = [](bool read) {
        if (!read) throw std::runtime_error("stopped before the data was read");
    };
    whole(readers_.Prepare(preparation));
    const bool fewer = LeaveOutRowsNotRead();
    if (check_) check_(readers_, parts_);
    RefuseRowsWithoutSteps(readers_, pins_, parts_);
    // What only the order of the Train rows reads is no part of the model: a
    // run that goes on from another's checkpoint may number it itself, and a
    // value no Train row has is of no account.
    if (classes_) {
        std::vector<int8_t> train = parts_;
        for (int8_t& part : train)
            if (part != 0) part = -1;
        preparation.parts = train;
        preparation.may_fit = true;
        whole(classes_->Prepare(preparation));
    }
    // The batches already passed over are, once more: which rows they have and
    // what those draw is known now.
    if (fewer || AsksThePins()) ReadRowFacts();
    else order_.GoBack();
    PassOver(passed_);
    prepared_ = true;
    return steps_;
}

void PinsBatcher::ReadRowFacts() {
    RowFacts facts;
    RowOrderSettings order = settings_;
    if (settings_.ReadsClasses()) {
        if (const PartReader* reader = classes_ ? classes_.get() : readers_.Find(classes_pin_)) {
            row_classes_.assign(parts_.size(), -1);
            ForEveryRow(parts_.size(), [&](size_t first, const BatchRows& rows) {
                const std::vector<int> classes = ClassesOfRows(*reader, rows.rows);
                for (size_t i = 0; i < classes.size(); ++i)
                    if (parts_[first + i] == 0) row_classes_[first + i] = classes[i];
            });
            facts.classes = row_classes_;
        }
    }
    if (settings_.ReadsLengths()) {
        // A row is as long as the longest of its parts: in seconds, where one
        // says them, else in steps.
        row_lengths_.clear();
        std::vector<int32_t> lengths;
        for (const auto& reader : readers_.All()) {
            const std::vector<float> seconds = reader->Seconds();
            if (row_lengths_.empty()) row_lengths_.assign(seconds.begin(), seconds.end());
            for (size_t i = 0; i < seconds.size(); ++i) row_lengths_[i] = std::max(row_lengths_[i], seconds[i]);
        }
        const bool in_seconds = !row_lengths_.empty();
        for (const std::string& pin : pins_) {
            const PartReader& reader = *readers_.Find(pin);
            if (in_seconds || !reader.Format().steps) continue;
            row_lengths_.resize(parts_.size(), 0.0f);
            ForEveryRow(parts_.size(), [&](size_t first, const BatchRows& rows) {
                lengths.resize(rows.rows.size());
                reader.Lengths(rows, lengths.data());
                for (size_t i = 0; i < lengths.size(); ++i) row_lengths_[first + i] = std::max(row_lengths_[first + i], static_cast<float>(lengths[i]));
            });
        }
        facts.lengths = row_lengths_;
        // Every part has one size: as many rows as ever, whatever length was asked for.
        if (row_lengths_.empty()) order.loader.batch_by = LoaderSettings::CountBy::Rows;
    }
    facts.weights = row_weights_;
    // It begins the pass anew: an epoch begun with a seed keeps it.
    order_.SetLoader(order, facts);
    if (begun_with_) {
        order_.SetEpochSeed(*begun_with_);
        order_.Reset();
    }
}

Batch PinsBatcher::Read(const BatchRows& rows) {
    if (!prepared_) PrepareFittedSteps({}, true);
    Batch batch;
    batch.fields = readers_.Read(rows);
    batch.row_ids.assign(rows.rows.begin(), rows.rows.end());
    batch.size = rows.rows.size();
    return batch;
}

Batch PinsBatcher::GetNextBatch() {
    // Before the order is read: its first preparation begins the pass again.
    if (!prepared_) PrepareFittedSteps({}, true);
    const std::span<const uint32_t> rows = order_.BatchRows();
    if (rows.empty()) return {};
    Batch batch = Read({rows, order_.Phase() == BatcherPhase::Train, round_, order_.Place()});
    order_.Advance();
    batch.last = IsEpochComplete();
    return batch;
}

std::optional<Batch> PinsBatcher::GetSourceSamples(const std::vector<size_t>& indices) {
    if (indices.empty()) return std::nullopt;
    for (const size_t index : indices) {
        if (index >= parts_.size())
            throw std::out_of_range("row " + std::to_string(index) + " is outside the " + std::to_string(parts_.size()) + " rows");
        if (parts_[index] < 0 || parts_[index] > 2)
            throw std::runtime_error("row " + std::to_string(index) + (parts_[index] == kNotRead ? " is left out: what it names cannot be read"
                                                                                               : " is in no part of the Data Split: the run does not read it"));
    }
    std::vector<uint32_t> rows(indices.size());
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = static_cast<uint32_t>(indices[i]);
    return Read({rows});
}

std::optional<BatcherPhase> PinsBatcher::SourceSamplePart(size_t index) const {
    if (index >= parts_.size() || parts_[index] < 0 || parts_[index] > 2) return std::nullopt;
    return parts_[index] == 0 ? BatcherPhase::Train : parts_[index] == 1 ? BatcherPhase::Val : BatcherPhase::Test;
}

std::string PinsBatcher::SourceSampleName(size_t index) const {
    std::string file;
    readers_.ForEach([&](const PartReader& reader) {
        if (file.empty()) file = reader.FileOfRow(index);
    });
    return PathText(PathFromText(file).filename());
}

std::shared_ptr<arrow::ChunkedArray> PinsBatcher::ColumnFor(const std::string& column, const std::vector<int64_t>& rows,
                                                            std::string& error) const {
    auto values = table_->GetColumnByName(column);
    if (!values) {
        error = "the table has no column '" + column + "'";
        return nullptr;
    }
    for (const int64_t row : rows) {
        if (row >= 0 && row < values->length()) continue;
        error = "row " + std::to_string(row) + " is outside the table";
        return nullptr;
    }
    return values;
}

bool PinsBatcher::ColumnTextAtRows(const std::string& column, const std::vector<int64_t>& rows,
                                   std::vector<std::string>& values, std::string& error) const {
    const auto of = ColumnFor(column, rows, error);
    if (of) ColumnTextAt(*of, 0, rows, values);
    return of != nullptr;
}

bool PinsBatcher::ColumnNumbersAtRows(const std::string& column, const std::vector<int64_t>& rows,
                                      std::vector<double>& values, std::string& error) const {
    const auto of = ColumnFor(column, rows, error);
    values.clear();
    if (of) ColumnNumbersAt(*of, 0, rows, values);
    return of != nullptr;
}

bool PinsBatcher::VisitPartColumns(const std::vector<std::string>& columns, const PartColumnsVisitor& visit,
                                   std::string& error) const {
    std::vector<std::shared_ptr<arrow::ChunkedArray>> read;
    for (const std::string& column : columns) {
        read.push_back(ColumnFor(column, {}, error));
        if (!read.back()) return false;
    }
    const std::vector<size_t>& part = Part(order_.Phase());
    return visit(read, {part.begin(), part.end()}, error);
}

std::string PinsBatcher::FilesRead() const {
    std::string read;
    readers_.ForEach([&](const PartReader& reader) {
        if (const std::string files = reader.FilesRead(); !files.empty()) read += (read.empty() ? "" : " ") + files;
    });
    return read;
}

bool PinsBatcher::ItemNumbersAtRows(const std::string& part, const std::vector<int64_t>& rows,
                                    std::vector<int32_t>& items, std::string& error) const {
    const PartReader* reader = readers_.Find(part);
    if (!reader || !prepared_) {
        error = "the batch has no part '" + part + "'";
        return false;
    }
    const std::span<const uint32_t> own = reader->Items();
    std::vector<int32_t>& numbered = items_[part];
    if (own.empty() && numbered.empty()) numbered = NumberItems(*reader, parts_.size());
    items.clear();
    items.reserve(rows.size());
    for (const int64_t row : rows) {
        if (row < 0 || static_cast<size_t>(row) >= parts_.size()) {
            error = "row " + std::to_string(row) + " is outside the table";
            return false;
        }
        items.push_back(own.empty() ? numbered[static_cast<size_t>(row)] : static_cast<int32_t>(own[static_cast<size_t>(row)]));
    }
    return true;
}

}  // namespace cyxwiz
