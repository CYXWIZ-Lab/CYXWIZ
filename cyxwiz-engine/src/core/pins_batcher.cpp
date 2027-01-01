#include "pins_batcher.h"

#include "time_to_event_target.h"

#include <arrow/api.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace cyxwiz {

namespace {

constexpr const char* kName = "PinsBatcher";

// The normalized pin's reader: its rows scaled where they were written, before
// they go to the device, with the table batchers' own arithmetic.
class NormalizedReader final : public PartReader {
public:
    NormalizedReader(std::unique_ptr<PartReader> of, const TableNormalize& normalize)
        : PartReader(PartSource{of->Pin()}), of_(std::move(of)), normalize_(normalize) {
        format_ = of_->Format();
    }

    std::vector<std::string> Reads() const override { return of_->Reads(); }
    void CountMissing(const PartPreparation& preparation, std::vector<MissingColumn>& missing) const override {
        of_->CountMissing(preparation, missing);
    }
    bool Prepare(const PartPreparation& preparation) override {
        const bool whole = of_->Prepare(preparation);
        format_ = of_->Format();
        return whole;
    }
    void Lengths(const BatchRows& batch, int32_t* lengths) const override { of_->Lengths(batch, lengths); }
    void Write(const BatchRows& batch, std::span<const int32_t> lengths, size_t steps, std::byte* out,
               PartScratch& scratch) const override {
        of_->Write(batch, lengths, steps, out, scratch);
        const size_t columns = format_.row.empty() ? 1 : format_.row.back();
        normalize_.Apply(reinterpret_cast<float*>(out), batch.rows.size() * (format_.RowBytes() / sizeof(float)), columns);
    }

private:
    const std::unique_ptr<PartReader> of_;
    const TableNormalize& normalize_;
};

std::vector<std::unique_ptr<PartReader>> WithNormalize(std::vector<std::unique_ptr<PartReader>> readers,
                                                       const std::string& pin, const TableNormalize& normalize) {
    for (auto& reader : readers) {
        if (pin.empty() || reader->Pin().name != pin) continue;
        const PartFormat& format = reader->Format();
        if (format.dtype != DataType::Float32 || format.steps)
            throw std::runtime_error("Normalize scales columns of numbers, and the pin '" + pin + "' gives none.");
        reader = std::make_unique<NormalizedReader>(std::move(reader), normalize);
    }
    return readers;
}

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

PinsBatcher::PinsBatcher(PinsSource source)
    : table_(std::move(source.table)),
      parts_(std::move(source.parts)),
      pins_(NamesOf(source.readers)),
      readers_(WithNormalize(std::move(source.readers), source.normalized, normalize_), parts_.size()),
      column_names_(std::move(source.column_names)),
      class_names_(std::move(source.class_names)),
      settings_(source.order),
      classes_(std::move(source.classes)),
      row_classes_of_(std::move(source.row_classes)),
      row_lengths_of_(std::move(source.row_lengths)),
      prepare_data_(std::move(source.prepare)),
      check_(std::move(source.check)),
      classes_pin_(std::move(source.classes_pin)),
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
    normalize_ = {};
    if (transform.normalize && !normalized_.empty())
        normalize_.Set(transform.norm_mean, transform.norm_std, transform.per_column, transform.channel_mean,
                       transform.channel_std, column_names_.size(), transform.norm_columns, column_names_);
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
    if (check_) check_(readers_);
    RefuseRowsWithoutSteps();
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
    if (AsksThePins()) {
        const size_t passed = passed_;
        ReadRowFacts();
        order_.Skip(passed);
    }
    prepared_ = true;
    return steps_;
}

// A loss that reads the lengths divides by a batch's real steps on the device
// and reads nothing back, and a recurrent layer ends a row at its last step.
void PinsBatcher::RefuseRowsWithoutSteps() const {
    std::vector<int32_t> lengths;
    for (const std::string& pin : pins_) {
        const PartReader& reader = *readers_.Find(pin);
        if (!reader.Format().steps) continue;
        ForEveryRow(parts_.size(), [&](size_t first, const BatchRows& rows) {
            lengths.resize(rows.rows.size());
            reader.Lengths(rows, lengths.data());
            for (size_t i = 0; i < lengths.size(); ++i)
                if (lengths[i] <= 0 && parts_[first + i] >= 0 && parts_[first + i] <= 2)
                    throw std::runtime_error("Pin '" + pin + "': row " + std::to_string(first + i) +
                                             " is empty, and every row needs at least one step. Remove such rows with a step.");
        });
    }
}

void PinsBatcher::ReadRowFacts() {
    PartScratch scratch;
    RowFacts facts;
    RowOrderSettings order = settings_;
    if (settings_.ReadsClasses() && row_classes_of_) {
        row_classes_ = row_classes_of_();
        facts.classes = row_classes_;
    } else if (settings_.ReadsClasses()) {
        if (const PartReader* reader = classes_ ? classes_.get() : readers_.Find(classes_pin_)) {
            row_classes_.assign(parts_.size(), -1);
            std::vector<std::byte> values;
            ForEveryRow(parts_.size(), [&](size_t first, const BatchRows& rows) {
                values.resize(rows.rows.size() * reader->Format().RowBytes());
                reader->Write(rows, {}, 0, values.data(), scratch);
                const auto read = [&](const auto* ids) {
                    for (size_t i = 0; i < rows.rows.size(); ++i)
                        if (parts_[first + i] == 0) row_classes_[first + i] = static_cast<int>(ids[i]);
                };
                if (reader->Format().dtype == DataType::Int64) read(reinterpret_cast<const int64_t*>(values.data()));
                else if (reader->Format().dtype == DataType::Int32) read(reinterpret_cast<const int32_t*>(values.data()));
                else read(reinterpret_cast<const float*>(values.data()));
            });
            facts.classes = row_classes_;
        }
    }
    if (settings_.ReadsLengths() && row_lengths_of_) {
        row_lengths_ = row_lengths_of_();
        facts.lengths = row_lengths_;
    } else if (settings_.ReadsLengths()) {
        // A batch is as long as its longest part.
        const PartReader* longest = nullptr;
        for (const std::string& pin : pins_) {
            const PartReader* reader = readers_.Find(pin);
            if (reader->Format().steps && (!longest || reader->Format().longest > longest->Format().longest)) longest = reader;
        }
        if (longest) {
            row_lengths_.resize(parts_.size());
            std::vector<int32_t> lengths;
            ForEveryRow(parts_.size(), [&](size_t first, const BatchRows& rows) {
                lengths.resize(rows.rows.size());
                longest->Lengths(rows, lengths.data());
                std::copy(lengths.begin(), lengths.end(), row_lengths_.begin() + static_cast<std::ptrdiff_t>(first));
            });
            facts.lengths = row_lengths_;
        } else {
            // Every part has one size: as many rows as ever, whatever length was asked for.
            order.loader.batch_by = LoaderSettings::CountBy::Rows;
        }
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
            throw std::runtime_error("row " + std::to_string(index) + " is in no part of the Data Split: the run does not read it");
    }
    const std::vector<uint32_t> rows(indices.begin(), indices.end());
    return Read({rows});
}

std::optional<BatcherPhase> PinsBatcher::SourceSamplePart(size_t index) const {
    if (index >= parts_.size() || parts_[index] < 0 || parts_[index] > 2) return std::nullopt;
    return parts_[index] == 0 ? BatcherPhase::Train : parts_[index] == 1 ? BatcherPhase::Val : BatcherPhase::Test;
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

bool PinsBatcher::ItemNumbersAtRows(const std::string& part, const std::vector<int64_t>& rows,
                                    std::vector<int32_t>& items, std::string& error) const {
    const PartReader* reader = readers_.Find(part);
    if (!reader || !prepared_) {
        error = "the batch has no part '" + part + "'";
        return false;
    }
    auto found = items_.find(part);
    if (found == items_.end()) found = items_.emplace(part, NumberItems(*reader, parts_.size())).first;
    const std::vector<int32_t>& numbered = found->second;
    items.clear();
    items.reserve(rows.size());
    for (const int64_t row : rows) {
        if (row < 0 || static_cast<size_t>(row) >= numbered.size()) {
            error = "row " + std::to_string(row) + " is outside the table";
            return false;
        }
        items.push_back(numbered[static_cast<size_t>(row)]);
    }
    return true;
}

}  // namespace cyxwiz
