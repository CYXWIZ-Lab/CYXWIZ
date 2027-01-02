#include "part_reader.h"

#include "arrow_number.h"
#include "data_budget.h"
#include "feature_column_gather.h"
#include "label_policy.h"
#include "missing_values.h"
#include "paired_speech_text.h"
#include "path_text.h"
#include "role_transform.h"
#include "split_row_order.h"
#include "table_feature_order.h"
#include "table_part_reader.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <compare>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace cyxwiz {

namespace {

constexpr const char* kLoader = "DataLoader";
// A few widths for texts and lists.
constexpr size_t kStepMultiple = 16, kStepAbove = 64;

size_t BytesOf(DataType dtype) {
    switch (dtype) {
        case DataType::Float64:
        case DataType::Int64: return 8;
        case DataType::UInt8: return 1;
        case DataType::Float32:
        case DataType::Int32: return 4;
    }
    return 0;
}

// f with a T* of `dtype`'s element type at `values`.
template <typename Function>
void AsType(DataType dtype, std::byte* values, Function&& f) {
    switch (dtype) {
        case DataType::Float32: return f(reinterpret_cast<float*>(values));
        case DataType::Float64: return f(reinterpret_cast<double*>(values));
        case DataType::Int32: return f(reinterpret_cast<int32_t*>(values));
        case DataType::Int64: return f(reinterpret_cast<int64_t*>(values));
        case DataType::UInt8: return f(reinterpret_cast<uint8_t*>(values));
    }
}

// f with the values of a number array, of the types IsNumericBatchFeatureType
// takes, where they lie.
template <typename Function>
void WithNumbers(const arrow::Array& a, Function&& f) {
    switch (a.type_id()) {
        case arrow::Type::DOUBLE: return f(static_cast<const arrow::DoubleArray&>(a).raw_values());
        case arrow::Type::FLOAT: return f(static_cast<const arrow::FloatArray&>(a).raw_values());
        case arrow::Type::INT64: return f(static_cast<const arrow::Int64Array&>(a).raw_values());
        case arrow::Type::INT32: return f(static_cast<const arrow::Int32Array&>(a).raw_values());
        case arrow::Type::INT16: return f(static_cast<const arrow::Int16Array&>(a).raw_values());
        case arrow::Type::INT8: return f(static_cast<const arrow::Int8Array&>(a).raw_values());
        case arrow::Type::UINT64: return f(static_cast<const arrow::UInt64Array&>(a).raw_values());
        case arrow::Type::UINT32: return f(static_cast<const arrow::UInt32Array&>(a).raw_values());
        case arrow::Type::UINT16: return f(static_cast<const arrow::UInt16Array&>(a).raw_values());
        case arrow::Type::UINT8: return f(static_cast<const arrow::UInt8Array&>(a).raw_values());
        default: throw std::runtime_error("a list of " + a.type()->ToString() + " holds no numbers");
    }
}

template <typename From, typename To>
void CopyNumbers(const From* from, size_t count, To* to) {
    if constexpr (std::is_same_v<From, To>) {
        if (count > 0) std::memcpy(to, from, count * sizeof(To));
    } else {
        for (size_t i = 0; i < count; ++i) to[i] = static_cast<To>(from[i]);
    }
}

// Whether `value` is kept as it is by a whole number type (true for the others).
// From 2^53 on a double may stand for another whole number than its text.
template <typename Whole, typename Number>
bool FitsWhole(Number value) {
    if constexpr (std::is_integral_v<Number>) {
        return std::in_range<Whole>(value);
    } else {
        return std::trunc(value) == value && std::fabs(value) < 9007199254740992.0 && std::in_range<Whole>(static_cast<int64_t>(value));
    }
}
template <typename Number>
bool Fits(Number value, DataType dtype) {
    switch (dtype) {
        case DataType::Int32: return FitsWhole<int32_t>(value);
        case DataType::Int64: return FitsWhole<int64_t>(value);
        case DataType::UInt8: return FitsWhole<uint8_t>(value);
        default: return true;
    }
}

[[noreturn]] void RefuseNumber(const std::string& where, int64_t row, double value, DataType dtype) {
    throw std::runtime_error(where + "row " + std::to_string(row) + " holds " + fmt::format("{}", value) + ", which " + StoredTypeId(dtype) +
                             " cannot keep as it is. Set the pin's Stored as to float32.");
}

}  // namespace

std::shared_ptr<arrow::ChunkedArray> WithoutDictionary(const std::shared_ptr<arrow::ChunkedArray>& column) {
    if (column->type()->id() != arrow::Type::DICTIONARY) return column;
    arrow::ArrayVector chunks;
    for (const auto& chunk : column->chunks()) {
        const auto& names = static_cast<const arrow::DictionaryArray&>(*chunk);
        const arrow::Array& words = *names.dictionary();
        arrow::LargeStringBuilder texts;
        arrow::Status status = texts.Reserve(names.length());
        for (int64_t i = 0; i < names.length() && status.ok(); ++i) {
            const int64_t at = names.IsNull(i) ? -1 : names.GetValueIndex(i);
            if (at < 0 || words.IsNull(at)) status = texts.AppendNull();
            else if (words.type_id() == arrow::Type::STRING) status = texts.Append(static_cast<const arrow::StringArray&>(words).GetView(at));
            else if (words.type_id() == arrow::Type::LARGE_STRING) status = texts.Append(static_cast<const arrow::LargeStringArray&>(words).GetView(at));
            else return column;  // names that are no texts: refused by its reader
        }
        std::shared_ptr<arrow::Array> made;
        if (status.ok()) status = texts.Finish(&made);
        if (!status.ok()) throw std::runtime_error("the names of a column cannot be read: " + status.ToString());
        chunks.push_back(std::move(made));
    }
    return std::make_shared<arrow::ChunkedArray>(std::move(chunks), arrow::large_utf8());
}

bool ForEachNumberList(const arrow::ChunkedArray& column, const PartPreparation& preparation,
                       const std::function<void(size_t row, const std::vector<double>* numbers, std::string_view text)>& f) {
    std::vector<double> numbers;
    if (IsText(column))
        return ForEachText(column, preparation, [&](int64_t row, std::string_view cell) {
            if (preparation.Uses(static_cast<size_t>(row))) f(static_cast<size_t>(row), ParseNumberList(cell, numbers) ? &numbers : nullptr, cell);
        });
    int64_t row = 0;
    for (const auto& chunk : column.chunks()) {
        for (int64_t i = 0; i < chunk->length(); ++i, ++row) {
            if (row % kRowsBetweenStops == 0 && preparation.stopped && preparation.stopped()) return false;
            if (!preparation.Uses(static_cast<size_t>(row))) continue;
            numbers.clear();
            if (!chunk->IsNull(i)) {
                const auto values = static_cast<const arrow::BaseListType&>(*chunk->type()).value_type();
                if (!IsNumericBatchFeatureType(values)) throw std::runtime_error("a list of " + values->ToString() + " holds no numbers");
                const auto read = [&](const auto& lists) {
                    for (int64_t k = 0; k < lists.value_length(i); ++k) numbers.push_back(ArrowNumberAt(*lists.values(), lists.value_offset(i) + k));
                };
                if (chunk->type_id() == arrow::Type::LIST) read(static_cast<const arrow::ListArray&>(*chunk));
                else if (chunk->type_id() == arrow::Type::LARGE_LIST) read(static_cast<const arrow::LargeListArray&>(*chunk));
                else read(static_cast<const arrow::FixedSizeListArray&>(*chunk));
            }
            f(static_cast<size_t>(row), &numbers, {});
        }
    }
    return true;
}

namespace {

// `column` without the rows that are in no part of the split.
std::shared_ptr<arrow::ChunkedArray> RowsTheRunReads(const std::shared_ptr<arrow::ChunkedArray>& column, const PartPreparation& preparation) {
    const auto& parts = preparation.parts;
    if (std::all_of(parts.begin(), parts.end(), [](int8_t part) { return part >= 0 && part <= 2; })) return column;
    arrow::BooleanBuilder mask;
    std::shared_ptr<arrow::Array> read;
    auto status = mask.Reserve(static_cast<int64_t>(parts.size()));
    if (status.ok()) {
        for (size_t row = 0; row < parts.size(); ++row) mask.UnsafeAppend(preparation.Uses(row));
        status = mask.Finish(&read);
    }
    if (!status.ok()) throw std::runtime_error(status.ToString());
    auto rows = arrow::compute::Filter(arrow::Datum(column), arrow::Datum(read));
    if (!rows.ok()) throw std::runtime_error(rows.status().ToString());
    return rows->chunked_array();
}

// Where a row lies in a column of several chunks.
struct Chunks {
    std::shared_ptr<arrow::ChunkedArray> column;
    std::vector<int64_t> starts;

    explicit Chunks(std::shared_ptr<arrow::ChunkedArray> of) : column(std::move(of)) {
        int64_t start = 0;
        for (const auto& chunk : column->chunks()) {
            starts.push_back(start);
            start += chunk->length();
        }
    }
    const arrow::Array& At(int64_t row, int64_t& inside) const {
        const size_t c = starts.size() == 1 ? 0 : static_cast<size_t>(std::upper_bound(starts.begin(), starts.end(), row) - starts.begin()) - 1;
        inside = row - starts[c];
        return *column->chunk(static_cast<int>(c));
    }
};

// Rows of different length one after another: row i is [starts[i], starts[i + 1]).
template <typename Value>
struct RowsOfSteps {
    std::vector<int64_t> starts{0};
    std::vector<Value> values;

    // What was added to `values` since the last row is the next row, cut to
    // `most` steps (0: whole).
    void EndRow(int64_t most) {
        if (most > 0 && static_cast<int64_t>(values.size()) - starts.back() > most) values.resize(static_cast<size_t>(starts.back() + most));
        starts.push_back(static_cast<int64_t>(values.size()));
    }
    int32_t Length(size_t row) const { return static_cast<int32_t>(starts[row + 1] - starts[row]); }
    const Value* Row(size_t row) const { return values.data() + starts[row]; }
};

class NumbersReader final : public TableReader {
public:
    explicit NumbersReader(const PartSource& source) : TableReader(source), parsed_(columns_.size()) {
        for (size_t c = 0; c < columns_.size(); ++c)
            if (!IsText(*columns_[c]) && !IsNumericBatchFeatureType(columns_[c]->type()) && columns_[c]->type()->id() != arrow::Type::BOOL)
                RefuseStored(c, "Numbers reads numbers, true or false, and numbers written as text");
        format_.row = {columns_.size()};
    }

    bool Prepare(const PartPreparation& preparation) override {
        KeepColumns(preparation);
        for (size_t c = 0; c < columns_.size(); ++c) {
            if (!IsText(*columns_[c])) continue;
            std::vector<float>& values = parsed_[c];
            values.assign(rows_, 0.0f);
            const bool whole = ForEachText(*columns_[c], preparation, [&](int64_t row, std::string_view cell) {
                double value = 0.0;
                if (ParseNumberCell(cell, value)) values[static_cast<size_t>(row)] = static_cast<float>(value);
                else if (preparation.Uses(static_cast<size_t>(row)))
                    throw std::runtime_error(Where(names_[c]) + "row " + std::to_string(row) + " holds '" + std::string(cell.substr(0, 60)) +
                                             "', which is not a number. Replace or remove such rows with a step, or read the column as Text or Category.");
            });
            if (!whole) return false;
        }
        return preparation.format_only || KeepRows(preparation);
    }

    void Write(const BatchRows& batch, std::span<const int32_t>, size_t, std::byte* out, PartScratch& scratch) const override {
        auto* values = reinterpret_cast<float*>(out);
        const size_t width = columns_.size();
        if (!kept_.empty()) {
            for (const uint32_t row : batch.rows) values = std::copy_n(kept_.data() + row * width, width, values);
            return;
        }
        scratch.rows.assign(batch.rows.begin(), batch.rows.end());
        Gather(scratch.rows, values);
    }

private:
    // A pin of every number column reads what the table has, and the model knows
    // them by their place: it keeps the names it learned, and reads no others.
    void KeepColumns(const PartPreparation& preparation) const {
        if (pin_.from != DataPin::From::Together || !preparation.fitted) return;
        if (const FittedStep* given = FindFittedStep(*preparation.fitted, kNumberColumns, pin_.name)) {
            if (const auto learned = given->text.find("columns"); learned != given->text.end())
                CheckTableFeatureOrder(learned->second, names_, "Pin '" + pin_.name + "'");
            return;
        }
        if (!preparation.may_fit || !AllUtf8(names_)) return;
        FittedStep fitted;
        fitted.kind = kNumberColumns;
        fitted.node = pin_.name;
        fitted.text["columns"] = names_;
        preparation.fitted->push_back(std::move(fitted));
    }

    void Gather(const std::vector<int64_t>& rows, float* values) const {
        const size_t width = columns_.size();
        for (size_t c = 0; c < width; ++c) {
            if (parsed_[c].empty()) {
                GatherNumberColumn(*columns_[c], rows.data(), rows.size(), static_cast<int64_t>(rows_), values + c, width);
            } else {
                for (size_t i = 0; i < rows.size(); ++i) values[i * width + c] = parsed_[c][static_cast<size_t>(rows[i])];
            }
        }
    }

    // The columns row after row, so a row of a batch is one copy and not a jump
    // into each column. As the table batchers do, up to a quarter of the data
    // budget; a larger table is gathered for each batch.
    bool KeepRows(const PartPreparation& preparation) {
        constexpr size_t kAtOnce = 256;  // a block of wide rows stays in the processor's cache
        static_assert(kRowsBetweenStops % kAtOnce == 0);
        kept_ = {};
        const size_t width = columns_.size();
        if (width < 2 || rows_ > DataBudgetBytes() / 4 / sizeof(float) / width) return true;
        std::vector<float> kept(rows_ * width);
        std::vector<int64_t> rows;
        for (size_t from = 0; from < rows_; from += kAtOnce) {
            if (from % kRowsBetweenStops == 0 && preparation.stopped && preparation.stopped()) return false;
            rows.resize(std::min(kAtOnce, rows_ - from));
            std::iota(rows.begin(), rows.end(), static_cast<int64_t>(from));
            Gather(rows, kept.data() + from * width);
        }
        kept_ = std::move(kept);
        parsed_.assign(width, {});
        return true;
    }

    std::vector<std::vector<float>> parsed_;  // of the columns stored as text; empty for the others
    std::vector<float> kept_;                 // [rows, columns]; empty: gathered from the columns
};

class CategoryReader final : public TableReader {
public:
    explicit CategoryReader(const PartSource& source, std::vector<size_t> row = {}) : TableReader(source), classes_(source.classes) {
        format_.row = std::move(row);
        if (!IsText(Column()) && !IsNumericBatchFeatureType(Column().type()) && Column().type()->id() != arrow::Type::BOOL)
            RefuseStored(0, "Category reads whole numbers and texts");
    }

    bool Prepare(const PartPreparation& preparation) override {
        // The label's numbers that are its classes are read where they lie.
        policy_ = classes_;
        format_.ids = policy_ ? policy_->num_classes : 0;
        if (policy_ && policy_->classes.empty() && !IsText(Column())) return true;
        if (!policy_) {
            RefuseNumbersNotToldApart(preparation);
            policy_ = Values(preparation);
            format_.ids = policy_->classes.size();
            const bool text = IsText(Column());
            if (text ? !policy_->number_classes.empty() : !policy_->text_classes.empty())
                throw std::runtime_error(Here() + "the model learned its values as " + (text ? "numbers" : "texts") + ", and the column holds " +
                                         (text ? "texts" : "numbers") + " here. Store it as it was with a step, or train again.");
        }
        return Number(preparation);
    }

    void Write(const BatchRows& batch, std::span<const int32_t>, size_t, std::byte* out, PartScratch& scratch) const override {
        const size_t n = batch.rows.size();
        if (ids_.empty()) {
            scratch.rows.assign(batch.rows.begin(), batch.rows.end());
            scratch.ids.resize(n);
            ClassesOfRows(*policy_, Column(), scratch.rows.data(), n, scratch.ids.data());
            AsType(format_.dtype, out, [&](auto* values) { CopyNumbers(scratch.ids.data(), n, values); });
            return;
        }
        AsType(format_.dtype, out, [&](auto* values) {
            for (size_t i = 0; i < n; ++i) values[i] = static_cast<std::remove_reference_t<decltype(*values)>>(ids_[batch.rows[i]]);
        });
    }

private:
    // Categories are told apart as doubles, and from 2^53 on two whole numbers
    // can be one double.
    void RefuseNumbersNotToldApart(const PartPreparation& preparation) const {
        const auto stored = Column().type()->id();
        if (stored != arrow::Type::INT64 && stored != arrow::Type::UINT64) return;
        int64_t start = 0;
        for (const auto& chunk : Column().chunks()) {
            WithNumbers(*chunk, [&](const auto* numbers) {
                for (int64_t i = 0; i < chunk->length(); ++i) {
                    if (Fits(static_cast<double>(numbers[i]), DataType::Int64) || !preparation.Uses(static_cast<size_t>(start + i))) continue;
                    throw std::runtime_error(Here() + "row " + std::to_string(start + i) + " holds " + std::to_string(numbers[i]) +
                                             ", and numbers this large are not told apart. Make text of the column with a step: each is a category of its own then.");
                }
            });
            start += chunk->length();
        }
    }

    // The Train rows' values by class number, from the fitted step or fitted now.
    std::shared_ptr<const LabelPolicy> Values(const PartPreparation& preparation) const {
        auto policy = std::make_shared<LabelPolicy>();
        policy->mode = LabelMode::ClassIndex;
        policy->column = names_.front();
        const FittedStep* given = preparation.fitted ? FindFittedStep(*preparation.fitted, kCategoryValues, pin_.name) : nullptr;
        if (!given && !preparation.may_fit)
            throw std::runtime_error("Pin '" + pin_.name + "': the trained model does not say which values its categories have. Train it again.");
        FittedStep fitted;
        if (!given) {
            LabelPass pass(LabelMode::ClassIndex, names_.front(), 0);
            pass.Add(Column(), preparation.parts.empty() ? nullptr : preparation.parts.data());
            const LabelClassSummary summary = pass.Summary();
            if (summary.fraction)
                throw std::runtime_error(Here() + "it holds " + fmt::format("{}", summary.first_fraction) +
                                         ", and a category is a whole number or a text. Read the column as Numbers, or round it with a step.");
            RefuseNotUtf8(summary.class_names);
            fitted.kind = kCategoryValues;
            fitted.node = pin_.name;
            for (size_t row = 0; row < rows_; ++row) fitted.fitted_on += preparation.PartOf(row) == 0;
            if (IsText(Column())) {
                fitted.text["values"] = summary.class_names;
            } else {
                std::vector<double>& numbers = fitted.state["values"];
                for (const std::string& name : summary.class_names) ParseNumberCell(name, numbers.emplace_back());
            }
            given = &fitted;
        }
        policy->classes = CategoryNames(*given);
        if (given->text.contains("values")) {
            for (size_t i = 0; i < policy->classes.size(); ++i) policy->text_classes.emplace(policy->classes[i], static_cast<int32_t>(i));
        } else if (const auto numbers = given->state.find("values"); numbers != given->state.end()) {
            for (const double value : numbers->second) policy->number_classes.emplace(value, static_cast<int32_t>(policy->number_classes.size()));
        }
        if (given == &fitted && preparation.fitted) preparation.fitted->push_back(std::move(fitted));
        return policy;
    }

    // Every used row's class number.
    bool Number(const PartPreparation& preparation) {
        ids_.assign(rows_, -1);
        size_t unknown = 0;
        int64_t unknown_row = 0;
        std::string first;
        const auto missed = [&](int64_t row, const std::string& value) {
            if (!preparation.Uses(static_cast<size_t>(row))) return;
            if (unknown++ == 0) unknown_row = row, first = value;
        };
        if (IsText(Column())) {
            std::string key;  // reused, so a long value is not allocated for every row
            const bool whole = ForEachText(Column(), preparation, [&](int64_t row, std::string_view cell) {
                key.assign(cell);
                const auto found = policy_->text_classes.find(key);
                if (found != policy_->text_classes.end()) ids_[static_cast<size_t>(row)] = found->second;
                else missed(row, key);
            });
            if (!whole) return false;
        } else {
            int64_t row = 0;
            for (const auto& chunk : Column().chunks()) {
                for (int64_t i = 0; i < chunk->length(); ++i, ++row) {
                    if (row % kRowsBetweenStops == 0 && preparation.stopped && preparation.stopped()) return false;
                    const double value = ArrowNumberAt(*chunk, i);
                    const auto found = policy_->number_classes.find(value);
                    if (found != policy_->number_classes.end()) ids_[static_cast<size_t>(row)] = found->second;
                    else missed(row, fmt::format("{}", value));
                }
            }
        }
        if (unknown > 0) {
            const int part = preparation.PartOf(static_cast<size_t>(unknown_row));
            throw std::runtime_error(Here() + std::to_string(unknown) + (unknown == 1 ? " row holds a value" : " rows hold values") +
                                     " the Train rows do not have, first '" + first.substr(0, 60) + "' in " +
                                     (part == 0 ? "Train" : part == 1 ? "Validation" : "Test") + " row " + std::to_string(unknown_row) +
                                     ". Give Train rows of each value, or leave these rows out with a Row Filter.");
        }
        return true;
    }

    const std::shared_ptr<const LabelPolicy> classes_;  // the run's, for its label
    std::shared_ptr<const LabelPolicy> policy_;         // those, else the values numbered here
    std::vector<int32_t> ids_;  // one a row; empty: the column's own numbers are the classes
};

class TextReader final : public TableReader {
public:
    explicit TextReader(const PartSource& source) : TableReader(source), encode_(source.encode), lowercase_(source.lowercase) {
        if (!IsText(Column())) RefuseStored(0, "Text reads texts");
        format_.steps = true;
        format_.multiple = kStepMultiple;
        format_.above = kStepAbove;
        format_.filler = static_cast<double>(encode_ ? source.pad_id : kSpeechTextPadId);
    }

    bool Prepare(const PartPreparation& preparation) override {
        ids_ = {};
        ids_.starts.reserve(rows_ + 1);
        format_.longest = 1;
        TextEncoder encode = encode_;
        SpeechUnknownCharacters unknown[3];  // of Train, Validation and Test
        TextEncoder of_part[3];
        if (!encode) {
            const std::optional<CharacterVocabulary> vocabulary = Characters(preparation);
            if (!vocabulary) return false;
            for (size_t part = 0; part < 3; ++part) of_part[part] = CharacterEncoder(*vocabulary, &unknown[part]);
            format_.ids = vocabulary->tokens.size();
        }
        const bool whole = ForEachText(Column(), preparation, [&](int64_t row, std::string_view cell) {
            const int part = preparation.PartOf(static_cast<size_t>(row));
            if (!cell.empty() && preparation.Uses(static_cast<size_t>(row))) (encode ? encode : of_part[part])(cell, ids_.values);
            ids_.EndRow(pin_.cut_after);
            format_.longest = std::max(format_.longest, static_cast<size_t>(ids_.Length(static_cast<size_t>(row))));
        });
        ids_.values.shrink_to_fit();
        constexpr const char* kParts[] = {"Train", "Validation", "Test"};
        for (size_t part = 0; part < 3; ++part)
            if (const std::string said = SpeechUnknownCharactersText(kParts[part], unknown[part]); !said.empty()) spdlog::warn("{}{}", Here(), said);
        return whole;
    }

    void Lengths(const BatchRows& batch, int32_t* lengths) const override {
        for (size_t i = 0; i < batch.rows.size(); ++i) lengths[i] = ids_.Length(batch.rows[i]);
    }

    void Write(const BatchRows& batch, std::span<const int32_t> lengths, size_t steps, std::byte* out, PartScratch&) const override {
        AsType(format_.dtype, out, [&](auto* values) {
            for (size_t i = 0; i < batch.rows.size(); ++i)
                CopyNumbers(ids_.Row(batch.rows[i]), static_cast<size_t>(lengths[i]), values + i * steps);
        });
    }

private:
    // The Train rows' characters, from the fitted step or fitted now; nothing
    // when the run was stopped.
    std::optional<CharacterVocabulary> Characters(const PartPreparation& preparation) const {
        if (const FittedStep* given = preparation.fitted ? FindFittedStep(*preparation.fitted, kTextCharacters, pin_.name) : nullptr) {
            CharacterVocabulary vocabulary = CharacterVocabularyOf(*given);
            if (const std::string change = SpeechLowercaseChange(vocabulary, lowercase_); !change.empty()) throw std::runtime_error(change);
            return vocabulary;
        }
        if (!preparation.may_fit) throw std::runtime_error("Pin '" + pin_.name + "': the trained model does not say which characters its texts have. Train it again.");
        CharacterCounts characters;
        const bool whole = ForEachText(Column(), preparation, [&](int64_t row, std::string_view cell) {
            if (preparation.PartOf(static_cast<size_t>(row)) == 0) characters.Add(cell);
        });
        if (!whole) return std::nullopt;
        if (characters.Texts() == 0) throw std::runtime_error("Pin '" + pin_.name + "': its characters are learned from the Train rows, and the Train part has none.");
        FittedStep step = characters.Fit(lowercase_, pin_.name);
        CharacterVocabulary vocabulary = CharacterVocabularyOf(step);
        RefuseNotUtf8(vocabulary.tokens);
        if (preparation.fitted) preparation.fitted->push_back(std::move(step));
        return vocabulary;
    }

    const TextEncoder encode_;
    const bool lowercase_;
    RowsOfSteps<int32_t> ids_;
};

class NumberListReader final : public TableReader {
public:
    explicit NumberListReader(const PartSource& source) : TableReader(source), lists_(columns_.front()) {
        if (!IsText(Column())) {
            const auto id = Column().type()->id();
            const bool list = id == arrow::Type::LIST || id == arrow::Type::LARGE_LIST || id == arrow::Type::FIXED_SIZE_LIST;
            if (!list || !IsNumericBatchFeatureType(static_cast<const arrow::BaseListType&>(*Column().type()).value_type()))
                RefuseStored(0, "Number list reads lists of numbers, and numbers written one after another as text");
        }
        format_.steps = true;
        format_.multiple = kStepMultiple;
        format_.above = kStepAbove;
    }

    // An empty or NaN number inside a list is missing too.
    void CountMissing(const PartPreparation& preparation, std::vector<MissingColumn>& missing) const override {
        TableReader::CountMissing(preparation, missing);
        if (IsText(Column())) return;
        const auto read = RowsTheRunReads(columns_.front(), preparation);  // may be made here: held while it is gone over
        for (const auto& chunk : read->chunks()) {
            for (int64_t i = 0; i < chunk->length(); ++i) {
                if (chunk->IsNull(i)) continue;
                const List list = ListAt(*chunk, i);
                const auto id = list.values->type_id();
                if (list.values->null_count() == 0 && id != arrow::Type::FLOAT && id != arrow::Type::DOUBLE) continue;
                for (int64_t k = 0; k < list.length; ++k) {
                    if (!std::isnan(ArrowNumberAt(*list.values, list.from + k))) continue;
                    ++missing.back().rows;
                    break;
                }
            }
        }
    }

    bool Prepare(const PartPreparation& preparation) override {
        format_.longest = 1;
        format_.shortest = std::numeric_limits<size_t>::max();
        if (IsText(Column())) return Parse(preparation);
        int64_t row = 0;
        for (const auto& chunk : Column().chunks()) {
            for (int64_t i = 0; i < chunk->length(); ++i, ++row) {
                if (row % kRowsBetweenStops == 0 && preparation.stopped && preparation.stopped()) return false;
                if (chunk->IsNull(i) || !preparation.Uses(static_cast<size_t>(row))) continue;
                const List list = ListAt(*chunk, i);
                CountSteps(static_cast<size_t>(list.length));
                if (format_.dtype == DataType::Float32) continue;
                WithNumbers(*list.values, [&](const auto* numbers) {
                    for (int64_t k = list.from; k < list.from + list.length; ++k)
                        if (!Fits(numbers[k], format_.dtype)) RefuseNumber(Here(), row, static_cast<double>(numbers[k]), format_.dtype);
                });
            }
        }
        return true;
    }

    void Lengths(const BatchRows& batch, int32_t* lengths) const override {
        for (size_t i = 0; i < batch.rows.size(); ++i) {
            if (IsText(Column())) {
                lengths[i] = parsed_.Length(batch.rows[i]);
                continue;
            }
            int64_t inside = 0;
            const arrow::Array& chunk = lists_.At(batch.rows[i], inside);
            lengths[i] = chunk.IsNull(inside) ? 0 : static_cast<int32_t>(ListAt(chunk, inside).length);
        }
    }

    void Write(const BatchRows& batch, std::span<const int32_t> lengths, size_t steps, std::byte* out, PartScratch&) const override {
        AsType(format_.dtype, out, [&](auto* values) {
            for (size_t i = 0; i < batch.rows.size(); ++i) {
                const size_t length = static_cast<size_t>(lengths[i]);
                if (length == 0) continue;
                if (IsText(Column())) {
                    CopyNumbers(parsed_.Row(batch.rows[i]), length, values + i * steps);
                    continue;
                }
                int64_t inside = 0;
                const arrow::Array& chunk = lists_.At(batch.rows[i], inside);
                const List list = ListAt(chunk, inside);
                WithNumbers(*list.values, [&](const auto* numbers) { CopyNumbers(numbers + list.from, length, values + i * steps); });
            }
        });
    }

private:
    struct List {
        const arrow::Array* values;
        int64_t from, length;  // after Cut after
    };
    List ListAt(const arrow::Array& chunk, int64_t i) const {
        List list{};
        const auto take = [&](const auto& lists) { list = {lists.values().get(), lists.value_offset(i), lists.value_length(i)}; };
        if (chunk.type_id() == arrow::Type::LIST) take(static_cast<const arrow::ListArray&>(chunk));
        else if (chunk.type_id() == arrow::Type::LARGE_LIST) take(static_cast<const arrow::LargeListArray&>(chunk));
        else take(static_cast<const arrow::FixedSizeListArray&>(chunk));
        if (pin_.cut_after > 0) list.length = std::min(list.length, pin_.cut_after);
        return list;
    }

    void CountSteps(size_t steps) {
        format_.longest = std::max(format_.longest, steps);
        format_.shortest = std::min(format_.shortest, steps);
    }

    bool Parse(const PartPreparation& preparation) {
        parsed_ = {};
        parsed_.starts.reserve(rows_ + 1);
        std::vector<double> numbers;
        const bool whole = ForEachText(Column(), preparation, [&](int64_t row, std::string_view cell) {
            if (preparation.Uses(static_cast<size_t>(row))) {
                if (!ParseNumberList(cell, numbers))
                    throw std::runtime_error(Here() + "row " + std::to_string(row) + " holds '" + std::string(cell.substr(0, 60)) +
                                             "', which is not a list of numbers (5 6 4, or [5, 6, 4]).");
                for (const double number : numbers)
                    if (!Fits(number, format_.dtype)) RefuseNumber(Here(), row, number, format_.dtype);
                parsed_.values.insert(parsed_.values.end(), numbers.begin(), numbers.end());
            }
            parsed_.EndRow(pin_.cut_after);
            if (preparation.Uses(static_cast<size_t>(row))) CountSteps(static_cast<size_t>(parsed_.Length(static_cast<size_t>(row))));
        });
        parsed_.values.shrink_to_fit();
        return whole;
    }

    Chunks lists_;
    RowsOfSteps<double> parsed_;  // of a column stored as text; double, so an id keeps its last digit
};

void FillShorterRows(const PartFormat& format, const ShorterRows* how, std::span<const int32_t> lengths, size_t steps, std::byte* out) {
    const size_t step_bytes = format.RowBytes();
    for (size_t i = 0; i < lengths.size(); ++i) {
        const size_t length = static_cast<size_t>(lengths[i]);
        if (length >= steps) continue;
        std::byte* rest = out + (i * steps + length) * step_bytes;
        const size_t bytes = (steps - length) * step_bytes;
        if (how && how->repeat_last && length > 0) {
            for (size_t at = 0; at < bytes; at += step_bytes) std::memcpy(rest + at, rest - step_bytes, step_bytes);
        } else if (format.filler == 0.0) {
            std::memset(rest, 0, bytes);
        } else {
            AsType(format.dtype, rest, [&](auto* values) {
                using Value = std::remove_reference_t<decltype(*values)>;
                std::fill_n(values, bytes / sizeof(Value), static_cast<Value>(format.filler));
            });
        }
    }
}

}  // namespace

size_t PartFormat::RowBytes() const {
    size_t bytes = BytesOf(dtype);
    for (const size_t axis : row) bytes *= axis;
    return bytes;
}

PartReader::PartReader(const PartSource& source) : pin_(source.pin) {
    if (const std::string problem = PinsProblem({pin_}); !problem.empty()) throw std::runtime_error(problem);
    const auto type = TypesOfData::Instance().Find(pin_.type);
    if (!type) throw std::runtime_error("Pin '" + pin_.name + "': its type of data was removed.");
    format_.dtype = pin_.stored_as.value_or(type->stored_as.front());
    if (const ShorterRows* shorter = type->FindShorterRows(pin_.shorter_rows)) shorter_ = *shorter;
}

std::string PartReader::Where(const std::string& column) const { return "Pin '" + pin_.name + "', column '" + column + "': "; }

std::optional<int> WholeNumberReading(const std::map<std::string, std::string>& reading, const char* setting) {
    const auto found = reading.find(setting);
    if (found == reading.end() || found->second.empty()) return std::nullopt;
    const std::string& text = found->second;
    int value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc() || end != text.data() + text.size() || value < 1)
        throw std::runtime_error(std::string("the setting ") + setting + " of how it is read is '" + text + "': set a whole number of 1 or more on the Data Input");
    return value;
}

std::vector<std::string_view> DifferentNames(const arrow::ChunkedArray& column, const PartPreparation& preparation, std::vector<uint32_t>& of_row) {
    std::unordered_map<std::string_view, uint32_t> numbers;
    std::vector<std::string_view> names;
    of_row.assign(static_cast<size_t>(column.length()), kNoName);
    ForEachText(column, preparation, [&](int64_t row, std::string_view cell) {
        if (!preparation.Uses(static_cast<size_t>(row))) return;
        const std::string_view name = TrimmedCell(cell);
        if (name.empty()) return;
        const auto [at, added] = numbers.try_emplace(name, static_cast<uint32_t>(names.size()));
        if (added) names.push_back(at->first);
        of_row[static_cast<size_t>(row)] = at->second;
    });
    return names;
}

std::vector<std::string> DifferentFiles(std::vector<std::string> paths, std::vector<uint32_t>& of) {
    // In the order of their letters, large and small alike.
    struct Named {
        std::string letters, file;
        uint32_t place = 0;
        auto operator<=>(const Named&) const = default;
    };
    // "A.png" and "a.png" are one file where the disk says so, which only such names ask.
    const auto same = [](const Named& a, const Named& b) {
        std::error_code unknown;
        return a.file == b.file || (a.letters == b.letters && std::filesystem::equivalent(PathFromText(a.file), PathFromText(b.file), unknown));
    };
    std::vector<Named> named(paths.size());
    for (size_t i = 0; i < named.size(); ++i) {
        named[i].letters = paths[i];
        for (char& c : named[i].letters) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
        named[i].file = std::move(paths[i]);
        named[i].place = static_cast<uint32_t>(i);
    }
    std::sort(named.begin(), named.end());
    std::vector<std::string> files;
    of.resize(named.size());
    const Named* last = nullptr;
    for (Named& one : named) {
        if (!last || !same(*last, one)) files.push_back(one.file), last = &one;
        of[one.place] = static_cast<uint32_t>(files.size() - 1);
    }
    return files;
}

TableReader::TableReader(const PartSource& source) : PartReader(source), label_(source.pin.from == DataPin::From::Label) {
    if (!source.table || source.columns.empty()) throw std::runtime_error("Pin '" + pin_.name + "' reads no column. Choose its column, or remove its wires.");
    rows_ = static_cast<size_t>(source.table->num_rows());
    for (const int at : source.columns) {
        if (at < 0 || at >= source.table->num_columns()) throw std::out_of_range("Pin '" + pin_.name + "': the data has no column " + std::to_string(at));
        names_.push_back(source.table->schema()->field(at)->name());
        columns_.push_back(WithoutDictionary(source.table->column(at)));
    }
}

void TableReader::CountMissing(const PartPreparation& preparation, std::vector<MissingColumn>& missing) const {
    for (size_t i = 0; i < columns_.size(); ++i)
        missing.push_back(CountMissingColumn(names_[i], *RowsTheRunReads(columns_[i], preparation), label_));
}

void TableReader::RefuseNotUtf8(const std::vector<std::string>& learned) const {
    if (!AllUtf8(learned))
        throw std::runtime_error(Here() + "it holds a text that is not UTF-8, which cannot be saved with the model. Save the file as UTF-8.");
}

void TableReader::RefuseStored(size_t column, const std::string& takes) const {
    throw std::runtime_error(Where(names_[column]) + "it is stored as " + columns_[column]->type()->ToString() + ", and " + takes +
                             ". Convert the column with a step, or choose another type.");
}

std::unique_ptr<PartReader> MakePartReader(const PartSource& source) {
    if (const std::string problem = PinsProblem({source.pin}); !problem.empty()) throw std::runtime_error(problem);
    const auto type = TypesOfData::Instance().Find(source.pin.type);
    auto reader = type && type->make_reader ? type->make_reader(source) : nullptr;
    if (!reader) throw std::runtime_error("Pin '" + source.pin.name + "' is " + (type ? type->word : source.pin.type) + ", which this program has no reader for: no batch can be made of it.");
    return reader;
}

BatchField ReadPart(const PartReader& reader, const BatchRows& batch, PartMemory& memory) {
    BatchField field;
    field.name = reader.Pin().name;
    const size_t n = batch.rows.size();
    if (n == 0) return field;
    const PartFormat& format = reader.Format();
    std::vector<size_t> shape{n};
    std::span<const int32_t> lengths;
    size_t steps = 0;
    if (format.steps) {
        memory.lengths.resize(n);
        reader.Lengths(batch, memory.lengths.data());
        lengths = memory.lengths;
        const auto [shortest, longest] = std::minmax_element(lengths.begin(), lengths.end());
        if (*shortest < 0 || static_cast<size_t>(*longest) > format.longest)
            throw std::logic_error("Pin '" + field.name + "': a row has " + std::to_string(*shortest < 0 ? *shortest : *longest) + " steps, and its reader gives 0 to " +
                                   std::to_string(format.longest));
        const bool of_set = reader.Shorter() && reader.Shorter()->longest_of_set;
        steps = std::max<size_t>(1, of_set ? format.longest : PaddedBatchSteps(static_cast<size_t>(*longest), format.longest, format.multiple, format.above));
        shape.push_back(steps);
        field.lengths = HostBatchTensor(kLoader, (field.name + " lengths").c_str(), {n}, lengths.data(), DataType::Int32);
    }
    shape.insert(shape.end(), format.row.begin(), format.row.end());
    if (const std::span<const uint32_t> items = reader.Items(); !items.empty()) {
        std::vector<int32_t> of_batch(n);
        for (size_t i = 0; i < n; ++i) of_batch[i] = static_cast<int32_t>(items[batch.rows[i]]);
        field.items = HostBatchTensor(kLoader, (field.name + " items").c_str(), {n}, of_batch.data(), DataType::Int32);
    }
    if (reader.WriteOnDevice(batch, lengths, steps, field.values)) {
        if (memory.normalize.active) throw std::runtime_error("Pin '" + field.name + "': its rows are made on the device, and its reader does not scale them: remove the Normalize.");
        return field;
    }

    memory.values.resize(n * std::max<size_t>(steps, 1) * format.RowBytes());
    reader.Write(batch, lengths, steps, memory.values.data(), memory.scratch);
    if (memory.normalize.active)
        memory.normalize.Apply(reinterpret_cast<float*>(memory.values.data()), memory.values.size() / sizeof(float), format.row.empty() ? 1 : format.row.back());
    if (!format.steps) {
        field.values = HostBatchTensor(kLoader, field.name.c_str(), shape, memory.values.data(), format.dtype);
        return field;
    }
    FillShorterRows(format, reader.Shorter(), lengths, steps, memory.values.data());
    RecordVariableBatchUpload(kLoader, field.name.c_str(), BatchUploadReason::Batch, memory.values.size() / BytesOf(format.dtype), format.dtype);
    field.values = Tensor(shape, memory.values.data(), format.dtype);
    return field;
}

namespace {
std::atomic<uint64_t> files_read{0};
}
uint64_t FilesReadSoFar() { return files_read; }
void CountFilesRead() { ++files_read; }

std::vector<std::string> CategoryNames(const FittedStep& step) {
    if (const auto texts = step.text.find("values"); texts != step.text.end()) return texts->second;
    std::vector<std::string> names;
    if (const auto numbers = step.state.find("values"); numbers != step.state.end())
        for (const double value : numbers->second) names.push_back(fmt::format("{}", value));
    return names;
}

PartReaders::PartReaders(std::vector<std::unique_ptr<PartReader>> readers, size_t rows, std::vector<std::unique_ptr<PartReader>> asked)
    : readers_(std::move(readers)), asked_(std::move(asked)), memory_(readers_.size()), rows_(rows) {
    if (rows > std::numeric_limits<uint32_t>::max())
        throw std::runtime_error("The data has more than 4,294,967,295 rows, the most the Data Loader reads.");
}

bool PartReaders::Prepare(PartPreparation preparation) {
    if (!preparation.parts.empty() && preparation.parts.size() != rows_)
        throw std::logic_error("the split names " + std::to_string(preparation.parts.size()) + " rows, and the set has " + std::to_string(rows_));
    std::vector<MissingColumn> missing, all;
    ForEach([&](const PartReader& reader) { reader.CountMissing(preparation, all); });
    for (MissingColumn& column : all)  // a column two pins read is named once
        if (column.rows > 0 && std::none_of(missing.begin(), missing.end(), [&](const MissingColumn& m) { return m.name == column.name; })) missing.push_back(std::move(column));
    ThrowIfMissingValues(kLoader, missing, static_cast<int64_t>(rows_));

    std::map<std::string, const PartReader*> prepared;
    preparation.prepared = &prepared;
    unread_.clear();
    std::vector<PartReader*> left;
    for (const auto* of : {&readers_, &asked_})
        for (const auto& reader : *of) left.push_back(reader.get());
    const std::vector<PartReader*> in_order = left;
    std::stable_partition(left.begin(), left.end(), [](const PartReader* reader) { return reader->CanLoseRows(); });
    std::vector<FittedStep>* const fitted = preparation.fitted;
    const size_t given = fitted ? fitted->size() : 0;
    std::vector<size_t> learned_by;  // the place in the list of pins of who added each step after those
    std::vector<int8_t> staying;  // the rows' parts, once a row was lost
    while (!left.empty()) {
        const auto next = std::find_if(left.begin(), left.end(), [&](const PartReader* reader) {
            const std::vector<std::string> reads = reader->Reads();
            return std::all_of(reads.begin(), reads.end(), [&](const std::string& pin) { return prepared.count(pin) > 0; });
        });
        if (next == left.end()) {
            const std::vector<std::string> reads = left.front()->Reads();
            const auto lacking = std::find_if(reads.begin(), reads.end(), [&](const std::string& pin) { return prepared.count(pin) == 0; });
            throw std::runtime_error("Pin '" + left.front()->Pin().name + "' is made from pin '" + *lacking + "', which the model does not read. Wire '" + *lacking +
                                     "' too, or remove the wires of '" + left.front()->Pin().name + "'.");
        }
        PartReader& reader = **next;
        left.erase(next);
        if (!reader.Prepare(preparation)) return false;
        if (fitted) learned_by.resize(fitted->size() - given, static_cast<size_t>(std::find(in_order.begin(), in_order.end(), &reader) - in_order.begin()));
        const bool known = reader.Known();
        if (!known) unread_.push_back(reader.Pin().name);
        prepared.emplace(reader.Pin().name, known ? &reader : nullptr);
        std::string why;  // who takes the rows out of the run says it
        const std::vector<uint32_t> lost = reader.RowsNotRead(why);
        if (lost.empty()) continue;
        if (staying.empty()) {
            staying.assign(preparation.parts.begin(), preparation.parts.end());
            staying.resize(rows_, 0);
        }
        std::array<bool, 3> had{}, has{};
        const auto parts_in = [](std::array<bool, 3>& found, const std::vector<int8_t>& parts) {
            for (const int8_t part : parts)
                if (part >= 0 && part <= 2) found[static_cast<size_t>(part)] = true;
        };
        parts_in(had, staying);
        for (const uint32_t row : lost) staying[row] = -1;
        parts_in(has, staying);
        // Said before the others learn from rows that are none.
        for (const BatcherPhase phase : {BatcherPhase::Train, BatcherPhase::Val, BatcherPhase::Test})
            if (had[static_cast<size_t>(phase)] && !has[static_cast<size_t>(phase)])
                throw std::runtime_error(std::string("No row of the ") + BatcherPhaseName(phase) + " part can be read. " + why);
        preparation.parts = staying;
    }
    // A model's record lists what its pins learned in their order.
    std::vector<size_t> places(learned_by.size());
    std::iota(places.begin(), places.end(), size_t{0});
    std::stable_sort(places.begin(), places.end(), [&](size_t a, size_t b) { return learned_by[a] < learned_by[b]; });
    std::vector<FittedStep> steps;
    for (const size_t at : places) steps.push_back(std::move((*fitted)[given + at]));
    for (size_t i = 0; i < steps.size(); ++i) (*fitted)[given + i] = std::move(steps[i]);
    return true;
}

void PartReaders::SetNormalize(const std::string& pin, const RoleTransform& transform, const std::vector<std::string>& columns) {
    for (size_t i = 0; i < readers_.size(); ++i) {
        if (readers_[i]->Pin().name != pin) continue;
        memory_[i].normalize = {};
        if (readers_[i]->SetNormalize(transform)) continue;
        const PartFormat& format = readers_[i]->Format();
        if (format.dtype != DataType::Float32 || format.steps)
            throw std::runtime_error("Normalize scales numbers, and the pin '" + pin + "' gives none.");
        memory_[i].normalize.Set(transform.norm_mean, transform.norm_std, transform.per_column, transform.channel_mean, transform.channel_std,
                                 columns.size(), transform.norm_columns, columns);
    }
}

bool PartReaders::AnyDraws() const {
    return std::any_of(readers_.begin(), readers_.end(), [](const auto& reader) { return reader->Draws(); });
}

// Begun anew with the epoch, and alike for every pin.
std::mt19937* PartReaders::DrawsOf(size_t reader, const BatchRows& batch) {
    if (!batch.training || !readers_[reader]->Draws()) return nullptr;
    PartMemory& memory = memory_[reader];
    if (batch.first == 0 || memory.drawn_round != batch.round) {
        memory.draws.seed(ChangesSeed(batch.round));
        memory.drawn_round = batch.round;
    }
    return &memory.draws;
}

void PartReaders::PassOver(const BatchRows& batch) {
    for (size_t i = 0; i < readers_.size(); ++i)
        if (std::mt19937* draws = DrawsOf(i, batch)) readers_[i]->PassOver(batch.rows.size(), *draws);
}

std::vector<BatchField> PartReaders::Read(const BatchRows& batch) {
    std::vector<BatchField> fields;
    if (batch.rows.empty()) return fields;
    if (const uint32_t last = *std::max_element(batch.rows.begin(), batch.rows.end()); last >= rows_)
        throw std::out_of_range("row " + std::to_string(last) + " is outside the set of " + std::to_string(rows_) + " rows");
    fields.reserve(readers_.size());
    BatchRows own = batch;
    for (size_t i = 0; i < readers_.size(); ++i) {
        own.draws = DrawsOf(i, batch);
        fields.push_back(ReadPart(*readers_[i], own, memory_[i]));
    }
    return fields;
}

const PartReader* PartReaders::Find(const std::string& pin) const {
    for (const auto* of : {&readers_, &asked_})
        for (const auto& reader : *of)
            if (reader->Pin().name == pin) return reader.get();
    return nullptr;
}

std::unique_ptr<PartReader> MakeNumbersReader(const PartSource& source) {
    if (source.classes) return std::make_unique<CategoryReader>(source, std::vector<size_t>{1});
    return std::make_unique<NumbersReader>(source);
}
std::unique_ptr<PartReader> MakeCategoryReader(const PartSource& source) { return std::make_unique<CategoryReader>(source); }
std::unique_ptr<PartReader> MakeTextReader(const PartSource& source) { return std::make_unique<TextReader>(source); }
std::unique_ptr<PartReader> MakeNumberListReader(const PartSource& source) { return std::make_unique<NumberListReader>(source); }

}  // namespace cyxwiz
