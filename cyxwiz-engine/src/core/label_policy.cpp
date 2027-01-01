#include "label_policy.h"

#include "datasets/class_order.h"

#include <arrow/api.h>
#include <fmt/format.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace cyxwiz {

namespace {

// One label cell: a number (bool as 0 / 1), a text, or missing (an empty
// cell, NaN, an empty text: the missing-values refusal names those).
struct LabelCell {
    enum class Kind { Missing, Number, Text } kind = Kind::Missing;
    double number = 0.0;
    std::string_view text;
};

// Numeric label policies key their vocabulary by double. Adjacent
// 64-bit integers must never collapse into a single training class.
template <class Integer>
double ExactLabelKey(Integer id, const std::string& column) {
    const double key = static_cast<double>(id);
    // INT64_MAX and UINT64_MAX round to the upper exclusive bounds.
    // Check that bound before attempting the round trip.
    constexpr double end = std::is_signed_v<Integer> ? 0x1p63 : 0x1p64;
    if (key >= end || static_cast<Integer>(key) != id)
        throw std::runtime_error("Label column '" + column + "' contains " + std::to_string(id) +
                                 ", which cannot be represented exactly as a numeric class. Use text labels.");
    return key;
}

LabelCell ReadLabelCell(const arrow::Array& chunk, int64_t i, const std::string& column) {
    LabelCell cell;
    if (chunk.IsNull(i)) return cell;
    const auto number = [&cell](double value) {
        if (std::isnan(value)) return;
        cell.kind = LabelCell::Kind::Number;
        cell.number = value;
    };
    switch (chunk.type_id()) {
        case arrow::Type::BOOL: number(static_cast<const arrow::BooleanArray&>(chunk).Value(i) ? 1.0 : 0.0); break;
        case arrow::Type::INT8: number(static_cast<const arrow::Int8Array&>(chunk).Value(i)); break;
        case arrow::Type::INT16: number(static_cast<const arrow::Int16Array&>(chunk).Value(i)); break;
        case arrow::Type::INT32: number(static_cast<const arrow::Int32Array&>(chunk).Value(i)); break;
        case arrow::Type::INT64: number(ExactLabelKey(static_cast<const arrow::Int64Array&>(chunk).Value(i), column)); break;
        case arrow::Type::UINT8: number(static_cast<const arrow::UInt8Array&>(chunk).Value(i)); break;
        case arrow::Type::UINT16: number(static_cast<const arrow::UInt16Array&>(chunk).Value(i)); break;
        case arrow::Type::UINT32: number(static_cast<const arrow::UInt32Array&>(chunk).Value(i)); break;
        case arrow::Type::UINT64: number(ExactLabelKey(static_cast<const arrow::UInt64Array&>(chunk).Value(i), column)); break;
        case arrow::Type::FLOAT: number(static_cast<const arrow::FloatArray&>(chunk).Value(i)); break;
        case arrow::Type::DOUBLE: number(static_cast<const arrow::DoubleArray&>(chunk).Value(i)); break;
        case arrow::Type::STRING:
        case arrow::Type::LARGE_STRING: {
            const std::string_view text = chunk.type_id() == arrow::Type::STRING
                                              ? static_cast<const arrow::StringArray&>(chunk).GetView(i)
                                              : static_cast<const arrow::LargeStringArray&>(chunk).GetView(i);
            if (!text.empty()) {
                cell.kind = LabelCell::Kind::Text;
                cell.text = text;
            }
            break;
        }
        default:
            throw std::runtime_error("Label column '" + column + "' holds " + chunk.type()->ToString() +
                                     "; class labels are whole numbers or texts");
    }
    return cell;
}

bool IsWhole(double value) { return std::isfinite(value) && std::trunc(value) == value; }

// A number as the user wrote it: 3, -1, 400000000, 1.9 (a float32 cell's
// value shortest as a float, not 1.899999976).
std::string FormatLabelNumber(double value) {
    if (IsWhole(value) && std::fabs(value) < 9.0e18) return std::to_string(static_cast<int64_t>(value));
    if (std::fabs(value) <= (std::numeric_limits<float>::max)()) {
        const float narrow = static_cast<float>(value);
        if (static_cast<double>(narrow) == value) return fmt::format("{}", narrow);
    }
    return fmt::format("{}", value);
}

std::string Rows(uint64_t n) { return std::to_string(n) + (n == 1 ? " row" : " rows"); }

const char* RoleName(int part) { return part == 1 ? "Validation" : "Test"; }

std::string Where(std::string_view role, int64_t row) {
    std::string where;
    if (!role.empty()) where += std::string(" in ") + std::string(role);
    if (row >= 0) where += (role.empty() ? " in row " : " row ") + std::to_string(row);
    return where;
}

std::string NotAClass(const std::string& column, uint64_t rows, const char* role, double first) {
    return "Label column '" + column + "': the " + role + " rows hold " +
           (rows == 1 ? FormatLabelNumber(first) + " (1 row), which is not a class"
                      : "fractions such as " + FormatLabelNumber(first) + " (" + Rows(rows) + "), which are not classes") +
           ": a class label is a whole number (0, 1, 2 ...) or a text. Round or bin the column with a step, or use "
           "a regression loss (MSE, L1, Huber) to predict the number.";
}

// A binary loss's number targets that are neither 0..1 nor two whole values.
std::string NotBinary(const std::string& column, const char* role, const std::map<double, uint64_t>& numbers,
                      uint64_t fractions, double first_fraction, bool more) {
    std::string listed;
    size_t shown = 0;
    for (const auto& [value, rows] : numbers)
        if (shown++ < 6) listed += (listed.empty() ? "" : ", ") + FormatLabelNumber(value);
    if (fractions > 0) listed += (listed.empty() ? "" : ", ") + FormatLabelNumber(first_fraction);
    if (more || shown > 6) listed += " ...";
    return "Label column '" + column + "': a binary loss (BCE) takes targets 0 and 1 (or probabilities between 0 "
           "and 1), or two classes, and the " + role + " rows hold " + listed +
           ". Use Cross Entropy with one output per class, or keep two classes (a Row Filter).";
}

std::string OutputsText(LabelMode mode, size_t outputs) {
    if (mode == LabelMode::Binary) return "a binary loss (BCE) takes 2 classes";
    return "the model has " + std::to_string(outputs) + " class outputs";
}

}  // namespace

int32_t LabelPolicy::ClassOf(double value, std::string_view role, int64_t row) const {
    if (!IsWhole(value)) {
        throw std::runtime_error("label " + FormatLabelNumber(value) + " in column '" + column + "'" +
                                 Where(role, row) +
                                 " is not a class: a class label is a whole number (0, 1, 2 ...) or a text");
    }
    if (!classes.empty()) {
        const auto it = number_classes.find(value);
        if (it != number_classes.end()) return it->second;
    } else if (value >= 0.0 && value <= (std::numeric_limits<int32_t>::max)() &&
               (num_classes == 0 || value < static_cast<double>(num_classes))) {
        return static_cast<int32_t>(value);
    }
    throw std::runtime_error("label " + FormatLabelNumber(value) + " in column '" + column + "'" + Where(role, row) +
                             " is not one of the training classes");
}

int32_t LabelPolicy::ClassOf(std::string_view text, std::string_view role, int64_t row) const {
    const auto it = text_classes.find(std::string(text));
    if (it != text_classes.end()) return it->second;
    throw std::runtime_error("label '" + std::string(text) + "' in column '" + column + "'" + Where(role, row) +
                             " is not one of the training classes");
}

LabelPass::LabelPass(LabelMode mode, std::string column, size_t outputs, bool whole_classes)
    : mode_(mode),
      column_(std::move(column)),
      outputs_(mode == LabelMode::Binary ? 2 : outputs),
      whole_classes_(whole_classes && mode == LabelMode::ClassIndex),
      // One more than the classes can hold is enough to refuse: the pass
      // never keeps a value per row of an id column (L11).
      keep_(outputs_ > 0 && outputs_ < (std::numeric_limits<size_t>::max)()
                ? outputs_ + 1 : (std::numeric_limits<size_t>::max)()) {
    if (outputs_ > static_cast<size_t>((std::numeric_limits<int32_t>::max)()) + 1)
        throw std::invalid_argument("Class indices for column '" + column_ + "' exceed the Int32 range");
}

void LabelPass::AddCell(int8_t part, const arrow::Array& chunk, int64_t i) {
    if (part < 0 || part > 2) return;
    const LabelCell cell = ReadLabelCell(chunk, i, column_);
    Part& p = parts_[part];
    // Whole classes apart: every Validation / Test class gets a number.
    const size_t keep = whole_classes_ && part > 0 ? std::numeric_limits<size_t>::max() : keep_;
    if (cell.kind == LabelCell::Kind::Missing) {
        ++p.missing;
    } else if (cell.kind == LabelCell::Kind::Text) {
        const auto it = p.texts.find(cell.text);
        if (it != p.texts.end()) ++it->second;
        else if (p.texts.size() < keep) p.texts.emplace(std::string(cell.text), 1);
        else p.more = true;
    } else if (cell.kind == LabelCell::Kind::Number) {
        p.low = std::min(p.low, cell.number);
        p.high = std::max(p.high, cell.number);
        if (!IsWhole(cell.number)) {
            if (p.fractions++ == 0) p.first_fraction = cell.number;
            return;
        }
        const auto it = p.numbers.find(cell.number);
        if (it != p.numbers.end()) ++it->second;
        else if (p.numbers.size() < keep) p.numbers.emplace(cell.number, 1);
        else p.more = true;
    }
}

void LabelPass::Add(const arrow::Array& chunk, int8_t part) {
    for (int64_t i = 0; i < chunk.length(); ++i) AddCell(part, chunk, i);
}

void LabelPass::Add(const arrow::Array& chunk, const int8_t* parts) {
    for (int64_t i = 0; i < chunk.length(); ++i) AddCell(parts ? parts[i] : int8_t{0}, chunk, i);
}

void LabelPass::Add(const arrow::ChunkedArray& column, const int8_t* parts) {
    int64_t offset = 0;
    for (const auto& chunk : column.chunks()) {
        Add(*chunk, parts ? parts + offset : nullptr);
        offset += chunk->length();
    }
}

std::shared_ptr<LabelPolicy> LabelPass::Finish() const {
    auto policy = std::make_shared<LabelPolicy>();
    policy->mode = mode_;
    policy->column = column_;
    policy->num_classes = outputs_;
    const Part& train = parts_[0];
    policy->train_missing = train.missing;
    if (mode_ == LabelMode::Binary && train.texts.empty() && (train.fractions > 0 || !train.numbers.empty())) {
        // A binary loss's number targets: 0..1 as they are, or two classes.
        if (train.low >= 0.0 && train.high <= 1.0) {
            if (train.fractions == 0) {
                policy->train_counts.assign(2, 0);
                for (const auto& [value, rows] : train.numbers) policy->train_counts[static_cast<size_t>(value)] = rows;
            }
        } else if (train.fractions == 0 && train.numbers.size() == 2 && !train.more) {
            for (const auto& [value, rows] : train.numbers) {  // number order
                policy->number_classes.emplace(value, static_cast<int32_t>(policy->classes.size()));
                policy->classes.push_back(FormatLabelNumber(value));
                policy->train_counts.push_back(rows);
            }
        } else {
            throw std::runtime_error(
                NotBinary(column_, "Train", train.numbers, train.fractions, train.first_fraction, train.more));
        }
        policy->warnings = CheckAgainst(*policy);
        return policy;
    }
    if (train.fractions > 0) throw std::runtime_error(NotAClass(column_, train.fractions, "Train", train.first_fraction));

    const size_t distinct = train.texts.size() + train.numbers.size();
    if (outputs_ > 0 && (distinct > outputs_ || train.more)) {
        std::string listed;
        size_t shown = 0;
        for (const auto& [text, rows] : train.texts)
            if (shown++ < 6) listed += (listed.empty() ? "'" : ", '") + text + "'";
        for (const auto& [value, rows] : train.numbers)
            if (shown++ < 6) listed += (listed.empty() ? "" : ", ") + FormatLabelNumber(value);
        if (shown > 6) listed += " ...";
        throw std::runtime_error("Label column '" + column_ + "': the Train rows hold more than " +
                                 std::to_string(outputs_) + " different values (" + listed + "), but " +
                                 OutputsText(mode_, outputs_) +
                                 ". Check that the label column holds the classes (not an id or a measurement), "
                                 "or set the last layer's units to the number of classes.");
    }

    if (!train.texts.empty()) {
        for (const auto& entry : train.texts) policy->classes.push_back(entry.first);
        SortClassNames(policy->classes);
        for (size_t c = 0; c < policy->classes.size(); ++c) {
            policy->text_classes.emplace(policy->classes[c], static_cast<int32_t>(c));
            policy->train_counts.push_back(train.texts.find(policy->classes[c])->second);
        }
    } else if (!train.numbers.empty()) {
        // Kept as they are when every number is a class index of the model.
        const double low = train.numbers.begin()->first;
        const double high = train.numbers.rbegin()->first;
        const double limit = outputs_ > 0 ? static_cast<double>(outputs_)
                                          : static_cast<double>(std::numeric_limits<int32_t>::max()) + 1.0;
        if (low >= 0.0 && high < limit && !whole_classes_) {
            if (outputs_ > 0) {
                policy->train_counts.assign(outputs_, 0);
                for (const auto& [value, rows] : train.numbers) policy->train_counts[static_cast<size_t>(value)] = rows;
            }
        } else {
            for (const auto& [value, rows] : train.numbers) {  // number order (std::map)
                policy->number_classes.emplace(value, static_cast<int32_t>(policy->classes.size()));
                policy->classes.push_back(FormatLabelNumber(value));
                policy->train_counts.push_back(rows);
            }
        }
    }
    if (outputs_ == 0 && policy->classes.empty()) policy->train_counts.clear();
    if (whole_classes_) NumberOtherClasses(*policy);
    policy->warnings = CheckAgainst(*policy);
    return policy;
}

void LabelPass::NumberOtherClasses(LabelPolicy& policy) const {
    std::vector<std::string> texts;
    std::set<double> numbers;
    for (int part = 1; part <= 2; ++part) {
        const Part& p = parts_[part];
        if (p.fractions > 0) throw std::runtime_error(NotAClass(column_, p.fractions, RoleName(part), p.first_fraction));
        for (const auto& [text, rows] : p.texts)
            if (!policy.text_classes.count(text)) texts.push_back(text);
        for (const auto& [value, rows] : p.numbers)
            if (!policy.number_classes.count(value)) numbers.insert(value);
    }
    SortClassNames(texts);
    texts.erase(std::unique(texts.begin(), texts.end()), texts.end());
    const auto next = [&policy] {
        return static_cast<int32_t>(policy.classes.size() + policy.other_classes.size());
    };
    for (const std::string& text : texts) {
        policy.text_classes.emplace(text, next());
        policy.other_classes.push_back(text);
    }
    for (const double value : numbers) {
        policy.number_classes.emplace(value, next());
        policy.other_classes.push_back(FormatLabelNumber(value));
    }
}

std::vector<std::string> LabelPass::CheckAgainst(const LabelPolicy& policy) const {
    std::vector<std::string> warnings;
    for (int part = 1; part <= 2; ++part) {
        const Part& p = parts_[part];
        // A binary loss's targets kept as they are: every value 0..1.
        if (policy.mode == LabelMode::Binary && policy.classes.empty()) {
            if (!p.texts.empty() || p.low < 0.0 || p.high > 1.0)
                throw std::runtime_error(
                    "Label column '" + column_ + "': the " + RoleName(part) + " rows hold " +
                    (!p.texts.empty() ? "texts" : "targets outside 0..1 (" + FormatLabelNumber(p.low < 0.0 ? p.low : p.high) + ")") +
                    ", and the Train rows' binary targets are between 0 and 1.");
            continue;
        }
        if (p.fractions > 0) throw std::runtime_error(NotAClass(column_, p.fractions, RoleName(part), p.first_fraction));
        std::string unknown;
        size_t listed = 0;
        const auto note = [&](const std::string& value, uint64_t rows) {
            if (listed++ < 6) unknown += (unknown.empty() ? "" : ", ") + value + " (" + Rows(rows) + ")";
        };
        for (const auto& [text, rows] : p.texts)
            if (!policy.text_classes.count(text)) note("'" + text + "'", rows);
        // Class numbers kept as they are: one below K the Train rows lack is
        // a class of the model, kept with a warning (owner Q-b1).
        std::string untrained;
        size_t untrained_listed = 0;
        for (const auto& [value, rows] : p.numbers) {
            const bool known = !policy.classes.empty()
                                   ? policy.number_classes.count(value) > 0
                                   : value >= 0.0 && (policy.num_classes == 0 || value < static_cast<double>(policy.num_classes));
            if (!known) {
                note(FormatLabelNumber(value), rows);
            } else if (policy.classes.empty() && static_cast<size_t>(value) < policy.train_counts.size() &&
                       policy.train_counts[static_cast<size_t>(value)] == 0) {
                if (untrained_listed++ < 6)
                    untrained += (untrained.empty() ? "" : ", ") + FormatLabelNumber(value) + " (" + Rows(rows) + ")";
            }
        }
        if (untrained_listed > 6) untrained += " and " + std::to_string(untrained_listed - 6) + " more";
        if (untrained_listed > 0) {
            const bool one = untrained_listed == 1;
            warnings.push_back("Label column '" + column_ + "': the " + RoleName(part) + " rows hold " +
                               (one ? "class " : "classes ") + untrained +
                               ", which the Train rows do not have: the model never learns " +
                               (one ? "that class" : "those classes") +
                               " from Train. The rows are kept; give Train rows of " + (one ? "it" : "them") +
                               " for the model to learn " + (one ? "it" : "them") + ".");
        }
        if (listed == 0) continue;
        if (listed > 6) unknown += " and " + std::to_string(listed - 6) + " more";
        if (policy.classes.empty() && p.texts.empty()) {
            throw std::runtime_error("Label column '" + column_ + "': the " + RoleName(part) +
                                     " rows hold class numbers outside the model's " +
                                     std::to_string(policy.num_classes) + " class outputs: " + unknown +
                                     ". Class numbers are 0 to " +
                                     std::to_string(policy.num_classes == 0 ? 0 : policy.num_classes - 1) + ".");
        }
        throw std::runtime_error("Label column '" + column_ + "': the " + RoleName(part) +
                                 " rows hold values the Train rows do not have: " + unknown +
                                 ". The classes come from the Train rows: give Train rows of these classes, or "
                                 "leave these rows out (a Row Filter).");
    }
    return warnings;
}

LabelClassSummary LabelPass::Summary() const {
    const Part& train = parts_[0];
    LabelClassSummary summary;
    summary.fraction = train.fractions > 0;
    summary.first_fraction = train.first_fraction;
    summary.distinct = train.texts.size() + train.numbers.size();
    summary.more = train.more || (outputs_ > 0 && summary.distinct > outputs_);
    for (const auto& entry : train.texts) summary.class_names.push_back(entry.first);
    SortClassNames(summary.class_names);
    for (const auto& [value, rows] : train.numbers) summary.class_names.push_back(FormatLabelNumber(value));
    return summary;
}

LabelClassSummary SummarizeLabelClasses(const arrow::ChunkedArray& column, size_t cap) {
    LabelPass pass(LabelMode::ClassIndex, "label", cap);
    pass.Add(column);
    return pass.Summary();
}

int64_t ClassesOfRows(const LabelPolicy& policy, const arrow::ChunkedArray& column, const int64_t* rows, size_t count,
                      int32_t* out, std::string_view role) {
    std::vector<int64_t> starts;
    int64_t start = 0;
    for (const auto& chunk : column.chunks()) {
        starts.push_back(start);
        start += chunk->length();
    }
    int64_t missing = 0;
    for (size_t b = 0; b < count; ++b) {
        const int64_t row = rows[b];
        if (row < 0 || row >= start) continue;
        const size_t c = static_cast<size_t>(std::upper_bound(starts.begin(), starts.end(), row) - starts.begin()) - 1;
        const LabelCell cell = ReadLabelCell(*column.chunk(static_cast<int>(c)), row - starts[c], policy.column);
        if (cell.kind == LabelCell::Kind::Missing) {
            out[b] = -1;
            ++missing;
        } else if (cell.kind == LabelCell::Kind::Text) {
            out[b] = policy.ClassOf(cell.text, role, row);
        } else {
            out[b] = policy.ClassOf(cell.number, role, row);
        }
    }
    return missing;
}

arrow::Result<std::shared_ptr<arrow::Table>> WithClassColumn(const std::shared_ptr<arrow::Table>& table,
                                                             const LabelPolicy& policy) {
    if (!table) return arrow::Status::Invalid("no table");
    const int position = table->schema()->GetFieldIndex(policy.column);
    if (position < 0) return arrow::Status::KeyError("label column '", policy.column, "' not found");
    const auto column = table->column(position);
    arrow::ArrayVector classes;
    for (const auto& chunk : column->chunks()) {
        arrow::Int32Builder builder;
        ARROW_RETURN_NOT_OK(builder.Reserve(chunk->length()));
        for (int64_t i = 0; i < chunk->length(); ++i) {
            const LabelCell cell = ReadLabelCell(*chunk, i, policy.column);
            if (cell.kind == LabelCell::Kind::Missing) builder.UnsafeAppendNull();
            else builder.UnsafeAppend(cell.kind == LabelCell::Kind::Text ? policy.ClassOf(cell.text)
                                                                         : policy.ClassOf(cell.number));
        }
        std::shared_ptr<arrow::Array> array;
        ARROW_RETURN_NOT_OK(builder.Finish(&array));
        classes.push_back(std::move(array));
    }
    return table->SetColumn(position, arrow::field(policy.column, arrow::int32()),
                            std::make_shared<arrow::ChunkedArray>(std::move(classes), arrow::int32()));
}

}  // namespace cyxwiz
