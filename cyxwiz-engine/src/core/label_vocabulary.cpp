#include "label_vocabulary.h"

#include "datasets/class_order.h"
#include "label_policy.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <tuple>

#ifdef __APPLE__
#include <cerrno>
#include <cstdlib>
#include <xlocale.h>
#endif

namespace cyxwiz {

int32_t LabelVocabulary::IndexOf(const std::string& name) const {
    const auto it = index.find(name);
    return it == index.end() ? -1 : it->second;
}

bool IsTextLabelType(const arrow::DataType& type) {
    return type.id() == arrow::Type::STRING || type.id() == arrow::Type::LARGE_STRING;
}

LabelVocabulary BuildLabelVocabulary(const std::vector<std::string>& values) {
    std::set<std::string> distinct;
    for (const auto& value : values)
        if (!value.empty()) distinct.insert(value);
    LabelVocabulary vocabulary;
    vocabulary.names.assign(distinct.begin(), distinct.end());
    SortClassNames(vocabulary.names);
    for (size_t i = 0; i < vocabulary.names.size(); ++i)
        vocabulary.index.emplace(vocabulary.names[i], static_cast<int32_t>(i));
    return vocabulary;
}

std::optional<size_t> LabelClassCount(const std::shared_ptr<arrow::Table>& table, const std::string& label_column,
                                      std::string* why_not) {
    if (!table || label_column.empty()) return std::nullopt;
    const auto column = table->GetColumnByName(label_column);
    if (!column || column->null_count() == column->length()) return std::nullopt;
    struct Kept {
        std::weak_ptr<arrow::Table> table;
        std::optional<size_t> count;
        std::string why_not;
    };
    using Key = std::tuple<const arrow::Table*, std::string>;
    static std::mutex mutex;
    static std::map<Key, Kept> kept;
    const Key key{table.get(), label_column};
    {
        std::lock_guard<std::mutex> lock(mutex);
        const auto found = kept.find(key);
        if (found != kept.end() && found->second.table.lock() == table) {
            if (why_not) *why_not = found->second.why_not;
            return found->second.count;
        }
    }
    Kept result{table, std::nullopt, {}};
    try {
        constexpr size_t kCap = 65536;
        const LabelClassSummary summary = SummarizeLabelClasses(*column, kCap);
        if (summary.fraction) {
            std::ostringstream value;
            value << summary.first_fraction;
            result.why_not = "it holds fractions (such as " + value.str() + "): a measurement, not classes";
        } else if (summary.more) {
            result.why_not = "it holds more than 65,536 different values: an id or a measurement, not classes";
        } else if (summary.distinct > 0) {
            result.count = summary.distinct;
        }
    } catch (const std::exception&) {
        result.why_not = "its values are not labels (whole numbers, texts or true / false)";
    }
    if (why_not) *why_not = result.why_not;
    std::lock_guard<std::mutex> lock(mutex);
    for (auto it = kept.begin(); it != kept.end();) it = it->second.table.expired() ? kept.erase(it) : std::next(it);
    kept[key] = result;
    return result.count;
}

namespace {

// A decimal class id must still denote the same integer after parsing.
// For example, 9007199254740993 and 1.00000000000000001 both round to
// other valid classes. Compare the significant digits of the parsed
// integer and the source (including decimal and scientific spellings).
bool ExactClassNumber(std::string_view cell, double value) {
    if (std::trunc(value) != value) return false;
    if (std::abs(value) < 0x1p53 && cell.find_first_of(".eE") == std::string_view::npos) return true;
    char digits[std::numeric_limits<double>::max_exponent10 + 2];
    const auto result = std::to_chars(digits, digits + sizeof(digits), std::abs(value), std::chars_format::fixed, 0);
    if (result.ec != std::errc{}) return false;
    // The parsed finite value already fixes the sign and order of magnitude.
    // Ignore leading zeros, decimal point and trailing zero padding.
    const auto mantissa = cell.substr(0, cell.find_first_of("eE"));
    const char* next = digits;
    for (const char c : mantissa) {
        if (c == '-' || c == '.' || (c == '0' && (next == digits || next == result.ptr))) continue;
        if (next == result.ptr || c != *next++) return false;
    }
    while (next != result.ptr && *next == '0') ++next;
    return next == result.ptr;
}

}  // namespace

std::string AnalysisNumberText(double value) {
    if (!std::isfinite(value)) return {};
    // Shortest decimal can change an integer's last digits above 2^53.
    char digits[std::numeric_limits<double>::max_exponent10 + 3];
    const auto result = std::abs(value) >= 0x1p53
        ? std::to_chars(digits, digits + sizeof(digits), value, std::chars_format::fixed, 0)
        : std::to_chars(digits, digits + sizeof(digits), value);
    if (result.ec != std::errc{}) return {};
    return std::string(digits, result.ptr);
}

std::vector<double> AnalysisClassTargets(const std::vector<std::string>& cells, bool text, const LabelPolicy* policy) {
    std::vector<double> targets(cells.size(), std::numeric_limits<double>::quiet_NaN());
    if (policy) text = !policy->text_classes.empty();
    const LabelVocabulary vocabulary = text && !policy ? BuildLabelVocabulary(cells) : LabelVocabulary{};
    for (size_t row = 0; row < cells.size(); ++row) {
        const std::string& cell = cells[row];
        if (cell.empty()) continue;
        try {
            if (text) {
                const int32_t index = policy ? policy->ClassOf(std::string_view(cell)) : vocabulary.IndexOf(cell);
                if (index >= 0) targets[row] = index;
                continue;
            }
            std::string_view number(cell);
            if (number.front() == '+') {
                number.remove_prefix(1);
                if (number.empty() || number.front() == '-') continue;
            }
#ifdef __APPLE__
            // Floating from_chars requires macOS 26. Keep the same decimal-only
            // grammar and parse the NUL-terminated suffix of the original cell.
            if (number.front() == '+' || number.find_first_not_of("0123456789.eE+-") != std::string_view::npos)
                continue;
            // Decimal points in saved data do not follow the user's locale.
            struct NumericLocale {
                locale_t handle = newlocale(LC_NUMERIC_MASK, "C", nullptr);
                ~NumericLocale() { if (handle) freelocale(handle); }
            };
            static const NumericLocale classic;
            if (!classic.handle) throw std::runtime_error("Cannot create numeric locale for label parsing");
            char* end = nullptr;
            errno = 0;
            const double value = strtod_l(number.data(), &end, classic.handle);
            // Some libraries also set ERANGE for representable subnormals.
            if (end != number.data() + number.size() || !std::isfinite(value) || (errno == ERANGE && value == 0))
                continue;
#else
            double value = 0;
            const char* end = number.data() + number.size();
            const auto parsed = std::from_chars(number.data(), end, value);
            if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(value)) continue;
#endif
            if (!policy) {
                targets[row] = value;
            } else if (policy->mode == LabelMode::Binary && policy->classes.empty()) {
                // The batcher stores a Float32 soft target. Run Test compares
                // that value with 0.5 when computing classification accuracy.
                if (value >= 0.0 && value <= 1.0) targets[row] = static_cast<float>(value) >= 0.5f ? 1 : 0;
            } else if (ExactClassNumber(number, value)) {
                targets[row] = policy->ClassOf(value);
            }
        } catch (const std::exception&) {
            // not one of the trained classes: stays NaN
        }
    }
    return targets;
}

}  // namespace cyxwiz
