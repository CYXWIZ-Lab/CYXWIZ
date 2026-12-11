#include "label_vocabulary.h"

#include "datasets/class_order.h"
#include "label_policy.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string_view>
#include <tuple>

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

std::vector<double> AnalysisClassTargets(const std::vector<std::string>& cells, bool text, const LabelPolicy* policy) {
    std::vector<double> targets(cells.size(), std::numeric_limits<double>::quiet_NaN());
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
            char* end = nullptr;
            const double value = std::strtod(cell.c_str(), &end);
            if (end == cell.c_str()) continue;
            targets[row] = policy && !policy->number_classes.empty() ? policy->ClassOf(value) : value;
        } catch (const std::exception&) {
            // not one of the trained classes: stays NaN
        }
    }
    return targets;
}

}  // namespace cyxwiz
