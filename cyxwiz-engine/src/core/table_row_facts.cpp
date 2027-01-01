#include "table_row_facts.h"

#include "data_budget.h"
#include "label_column_resolver.h"
#include "label_policy.h"
#include "split_partitioning.h"
#include "time_to_event_target.h"

#include <arrow/api.h>

#include <stdexcept>
#include <utility>

namespace cyxwiz {

arrow::Status NumberedClasses::Read(const arrow::ChunkedArray& labels, std::span<const size_t> rows, std::span<int> classes) {
    const auto column = std::make_shared<arrow::ChunkedArray>(labels.chunks(), labels.type());
    std::vector<char> missing;
    ARROW_ASSIGN_OR_RAISE(const auto values, ReadNumericLabelColumn(
        arrow::Table::Make(arrow::schema({arrow::field(column_, labels.type())}), {column}), column_, &missing));
    for (const size_t row : rows) {
        if (missing[row]) return arrow::Status::Invalid("the label column '", column_, "' has an empty cell");
        classes[row] = numbers_.try_emplace(values[row], static_cast<int>(numbers_.size())).first->second;
    }
    return arrow::Status::OK();
}

void NumberedClasses::Finish(std::span<int> classes) const {
    std::vector<int> rising(numbers_.size());
    int next = 0;
    for (const auto& [label, number] : numbers_) rising[static_cast<size_t>(number)] = next++;
    for (int& c : classes)
        if (c >= 0) c = rising[static_cast<size_t>(c)];
}

arrow::Result<std::vector<int>> TableRowClasses(const std::shared_ptr<arrow::Table>& table, int label_column,
                                                const LabelPolicy* policy, std::span<const size_t> rows,
                                                std::string_view role) {
    std::vector<int> classes(static_cast<size_t>(table->num_rows()), -1);
    if (!policy) {
        NumberedClasses numbered(table->field(label_column)->name());
        ARROW_RETURN_NOT_OK(numbered.Read(*table->column(label_column), rows, classes));
        numbered.Finish(classes);
        return classes;
    }
    const std::vector<int64_t> asked(rows.begin(), rows.end());
    std::vector<int32_t> found(rows.size(), -1);
    ClassesOfRows(*policy, *table->column(label_column), asked.data(), asked.size(), found.data(), role);
    for (size_t i = 0; i < rows.size(); ++i) classes[rows[i]] = found[i];
    return classes;
}

void CheckWeightColumn(const arrow::Schema& schema, const std::string& column) {
    const auto field = schema.GetFieldByName(column);
    if (!field)
        throw std::invalid_argument("the Weight column '" + column + "' is not in the table (columns: " +
                                    ColumnNamesOf(schema) + "): choose one of its number columns, or leave it empty");
    if (!IsNumericBatchFeatureType(field->type()))
        throw std::invalid_argument("the Weight column '" + column + "' holds " + field->type()->ToString() +
                                    " values, and how often a row is drawn is a number: choose a number column, or leave it "
                                    "empty");
}

std::vector<float> TableRowWeights(const arrow::Table& table, const std::string& column, std::span<const size_t> rows) {
    CheckWeightColumn(*table.schema(), column);
    std::vector<double> numbers;
    ColumnNumbersAt(*table.GetColumnByName(column), 0, std::vector<int64_t>(rows.begin(), rows.end()), numbers);
    std::vector<float> weights(static_cast<size_t>(table.num_rows()), 0.0f);
    for (size_t i = 0; i < rows.size(); ++i) weights[rows[i]] = static_cast<float>(numbers[i]);
    return weights;
}

void CheckChoiceMemory(size_t rows, uint64_t bytes) {
    const uint64_t budget = DataBudgetBytes();
    if (bytes <= budget) return;
    throw std::invalid_argument("Rows to use chooses among " + std::to_string(rows) + " Train rows, which takes " +
                                FormatDataBytes(bytes) + " of memory, more than the data budget of " +
                                FormatDataBytes(budget) + ": raise the data budget, or set Rows to use to All.");
}

std::vector<uint32_t> ChooseUsedRows(const RowOrderSettings& settings, std::span<const size_t> rows, const RowFacts& facts) {
    RowOrderSettings choice;
    choice.loader.rows = settings.loader.rows;
    choice.loader.rows_share = settings.loader.rows_share;
    if (!facts.weights.empty()) choice.loader.weight_column = settings.loader.weight_column;
    choice.batch_size = settings.batch_size;
    choice.seed = settings.seed;
    RowOrder order(std::move(choice));
    order.SetRows(rows, facts);
    const auto used = order.UsedRows();
    return {used.begin(), used.end()};
}

}  // namespace cyxwiz
