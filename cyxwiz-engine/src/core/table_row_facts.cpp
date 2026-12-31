#include "table_row_facts.h"

#include "data_budget.h"
#include "label_column_resolver.h"
#include "label_policy.h"
#include "split_partitioning.h"
#include "time_to_event_target.h"

#include <arrow/api.h>

#include <map>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

std::vector<int> NumberClasses(std::span<const int64_t> labels, std::span<const size_t> rows) {
    std::map<int64_t, int> number;
    for (const size_t row : rows) number.try_emplace(labels[row], 0);
    int next = 0;
    for (auto& entry : number) entry.second = next++;
    std::vector<int> classes(labels.size(), -1);
    for (const size_t row : rows) classes[row] = number.find(labels[row])->second;
    return classes;
}

arrow::Result<std::vector<int>> TableRowClasses(const std::shared_ptr<arrow::Table>& table, int label_column,
                                                const LabelPolicy* policy, std::span<const size_t> rows,
                                                std::string_view role) {
    if (!policy) {
        ARROW_ASSIGN_OR_RAISE(const auto labels, ReadNumericLabelColumn(table, table->field(label_column)->name()));
        return NumberClasses(labels, rows);
    }
    const std::vector<int64_t> asked(rows.begin(), rows.end());
    std::vector<int32_t> found(rows.size(), -1);
    ClassesOfRows(*policy, *table->column(label_column), asked.data(), asked.size(), found.data(), role);
    std::vector<int> classes(static_cast<size_t>(table->num_rows()), -1);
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
