#include "part_scores.h"

#include "../explore_presentation.h"
#include "../split_partitioning.h"

#include <cstdio>

namespace cyxwiz {

std::string ThreeDecimals(double value) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.3f", value);
    return text;
}

void AppendOutcomePart(std::string& line, const std::string& part) {
    if (part.empty()) return;
    if (!line.empty()) line += kOutcomeSeparator;
    line += part;
}

arrow::Result<PartScores> ScoreEachPart(const std::shared_ptr<arrow::Table>& table,
                                        const std::string& metric,
                                        const PartScorer& score) {
    if (!table) return arrow::Status::Invalid("no table to score");
    PartScores scores;
    std::array<std::vector<int64_t>, 3> rows;
    const auto column = table->GetColumnByName(kSplitPartitionColumn);
    const bool marked = column != nullptr;
    if (!marked) {
        rows[0].resize(static_cast<size_t>(table->num_rows()));
        for (int64_t i = 0; i < table->num_rows(); ++i) rows[0][static_cast<size_t>(i)] = i;
    } else {
        int64_t row = 0;
        for (const auto& chunk : column->chunks()) {
            if (chunk->type_id() != arrow::Type::INT8)
                return arrow::Status::Invalid(std::string(kSplitPartitionColumn) + " must be int8");
            const auto values = std::static_pointer_cast<arrow::Int8Array>(chunk);
            for (int64_t i = 0; i < values->length(); ++i, ++row) {
                if (values->IsNull(i)) continue;
                const int8_t part = values->Value(i);
                if (part >= 0 && part < 3) rows[static_cast<size_t>(part)].push_back(row);
            }
        }
    }

    for (size_t part = 0; part < rows.size(); ++part) {
        if (rows[part].empty()) continue;
        const PartScore result = score(rows[part]);
        if (result.rows == 0) continue;
        scores.values[part] = result.value;
        const std::string label = !marked     ? metric + " "
                                  : part == 0 ? "Train " + metric + " "
                                  : part == 1 ? std::string("validation ")
                                              : std::string("test ");
        AppendOutcomePart(scores.line,
                          label + result.text + " (" + explore_view::Count(result.rows, "row", "rows") + ")");
    }
    return scores;
}

} // namespace cyxwiz
