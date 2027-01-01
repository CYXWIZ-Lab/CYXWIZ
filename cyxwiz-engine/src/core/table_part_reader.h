#pragma once

// What the readers of a table's columns share (part_reader.h): the columns of
// their pin, where they lie, the missing cells among the rows a run reads, and
// the texts of a column without a copy of them.

#include "part_reader.h"

#include <arrow/api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

// How many rows are read before the run is asked whether it was stopped.
inline constexpr int64_t kRowsBetweenStops = 4096;

inline bool IsText(const arrow::ChunkedArray& column) {
    return column.type()->id() == arrow::Type::STRING || column.type()->id() == arrow::Type::LARGE_STRING;
}

// f(row, cell) for every cell of a text column, a view that holds as long as the
// column; a cell without a value is an empty text. False: the run was stopped.
template <typename Function>
bool ForEachText(const arrow::ChunkedArray& column, const PartPreparation& preparation, Function&& f) {
    int64_t row = 0;
    for (const auto& chunk : column.chunks()) {
        const auto* texts = chunk->type_id() == arrow::Type::STRING ? static_cast<const arrow::StringArray*>(chunk.get()) : nullptr;
        const auto* large = texts ? nullptr : static_cast<const arrow::LargeStringArray*>(chunk.get());
        for (int64_t i = 0; i < chunk->length(); ++i, ++row) {
            if (row % kRowsBetweenStops == 0 && preparation.stopped && preparation.stopped()) return false;
            f(row, chunk->IsNull(i) ? std::string_view() : texts ? texts->GetView(i) : large->GetView(i));
        }
    }
    return true;
}

class TableReader : public PartReader {
public:
    // Throws when the pin reads no column. A column of names is read as texts.
    explicit TableReader(const PartSource& source);
    void CountMissing(const PartPreparation& preparation, std::vector<MissingColumn>& missing) const override;

protected:
    // The one column of a type that reads one.
    const arrow::ChunkedArray& Column() const { return *columns_.front(); }
    std::string Here() const { return Where(names_.front()); }
    // What a pin learned of the texts goes into the model's file.
    void RefuseNotUtf8(const std::vector<std::string>& learned) const;
    [[noreturn]] void RefuseStored(size_t column, const std::string& takes) const;

    const bool label_;
    size_t rows_ = 0;
    std::vector<std::string> names_;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> columns_;
};

}  // namespace cyxwiz
