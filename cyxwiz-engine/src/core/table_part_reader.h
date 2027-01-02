#pragma once

// What the readers of a table's columns share (part_reader.h): the columns of
// their pin, where they lie, the missing cells among the rows a run reads, and
// the texts of a column without a copy of them.

#include "part_reader.h"

#include <arrow/api.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

// How many rows are read before the run is asked whether it was stopped.
inline constexpr int64_t kRowsBetweenStops = 4096;

inline bool IsText(const arrow::ChunkedArray& column) {
    return column.type()->id() == arrow::Type::STRING || column.type()->id() == arrow::Type::LARGE_STRING;
}

// A column of names as texts; any other one as it is.
std::shared_ptr<arrow::ChunkedArray> WithoutDictionary(const std::shared_ptr<arrow::ChunkedArray>& column);

// A setting of how a column's cells are read (ColumnReadings) that is a whole
// number of 1 or more; nullopt: it is not set. Throws, naming it, for another text.
std::optional<int> WholeNumberReading(const std::map<std::string, std::string>& reading, const char* setting);

// f(row, numbers, cell) for every row the run reads of a column of number lists,
// stored as lists or written as text; `numbers` is null for a `cell` that is no
// list of numbers, and reused from row to row. False: the run was stopped.
bool ForEachNumberList(const arrow::ChunkedArray& column, const PartPreparation& preparation,
                       const std::function<void(size_t row, const std::vector<double>* numbers, std::string_view text)>& f);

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

inline constexpr uint32_t kNoName = std::numeric_limits<uint32_t>::max();
// The different names a text column gives the rows a run reads, without the
// blanks around them, in the order they come: views that hold as long as the
// column. `of_row`: each row's, by its place; kNoName for a row that is not read
// or holds only blanks.
std::vector<std::string_view> DifferentNames(const arrow::ChunkedArray& column, const PartPreparation& preparation, std::vector<uint32_t>& of_row);
// The files that `paths` name, each once however its path is written, in an
// order of their own: columns that name the same files share what is prepared
// of them. `of`: each path's, by its place.
std::vector<std::string> DifferentFiles(std::vector<std::string> paths, std::vector<uint32_t>& of);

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
