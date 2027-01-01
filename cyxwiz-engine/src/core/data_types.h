#pragma once

// The types of data (TOFIX222): what a column of a set holds, and so what a
// pin of the Data Loader gives. An open list in which each type registers one
// entry with everything the Engine needs of it: how it is found in a column's
// cells, what a batch of it is, which settings its pin takes, how a cell is
// shown and which reader gives its rows (part_reader.h). Built in: Numbers,
// Category, Text, Number list, Picture, Sound. A plugin adds one the same way.
//
// Nothing outside an entry asks which type it is: a screen, Compile and the
// loader read the entry's fields and call its functions, so a type nobody knew
// of is recognised, gets a pin, is saved and is shown without another file of
// the Engine changing. The kX ids below are for building a pin of a known type
// (graphs converted once, tests), never for a switch.
//
// Not the element type of a tensor: that is cyxwiz::DataType.

#include "dataset_contract.h"

#include <arrow/type_fwd.h>
#include <cyxwiz/tensor.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

class PartReader;
struct ColumnCheck;
struct ColumnToCheck;
struct PartSource;

inline constexpr const char* kNumbersType = "numbers";
inline constexpr const char* kCategoryType = "category";
inline constexpr const char* kTextType = "text";
inline constexpr const char* kNumberListType = "number_list";
inline constexpr const char* kPictureType = "picture";
inline constexpr const char* kSoundType = "sound";

// --- A look at a column --------------------------------------------------

// What finding a type reads: at most kSampleRows rows spread over the whole
// column, and at most kCellBytes of a text cell, so its cost does not depend on
// the number of rows. The texts are views into the column, which it keeps.
struct ColumnSample {
    static constexpr size_t kSampleRows = 1000;
    static constexpr size_t kCellBytes = 4096;

    std::string name;
    std::shared_ptr<arrow::DataType> stored;
    bool label = false;    // the column chosen as the label on the Data Input
    size_t rows = 0;       // in the whole column
    size_t looked_at = 0;  // of them, read here
    size_t missing = 0;    // of those: empty, NaN, or an empty text
    std::vector<std::string_view> texts;  // a text column's cells that are not missing, in row order
    std::vector<double> numbers;          // a number or true / false column's, the same
    std::vector<std::string> examples;    // up to 3 different cells as text, for a column of any stored type
    size_t shortest_list = 0, longest_list = 0;  // a column of lists: numbers in a row
    // The facts the roles are inferred from (dataset_contract.h), of the rows
    // looked at: `distinct` is exact when all were.
    ColumnFacts facts;
    // The folder a cell's file is looked for in; empty: only absolute paths are.
    std::string folder;
    std::shared_ptr<arrow::ChunkedArray> column;

    size_t Present() const { return looked_at - missing; }
    bool AllRows() const { return looked_at == rows; }
};

struct ColumnSampleOptions {
    std::string label;        // the label column's name; empty: none
    std::string folder;       // see ColumnSample::folder
    size_t rows_in_all = 0;   // when the table is only the start of a larger set; 0: its own rows
};

// The rows looked at in a column of `rows` rows, ascending: every row of a
// short one, else one row drawn from each of kSampleRows equal stretches, so
// neither a sorted column nor one that repeats every n rows misleads. The same
// rows for the same number.
std::vector<int64_t> SampleRowsOf(size_t rows);
ColumnSample SampleColumn(const std::string& name, const std::shared_ptr<arrow::ChunkedArray>& column,
                          std::span<const int64_t> rows, const ColumnSampleOptions& options = {});
// Every column of `table`, in order (equal names each have their own).
std::vector<ColumnSample> SampleColumns(const arrow::Table& table, const ColumnSampleOptions& options = {});

// --- A type --------------------------------------------------------------

// How sure a type is that a column is its own. A type of a plugin places itself
// among the built-in ones with these.
namespace type_score {
inline constexpr double kStored = 1.0;      // the stored type says it
inline constexpr double kEveryCell = 0.9;   // every cell looked at says it
inline constexpr double kLikely = 0.6;      // the values suggest it
inline constexpr double kAnyCell = 0.3;     // it takes what nothing else does (Text)
inline constexpr double kPossible = 0.1;    // it can read the column, and nothing suggests it
}  // namespace type_score

struct TypeGuess {
    double score = 0.0;   // 0: the type cannot read the column, and is not offered
    std::string reason;   // why, for the screen: "3 different values in 360 rows"
    std::string warning;  // what to look at before training; empty: nothing
};

// How a row with fewer steps than its batch's longest is made as long.
struct ShorterRows {
    std::string id;     // in graph files, of a type id's letters
    std::string words;  // "filled up with 0"
    bool repeat_last = false;     // with its own last step, else with the reader's filler
    bool longest_of_set = false;  // every batch as wide as the longest row of the set, not of the batch
};

struct TypeOfData {
    enum class Join {
        Stack,  // every row has the same shape
        Fill,   // rows have their own number of steps: filled up to the longest, their lengths beside
    };
    enum class Preview { Value, Text, Picture, Sound };

    std::string id;         // in graph files, never changed: lower case letters, digits, '_', '-' and '.'
    std::string word;       // on the screen: "Number list"
    std::string how_found;  // for the help: "several numbers in one cell"

    std::function<TypeGuess(const ColumnSample&)> recognise;
    // What the cells hold, for "In the file": "mu naf: 3 to 11 characters".
    // Empty: the column's first example.
    std::function<std::string(const ColumnSample&)> describe;
    // Whether the stored type alone says that a column is of this type, so a
    // run knows it without a look at the cells. Empty: never.
    std::function<bool(const std::shared_ptr<arrow::DataType>&)> told_by_storage;
    // Its cells are texts, or names: a column given this type is loaded from a
    // delimited file as it is written, "007" and "nan" too (ColumnsAsWritten).
    bool as_written = false;
    // All of the type's columns come from one pin (the number columns).
    bool columns_together = false;

    // A batch of it: [rows, axes...]. With Join::Fill the first axis is the
    // steps, whose number differs from row to row.
    Join join = Join::Stack;
    std::vector<std::string> axes;         // in words: {"height", "width", "channels"}; none: one value a row
    std::vector<DataType> stored_as;       // what its values can be; the first unless the pin says another
    std::vector<ShorterRows> shorter_rows;  // Join::Fill: the choices, the first unless the pin says another
    std::string cut_unit;                  // what Cut after counts ("characters"); empty: rows are not cut

    Preview preview = Preview::Value;

    // The rows of one pin (part_reader.h). Empty: the type has no reader yet,
    // and a wired pin of it is refused.
    std::function<std::unique_ptr<PartReader>(const PartSource&)> make_reader;

    // What Apply finds in all its cells (column_checks.h): the facts a screen
    // shows, and in `usable`, one a row of the table, false for a row that the
    // column has nothing for. On a worker thread. Empty: nothing is checked.
    std::function<void(const ColumnToCheck& column, std::vector<bool>& usable, ColumnCheck& found)> check;

    std::string provider;  // the plugin that registered it; empty: built in

    const ShorterRows* FindShorterRows(std::string_view fill) const;  // empty: the first; null: not one of them
};

// The types, in the order they were registered (the built-in ones first). Read
// from any thread; an entry handed out stays alive when it is removed.
class TypesOfData {
public:
    static TypesOfData& Instance();

    // False, with the reason, for an entry without an id, a word, `recognise`
    // or `stored_as`, or whose id is taken.
    bool Register(TypeOfData type, std::string* error = nullptr);
    size_t RemoveByProvider(const std::string& provider);
    // The reader, and the check, of a built-in type that only some programs have
    // the libraries for: the Engine reads pictures, a compute node does not.
    void SetReader(std::string_view id, std::function<std::unique_ptr<PartReader>(const PartSource&)> make_reader);
    void SetCheck(std::string_view id, std::function<void(const ColumnToCheck&, std::vector<bool>&, ColumnCheck&)> check);

    std::shared_ptr<const TypeOfData> Find(std::string_view id) const;  // null: not registered
    std::vector<std::shared_ptr<const TypeOfData>> All() const;
    // The type a column's stored type alone says; null when it takes a look.
    std::shared_ptr<const TypeOfData> ToldByStorage(const std::shared_ptr<arrow::DataType>& stored) const;
    uint64_t Generation() const;  // changes with the list

private:
    TypesOfData();
    void Change(std::string_view id, const std::function<void(TypeOfData&)>& change);

    mutable std::shared_mutex mutex_;
    std::vector<std::shared_ptr<const TypeOfData>> types_;
    uint64_t generation_ = 1;
};

struct TypeChoice {
    std::shared_ptr<const TypeOfData> type;
    TypeGuess guess;
};
// The types that can read the column, the most likely first (equal scores in
// the order of registration); empty when none can. A type whose `recognise`
// throws is left out.
std::vector<TypeChoice> TypesOfColumn(const ColumnSample& sample);
// What its cells hold, in the type's words (TypeOfData::describe), else its
// first example.
std::string DescribeColumn(const TypeOfData& type, const ColumnSample& sample);
// Why no type reads the column, and what to do.
std::string NoTypeReason(const ColumnSample& sample);

// "32 x 11", "32 x steps x 40": a batch of `rows` rows. `extents`: a row's
// axes; one that is 0 or not given is written as its word.
std::string BatchShapeText(const TypeOfData& type, size_t rows, std::span<const size_t> extents = {});
// A stored type's name in graph files ("int32") and back; false for another word.
const char* StoredTypeId(DataType dtype);
bool StoredTypeFromId(std::string_view id, DataType& dtype);

// --- For the entries, built in or a plugin's -----------------------------

// A guess for a type whose cells name files: kEveryCell when at least 9 of 10
// cells end in one of its extensions (`is_extension` gets ".ply"), with a
// warning when none of the few files looked for is there. `files`: "sound files".
TypeGuess GuessByExtension(const ColumnSample& sample, const std::function<bool(std::string_view)>& is_extension,
                           const std::string& files);
// "wavs/u000.wav: sound files, all 8 looked for are there".
std::string DescribeFiles(const ColumnSample& sample, const std::string& files);

// A cell that is one plain number ("3", "-0.5", "1e-3", spaces around it
// allowed): not a hexadecimal one, "nan" or "inf".
bool ParseNumberCell(std::string_view cell, double& value);
// A cell without the spaces around it.
std::string_view TrimmedCell(std::string_view cell);
// The numbers of a cell that holds a list: separated by spaces, commas or
// semicolons, with or without brackets around them. False when a part is not a
// number; an empty cell or "[]" is an empty list. `numbers` is cleared first.
bool ParseNumberList(std::string_view cell, std::vector<double>& numbers);

}  // namespace cyxwiz
