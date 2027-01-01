#include "data_types.h"

#include "arrow_number.h"
#include "audio_formats.h"
#include "count_text.h"
#include "counted_list_reader.h"
#include "data_parts.h"
#include "datasets/class_order.h"
#include "image_formats.h"
#include "label_column_resolver.h"
#include "missing_values.h"
#include "paired_columns.h"
#include "paired_speech_text.h"
#include "part_reader.h"
#include "path_text.h"

#include <cyxwiz/portable_random.h>

#include <arrow/api.h>
#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <mutex>
#include <random>
#include <unordered_set>
#include <utility>

namespace cyxwiz {

namespace {

constexpr size_t kFilesLookedFor = 8;
constexpr size_t kWordsOfACell = 40;  // characters of a cell on the screen
constexpr size_t kFoldersLookedIn = 16;       // of those in the folder of the files
constexpr size_t kEntriesLookedAt = 4096;     // of that folder, to find them

bool IsWhole(double value) { return std::isfinite(value) && std::trunc(value) == value; }

bool HoldsText(const arrow::DataType& stored) {
    if (stored.id() == arrow::Type::DICTIONARY)
        return IsTextArrowType(static_cast<const arrow::DictionaryType&>(stored).value_type()->id());
    return IsTextArrowType(stored.id());
}

bool HoldsNumberLists(const arrow::DataType& stored) {
    switch (stored.id()) {
        case arrow::Type::LIST:
        case arrow::Type::LARGE_LIST:
        case arrow::Type::FIXED_SIZE_LIST:
            return IsNumericBatchFeatureType(static_cast<const arrow::BaseListType&>(stored).value_type());
        default:
            return false;
    }
}

std::string NumberText(double value) {
    return IsWhole(value) && std::fabs(value) < 9.0e15 ? std::to_string(static_cast<int64_t>(value))
                                                       : fmt::format("{:.6g}", value);
}

// The first `bytes` of a text, not cut inside a character.
std::string_view FirstBytes(std::string_view text, size_t bytes) {
    if (text.size() <= bytes) return text;
    while (bytes > 0 && (static_cast<unsigned char>(text[bytes]) & 0xC0) == 0x80) --bytes;
    return text.substr(0, bytes);
}

// A cell as one short line.
std::string CellWords(std::string_view text) {
    size_t end = 0, characters = 0;
    while (end < text.size() && characters < kWordsOfACell) {
        do ++end;
        while (end < text.size() && (static_cast<unsigned char>(text[end]) & 0xC0) == 0x80);
        ++characters;
    }
    std::string line(text.substr(0, end));
    for (char& c : line)
        if (static_cast<unsigned char>(c) < 0x20) c = ' ';
    return end < text.size() ? line + "..." : line;
}

std::string LowerExtension(std::string_view path) {
    const size_t dot = path.find_last_of('.');
    const size_t slash = path.find_last_of("/\\");
    if (dot == std::string_view::npos || (slash != std::string_view::npos && dot < slash)) return {};
    std::string extension(path.substr(dot, 16));
    for (char& c : extension) c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    return extension;
}

std::string Values(size_t count) { return CountText(count) + (count == 1 ? " value" : " different values"); }

std::string InTheRows(const ColumnSample& s) {
    return s.AllRows() ? " in " + CountText(s.rows) + (s.rows == 1 ? " row" : " rows")
                       : " in the " + CountText(s.looked_at) + " rows looked at";
}

std::string Range(size_t least, size_t most, const std::string& unit) {
    return (least == most ? CountText(least) : CountText(least) + " to " + CountText(most)) + " " + unit;
}

const char* const kNoCells = "every cell is empty";

// --- Reading the sample ---

void AddExample(ColumnSample& s, std::string example) {
    if (s.examples.size() < 3 && std::find(s.examples.begin(), s.examples.end(), example) == s.examples.end())
        s.examples.push_back(std::move(example));
}

void AddText(ColumnSample& s, std::string_view cell) {
    if (cell.empty()) {
        ++s.missing;
        return;
    }
    s.texts.push_back(FirstBytes(cell, ColumnSample::kCellBytes));
    if (s.examples.size() < 3) AddExample(s, CellWords(s.texts.back()));
}

void AddNumber(ColumnSample& s, double value) {
    if (std::isnan(value)) {
        ++s.missing;
        return;
    }
    s.numbers.push_back(value);
    if (s.examples.size() < 3) AddExample(s, NumberText(value));
}

void AddList(ColumnSample& s, const arrow::Array& values, int64_t from, int64_t length) {
    const size_t numbers = static_cast<size_t>(length);
    s.shortest_list = s.facts.non_null == 0 ? numbers : std::min(s.shortest_list, numbers);
    s.longest_list = std::max(s.longest_list, numbers);
    ++s.facts.non_null;
    if (s.examples.size() >= 3) return;
    std::string text;
    for (int64_t i = 0; i < length && text.size() < kWordsOfACell; ++i)
        text += (i ? " " : "") + NumberText(ArrowNumberAt(values, from + i));
    AddExample(s, CellWords(text));
}

void AddCell(ColumnSample& s, const arrow::Array& chunk, int64_t i) {
    if (chunk.IsNull(i)) {
        ++s.missing;
        return;
    }
    switch (chunk.type_id()) {
        case arrow::Type::STRING: return AddText(s, static_cast<const arrow::StringArray&>(chunk).GetView(i));
        case arrow::Type::LARGE_STRING: return AddText(s, static_cast<const arrow::LargeStringArray&>(chunk).GetView(i));
        case arrow::Type::DICTIONARY: {
            const auto& names = static_cast<const arrow::DictionaryArray&>(chunk);
            return AddCell(s, *names.dictionary(), names.GetValueIndex(i));
        }
        case arrow::Type::LIST: {
            const auto& lists = static_cast<const arrow::ListArray&>(chunk);
            return AddList(s, *lists.values(), lists.value_offset(i), lists.value_length(i));
        }
        case arrow::Type::LARGE_LIST: {
            const auto& lists = static_cast<const arrow::LargeListArray&>(chunk);
            return AddList(s, *lists.values(), lists.value_offset(i), lists.value_length(i));
        }
        case arrow::Type::FIXED_SIZE_LIST: {
            const auto& lists = static_cast<const arrow::FixedSizeListArray&>(chunk);
            return AddList(s, *lists.values(), lists.value_offset(i), lists.value_length(i));
        }
        case arrow::Type::BOOL:
        default:
            if (chunk.type_id() == arrow::Type::BOOL || IsArrowNumber(chunk.type_id())) return AddNumber(s, ArrowNumberAt(chunk, i));
            ++s.facts.non_null;
            if (s.examples.size() < 3) {
                const auto scalar = chunk.GetScalar(i);
                if (scalar.ok()) AddExample(s, CellWords((*scalar)->ToString()));
            }
    }
}

// The rows ascending: one walk over the chunks.
void ReadCells(ColumnSample& s, const arrow::ChunkedArray& column, std::span<const int64_t> rows) {
    int chunk = 0;
    int64_t start = 0;
    for (const int64_t row : rows) {
        if (row >= column.length()) break;
        while (row - start >= column.chunk(chunk)->length()) start += column.chunk(chunk++)->length();
        AddCell(s, *column.chunk(chunk), row - start);
        ++s.looked_at;
    }
}

ColumnFacts::Type FactsType(const arrow::DataType& stored) {
    if (HoldsText(stored)) return ColumnFacts::Type::Text;
    if (stored.id() == arrow::Type::BOOL) return ColumnFacts::Type::Boolean;
    if (arrow::is_temporal(stored.id())) return ColumnFacts::Type::Temporal;
    if (IsArrowNumber(stored.id()))
        return arrow::is_floating(stored.id()) ? ColumnFacts::Type::Float : ColumnFacts::Type::Integer;
    return ColumnFacts::Type::Other;
}

void FillFacts(ColumnSample& s) {
    ColumnFacts& facts = s.facts;
    facts.name = s.name;
    facts.type = FactsType(*s.stored);
    facts.rows = s.looked_at;
    facts.distinct_exact = s.AllRows();
    if (!s.texts.empty()) {
        facts.non_null = s.texts.size();
        std::unordered_set<std::string_view> different;
        different.reserve(s.texts.size());
        size_t characters = 0, dates = 0, paths = 0;
        for (const std::string_view text : s.texts) {
            different.insert(text);
            characters += SpeechCharacterCount(text);
            if (text.size() < kWordsOfACell && LooksLikeDate(std::string(text))) ++dates;
            if (image_formats::IsImagePath(text) || audio_formats::IsAudioPath(text)) ++paths;
        }
        const double cells = static_cast<double>(s.texts.size());
        facts.distinct = different.size();
        facts.avg_length = static_cast<double>(characters) / cells;
        facts.date_share = static_cast<double>(dates) / cells;
        facts.path_share = static_cast<double>(paths) / cells;
    } else if (!s.numbers.empty()) {
        facts.non_null = s.numbers.size();
        std::vector<double> sorted = s.numbers;
        std::sort(sorted.begin(), sorted.end());
        facts.distinct = static_cast<size_t>(std::unique(sorted.begin(), sorted.end()) - sorted.begin());
    }
}

// --- What the cells say ---

// The role by the values alone (InferRole reads the name too).
ColumnRole RoleOfValues(const ColumnSample& s) {
    ColumnFacts facts = s.facts;
    facts.name = "value";
    if (facts.type == ColumnFacts::Type::Float && std::all_of(s.numbers.begin(), s.numbers.end(), IsWhole))
        facts.type = ColumnFacts::Type::Integer;
    return InferRole(facts);
}

// Enough for names of things; a label's classes may be told from a few rows.
bool Repeats(const ColumnSample& s) {
    return s.label ? s.facts.distinct * 4 <= s.facts.non_null * 3 : s.facts.distinct * 2 <= s.facts.non_null;
}

// Whole numbers that repeat and look like names of things: few of them, or a
// column named or chosen as one that holds classes or ids.
bool WholeNumbersThatName(const ColumnSample& s) {
    if (s.numbers.empty() || !std::all_of(s.numbers.begin(), s.numbers.end(), IsWhole)) return false;
    if (!Repeats(s)) return false;
    if (RoleOfValues(s) == ColumnRole::Category || LooksLikeLabelColumnName(s.name) || IdColumnName(s.name)) return true;
    if (!s.label) return false;
    // 0..K-1 or 1..K, every one there: class numbers, however many.
    const auto [low, high] = std::minmax_element(s.numbers.begin(), s.numbers.end());
    return (*low == 0.0 || *low == 1.0) && *high - *low + 1.0 == static_cast<double>(s.facts.distinct);
}

// "007", "00501": a code written in digits, not an amount.
bool IsDigitCode(std::string_view cell) {
    cell = TrimmedCell(cell);
    if (!cell.empty() && (cell.front() == '-' || cell.front() == '+')) cell.remove_prefix(1);
    const auto digit = [&cell](size_t i) { return i < cell.size() && cell[i] >= '0' && cell[i] <= '9'; };
    return cell.size() > 15 ? cell.find_first_not_of("0123456789") == std::string_view::npos
                            : digit(0) && cell[0] == '0' && digit(1);
}

struct NumberCells {
    size_t numbers = 0;
    std::string_view code, other;  // the first of each
};
NumberCells LookForNumbers(const ColumnSample& s) {
    NumberCells found;
    double value = 0.0;
    for (const std::string_view cell : s.texts) {
        if (ParseNumberCell(cell, value)) {
            ++found.numbers;
            if (found.code.empty() && IsDigitCode(cell)) found.code = cell;
        } else if (found.other.empty()) {
            found.other = cell;
        }
    }
    return found;
}

// The cell as a list of numbers can be read from it: of one cut short, up to
// the last number that is whole.
std::string_view ListCell(std::string_view cell) {
    if (cell.size() + 4 <= ColumnSample::kCellBytes) return cell;
    cell = cell.substr(0, cell.find_last_of(" ,;"));
    while (!cell.empty() && (cell.back() == ' ' || cell.back() == ',' || cell.back() == ';')) cell.remove_suffix(1);
    if (!cell.empty() && (cell.front() == '[' || cell.front() == '(')) cell.remove_prefix(1);
    return cell;
}

// One number may stand in the cell: a decimal comma ("3,14") or commas between
// the thousands ("1,234,567.5").
bool MayBeOneNumber(std::string_view cell) {
    cell = TrimmedCell(cell);
    if (cell.find_first_not_of("+-0123456789,.") != std::string_view::npos) return false;
    const size_t comma = cell.find(',');
    if (comma == std::string_view::npos) return true;
    const size_t last = cell.rfind(','), point = cell.find('.', last);
    if (comma == last && point == std::string_view::npos) return true;
    const std::string_view thousands = cell.substr(0, point);
    for (size_t at = comma; at < thousands.size(); at += 4)
        if (thousands[at] != ',' || at + 4 > thousands.size() || thousands.substr(at + 1, 3).find_first_of(",.") != std::string_view::npos) return false;
    return true;
}

struct FilesFound {
    size_t looked_for = 0, found = 0;
};
FilesFound LookForFiles(const ColumnSample& s) {
    FilesFound files;
    const size_t step = std::max<size_t>(1, s.texts.size() / kFilesLookedFor);
    const std::filesystem::path folder = PathFromText(s.folder);
    for (size_t i = 0; i < s.texts.size() && files.looked_for < kFilesLookedFor; i += step) {
        const std::string_view cell = TrimmedCell(s.texts[i]);
        // A share on another machine is not asked only to look at a column, and
        // a name that is not UTF-8 may be none this system can write.
        if ((cell.size() > 1 && (cell[0] == '\\' || cell[0] == '/') && cell[0] == cell[1]) || !IsUtf8(cell)) continue;
        const std::filesystem::path file = PathFromText(std::string(cell));
        if (s.folder.empty() && !file.is_absolute()) continue;
        std::error_code error;
        ++files.looked_for;
        if (std::filesystem::is_regular_file(folder / file, error)) ++files.found;
    }
    return files;
}

// --- The built-in types ---

TypeGuess GuessNumbers(const ColumnSample& s) {
    const arrow::DataType& stored = *s.stored;
    if (IsNumericBatchFeatureType(s.stored)) {
        const bool names = WholeNumbersThatName(s);
        TypeGuess guess{s.label && names ? type_score::kLikely : type_score::kStored, "stored as numbers", {}};
        ColumnFacts facts = s.facts;
        facts.distinct_exact = true;  // of the rows looked at
        if (s.Present() == 0 && s.looked_at > 0) {
            guess.warning = kNoCells;
        } else if (!s.label && facts.non_null > 1 && facts.distinct == facts.non_null && InferRole(facts) == ColumnRole::Id) {
            guess.warning = "a different number in every row, like a row number or an id: turn it off unless its size means something";
        } else if (!s.label && names && (IdColumnName(s.name) || LooksLikeLabelColumnName(s.name))) {
            guess.warning = Values(facts.distinct) + " that repeat: if a number names something (a speaker, a class), choose Category";
        }
        return guess;
    }
    if (stored.id() == arrow::Type::BOOL) return {type_score::kPossible, "true is read as 1, false as 0", {}};
    if (!HoldsText(stored) || s.texts.empty()) return {};
    const NumberCells cells = LookForNumbers(s);
    if (cells.numbers < s.texts.size()) return {};
    if (!cells.code.empty())
        return {type_score::kPossible, "every cell is digits, and " + CellWords(cells.code) + " is a code, not an amount", {}};
    return {type_score::kEveryCell, "every cell is a number, stored as text", {}};
}

std::string DescribeNumbers(const ColumnSample& s) {
    if (s.numbers.empty()) return {};
    const auto [low, high] = std::minmax_element(s.numbers.begin(), s.numbers.end());
    return *low == *high ? "always " + NumberText(*low) : NumberText(*low) + " to " + NumberText(*high);
}

TypeGuess GuessCategory(const ColumnSample& s) {
    const arrow::DataType& stored = *s.stored;
    if (stored.id() == arrow::Type::BOOL) return {type_score::kStored, "stored as true or false", {}};
    if (stored.id() == arrow::Type::DICTIONARY && HoldsText(stored)) return {type_score::kStored, "stored as a list of names", {}};
    const bool number = IsNumericBatchFeatureType(s.stored);
    if (!number && !HoldsText(stored)) return {};
    if (s.Present() == 0) return {type_score::kPossible, s.looked_at > 0 ? kNoCells : "no rows to look at", {}};
    if (number && !std::all_of(s.numbers.begin(), s.numbers.end(), IsWhole)) return {};
    const std::string values = Values(s.facts.distinct) + InTheRows(s);
    const bool few = number ? WholeNumbersThatName(s)
                            : RoleOfValues(s) == ColumnRole::Category || (s.label && Repeats(s) && s.facts.avg_length < 40.0);
    if (few) return {s.label ? type_score::kStored : type_score::kLikely, s.label ? "the label, with " + values : values, {}};
    return {type_score::kPossible, values, {}};
}

std::string DescribeCategory(const ColumnSample& s) {
    std::vector<std::string> values;
    if (!s.texts.empty()) {
        std::unordered_set<std::string_view> different(s.texts.begin(), s.texts.end());
        for (const std::string_view text : different) values.push_back(CellWords(text));
        SortClassNames(values);
    } else {
        std::vector<double> sorted = s.numbers;
        std::sort(sorted.begin(), sorted.end());
        sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
        for (const double value : sorted)
            values.push_back(s.stored->id() == arrow::Type::BOOL ? (value != 0.0 ? "true" : "false") : NumberText(value));
    }
    std::string line;
    for (size_t i = 0; i < values.size() && i < 4; ++i) line += (i ? ", " : "") + values[i];
    return values.size() > 4 ? line + ", ... (" + CountText(values.size()) + (s.AllRows() ? ")" : " or more)") : line;
}

TypeGuess GuessText(const ColumnSample& s) {
    if (!HoldsText(*s.stored)) return {};
    if (s.stored->id() == arrow::Type::DICTIONARY) return {type_score::kPossible, "its names can be read as texts", {}};
    TypeGuess guess{type_score::kAnyCell, "stored as text", {}};
    if (s.Present() == 0) {
        if (s.looked_at > 0) guess.warning = kNoCells;
        return guess;
    }
    const NumberCells cells = LookForNumbers(s);
    if (s.facts.date_share >= 0.9) {
        guess.reason = "dates, stored as text";
        guess.warning = "no type of data reads a date: a SQL step can make numbers of it (the year, the weekday)";
    } else if (cells.numbers < s.texts.size() && cells.numbers * 2 > s.texts.size()) {
        guess.warning = "most cells are numbers, and '" + CellWords(cells.other) +
                        "' is not: replace or remove such cells with a step to read the column as Numbers";
    } else if (s.facts.avg_length >= 40.0) {
        guess.reason = "long texts";
    } else if (s.facts.distinct == s.facts.non_null && s.facts.non_null > 1) {
        guess.reason = "a different text in every row";
        if (IdColumnName(s.name)) guess.warning = "a different text in every row, like an id: turn it off unless its letters mean something";
    }
    return guess;
}

std::string DescribeText(const ColumnSample& s) {
    if (s.texts.empty()) return {};
    size_t least = SpeechCharacterCount(s.texts.front()), most = least;
    bool cut = false;
    for (const std::string_view text : s.texts) {
        const size_t characters = SpeechCharacterCount(text);
        least = std::min(least, characters);
        most = std::max(most, characters);
        cut = cut || text.size() + 4 > ColumnSample::kCellBytes;
    }
    return CellWords(s.texts.front()) + ": " + Range(least, most, cut ? "characters or more" : most == 1 ? "character" : "characters");
}

TypeGuess GuessNumberList(const ColumnSample& s) {
    if (HoldsNumberLists(*s.stored)) return {type_score::kStored, "stored as lists of numbers", s.Present() == 0 && s.looked_at > 0 ? kNoCells : ""};
    if (!HoldsText(*s.stored) || s.texts.empty()) return {};
    std::vector<double> numbers;
    size_t longest = 0;
    bool one_number = true;
    for (const std::string_view text : s.texts) {
        const std::string_view cell = ListCell(text);
        if (!ParseNumberList(cell, numbers)) return {};
        longest = std::max(longest, numbers.size());
        one_number = one_number && MayBeOneNumber(cell);
    }
    if (longest < 2) return {type_score::kPossible, "one number in every cell", {}};
    if (one_number)
        return {type_score::kPossible, "every cell may be one number, such as " + CellWords(s.texts.front()) + " with its commas", {}};
    return {type_score::kEveryCell, "several numbers in one cell", {}};
}

std::string DescribeNumberList(const ColumnSample& s) {
    size_t least = s.shortest_list, most = s.longest_list;
    if (!s.texts.empty()) {
        std::vector<double> numbers;
        least = SIZE_MAX;
        for (const std::string_view cell : s.texts) {
            ParseNumberList(ListCell(cell), numbers);
            least = std::min(least, numbers.size());
            most = std::max(most, numbers.size());
        }
    }
    return s.examples.empty() ? std::string() : s.examples.front() + ": " + Range(least, most, most == 1 ? "number" : "numbers");
}

// The sound files that cells without an extension name ("LJ001-0001"), in the
// folder of the files or in one of its own folders. Only a look: the reader
// finds them deeper too (AudioFileFinder).
struct SoundsFound {
    size_t looked_for = 0, found = 0;
    std::string extension, folder;  // of the first one found
};
SoundsFound LookForSounds(const ColumnSample& s) {
    SoundsFound sounds;
    if (s.folder.empty()) return sounds;
    const std::filesystem::path folder = PathFromText(s.folder);
    std::vector<std::filesystem::path> folders = {folder};
    std::error_code error;
    size_t entries = 0;
    for (std::filesystem::directory_iterator at(folder, error), end; !error && at != end && folders.size() <= kFoldersLookedIn && entries < kEntriesLookedAt;
         at.increment(error), ++entries) {
        std::error_code unreadable;
        if (at->is_directory(unreadable)) folders.push_back(at->path());
    }
    std::array<std::string_view, audio_formats::kFormats.size()> extensions;
    std::transform(audio_formats::kFormats.begin(), audio_formats::kFormats.end(), extensions.begin(), [](const auto& format) { return format.extension; });
    const size_t step = std::max<size_t>(1, s.texts.size() / kFilesLookedFor);
    for (size_t i = 0; i < s.texts.size() && sounds.looked_for < kFilesLookedFor; i += step) {
        const std::string_view cell = TrimmedCell(s.texts[i]);
        if (!IsUtf8(cell)) continue;
        const auto there = [&] {
            for (size_t f = 0; f < folders.size(); ++f)
                for (size_t e = 0; e < extensions.size(); ++e) {
                    std::filesystem::path file = folders[f] / PathFromText(std::string(cell));
                    file += std::string(extensions[e]);
                    std::error_code missing;
                    if (!std::filesystem::is_regular_file(file, missing)) continue;
                    // The next ones are most likely beside it.
                    std::swap(folders[0], folders[f]);
                    std::swap(extensions[0], extensions[e]);
                    return true;
                }
            return false;
        };
        ++sounds.looked_for;
        if (there()) ++sounds.found;
        else if (sounds.found == 0 && sounds.looked_for == 2) break;
    }
    if (sounds.found > 0) {
        sounds.extension = extensions[0];
        if (folders[0] != folder) sounds.folder = PathText(folders[0].filename());
    }
    return sounds;
}

// What names of sound files without their extension may be: one short cell a
// row that a file can be called, and few of them twice.
bool MayNameFiles(const ColumnSample& s) {
    return !s.label && HoldsText(*s.stored) && !s.texts.empty() && !Repeats(s) && std::all_of(s.texts.begin(), s.texts.end(), [](std::string_view cell) {
        cell = TrimmedCell(cell);
        return !cell.empty() && cell.size() <= 200 && cell.front() != '/' && cell.front() != '\\' && cell.find_first_of("<>:\"|?*\n\r\t") == std::string_view::npos &&
               !image_formats::IsImagePath(cell);
    });
}

TypeGuess GuessSoundNames(const ColumnSample& s) {
    if (!MayNameFiles(s)) return {};
    const SoundsFound sounds = LookForSounds(s);
    if (sounds.found > 0) {
        TypeGuess guess{sounds.found == sounds.looked_for ? type_score::kEveryCell : type_score::kLikely,
                        "the cells name sound files without their extension (" + sounds.extension + (sounds.folder.empty() ? "" : ", in '" + sounds.folder + "'") + ")", {}};
        if (!audio_formats::IsReadExtension(sounds.extension))
            guess.warning = "the Engine does not read " + sounds.extension + " files: convert them (" + audio_formats::ReadFormatsText() + " are read)";
        return guess;
    }
    // An id a row may name files that lie deeper in the folder.
    const bool ids = !s.folder.empty() && s.facts.distinct == s.facts.non_null && s.facts.non_null > 1 &&
                     std::all_of(s.texts.begin(), s.texts.end(), [](std::string_view cell) { return TrimmedCell(cell).find(' ') == std::string_view::npos; });
    if (!ids || LookForNumbers(s).numbers == s.texts.size()) return {};
    return {type_score::kPossible, "a different name in every row, which may be files without their extension",
            sounds.looked_for > 0 ? "no sound file of these names is in the folder of the files or in a folder of it" : ""};
}

std::string DescribeSound(const ColumnSample& s) {
    if (GuessByExtension(s, audio_formats::IsAudioExtension, "sound files").score > 0.0 || !MayNameFiles(s)) return DescribeFiles(s, "sound files");
    const SoundsFound sounds = LookForSounds(s);
    return s.examples.front() + ": " + (sounds.found > 0 ? sounds.extension + " files" : "sound files") +
           (sounds.looked_for == 0              ? std::string()
            : sounds.found == sounds.looked_for ? ", all " + std::to_string(sounds.found) + " looked for are there"
                                                : ", " + std::to_string(sounds.found) + " of " + std::to_string(sounds.looked_for) + " looked for are there");
}

TypeGuess GuessSound(const ColumnSample& s) {
    TypeGuess guess = GuessByExtension(s, audio_formats::IsAudioExtension, "sound files");
    if (guess.score == 0.0) return GuessSoundNames(s);
    for (const std::string_view cell : s.texts) {
        const std::string extension = LowerExtension(TrimmedCell(cell));
        if (!audio_formats::IsAudioExtension(extension) || audio_formats::IsReadExtension(extension)) continue;
        guess.warning = "the Engine does not read " + extension + " files: convert them (" + audio_formats::ReadFormatsText() + " are read)";
        break;
    }
    return guess;
}

std::vector<TypeOfData> BuiltInTypes() {
    using Join = TypeOfData::Join;
    using Preview = TypeOfData::Preview;
    std::vector<TypeOfData> types(6);

    TypeOfData& numbers = types[0];
    numbers.id = kNumbersType;
    numbers.word = "Numbers";
    numbers.how_found = "every cell is a number; the number columns share one pin";
    numbers.recognise = GuessNumbers;
    numbers.describe = DescribeNumbers;
    numbers.told_by_storage = IsNumericBatchFeatureType;
    numbers.columns_together = true;
    numbers.axes = {"columns"};
    numbers.stored_as = {DataType::Float32};
    numbers.make_reader = MakeNumbersReader;

    TypeOfData& category = types[1];
    category.id = kCategoryType;
    category.word = "Category";
    category.how_found = "few different values";
    category.recognise = GuessCategory;
    category.describe = DescribeCategory;
    category.told_by_storage = [](const std::shared_ptr<arrow::DataType>& stored) {
        return stored->id() == arrow::Type::BOOL || (stored->id() == arrow::Type::DICTIONARY && HoldsText(*stored));
    };
    category.stored_as = {DataType::Int64, DataType::Int32};
    category.make_reader = MakeCategoryReader;

    TypeOfData& text = types[2];
    text.id = kTextType;
    text.word = "Text";
    text.how_found = "everything else that is written in letters";
    text.recognise = GuessText;
    text.describe = DescribeText;
    text.as_written = true;
    text.join = Join::Fill;
    text.axes = {"tokens"};
    text.stored_as = {DataType::Int64, DataType::Int32};
    text.shorter_rows = {{"batch", "filled up to the longest", false, false}, {"set", "filled up to the longest of the set", false, true}};
    text.cut_unit = "tokens";
    text.preview = Preview::Text;
    text.make_reader = MakeTextReader;

    TypeOfData& list = types[3];
    list.id = kNumberListType;
    list.word = "Number list";
    list.how_found = "several numbers in one cell";
    list.recognise = GuessNumberList;
    list.describe = DescribeNumberList;
    list.told_by_storage = [](const std::shared_ptr<arrow::DataType>& stored) { return HoldsNumberLists(*stored); };
    list.join = Join::Fill;
    list.axes = {"numbers"};
    list.stored_as = {DataType::Float32, DataType::Int32, DataType::Int64};
    list.shorter_rows = {{"zero", "filled up with 0", false, false},
                         {"last", "filled up with their last number", true, false},
                         {"set", "filled up with 0, to the longest of the set", false, true}};
    list.cut_unit = "numbers";
    list.make_reader = [](const PartSource& source) {
        const auto counted = source.reading.find(kCountedInReading);
        return counted == source.reading.end() || counted->second.empty() ? MakeNumberListReader(source) : MakeCountedListReader(source);
    };

    TypeOfData& picture = types[4];
    picture.id = kPictureType;
    picture.word = "Picture";
    picture.how_found = "the cells name picture files";
    picture.recognise = [](const ColumnSample& s) { return GuessByExtension(s, image_formats::IsImageExtension, "picture files"); };
    picture.describe = [](const ColumnSample& s) { return DescribeFiles(s, "picture files"); };
    picture.as_written = true;
    picture.axes = {"height", "width", "channels"};
    picture.stored_as = {DataType::Float32};
    picture.preview = Preview::Picture;
    // Its reader decodes files and is the Engine's (TypesOfData::SetReader).

    TypeOfData& sound = types[5];
    sound.id = kSoundType;
    sound.word = "Sound";
    sound.how_found = "the cells name sound files";
    sound.recognise = GuessSound;
    sound.describe = DescribeSound;
    sound.as_written = true;
    sound.join = Join::Fill;
    sound.axes = {"steps", "bands"};
    sound.stored_as = {DataType::Float32};
    sound.shorter_rows = {{"batch", "filled up to the longest", false, false}};
    sound.cut_unit = "steps";
    sound.preview = Preview::Sound;
    // Its reader decodes files too.
    return types;
}

bool IsTypeId(std::string_view id) {
    return !id.empty() && id.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-.") == std::string_view::npos;
}

struct StoredTypeWord {
    DataType dtype;
    const char* id;
};
constexpr std::array<StoredTypeWord, 5> kStoredTypes = {{{DataType::Float32, "float32"},
                                                         {DataType::Float64, "float64"},
                                                         {DataType::Int32, "int32"},
                                                         {DataType::Int64, "int64"},
                                                         {DataType::UInt8, "uint8"}}};

}  // namespace

std::string_view TrimmedCell(std::string_view cell) {
    const auto space = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    while (!cell.empty() && space(cell.front())) cell.remove_prefix(1);
    while (!cell.empty() && space(cell.back())) cell.remove_suffix(1);
    return cell;
}

std::vector<int64_t> SampleRowsOf(size_t rows) {
    const size_t count = std::min(rows, ColumnSample::kSampleRows);
    std::vector<int64_t> chosen(count);
    std::mt19937 rng(20260222u);
    for (size_t i = 0; i < count; ++i) {
        const uint64_t from = static_cast<uint64_t>(i) * rows / count, to = static_cast<uint64_t>(i + 1) * rows / count;
        chosen[i] = static_cast<int64_t>(from + (to - from > 1 ? portable::Below(rng, to - from) : 0));
    }
    return chosen;
}

ColumnSample SampleColumn(const std::string& name, const std::shared_ptr<arrow::ChunkedArray>& column,
                          std::span<const int64_t> rows, const ColumnSampleOptions& options) {
    ColumnSample sample;
    sample.name = name;
    sample.stored = column->type();
    sample.label = !options.label.empty() && options.label == name;
    sample.rows = std::max(options.rows_in_all, static_cast<size_t>(column->length()));
    sample.folder = options.folder;
    sample.column = column;
    ReadCells(sample, *column, rows);
    FillFacts(sample);
    return sample;
}

std::vector<ColumnSample> SampleColumns(const arrow::Table& table, const ColumnSampleOptions& options) {
    const std::vector<int64_t> rows = SampleRowsOf(static_cast<size_t>(table.num_rows()));
    std::vector<ColumnSample> samples;
    samples.reserve(static_cast<size_t>(table.num_columns()));
    for (int i = 0; i < table.num_columns(); ++i)
        samples.push_back(SampleColumn(table.schema()->field(i)->name(), table.column(i), rows, options));
    return samples;
}

const ShorterRows* TypeOfData::FindShorterRows(std::string_view fill) const {
    if (fill.empty()) return shorter_rows.empty() ? nullptr : &shorter_rows.front();
    const auto found = std::find_if(shorter_rows.begin(), shorter_rows.end(), [&](const ShorterRows& r) { return r.id == fill; });
    return found == shorter_rows.end() ? nullptr : &*found;
}

TypesOfData& TypesOfData::Instance() {
    static TypesOfData types;
    return types;
}

TypesOfData::TypesOfData() {
    for (TypeOfData& type : BuiltInTypes()) types_.push_back(std::make_shared<const TypeOfData>(std::move(type)));
}

bool TypesOfData::Register(TypeOfData type, std::string* error) {
    const auto refuse = [&](const std::string& why) {
        if (error) *error = "The type of data '" + (type.id.empty() ? type.word : type.id) + "' " + why;
        return false;
    };
    if (!IsTypeId(type.id)) return refuse("needs an id of lower case letters, digits, '_', '-' or '.'");
    if (type.word.empty()) return refuse("needs a word for the screen");
    if (!type.recognise) return refuse("needs a function that recognises its columns");
    if (type.stored_as.empty()) return refuse("needs the tensor type its values are stored as");
    if (type.join == TypeOfData::Join::Fill && (type.axes.empty() || type.shorter_rows.empty()))
        return refuse("fills up shorter rows, so it needs its axes and a way to fill them");
    if (!std::all_of(type.shorter_rows.begin(), type.shorter_rows.end(), [](const ShorterRows& r) { return IsTypeId(r.id); }))
        return refuse("needs an id of the same letters for each way to fill shorter rows");
    auto entry = std::make_shared<const TypeOfData>(std::move(type));
    std::unique_lock lock(mutex_);
    const auto same = std::find_if(types_.begin(), types_.end(), [&](const auto& t) { return t->id == entry->id; });
    if (same != types_.end()) {
        if (error)
            *error = "The type of data '" + entry->id + "' is there already" +
                     ((*same)->provider.empty() ? ", built in" : ", from " + (*same)->provider);
        return false;
    }
    types_.push_back(std::move(entry));
    ++generation_;
    return true;
}

void TypesOfData::SetReader(std::string_view id, std::function<std::unique_ptr<PartReader>(const PartSource&)> make_reader) {
    Change(id, [&](TypeOfData& type) { type.make_reader = std::move(make_reader); });
}

void TypesOfData::SetCheck(std::string_view id, std::function<void(const ColumnToCheck&, std::vector<bool>&, ColumnCheck&)> check) {
    Change(id, [&](TypeOfData& type) { type.check = std::move(check); });
}

void TypesOfData::Change(std::string_view id, const std::function<void(TypeOfData&)>& change) {
    std::unique_lock lock(mutex_);
    for (auto& type : types_) {
        if (type->id != id) continue;
        auto entry = std::make_shared<TypeOfData>(*type);
        change(*entry);
        type = std::move(entry);
        ++generation_;
        return;
    }
}

size_t TypesOfData::RemoveByProvider(const std::string& provider) {
    if (provider.empty()) return 0;  // the built-in ones stay
    std::unique_lock lock(mutex_);
    const size_t removed = std::erase_if(types_, [&](const auto& type) { return type->provider == provider; });
    if (removed > 0) ++generation_;
    return removed;
}

std::shared_ptr<const TypeOfData> TypesOfData::Find(std::string_view id) const {
    std::shared_lock lock(mutex_);
    for (const auto& type : types_)
        if (type->id == id) return type;
    return nullptr;
}

std::vector<std::shared_ptr<const TypeOfData>> TypesOfData::All() const {
    std::shared_lock lock(mutex_);
    return types_;
}

std::shared_ptr<const TypeOfData> TypesOfData::ToldByStorage(const std::shared_ptr<arrow::DataType>& stored) const {
    for (const auto& type : All()) {  // called without the lock: a plugin's function may ask the list
        try {
            if (type->told_by_storage && type->told_by_storage(stored)) return type;
        } catch (const std::exception&) {
        }
    }
    return nullptr;
}

uint64_t TypesOfData::Generation() const {
    std::shared_lock lock(mutex_);
    return generation_;
}

std::vector<TypeChoice> TypesOfColumn(const ColumnSample& sample) {
    std::vector<TypeChoice> choices;
    for (const auto& type : TypesOfData::Instance().All()) {
        try {
            TypeGuess guess = type->recognise(sample);
            if (guess.score > 0.0) choices.push_back({type, std::move(guess)});
        } catch (const std::exception&) {
        }
    }
    std::stable_sort(choices.begin(), choices.end(),
                     [](const TypeChoice& a, const TypeChoice& b) { return a.guess.score > b.guess.score; });
    return choices;
}

std::string DescribeColumn(const TypeOfData& type, const ColumnSample& sample) {
    std::string words;
    try {
        if (type.describe) words = type.describe(sample);
    } catch (const std::exception&) {
    }
    return words.empty() && !sample.examples.empty() ? sample.examples.front() : words;
}

std::string NoTypeReason(const ColumnSample& sample) {
    if (sample.stored->id() == arrow::Type::NA || (sample.looked_at > 0 && sample.Present() == 0))
        return std::string(kNoCells) + ", so no type can be found";
    return "no type of data reads " + sample.stored->ToString() + ": make numbers or text of it with a SQL step";
}

std::string BatchShapeText(const TypeOfData& type, size_t rows, std::span<const size_t> extents) {
    std::string shape = std::to_string(rows);
    for (size_t axis = 0; axis < type.axes.size(); ++axis)
        shape += " x " + (axis < extents.size() && extents[axis] > 0 ? std::to_string(extents[axis]) : type.axes[axis]);
    return shape;
}

const char* StoredTypeId(DataType dtype) {
    for (const auto& stored : kStoredTypes)
        if (stored.dtype == dtype) return stored.id;
    return "";
}

bool StoredTypeFromId(std::string_view id, DataType& dtype) {
    for (const auto& stored : kStoredTypes) {
        if (id != stored.id) continue;
        dtype = stored.dtype;
        return true;
    }
    return false;
}

TypeGuess GuessByExtension(const ColumnSample& sample, const std::function<bool(std::string_view)>& is_extension,
                           const std::string& files) {
    if (sample.texts.empty()) return {};
    size_t named = 0;
    std::string first;
    for (const std::string_view cell : sample.texts) {
        std::string extension = LowerExtension(TrimmedCell(cell));
        if (extension.empty() || !is_extension(extension)) continue;
        if (named++ == 0) first = std::move(extension);
    }
    if (named * 10 < sample.texts.size() * 9) return {};
    TypeGuess guess{type_score::kEveryCell, (named == sample.texts.size() ? "every cell names " : "nearly every cell names ") + files + " (" + first + ")", {}};
    const FilesFound looked = LookForFiles(sample);
    if (looked.looked_for > 0 && looked.found == 0)
        guess.warning = "none of the " + std::to_string(looked.looked_for) + " files looked for is there: check the folder of the files";
    return guess;
}

std::string DescribeFiles(const ColumnSample& sample, const std::string& files) {
    if (sample.examples.empty()) return {};
    const FilesFound looked = LookForFiles(sample);
    const std::string line = sample.examples.front() + ": " + files;
    if (looked.looked_for == 0) return line;
    return line + (looked.found == looked.looked_for ? ", all " + std::to_string(looked.found) + " looked for are there"
                                                     : ", " + std::to_string(looked.found) + " of " +
                                                           std::to_string(looked.looked_for) + " looked for are there");
}

bool ParseNumberCell(std::string_view cell, double& value) {
    cell = TrimmedCell(cell);
    if (cell.empty() || cell.find_first_not_of("0123456789+-.eE") != std::string_view::npos) return false;
    return chartdata::ParseFinite(std::string(cell), &value);
}

bool ParseNumberList(std::string_view cell, std::vector<double>& numbers) {
    numbers.clear();
    cell = TrimmedCell(cell);
    if (!cell.empty() && (cell.front() == '[' || cell.front() == '(')) {
        if (cell.back() != (cell.front() == '[' ? ']' : ')') || cell.size() < 2) return false;
        cell = TrimmedCell(cell.substr(1, cell.size() - 2));
    }
    bool after_mark = false;  // a comma or semicolon waits for its next number
    while (!cell.empty()) {
        const size_t end = std::min(cell.find_first_of(" \t\r\n,;"), cell.size());
        double value = 0.0;
        if (end == 0 || !ParseNumberCell(cell.substr(0, end), value)) return false;
        numbers.push_back(value);
        cell = TrimmedCell(cell.substr(end));
        after_mark = !cell.empty() && (cell.front() == ',' || cell.front() == ';');
        if (after_mark) cell = TrimmedCell(cell.substr(1));
    }
    return !after_mark;
}

}  // namespace cyxwiz
