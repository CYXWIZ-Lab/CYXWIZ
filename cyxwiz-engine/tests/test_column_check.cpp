// What Apply finds when it reads the cells of a table's columns
// (core/column_check.h): each type of data checks its own (TypeOfData::check).
// Sound files that are not there, texts without a character, the values of a
// category with the seconds of sound they have, numbers that do not add up to
// their recording with the frames that would fit, a row that is usable when
// every column in use is, a reading that is stopped, and a type from outside.

#include "data_column_test_util.h"
#include "media_set_test_util.h"
#include "oracle/oracle_test.h"

#include "core/column_checks.h"
#include "core/path_text.h"
#include "core/project_cache_dir.h"
#include "core/sound_reader.h"

#include <fmt/format.h>

#include <filesystem>

using namespace cyxwiz;
using namespace data_columns_test;
namespace fs = std::filesystem;
using test::kMediaRate;
using test::SmallMel;

namespace {

fs::path root;
constexpr int kHop = 64;  // of SmallMel
constexpr size_t kRows = 6;

using Strings = std::vector<std::optional<std::string>>;

// Recordings r0 ... of 1000 + 130 * i samples.
constexpr size_t Samples(size_t i) { return 1000 + 130 * i; }
int32_t Frames(size_t i) { return static_cast<int32_t>(Samples(i) / kHop + 1); }

// Six recordings, each with a text of 2 to 4 characters, a speaker and how many
// frames each character lasts.
struct Cells {
    Strings files, texts, who, lasts;

    Cells() {
        for (size_t i = 0; i < kRows; ++i) {
            files.push_back("r" + std::to_string(i) + ".wav");
            texts.push_back(std::string("abcd").substr(0, 2 + i % 3));
            who.push_back(i % 2 ? "low" : "high");
            lasts.push_back(Lasting(i, 1));
        }
    }
    // The characters of row `i` as frames of the sound, `times` as many.
    static std::string Lasting(size_t i, int times) {
        const size_t characters = 2 + i % 3;
        std::string all;
        for (size_t c = 0; c + 1 < characters; ++c) all += std::to_string(3 * times) + " ";
        return all + std::to_string(times * (Frames(i) - 3 * static_cast<int32_t>(characters - 1)));
    }
    std::shared_ptr<arrow::Table> Table() const { return TableOf({{"file", Texts(files)}, {"text", Texts(texts)}, {"who", Texts(who)}, {"lasts", Texts(lasts)}}); }
};

SetColumn Used(const std::string& name, const std::string& type, bool in_use = true) {
    SetColumn column;
    column.name = name;
    column.type = type;
    column.in_use = in_use;
    return column;
}
SetColumns All() { return {Used("file", kSoundType), Used("text", kTextType), Used("who", kCategoryType), Used("lasts", kNumberListType)}; }

ColumnCheckRequest Request(const std::shared_ptr<arrow::Table>& table, const AudioPreprocessingConfig* mel) {
    ColumnCheckRequest request;
    request.table = table;
    request.columns = All();
    request.readings = {{"lasts", {{kCountedInReading, "mel_frames"}}}};
    request.folder = PathText(root / "wavs");
    request.feature = mel;
    return request;
}

const ColumnFact* Fact(const TableCheck& check, const std::string& column, const std::string& name, size_t which = 0) {
    const auto found = check.columns.find(column);
    if (found == check.columns.end()) return nullptr;
    for (const ColumnFact& fact : found->second.facts)
        if (fact.name == name && which-- == 0) return &fact;
    return nullptr;
}
// Whether the column has that fact, word for word; `said`: what it has.
bool Says(const TableCheck& check, const std::string& column, const std::string& name, const std::string& value, CheckTone tone, std::string& said) {
    said.clear();
    const auto found = check.columns.find(column);
    if (found == check.columns.end()) {
        said = "nothing of '" + column + "'";
        return false;
    }
    bool there = false;
    for (const ColumnFact& fact : found->second.facts) {
        said += "[" + fact.name + "] " + fact.value + (fact.example.empty() ? "" : " (" + fact.example + ")") + "; ";
        there = there || (fact.name == name && fact.value == value && fact.tone == tone);
    }
    return there;
}

void TestAllRight() {
    const AudioPreprocessingConfig mel = SmallMel();
    const TableCheck check = CheckColumns(Request(Cells().Table(), &mel));
    Check(check.rows == kRows && check.usable == kRows && check.columns.size() == 4 && !check.stopped, "a table with nothing wrong has every row usable");
    double seconds = 0.0, of_high = 0.0;
    for (size_t i = 0; i < kRows; ++i) seconds += static_cast<double>(Samples(i)) / kMediaRate, of_high += i % 2 ? 0.0 : static_cast<double>(Samples(i)) / kMediaRate;
    std::string said;
    Check(Says(check, "file", "Checked", "6 of 6 files can be read", CheckTone::Ok, said) &&
              Says(check, "file", "", fmt::format("{:.1f} seconds in all, read at {} Hz", seconds, kMediaRate), CheckTone::Plain, said),
          "the sound files that can be read, and how long they are: " + said);
    Check(Says(check, "text", "Vocabulary", "4 characters, plus padding, unknown, start and end", CheckTone::Plain, said) && Says(check, "text", "By count", "a b c d", CheckTone::Plain, said) &&
              Says(check, "text", "Length", "2 to 4 characters", CheckTone::Plain, said) && Says(check, "text", "Checked", "No empty text in 6 rows", CheckTone::Ok, said),
          "the characters of the texts, the most frequent first: " + said);
    Check(Says(check, "who", "2 values", fmt::format("high 3 rows, {:.1f} s\nlow 3 rows, {:.1f} s", of_high, seconds - of_high), CheckTone::Plain, said) &&
              Says(check, "who", "Checked", "No empty cell in 6 rows", CheckTone::Ok, said),
          "the values of a category, each with its rows and its seconds: " + said);
    Check(Says(check, "lasts", "Checked", "6 of 6 rows add up to their recording", CheckTone::Ok, said) && check.columns.at("lasts").hints.empty(), "the numbers add up, and nothing is offered: " + said);
}

void TestTexts() {
    ColumnCheckRequest request;
    request.table = TableOf({{"said", Texts({"Mu Na", "mu", std::nullopt, "", "M"})}});
    request.columns = {Used("said", kTextType)};
    std::string said;
    TableCheck check = CheckColumns(request);
    Check(Says(check, "said", "By count", "m u space a n", CheckTone::Plain, said) && Says(check, "said", "Length", "1 to 5 characters", CheckTone::Plain, said), "read without capitals, and a blank is called space: " + said);
    Check(check.usable == 3 && Fact(check, "said", "Checked") && Has(Fact(check, "said", "Checked")->value, "2 of 5 rows have an empty text") && Fact(check, "said", "Checked")->example == "row 2" &&
              Fact(check, "said", "Checked")->tone == CheckTone::Error,
          "a row without a text cannot be trained on, and it says what to do: " + said);
    request.table = TableOf({{"said", Texts({" ab ", "  ", "c"})}});
    check = CheckColumns(request);
    Check(check.usable == 2 && Says(check, "said", "Length", "1 to 2 characters", CheckTone::Plain, said) && Has(Fact(check, "said", "Checked")->value, "1 of 3 rows has a text of spaces alone") &&
              !Has(Fact(check, "said", "Checked")->value, "IS NOT EMPTY") && Fact(check, "said", "Checked")->example == "row 1",
          "the blanks around a text are not read, and one of blanks alone is a value no Row Filter for empty cells finds: " + said);
    request.table = TableOf({{"said", Texts({"Mu Na", "mu", std::nullopt, "", "M"})}});
    request.readings = {{"said", {{kLowerCaseReading, "false"}}}};
    check = CheckColumns(request);
    Check(Says(check, "said", "Vocabulary", "6 characters, plus padding, unknown, start and end", CheckTone::Plain, said), "with capitals they are characters of their own: " + said);
    request.table = TableOf({{"said", Texts({"", std::nullopt})}});
    check = CheckColumns(request);
    Check(check.usable == 0 && check.columns.at("said").facts.size() == 1, "a column without a text has no vocabulary");
    request.table = TableOf({{"said", Names({"on", "off", "on"})}});
    check = CheckColumns(request);
    Check(check.usable == 3 && Says(check, "said", "Vocabulary", "3 characters, plus padding, unknown, start and end", CheckTone::Plain, said), "texts stored as names are read too: " + said);
}

void TestCategories() {
    ColumnCheckRequest request;
    request.columns = {Used("n", kCategoryType)};
    request.table = TableOf({{"n", Whole({10, 2, 10, std::nullopt})}});
    std::string said;
    TableCheck check = CheckColumns(request);
    Check(check.usable == 3 && Says(check, "n", "2 values", "2 1 row\n10 2 rows", CheckTone::Plain, said) && Has(said, "1 of 4 rows has an empty cell"), "whole numbers in their own order, without seconds where there is no sound: " + said);
    request.table = TableOf({{"n", Reals({1.0, 0.5})}});
    check = CheckColumns(request);
    Check(check.usable == 0 && Fact(check, "n", "Checked") && Has(Fact(check, "n", "Checked")->value, "It holds 0.5") && Fact(check, "n", "Checked")->tone == CheckTone::Error, "a fraction is no category");
    std::vector<std::optional<int64_t>> many;
    for (int64_t i = 0; i < 1000; ++i) many.push_back(i);
    request.table = TableOf({{"n", Whole(many)}});
    check = CheckColumns(request);
    Check(Fact(check, "n", "1,000 values") && Has(Fact(check, "n", "1,000 values")->value, "\nand 976 more"), "of very many values only the first are said");
}

void TestNotThere() {
    const AudioPreprocessingConfig mel = SmallMel();
    Cells cells;
    cells.files[1] = "gone.wav";
    cells.files[4] = "gone.wav";
    std::string said;
    TableCheck check = CheckColumns(Request(cells.Table(), &mel));
    Check(check.usable == 4 && Says(check, "file", "Checked", "4 of 5 files can be read; the rows of the others are left out", CheckTone::Warning, said) &&
              Has(Fact(check, "file", "Checked")->example, "row 1 names 'gone.wav', which is not there"),
          "a file that is not there is counted once and leaves its rows out: " + said);
    Check(Says(check, "lasts", "Checked", "4 of 4 rows add up to their recording", CheckTone::Ok, said), "the numbers of those rows are counted in nothing: " + said);
    cells.files.assign(kRows, "gone.wav");
    check = CheckColumns(Request(cells.Table(), &mel));
    const bool none = Says(check, "file", "Checked", "0 of 1 file can be read", CheckTone::Error, said);
    Check(none && check.usable == 0, "a column without one sound has no usable row: " + said);
    Check(!Fact(check, "lasts", "Checked"), "and nothing is said of its numbers, which have no recording to add up to");
    cells = {};
    cells.files[3].reset();
    check = CheckColumns(Request(cells.Table(), &mel));
    Check(check.usable == 5 && Has(Fact(check, "file", "Checked")->value, "1 of 6 rows has an empty cell") && Says(check, "file", "Checked", "5 of 5 files can be read", CheckTone::Ok, said), "an empty cell names no file: " + said);
}

void TestCounted() {
    const AudioPreprocessingConfig mel = SmallMel();
    std::string said;
    // Counted at half the hop: twice the frames in every row.
    Cells halves;
    for (size_t i = 0; i < kRows; ++i) halves.lasts[i] = Cells::Lasting(i, 2);
    ColumnCheckRequest request = Request(halves.Table(), &mel);
    TableCheck check = CheckColumns(request);
    Check(check.usable == 0 && Says(check, "lasts", "Checked", "0 of 6 rows add up to their recording", CheckTone::Error, said) &&
              Fact(check, "lasts", "Checked")->example == fmt::format("row 0 'r0.wav': {} frames and {} in the recording", 2 * Frames(0), Frames(0)),
          "numbers of other frames do not add up, and the first says by how much: " + said);
    Check(Says(check, "lasts", "Checked", "6 recordings are more than 2 frames off, so training does not start", CheckTone::Error, said), "and what comes of it");
    const auto& hints = check.columns.at("lasts").hints;
    Check(hints.size() == 1 && hints[0].settings == std::map<std::string, std::string>({{kCountedInReading, "frames"}, {kCountedHopReading, "64"}, {kCountedRateReading, "16000"}}) &&
              hints[0].words == "Every row adds up at 64 samples and 16000 Hz (4.00 ms a frame)." && hints[0].button == "Use one frame every 64 samples at 16000 Hz",
          "the frames that fit are offered" + (hints.empty() ? std::string() : ": " + hints[0].words));
    if (!hints.empty()) request.readings["lasts"] = hints[0].settings;
    check = CheckColumns(request);
    Check(check.usable == kRows && check.columns.at("lasts").hints.empty(), "taken, every row adds up");

    // One row two frames off, one further, one with a number too few.
    Cells cells;
    cells.lasts[0] = "3 " + std::to_string(Frames(0) - 3 + 2);
    cells.lasts[3] = "3 " + std::to_string(Frames(3) - 3 + 9);
    cells.lasts[5] = "3 3 3";
    check = CheckColumns(Request(cells.Table(), &mel));
    Check(check.usable == 4 && Says(check, "lasts", "Checked", "4 of 5 rows add up to their recording", CheckTone::Error, said) && Says(check, "lasts", "Checked", "1 row moved by 1 or 2 frames to fit", CheckTone::Plain, said) &&
              Says(check, "lasts", "Checked", "The numbers of 1 row cannot be used; it is left out", CheckTone::Warning, said) && Has(said, "row 5: it has 3 numbers for the 4 characters of its text"),
          "each row that is off says how: " + said);

    // What it cannot be counted in.
    request = Request(Cells().Table(), nullptr);
    check = CheckColumns(request);
    Check(check.usable == kRows && Has(Fact(check, "lasts", "Checked")->value, "known with a Mel Spectrogram after the sounds"), "without a feature node the frames are not known, and no row is lost");
    request = Request(Cells().Table(), &mel);
    request.columns[0].in_use = false;
    check = CheckColumns(request);
    Check(check.usable == 0 && !check.columns.count("file") && Has(Fact(check, "lasts", "Checked")->value, "no Sound column is in use"), "a column that is turned off is not checked, and nothing counts in it");
    request.columns[0].in_use = true;
    request.readings["lasts"][kCountedInReading] = "minutes";
    check = CheckColumns(request);
    Check(Has(Fact(check, "lasts", "Checked")->value, "'minutes'"), "an unknown unit is named: " + Fact(check, "lasts", "Checked")->value);
    AudioPreprocessingConfig trimmed = SmallMel();
    trimmed.voice_activity.emplace();
    check = CheckColumns(Request(Cells().Table(), &trimmed));
    Check(Has(Fact(check, "lasts", "Checked")->value, "they count the frames of whole recordings"), "numbers of whole recordings do not fit sounds without their silence");

    // Only numbers.
    request = Request(TableOf({{"lasts", Texts({"1 2", "1,x", "[3]"})}}), nullptr);
    request.readings.clear();
    request.columns = {Used("lasts", kNumberListType)};
    check = CheckColumns(request);
    Check(check.usable == 2 && Says(check, "lasts", "Checked", "2 of 3 cells are lists of numbers", CheckTone::Error, said) && Has(said, "row 1 holds '1,x'"), "a list that counts nothing is checked for its numbers: " + said);
}

void TestStoppedAndOthers() {
    const AudioPreprocessingConfig mel = SmallMel();
    ColumnCheckRequest request = Request(Cells().Table(), &mel);
    int asked = 0;
    request.stopped = [&] { return ++asked > 3; };
    TableCheck check = CheckColumns(request);
    Check(check.stopped && check.columns.size() < 4, "a reading that is stopped says so, and keeps nothing it has not read whole");
    request.stopped = {};
    request.table = Cells().Table()->Slice(0, 0);
    check = CheckColumns(request);
    Check(check.rows == 0 && check.usable == 0 && !check.stopped, "a table without rows has no usable one");
    Check(CheckColumns({}).columns.empty(), "no table, no columns");

    // A file that is put there after the first check.
    Cells late;
    late.files[0] = "late.wav";
    request = Request(late.Table(), &mel);
    const size_t before = CheckColumns(request).usable;
    test::WriteAudio(root / "wavs" / "late.wav", test::kWav, kMediaRate, test::Tone(Samples(0), 180.0, kMediaRate));
    Check(before == kRows - 1 && CheckColumns(request).usable == kRows, "each check looks at the files as they are then");

    // A type that the Engine does not know.
    TypeOfData even;
    even.id = "even";
    even.word = "Even";
    even.recognise = [](const ColumnSample&) { return TypeGuess{}; };
    even.stored_as = {DataType::Int32};
    even.provider = "a plugin";
    even.check = [](const ColumnToCheck& of, std::vector<bool>& usable, ColumnCheck& found) {
        const auto& numbers = static_cast<const arrow::Int64Array&>(*of.cells->chunk(0));
        for (size_t row = 0; row < usable.size(); ++row) usable[row] = numbers.Value(static_cast<int64_t>(row)) % 2 == 0;
        found.facts.push_back({"Checked", of.Reading().at("note"), "", CheckTone::Warning});
    };
    Check(TypesOfData::Instance().Register(even), "a type of a plugin has a check of its own");
    request.table = TableOf({{"n", Whole({1, 2, 4})}, {"m", Whole({2, 2, 3})}});
    request.columns = {Used("n", "even"), Used("m", "even"), Used("gone", "even"), Used("n", "unknown")};
    request.readings = {{"n", {{"note", "of n"}}}, {"m", {{"note", "of m"}}}};
    check = CheckColumns(request);
    Check(check.columns.size() == 2 && check.columns.at("n").usable == 2 && check.columns.at("m").usable == 2 && check.usable == 1 && check.columns.at("m").facts[0].value == "of m",
          "it is asked like the others, and a row is usable when every column has something for it");
    TypesOfData::Instance().RemoveByProvider("a plugin");
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_column_check")) return 1;
    root = fs::temp_directory_path() / "cyxwiz_test_column_check";
    fs::remove_all(root);
    SetProjectCacheRoot(root / "project");
    // As the data registry does, which is not linked here.
    TypesOfData::Instance().SetReader(kSoundType, MakeSoundReader);
    TypesOfData::Instance().SetCheck(kSoundType, CheckSoundCells);
    TypesOfData::Instance().SetCheck(kTextType, CheckTextCells);
    TypesOfData::Instance().SetCheck(kCategoryType, CheckCategoryCells);
    TypesOfData::Instance().SetCheck(kNumberListType, CheckNumberListCells);
    try {
        for (size_t i = 0; i < kRows; ++i)
            test::WriteAudio(root / "wavs" / ("r" + std::to_string(i) + ".wav"), test::kWav, kMediaRate, test::Tone(Samples(i), 180.0 + 20.0 * static_cast<double>(i), kMediaRate));
        TestAllRight();
        TestTexts();
        TestCategories();
        TestNotThere();
        TestCounted();
        TestStoppedAndOthers();
    } catch (const std::exception& e) {
        Check(false, std::string("no exception: ") + e.what());
    }
    std::error_code ignored;
    fs::remove_all(root, ignored);
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
