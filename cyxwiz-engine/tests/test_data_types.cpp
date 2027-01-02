// The types of data (core/data_types.h): what a column is taken for, and why;
// that finding it costs the same for a thousand rows and for a million; and
// that a type nobody knew of is found like the built-in ones.

#include "data_column_test_util.h"

#include "core/data_types.h"
#include "core/label_column_resolver.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>

using namespace cyxwiz;
using namespace data_columns_test;

namespace {

ColumnSample Sample(const std::string& name, const Column& column, const ColumnSampleOptions& options = {}) {
    return SampleColumn(name, column, SampleRowsOf(static_cast<size_t>(column->length())), options);
}

struct Found {
    std::string id;
    TypeGuess guess;
    std::vector<TypeChoice> all;
    const TypeGuess* Of(const std::string& type) const {
        for (const auto& choice : all)
            if (choice.type->id == type) return &choice.guess;
        return nullptr;
    }
};
Found Find(const ColumnSample& sample) {
    Found found;
    found.all = TypesOfColumn(sample);
    if (!found.all.empty()) found.id = found.all.front().type->id, found.guess = found.all.front().guess;
    return found;
}
Found Find(const std::string& name, const Column& column, const ColumnSampleOptions& options = {}) { return Find(Sample(name, column, options)); }

std::string Describe(const std::string& type, const ColumnSample& sample) { return TypesOfData::Instance().Find(type)->describe(sample); }

template <typename Make>
auto Many(size_t count, Make&& make) {
    std::vector<std::optional<decltype(make(size_t{0}))>> cells;
    for (size_t i = 0; i < count; ++i) cells.push_back(make(i));
    return cells;
}

void TestFive() {
    // The columns of the drawing, each named by its cells alone.
    const auto text = Many(360, [](size_t i) { return std::string("mu naf ") + static_cast<char>('a' + i % 26) + static_cast<char>('a' + i / 26); });
    Check(Find("spoken", Texts(text)).id == kTextType, "texts that differ in every row are Text");
    Check(Find("who", Texts(Many(360, [](size_t i) { return std::string(i % 3 == 0 ? "low" : i % 3 == 1 ? "mid" : "high"); }))).id == kCategoryType,
          "three words that repeat are a Category");
    const Found list = Find("lengths", Texts(Many(360, [](size_t i) { return "5 6 " + std::to_string(i % 9); })));
    Check(list.id == kNumberListType && list.guess.reason == "several numbers in one cell", "several numbers in a cell are a Number list");
    const Found sound = Find("file", Texts(Many(360, [](size_t i) { return "wavs/u" + std::to_string(i) + ".WAV"; })));
    Check(sound.id == kSoundType && Has(sound.guess.reason, "sound files (.wav)"), "names of .WAV files are Sound: " + sound.guess.reason);
    Check(Find("photo", Texts({"a/1.png", "a/2.jpg"})).id == kPictureType, "names of picture files are Picture");
    Check(Find("height", Reals({1.5, 2.5, 3.0})).id == kNumbersType, "numbers are Numbers");
    Check(Describe(kTextType, Sample("t", Texts({"mu naf", "abc", "mu naf do re"}))) == "mu naf: 3 to 12 characters", "a text says its first cell and lengths");
    Check(Describe(kCategoryType, Sample("s", Texts({"mid", "low", "high", "low"}))) == "high, low, mid", "a category says its values in order");
    Check(Describe(kNumberListType, Sample("d", Texts({"5 6 4", "1"}))) == "5 6 4: 1 to 3 numbers", "a list says how many numbers");
    Check(Describe(kNumbersType, Sample("n", Whole({3, -1, 7}))) == "-1 to 7", "numbers say their range");
}

void TestNumbersThatName() {
    // Stored numbers stay an input whatever they look like: a graph saved
    // before reads the same columns.
    const Column classes = Whole(Many(300, [](size_t i) { return static_cast<int64_t>(i % 10); }));
    const Found pixel = Find("pixel7", classes);
    Check(pixel.id == kNumbersType && pixel.guess.warning.empty(), "few different numbers are still Numbers, without a warning on a plain name");
    Check(pixel.Of(kCategoryType) && pixel.Of(kCategoryType)->score > type_score::kPossible, "and Category is offered, with its count of values");
    Check(Has(Find("speaker_id", classes).guess.warning, "choose Category"), "ids that repeat like classes say so: " + Find("speaker_id", classes).guess.warning);
    Check(Has(Find("row_id", Whole(Many(300, [](size_t i) { return static_cast<int64_t>(i); }))).guess.warning, "a different number in every row"),
          "an id that differs in every row is warned about");
    Check(Find("id", Whole({7})).guess.warning.empty(), "one row says nothing about ids");

    ColumnSampleOptions label;
    label.label = "digit";
    const Found chosen = Find("digit", classes, label);
    Check(chosen.id == kCategoryType && Has(chosen.guess.reason, "the label"), "the same numbers chosen as the label are a Category");
    label.label = "price";
    Check(Find("price", Reals({1.5, 2.5, 1.5, 2.5}), label).id == kNumbersType, "a label with fractions is Numbers");
    Check(!Find("price", Reals({1.5, 2.5, 1.5, 2.5}), label).Of(kCategoryType), "and is not offered as a Category, which refuses fractions");
    label.label = "class";
    Check(Find("class", Whole(Many(1000, [](size_t i) { return static_cast<int64_t>(i % 100); })), label).id == kCategoryType,
          "a hundred classes numbered 0 to 99 are a Category");
    Check(Find("class", Whole({0, 1, 0}), label).id == kCategoryType && Find("class", Texts({"car", "tree", "car"}), label).id == kCategoryType,
          "a label that repeats is one in three rows too");
    Check(Find("class", Texts({"one", "two"}), label).id == kTextType, "a label that differs in every row is not");
    Check(Find("won", Flags({true, false, true})).id == kCategoryType, "true and false are a Category");
    Check(Find("won", Names({"a", "b", "a"})).id == kCategoryType, "a column stored as names is a Category");
}

void TestNumbersAsText() {
    const Found numbers = Find("amount", Texts({"1", "2.5", " -3e2 ", std::nullopt}));
    Check(numbers.id == kNumbersType && Has(numbers.guess.reason, "stored as text"), "numbers stored as text are Numbers: " + numbers.guess.reason);
    const Found codes = Find("zip", Texts({"00501", "10001", "94105"}));
    Check(codes.id != kNumbersType && codes.Of(kNumbersType), "digits with leading zeros are a code, and can still be read as Numbers");
    Check(Find("card", Texts({"4111111111111111", "5500005555555559"})).id != kNumbersType, "digits longer than a number keeps are no Numbers");
    const Found holes = Find("amount", Texts({"1", "2", "N/A", "3"}));
    Check(holes.id == kTextType && Has(holes.guess.warning, "'N/A' is not"), "a cell that is no number is named: " + holes.guess.warning);
    double value = 0.0;
    Check(!ParseNumberCell("0x1F", value) && !ParseNumberCell("nan", value) && !ParseNumberCell("", value) && !ParseNumberCell("1 2", value),
          "0x1F, nan, nothing and two numbers are not one number");
    ColumnSampleOptions label;
    label.label = "y";
    Check(Find("y", Texts({"0", "1", "1", "0", "1"}), label).id == kCategoryType, "a label of 0 and 1 stored as text is a Category");
}

void TestLists() {
    std::vector<double> numbers;
    Check(ParseNumberList("[1, 2.5; 3]", numbers) && numbers == std::vector<double>{1, 2.5, 3}, "brackets, commas and semicolons are read");
    Check(ParseNumberList(" 4\t5  6 ", numbers) && numbers.size() == 3, "tabs and several spaces too");
    Check(ParseNumberList("[]", numbers) && numbers.empty() && ParseNumberList("", numbers) && numbers.empty(), "an empty list is one");
    for (const char* broken : {"1,,2", "1 2,", ",1", "[1 2", "1 a", "2024-05-01", "[", "1;;2"})
        Check(!ParseNumberList(broken, numbers), std::string("'") + broken + "' is no list of numbers");
    Check(Find("price", Texts({"3,14", "2,71"})).id == kTextType, "3,14 may be one number, so it is not taken for a list");
    Check(Find("people", Texts({"1,234", "12,345,678"})).id == kTextType, "nor are commas between thousands");
    Check(Find("box", Texts({"1,2,3", "4,5,6"})).id == kNumberListType, "1,2,3 is a list");
    Check(Find("day", Texts({"2024-05-01", "2024-05-02"})).id == kTextType, "a date is a text");
    Check(Has(Find("day", Texts({"2024-05-01", "2024-05-02"})).guess.warning, "date"), "and says that nothing reads dates");
    const ColumnSample stored = Sample("ids", Lists<arrow::Int32Builder, int32_t>({std::vector<int32_t>{1, 2, 3}, std::nullopt, std::vector<int32_t>{4}}));
    Check(Find(stored).id == kNumberListType && Describe(kNumberListType, stored) == "1 2 3: 1 to 3 numbers", "lists stored as lists: " + Describe(kNumberListType, stored));
    std::string longest = "1";
    for (int i = 0; i < 5000; ++i) longest += " 12.5";
    std::string commas = "[1";
    for (int i = 0; i < 5000; ++i) commas += ", 12.5";
    Check(Find("wave", Texts({longest, "[" + longest + "]", commas + "]"})).id == kNumberListType, "a list longer than what is looked at is one");
    for (const char* one : {"1,234.56", "12,345,678", "3,14", "-1,5"})
        Check(Find("x", Texts({one, one})).id != kNumberListType, std::string(one) + " is not taken for a list");
    for (const char* list : {"1.5,2.5", "1,2,3", "1234,5,678.5", "12,34,56"})
        Check(Find("x", Texts({list, list})).id == kNumberListType, std::string(list) + " is");
}

void TestEmptyAndOdd() {
    const auto nothing = [](const Column& column) { return Find("x", column); };
    Check(nothing(Texts({})).id == kTextType && nothing(Texts({})).guess.warning.empty(), "a text column without rows is Text");
    Check(nothing(Whole({})).id == kNumbersType, "a number column without rows is Numbers");
    Check(Has(nothing(Texts({std::nullopt, "", std::nullopt})).guess.warning, "every cell is empty"), "a text column with only empty cells says so");
    Check(Has(nothing(Reals({std::nullopt, std::nan("")})).guess.warning, "every cell is empty"), "a number column too");
    const auto null_column = std::make_shared<arrow::ChunkedArray>(std::make_shared<arrow::NullArray>(4));
    Check(nothing(null_column).all.empty() && Has(NoTypeReason(Sample("x", null_column)), "every cell is empty"), "a column of nothing has no type");
    const Column dates = Cells<arrow::Date32Builder, int32_t>({19000, 19001});
    Check(nothing(dates).all.empty() && Has(NoTypeReason(Sample("x", dates)), "date32"), "stored dates have no type: " + NoTypeReason(Sample("x", dates)));
    Check(nothing(Texts({"only one"})).id == kTextType, "one row of text is Text, not a category of one");

    const std::string umlaut = "\xC3\xBC";
    std::string wide;
    for (int i = 0; i < 3000; ++i) wide += umlaut;
    const ColumnSample cut = Sample("Gr\xC3\xB6\xC3\x9F" "e \"alt\"", Texts({wide, "ab"}));
    Check(cut.texts.front().size() <= ColumnSample::kCellBytes && cut.texts.front().size() % 2 == 0, "a long cell is looked at up to a whole character");
    Check(Find(cut).id == kTextType && Has(Describe(kTextType, cut), "or more"), "and says that it is longer");

    const auto same = SampleColumns(*TableOf({{"x", Whole({1, 2})}, {"x", Texts({"a b", "c d"})}}));
    Check(same.size() == 2 && Find(same[0]).id == kNumbersType && Find(same[1]).id == kTextType, "two columns of one name each have their own type");
    ColumnSample chunked = Sample("t", InChunks(Texts(Many(50, [](size_t i) { return "row " + std::to_string(i); })), 7));
    Check(chunked.texts.size() == 50 && chunked.texts[49] == "row 49" && chunked.texts[7] == "row 7", "a column in chunks is read in its order");
}

void TestFiles() {
    const auto folder = std::filesystem::temp_directory_path() / "cyxwiz_test_data_types";
    std::filesystem::create_directories(folder / "wavs");
    std::ofstream(folder / "wavs" / "a.wav") << "x";
    std::ofstream(folder / "wavs" / "b.wav") << "x";
    ColumnSampleOptions options;
    options.folder = folder.string();
    const ColumnSample there = Sample("file", Texts({"wavs/a.wav", "wavs/b.wav"}), options);
    Check(Find(there).guess.warning.empty() && Describe(kSoundType, there) == "wavs/a.wav: sound files, all 2 looked for are there",
          "files that are there: " + Describe(kSoundType, there));
    Check(Has(Find("file", Texts({"gone/a.wav", "gone/b.wav"}), options).guess.warning, "none of the 2 files"), "files that are not are named as missing");
    Check(Find("file", Texts({"a.wav"})).guess.warning.empty(), "without a folder nothing is looked for");
    Check(Has(Find("file", Texts({"a.m4a", "b.m4a"})).guess.warning, "does not read .m4a"), "a sound the Engine cannot decode is said");

    // Names without their extension (LJSpeech's metadata.csv).
    const ColumnSample names = Sample("id", Texts({"a", "b"}), options);
    Check(Find(names).id == kSoundType && Find(names).guess.warning.empty() &&
              Find(names).guess.reason == "the cells name sound files without their extension (.wav, in 'wavs')",
          "names without an extension are Sound when the files are there: " + Find(names).guess.reason);
    Check(Describe(kSoundType, names) == "a: .wav files, all 2 looked for are there", "and it says what was found: " + Describe(kSoundType, names));
    Check(Find("id", Texts({"wavs/a", "wavs/b"}), options).id == kSoundType, "so are names with their folder");
    Check(Find("id", Texts({"a", "b", "gone"}), options).id == kSoundType, "one file that is missing does not hide the others");
    const Found codes = Find("id", Texts({"x1", "x2"}), options);
    Check(codes.id == kTextType && codes.Of(kSoundType) && Has(codes.Of(kSoundType)->warning, "no sound file of these names"),
          "ids without files are Text, and Sound can be chosen for files that lie deeper");
    Check(!Find("id", Texts({"a", "b"})).Of(kSoundType), "without a folder names alone are no files");
    Check(!Find("who", Texts(Many(40, [](size_t i) { return std::string(i % 2 ? "a" : "b"); })), options).Of(kSoundType), "a category is not taken for files");
    ColumnSampleOptions chosen = options;
    chosen.label = "id";
    Check(!Find("id", Texts({"a", "b"}), chosen).Of(kSoundType), "nor is the label");
    Check(!Find("said", Texts({"a word", "b word"}), options).Of(kSoundType), "nor are texts");
    std::error_code ignored;
    std::filesystem::remove_all(folder, ignored);
}

void TestSampleIsSpread() {
    const auto rows = SampleRowsOf(1000000);
    Check(rows.size() == ColumnSample::kSampleRows && std::is_sorted(rows.begin(), rows.end()) && rows == SampleRowsOf(1000000),
          "a million rows are looked at in a thousand, the same ones each time");
    Check(rows.front() < 1000 && rows.back() >= 999000, "from the first to the last thousand");
    size_t odd = 0;
    for (const int64_t row : rows) odd += static_cast<size_t>(row % 2);
    Check(odd > 400 && odd < 600, "not in step with rows that repeat");
    Check(SampleRowsOf(0).empty() && SampleRowsOf(1) == std::vector<int64_t>{0} && SampleRowsOf(1000).back() == 999, "none, one, and every row of a short table");
    // Sorted by speaker: the first thousand rows hold one value.
    const auto sorted = Many(20000, [](size_t i) { return std::string(i < 10000 ? "anna" : "bert"); });
    Check(Find("who", Texts(sorted)).id == kCategoryType, "a sorted column shows its values");
    const ColumnSample s = Sample("who", Texts(sorted));
    Check(s.facts.distinct == 2 && !s.facts.distinct_exact, "both of them, and the count is not called exact");
}

void TestRegistry() {
    auto& types = TypesOfData::Instance();
    const auto built_in = types.All();
    Check(built_in.size() == 6 && built_in.front()->id == kNumbersType && built_in.back()->id == kSoundType, "six types are built in");
    for (const auto& type : built_in) {
        Check(!type->word.empty() && !type->how_found.empty() && type->recognise && type->describe && !type->stored_as.empty(), type->word + " is complete");
        Check((type->join == TypeOfData::Join::Fill) == !type->shorter_rows.empty(), type->word + " says how shorter rows are filled, or needs none");
    }

    TypeOfData cloud;
    std::string error;
    const auto refused = [&](const TypeOfData& type) {
        error.clear();
        return types.Register(type, &error) ? std::string() : error;
    };
    Check(Has(refused(cloud), "needs an id"), "a type without an id is refused: " + refused(cloud));
    cloud.id = "Point cloud";
    Check(Has(refused(cloud), "needs an id"), "and one whose id would not stand in a graph file: " + refused(cloud));
    cloud.id = "point_cloud";
    cloud.word = "Point cloud";
    Check(Has(refused(cloud), "recognises"), "and one that finds nothing: " + refused(cloud));
    cloud.recognise = [](const ColumnSample& s) { return GuessByExtension(s, [](std::string_view e) { return e == ".ply"; }, "point files"); };
    cloud.stored_as = {DataType::Float32};
    cloud.join = TypeOfData::Join::Fill;
    Check(Has(refused(cloud), "a way to fill"), "and one that fills shorter rows without saying how: " + refused(cloud));
    cloud.axes = {"points", "coordinates"};
    cloud.shorter_rows = {{"at 0; as", "filled up with points at 0"}};
    Check(Has(refused(cloud), "way to fill"), "or by a way that would not stand in a graph file: " + refused(cloud));
    cloud.shorter_rows = {{"zero", "filled up with points at 0"}};
    cloud.provider = "com.example.points";
    const uint64_t before = types.Generation();
    Check(types.Register(cloud, &error) && types.Generation() != before, "a whole one is taken");
    Check(Has(refused(cloud), "com.example.points"), "once: " + refused(cloud));
    const Found found = Find("scan", Texts({"a.ply", "b.PLY"}));
    Check(found.id == "point_cloud" && found.guess.reason == "every cell names point files (.ply)", "its columns are found: " + found.guess.reason);
    const size_t extents[] = {0, 3};
    Check(BatchShapeText(*found.all.front().type, 32, extents) == "32 x points x 3", "its batch is said in words");

    TypeOfData broken = cloud;
    broken.id = "broken";
    broken.recognise = [](const ColumnSample&) -> TypeGuess { throw std::runtime_error("no"); };
    broken.told_by_storage = [](const std::shared_ptr<arrow::DataType>&) -> bool { throw std::runtime_error("no"); };
    Check(types.Register(broken, &error) && Find("t", Texts({"a b"})).id == kTextType, "a type that throws is passed over");
    bool passed = true;
    try {
        passed = !types.ToldByStorage(arrow::utf8());
    } catch (const std::exception&) {
        passed = false;
    }
    Check(passed, "and so when it is asked of a stored type");
    const auto held = types.Find("point_cloud");
    Check(types.RemoveByProvider("com.example.points") == 2 && !types.Find("point_cloud") && held->word == "Point cloud", "its plugin takes its types away; one in use stays alive");
    Check(types.RemoveByProvider("") == 0 && types.All().size() == 6, "the built-in ones stay");

    // Read while others are added and taken away.
    std::thread writer([&] {
        for (int i = 0; i < 200; ++i) {
            TypeOfData one = cloud;
            types.Register(one);
            types.RemoveByProvider("com.example.points");
        }
    });
    bool whole = true;
    for (int i = 0; i < 2000; ++i) whole = whole && types.Find(kTextType) && types.All().size() >= 6;
    writer.join();
    Check(whole, "the list can be read while it changes");
}

void TestShapesAndWords() {
    const auto shape = [](const char* id, std::vector<size_t> extents) { return BatchShapeText(*TypesOfData::Instance().Find(id), 32, extents); };
    Check(shape(kTextType, {11}) == "32 x 11" && shape(kCategoryType, {}) == "32" && shape(kSoundType, {0, 40}) == "32 x steps x 40" &&
              shape(kPictureType, {}) == "32 x height x width x channels",
          "a batch's shape, with a word where the size is not known");
    for (const DataType dtype : {DataType::Float32, DataType::Float64, DataType::Int32, DataType::Int64, DataType::UInt8}) {
        DataType back{};
        Check(StoredTypeFromId(StoredTypeId(dtype), back) && back == dtype, std::string(StoredTypeId(dtype)) + " is read back");
    }
    // The run knows its number columns without a look, by the rule the table
    // batchers have.
    for (const auto& stored : {arrow::float64(), arrow::float32(), arrow::int64(), arrow::uint8(), arrow::boolean(), arrow::utf8(), arrow::date32(),
                               arrow::float16(), arrow::decimal128(9, 2), arrow::null(), arrow::binary()}) {
        const auto type = TypesOfData::Instance().ToldByStorage(stored);
        Check((type && type->id == kNumbersType) == IsNumericBatchFeatureType(stored), stored->ToString() + (type ? " is " + type->word : " says no type"));
        const auto empty = arrow::MakeArrayOfNull(stored, 2);
        if (empty.ok()) TypesOfColumn(Sample("x", std::make_shared<arrow::ChunkedArray>(*empty)));  // no type throws on it
    }
}

// Finding the types of 50 columns: the time of a thousand rows, whatever the
// number of rows.
void TestCostDoesNotGrow() {
    const auto table_of = [](size_t rows) {
        std::mt19937 rng(1);
        std::vector<Column> kinds;
        arrow::DoubleBuilder reals;
        arrow::Int64Builder ids;
        arrow::StringBuilder words, texts, lists;
        for (size_t i = 0; i < rows; ++i) {
            Must(reals.Append(static_cast<double>(rng()) / 7.0));
            Must(ids.Append(static_cast<int64_t>(i)));
            Must(words.Append(i % 3 == 0 ? "low" : "high"));
            Must(texts.Append("a sentence with the number " + std::to_string(rng())));
            Must(lists.Append(std::to_string(rng() % 90) + " 5 6 4 8"));
        }
        for (arrow::ArrayBuilder* builder : std::initializer_list<arrow::ArrayBuilder*>{&reals, &ids, &words, &texts, &lists})
            kinds.push_back(std::make_shared<arrow::ChunkedArray>(Finished(*builder)));
        std::vector<std::pair<std::string, Column>> columns;
        for (int c = 0; c < 50; ++c) columns.emplace_back("c" + std::to_string(c), kinds[static_cast<size_t>(c % 5)]);
        return TableOf(columns);
    };
    const auto time = [](const arrow::Table& table) {
        double best = 1e9;
        for (int run = 0; run < 5; ++run) {
            const auto start = std::chrono::steady_clock::now();
            size_t found = 0;
            for (const ColumnSample& sample : SampleColumns(table)) found += TypesOfColumn(sample).size();
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            if (found > 0) best = std::min(best, ms);
        }
        return best;
    };
    const double thousand = time(*table_of(1000)), million = time(*table_of(1000000));
    std::printf("types of 50 columns: %.1f ms for 1,000 rows, %.1f ms for 1,000,000 rows\n", thousand, million);
    // The cells of the long table are not in the processor's cache: a factor, not the thousandfold of the rows.
    Check(million < 10.0 * thousand + 20.0, "a million rows take no more looks than a thousand");
}

}  // namespace

int main() {
    try {
        TestFive();
        TestNumbersThatName();
        TestNumbersAsText();
        TestLists();
        TestEmptyAndOdd();
        TestFiles();
        TestSampleIsSpread();
        TestRegistry();
        TestShapesAndWords();
        TestCostDoesNotGrow();
    } catch (const std::exception& e) {
        Check(false, std::string("stopped by: ") + e.what());
    }
    std::printf(failures == 0 ? "All tests passed\n" : "%d tests failed\n", failures);
    return failures == 0 ? 0 : 1;
}
