// The rows of a batch for one pin (core/part_reader.h): each built-in type's
// values against the cells they come from, whatever the chunks; rows of
// different length filled up with their lengths beside; what cannot be read is
// refused before the first batch, naming the pin, the column and the row; and
// a reader made outside the Engine is joined like the others.

#include "data_column_test_util.h"
#include "oracle/oracle_test.h"

#include "core/data_budget.h"
#include "core/label_policy.h"
#include "core/missing_columns.h"
#include "core/part_reader.h"
#include "core/path_text.h"

#include <chrono>
#include <cmath>
#include <numeric>

using namespace cyxwiz;
using namespace data_columns_test;

namespace {

using Rows = std::vector<uint32_t>;

// The pins of `list` over `table`, prepared: what a run does.
struct Loader {
    std::unique_ptr<PartReaders> readers;
    std::vector<FittedStep> fitted;
    std::vector<int8_t> parts;

    Loader(const std::shared_ptr<arrow::Table>& table, const std::string& list, const std::string& label = "",
           std::vector<int8_t> split = {}, const std::function<void(PartSource&)>& with = {}, bool may_fit = true, std::vector<FittedStep> given = {})
        : fitted(std::move(given)), parts(std::move(split)) {
        std::vector<DataPin> pins;
        std::string error;
        if (!ParsePins(list, pins, error)) throw std::runtime_error(error);
        ColumnSettings settings;
        settings.label = label;
        const SetColumns set = TableColumns(*table->schema(), settings);
        std::vector<std::unique_ptr<PartReader>> made;
        for (size_t p = 0; p < pins.size(); ++p) {
            PartSource source;
            source.pin = pins[p];
            source.table = table;
            source.columns = ColumnsOfPin(pins, p, set);
            source.encode = [](std::string_view text, std::vector<int32_t>& ids) {
                for (const char c : text) ids.push_back(c - 'a' + 1);
            };
            if (with) with(source);
            made.push_back(MakePartReader(source));
        }
        readers = std::make_unique<PartReaders>(std::move(made), static_cast<size_t>(table->num_rows()));
        PartPreparation preparation;
        preparation.parts = parts;
        preparation.fitted = &fitted;
        preparation.may_fit = may_fit;
        if (!readers->Prepare(preparation)) throw std::runtime_error("stopped");
    }
    std::vector<BatchField> Read(const Rows& rows) { return readers->Read({rows}); }
};

template <typename T>
std::vector<double> Values(const Tensor& tensor) {
    const T* data = tensor.Data<T>();
    return std::vector<double>(data, data + tensor.NumElements());
}
std::vector<double> ValuesOf(const Tensor& tensor) {
    switch (tensor.GetDataType()) {
        case DataType::Float32: return Values<float>(tensor);
        case DataType::Float64: return Values<double>(tensor);
        case DataType::Int32: return Values<int32_t>(tensor);
        case DataType::Int64: return Values<int64_t>(tensor);
        case DataType::UInt8: return Values<uint8_t>(tensor);
    }
    return {};
}

bool Is(const BatchField& field, DataType dtype, const std::vector<size_t>& shape, const std::vector<double>& values) {
    const bool same = field.values.GetDataType() == dtype && field.values.Shape() == shape && ValuesOf(field.values) == values;
    if (!same) {
        std::printf("       %s:", field.name.c_str());
        for (const size_t axis : field.values.Shape()) std::printf(" %zu", axis);
        std::printf(" |");
        for (const double value : ValuesOf(field.values)) std::printf(" %g", value);
        std::printf("\n");
    }
    return same;
}

void TestNumbers() {
    const auto cells = std::vector<std::optional<int64_t>>{1, 2, 3, 4, 5};
    const Column text = Texts({"0.5", " 1.5 ", "-2", "3e1", "4"});
    // Kept row after row; and gathered for each batch, over the data budget.
    for (const auto& [chunk, budget] : std::vector<std::pair<int64_t, uint64_t>>{{5, 0}, {2, 0}, {1, 0}, {5, 64}, {2, 64}, {1, 64}}) {
        SetDataBudgetBytes(budget);
        const auto table = TableOf({{"a", InChunks(Whole(cells), chunk)}, {"b", InChunks(Reals({10, 20, 30, 40, 50}), chunk)},
                                    {"flag", InChunks(Flags({true, false, true, false, true}), chunk)}, {"t", InChunks(text, chunk)}});
        Loader loader(table, "Data: numbers(*); more: numbers(flag, t)");
        const auto fields = loader.Read({4, 0, 0, 2});
        Check(fields.size() == 2 && fields[0].name == "Data" && !fields[0].HasLengths() && Is(fields[0], DataType::Float32, {4, 2}, {5, 50, 1, 10, 1, 10, 3, 30}),
              "numbers are read row by row in the batch's order, chunks of " + std::to_string(chunk) + (budget ? ", not kept" : ""));
        Check(Is(fields[1], DataType::Float32, {4, 2}, {1, 4, 1, 0.5, 1, 0.5, 1, -2}), "true is 1, and numbers stored as text are numbers");
    }
    SetDataBudgetBytes(0);
    // More rows than are kept at a time.
    std::vector<std::optional<int64_t>> many(1000);
    std::iota(many.begin(), many.end(), int64_t{0});
    Loader large(TableOf({{"a", InChunks(Whole(many), 300)}, {"b", Whole(many)}}), "Data: numbers(*)");
    Check(Is(large.Read({999, 255, 256, 0})[0], DataType::Float32, {4, 2}, {999, 999, 255, 255, 256, 256, 0, 0}), "and so in a table of 1,000 rows");
    const auto one = TableOf({{"a", Whole({7})}});
    Loader single(one, "Data: numbers(*)");
    Check(Is(single.Read({0})[0], DataType::Float32, {1, 1}, {7}) && single.Read({}).empty(), "a table of one row; no rows are no fields");
    Check(Has(Refusal([&] { single.Read({1}); }), "outside the set of 1 rows"), "a row that is not there is refused");
    Loader none(TableOf({{"a", Whole({})}}), "Data: numbers(*)");
    Check(none.Read({}).empty(), "an empty table is prepared and gives nothing");
}

void TestCategory() {
    const Column who = Texts({"mid", "low", "high", "low", "mid"});
    for (const Column& column : {who, InChunks(who, 2), Names({"mid", "low", "high", "low", "mid"})}) {
        Loader loader(TableOf({{"who", column}}), "who: category(who); as32: category(who) as=int32");
        const auto fields = loader.Read({0, 1, 2, 4});
        Check(Is(fields[0], DataType::Int64, {4}, {2, 1, 0, 2}) && Is(fields[1], DataType::Int32, {4}, {2, 1, 0, 2}), "names are numbered in their order, " + column->type()->ToString());
        Check(loader.fitted.size() == 2 && loader.fitted[0].node == "who" && loader.fitted[0].text.at("values") == std::vector<std::string>{"high", "low", "mid"},
              "and the numbering is kept with the model");
    }
    const auto ids = TableOf({{"id", Whole({900, 17, 23, 17})}});
    Loader numbered(ids, "id: category(id)");
    Check(Is(numbered.Read({0, 1, 2, 3})[0], DataType::Int64, {4}, {2, 0, 1, 0}), "ids are numbered from 0 in number order, so none is past the last class");
    const std::string large = Refusal([] { Loader(TableOf({{"id", Whole({5, 9007199254740992, 9007199254740993})}}), "id: category(id)"); });
    Check(Has(large, "row 1 holds 9007199254740992") && Has(large, "Make text"), "ids too large to be told apart are refused, not made one category: " + large);
    Loader large_texts(TableOf({{"id", Texts({"9007199254740993", "9007199254740992"})}}), "id: category(id)");
    Check(Is(large_texts.Read({0, 1})[0], DataType::Int64, {2}, {1, 0}), "as texts each is a category of its own");
    Loader ten(TableOf({{"n", Texts({"10", "9", "10"})}}), "n: category(n)");
    Check(Is(ten.Read({0, 1})[0], DataType::Int64, {2}, {1, 0}), "whole numbers stored as text too: 9 before 10");
    Loader flags(TableOf({{"won", Flags({true, false})}}), "won: category(won)");
    Check(Is(flags.Read({0, 1})[0], DataType::Int64, {2}, {1, 0}), "false is 0 and true is 1");

    // The Train rows alone give the values.
    const Column seen = Texts({"b", "c", "a"});
    Loader part(TableOf({{"who", seen}}), "who: category(who)", "", {0, 1, 0}, {}, true, {{kCategoryValues, "who", 3, {}, {{"values", {"a", "b", "c"}}}}});
    Check(Is(part.Read({0, 1, 2})[0], DataType::Int64, {3}, {1, 2, 0}) && part.fitted.size() == 1, "a trained model's numbering is used, not made again");
    const std::string unseen = Refusal([&] { Loader(TableOf({{"who", seen}}), "who: category(who)", "", {0, 1, 0}); });
    Check(Has(unseen, "'c' in Validation row 1") && Has(unseen, "Pin 'who', column 'who'"), "a value only Validation has is refused: " + unseen);
    Loader left_out(TableOf({{"who", seen}}), "who: category(who)", "", {0, 3, 0});
    Check(Is(left_out.Read({0, 2})[0], DataType::Int64, {2}, {1, 0}), "a row the run does not read may hold anything");
    Check(Has(Refusal([&] { Loader(TableOf({{"who", seen}}), "who: category(who)", "", {}, {}, false); }), "Train it again"), "a model without the numbering says so");
    const std::string fraction = Refusal([&] { Loader(TableOf({{"x", Reals({1.0, 1.5})}}), "x: category(x)"); });
    Check(Has(fraction, "1.5") && Has(fraction, "whole number or a text"), "a fraction is no category: " + fraction);

    const std::string latin = Refusal([] { Loader(TableOf({{"who", Texts({"caf\xE9", "bar"})}}), "who: category(who)"); });
    Check(Has(latin, "not UTF-8"), "a value the model's file cannot hold is refused before the run, not at its first checkpoint: " + latin);
    const std::string character = Refusal([] { Loader(TableOf({{"t", Texts({"caf\xE9", "bar"})}}), "t: text(t)", "", {}, [](PartSource& source) { source.encode = nullptr; }); });
    Check(Has(character, "not UTF-8"), "and so is a character: " + character);
    bool as_json = true;  // the first and last characters of each length, and bytes that only look like one
    for (const char* bytes : {"\xC2\x80", "\xDF\xBF", "\xE0\xA0\x80", "\xED\x9F\xBF", "\xEE\x80\x80", "\xEF\xBF\xBF", "\xF0\x90\x80\x80", "\xF4\x8F\xBF\xBF"}) as_json = as_json && IsUtf8(bytes);
    for (const char* bytes : {"\xC0\x80", "\xC1\xBF", "\xE0\x9F\xBF", "\xED\xA0\x80", "\xED\xBF\xBF", "\xF0\x8F\xBF\xBF", "\xF4\x90\x80\x80"}) as_json = as_json && !IsUtf8(bytes);
    const std::string half = Refusal([] { Loader(TableOf({{"who", Texts({"\xED\xA0\x80", "bar"})}}), "who: category(who)"); });
    Check(as_json && Has(half, "not UTF-8"), "UTF-8 is what the model's file takes: " + half);

    // The label: the run's classes, by the policy every batcher has.
    const auto table = TableOf({{"y", InChunks(Whole({2, 0, 1, 2}), 3)}, {"name", Texts({"dog", "cat", "dog", "cat"})}});
    for (const char* label : {"y", "name"}) {
        const Column column = table->GetColumnByName(label);
        LabelPass pass(LabelMode::ClassIndex, label, 3);
        pass.Add(*column);
        const std::shared_ptr<const LabelPolicy> policy = pass.Finish();
        Loader labels(table, "Labels: category(*label)", label, {}, [&](PartSource& source) { source.classes = policy; });
        const std::vector<int64_t> rows = {3, 2, 1, 0};
        std::vector<int32_t> classes(4);
        ClassesOfRows(*policy, *column, rows.data(), 4, classes.data());
        Check(Is(labels.Read({3, 2, 1, 0})[0], DataType::Int64, {4}, std::vector<double>(classes.begin(), classes.end())) && labels.fitted.empty(),
              std::string("the label '") + label + "' has the run's classes, and none are fitted");
    }
    // A binary loss reads them as numbers, [rows, 1].
    const auto two = TableOf({{"y", Whole({1, 2, 2, 1})}, {"name", Texts({"no", "yes", "yes", "no"})}});
    for (const char* label : {"y", "name"}) {
        LabelPass pass(LabelMode::Binary, label, 2);
        pass.Add(*two->GetColumnByName(label));
        const std::shared_ptr<const LabelPolicy> policy = pass.Finish();
        const std::string refused = Refusal([&] {
            Loader labels(two, "Labels: numbers(*label)", label, {}, [&](PartSource& source) { source.classes = policy; });
            const auto fields = labels.Read({0, 1, 2, 3});
            Check(Is(fields[0], DataType::Float32, {4, 1}, {0, 1, 1, 0}), std::string("the two classes of the label '") + label + "' are 0 and 1 for a binary loss");
        });
        Check(refused.empty(), std::string("the label '") + label + "' read as Numbers has the run's classes: " + refused);
    }
}

void TestText() {
    const auto table = TableOf({{"t", InChunks(Texts({"abc", "a", "bcdef", "ab"}), 3)}});
    Loader loader(table, "t: text(t); short: text(t) cut=2 as=int32; wide: text(t) shorter=set", "", {}, [](PartSource& source) { source.pad_id = source.pin.name == "short" ? 99 : 0; });
    const auto fields = loader.Read({1, 0});
    Check(Is(fields[0], DataType::Int64, {2, 3}, {1, 0, 0, 1, 2, 3}) && ValuesOf(fields[0].lengths) == std::vector<double>{1, 3}, "a shorter text is filled up to its batch's longest, its length beside");
    Check(Is(fields[1], DataType::Int32, {2, 2}, {1, 99, 1, 2}) && ValuesOf(fields[1].lengths) == std::vector<double>{1, 2}, "cut after 2 tokens, filled with the vocabulary's own id");
    Check(Is(fields[2], DataType::Int64, {2, 5}, {1, 0, 0, 0, 0, 1, 2, 3, 0, 0}), "or up to the longest of the set");
    Check(fields[0].lengths.GetDataType() == DataType::Int32, "lengths are Int32");

    // Longer sets are rounded, as the batches of texts are today.
    std::vector<std::optional<std::string>> many;
    for (size_t i = 1; i <= 100; ++i) many.push_back(std::string(i, 'b'));
    Loader rounded(TableOf({{"t", Texts(many)}}), "t: text(t)");
    Check(rounded.Read({4, 16})[0].values.Shape() == std::vector<size_t>{2, 32} && rounded.Read({98})[0].values.Shape() == std::vector<size_t>{1, 100},
          "17 tokens are filled up to 32, and never past the longest");
    Loader outside(TableOf({{"t", Texts({"a", "bbbbbbbb"})}}), "t: text(t) shorter=set", "", {0, 9});
    Check(outside.Read({0})[0].values.Shape() == std::vector<size_t>{1, 1}, "a row the run does not read makes no batch wider");

    // Without a vocabulary the ids are its characters', numbered on the Train rows: [PAD] [UNK] [BOS] [EOS], then the most frequent first.
    const auto characters = [&](std::vector<int8_t> split, bool may_fit = true, std::vector<FittedStep> given = {}, bool lowercase = true) {
        return Loader(table, "t: text(t)", "", std::move(split), [lowercase](PartSource& s) { s.encode = {}; s.lowercase = lowercase; }, may_fit, std::move(given));
    };
    Loader learned = characters({0, 0, 1, 9});
    const auto ids = learned.Read({0, 2});
    Check(Is(ids[0], DataType::Int64, {2, 5}, {4, 5, 6, 0, 0, 5, 6, 1, 1, 1}) && ValuesOf(ids[0].lengths) == std::vector<double>{3, 5},
          "a text without a vocabulary has the ids of its Train rows' characters, any other is the unknown one");
    Check(learned.fitted.size() == 1 && learned.fitted[0].node == "t" && learned.readers->Find("t")->Format().ids == 7, "which the run keeps, with how many ids there are");
    Loader again = characters({9, 9, 0, 0}, false, learned.fitted);
    Check(Is(again.Read({2})[0], DataType::Int64, {1, 5}, {5, 6, 1, 1, 1}) && again.fitted.size() == 1, "a trained model's characters are used as they are, on any rows");
    const std::string untrained = Refusal([&] { characters({0, 0, 0, 0}, false); });
    Check(Has(untrained, "Pin 't'") && Has(untrained, "Train it again"), "a model that says none is refused: " + untrained);
    const std::string none = Refusal([&] { characters({1, 1, 2, 2}); });
    Check(Has(none, "Pin 't'") && Has(none, "Train"), "and so are Train rows without a text: " + none);
    Check(!Refusal([&] { characters({0, 0, 0, 0}, true, learned.fitted, false); }).empty(), "a model that lowered its texts reads no others");
}

void TestNumberLists() {
    const Column text = Texts({"5 6 4", "[1]", "2,3,4,5", "7;8"});
    const Column stored = Lists<arrow::Int64Builder, int64_t>({std::vector<int64_t>{5, 6, 4}, std::vector<int64_t>{1}, std::vector<int64_t>{2, 3, 4, 5}, std::vector<int64_t>{7, 8}});
    const Column reals = Lists<arrow::DoubleBuilder, double>({std::vector<double>{5, 6, 4}, std::vector<double>{1}, std::vector<double>{2, 3, 4, 5}, std::vector<double>{7, 8}});
    for (const Column& column : {text, stored, reals, InChunks(stored, 3), InChunks(text, 1)}) {
        Loader loader(TableOf({{"d", column}}), "d: number_list(d); whole: number_list(d) as=int32; long: number_list(d) as=int64 cut=2; last: number_list(d) shorter=last");
        const auto fields = loader.Read({1, 0});
        const bool same = Is(fields[0], DataType::Float32, {2, 3}, {1, 0, 0, 5, 6, 4}) && Is(fields[1], DataType::Int32, {2, 3}, {1, 0, 0, 5, 6, 4}) &&
                          Is(fields[2], DataType::Int64, {2, 2}, {1, 0, 5, 6}) && Is(fields[3], DataType::Float32, {2, 3}, {1, 1, 1, 5, 6, 4});
        Check(same && ValuesOf(fields[0].lengths) == std::vector<double>{1, 3} && ValuesOf(fields[2].lengths) == std::vector<double>{1, 2},
              "lists of different length, stored as " + column->type()->ToString() + " in " + std::to_string(column->num_chunks()) + " chunks");
    }
    const std::string part = Refusal([] { Loader(TableOf({{"d", Texts({"1 2", "1.5 2"})}}), "d: number_list(d) as=int32"); });
    Check(Has(part, "row 1 holds 1.5") && Has(part, "float32"), "a fraction is not rounded: " + part);
    Check(Has(Refusal([] { Loader(TableOf({{"d", Lists<arrow::DoubleBuilder, double>({std::vector<double>{3e10}})}}), "d: number_list(d) as=int32"); }), "row 0 holds"),
          "a number too large for Int32 is refused");
    const Column unsigned_whole = Lists<arrow::UInt64Builder, uint64_t>({std::vector<uint64_t>{9223372036854775807ull}, std::vector<uint64_t>{18446744073709551615ull}});
    Check(Has(Refusal([&] { Loader(TableOf({{"d", unsigned_whole}}), "d: number_list(d) as=int64"); }), "row 1 holds"), "and an unsigned one too large for Int64, which would be -1");
    Check(Has(Refusal([] { Loader(TableOf({{"d", Texts({"9007199254740993"})}}), "d: number_list(d) as=int64"); }), "row 0 holds"), "and a text whose last digit a double loses");
    Loader edges(TableOf({{"d", Texts({"-2147483648 2147483647"})}, {"i", Lists<arrow::Int64Builder, int64_t>({std::vector<int64_t>{-9007199254740993, 9007199254740993}})}}),
                 "d: number_list(d) as=int32; i: number_list(i) as=int64");
    const auto kept = edges.Read({0});
    Check(ValuesOf(kept[0].values) == std::vector<double>{-2147483648.0, 2147483647.0} && kept[1].values.Data<int64_t>()[1] == 9007199254740993, "the least and the largest that fit are kept to the last digit");
    const std::string word = Refusal([] { Loader(TableOf({{"d", Texts({"1 2", "1 two"})}}), "d: number_list(d)"); });
    Check(Has(word, "'1 two'") && Has(word, "Pin 'd', column 'd': row 1"), "a word in a list is refused: " + word);
    Loader empty(TableOf({{"d", Texts({"[]", "1 2"})}}), "d: number_list(d) shorter=last");
    const auto fields = empty.Read({0});
    Check(Is(fields[0], DataType::Float32, {1, 1}, {0}) && ValuesOf(fields[0].lengths) == std::vector<double>{0}, "an empty list has length 0 and one filled step");
    const auto fixed = std::make_shared<arrow::FixedSizeListBuilder>(arrow::default_memory_pool(), std::make_shared<arrow::FloatBuilder>(), 2);
    for (int i = 0; i < 3; ++i) {
        Must(fixed->Append());
        for (int k = 0; k < 2; ++k) Must(static_cast<arrow::FloatBuilder*>(fixed->value_builder())->Append(static_cast<float>(10 * i + k)));
    }
    Loader pairs(TableOf({{"d", InChunks(std::make_shared<arrow::ChunkedArray>(Finished(*fixed)), 2)}}), "d: number_list(d)");
    Check(Is(pairs.Read({2, 1})[0], DataType::Float32, {2, 2}, {20, 21, 10, 11}), "lists of one fixed length are read where they lie");
}

void TestMissing() {
    // One refusal for every pin, in the words training has.
    const auto table = TableOf({{"a", Reals({1, std::nan(""), std::nullopt})}, {"t", Texts({"x", "", "y"})}, {"y", Whole({1, std::nullopt, 0})},
                                {"d", Lists<arrow::DoubleBuilder, double>({std::vector<double>{1, std::nan("")}, std::vector<double>{1}, std::nullopt})}});
    try {
        Loader(table, "Data: numbers(*); t: text(t); d: number_list(d); again: number_list(d); Labels: category(*label)", "y");
        Check(false, "missing cells are refused");
    } catch (const MissingValuesError& e) {
        std::map<std::string, int64_t> rows;
        for (const MissingColumn& column : e.Columns()) rows[column.name] = column.rows;
        Check(rows == std::map<std::string, int64_t>{{"a", 2}, {"t", 1}, {"d", 2}, {"y", 1}} && e.Columns().size() == 4, std::string("missing cells are refused, each column once: ") + e.what());
        Check(std::any_of(e.Columns().begin(), e.Columns().end(), [](const MissingColumn& c) { return c.name == "y" && c.label; }), "and the label is named as the label");
    }
    const std::string twins = Refusal([] { Loader(TableOf({{"x", Reals({1, 2})}, {"x", Reals({3, std::nan("")})}}), "Data: numbers(*)"); });
    Check(Has(twins, "'x' 1 row"), "of two columns of one name the second's empty cells are seen too: " + twins);
    Check(!Refusal([] { Loader(TableOf({{"t", Texts({std::nullopt, std::nullopt})}}), "t: category(t)"); }).empty(), "a column with only empty cells is refused");
}

void TestPreparedAgain() {
    // One set, split twice, as folds are: nothing of the first split is left.
    const auto table = TableOf({{"who", Texts({"b", "c", "a"})}, {"t", Texts({"aaaaaaaa", "a", "b"})}, {"l", Texts({"1 2 3 4", "1", "2"})}});
    Loader loader(table, "who: category(who); t: text(t) shorter=set; l: number_list(l) shorter=set", "", {0, 3, 0});
    std::vector<FittedStep> fitted;
    const std::vector<int8_t> other = {3, 0, 0};
    PartPreparation preparation;
    preparation.parts = other;
    preparation.fitted = &fitted;
    const std::string refused = Refusal([&] { loader.readers->Prepare(preparation); });
    Check(refused.empty(), "readers prepared for another split number its own Train rows: " + refused);
    if (!refused.empty()) return;
    const auto fields = loader.Read({1, 2});
    Check(Is(fields[0], DataType::Int64, {2}, {1, 0}) && fitted.size() == 1 && fitted[0].text.at("values") == std::vector<std::string>{"a", "c"}, "with the values they hold");
    Check(fields[1].values.Shape() == std::vector<size_t>{2, 1} && fields[2].values.Shape() == std::vector<size_t>{2, 1}, "and are as wide as its longest row, not the first split's");
}

void TestRefusals() {
    const auto table = TableOf({{"t", Texts({"1", "abc"})}, {"day", Cells<arrow::Date32Builder, int32_t>({1, 2})}, {"f", Texts({"a.wav", "b.wav"})}});
    const std::string word = Refusal([&] { Loader(table, "Data: numbers(t)"); });
    Check(Has(word, "Pin 'Data', column 't': row 1 holds 'abc'"), "a word among numbers: " + word);
    const std::string date = Refusal([&] { Loader(table, "Data: numbers(day)"); });
    Check(Has(date, "date32"), "a date read as Numbers: " + date);
    for (const char* list : {"x: category(day)", "x: text(day)", "x: number_list(day)"}) Check(Has(Refusal([&] { Loader(table, list); }), "date32"), std::string("a date in ") + list);
    Check(Has(Refusal([&] { Loader(table, "x: numbers(gone)"); }), "reads no column"), "a column that is not there");
    Check(Has(Refusal([&] { Loader(table, "x: sound(f)"); }), "no reader"), "a type without a reader: " + Refusal([&] { Loader(table, "x: sound(f)"); }));
    Check(Has(Refusal([&] { Loader(table, "x: point_cloud(f)"); }), "plugin"), "a type that is not there");
    Check(Has(Refusal([&] { Loader(table, "x: text(f)", "", {0}); }), "the split names 1 rows"), "a split of another set");

    PartSource source;
    source.table = TableOf({{"t", Texts(std::vector<std::optional<std::string>>(20000, "1 2"))}});
    source.pin.name = "t";
    source.pin.type = kNumberListType;
    source.pin.columns = {"t"};
    source.columns = {0};
    std::vector<std::unique_ptr<PartReader>> one;
    one.push_back(MakePartReader(source));
    PartReaders readers(std::move(one), 20000);
    int asked = 0;
    PartPreparation stop;
    stop.stopped = [&] { return ++asked > 2; };
    Check(!readers.Prepare(stop) && asked == 3, "a stop is taken while the rows are read");
    stop.stopped = {};
    const Rows last = {19999};
    Check(readers.Prepare(stop) && ValuesOf(readers.Read({last})[0].values) == std::vector<double>{1, 2}, "and the same readers can be prepared again");
}

// A reader made outside: {points, 3}, its rows' steps drawn from the round, its
// steps fitted to another pin's, or made on the device.
class PointsReader final : public PartReader {
public:
    PointsReader(const PartSource& source, std::string other, bool device) : PartReader(source), other_(std::move(other)), device_(device) {
        format_.row = {3};
        format_.steps = true;
        format_.longest = 4;
        format_.filler = -1.0;
    }
    std::vector<std::string> Reads() const override { return other_.empty() ? std::vector<std::string>{} : std::vector<std::string>{other_}; }
    bool Prepare(const PartPreparation& preparation) override {
        if (!other_.empty()) base_ = preparation.prepared->at(other_);
        return true;
    }
    void Lengths(const BatchRows& batch, int32_t* lengths) const override {
        if (base_) return base_->Lengths(batch, lengths);
        for (size_t i = 0; i < batch.rows.size(); ++i) lengths[i] = static_cast<int32_t>((batch.rows[i] + (batch.training ? batch.round : 0)) % 4 + 1);
    }
    void Write(const BatchRows& batch, std::span<const int32_t> lengths, size_t steps, std::byte* out, PartScratch&) const override {
        auto* values = reinterpret_cast<float*>(out);
        for (size_t i = 0; i < batch.rows.size(); ++i) std::fill_n(values + i * steps * 3, static_cast<size_t>(lengths[i]) * 3, static_cast<float>(batch.rows[i]));
    }
    bool WriteOnDevice(const BatchRows& batch, std::span<const int32_t>, size_t steps, Tensor& values) const override {
        if (device_) values = Tensor({batch.rows.size(), steps, 3}, DataType::Float32);
        return device_;
    }

private:
    std::string other_;
    bool device_;
    const PartReader* base_ = nullptr;
};

void TestReaderFromOutside() {
    TypeOfData cloud;
    cloud.id = "point_cloud";
    cloud.word = "Point cloud";
    cloud.recognise = [](const ColumnSample& s) { return GuessByExtension(s, [](std::string_view e) { return e == ".ply"; }, "point files"); };
    cloud.join = TypeOfData::Join::Fill;
    cloud.axes = {"points", "coordinates"};
    cloud.stored_as = {DataType::Float32};
    cloud.shorter_rows = {{"far", "filled up with points far away"}};
    cloud.cut_unit = "points";
    cloud.provider = "test";
    cloud.make_reader = [](const PartSource& source) -> std::unique_ptr<PartReader> {
        const std::string& name = source.pin.name;
        return std::make_unique<PointsReader>(source, name == "copy" ? "scan" : name == "lost" ? "nobody" : "", name == "device");
    };
    TypesOfData::Instance().Register(cloud);
    const auto table = TableOf({{"file", Texts({"a.ply", "b.ply", "c.ply"})}});
    // "copy" reads the lengths of "scan", which comes after it in the list.
    Loader loader(table, "copy: point_cloud(file); scan: point_cloud(file); device: point_cloud(file)");
    const Rows rows = {0, 1};
    const auto fields = loader.readers->Read({rows});
    Check(Is(fields[1], DataType::Float32, {2, 2, 3}, {0, 0, 0, -1, -1, -1, 1, 1, 1, 1, 1, 1}), "a type from outside gives its batch, filled with its own value");
    Check(Is(fields[0], DataType::Float32, {2, 2, 3}, {0, 0, 0, -1, -1, -1, 1, 1, 1, 1, 1, 1}) && ValuesOf(fields[0].lengths) == ValuesOf(fields[1].lengths),
          "a pin made from another one is prepared after it and has its lengths");
    Check(fields[2].values.Shape() == std::vector<size_t>{2, 2, 3} && fields[2].HasLengths(), "a reader that makes its batch on the device is asked for all of it");
    BatchRows later{rows, true, 2, 0};
    Check(ValuesOf(loader.readers->Read(later)[1].lengths) == std::vector<double>{3, 4}, "a random draw follows the epoch");
    later.training = false;
    Check(ValuesOf(loader.readers->Read(later)[1].lengths) == std::vector<double>{1, 2}, "and Validation draws nothing");
    Check(loader.readers->Find("scan") && !loader.readers->Find("nobody"), "a pin's reader is found by its name");
    const std::string lost = Refusal([&] { Loader(table, "lost: point_cloud(file)"); });
    Check(Has(lost, "'nobody'"), "a pin made from one the model does not read: " + lost);
    TypesOfData::Instance().RemoveByProvider("test");
}

void TestSpeed() {
    // 200,000 rows: what is done once, and a batch of 256.
    constexpr size_t kRows = 200000;
    std::vector<std::optional<std::string>> words, texts, lists;
    std::vector<std::optional<double>> numbers;
    for (size_t i = 0; i < kRows; ++i) {
        words.push_back("class " + std::to_string(i % 50));
        texts.push_back(std::string(20 + i % 100, static_cast<char>('a' + i % 26)));
        lists.push_back("5 6 4 " + std::to_string(i % 90));
        numbers.push_back(static_cast<double>(i));
    }
    std::vector<std::pair<std::string, Column>> columns = {{"w", Texts(words)}, {"t", Texts(texts)}, {"l", Texts(lists)}};
    for (int c = 0; c < 50; ++c) columns.emplace_back("n" + std::to_string(c), Reals(numbers));
    const auto table = TableOf(columns);
    const auto ms = [](auto start) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(); };
    for (const char* list : {"Data: numbers(*)", "w: category(w)", "t: text(t)", "l: number_list(l)"}) {
        auto start = std::chrono::steady_clock::now();
        Loader loader(table, list);
        const double prepared = ms(start);
        Rows rows(256);
        start = std::chrono::steady_clock::now();
        for (uint32_t batch = 0; batch < 200; ++batch) {
            for (uint32_t i = 0; i < 256; ++i) rows[i] = (batch * 7919u + i * 104729u) % static_cast<uint32_t>(kRows);
            loader.Read(rows);
        }
        std::printf("%-18s once %.0f ms, a batch of 256 rows %.3f ms\n", list, prepared, ms(start) / 200.0);
    }
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_part_reader")) return 1;
    try {
        TestNumbers();
        TestCategory();
        TestText();
        TestNumberLists();
        TestMissing();
        TestPreparedAgain();
        TestRefusals();
        TestReaderFromOutside();
        TestSpeed();
    } catch (const std::exception& e) {
        Check(false, std::string("stopped by: ") + e.what());
    }
    std::printf(failures == 0 ? "All tests passed\n" : "%d tests failed\n", failures);
    return failures == 0 ? 0 : 1;
}
