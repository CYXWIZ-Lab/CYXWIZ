// The batches of a Data Loader's pins (core/pins_batcher.h): a part a wired
// pin, rows of one size stacked and the others filled up with their lengths
// beside; which rows make a batch is the row order's, so seeds, resume, class
// balancing, a weight column and similar lengths work as for every other set;
// what cannot be read is refused before the first batch; and a type registered
// here is batched as the built-in ones are.

#include "data_column_test_util.h"
#include "oracle/oracle_test.h"

#include "core/missing_values.h"
#include "core/paired_speech_text.h"
#include "core/pins_batcher.h"
#include "core/table_row_facts.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>

using namespace cyxwiz;
using namespace data_columns_test;

namespace {

using Ids = std::vector<int64_t>;

struct Given {
    std::string label;
    std::vector<int8_t> parts;  // empty: every row is a Train row
    RowOrderSettings order;
    std::string classes_pin{}, weights{};
    std::string classes_column{};  // the classes of a pin nothing is wired to
};

std::shared_ptr<PinsBatcher> Batches(const std::shared_ptr<arrow::Table>& table, const std::string& list, Given given = {}) {
    std::vector<DataPin> pins;
    std::string error;
    if (!ParsePins(list, pins, error)) throw std::runtime_error(error);
    ColumnSettings settings;
    settings.label = given.label;
    const SetColumns set = TableColumns(*table->schema(), settings);
    PinsSource source;
    source.table = table;
    source.parts = given.parts.empty() ? std::vector<int8_t>(static_cast<size_t>(table->num_rows()), 0) : given.parts;
    source.order = given.order;
    source.classes_pin = given.classes_pin;
    const auto reader = [&](const DataPin& pin, std::vector<int> columns) {
        PartSource part;
        part.pin = pin;
        part.table = table;
        part.columns = std::move(columns);
        return MakePartReader(part);
    };
    for (size_t i = 0; i < pins.size(); ++i) source.readers.push_back(reader(pins[i], ColumnsOfPin(pins, i, set)));
    if (!given.classes_column.empty()) {
        DataPin pin;
        pin.name = pin.type = kCategoryType;
        pin.columns = {given.classes_column};
        source.classes = reader(pin, {table->schema()->GetFieldIndex(given.classes_column)});
    }
    if (!given.weights.empty()) {
        std::vector<size_t> rows(source.parts.size());
        std::iota(rows.begin(), rows.end(), size_t{0});
        source.weights = TableRowWeights(*table, given.weights, rows);
        source.order.loader.weight_column = given.weights;
    }
    return std::make_shared<PinsBatcher>(std::move(source));
}

RowOrderSettings Order(int batch_size, bool shuffle = false, uint32_t seed = 7) {
    RowOrderSettings order;
    order.batch_size = batch_size;
    order.shuffle = shuffle;
    order.seed = seed;
    return order;
}

// The rows of each batch of the pass.
std::vector<Ids> Pass(PinsBatcher& batcher, size_t most = 1000) {
    std::vector<Ids> batches;
    while (!batcher.IsEpochComplete() && batches.size() < most) {
        const Batch batch = batcher.GetNextBatch();
        batches.push_back(batch.row_ids);
        if (batch.size != batch.row_ids.size() || batch.last != batcher.IsEpochComplete()) throw std::runtime_error("a batch says another size or end than its rows");
    }
    return batches;
}
Ids Together(const std::vector<Ids>& batches) {
    Ids rows;
    for (const Ids& batch : batches) rows.insert(rows.end(), batch.begin(), batch.end());
    return rows;
}
template <typename T>
std::vector<T> Of(const Tensor& tensor) {
    return {tensor.Data<T>(), tensor.Data<T>() + tensor.NumElements()};
}

// 12 rows: x, y numbers; who a name; t a text of 1 to 4 characters; w a weight.
std::shared_ptr<arrow::Table> People() {
    std::vector<std::optional<double>> x, y, w;
    std::vector<std::optional<std::string>> who, t;
    for (int i = 0; i < 12; ++i) {
        x.push_back(i);
        y.push_back(100 + i);
        w.push_back(i < 6 ? 0.0 : 1.0);
        who.push_back(i < 9 ? "ann" : "bo");
        t.push_back(std::string(static_cast<size_t>(i % 4 + 1), 'a'));
    }
    return TableOf({{"x", Reals(x)}, {"y", Reals(y)}, {"w", Reals(w)}, {"who", Texts(who)}, {"t", Texts(t)}});
}

void TestBatch() {
    const auto table = People();
    auto batcher = Batches(table, "t: text(t); Numbers: numbers(x, y); who: category(who)", {"", {}, Order(5)});
    const Batch batch = batcher->GetNextBatch();
    Check(batch.HasFields() && batch.fields.size() == 3 && batch.size == 5 && batch.row_ids == Ids{0, 1, 2, 3, 4} && !batch.last, "a batch has a part a pin, in the order of the pins, and its rows' numbers");
    const BatchField *text = batch.FindField("t"), *numbers = batch.FindField("Numbers"), *who = batch.FindField("who");
    Check(text && text->values.Shape() == std::vector<size_t>{5, 4} && Of<int32_t>(text->lengths) == std::vector<int32_t>{1, 2, 3, 4, 1}, "texts are filled up to the batch's longest, their lengths beside");
    Check(numbers && numbers->values.Shape() == std::vector<size_t>{5, 2} && Of<float>(numbers->values) == std::vector<float>{0, 100, 1, 101, 2, 102, 3, 103, 4, 104} && !numbers->HasLengths(), "numbers are stacked");
    Check(who && who->values.Shape() == std::vector<size_t>{5} && Of<int64_t>(who->values) == std::vector<int64_t>(5, 0), "a category is a class number a row");
    const auto rest = Pass(*batcher);
    Check(rest == std::vector<Ids>{{5, 6, 7, 8, 9}, {10, 11}} && batcher->GetNumBatches() == 3 && batcher->GetNumSamples() == 12, "every row comes once, the last batch with those left");
    Check(batcher->GetNextBatch().size == 0, "past the end there is none");
    const auto asked = batcher->GetSourceSamples({11, 0});
    Check(asked && Of<float>(asked->fields[1].values) == std::vector<float>{11, 111, 0, 100} && Of<int64_t>(asked->fields[2].values) == std::vector<int64_t>{1, 0}, "single rows can be asked for");
    Check(Has(Refusal([&] { batcher->GetSourceSamples({12}); }), "outside"), "but none that is not there");
}

void TestParts() {
    // 6 Train, 3 Validation, 2 Test; row 11 is in no part.
    const std::vector<int8_t> parts = {0, 0, 0, 1, 1, 1, 2, 2, 0, 0, 0, 9};
    auto batcher = Batches(People(), "t: text(t); who: category(who)", {"", parts, Order(4)});
    Check(Together(Pass(*batcher)) == Ids{0, 1, 2, 8, 9, 10}, "Train reads its own rows");
    for (const auto& [phase, rows] : std::map<BatcherPhase, Ids>{{BatcherPhase::Val, {3, 4, 5}}, {BatcherPhase::Test, {6, 7}}}) {
        batcher->SetPhase(phase);
        batcher->Reset();
        Check(batcher->HasPhase(phase) && Together(Pass(*batcher)) == rows, "and " + std::string(phase == BatcherPhase::Val ? "Validation" : "Test") + " its own, in file order");
    }
    Check(batcher->SourceSamplePart(3) == BatcherPhase::Val && !batcher->SourceSamplePart(11) && Has(Refusal([&] { batcher->GetSourceSamples({11}); }), "no part"), "a row in no part is not read");
    auto unseen = Batches(People(), "who: category(who)", {"", {0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1}, Order(4)});
    Check(Has(Refusal([&] { unseen->GetNextBatch(); }), "'bo'"), "a value only Validation rows hold is refused by its name");

    auto nothing = Batches(People()->Slice(0, 0), "Data: numbers(x)", {"", {}, Order(4)});
    Check(nothing->GetNumBatches() == 0 && nothing->IsEpochComplete() && nothing->GetNextBatch().size == 0 && !nothing->HasPhase(BatcherPhase::Train), "a set without rows has no batches");
    auto one = Batches(People()->Slice(3, 1), "Data: numbers(x); t: text(t)", {"", {}, Order(4, true)});
    const Batch only = one->GetNextBatch();
    Check(only.size == 1 && only.last && Of<float>(only.fields[0].values) == std::vector<float>{3} && only.fields[1].values.Shape() == std::vector<size_t>{1, 4}, "one row is a batch of one");
    auto wide = Batches(People(), "Data: numbers(x)", {"", {}, Order(500, true)});
    Check(wide->GetNextBatch().size == 12 && wide->IsEpochComplete(), "a batch larger than the set holds all of it");
    RowOrderSettings whole = Order(5);
    whole.drop_last = true;
    auto dropped = Batches(People(), "Data: numbers(x)", {"", {}, whole});
    Check(dropped->GetNumBatches() == 2 && Together(Pass(*dropped)).size() == 10, "Drop last leaves out the short batch");
}

void TestOrder() {
    const auto table = People();
    const char* list = "Data: numbers(x); t: text(t); who: category(who)";
    const auto epoch = [&](uint64_t seed, size_t skip = 0, uint32_t loader_seed = 7) {
        auto batcher = Batches(table, list, {"", {}, Order(5, true, loader_seed)});
        batcher->BeginEpoch(seed);
        batcher->SkipBatches(skip);
        return Pass(*batcher);
    };
    const auto rows = epoch(41);
    // The one order every type of data has: the same rows as a set of files or a table gets.
    SplitRowOrder order("test", 5, true, 7);
    SampleSplitParts parts;
    parts.train.resize(12);
    std::iota(parts.train.begin(), parts.train.end(), size_t{0});
    order.SetParts(parts);
    order.SetEpochSeed(41);
    order.Reset();
    std::vector<Ids> expected;
    for (; !order.Complete(); order.Advance()) {
        const auto batch = order.BatchRows();
        expected.emplace_back(batch.begin(), batch.end());
    }
    Check(rows == expected && std::set<int64_t>(expected[0].begin(), expected[0].end()).size() == 5, "a seed gives the rows it gives every other set");
    Check(epoch(41) == rows && epoch(42) != rows, "the same seed the same rows, another seed others");
    auto resumed = epoch(41, 2);
    Check(resumed.size() == rows.size() - 2 && resumed.front() == rows[2], "an epoch gone on with after two batches reads what was left");
    Check(epoch(41, 99).empty(), "and nothing when all were read");

    // The values belong to their rows whatever the order.
    auto batcher = Batches(table, list, {"", {}, Order(5, true)});
    batcher->BeginEpoch(3);
    bool same = true;
    while (!batcher->IsEpochComplete()) {
        const Batch batch = batcher->GetNextBatch();
        const auto x = Of<float>(batch.fields[0].values);
        const auto lengths = Of<int32_t>(batch.fields[1].lengths);
        const auto who = Of<int64_t>(batch.fields[2].values);
        for (size_t i = 0; i < batch.size; ++i)
            same = same && x[i] == static_cast<float>(batch.row_ids[i]) && lengths[i] == batch.row_ids[i] % 4 + 1 && who[i] == (batch.row_ids[i] < 9 ? 0 : 1);
    }
    Check(same, "every part of a batch is of the same rows");
}

void TestLoaderSettings() {
    const auto table = People();
    RowOrderSettings balance = Order(4, true);
    balance.balance_mode = "oversample";
    auto even = Batches(table, "x: numbers(x); who: category(who)", {"", {}, balance, "who"});
    even->PrepareFittedSteps({}, true);
    even->BeginEpoch(5);
    std::map<bool, int> drawn;
    for (const int64_t row : Together(Pass(*even))) ++drawn[row >= 9];
    Check(drawn[false] == 9 && drawn[true] == 9, "Balance training classes draws the three rows of the smaller class as often as the nine");

    // No Train row of the class that comes second.
    auto missing = Batches(table, "x: numbers(x); who: category(who)", {"", {0, 0, 0, 0, 0, 0, 0, 0, 0, 9, 9, 9}, balance, "who"});
    missing->PrepareFittedSteps({}, true);
    missing->BeginEpoch(5);
    Check(Together(Pass(*missing)).size() == 9, "a class without a row changes nothing");
    // A pin nothing is wired to gives the order its classes, and the model nothing.
    auto unwired = Batches(table, "x: numbers(x)", {"", {0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2}, balance, "", "", "who"});
    unwired->PrepareFittedSteps({}, true);
    unwired->BeginEpoch(5);
    Check(Together(Pass(*unwired)).size() == 9, "and a value that only Validation and Test have is not refused where the model does not read it");

    auto weighed = Batches(table, "x: numbers(x)", {"", {}, Order(4, true), "", "w"});
    weighed->PrepareFittedSteps({}, true);
    weighed->BeginEpoch(5);
    const Ids rows = Together(Pass(*weighed));
    Check(rows.size() == 12 && *std::min_element(rows.begin(), rows.end()) >= 6, "a row of weight 0 is never drawn");

    // 96 texts of 1 to 8 characters, 4 a batch.
    std::vector<std::optional<std::string>> texts;
    for (int i = 0; i < 96; ++i) texts.push_back(std::string(static_cast<size_t>(i % 8 + 1), 'a'));
    const auto lines = TableOf({{"t", Texts(texts)}});
    const auto filled = [&](bool together) {
        RowOrderSettings similar = Order(4, true);
        similar.loader.similar_lengths = together;
        auto batcher = Batches(lines, "t: text(t)", {"", {}, similar});
        batcher->BeginEpoch(5);
        size_t cells = 0, characters = 0;
        while (!batcher->IsEpochComplete()) {
            const Batch batch = batcher->GetNextBatch();
            cells += batch.fields[0].values.NumElements();
            for (const int32_t length : Of<int32_t>(batch.fields[0].lengths)) characters += static_cast<size_t>(length);
        }
        return std::pair(characters, cells - characters);
    };
    const auto [read, apart] = filled(false);
    const auto [again, together] = filled(true);
    Check(read == 432 && again == 432 && together * 4 < apart, "Similar lengths together leaves less to fill up: " + std::to_string(together) + " cells for " + std::to_string(apart));

    // At most 6 characters a batch: the rows of 1 and 2 together, those of 3 and of 4 alone.
    const auto counted = [](const std::shared_ptr<arrow::Table>& table, const std::string& pins) {
        RowOrderSettings by_length = Order(4);
        by_length.loader.batch_by = LoaderSettings::CountBy::Length;
        by_length.loader.batch_length = 6;
        auto batcher = Batches(table, pins, {"", {}, by_length});
        batcher->PrepareFittedSteps({}, true);
        std::vector<size_t> sizes;
        for (const Ids& batch : Pass(*batcher)) sizes.push_back(batch.size());
        return sizes;
    };
    Check(counted(table, "t: text(t); x: numbers(x)") == std::vector<size_t>{2, 1, 1, 2, 1, 1, 2, 1, 1}, "Count by Length ends a batch by the texts' lengths");
    Check(counted(table, "x: numbers(x); who: category(who)") == std::vector<size_t>{4, 4, 4}, "and counts rows where every part has one size");
    // One row has the longest text, the three others longer lists than texts.
    const auto two = TableOf({{"t", Texts({{"aaaa"}, {"a"}, {"a"}, {"a"}})}, {"d", Texts({{"1"}, {"1 2 3"}, {"1 2 3"}, {"1 2 3"}})}});
    Check(counted(two, "t: text(t); d: number_list(d)") == std::vector<size_t>{1, 2, 1}, "a row is as long as the longest of its parts, whichever that is");

    // What the pins say of the rows is read after an epoch was begun and gone on with.
    const auto drawn_by = [&](size_t skip) {
        auto batcher = Batches(table, "x: numbers(x); who: category(who)", {"", {}, balance, "who"});
        batcher->BeginEpoch(5);
        batcher->SkipBatches(skip);
        return Pass(*batcher);
    };
    const auto whole = drawn_by(0), rest = drawn_by(2);
    Check(whole.size() == 5 && std::vector<Ids>(whole.begin() + 2, whole.end()) == rest, "an epoch gone on with keeps its place when its order reads the classes");
}

void TestNormalize() {
    // As a table's Data is: the numbers of that pin, and no other pin.
    std::vector<DataPin> pins;
    std::string error;
    ParsePins("a: numbers(x, y); b: numbers(x)", pins, error);
    PinsSource source;
    source.table = People();
    source.parts.assign(12, 0);
    source.order = Order(2);
    source.normalized = "a";
    source.column_names = {"x", "y"};
    const std::vector<std::vector<int>> columns = {{0, 1}, {0}};
    for (size_t i = 0; i < pins.size(); ++i) {
        PartSource part;
        part.pin = pins[i];
        part.table = source.table;
        part.columns = columns[i];
        source.readers.push_back(MakePartReader(part));
    }
    PinsBatcher batcher(std::move(source));
    RoleTransform transform;
    transform.normalize = true;
    transform.norm_mean = 1.0f;
    transform.norm_std = 2.0f;
    batcher.SetRoleTransform(transform);
    const Batch batch = batcher.GetNextBatch();
    Check(Of<float>(batch.fields[0].values) == std::vector<float>{-0.5f, 49.5f, 0.0f, 50.0f} && Of<float>(batch.fields[1].values) == std::vector<float>{0, 1}, "Normalize scales the pin it is wired to, and no other");
}

void TestRefusals() {
    const auto table = TableOf({{"t", Texts({"ab", "a", "b"})}, {"d", Texts({"1 2", "[]", "3"})}, {"x", Reals({1, std::nullopt, 3})}});
    auto empty = Batches(table, "d: number_list(d)", {"", {}, Order(2)});
    const std::string words = Refusal([&] { empty->GetNextBatch(); });
    Check(Has(words, "Pin 'd'") && Has(words, "row 1") && Has(words, "empty"), "a row without a step is refused before training: " + words);
    auto unread = Batches(table, "d: number_list(d)", {"", {0, 9, 0}, Order(2)});
    Check(unread->GetNextBatch().size == 2, "but not one the run does not read");
    auto missing = Batches(table, "x: numbers(x); t: text(t)", {"", {}, Order(2)});
    bool counted = false;
    try {
        missing->PrepareFittedSteps({}, true);
    } catch (const MissingValuesError& e) {
        counted = e.Columns().size() == 1 && e.Columns()[0].name == "x" && e.Columns()[0].rows == 1;
    }
    Check(counted, "empty cells are refused with their column and how many there are");
    const auto spaces = Batches(TableOf({{"t", Texts({"a", "  ", "b", " "})}}), "t: text(t)", {"", {0, 0, 0, 1}, Order(2)});
    const std::string nothing = Refusal([&] { spaces->PrepareFittedSteps({}, true); });
    Check(Has(nothing, "Pin 't': 2 rows hold nothing to read") && Has(nothing, "first row 1"), "a text of spaces alone is refused before the first batch: " + nothing);
    auto stopped = Batches(People(), "x: numbers(x); t: text(t)", {"", {}, Order(2)});
    Check(Has(Refusal([&] { stopped->PrepareFittedSteps({}, true, [] { return true; }); }), "stopped"), "a stop is taken while the data is read");
    PinsSource source;
    source.table = People();
    source.parts.assign(12, 0);
    source.order = Order(2);
    source.check = [](const PartReaders&, std::span<const int8_t>) { throw std::runtime_error("the model reads other rows"); };
    PinsBatcher checked(std::move(source));
    Check(Has(Refusal([&] { checked.PrepareFittedSteps({}, true); }), "other rows"), "what the model cannot read is asked before the first batch");
}

void TestFitted() {
    // A trained model's values and characters are used on other rows.
    auto first = Batches(People(), "who: category(who); t: text(t)", {"", {}, Order(12)});
    const auto steps = first->PrepareFittedSteps({}, true);
    Check(steps.size() == 2 && steps[0].node == "who" && steps[0].kind == kCategoryValues && steps[1].node == "t", "what a pin learned from the Train rows is kept under its name");
    Check(first->PrepareFittedSteps({}, false).size() == 2, "and is learned once");
    const auto others = TableOf({{"who", Texts({"bo", "bo"})}, {"t", Texts({"b", "a"})}});
    auto second = Batches(others, "who: category(who); t: text(t)", {"", {}, Order(2)});
    second->PrepareFittedSteps(steps, false);
    const Batch batch = second->GetNextBatch();
    Check(Of<int64_t>(batch.fields[0].values) == std::vector<int64_t>{1, 1} && Of<int64_t>(batch.fields[1].values) == std::vector<int64_t>{1, 4}, "a trained model's classes and characters number the rows of another set");
    auto third = Batches(others, "who: category(who)", {"", {}, Order(2)});
    Check(Has(Refusal([&] { third->PrepareFittedSteps({}, false); }), "who"), "without them it is refused, not numbered again");

    // A column of numbers in a file is one of texts in another.
    const auto refused = [](const Column& learned, const Column& now) {
        auto model = Batches(TableOf({{"who", learned}}), "who: category(who)", {"", {}, Order(2)});
        const auto known = model->PrepareFittedSteps({}, true);
        auto other = Batches(TableOf({{"who", now}}), "who: category(who)", {"", {}, Order(2)});
        return Refusal([&] { other->PrepareFittedSteps(known, false); });
    };
    Check(Has(refused(Whole({1, 2}), Texts({"1", "2"})), "learned its values as numbers, and the column holds texts"), "numbers learned and texts given are told apart from unknown values");
    Check(Has(refused(Texts({"1", "2"}), Whole({1, 2})), "learned its values as texts, and the column holds numbers"), "and so the other way round");
}

void TestItems() {
    const auto table = TableOf({{"t", Texts({"ab", "a", "ab", "b"})}, {"x", Reals({1, 2, 2, 1})}});
    auto batcher = Batches(table, "t: text(t); x: numbers(x)", {"", {}, Order(2)});
    std::vector<int32_t> items;
    std::string error;
    Check(!batcher->ItemNumbersAtRows("t", {0}, items, error), "rows are compared once they were read");
    batcher->PrepareFittedSteps({}, true);
    Check(batcher->ItemNumbersAtRows("t", {0, 1, 2, 3}, items, error) && items == std::vector<int32_t>{0, 1, 0, 2}, "rows of one text are one item");
    Check(batcher->ItemNumbersAtRows("x", {3, 2, 1, 0}, items, error) && items == std::vector<int32_t>{0, 1, 1, 0}, "and so are rows of one number");
    Check(!batcher->ItemNumbersAtRows("who", {0}, items, error) && Has(error, "who"), "a part that is not there is refused");

    // Thousands of short texts and a very long one: the short ones take no room for its length.
    std::vector<std::optional<std::string>> texts;
    std::vector<int32_t> expected;
    for (int i = 0; i < 5000; ++i) {
        texts.push_back(i == 2500 ? std::string(3000000, 'a') : "text " + std::to_string(i % 1000));
        expected.push_back(i < 1000 ? i : i == 2500 ? 1000 : i % 1000);
    }
    std::vector<int64_t> every(texts.size());
    std::iota(every.begin(), every.end(), int64_t{0});
    auto many = Batches(TableOf({{"t", Texts(texts)}}), "t: text(t)", {"", {}, Order(2)});
    many->PrepareFittedSteps({}, true);
    const std::string stopped = Refusal([&] { many->ItemNumbersAtRows("t", every, items, error); });
    Check(stopped.empty() && items == expected, "and a long text among short ones is one more " + stopped);
}

// A type from outside: three numbers a row, drawn anew every epoch.
class DiceReader final : public PartReader {
public:
    explicit DiceReader(const PartSource& source) : PartReader(source) { format_.row = {3}; }
    bool Prepare(const PartPreparation&) override { return true; }
    void Write(const BatchRows& batch, std::span<const int32_t>, size_t, std::byte* out, PartScratch&) const override {
        auto* values = reinterpret_cast<float*>(out);
        for (size_t i = 0; i < batch.rows.size(); ++i)
            for (size_t k = 0; k < 3; ++k) values[3 * i + k] = static_cast<float>(batch.training ? batch.round * 1000 + batch.first + i : batch.rows[i]);
    }
};

// One that draws from the epoch's own generator, as many numbers a row as it
// learns when it is prepared.
class ShakenReader final : public PartReader {
public:
    explicit ShakenReader(const PartSource& source) : PartReader(source) { format_.row = {1}; }
    bool Prepare(const PartPreparation&) override {
        a_row_ = 3;
        return true;
    }
    bool Draws() const override { return true; }
    void PassOver(size_t rows, std::mt19937& draws) const override { draws.discard(rows * a_row_); }
    void Write(const BatchRows& batch, std::span<const int32_t>, size_t, std::byte* out, PartScratch&) const override {
        for (size_t i = 0; i < batch.rows.size(); ++i) {
            float drawn = -1.0f;
            for (size_t k = 0; batch.draws && k < a_row_; ++k) drawn = static_cast<float>((*batch.draws)() % 100000u);
            reinterpret_cast<float*>(out)[i] = drawn;
        }
    }

private:
    size_t a_row_ = 0;
};

// An epoch is gone on with in its middle with the changes it would have had,
// whether the batches are passed over before the data is read or after.
void TestDraws() {
    TypeOfData shaken;
    shaken.id = "shaken";
    shaken.word = "Shaken";
    shaken.recognise = [](const ColumnSample&) { return TypeGuess{}; };
    shaken.axes = {"shaken"};
    shaken.stored_as = {DataType::Float32};
    shaken.provider = "test";
    shaken.make_reader = [](const PartSource& source) -> std::unique_ptr<PartReader> { return std::make_unique<ShakenReader>(source); };
    TypesOfData::Instance().Register(shaken);
    bool alike = true;
    const auto rest = [&](PinsBatcher& batcher) {
        std::vector<float> values;
        while (!batcher.IsEpochComplete()) {
            const Batch batch = batcher.GetNextBatch();
            const auto one = Of<float>(batch.fields[0].values);
            alike = alike && one == Of<float>(batch.fields[1].values);
            values.insert(values.end(), one.begin(), one.end());
            for (const int64_t row : batch.row_ids) values.push_back(static_cast<float>(row));
        }
        return values;
    };
    for (const bool by_class : {false, true}) {
        Given given{"", {0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1}, Order(4, true), "who"};
        if (by_class) given.order.loader.rows_per_class = 2;
        const auto make = [&] { return Batches(People(), "one: shaken(t); two: shaken(t); who: category(who)", given); };
        const std::string rows = by_class ? ", rows by class" : "";
        const auto whole = make();
        whole->PrepareFittedSteps({}, true);
        whole->BeginEpoch(7);
        whole->GetNextBatch();
        const std::vector<float> expected = rest(*whole);
        const auto after = make(), before = make();
        after->PrepareFittedSteps({}, true);
        after->BeginEpoch(7);
        after->SkipBatches(1);
        before->BeginEpoch(7);
        before->SkipBatches(1);
        before->PrepareFittedSteps({}, true);
        Check(!expected.empty() && rest(*after) == expected, "an epoch gone on with in its middle draws what it would have drawn" + rows);
        Check(rest(*before) == expected, "and so when the batches are passed over before the data is read" + rows);
        whole->SetPhase(BatcherPhase::Val);
        whole->Reset();
        const Batch held_out = whole->GetNextBatch();
        Check(held_out.size == 2 && Of<float>(held_out.fields[0].values) == std::vector<float>{-1.0f, -1.0f}, "Validation draws nothing" + rows);
        whole->SetPhase(BatcherPhase::Train);
        whole->BeginEpoch(7);
        whole->GetNextBatch();
        Check(rest(*whole) == expected, "and the epoch begun again with its seed is the same" + rows);
        whole->BeginEpoch(8);
        whole->GetNextBatch();
        Check(rest(*whole) != expected, "another one is not" + rows);
    }
    Check(alike, "two pins draw alike for a row");
    TypesOfData::Instance().RemoveByProvider("test");
}

// One that finds out as it is prepared that it cannot give some rows.
class HolesReader final : public PartReader {
public:
    explicit HolesReader(const PartSource& source) : PartReader(source) { format_.row = {1}; }
    bool Prepare(const PartPreparation&) override { return true; }
    std::vector<uint32_t> RowsNotRead(std::string& why) const override {
        why = "the thing of row 2 is gone";
        return {2, 5, 9, 11};
    }
    bool CanLoseRows() const override { return true; }
    void Write(const BatchRows& batch, std::span<const int32_t>, size_t, std::byte* out, PartScratch&) const override {
        for (size_t i = 0; i < batch.rows.size(); ++i) reinterpret_cast<float*>(out)[i] = static_cast<float>(batch.rows[i]);
    }
};

// Rows that leave their part when the data is read: the batches are those of a
// split that never had them, whatever the Data Loader is set to.
void TestRowsLeftOut() {
    TypeOfData holes;
    holes.id = "holes";
    holes.word = "Holes";
    holes.recognise = [](const ColumnSample&) { return TypeGuess{}; };
    holes.axes = {"holes"};
    holes.stored_as = {DataType::Float32};
    holes.provider = "test";
    holes.make_reader = [](const PartSource& source) -> std::unique_ptr<PartReader> { return std::make_unique<HolesReader>(source); };
    TypesOfData::Instance().Register(holes);
    const std::vector<std::pair<std::string, std::function<void(Given&)>>> settings = {
        {"in file order", [](Given& g) { g.order.shuffle = false; }},
        {"mixed", [](Given&) {}},
        {"the short batch left out", [](Given& g) { g.order.drop_last = true; }},
        {"half the rows", [](Given& g) { g.order.loader.rows = LoaderSettings::Rows::Share, g.order.loader.rows_share = 0.5; }},
        {"one batch", [](Given& g) { g.order.loader.rows = LoaderSettings::Rows::OneBatch; }},
        {"rows by class", [](Given& g) { g.order.loader.rows_per_class = 2, g.order.batch_size = 4; }},
        {"classes evened out", [](Given& g) { g.order.balance_mode = "oversample"; }},
        {"similar lengths", [](Given& g) { g.order.loader.similar_lengths = true; }},
        {"counted by length", [](Given& g) { g.order.loader.batch_by = LoaderSettings::CountBy::Length, g.order.loader.batch_length = 8; }},
        {"by weight", [](Given& g) { g.weights = "w"; }},
        {"views and a number of batches", [](Given& g) { g.order.loader.views_per_row = 2, g.order.loader.batches_per_epoch = 5; }},
    };
    std::string other;
    for (const auto& [name, set] : settings) {
        Given given{"", {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0}, Order(3, true), "who"};
        set(given);
        Given without = given;
        for (const size_t row : {2, 5, 9, 11}) without.parts[row] = -1;
        const auto found = Batches(People(), "h: holes(t); t: text(t); who: category(who)", given);
        const auto never = Batches(People(), "x: numbers(x); t: text(t); who: category(who)", without);
        found->PrepareFittedSteps({}, true);
        never->PrepareFittedSteps({}, true);
        for (const uint64_t seed : {3, 4}) {
            found->BeginEpoch(seed), never->BeginEpoch(seed);
            if (found->GetNumBatches() != never->GetNumBatches() || found->GetNumSamples() != never->GetNumSamples() || Pass(*found) != Pass(*never)) other += " " + name + ";";
        }
        const auto late = Batches(People(), "h: holes(t); t: text(t); who: category(who)", given);
        late->BeginEpoch(4), never->BeginEpoch(4);
        late->SkipBatches(1), never->SkipBatches(1);
        late->PrepareFittedSteps({}, true);
        if (Pass(*late) != Pass(*never)) other += " " + name + ", gone on with;";
        found->SetPhase(BatcherPhase::Val);
        found->Reset();
        if (Together(Pass(*found)) != Ids{8}) other += " " + name + ", Validation;";
    }
    Check(other.empty(), "rows that cannot be read leave the batches of a split without them:" + other);

    // What the other pins learn, and are refused for, is of the rows that stay,
    // whatever the order of the pins.
    std::vector<std::string> who(12, "ann"), said(12, "ab");
    who[2] = "only here", said[5] = "xyz", who[9] = "never in Train", said[11] = "  ";
    const auto fewer = TableOf({{"who", Texts({who.begin(), who.end()})}, {"t", Texts({said.begin(), said.end()})}, {"x", Reals(std::vector<std::optional<double>>(12, 1.0))}});
    const auto last = Batches(fewer, "who: category(who); t: text(t); h: holes(x)", {"", {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0}, Order(3)});
    std::vector<FittedStep> learned;
    const std::string refused = Refusal([&] { learned = last->PrepareFittedSteps({}, true); });
    const FittedStep* names = FindFittedStep(learned, kCategoryValues, "who");
    const FittedStep* characters = FindFittedStep(learned, kTextCharacters, "t");
    Check(refused.empty() && names && names->text.at("values") == std::vector<std::string>{"ann"} && characters && CharacterVocabularyOf(*characters).tokens.size() == 6,
          "a name and letters that only lost rows have are not learned, and are no reason to refuse: " + refused);
    TypesOfData::Instance().RemoveByProvider("test");
}

void TestTypeFromOutside() {
    TypeOfData dice;
    dice.id = "dice";
    dice.word = "Dice";
    dice.recognise = [](const ColumnSample&) { return TypeGuess{}; };
    dice.axes = {"dice"};
    dice.stored_as = {DataType::Float32};
    dice.provider = "test";
    dice.make_reader = [](const PartSource& source) -> std::unique_ptr<PartReader> { return std::make_unique<DiceReader>(source); };
    TypesOfData::Instance().Register(dice);
    auto batcher = Batches(People(), "d: dice(t); who: category(who)", {"", {}, Order(5)});
    batcher->BeginEpoch(2);
    batcher->SkipBatches(1);
    const Batch second = batcher->GetNextBatch();
    Check(second.fields[0].values.Shape() == std::vector<size_t>{5, 3} && Of<float>(second.fields[0].values)[3] == 2006.0f, "a type registered here is batched with the others, and knows the epoch and its place in it when resumed");
    batcher->SetPhase(BatcherPhase::Val);
    batcher->Reset();
    batcher->SetPhase(BatcherPhase::Train);
    batcher->BeginEpoch(2);
    const auto single = batcher->GetSourceSamples({7});
    Check(Of<float>(single->fields[0].values)[0] == 7.0f, "a row asked for alone draws nothing");
    TypesOfData::Instance().RemoveByProvider("test");
}

// Random tables, pins, parts and orders against the cells themselves: each row
// of each batch is read again from the table, one cell at a time.
struct Random {
    uint32_t state;
    // xorshift32, so a run that fails can be made again from its number.
    int Below(int most) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return static_cast<int>(state % static_cast<uint32_t>(std::max(1, most)));
    }
};

struct AnyColumn {
    std::string name;
    Column cells;
    std::vector<std::string> as;  // the types that read it
    std::vector<double> numbers;  // a row's number
    std::vector<std::string> names;  // a row's name, or its text
    std::vector<std::vector<double>> lists;
};

AnyColumn MakeColumn(Random& random, size_t at, int rows) {
    AnyColumn made;
    made.name = "c" + std::to_string(at) + std::string(std::array{"", " two", ",;:()\"", "\xC3\xA9"}[static_cast<size_t>(random.Below(4))]);
    const int kind = random.Below(8);
    const char* const letters[] = {"a", "b", "\xC3\xA9", "Z", " ", "\xE2\x82\xAC"};
    for (int i = 0; i < rows; ++i) {
        const int value = random.Below(5) - 1;
        made.numbers.push_back(kind == 0 ? value + 0.25 : kind == 4 ? value > 1 : value);
        std::string text = "x";
        for (int k = random.Below(6); k > 0; --k) text += letters[random.Below(6)];
        made.names.push_back(kind == 5 || kind == 2 ? std::string(1, static_cast<char>('p' + random.Below(4))) : text);
        std::vector<double> list(static_cast<size_t>(1 + random.Below(5)));
        for (double& number : list) number = random.Below(9) - 4;
        made.lists.push_back(std::move(list));
    }
    const auto cells = [&](const auto& values, auto like) {
        std::vector<std::optional<decltype(like)>> out;
        for (const auto& value : values) out.emplace_back(static_cast<decltype(like)>(value));
        return out;
    };
    const auto written = [](double number) {
        char word[32];
        std::snprintf(word, sizeof(word), "%g", number);
        return std::string(word);
    };
    std::vector<std::optional<std::string>> words;
    switch (kind) {
        case 0: made.cells = Reals(cells(made.numbers, 0.0)); made.as = {kNumbersType}; break;
        case 1: made.cells = Whole(cells(made.numbers, int64_t{0})); made.as = {kNumbersType, kCategoryType}; break;
        case 2: made.cells = Names(cells(made.names, std::string())); made.as = {kCategoryType, kTextType}; break;
        case 3:
            for (const double number : made.numbers) words.push_back(written(number));
            made.cells = Texts(words);
            made.as = {kNumbersType};
            break;
        case 4: made.cells = Flags(cells(made.numbers, false)); made.as = {kNumbersType}; break;
        case 5:
        case 6: made.cells = Texts(cells(made.names, std::string())); made.as = kind == 5 ? std::vector<std::string>{kCategoryType, kTextType} : std::vector<std::string>{kTextType}; break;
        default:
            if (random.Below(2)) {
                std::vector<std::optional<std::vector<double>>> lists(made.lists.begin(), made.lists.end());
                made.cells = Lists<arrow::DoubleBuilder, double>(lists);
            } else {
                for (const auto& list : made.lists) {
                    std::string cell = "[";
                    for (const double number : list) cell += (cell.size() > 1 ? ", " : "") + written(number);
                    words.push_back(cell + "]");
                }
                made.cells = Texts(words);
            }
            made.as = {kNumberListType};
    }
    if (rows > 0 && random.Below(2)) made.cells = InChunks(made.cells, 1 + random.Below(7));
    return made;
}

// A text as it is counted: without the blanks at its ends, in small letters.
std::string AsCounted(const std::string& text) {
    std::string lower = text.substr(0, text.find_last_not_of(' ') + 1);
    for (char& c : lower)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return lower;
}

// What is wrong with a pass over the batches of `seed`; empty: nothing.
std::string AgainstTheCells(uint32_t seed) {
    Random random{seed * 2654435761u + 1};
    for (int i = 0; i < 4; ++i) random.Below(2);
    const int sizes[] = {1, 2, 5, 17, 40};
    const int rows = sizes[random.Below(5)];
    std::vector<AnyColumn> columns;
    std::vector<std::pair<std::string, Column>> cells;
    for (int c = 2 + random.Below(6); c > 0; --c) {
        columns.push_back(MakeColumn(random, columns.size(), rows));
        cells.emplace_back(columns.back().name, columns.back().cells);
    }
    const auto table = TableOf(cells);
    std::vector<int8_t> parts;
    for (int i = 0; i < rows; ++i) parts.push_back(static_cast<int8_t>(i == 0 ? 0 : std::array{0, 0, 0, 1, 2, -1, 9}[static_cast<size_t>(random.Below(7))]));

    std::vector<DataPin> pins;
    std::vector<std::vector<size_t>> read;  // each pin's columns
    for (int p = 1 + random.Below(5); p > 0; --p) {
        DataPin pin;
        pin.name = "pin " + std::to_string(pins.size());
        const size_t first = static_cast<size_t>(random.Below(static_cast<int>(columns.size())));
        pin.type = columns[first].as[static_cast<size_t>(random.Below(static_cast<int>(columns[first].as.size())))];
        std::vector<size_t> of = {first};
        if (pin.type == kNumbersType)
            for (size_t c = 0; c < columns.size(); ++c)
                if (c != first && random.Below(2) && std::count(columns[c].as.begin(), columns[c].as.end(), kNumbersType) > 0) of.insert(of.begin() + random.Below(static_cast<int>(of.size()) + 1), c);
        if (pin.type == kTextType || pin.type == kNumberListType) {
            if (random.Below(3) == 0) pin.cut_after = 1 + random.Below(3);
            const auto type = TypesOfData::Instance().Find(pin.type);
            if (random.Below(2)) pin.shorter_rows = type->shorter_rows[static_cast<size_t>(random.Below(static_cast<int>(type->shorter_rows.size())))].id;
        }
        const auto type = TypesOfData::Instance().Find(pin.type);
        if (random.Below(3) == 0) pin.stored_as = type->stored_as[static_cast<size_t>(random.Below(static_cast<int>(type->stored_as.size())))];
        for (const size_t c : of) pin.columns.push_back(columns[c].name);
        // A category only Validation or Test hold is refused, so these tables have none.
        if (pin.type == kCategoryType) {
            std::set<std::string> known;
            for (int i = 0; i < rows; ++i)
                if (parts[static_cast<size_t>(i)] == 0) known.insert(columns[first].cells->type()->id() == arrow::Type::INT64 ? std::to_string(columns[first].numbers[static_cast<size_t>(i)]) : columns[first].names[static_cast<size_t>(i)]);
            for (int i = 0; i < rows; ++i)
                if (!known.count(columns[first].cells->type()->id() == arrow::Type::INT64 ? std::to_string(columns[first].numbers[static_cast<size_t>(i)]) : columns[first].names[static_cast<size_t>(i)])) parts[static_cast<size_t>(i)] = 9;
        }
        pins.push_back(std::move(pin));
        read.push_back(std::move(of));
    }
    RowOrderSettings order = Order(1 + random.Below(9), random.Below(2) > 0, static_cast<uint32_t>(random.Below(100)));
    order.drop_last = random.Below(4) == 0;
    auto batcher = Batches(table, PinsText(pins), {"", parts, order});
    const std::string list = " (table " + std::to_string(seed) + ": " + PinsText(pins) + ")";
    const auto steps = batcher->PrepareFittedSteps({}, true);

    // By pin: the class of each name, the characters by id, the longest row.
    std::vector<std::map<std::string, int64_t>> classes(pins.size());
    std::vector<std::vector<std::string>> characters(pins.size());
    std::vector<size_t> longest(pins.size(), 1);
    const auto steps_of = [&](size_t p, size_t row) {
        const AnyColumn& column = columns[read[p][0]];
        size_t length = pins[p].type == kTextType ? SpeechCharacterCount(AsCounted(column.names[row])) : column.lists[row].size();
        return pins[p].cut_after > 0 ? std::min(length, static_cast<size_t>(pins[p].cut_after)) : length;
    };
    for (size_t p = 0; p < pins.size(); ++p) {
        const AnyColumn& column = columns[read[p][0]];
        if (pins[p].type == kCategoryType) {
            std::set<double> numbers;
            std::set<std::string> names;
            for (int i = 0; i < rows; ++i)
                if (parts[static_cast<size_t>(i)] == 0) numbers.insert(column.numbers[static_cast<size_t>(i)]), names.insert(column.names[static_cast<size_t>(i)]);
            if (column.cells->type()->id() == arrow::Type::INT64) {
                int64_t next = 0;
                for (const double number : numbers) classes[p][std::to_string(number)] = next++;
            } else {
                int64_t next = 0;
                for (const std::string& name : names) classes[p][name] = next++;
            }
        } else if (pins[p].type != kNumbersType) {
            for (size_t i = 0; i < parts.size(); ++i)
                if (parts[i] >= 0 && parts[i] <= 2) longest[p] = std::max(longest[p], steps_of(p, i));
            if (pins[p].type == kTextType) characters[p] = CharacterVocabularyOf(*FindFittedStep(steps, kTextCharacters, pins[p].name)).tokens;
        }
    }
    const auto number_at = [](const Tensor& tensor, size_t at) -> double {
        switch (tensor.GetDataType()) {
            case DataType::Float32: return tensor.Data<float>()[at];
            case DataType::Float64: return tensor.Data<double>()[at];
            case DataType::Int32: return tensor.Data<int32_t>()[at];
            case DataType::Int64: return static_cast<double>(tensor.Data<int64_t>()[at]);
            case DataType::UInt8: return tensor.Data<uint8_t>()[at];
        }
        return 0.0;
    };

    for (const auto& [phase, part] : {std::pair{BatcherPhase::Train, 0}, std::pair{BatcherPhase::Val, 1}, std::pair{BatcherPhase::Test, 2}}) {
        batcher->SetPhase(phase);
        batcher->BeginEpoch(seed);
        std::map<int64_t, int> seen;
        while (!batcher->IsEpochComplete()) {
            const Batch batch = batcher->GetNextBatch();
            if (batch.fields.size() != pins.size()) return "a batch has " + std::to_string(batch.fields.size()) + " parts" + list;
            for (const int64_t row : batch.row_ids) ++seen[row];
            for (size_t p = 0; p < pins.size(); ++p) {
                const BatchField& field = batch.fields[p];
                const std::string where = "pin " + std::to_string(p) + list;
                if (field.name != pins[p].name) return "the parts are not in the pins' order: " + where;
                if (field.values.GetDataType() != pins[p].stored_as.value_or(TypesOfData::Instance().Find(pins[p].type)->stored_as.front())) return "stored as another type: " + where;
                const auto& shape = field.values.Shape();
                for (size_t i = 0; i < batch.row_ids.size(); ++i) {
                    const size_t row = static_cast<size_t>(batch.row_ids[i]);
                    const std::string cell = "row " + std::to_string(row) + " of " + where;
                    if (parts[row] != part) return "a row of another part: " + cell;
                    if (pins[p].type == kNumbersType) {
                        if (shape != std::vector<size_t>{batch.size, read[p].size()}) return "another shape: " + where;
                        for (size_t c = 0; c < read[p].size(); ++c)
                            if (field.values.Data<float>()[i * read[p].size() + c] != static_cast<float>(columns[read[p][c]].numbers[row])) return "another number: " + cell;
                    } else if (pins[p].type == kCategoryType) {
                        const AnyColumn& column = columns[read[p][0]];
                        const std::string name = column.cells->type()->id() == arrow::Type::INT64 ? std::to_string(column.numbers[row]) : column.names[row];
                        if (shape != std::vector<size_t>{batch.size} || number_at(field.values, i) != static_cast<double>(classes[p].at(name))) return "another class: " + cell;
                    } else {
                        const size_t length = steps_of(p, row);
                        const bool of_set = pins[p].shorter_rows == "set", repeat = pins[p].shorter_rows == "last";
                        if (shape.size() != 2 || shape[0] != batch.size || shape[1] > longest[p] || (of_set && shape[1] != longest[p])) return "another shape: " + where;
                        if (field.lengths.Data<int32_t>()[i] != static_cast<int32_t>(length)) return "another length: " + cell;
                        std::string said;
                        double last = 0.0;
                        for (size_t k = 0; k < shape[1]; ++k) {
                            const double value = number_at(field.values, i * shape[1] + k);
                            if (k >= length) {
                                if (value != (repeat ? last : 0.0)) return "another filler: " + cell;
                                continue;
                            }
                            last = value;
                            if (pins[p].type == kNumberListType) {
                                if (value != columns[read[p][0]].lists[row][k]) return "another number in the list: " + cell;
                            } else {
                                said += characters[p].at(static_cast<size_t>(value));
                            }
                        }
                        if (pins[p].type == kTextType) {
                            // Cut by characters, and one no Train row has is the unknown one.
                            std::string expected;
                            size_t taken = 0;
                            const std::string whole = AsCounted(columns[read[p][0]].names[row]);
                            for (size_t at = 0; at < whole.size() && taken < length; ++taken) {
                                size_t bytes = 1;
                                while (at + bytes < whole.size() && (static_cast<unsigned char>(whole[at + bytes]) & 0xC0) == 0x80) ++bytes;
                                const std::string one = whole.substr(at, bytes);
                                expected += std::find(characters[p].begin(), characters[p].end(), one) == characters[p].end() ? characters[p].at(1) : one;
                                at += bytes;
                            }
                            if (said != expected) return "another text, '" + said + "' for '" + expected + "': " + cell;
                        }
                    }
                }
            }
        }
        size_t of_part = 0;
        for (const int8_t one : parts) of_part += one == part;
        const size_t left_out = phase == BatcherPhase::Train && order.drop_last ? of_part % static_cast<size_t>(order.batch_size) : 0;
        if (seen.size() + left_out != of_part || std::any_of(seen.begin(), seen.end(), [](const auto& one) { return one.second != 1; }))
            return "not every row once: " + std::to_string(seen.size()) + " of " + std::to_string(of_part) + list;
    }

    // Two rows are one item when a pin reads the same of them.
    std::vector<int64_t> every;
    for (size_t row = 0; row < parts.size(); ++row)
        if (parts[row] >= 0 && parts[row] <= 2) every.push_back(static_cast<int64_t>(row));
    const auto source = batcher->GetSourceSamples({every.begin(), every.end()});
    for (size_t p = 0; p < pins.size(); ++p) {
        std::vector<int32_t> items;
        std::string error;
        if (!batcher->ItemNumbersAtRows(pins[p].name, every, items, error)) return error + list;
        const BatchField& field = source->fields[p];
        const size_t width = field.values.NumElements() / every.size();
        for (size_t a = 0; a < every.size(); ++a)
            for (size_t b = 0; b < a; ++b) {
                bool same = !field.HasLengths() || field.lengths.Data<int32_t>()[a] == field.lengths.Data<int32_t>()[b];
                for (size_t k = 0; same && k < width; ++k) same = number_at(field.values, a * width + k) == number_at(field.values, b * width + k);
                if (same != (items[a] == items[b])) return "rows " + std::to_string(every[a]) + " and " + std::to_string(every[b]) + " are one item or two: pin " + std::to_string(p) + list;
            }
    }
    return {};
}

void TestAgainstTheCells() {
    size_t right = 0;
    std::string first;
    constexpr uint32_t kTables = 400;
    for (uint32_t seed = 1; seed <= kTables; ++seed) {
        std::string wrong;
        try {
            wrong = AgainstTheCells(seed);
        } catch (const std::exception& e) {
            wrong = "table " + std::to_string(seed) + " stopped by: " + e.what();
        }
        if (wrong.empty()) ++right;
        else if (first.empty()) first = wrong;
    }
    Check(right == kTables, "random tables, pins, parts and orders give what the cells hold, row by row: " + std::to_string(right) + " of " + std::to_string(kTables) + " " + first);
}

void TestSpeed() {
    constexpr size_t kRows = 100000;
    std::vector<std::optional<std::string>> words, texts;
    std::vector<std::optional<double>> numbers;
    for (size_t i = 0; i < kRows; ++i) {
        words.push_back("class " + std::to_string(i % 50));
        texts.push_back(std::string(20 + i % 100, static_cast<char>('a' + i % 26)));
        numbers.push_back(static_cast<double>(i));
    }
    std::vector<std::pair<std::string, Column>> columns = {{"w", Texts(words)}, {"t", Texts(texts)}};
    for (int c = 0; c < 50; ++c) columns.emplace_back("n" + std::to_string(c), Reals(numbers));
    auto batcher = Batches(TableOf(columns), "Data: numbers(*); w: category(w); t: text(t)", {"", {}, Order(256, true)});
    const auto ms = [](auto start) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count(); };
    auto start = std::chrono::steady_clock::now();
    batcher->PrepareFittedSteps({}, true);
    const double once = ms(start);
    batcher->BeginEpoch(1);
    start = std::chrono::steady_clock::now();
    for (int i = 0; i < 200; ++i) batcher->GetNextBatch();
    std::printf("100000 rows of 50 numbers, a category and a text: once %.0f ms, a batch of 256 rows %.3f ms\n", once, ms(start) / 200.0);
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginOracleTest("test_pins_batcher")) return 1;
    try {
        TestBatch();
        TestParts();
        TestOrder();
        TestLoaderSettings();
        TestNormalize();
        TestRefusals();
        TestFitted();
        TestItems();
        TestTypeFromOutside();
        TestDraws();
        TestRowsLeftOut();
        TestAgainstTheCells();
        TestSpeed();
    } catch (const std::exception& e) {
        Check(false, std::string("stopped by: ") + e.what());
    }
    std::printf(failures == 0 ? "All tests passed\n" : "%d tests failed\n", failures);
    return failures == 0 ? 0 : 1;
}
