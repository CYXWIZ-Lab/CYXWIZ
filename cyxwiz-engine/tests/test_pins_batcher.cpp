// The batches of a Data Loader's pins (core/pins_batcher.h): a part a wired
// pin, rows of one size stacked and the others filled up with their lengths
// beside; which rows make a batch is the row order's, so seeds, resume, class
// balancing, a weight column and similar lengths work as for every other set;
// what cannot be read is refused before the first batch; and a type registered
// here is batched as the built-in ones are.

#include "data_column_test_util.h"
#include "oracle/oracle_test.h"

#include "core/missing_values.h"
#include "core/pins_batcher.h"
#include "core/table_row_facts.h"

#include <chrono>
#include <map>
#include <numeric>
#include <set>

using namespace cyxwiz;
using namespace data_columns_test;

namespace {

using Ids = std::vector<int64_t>;

struct Given {
    std::string label;
    std::vector<int8_t> parts;  // empty: every row is a Train row
    RowOrderSettings order;
    std::string classes_pin, weights;
    std::string classes_column;  // the classes of a pin nothing is wired to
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
    auto stopped = Batches(People(), "x: numbers(x); t: text(t)", {"", {}, Order(2)});
    Check(Has(Refusal([&] { stopped->PrepareFittedSteps({}, true, [] { return true; }); }), "stopped"), "a stop is taken while the data is read");
    PinsSource source;
    source.table = People();
    source.parts.assign(12, 0);
    source.order = Order(2);
    source.check = [](const PartReaders&) { throw std::runtime_error("the model reads other rows"); };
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
        TestSpeed();
    } catch (const std::exception& e) {
        Check(false, std::string("stopped by: ") + e.what());
    }
    std::printf(failures == 0 ? "All tests passed\n" : "%d tests failed\n", failures);
    return failures == 0 ? 0 : 1;
}
