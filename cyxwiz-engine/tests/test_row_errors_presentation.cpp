// Results > Test > Errors of a model whose answer is a row
// (core/row_errors_presentation.h): how the errors are spread, the limit and its
// count, both orders with their pages, where a row is furthest off and in whose
// units, and the three pictures of a row with and without Normalize. Also what
// the tab shares with the other tabs: the rows saved as a table, and which rows
// a test kept the values of.

#include "data_column_test_util.h"

#include "../src/core/row_errors_presentation.h"
#include "../src/core/test_regression_rows.h"
#include "../src/core/test_results_presentation.h"
#include "../src/core/test_rows_table.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>

namespace {

using namespace data_columns_test;
using namespace cyxwiz::row_errors;

constexpr float kNone = std::numeric_limits<float>::quiet_NaN();

cyxwiz::TestingMetrics TestOf(std::vector<float> errors, int width = 0) {
    cyxwiz::TestingMetrics m;
    m.regression_mode = true;
    m.regression_width = width;
    for (size_t row = 0; row < errors.size(); ++row) {
        m.row_ids.push_back(static_cast<int64_t>(100 + row));
        for (int at = 0; at < width; ++at) {
            m.regression_truth.push_back(static_cast<float>(row));
            m.regression_predictions.push_back(static_cast<float>(row) + errors[row]);
        }
    }
    m.row_errors = std::move(errors);
    return m;
}
std::vector<int> LargestFirst(const cyxwiz::TestingMetrics& m) { return cyxwiz::test_report::BuildView(m, nullptr).largest_errors; }
bool Near(double one, double other, double within = 1e-6) { return std::abs(one - other) <= within * (1.0 + std::abs(other)); }

void TestSpread() {
    std::vector<float> errors;
    for (int i = 0; i < 280; ++i) errors.push_back(0.01f * static_cast<float>(i) + 0.005f);
    const Spread even = SpreadOf(errors);
    Check(std::accumulate(even.bars.begin(), even.bars.end(), size_t{0}) == 280 && even.highest <= 11 && even.not_numbers == 0 && Near(even.top, 2.795), "every row is in a bar, from 0 to the largest error");
    Check(even.From(0) == 0.0 && Near(even.From(Spread::kBars), even.top) && even.bars[Spread::kBars - 1] > 0, "the bars' edges go from 0 to the largest error, and the largest is in the last");
    Check(!even.IsAbove(0, 1.4) && even.IsAbove(Spread::kBars - 1, 1.4) && !even.IsAbove(Spread::kBars - 1, 2.795), "a bar is above the limit when its middle is");

    const Spread some = SpreadOf({0.5f, kNone, 1.0f, kNone, std::numeric_limits<float>::infinity()});
    Check(some.not_numbers == 2 && some.top == 1.0 && some.bars[14] == 1 && some.bars[27] == 2, "a row without an error is counted apart, one without end is in the last bar");
    const Spread ends = SpreadOf({0.0f, std::numeric_limits<float>::infinity()});
    Check(ends.bars[0] == 1 && ends.bars[27] == 1, "    also when the others have none");
    const Spread same = SpreadOf(std::vector<float>(7, 0.25f)), zero = SpreadOf({0.0f, 0.0f}), one = SpreadOf({0.3f}), none = SpreadOf({kNone});
    Check(same.bars[27] == 7 && same.highest == 7 && zero.bars[0] == 2 && zero.top == 0.0 && one.bars[27] == 1 && none.highest == 0 && none.not_numbers == 1, "rows all alike, rows without any error, one row, and none with an error");
}

void TestOrderAndLimit() {
    const auto m = TestOf({0.1f, 0.4f, kNone, 0.2f, 0.4f, 0.0f});
    const auto largest = LargestFirst(m);
    const Ranking rank(m.row_errors, largest);
    const auto order = [&](Order by) {
        std::vector<int> rows;
        for (size_t place = 0; place < rank.Rows(); ++place) rows.push_back(rank.At(place, by));
        return rows;
    };
    Check(order(Order::Largest) == std::vector<int>{1, 4, 3, 0, 5, 2} && order(Order::Smallest) == std::vector<int>{5, 0, 3, 4, 1, 2}, "largest first, smallest first, and the row without an error last in both");
    Check(rank.WithError() == 5 && rank.Above(0.2) == 2 && rank.Above(0.19) == 3 && rank.Above(-1.0) == 5 && rank.Above(0.4) == 0, "the count is of the rows above the limit, not of those at it");

    std::vector<float> errors;
    for (int i = 0; i < 700; ++i) errors.push_back(0.5f * std::abs(std::sin(0.37f * static_cast<float>(i))));
    const auto many = TestOf(errors);
    const auto many_first = LargestFirst(many);
    const Ranking of_many(many.row_errors, many_first);
    const double limit = of_many.StartLimit();
    Check(of_many.Above(limit) >= 32 && of_many.Above(limit) <= 38 && ErrorText(limit).size() <= 6, "the limit starts where 5 % of the rows are above it, in few digits: " + ErrorText(limit) + ", " + AboveWords(of_many.Above(limit), 700));

    const auto check_start = [](std::vector<float> rows, size_t above, const std::string& what) {
        const auto test = TestOf(std::move(rows));
        const auto first = LargestFirst(test);
        const Ranking of(test.row_errors, first);
        Check(of.Above(of.StartLimit()) == above, what + ": " + std::to_string(of.Above(of.StartLimit())) + " above " + ErrorText(of.StartLimit()));
    };
    check_start({0.3f}, 0, "one row is above no limit of its own");
    check_start({0.3f, 0.2f}, 1, "of two rows the larger one is");
    check_start({0.123456f, 0.123457f, 0.1f}, 1, "two errors next to each other are told apart");
    check_start(std::vector<float>(40, 0.25f), 0, "of rows all alike none is");
    check_start({kNone, kNone}, 0, "rows without an error have a limit too");

    Check(PageStart(0, kPicturesAPage) == 0 && PageStart(8, kPicturesAPage) == 0 && PageStart(9, kPicturesAPage) == 9 && PageStart(25, kRowsAPage) == 24, "a page holds its rows");
    Check(PageWords(0, 9, 700) == "1 to 9 of 700" && PageWords(693, 9, 700) == "694 to 700 of 700" && PageWords(9, 9, 10) == "10 of 10" && PageWords(0, 9, 1) == "1 of 1", "the page in words");
    Check(SaveLabel(33) == "Save the 33 rows as a table" && SaveLabel(1) == "Save the row as a table" && SaveLabel(0) == "Save the rows as a table", "the button names how many rows it saves");
    Check(FurtherOffWords(0.1, rank) == "3 of the 6 rows are further off." && FurtherOffWords(0.2, rank) == "2 of the 6 rows are further off." && Has(FurtherOffWords(0.4, rank), "No other row") && Has(FurtherOffWords(kNone, rank), "not a number"),
          "how many rows are further off: " + FurtherOffWords(0.1, rank));

    Check(SameError(0.25, 0.2500001, 1.0) && SameError(0.0, 5e-8, 0.0) && SameError(kNone, kNone, 1.0) && !SameError(0.25, 0.26, 1.0) && !SameError(0.25, kNone, 1.0) && !SameError(0.0, 0.01, 1.0) && SameError(1e-7, 4e-6, 1.0),
          "an error is the same but for rounding");
}

void TestColumns() {
    // 1, -2, 0, 3 and the same but for two columns.
    const float row[] = {1.0f, -2.0f, 0.0f, 3.0f}, model[] = {1.0f, -1.0f, 0.05f, 0.5f};
    RowForm form;
    form.columns = {"pressure", "current", "speed", "load"};
    form.known = true;
    form.units.mean = {10.0, 20.0, 30.0, 40.0}, form.units.divisor = {2.0, 1.0, 1.0, 10.0}, form.units.usual_spread = true;
    const auto all = FurthestOff(row, model, 4, form.units, 128);
    Check(all.size() == 4 && all[0].column == 3 && all[1].column == 1 && all[2].column == 2 && all[3].column == 0, "every column, the furthest off first");
    Check(Near(all[0].row, 70.0) && Near(all[0].model, 45.0) && Near(all[0].off, -2.5) && Near(all[1].row, 18.0) && Near(all[1].model, 19.0), "its values in the table's own units, the difference as the loss saw it");
    Check(FurthestWords(all, form, 4) == "load 70, the model 45; current 18, the model 19", "the two furthest in words: " + FurthestWords(all, form, 4));
    const auto near = FurthestOff(row, row, 4, form.units, 128);
    Check(FurthestWords(near, form, 4) == "nothing by much" && near[0].column == 0 && near[3].column == 3, "a row given back as it was is off by nothing");
    const BarScale usual = BarsOf(all, form, 1.2);
    Check(usual.Fill(-2.5) == 1.0f && Near(usual.Fill(0.75), 0.5) && Has(ColumnsNote(form, 4, 4), "usual spread is 1"), "the bars are in usual spreads after a Normalize of each column");

    RowForm plain;
    plain.known = true;
    const auto two = FurthestOff(row, model, 4, plain.units, 2);
    const BarScale bars = BarsOf(two, plain, 1.3);
    Check(two.size() == 2 && two[0].row == 3.0 && two[0].model == 0.5 && FurthestWords(two, plain, 4) == "value 4 3, the model 0.5; value 2 -2, the model -1", "only so many, by their place when they have no name: " + FurthestWords(two, plain, 4));
    Check(Near(bars.full, 2.5) && bars.marked == 1.3 && Has(ColumnsNote(plain, 2, 4), "The 2 furthest off of 4 columns") && !Has(ColumnsNote(plain, 2, 4), "own units"), "the bars then go to the row's largest difference, and the note says what is left out");
    Check(Has(ColumnsNote(RowForm{}, 4, 4), "as the loss saw them"), "a kept test says its numbers are after Normalize");

    const float gap[] = {1.0f, kNone, 0.0f, 3.0f};
    const auto missing = FurthestOff(row, gap, 4, plain.units, 128);
    Check(missing[0].column == 1 && std::isnan(missing[0].off) && BarsOf(missing, plain, 1.0).Fill(missing[0].off) == 1.0f && missing.size() == 4, "a column that is no number comes first");

    OwnUnits log;
    log.log1p = true;
    Check(!log.Same() && Near(log.Of(std::log1p(6.0), 0), 6.0) && OwnUnits{}.Same() && OwnUnits{}.Of(6.0, 3) == 6.0, "a logarithm is taken back");
}

void TestPictures() {
    // 2 high, 3 wide, one channel, 0 .. 1 in the file.
    RowForm grey;
    grey.pictures = true, grey.height = 2, grey.width = 3, grey.channels = 1;
    const float row[] = {0.0f, 0.2f, 0.4f, 0.6f, 0.8f, 1.0f}, model[] = {0.0f, 0.2f, 0.9f, 0.6f, 0.3f, 1.5f};
    const RowPictures as_read = PicturesOf(row, model, grey);
    Check(as_read.height == 2 && as_read.width == 3 && as_read.channels == 1 && as_read.row == std::vector<uint8_t>{0, 51, 102, 153, 204, 255} && as_read.model[5] == 255, "a grey as the file has it, what is past white shown as white");
    Check(as_read.apart[0] == 0 && Near(as_read.apart[2], 127.5, 0.01) && Near(as_read.apart[4], 127.5, 0.01) && as_read.apart.size() == 6, "and how far each pixel is off, from 0 to 1 of the picture's range");

    // The same through a Normalize of 0.5 and 0.25: nothing changes on the screen.
    RowForm scaled = grey;
    scaled.units.mean = {0.5}, scaled.units.divisor = {0.25};
    float seen[6], back[6];
    for (size_t i = 0; i < 6; ++i) seen[i] = (row[i] - 0.5f) / 0.25f, back[i] = (model[i] - 0.5f) / 0.25f;
    const RowPictures taken_back = PicturesOf(seen, back, scaled);
    Check(taken_back.row == as_read.row && taken_back.model == as_read.model && taken_back.apart == as_read.apart, "Normalize is taken back, in the difference too");

    // 1 high, 2 wide, three channels with a mean each.
    RowForm colours;
    colours.pictures = true, colours.height = 1, colours.width = 2, colours.channels = 3;
    colours.units.mean = {0.1, 0.2, 0.3}, colours.units.divisor = {1.0, 1.0, 1.0};
    const float of_colours[] = {0.1f, 0.0f, 0.0f, 0.3f, 0.2f, 0.1f}, near[] = {0.4f, 0.0f, 0.0f, 0.3f, 0.2f, 0.1f};
    const RowPictures rgb = PicturesOf(of_colours, near, colours);
    Check(rgb.channels == 3 && rgb.row == std::vector<uint8_t>{51, 51, 77, 102, 102, 102} && rgb.model[0] == 128 && Near(rgb.apart[0], 25.5, 0.03) && rgb.apart[1] == 0, "each channel by its own mean, the difference the mean of the three");
    Check(ChannelsNote(3).empty() && ChannelsNote(1).empty() && Has(ChannelsNote(4), "first three") && Has(ChannelsNote(2), "the first is shown"), "more channels than colours are said so");
    RowForm four = colours;
    four.width = 1, four.channels = 4, four.units = {};
    const float a[] = {0.2f, 0.4f, 0.6f, 0.0f}, b[] = {0.2f, 0.4f, 0.6f, 1.0f};
    const RowPictures of_four = PicturesOf(a, b, four);
    Check(of_four.row.size() == 3 && of_four.row == of_four.model && Near(of_four.apart[0], 64, 0.01), "a fourth channel is not drawn, and counts");
    const float no[] = {kNone, kNone, kNone, kNone, kNone, kNone};
    const RowPictures nowhere = PicturesOf(row, no, grey);
    Check(nowhere.model[1] == 0 && nowhere.apart[1] == 255, "a model that gives no numbers is off by all there is");

    // 5 x 3 to at most 2 a side: pixels of 3 x 3, the last row of them less high.
    RowPictures tall;
    tall.height = 5, tall.width = 3, tall.channels = 1;
    for (int i = 0; i < 15; ++i) tall.row.push_back(static_cast<uint8_t>(i < 9 ? 30 : 90)), tall.model.push_back(0), tall.apart.push_back(static_cast<uint8_t>(i));
    const RowPictures small = Shrunk(tall, 2);
    Check(small.height == 2 && small.width == 1 && small.row == std::vector<uint8_t>{30, 90} && small.apart == std::vector<uint8_t>{4, 12} && small.Bytes() == 6, "a large picture is drawn by the mean of its pixels, in its shape");
    Check(Shrunk(tall, 5).row == tall.row && Shrunk(tall, 160).height == 5, "a small one as it is");
}

void TestTable() {
    const auto m = TestOf({0.1f, 0.4f, kNone, 0.2f}, 3);
    Check(cyxwiz::test_report::KeptRegressionRows(m).count == 4 && cyxwiz::test_report::KeptRegressionRows(TestOf({0.1f, 0.2f})).count == 0, "which rows a test kept the values of");
    const auto first = LargestFirst(m);
    std::string error;
    const auto table = cyxwiz::TestRowsTable(m, std::span(first).first(2), error);
    bool rows = table && table->num_rows() == 2 && error.empty();
    if (rows) {
        const auto id = table->GetColumnByName("row_id"), off = table->GetColumnByName("row_error");
        rows = id && off && std::static_pointer_cast<arrow::Int64Array>(id->chunk(0))->Value(0) == 101 && std::static_pointer_cast<arrow::Int64Array>(id->chunk(0))->Value(1) == 103 && off->length() == 2;
    }
    // The same rows as the whole table has them.
    const auto whole = cyxwiz::TestRowsTable(m, std::vector<int>{0, 1, 2, 3}, error);
    Check(rows && whole && whole->num_rows() == 4 && table->schema()->Equals(*whole->schema(), false), "the rows above the limit as a table, in their order, with the columns of the test's own " + error);

    cyxwiz::TestingMetrics kinds;
    kinds.predictions = {0, 1, 1}, kinds.ground_truth = {0, 0, 1}, kinds.confidences = {0.9f, 0.8f, 0.7f}, kinds.row_ids = {7, 8, 9};
    const auto wrong = cyxwiz::TestRowsTable(kinds, std::vector<int>{1}, error);
    Check(wrong && wrong->num_rows() == 1 && std::static_pointer_cast<arrow::Int64Array>(wrong->GetColumnByName("row_id")->chunk(0))->Value(0) == 8, "and a classifier's wrong rows " + error);
    Check(!cyxwiz::SaveTestRows(cyxwiz::TestingMetrics{}, {}, "nothing").empty(), "a test that kept no rows says so");
}

// More rows than are sorted in one go, some without an error and some without end.
void TestOrderOfManyRows() {
    std::vector<float> errors(40000);
    for (size_t i = 0; i < errors.size(); ++i)
        errors[i] = i % 997 == 5 ? std::numeric_limits<float>::infinity() : i % 501 == 7 ? kNone : 0.25f * static_cast<float>((i * 7919) % 4001);
    std::vector<int> expected(errors.size());
    std::iota(expected.begin(), expected.end(), 0);
    const auto place = [&errors](int row) { return std::isnan(errors[static_cast<size_t>(row)]) ? -1.0f : errors[static_cast<size_t>(row)]; };
    std::stable_sort(expected.begin(), expected.end(), [&place](int one, int other) { return place(one) > place(other); });
    const auto m = TestOf(errors);
    Check(LargestFirst(m) == expected, "rows without end are first, rows without an error last, and equal ones keep their order");

    using namespace cyxwiz::test_report;
    std::vector<int> order;
    RankRegressionRows(m, KeptRegressionRows(m), 50, order);
    Check(std::equal(order.begin(), order.end(), expected.begin()) && order.size() == 50, "    also when only the first are asked for");
    int asked = 0;
    RankRegressionRows(m, KeptRegressionRows(m), errors.size(), order, [&asked] { return ++asked == 3; });
    Check(order.empty() && asked == 3 && BuildUnrankedView(m, nullptr).largest_errors.empty(), "    a stop leaves no order, and the overview asks for none");
}

void TestManyRows() {
    std::vector<float> errors(1000000);
    for (size_t i = 0; i < errors.size(); ++i) errors[i] = 0.5f * std::abs(std::sin(0.618f * static_cast<float>(i % 99991)));
    const auto now = [] { return std::chrono::steady_clock::now(); };
    const auto since = [&now](auto start) { return std::chrono::duration<double, std::milli>(now() - start).count(); };
    const auto m = TestOf(std::move(errors));
    auto start = now();
    const auto first = LargestFirst(m);
    const double sorted = since(start);
    start = now();
    const Spread spread = SpreadOf(m.row_errors);
    const double spread_in = since(start);
    start = now();
    size_t sum = 0;
    for (int frame = 0; frame < 1000; ++frame) {
        const Ranking rank(m.row_errors, first);
        sum += rank.Above(0.25 + 1e-5 * frame);
        for (size_t place = 0; place < kRowsAPage; ++place) sum += static_cast<size_t>(rank.At(500000 + place, Order::Smallest));
    }
    const double frame = since(start) / 1000;
    Check(spread.highest > 0 && sum > 0 && frame < 0.2, "a million rows: sorted once in " + std::to_string(sorted) + " ms, the bars in " + std::to_string(spread_in) + " ms, a frame's count and page in " + std::to_string(frame) + " ms");

    RowForm photo;
    photo.pictures = true, photo.height = 192, photo.width = 256, photo.channels = 3;
    photo.units.mean = {0.4, 0.5, 0.6}, photo.units.divisor = {0.2, 0.25, 0.3};
    std::vector<float> row(photo.Values()), model(photo.Values());
    for (size_t i = 0; i < row.size(); ++i) row[i] = std::sin(static_cast<float>(i)), model[i] = 0.9f * row[i];
    start = now();
    size_t bytes = 0;
    for (size_t i = 0; i < kPicturesAPage; ++i) bytes += Shrunk(PicturesOf(row.data(), model.data(), photo), 160).Bytes();
    Check(bytes > 0, "a page of nine pictures of 256 x 192 made ready in " + std::to_string(since(start)) + " ms");
}

}  // namespace

int main() {
    TestSpread();
    TestOrderAndLimit();
    TestColumns();
    TestPictures();
    TestTable();
    TestOrderOfManyRows();
    TestManyRows();
    std::printf(failures == 0 ? "All tests passed\n" : "%d tests failed\n", failures);
    return failures == 0 ? 0 : 1;
}
