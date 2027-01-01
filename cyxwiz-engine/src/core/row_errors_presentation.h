#pragma once

// Results > Test > Errors of a model whose answer is a row of numbers or a
// picture (TOFIX222): how the rows' errors are spread, the rows by their error
// in pages, where a row is furthest off, and a row's picture, the model's and
// what lies between them. Pure data in and out (no ImGui), so the view and its
// test say the same. The rows come sorted once (test_report::View::
// largest_errors): a count is then a search and a page a look, however many
// rows the test has.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz::row_errors {

inline constexpr size_t kPicturesAPage = 9;
inline constexpr size_t kRowsAPage = 12;

// --- How the errors are spread ----------------------------------------------

struct Spread {
    static constexpr size_t kBars = 28;
    std::array<size_t, kBars> bars{};  // the rows of each, from 0 to `top`
    double top = 0.0;                  // the largest error that is a finite number
    size_t highest = 0;                // rows of the highest bar
    size_t not_numbers = 0;            // rows whose error is none, in no bar

    double From(size_t bar) const { return top * static_cast<double>(bar) / kBars; }
    // A bar counts as above the limit when its middle is.
    bool IsAbove(size_t bar, double limit) const { return (static_cast<double>(bar) + 0.5) * top / kBars > limit; }
};
// One pass. An error without end is in the last bar.
Spread SpreadOf(const std::vector<float>& errors);

// As the errors are kept: one of 0.2 is not above a limit of 0.2.
inline bool IsAbove(double error, double limit) { return static_cast<float>(error) > static_cast<float>(limit); }

enum class Order { Largest, Smallest };

// A test's rows by their error. Borrows both lists, and costs nothing to make.
class Ranking {
public:
    // `largest_first`: every row, the largest error first and those without one last.
    Ranking(const std::vector<float>& errors, const std::vector<int>& largest_first);

    size_t Rows() const { return largest_first_.size(); }
    size_t WithError() const { return with_error_; }
    size_t Above(double limit) const;  // rows with a larger error
    // The error 5 % of the rows are above, with as few digits as stay near that
    // share, so the number shown is the number used.
    double StartLimit() const;
    // The row at `place`. One without an error is last in both orders.
    int At(size_t place, Order order) const;

private:
    const std::vector<float>& errors_;
    const std::vector<int>& largest_first_;
    size_t with_error_ = 0;
};

// The first place of the page that holds `place`.
size_t PageStart(size_t place, size_t a_page);

// --- What a row is -----------------------------------------------------------

// From the scale the loss compared in back to the data's own: the log and the
// Normalize taken back.
struct OwnUnits {
    std::vector<double> mean, divisor;  // one pair, one a channel, or one a column; empty: nothing scaled them
    bool log1p = false;
    bool usual_spread = false;  // every column was scaled by its own spread

    bool Same() const { return mean.empty() && !log1p; }
    double Of(double value, size_t at) const;
};

// What the rows of a test hold.
struct RowForm {
    bool pictures = false;
    size_t height = 0, width = 0, channels = 0;  // of a picture, once one was read
    std::vector<std::string> columns;            // a row of numbers', in order; empty: known by their place
    OwnUnits units;
    bool known = false;  // false: a kept test or a table, which says none of this

    size_t Values() const { return height * width * channels; }
    // "pressure", or "value 3".
    std::string ColumnName(size_t column, size_t of) const;
};

// --- A row of numbers --------------------------------------------------------

struct Difference {
    size_t column = 0;
    double row = 0.0, model = 0.0;  // in the data's own units
    double off = 0.0;               // the model's less the row's, as the loss saw them
};
// The `most` columns furthest off, those whose difference is no number first.
// `row` and `model` as the loss saw them.
std::vector<Difference> FurthestOff(const float* row, const float* model, size_t width, const OwnUnits& units, size_t most);

// "pressure 1.34, the model 2.38; current 8.58, the model 7.19": the first two
// of `furthest` that are off by something that counts.
std::string FurthestWords(const std::vector<Difference>& furthest, const RowForm& form, size_t width);

// How the bars beside the columns are drawn: a difference of `full` fills one,
// one above `marked` has the accent.
struct BarScale {
    double full = 1.0, marked = 0.0;
    float Fill(double off) const;  // 0 .. 1
};
BarScale BarsOf(const std::vector<Difference>& furthest, const RowForm& form, double row_error);
// The line under them: the order, the scale of the bars and the numbers' units.
std::string ColumnsNote(const RowForm& form, size_t shown, size_t width);

// --- A picture ----------------------------------------------------------------

// A row's picture and the model's as the file has them, 8 bits a value, and how
// far they are apart.
struct RowPictures {
    size_t height = 0, width = 0;
    size_t channels = 0;  // shown: 3, or 1 (a grey)
    std::vector<uint8_t> row, model;
    std::vector<uint8_t> apart;  // one a pixel: the mean difference of its channels, 0 .. 255 for 0 .. 1 of the picture's range
    size_t Bytes() const { return row.size() + model.size() + apart.size(); }
};
// `row` and `model`: a picture's values as the loss saw them, height x width x
// channels. Of more than three channels the first three are shown, of two the
// first; the difference is over all of them.
RowPictures PicturesOf(const float* row, const float* model, const RowForm& form);
// The same with the longer side at most `side`: a pixel is the mean of those it
// stands for.
RowPictures Shrunk(const RowPictures& pictures, size_t side);
// Says so, when not every channel is shown; else empty.
std::string ChannelsNote(size_t channels);

// --- Words ---------------------------------------------------------------------

std::string ErrorText(double error);                        // "0.194"; "not a number"
std::string AboveWords(size_t above, size_t rows);          // "33 of 700 rows"
std::string SaveLabel(size_t above);                        // "Save the 33 rows as a table"
std::string PageWords(size_t start, size_t a_page, size_t rows);  // "1 to 9 of 700"
// "4 of the 700 rows are further off."
std::string FurtherOffWords(double error, const Ranking& ranking);

// Whether two errors of one row are the same but for how a device rounds.
// `size`: how large the row's values are (the root of their mean square).
bool SameError(double kept, double again, double size);

}  // namespace cyxwiz::row_errors
