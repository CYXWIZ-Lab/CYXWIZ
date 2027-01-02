#include "row_errors_presentation.h"

#include "compiled_node_presentation.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>

namespace cyxwiz::row_errors {

namespace {

std::string Number(const char* format, double value) {
    char text[40];
    std::snprintf(text, sizeof(text), format, value);
    return text;
}

std::string Value(double value) { return std::isnan(value) ? "not a number" : Number("%.4g", value); }

std::string Count(size_t value) { return FormatCompiledCount(static_cast<long long>(value)); }

// 0 .. 1 in 8 bits; what is no number is `otherwise`.
uint8_t Eight(double value, uint8_t otherwise) {
    return std::isnan(value) ? otherwise : static_cast<uint8_t>(std::clamp(value, 0.0, 1.0) * 255.0 + 0.5);
}

}  // namespace

// --- How the errors are spread ----------------------------------------------

Spread SpreadOf(const std::vector<float>& errors) {
    Spread spread;
    float top = 0.0f;
    for (const float error : errors)
        if (std::isfinite(error)) top = std::max(top, error);
    spread.top = top;
    for (const float error : errors) {
        if (std::isnan(error)) {
            ++spread.not_numbers;
            continue;
        }
        const double at = std::isinf(error) ? Spread::kBars : top > 0.0f ? static_cast<double>(error) / top * Spread::kBars : 0.0;
        ++spread.bars[at < Spread::kBars ? static_cast<size_t>(std::max(at, 0.0)) : Spread::kBars - 1];
    }
    spread.highest = *std::max_element(spread.bars.begin(), spread.bars.end());
    return spread;
}

Ranking::Ranking(const std::vector<float>& errors, const std::vector<int>& largest_first) : errors_(errors), largest_first_(largest_first) {
    with_error_ = static_cast<size_t>(std::partition_point(largest_first.begin(), largest_first.end(), [&](int row) {
                                          return !std::isnan(errors[static_cast<size_t>(row)]);
                                      }) - largest_first.begin());
}

size_t Ranking::Above(double limit) const {
    const auto end = largest_first_.begin() + static_cast<std::ptrdiff_t>(with_error_);
    return static_cast<size_t>(std::partition_point(largest_first_.begin(), end, [&](int row) {
                                   return IsAbove(errors_[static_cast<size_t>(row)], limit);
                               }) - largest_first_.begin());
}

double Ranking::StartLimit() const {
    if (with_error_ == 0) return 0.0;
    // One row at least, of two or more.
    const size_t share = std::min((with_error_ + 19) / 20, with_error_ - 1);
    const double error = errors_[static_cast<size_t>(largest_first_[share])];
    const size_t above = Above(error), near = with_error_ / 200;
    for (int digits = 2; digits < 9; ++digits) {
        const double fewer = std::strtod(Number(("%." + std::to_string(digits) + "g").c_str(), error).c_str(), nullptr);
        const size_t now = Above(fewer);
        if (std::max(now, above) - std::min(now, above) <= near) return fewer;
    }
    return error;
}

int Ranking::At(size_t place, Order order) const {
    return largest_first_[order == Order::Smallest && place < with_error_ ? with_error_ - 1 - place : place];
}

size_t PageStart(size_t place, size_t a_page) { return place / a_page * a_page; }

// --- What a row is -----------------------------------------------------------

double OwnUnits::Of(double value, size_t at) const {
    if (log1p) value = std::expm1(value);
    if (mean.empty()) return value;
    const size_t pair = at % mean.size();
    return value * divisor[pair] + mean[pair];
}

std::string RowForm::ColumnName(size_t column, size_t of) const {
    return columns.size() == of ? columns[column] : "value " + std::to_string(column + 1);
}

// --- A row of numbers --------------------------------------------------------

std::vector<Difference> FurthestOff(const float* row, const float* model, size_t width, const OwnUnits& units, size_t most) {
    const auto off = [&](size_t column) {
        const double apart = std::abs(static_cast<double>(model[column]) - row[column]);
        return std::isnan(apart) ? HUGE_VAL : apart;
    };
    std::vector<size_t> columns(width);
    std::iota(columns.begin(), columns.end(), size_t{0});
    const auto end = columns.begin() + static_cast<std::ptrdiff_t>(std::min(most, width));
    std::partial_sort(columns.begin(), end, columns.end(), [&](size_t a, size_t b) {
        const double one = off(a), other = off(b);
        return one != other ? one > other : a < b;
    });
    std::vector<Difference> furthest;
    furthest.reserve(static_cast<size_t>(end - columns.begin()));
    for (auto at = columns.begin(); at != end; ++at)
        furthest.push_back({*at, units.Of(row[*at], *at), units.Of(model[*at], *at), static_cast<double>(model[*at]) - row[*at]});
    return furthest;
}

std::string FurthestWords(const std::vector<Difference>& furthest, const RowForm& form, size_t width) {
    // In units of a column's usual spread a tenth is next to nothing; without
    // them nothing says what is much.
    const double counts = form.units.usual_spread ? 0.1 : 0.0;
    std::string words;
    for (size_t i = 0; i < furthest.size() && i < 2; ++i) {
        const Difference& at = furthest[i];
        if (std::abs(at.off) <= counts) break;
        words += (words.empty() ? "" : "; ") + form.ColumnName(at.column, width) + " " + Value(at.row) + ", the model " + Value(at.model);
    }
    if (!words.empty()) return words;
    return counts > 0.0 ? "nothing by much" : "nothing";
}

float BarScale::Fill(double off) const {
    if (std::isnan(off)) return 1.0f;
    return full > 0.0 ? static_cast<float>(std::min(std::abs(off) / full, 1.0)) : 0.0f;
}

BarScale BarsOf(const std::vector<Difference>& furthest, const RowForm& form, double row_error) {
    if (form.units.usual_spread) return {1.5, 0.3};
    double largest = 0.0;
    for (const Difference& at : furthest)
        if (std::isfinite(at.off)) largest = std::max(largest, std::abs(at.off));
    return {largest, row_error};
}

std::string ColumnsNote(const RowForm& form, size_t shown, size_t width) {
    std::string note = shown < width ? "The " + Count(shown) + " furthest off of " + Count(width) + " columns, the furthest first. " : "Sorted by how far off. ";
    if (form.units.usual_spread)
        return note + "The bars are in the scale of Normalize, where a column's usual spread is 1; the numbers are in the table's own units.";
    note += "A full bar is this row's largest difference.";
    if (!form.known) return note + " The numbers are as the loss saw them, after the run's Normalize.";
    if (!form.units.Same()) note += " The bars are in the scale the loss saw; the numbers are in the table's own units.";
    return note;
}

// --- A picture ----------------------------------------------------------------

RowPictures PicturesOf(const float* row, const float* model, const RowForm& form) {
    RowPictures pictures;
    pictures.height = form.height, pictures.width = form.width;
    pictures.channels = form.channels >= 3 ? 3 : 1;
    const size_t pixels = form.height * form.width;
    pictures.row.resize(pixels * pictures.channels);
    pictures.model.resize(pixels * pictures.channels);
    pictures.apart.resize(pixels);
    // A channel's units once, not at every pixel.
    std::vector<double> zero(form.channels), one(form.channels);
    for (size_t channel = 0; channel < form.channels; ++channel) zero[channel] = form.units.Of(0.0, channel), one[channel] = form.units.Of(1.0, channel) - zero[channel];
    const auto own = [&](float value, size_t channel) { return form.units.log1p ? form.units.Of(value, channel) : value * one[channel] + zero[channel]; };
    for (size_t pixel = 0, at = 0; pixel < pixels; ++pixel) {
        double apart = 0.0;
        for (size_t channel = 0; channel < form.channels; ++channel, ++at) {
            const double given = own(row[at], channel), back = own(model[at], channel);
            apart += std::abs(back - given);
            if (channel >= pictures.channels) continue;
            pictures.row[pixel * pictures.channels + channel] = Eight(given, 0);
            pictures.model[pixel * pictures.channels + channel] = Eight(back, 0);
        }
        pictures.apart[pixel] = Eight(apart / static_cast<double>(form.channels), 255);
    }
    return pictures;
}

RowPictures Shrunk(const RowPictures& pictures, size_t side) {
    const size_t step = (std::max(pictures.height, pictures.width) + side - 1) / side;
    if (step <= 1) return pictures;
    RowPictures shrunk;
    shrunk.height = (pictures.height + step - 1) / step, shrunk.width = (pictures.width + step - 1) / step;
    shrunk.channels = pictures.channels;
    const auto shrink = [&](const std::vector<uint8_t>& from, size_t channels, std::vector<uint8_t>& to) {
        to.resize(shrunk.height * shrunk.width * channels);
        for (size_t y = 0; y < shrunk.height; ++y)
            for (size_t x = 0; x < shrunk.width; ++x) {
                const size_t bottom = std::min((y + 1) * step, pictures.height), right = std::min((x + 1) * step, pictures.width);
                const size_t count = (bottom - y * step) * (right - x * step);
                for (size_t channel = 0; channel < channels; ++channel) {
                    size_t sum = 0;
                    for (size_t v = y * step; v < bottom; ++v)
                        for (size_t u = x * step; u < right; ++u) sum += from[(v * pictures.width + u) * channels + channel];
                    to[(y * shrunk.width + x) * channels + channel] = static_cast<uint8_t>((sum + count / 2) / count);
                }
            }
    };
    shrink(pictures.row, pictures.channels, shrunk.row);
    shrink(pictures.model, pictures.channels, shrunk.model);
    shrink(pictures.apart, 1, shrunk.apart);
    return shrunk;
}

std::string ChannelsNote(size_t channels) {
    if (channels <= 1 || channels == 3) return {};
    return std::string("The picture has ") + std::to_string(channels) + " channels: " + (channels > 3 ? "the first three are shown" : "the first is shown") +
           ", and the difference counts them all.";
}

// --- Words ---------------------------------------------------------------------

std::string ErrorText(double error) { return Value(error); }

std::string AboveWords(size_t above, size_t rows) { return Count(above) + " of " + Count(rows) + (rows == 1 ? " row" : " rows"); }

std::string SaveLabel(size_t above) {
    if (above == 0) return "Save the rows as a table";
    return above == 1 ? "Save the row as a table" : "Save the " + Count(above) + " rows as a table";
}

std::string PageWords(size_t start, size_t a_page, size_t rows) {
    const size_t last = std::min(start + a_page, rows);
    return (last > start + 1 ? Count(start + 1) + " to " + Count(last) : Count(last)) + " of " + Count(rows);
}

std::string FurtherOffWords(double error, const Ranking& ranking) {
    if (std::isnan(error)) return "The row has no error: the row or the model's answer holds a value that is not a number.";
    const size_t above = ranking.Above(error);
    if (above == 0) return "No other row of this test is further off.";
    return Count(above) + " of the " + Count(ranking.Rows()) + " rows " + (above == 1 ? "is" : "are") + " further off.";
}

bool SameError(double kept, double again, double size) {
    if (std::isnan(kept) || std::isnan(again)) return std::isnan(kept) && std::isnan(again);
    if (std::isinf(kept) || std::isinf(again)) return kept == again;
    return std::abs(kept - again) <= 1e-4 * kept + 1e-5 * (std::isfinite(size) ? size : 1.0) + 1e-7;
}

}  // namespace cyxwiz::row_errors
