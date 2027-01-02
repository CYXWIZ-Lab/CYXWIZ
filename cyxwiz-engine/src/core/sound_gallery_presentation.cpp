#include "sound_gallery_presentation.h"

#include "path_text.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

namespace cyxwiz::sound_gallery {

namespace {

enum ColumnAt : size_t { kLength, kLevel, kFound };

std::string Printed(const char* format, double value) {
    char text[32];
    std::snprintf(text, sizeof(text), format, value);
    return text;
}

// "Class" of "class"; a name in other letters as it is.
std::string Title(std::string name) {
    if (!name.empty() && name[0] >= 'a' && name[0] <= 'z') name[0] = static_cast<char>(name[0] - 'a' + 'A');
    return name;
}

std::string Share(double share) { return Printed("%.0f %%", 100.0 * share); }

std::string ValueOf(const samples::Category& category, size_t row) {
    const int32_t value = row < category.of_row.size() ? category.of_row[row] : -1;
    return value >= 0 ? category.values[static_cast<size_t>(value)] : std::string();
}

}  // namespace

Recordings::Recordings(std::shared_ptr<const SoundIndex> index, std::optional<samples::Category> parts)
    : index_(std::move(index)), categories_(index_->categories) {
    if (!parts) return;
    // The set may have a column of the same name.
    for (const samples::Category& category : categories_)
        if (category.name == parts->name) parts->name += " of the split";
    categories_.push_back(std::move(*parts));
}

std::string Recordings::Path(size_t row) const { return PathText(index_->Path(row)); }

const std::vector<samples::Column>& Recordings::Columns() const {
    static const std::vector<samples::Column> columns = {
        {"length", "length", 0.6f, true, true, false},
        {"level", "level", 0.6f, true, false, false},
        {"found", "found", 0.9f, true, false, true},
    };
    return columns;
}

const std::vector<samples::Order>& Recordings::Orders() const {
    static const std::vector<samples::Order> orders = {
        {"Dataset order", "", false}, {"Quietest", "level", false}, {"Loudest", "level", true},
        {"Shortest", "length", false}, {"Longest", "length", true}, {"File name", "file", false},
        {"Random", "random", false},
    };
    return orders;
}

std::string Recordings::Cell(size_t row, size_t column) const {
    const SoundFacts& facts = index_->facts[row];
    switch (column) {
        case kLength: return facts.error.empty() ? SoundLengthText(facts.Seconds()) : std::string();
        case kLevel: return facts.error.empty() ? LevelDbText(facts.LevelDb()) : std::string();
        case kFound: return SoundChecksText(index_->checks[row]);
        default: return {};
    }
}

double Recordings::Rank(size_t row, size_t column) const {
    const SoundFacts& facts = index_->facts[row];
    const double none = std::numeric_limits<double>::quiet_NaN();
    switch (column) {
        case kLength: return facts.error.empty() ? facts.Seconds() : none;
        case kLevel: return facts.error.empty() ? facts.LevelDb() : none;
        case kFound: return index_->checks[row] ? static_cast<double>(index_->checks[row]) : none;
        default: return none;
    }
}

std::string Recordings::Size(size_t row) const {
    const SoundFacts& facts = index_->facts[row];
    return facts.error.empty() ? SoundLengthText(facts.Seconds()) : std::string();
}

samples::Facts Recordings::Detail(size_t row) const {
    const SoundFacts& f = index_->facts[row];
    samples::Facts out;
    for (const samples::Category& category : categories_)
        if (std::string value = ValueOf(category, row); !value.empty()) out.push_back({Title(category.name), std::move(value)});
    if (const std::string_view text = index_->Text(row); !text.empty()) out.push_back({"Text", std::string(text)});
    if (f.error.empty()) {
        out.push_back({"Length", SoundLengthText(f.Seconds())});
        out.push_back({"Level", LevelDbText(f.LevelDb())});
        out.push_back({"Peak", LevelDbText(f.PeakDb()) +
                                   (f.clipped > 0 ? ", " + GroupedCount(f.clipped) + " samples clipped" : std::string())});
        const auto seconds = [&](int64_t samples) {
            return SoundLengthText(static_cast<double>(samples) / std::max(1, f.sample_rate));
        };
        if (f.rms > 0.0)
            out.push_back({"Silence", seconds(f.silent_start) + " at the start, " + seconds(f.silent_end) + " at the end (" +
                                          Share(f.SilenceShare()) + ")"});
        out.push_back({"Format", FormatText(f.sample_rate, f.channels)});
    }
    if (const uint32_t checks = index_->checks[row]) out.push_back({"Found", SoundChecksText(checks)});
    if (const int32_t copy = index_->copy_of[row]; copy >= 0)
        out.push_back({"Same as", index_->Inside(static_cast<size_t>(copy))});
    if (std::string why = index_->Problem(row); !why.empty()) out.push_back({"Not used", std::move(why)});
    out.push_back({"On disk", samples::DiskText(static_cast<int64_t>(index_->bytes[row]))});
    out.push_back({"Path", Path(row)});
    return out;
}

std::string OfColumn(const std::string& column) { return column.empty() ? std::string() : " of the column '" + column + "'"; }

std::string LevelDbText(double db) {
    if (!std::isfinite(db)) return "silent";
    return Printed("%.1f dB", std::abs(db) < 0.05 ? 0.0 : db);
}

std::string RateText(int sample_rate) {
    std::string text = Printed("%.3f", sample_rate / 1000.0);
    while (text.back() == '0') text.pop_back();
    if (text.back() == '.') text.pop_back();
    return text + " kHz";
}

std::string ChannelCountText(int channels) {
    return channels == 1 ? "one channel" : std::to_string(channels) + " channels";
}

std::string FormatText(int sample_rate, int channels, const std::string& sample_format) {
    return RateText(sample_rate) + ", " + (sample_format.empty() ? "" : sample_format + ", ") + ChannelCountText(channels);
}

std::string Sentence(const Recordings& recordings, size_t row) {
    const SoundIndex& index = recordings.Index();
    const SoundFacts& f = index.facts[row];
    std::string text;
    for (const samples::Category& category : index.categories)
        if (const std::string value = ValueOf(category, row); !value.empty())
            text += (text.empty() ? "" : ", ") + category.name + " " + value;
    if (!text.empty()) text = Title(text) + ". ";
    const uint32_t checks = index.checks[row];
    if (checks & (kSoundUnreadable | kSoundEmpty)) return text + "It cannot be used: " + index.Problem(row) + ".";
    if (f.rms <= 0.0) return text + "It holds only silence.";
    std::string found;
    if (checks & kSoundQuiet) {
        found += "Very quiet: " + LevelDbText(f.LevelDb());
        if (std::isfinite(index.usual_level_db)) found += ", where most are near " + Printed("%.0f dB", index.usual_level_db);
        found += ". ";
    }
    if (checks & kSoundLongSilence) {
        const char* where = f.silent_start == 0 ? "at the end"
                            : f.silent_end == 0 ? "at the start"
                            : f.silent_start > 4 * f.silent_end ? "mostly at the start"
                            : f.silent_end > 4 * f.silent_start ? "mostly at the end"
                                                                : "at the start and the end";
        found += (f.SilenceShare() > 0.5 ? "More than half of it is silence " : Share(f.SilenceShare()) + " of it is silence ") +
                 std::string(where) + ". ";
    }
    if (checks & kSoundClipped) found += GroupedCount(f.clipped) + " samples are clipped at full scale. ";
    if (checks & kSoundCopy)
        found += "The same sound as " + index.Inside(static_cast<size_t>(index.copy_of[row])) + ". ";
    if (checks & kSoundLeftOut) found += "Training leaves it out: " + index.Problem(row) + ". ";
    if (found.empty()) found = SoundLengthText(f.Seconds()) + " at " + LevelDbText(f.LevelDb()) + ". Nothing found. ";
    found.pop_back();
    return text + found;
}

Window Zoomed(const Window& window, double factor, double at, double length) {
    if (!(length > 0.0) || !(window.Length() > 0.0)) return {0.0, std::max(0.0, length)};
    const double wide = std::clamp(window.Length() * factor, std::min(0.01, length), length);
    const double place = std::clamp((at - window.from) / window.Length(), 0.0, 1.0);
    return Moved({at - place * wide, at + (1.0 - place) * wide}, 0.0, length);
}

Window Moved(const Window& window, double seconds, double length) {
    const double wide = std::min(window.Length(), length);
    const double from = std::clamp(window.from + seconds, 0.0, std::max(0.0, length - wide));
    return {from, from + wide};
}

std::vector<TimeMark> MarksIn(const Window& window, size_t most) {
    std::vector<TimeMark> marks;
    if (!(window.Length() > 0.0) || most < 2) return marks;
    // The steps of a sound as long as the window, from 0 on.
    const std::vector<TimeMark> steps = TimeMarksOf(window.Length(), most);
    if (steps.size() < 2) return steps;
    const double step = steps[1].seconds;
    const int decimals = std::max(0, static_cast<int>(std::ceil(-std::log10(step) - 1e-9)));
    for (double n = std::ceil(window.from / step - 1e-9); n * step <= window.to + 1e-9 * step; n += 1.0) {
        char text[32];
        std::snprintf(text, sizeof(text), "%.*f", n == 0.0 ? 0 : decimals, n * step);
        marks.push_back({n * step, text});
    }
    if (!marks.empty()) marks.back().label += " s";
    return marks;
}

}  // namespace cyxwiz::sound_gallery
