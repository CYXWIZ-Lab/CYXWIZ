#include "sound_profile_presentation.h"

#include "count_text.h"
#include "sound_gallery_presentation.h"
#include "task_list_presentation.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>
#include <set>
#include <string_view>

namespace cyxwiz::sound_profile {

namespace {

using samples::Category;
using sound_gallery::LevelDbText;

std::string Printed(const char* format, double value) {
    char text[32];
    std::snprintf(text, sizeof(text), format, value);
    return text;
}

std::string Plural(const std::string& name) { return name + (name.ends_with('s') ? "es" : "s"); }

std::vector<size_t> Counts(const Category& category) {
    std::vector<size_t> counts(category.values.size(), 0);
    for (const int32_t v : category.of_row)
        if (v >= 0) ++counts[static_cast<size_t>(v)];
    return counts;
}

// "10 classes, 40 each", "2 classes, 3 to 500 each".
std::string CategoryNote(const Category& category) {
    const auto counts = Counts(category);
    if (counts.empty()) return {};
    const auto [least, most] = std::minmax_element(counts.begin(), counts.end());
    const size_t n = counts.size();
    std::string text = CountText(n) + " " + (n == 1 ? category.name : Plural(category.name)) + ", ";
    return text + (*least == *most ? CountText(*most) : CountText(*least) + " to " + CountText(*most)) + " each";
}

// "WAV files", "FLAC and WAV files".
std::string KindsNote(const SoundIndex& index) {
    std::set<std::string> kinds;
    for (size_t r = 0; r < index.Count() && kinds.size() < 4; ++r) {
        const std::string_view file = index.File(r);
        const size_t dot = file.rfind('.');
        std::string kind(dot == std::string_view::npos ? "" : file.substr(dot + 1));
        for (char& c : kind) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        if (!kind.empty()) kinds.insert(std::move(kind));
    }
    if (kinds.empty()) return "files";
    if (kinds.size() > 3) return "files of several types";
    std::string text;
    for (auto it = kinds.begin(); it != kinds.end(); ++it)
        text += (it == kinds.begin() ? "" : std::next(it) == kinds.end() ? " and " : ", ") + *it;
    return text + " files";
}

struct Totals {
    size_t read = 0, unreadable = 0, looked_at = 0;
    double seconds = 0.0, shortest = 0.0, longest = 0.0;
    int64_t bytes = 0;
    std::set<int> rates, channels;
    std::vector<size_t> of_check;
};

Totals Add(const SoundIndex& index) {
    Totals t;
    t.of_check.assign(SoundChecks().size(), 0);
    for (size_t r = 0; r < index.Count(); ++r) {
        const SoundFacts& f = index.facts[r];
        const uint32_t checks = index.checks[r];
        for (size_t c = 0; c < t.of_check.size(); ++c)
            if (checks >> c & 1u) ++t.of_check[c];
        t.bytes += static_cast<int64_t>(index.bytes[r]);
        if (!f.error.empty()) {
            ++t.unreadable;
            continue;
        }
        if (checks) ++t.looked_at;
        const double seconds = f.Seconds();
        t.shortest = t.read == 0 ? seconds : std::min(t.shortest, seconds);
        t.longest = std::max(t.longest, seconds);
        t.seconds += seconds;
        ++t.read;
        t.rates.insert(f.sample_rate);
        t.channels.insert(f.channels);
    }
    return t;
}

size_t Bit(SoundCheck check) {
    size_t bit = 0;
    while ((1u << bit) != check) ++bit;
    return bit;
}

std::string ChannelsNote(const std::set<int>& channels) {
    if (channels.empty()) return {};
    if (channels.size() == 1) return sound_gallery::ChannelCountText(*channels.begin());
    return std::to_string(*channels.begin()) + " to " + std::to_string(*channels.rbegin()) + " channels";
}

std::vector<Tile> Tiles(const Input& in, const Totals& t) {
    const SoundIndex& index = *in.index;
    std::vector<Tile> tiles;
    tiles.push_back({"Recordings", CountText(index.Count()),
                     index.categories.empty() ? std::string("no labels") : CategoryNote(index.categories.front())});
    tiles.push_back({"Total length", task_list::Duration(std::llround(t.seconds * 1000.0)),
                     t.read == 0 ? std::string("none can be read")
                                 : SoundLengthText(t.shortest) + " to " + SoundLengthText(t.longest) + ", mean " +
                                       SoundLengthText(t.seconds / static_cast<double>(t.read))});
    tiles.push_back({"On disk", samples::DiskText(t.bytes), KindsNote(index)});
    if (!t.rates.empty()) {
        Tile format{"Format", sound_gallery::RateText(*t.rates.begin()), ChannelsNote(t.channels)};
        if (t.rates.size() == 1 && t.channels.size() == 1) format.note += ", all the same";
        if (t.rates.size() > 1) {
            format.value += " to " + sound_gallery::RateText(*t.rates.rbegin());
            format.note = std::to_string(t.rates.size()) + " sample rates, " + format.note;
        }
        if (in.sample_rate > 0 && (t.rates.size() > 1 || *t.rates.begin() != in.sample_rate))
            format.note += "; read at " + sound_gallery::RateText(in.sample_rate);
        tiles.push_back(std::move(format));
    }
    tiles.push_back({"Cannot be read", CountText(t.unreadable), t.unreadable == 0 ? "every file opens" : "training leaves them out"});
    std::string what;
    size_t kinds = 0;
    for (size_t c = 0; c < t.of_check.size(); ++c) {
        if (t.of_check[c] == 0 || c == Bit(kSoundUnreadable) || c == Bit(kSoundEmpty)) continue;
        std::string name = SoundChecks()[c].label;
        name[0] = static_cast<char>(std::tolower(static_cast<unsigned char>(name[0])));
        what += (kinds++ ? " or " : "") + name;
    }
    tiles.push_back({"To look at", CountText(t.looked_at), what.empty() ? "nothing found" : what});
    return tiles;
}

// Of the recordings with `check`, the value of a category that holds all of
// them, or three quarters and more, when it holds far less of the set: "and
// all are of speaker theo" / "48 of them of speaker lucas".
std::string Whose(const SoundIndex& index, SoundCheck check, size_t found) {
    if (found < 4) return {};
    for (const Category& category : index.categories) {
        if (category.values.size() < 2) continue;
        std::vector<size_t> with(category.values.size(), 0);
        for (size_t r = 0; r < index.Count(); ++r)
            if (const int32_t v = category.of_row[r]; v >= 0 && (index.checks[r] & check)) ++with[static_cast<size_t>(v)];
        const auto most = std::max_element(with.begin(), with.end());
        const auto value = static_cast<size_t>(most - with.begin());
        if (*most * 4 < found * 3 || Counts(category)[value] * 2 > index.Count()) continue;
        const std::string who = category.name + " " + category.values[value];
        return *most == found ? ", and all are of " + who : ", " + CountText(*most) + " of them of " + who;
    }
    return {};
}

double Middle(std::vector<double>& values) {
    if (values.empty()) return std::numeric_limits<double>::quiet_NaN();
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
}

std::vector<Finding> Findings(const SoundIndex& index, const Totals& t) {
    std::vector<Finding> out;
    // A Row Filter asks for the last two, and the rows of a table have other columns.
    const uint32_t helped = kSoundQuiet | kSoundLongSilence | (index.column.empty() ? kSoundClipped | kSoundCopy : 0u);
    const auto add = [&](SoundCheck check, const char* one, const char* many, const std::string& more = {}) {
        if (const size_t n = t.of_check[Bit(check)]; n > 0)
            out.push_back({CountText(n) + " " + (n == 1 ? one : many) + more + ".", SoundChecks()[Bit(check)].key, n,
                           (check & helped) != 0});
    };
    const auto found = [&](SoundCheck check) { return t.of_check[Bit(check)]; };
    std::string below = Whose(index, kSoundQuiet, found(kSoundQuiet));
    std::vector<double> quiet;
    for (size_t r = 0; r < index.Count(); ++r)
        if ((index.checks[r] & kSoundQuiet) && index.facts[r].rms > 0.0) quiet.push_back(index.facts[r].LevelDb());
    if (const double gap = index.usual_level_db - Middle(quiet); std::isfinite(gap))
        below += ": about " + Printed("%.0f dB", gap) + " below the others";
    add(kSoundQuiet, "is very quiet", "are very quiet", below);
    add(kSoundLongSilence, "has silence in more than 30 % of its length", "have silence in more than 30 % of their length",
        Whose(index, kSoundLongSilence, found(kSoundLongSilence)));
    add(kSoundUnreadable, "cannot be read", "cannot be read");
    add(kSoundEmpty, "is empty", "are empty");
    add(kSoundClipped, "is clipped: its peaks are cut off at full scale", "are clipped: their peaks are cut off at full scale",
        Whose(index, kSoundClipped, found(kSoundClipped)));
    add(kSoundCopy, "is an exact copy of another", "are exact copies of others");
    add(kSoundLeftOut, "can be read, but its row cannot be used", "can be read, but their rows cannot be used");
    if (t.read > 0) {
        const bool clipped = found(kSoundClipped) > 0, copies = found(kSoundCopy) > 0;
        if (!clipped && !copies) out.push_back({"No clipped recording, and no two are the same.", {}});
        else if (!clipped) out.push_back({"No clipped recording.", {}});
        else if (!copies) out.push_back({"No two recordings are the same.", {}});
    }
    return out;
}

void Groups(const Input& in, View& view) {
    const SoundIndex& index = *in.index;
    for (const Category& category : index.categories) view.categories.push_back(category.name);
    if (view.categories.empty()) return;
    const auto chosen = std::find(view.categories.begin(), view.categories.end(), in.by);
    view.category = chosen != view.categories.end() ? static_cast<int>(chosen - view.categories.begin())
                    : view.categories.size() > 1 && view.categories.front() == "class" ? 1
                                                                                        : 0;
    const Category& by = index.categories[static_cast<size_t>(view.category)];
    struct Sum {
        size_t count = 0, read = 0, heard = 0;
        double seconds = 0.0, level = 0.0;
    };
    std::vector<Sum> sums(by.values.size());
    for (size_t r = 0; r < index.Count(); ++r) {
        if (by.of_row[r] < 0) continue;
        Sum& sum = sums[static_cast<size_t>(by.of_row[r])];
        ++sum.count;
        const SoundFacts& f = index.facts[r];
        if (!f.error.empty()) continue;
        ++sum.read;
        sum.seconds += f.Seconds();
        if (f.rms <= 0.0) continue;
        ++sum.heard;
        sum.level += f.LevelDb();
    }
    size_t least = std::numeric_limits<size_t>::max(), most = 0;
    for (size_t v = 0; v < sums.size(); ++v) {
        const Sum& sum = sums[v];
        least = std::min(least, sum.count);
        most = std::max(most, sum.count);
        view.groups.push_back({by.values[v], CountText(sum.count),
                               sum.heard ? LevelDbText(sum.level / static_cast<double>(sum.heard)) : std::string("silent"),
                               sum.read ? SoundLengthText(sum.seconds / static_cast<double>(sum.read)) : std::string(),
                               static_cast<float>(sum.count) / static_cast<float>(std::max<size_t>(1, index.Count()))});
        if (sum.read == 0) view.groups.back().level.clear();
    }
    if (sums.size() < 2) return;
    if (least == 0) view.balance = "Some have no recording.";
    else if (static_cast<double>(most) / static_cast<double>(least) < 1.1) view.balance = "Balanced.";
    else view.balance = "The largest is " + Printed("%.1f", static_cast<double>(most) / static_cast<double>(least)) + "x the smallest.";
}

std::string Hertz(double hz) { return hz < 1000.0 ? Printed("%.0f Hz", hz) : sound_gallery::RateText(static_cast<int>(std::lround(hz))); }

void Bands(const Input& in, View& view) {
    const GraphFeatures& g = in.features;
    view.bands_title = g.any && !g.mel ? "Feature statistics" : "Band statistics";
    view.running = in.step != Input::Step::Idle;
    const std::string what = g.mel ? CountText(g.bins) + " Mel bands" : CountText(g.bins) + " values the " + g.name + " gives a frame";
    if (!g.any) {
        view.measure_reason = "The graph has no Mel Spectrogram or other feature node that reads this set";
        view.bands_note = "The mean and spread of each Mel band need a graph with a Mel Spectrogram, or another feature "
                          "node, after this Data Input.";
    } else if (view.running) {
        view.bands_note = in.step == Input::Step::Preparing ? "Preparing the features of the recordings..."
                                                            : "Measuring the " + what + "...";
    } else if (!in.mean.empty()) {
        view.bands_note = "Mean and spread of each of the " + what + ", on the " + CountText(in.measured_on) +
                          (in.measured_on < in.usable ? " training recordings only" : " recordings") + ", " +
                          CountText(static_cast<uint64_t>(in.frames)) + " frames.";
        for (size_t b = 0; b < in.mean.size(); ++b) {
            view.band.push_back(static_cast<double>(b));
            view.mean.push_back(in.mean[b]);
            view.low.push_back(in.mean[b] - in.std_dev[b]);
            view.high.push_back(in.mean[b] + in.std_dev[b]);
        }
        view.band_lo = g.mel ? Hertz(g.lowest_hz) : "1";
        view.band_hi = g.mel ? Hertz(g.highest_hz) : CountText(in.mean.size());
    } else {
        view.bands_note = "Mean and spread of each of the " + what +
                          ", on the training recordings only. Measure makes the prepared set first when there is none.";
    }
    if (!in.error.empty() && !view.running) view.bands_note = in.error;
    view.can_measure = g.any && g.parts_known && !view.running;
    if (g.any && !g.parts_known)
        view.measure_reason = "The steps before the Data Split say which recordings are in Train, and they run when training starts";
    view.uses_them = g.any && g.normalize && g.statistics == "per_bin";
    view.can_use = g.any && g.normalize && g.can_set && !view.uses_them;
    if (view.uses_them)
        view.use_reason = "Normalize scales each " + std::string(g.mel ? "band" : "value") +
                          " by its own mean and spread. A run measures them on its training recordings when it starts.";
    else if (!g.any) view.use_reason = view.measure_reason;
    else if (!g.normalize) view.use_reason = "The graph has no Normalize node after the features";
    else if (!g.can_set) view.use_reason = "Normalize can be set from Data Studio only";
    else
        view.use_reason = "Sets Normalize's Statistics to Per bin: each " + std::string(g.mel ? "band" : "value") +
                          " is scaled by its own mean and spread, measured on the training recordings when a run starts.";
}

}  // namespace

Histogram MakeHistogram(const std::vector<double>& values, size_t most) {
    Histogram h;
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    for (const double v : values) {
        if (!std::isfinite(v)) continue;
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    if (!(hi >= lo) || most == 0) return h;
    double width = std::pow(10.0, std::floor(std::log10(std::max(hi - lo, 1e-3))) - 2.0);
    // The bins from the width's multiple at or under the lowest value.
    const auto bins = [&](double w) { return static_cast<size_t>(std::floor(hi / w + 1e-9) - std::floor(lo / w + 1e-9)) + 1; };
    for (int step = 0; bins(width) > most; ++step) width *= step % 3 == 1 ? 2.5 : 2.0;  // 1, 2, 5, 10, ...
    const double first = std::floor(lo / width + 1e-9);
    h.counts.assign(bins(width), 0);
    h.lo = first * width;
    h.hi = (first + static_cast<double>(h.counts.size())) * width;
    for (const double v : values)
        if (std::isfinite(v)) ++h.counts[std::min(h.counts.size() - 1, static_cast<size_t>(std::max(0.0, std::floor(v / width + 1e-9) - first)))];
    return h;
}

View Build(const Input& in) {
    View view;
    if (!in.index) return view;
    const SoundIndex& index = *in.index;
    const Totals totals = Add(index);
    view.tiles = Tiles(in, totals);
    std::vector<double> lengths, levels, silences;
    lengths.reserve(totals.read);
    levels.reserve(totals.read);
    silences.reserve(totals.read);
    for (const SoundFacts& f : index.facts) {
        if (!f.error.empty()) continue;
        lengths.push_back(f.Seconds());
        levels.push_back(f.LevelDb());
        silences.push_back(100.0 * f.SilenceShare());
    }
    view.lengths = MakeHistogram(lengths);
    view.levels = MakeHistogram(levels);
    view.silences = MakeHistogram(silences);
    Groups(in, view);
    view.findings = Findings(index, totals);
    Bands(in, view);

    for (const PreparedSet& set : in.sets)
        view.sets.push_back({set.settings, set.clip, sound_gallery::RateText(set.sample_rate),
                             samples::DiskText(static_cast<int64_t>(set.bytes)), set.device, set.in_use});
    if (!in.sets_listed) view.sets_note = "Looking in the cache...";
    else if (in.sets.empty()) view.sets_note = "None yet: training or Measure makes the first.";
    else if (in.features.any && std::none_of(in.sets.begin(), in.sets.end(), [](const PreparedSet& s) { return s.in_use; }))
        view.sets_note = "None is of this graph's settings: training or Measure makes it.";
    return view;
}

}  // namespace cyxwiz::sound_profile
