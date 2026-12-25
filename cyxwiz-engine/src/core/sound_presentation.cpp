#include "sound_presentation.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace cyxwiz {

namespace {

// The first item of column `c` when `count` items share `columns` columns
// (count >= columns: every column has at least one).
size_t ColumnStart(size_t c, size_t count, size_t columns) { return c * count / columns; }

std::string Printed(const char* format, double value) {
    char text[32];
    std::snprintf(text, sizeof(text), format, value);
    return text;
}

std::string Minutes(double seconds, bool tenths) {
    // Rounded first, so 59.96 s is not 0:60.
    const long long tenth = std::llround(seconds * 10.0);
    const long long whole = tenths ? tenth / 10 : std::llround(std::floor(seconds));
    char text[48];
    if (tenths)
        std::snprintf(text, sizeof(text), "%lld:%02lld.%lld", whole / 60, whole % 60, tenth % 10);
    else
        std::snprintf(text, sizeof(text), "%lld:%02lld", whole / 60, whole % 60);
    return text;
}

std::string Decibels(double value) {
    const double db = 20.0 * std::log10(value);
    return Printed("%.1f", std::abs(db) < 0.05 ? 0.0 : db) + " dBFS";
}

}  // namespace

WaveformPeaks PeaksOf(const std::vector<float>& samples, size_t columns) {
    WaveformPeaks peaks;
    columns = std::min(columns, samples.size());
    peaks.low.reserve(columns);
    peaks.high.reserve(columns);
    for (size_t c = 0; c < columns; ++c) {
        const auto [low, high] = std::minmax_element(samples.begin() + ColumnStart(c, samples.size(), columns),
                                                     samples.begin() + ColumnStart(c + 1, samples.size(), columns));
        peaks.low.push_back(*low);
        peaks.high.push_back(*high);
        peaks.peak = std::max({peaks.peak, std::abs(*low), std::abs(*high)});
    }
    return peaks;
}

WaveformPeaks FitPeaks(const WaveformPeaks& peaks, size_t columns) {
    const size_t count = peaks.low.size();
    if (columns >= count) return peaks;
    WaveformPeaks fitted;
    fitted.peak = peaks.peak;
    for (size_t c = 0; c < columns; ++c) {
        const size_t first = ColumnStart(c, count, columns), end = ColumnStart(c + 1, count, columns);
        fitted.low.push_back(*std::min_element(peaks.low.begin() + first, peaks.low.begin() + end));
        fitted.high.push_back(*std::max_element(peaks.high.begin() + first, peaks.high.begin() + end));
    }
    return fitted;
}

MelPicture MelPictureOf(const std::vector<float>& mel, size_t frames, size_t bins, size_t max_width) {
    MelPicture picture;
    if (frames == 0 || bins == 0 || max_width == 0 || mel.size() != frames * bins) return picture;
    picture.width = std::min(frames, max_width);
    picture.height = bins;
    picture.values.resize(picture.width * bins);
    const auto [lowest, highest] = std::minmax_element(mel.begin(), mel.end());
    const float low = *lowest, span = *highest - *lowest;
    for (size_t x = 0; x < picture.width; ++x) {
        const size_t first = ColumnStart(x, frames, picture.width), end = ColumnStart(x + 1, frames, picture.width);
        for (size_t b = 0; b < bins; ++b) {
            float value = mel[first * bins + b];
            for (size_t f = first + 1; f < end; ++f) value = std::max(value, mel[f * bins + b]);
            picture.values[(bins - 1 - b) * picture.width + x] = span > 0.0f ? (value - low) / span : 0.0f;
        }
    }
    return picture;
}

SoundLevel LevelOf(const std::vector<float>& samples) {
    SoundLevel level;
    double squares = 0.0;
    for (const float sample : samples) {
        level.peak = std::max(level.peak, std::abs(static_cast<double>(sample)));
        squares += static_cast<double>(sample) * sample;
    }
    if (!samples.empty()) level.rms = std::sqrt(squares / static_cast<double>(samples.size()));
    return level;
}

std::string LevelText(const SoundLevel& level) {
    if (!(level.peak > 0.0)) return "silent";
    return "peak " + Decibels(level.peak) + " \xC2\xB7 RMS " + Decibels(level.rms);
}

std::string SoundLengthText(double seconds) {
    return seconds < 59.995 ? Printed("%.2f s", seconds) : Minutes(seconds, true);
}

std::string SoundPositionText(double position, double length) {
    position = std::clamp(position, 0.0, length);
    if (length < 59.995) return Printed("%.2f", position) + " / " + Printed("%.2f s", length);
    return Minutes(position, false) + " / " + Minutes(length, false);
}

std::vector<TimeMark> TimeMarksOf(double length, size_t most) {
    std::vector<TimeMark> marks;
    if (!(length > 0.0) || !std::isfinite(length) || most < 2) return marks;
    // The smallest step of 1, 2 or 5 times a power of ten that is not too many.
    double step = std::pow(10.0, std::floor(std::log10(length)) - 2.0);
    const double factors[] = {2.0, 2.5, 2.0};  // 1 -> 2 -> 5 -> 10
    for (int i = 0; std::floor(length / step + 1e-9) + 1.0 > static_cast<double>(most); ++i) step *= factors[i % 3];
    const int decimals = std::max(0, static_cast<int>(std::ceil(-std::log10(step) - 1e-9)));
    const int count = static_cast<int>(std::floor(length / step + 1e-9));
    for (int i = 0; i <= count; ++i) {
        char text[32];
        std::snprintf(text, sizeof(text), i == count ? "%.*f s" : "%.*f", i ? decimals : 0, i * step);
        marks.push_back({i * step, text});
    }
    return marks;
}

const char* ScaleWord(audio::FeatureScale scale) {
    switch (scale) {
        case audio::FeatureScale::Decibel: return "dB";
        case audio::FeatureScale::Log: return "natural log";
        case audio::FeatureScale::Linear: break;
    }
    return "linear";
}

std::string MelSettingsText(const audio::AudioFeatureSpec& spec, const char* scale) {
    std::string text = "n_fft " + std::to_string(spec.n_fft) + ", hop " + std::to_string(spec.HopLength()) + ", " +
                       std::to_string(spec.n_mels) + (spec.mel_scale == audio::MelScale::Slaney ? " Slaney" : " HTK") +
                       " bins, " + (scale ? scale : ScaleWord(spec.scale));
    if (spec.scale == audio::FeatureScale::Decibel && spec.top_db > 0.0f) text += Printed(" top %g", spec.top_db);
    return text;
}

std::string GroupedCount(int64_t value) {
    std::string text = std::to_string(value);
    const size_t digits = text.size() - (value < 0 ? 1 : 0);
    for (size_t i = 3; i < digits; i += 3) text.insert(text.size() - i - (i / 3 - 1), ",");
    return text;
}

std::string Counted(int64_t count, const char* one) {
    return GroupedCount(count) + " " + one + (count == 1 ? "" : "s");
}

}  // namespace cyxwiz
