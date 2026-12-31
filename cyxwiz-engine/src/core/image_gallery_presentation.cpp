#include "image_gallery_presentation.h"

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <limits>
#include <string_view>
#include <unordered_set>

namespace cyxwiz::image_gallery {

namespace {

enum ColumnAt : size_t { kSize, kChannels, kOnDisk, kQuality };
// The checks' bits; the reasons follow in kReasons' order.
constexpr uint32_t kUnreadable = 1u << 0, kFails = 1u << 1;
constexpr size_t kFirstReason = 2;
constexpr const char* kReasons[] = {"blurry", "low contrast", "dark", "bright", "duplicate"};

const char* ChannelsText(int channels) {
    switch (channels) {
        case 1: return "grey";
        case 3: return "colour";
        case 4: return "colour + alpha";
        default: return "";
    }
}

// The bits of a verdict ("blurry, low contrast").
uint32_t ReasonBits(std::string_view verdict) {
    uint32_t bits = 0;
    while (!verdict.empty()) {
        const size_t comma = verdict.find(", ");
        const std::string_view reason = verdict.substr(0, comma);
        for (size_t r = 0; r < std::size(kReasons); ++r)
            if (reason == kReasons[r]) bits |= 1u << (kFirstReason + r);
        verdict.remove_prefix(comma == std::string_view::npos ? verdict.size() : comma + 2);
    }
    return bits;
}

std::string Times(int width, int height) { return std::to_string(width) + " \xC3\x97 " + std::to_string(height); }

std::string Printed(const char* format, double value) {
    char text[32];
    std::snprintf(text, sizeof(text), format, value);
    return text;
}

}  // namespace

Pictures::Pictures(std::vector<Row> rows, const std::vector<std::string>& class_names, std::optional<samples::Category> parts)
    : rows_(std::move(rows)) {
    samples::Category classes;
    classes.name = "class";
    // Two classes shown by one name stay two: the later one has its number too.
    std::unordered_set<std::string> seen;
    for (size_t c = 0; c < class_names.size(); ++c)
        classes.values.push_back(seen.insert(class_names[c]).second ? class_names[c]
                                                                    : class_names[c] + " (" + std::to_string(c) + ")");
    classes.of_row.reserve(rows_.size());
    flags_.reserve(rows_.size());
    for (const Row& row : rows_) {
        // A class without a name is known by its number.
        while (row.label >= 0 && classes.values.size() <= static_cast<size_t>(row.label))
            classes.values.push_back(std::to_string(classes.values.size()));
        classes.of_row.push_back(row.label);
        uint32_t flags = row.readable ? 0 : kUnreadable;
        if (row.measured) {
            measured_ = true;
            if (!row.verdict.empty()) flags |= kFails | ReasonBits(row.verdict);
        }
        flags_.push_back(flags);
    }
    categories_.push_back(std::move(classes));
    if (parts) categories_.push_back(std::move(*parts));

    checks_ = {{"unreadable", "Unreadable", "The file cannot be read as an image"},
               {"fails", "Fails a check", "The quality checks reject it; Profile lists them", measured_, false}};
    for (const char* reason : kReasons) checks_.push_back({reason, reason, "Found by Profile's quality measurement"});
    orders_ = {{"Dataset order", "", false}, {"Smallest", "size", false}, {"Largest", "size", true}};
    if (measured_) orders_.push_back({"Blurriest", "quality", false});
    orders_.push_back({"Largest file", "bytes", true});
    orders_.push_back({"File name", "file", false});
    orders_.push_back({"Random", "random", false});
}

const std::vector<samples::Column>& Pictures::Columns() const {
    static const std::vector<samples::Column> columns = {
        {"size", "size", 1.0f, true, true, false},
        {"channels", "channels", 0.8f, false, false, false},
        {"bytes", "on disk", 0.8f, true, true, false},
        {"quality", "quality", 1.2f, true, false, true},
    };
    return columns;
}

std::string Pictures::Size(size_t row) const {
    const Row& r = rows_[row];
    return r.readable && r.width > 0 ? Times(r.width, r.height) : std::string("unreadable");
}

std::string Pictures::Cell(size_t row, size_t column) const {
    const Row& r = rows_[row];
    switch (column) {
        case kSize: return Size(row);
        case kChannels: return ChannelsText(r.channels);
        case kOnDisk: return samples::DiskText(r.bytes);
        case kQuality: return !r.measured ? "not measured" : r.verdict.empty() ? "passes" : r.verdict;
        default: return {};
    }
}

double Pictures::Rank(size_t row, size_t column) const {
    const Row& r = rows_[row];
    const double none = std::numeric_limits<double>::quiet_NaN();
    switch (column) {
        case kSize: return r.readable && r.width > 0 && r.height > 0 ? static_cast<double>(r.width) * r.height : none;
        case kOnDisk: return static_cast<double>(r.bytes);
        case kQuality: return r.measured ? r.blur : none;  // the blurriest first
        default: return none;
    }
}

samples::Facts Pictures::Detail(size_t row) const {
    const Row& r = rows_[row];
    samples::Facts out;
    const std::string number = std::to_string(r.label);
    const std::string name = r.label < 0 ? "no label" : categories_.front().values[static_cast<size_t>(r.label)];
    out.push_back({"Label", r.label < 0 || name == number ? name : number + " \xC2\xB7 " + name});
    if (categories_.size() > 1)
        if (const int32_t part = row < categories_[1].of_row.size() ? categories_[1].of_row[row] : -1; part >= 0)
            out.push_back({"Part", categories_[1].values[static_cast<size_t>(part)]});
    if (r.readable) {
        std::string size = Times(r.width, r.height) + " px";
        if (*ChannelsText(r.channels)) size += std::string(", ") + ChannelsText(r.channels);
        out.push_back({"Original", size});
    } else {
        out.push_back({"Original", "cannot be read as an image"});
    }
    out.push_back({"On disk", samples::DiskText(r.bytes)});
    if (r.measured) {
        out.push_back({"Blur", Printed("%.0f", r.blur)});
        out.push_back({"Brightness", Printed("%.0f", r.brightness)});
        out.push_back({"Contrast", Printed("%.2f", r.contrast)});
        out.push_back({"Verdict", r.verdict.empty() ? "passes the checks" : r.verdict});
        if (!r.duplicate_of.empty()) out.push_back({"Same as", r.duplicate_of});
    }
    out.push_back({"Path", r.path});
    return out;
}

}  // namespace cyxwiz::image_gallery
