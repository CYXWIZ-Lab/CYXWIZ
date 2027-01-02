#include "data_input_presentation.h"

#include "audio_formats.h"
#include "image_formats.h"
#include "path_text.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <sstream>

namespace cyxwiz::data_input_view {

std::string FormatCount(int64_t value) {
    const bool negative = value < 0;
    std::string digits = std::to_string(negative ? -value : value);
    for (int i = static_cast<int>(digits.size()) - 3; i > 0; i -= 3) digits.insert(static_cast<size_t>(i), ",");
    return negative ? "-" + digits : digits;
}

std::string FormatSize(uint64_t bytes) {
    const char* units[] = {"B", "KB", "MB", "GB", "TB"};
    double size = static_cast<double>(bytes);
    int unit = 0;
    while (size >= 1024.0 && unit < 4) {
        size /= 1024.0;
        ++unit;
    }
    char buffer[32];
    if (unit == 0) std::snprintf(buffer, sizeof(buffer), "%llu B", static_cast<unsigned long long>(bytes));
    else std::snprintf(buffer, sizeof(buffer), "%.1f %s", size, units[unit]);
    return buffer;
}

std::string FormatSeconds(double seconds) {
    char buffer[32];
    if (seconds < 1.0) std::snprintf(buffer, sizeof(buffer), "%.0f ms", seconds * 1000.0);
    else std::snprintf(buffer, sizeof(buffer), "%.2f s", seconds);
    return buffer;
}

namespace {

// What one row of each kind of data is called.
const char* RowWord(const StripInput& in) {
    switch (in.backend) {
        case Backend::ImageFolder: return "images";
        case Backend::AudioFolder: return "clips";
        case Backend::Text: return "samples";
        default: return "rows";
    }
}

std::string KindWord(const StripInput& in) {
    switch (in.backend) {
        case Backend::ImageFolder: return "images";
        case Backend::AudioFolder: return "audio";
        case Backend::Text: return "text";
        default: return "table";
    }
}

// How the loaded data is held.
std::string Holding(const StripInput& in) {
    switch (in.backend) {
        case Backend::ParquetDisk: return "kept on disk (Parquet, " + FormatSize(in.bytes) + "), read a row group at a time";
        case Backend::ImageFolder: return "decoded once at the Resize size into cache/images when training starts";
        case Backend::AudioFolder: return "prepared once into cache/audio when training starts";
        default:
            if (in.bytes == 0) return {};
            return in.bytes_estimate ? "about " + FormatSize(in.bytes) + " in memory when fully read"
                                     : FormatSize(in.bytes) + " in memory";
    }
}

}  // namespace

Strip BuildStrip(const StripInput& in) {
    Strip s;
    s.title = in.source.empty() ? "No file or folder chosen"
              : in.cloud        ? in.source
                                : PathText(PathFromText(in.source).filename());
    if (s.title.empty()) s.title = in.source;  // a path ending in a separator

    if (in.loading) {
        s.tone = LoadTone::Loading;
        s.state = in.loading_message.empty() ? "Loading" : "Loading: " + in.loading_message;
        s.detail = FormatSeconds(in.loading_seconds);
        s.note = "Runs in the background (Background Tasks shows it). Close the dialog or switch tabs freely; OK and "
                 "Apply wait for it.";
        return s;
    }
    if (in.failed && !in.loaded) {
        s.tone = LoadTone::Failed;
        s.state = "Not loaded";
        s.detail = in.failure;
        s.note = in.source.empty() ? "Choose a file or folder in Source, then Apply."
                                   : "Fix the source in Source, then Apply.";
        return s;
    }
    if (!in.loaded && in.cloud) {
        s.tone = LoadTone::NotLoaded;
        s.state = "Not loaded";
        s.detail = "CyxCloud";
        if (!in.cloud_dataset.empty()) s.detail += " \xC2\xB7 " + in.cloud_dataset;
        if (!in.kind.empty()) s.detail += " \xC2\xB7 " + in.kind;
        if (in.file_size > 0) s.facts.push_back({FormatSize(in.file_size), "in CyxCloud"});
        s.facts.push_back({"no", "local copy"});
        s.note = "A node trains from CyxCloud without a copy here. Preview on this computer reads a sample "
                 "through the gateway.";
        return s;
    }
    if (!in.loaded) {
        s.tone = LoadTone::NotLoaded;
        s.state = "Not loaded";
        s.detail = in.source.empty() && !in.hub.empty() ? in.hub : in.kind;
        if (in.file_size > 0) s.facts.push_back({FormatSize(in.file_size), "on disk"});
        if (in.hub_downloading) s.note = "Files are being downloaded from " + in.hub + ".";
        else if (!in.hub.empty()) s.note = "Choose the files to download. Nothing is downloaded before you press Download.";
        else s.note = in.source.empty() ? "Choose a file or folder in Source." : "Apply loads it.";
        return s;
    }

    s.tone = LoadTone::Loaded;
    s.state = in.load_seconds >= 0.0 ? "Loaded in " + FormatSeconds(in.load_seconds) : "Loaded";
    if (!in.dataset_name.empty()) {
        const std::string kind = in.time_column.empty() ? KindWord(in) : "time series by " + in.time_column;
        s.detail = "as " + in.dataset_name + " (" + kind + ")";
    }
    s.facts.push_back({FormatCount(in.rows), RowWord(in)});
    if (in.left_out > 0) s.facts.push_back({FormatCount(in.left_out), "left out (see Audit)"});
    if (in.classes >= 0) s.facts.push_back({FormatCount(in.classes), in.classes == 1 ? "class" : "classes"});
    if (in.cols > 1) s.facts.push_back({FormatCount(in.cols), "columns"});
    if (in.file_size > 0) s.facts.push_back({FormatSize(in.file_size), "on disk"});
    if (in.audit_errors > 0 || in.audit_warnings > 0)
        s.facts.push_back({std::to_string((std::max)(0, in.audit_errors)) + " / " +
                               std::to_string((std::max)(0, in.audit_warnings)),
                           "audit errors / warnings"});
    s.usable = in.checking ? std::string() : in.usable;
    s.all_usable = in.all_usable;
    s.note = in.checking ? "Loaded. Its rows are read now, and the files their cells name: the Columns tab shows what is found." : Holding(in);
    // An Apply that failed while an earlier load stays registered.
    if (in.failed) {
        s.note = "The last Apply failed: " + in.failure;
        s.note_warns = true;
    }
    return s;
}

std::string WithKeptSet(std::string failure) {
    while (!failure.empty() && (failure.back() == ' ' || failure.back() == '\n')) failure.pop_back();
    if (!failure.empty() && failure.back() != '.' && failure.back() != '!' && failure.back() != '?') failure += '.';
    return failure + (failure.empty() ? "" : " ") + "The set loaded before stays in use.";
}

namespace {

struct Delimiter {
    char mark;
    const char* one;
    const char* many;
};
constexpr Delimiter kDelimiters[] = {{',', "comma", "commas"}, {';', "semicolon", "semicolons"}, {'\t', "tab", "tabs"}, {'|', "pipe", "pipes"}};

std::vector<std::string> Split(const std::string& line, char at) {
    std::vector<std::string> cells(1);
    for (const char c : line) {
        if (c == at) cells.emplace_back();
        else cells.back() += c;
    }
    return cells;
}

// A cell no one would call a column: some words that end as a sentence does,
// or many of them, or a quotation.
bool IsSentence(const std::string& cell) {
    std::istringstream words(cell);
    int count = 0;
    std::string word, last;
    while (words >> word) {
        ++count;
        last = word;
    }
    const bool ends = !last.empty() && std::string_view(".!?").find(last.back()) != std::string_view::npos;
    return count >= 5 || (count >= 2 && (ends || cell.find('"') != std::string::npos));
}

}  // namespace

std::optional<FormatHint> HintOfFormat(const std::string& first_line, const TableFormat& chosen) {
    FormatHint hint;
    hint.format = chosen;
    // Lines of an id and a text, without names for them: the text has commas
    // and quotes of its own, so neither of them says anything.
    if (const auto cells = Split(first_line, '|'); cells.size() > 1 && !cells.front().empty() &&
                                                   cells.front().find_first_of(" \t,;\"") == std::string::npos &&
                                                   std::any_of(cells.begin() + 1, cells.end(), IsSentence)) {
        hint.format = {'|', false, '\0'};
        hint.words = "Each line looks like a name and a text with a pipe between them, the first line too, and the quotes belong to the text.";
    } else {
        const auto count = [&](char mark) { return std::count(first_line.begin(), first_line.end(), mark); };
        if (count(chosen.delimiter) == 0) {
            const Delimiter* best = std::max_element(std::begin(kDelimiters), std::end(kDelimiters),
                                                     [&](const Delimiter& a, const Delimiter& b) { return count(a.mark) < count(b.mark); });
            if (const auto marks = count(best->mark); marks > 0) {
                hint.format.delimiter = best->mark;
                const auto now = std::find_if(std::begin(kDelimiters), std::end(kDelimiters), [&](const Delimiter& d) { return d.mark == chosen.delimiter; });
                hint.words = std::string("The first line has no ") + (now == std::end(kDelimiters) ? "such delimiter" : now->one) + " but " + std::to_string(marks) +
                             " " + (marks == 1 ? best->one : best->many) + ", so the whole line is read as one column.";
            }
        }
        if (chosen.has_header) {
            for (std::string cell : Split(first_line, hint.format.delimiter)) {
                if (cell.size() > 1 && cell.front() == '"' && cell.back() == '"') cell = cell.substr(1, cell.size() - 2);
                if (!audio_formats::IsAudioPath(cell) && !image_formats::IsImagePath(cell)) continue;
                hint.format.has_header = false;
                hint.words += (hint.words.empty() ? "" : " ") + std::string("The first line names a file ('") + cell + "'), so it is a row and not the names of the columns.";
                break;
            }
        }
    }
    if (hint.words.empty() || hint.format == chosen) return std::nullopt;
    return hint;
}

}  // namespace cyxwiz::data_input_view
