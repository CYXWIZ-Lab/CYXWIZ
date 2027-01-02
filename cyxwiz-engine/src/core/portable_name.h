#pragma once

// File and folder names that work on every system the Engine runs on. Windows
// is the strict one: it keeps some letters and some whole names for itself.

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <string>
#include <string_view>

namespace cyxwiz {

// Letters a name cannot hold, besides control characters
inline constexpr std::string_view kNeverInNames = "\\/:<>\"|?*";

inline bool IsControlCharacter(char c) {
    const auto byte = static_cast<unsigned char>(c);
    return byte < 32 || byte == 127;
}

// A-Z as a-z and every other byte as it is, whatever the locale says: for the
// parts of a web address, and to compare names
inline std::string AsciiLower(std::string_view text) {
    std::string lower(text);
    for (char& c : lower)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return lower;
}

// "c.png" of "a/b/c.png"; it points into `path`
inline std::string_view LastPathPart(std::string_view path) { return path.substr(path.rfind('/') + 1); }

// The start of `text` in at most `most` bytes, not cut in the middle of a UTF-8
// letter; it points into `text`
inline std::string_view CutAtLetter(std::string_view text, size_t most) {
    auto length = (std::min)(text.size(), most);
    while (length > 0 && length < text.size() && (static_cast<unsigned char>(text[length]) & 0xC0) == 0x80) --length;
    return text.substr(0, length);
}

// A name, or with another `most` a sentence, that somebody else gave, as a
// message shows it: on one line, with "?" for each control character and "..."
// where a long one is cut
inline constexpr size_t kMaxShownNameBytes = 100;
inline std::string NameForMessage(std::string_view name, size_t most = kMaxShownNameBytes) {
    std::string shown(CutAtLetter(name, most));
    const bool cut = shown.size() < name.size();
    std::replace_if(shown.begin(), shown.end(), IsControlCharacter, '?');
    if (cut) shown += "...";
    return shown;
}

// Windows opens a device for these, whatever the ending and also with spaces
// before it: aux, nul.txt, "con .csv", COM1, and COM or LPT with a small raised
// 1, 2 or 3.
inline bool IsDeviceName(std::string_view name) {
    std::string stem = AsciiLower(name.substr(0, name.find('.')));
    while (!stem.empty() && stem.back() == ' ') stem.pop_back();
    for (const std::string_view device : {"con", "prn", "aux", "nul", "conin$", "conout$"})
        if (stem == device) return true;
    if (!stem.starts_with("com") && !stem.starts_with("lpt")) return false;
    const auto number = std::string_view(stem).substr(3);
    if (number.size() == 1) return number[0] >= '1' && number[0] <= '9';
    return number == "\xc2\xb9" || number == "\xc2\xb2" || number == "\xc2\xb3";
}

// `name`, one part of a path, with every letter it cannot hold replaced by
// "_". The result is never empty, "." or "..".
inline std::string PortableName(std::string_view name) {
    std::string portable;
    portable.reserve(name.size() + 1);
    for (const char c : name)
        portable += IsControlCharacter(c) || kNeverInNames.find(c) != std::string_view::npos ? '_' : c;
    // Windows drops these at the end of a name
    if (portable.empty() || portable.back() == '.' || portable.back() == ' ') portable += '_';
    if (IsDeviceName(portable)) portable.insert(0, 1, '_');
    return portable;
}

// In bytes. A disk takes about 255 for one name, and the folder a path goes
// into needs room as well.
inline constexpr size_t kMaxSafePartBytes = 200;
inline constexpr size_t kMaxSafePathBytes = 400;

enum class PathProblem { None, Unsafe, TooLong };
struct SafePath {
    std::string path;  // with "/" between its parts; "" when there is a problem
    PathProblem problem = PathProblem::None;
};

// Where to save a file that somebody else named, below a folder of ours.
// Refused as unsafe is what could lead elsewhere or is no name at all: "..",
// ".", a path from the root, a drive, a backslash, an empty part, a control
// character. Every other part is made a PortableName, so two paths can become
// the same: compare the results.
inline SafePath MakeSafePath(std::string_view path) {
    const bool drive = path.size() >= 2 && path[1] == ':' &&
                       ((path[0] >= 'a' && path[0] <= 'z') || (path[0] >= 'A' && path[0] <= 'Z'));
    if (drive || path.find('\\') != std::string_view::npos || std::any_of(path.begin(), path.end(), IsControlCharacter))
        return {{}, PathProblem::Unsafe};
    SafePath safe;
    bool too_long = false;
    for (size_t start = 0; start <= path.size();) {
        const auto end = (std::min)(path.find('/', start), path.size());
        const auto part = path.substr(start, end - start);
        if (part.empty() || part == "." || part == "..") return {{}, PathProblem::Unsafe};
        const auto name = PortableName(part);
        too_long = too_long || name.size() > kMaxSafePartBytes;
        if (start > 0) safe.path += '/';
        safe.path += name;
        start = end + 1;
    }
    if (too_long || safe.path.size() > kMaxSafePathBytes) return {{}, PathProblem::TooLong};
    return safe;
}

}  // namespace cyxwiz
