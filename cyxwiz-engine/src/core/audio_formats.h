#pragma once

// The audio file types the Engine knows, and which of them it reads: the ones
// its libsndfile build decodes (WAV and AIFF itself; FLAC, Ogg Vorbis, Ogg Opus
// and MP3 through the libraries the build links). One table for every folder
// scan, labels CSV, audit, preview and help text, so a type is read everywhere
// or nowhere. tests/test_audio_ingress writes and decodes one file of each type
// marked as read. m4a, aac and wma files are audio the Engine cannot decode.

#include <algorithm>
#include <array>
#include <cctype>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz::audio_formats {

struct Format {
    std::string_view extension;  // lower case, with the dot
    std::string_view name;       // as a person calls it
    bool read = false;
};

inline constexpr std::array<Format, 11> kFormats = {{
    {".wav", "WAV", true},
    {".flac", "FLAC", true},
    {".ogg", "OGG", true},
    {".oga", "OGG", true},
    {".opus", "Opus", true},
    {".aiff", "AIFF", true},
    {".aif", "AIFF", true},
    {".mp3", "MP3", true},
    {".m4a", "M4A", false},
    {".aac", "AAC", false},
    {".wma", "WMA", false},
}};

// The table's row for `ext` (with or without its dot, in any case: ".WAV",
// "mp3"); nullptr for a type that is not audio.
inline const Format* Find(std::string_view ext) {
    std::string lower = ext.empty() || ext.front() == '.' ? std::string(ext) : "." + std::string(ext);
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    const auto it = std::find_if(kFormats.begin(), kFormats.end(), [&](const Format& f) { return f.extension == lower; });
    return it == kFormats.end() ? nullptr : &*it;
}

// An audio type, read or not.
inline bool IsAudioExtension(std::string_view ext) { return Find(ext) != nullptr; }

// An audio type the Engine decodes.
inline bool IsReadExtension(std::string_view ext) {
    const Format* format = Find(ext);
    return format && format->read;
}

// A file path whose extension is an audio type, read or not.
inline bool IsAudioPath(std::string_view path) {
    const size_t dot = path.find_last_of('.');
    const size_t slash = path.find_last_of("/\\");
    if (dot == std::string_view::npos || (slash != std::string_view::npos && dot < slash)) return false;
    return IsAudioExtension(path.substr(dot));
}

// "wav,flac,ogg,...": the extensions that are read, for a file dialog.
inline std::string ReadExtensions() {
    std::string text;
    for (const Format& f : kFormats)
        if (f.read) text += (text.empty() ? "" : ",") + std::string(f.extension.substr(1));
    return text;
}

// "WAV, FLAC, OGG, Opus, AIFF and MP3": the types that are read.
inline std::string ReadFormatsText() {
    std::vector<std::string_view> names;
    for (const Format& f : kFormats)
        if (f.read && std::find(names.begin(), names.end(), f.name) == names.end()) names.push_back(f.name);
    std::string text;
    for (size_t i = 0; i < names.size(); ++i) {
        if (i) text += i + 1 == names.size() ? " and " : ", ";
        text += names[i];
    }
    return text;
}

}  // namespace cyxwiz::audio_formats
