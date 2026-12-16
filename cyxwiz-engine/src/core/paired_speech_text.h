#pragma once

// The text side of a paired speech source (TOFIX251 251.11): recordings with
// their transcripts, one row of a CSV / TSV / pipe file each. What the Engine
// does to a transcript is only this: trim its ends and, when asked, lower its
// case code point by code point (no locale, no Unicode normalisation, no
// number spelling), so what the user wrote is what is counted. One token per
// Unicode code point.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

// The cell trimmed (spaces, tabs, line ends) and, with `lowercase`, lowered
// one code point to one code point (TextProcessing::ToLowercase), so the
// character count never changes with the case.
std::string NormalizeSpeechText(std::string_view cell, bool lowercase);

// The Unicode code points of UTF-8 text: its character tokens.
size_t SpeechCharacterCount(std::string_view text);

// A durations cell: whole numbers of 0 or more (Mel frames) separated by
// spaces; nullopt when a part is not one (a sign, a fraction, a letter).
// Empty cell: an empty list.
std::optional<std::vector<int32_t>> ParseSpeechDurations(std::string_view cell);

// Durations as a cell holds them, one space between: what ParseSpeechDurations reads.
std::string SpeechDurationsText(const std::vector<int32_t>& durations);

}  // namespace cyxwiz
