#pragma once

// Words for a user, given back through the C interface's buffers.

#include <cstdint>
#include <string>
#include <string_view>

namespace cyxwiz::text_runtime {

// Writes `text` into `words` (at most `words_bytes` bytes with the ending
// zero), cut before the first character that does not fit whole. Uses nothing
// of the standard library: it also runs on a processor this file is not for.
void WriteWords(const char* text, uint64_t text_bytes, char* words, uint64_t words_bytes);

// True for well-formed UTF-8.
bool IsUtf8(std::string_view text);

// "1.50 GB (1610612736 bytes)".
std::string BytesText(uint64_t bytes);

}  // namespace cyxwiz::text_runtime
