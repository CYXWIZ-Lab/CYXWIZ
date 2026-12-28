// log_level.h - the words logging.level takes
#pragma once

#include <spdlog/common.h>

#include <algorithm>
#include <cctype>
#include <optional>
#include <string>

namespace cyxwiz::servernode::core {

// trace, debug, info, warn, error or off, in any case; empty for another word.
inline std::optional<spdlog::level::level_enum> ParseLogLevel(std::string word) {
    std::transform(word.begin(), word.end(), word.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    // from_str answers "off" for a word it does not know
    const auto level = spdlog::level::from_str(word);
    if (level == spdlog::level::off && word != "off") return std::nullopt;
    return level;
}

inline bool IsLogLevel(const std::string& word) { return ParseLogLevel(word).has_value(); }

}  // namespace cyxwiz::servernode::core
