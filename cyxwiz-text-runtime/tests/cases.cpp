#include "cases.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace {

[[noreturn]] void Wrong(const std::string& path, size_t line, const std::string& what) {
    throw std::runtime_error(path + ", line " + std::to_string(line) + ": " + what);
}

}  // namespace

Case ReadCase(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error(path + " cannot be opened");
    Case read;
    std::string line;
    size_t number = 0;
    while (std::getline(file, line)) {
        ++number;
        if (number == 1) {
            if (line != "text runtime case 1") Wrong(path, number, "it is not a case of version 1");
            continue;
        }
        if (line == "plan") {
            std::ostringstream rest;
            rest << file.rdbuf();
            read.plan = rest.str();
            break;
        }
        std::istringstream words(line);
        words.imbue(std::locale::classic());
        std::string what;
        words >> what;
        if (what == "name") {
            words >> read.name;
        } else if (what == "seed") {
            words >> read.seed;
        } else if (what == "fill") {
            std::string name;
            Fill fill;
            words >> name >> fill.offset >> fill.amplitude;
            read.fills[name] = fill;
        } else if (what == "tokens") {
            uint64_t count = 0;
            std::string colon;
            words >> count >> colon;
            for (uint64_t i = 0; i < count && words; ++i) {
                int64_t token = 0;
                words >> token;
                read.tokens.push_back(token);
            }
            if (colon != ":") Wrong(path, number, "no colon after the count of tokens");
        } else if (what == "scores") {
            uint64_t position = 0;
            std::string colon;
            words >> position >> colon;
            if (colon != ":") Wrong(path, number, "no colon after the position");
            std::vector<double> scores;
            for (double score = 0.0; words >> score;) scores.push_back(score);
            if (scores.empty()) Wrong(path, number, "no score");
            read.scores[position] = scores;
            continue;  // read to its end, which leaves the stream failed
        } else {
            Wrong(path, number, "'" + what + "' is not known");
        }
        if (!words) Wrong(path, number, "it cannot be read");
    }
    if (read.plan.empty() || read.tokens.empty() || read.scores.empty() || read.fills.empty())
        throw std::runtime_error(path + " lacks its plan, tokens, scores or fills");
    return read;
}

std::vector<std::string> CaseFiles(const std::string& folder) {
    std::vector<std::string> files;
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator(folder, error))
        if (entry.path().extension() == ".case") files.push_back(entry.path().string());
    std::sort(files.begin(), files.end());
    return files;
}

std::vector<float> FillWeight(std::string_view name, uint64_t seed, const Fill& fill, uint64_t count) {
    uint64_t hash = 14695981039346656037ull;
    for (const char c : name) {
        hash ^= static_cast<unsigned char>(c);
        hash *= 1099511628211ull;
    }
    hash ^= seed;
    std::vector<float> numbers(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
        uint64_t x = hash + i;
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        x ^= x >> 31;
        const double u = static_cast<double>(x >> 11) / 9007199254740992.0;
        numbers[static_cast<size_t>(i)] = static_cast<float>(fill.offset + fill.amplitude * (2.0 * u - 1.0));
    }
    return numbers;
}
