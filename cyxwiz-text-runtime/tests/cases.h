#pragma once

// Small models to run: read from the fixed cases (fixtures/README.md), with
// the rule their weights are filled by.

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

struct Fill {
    double offset = 0.0;
    double amplitude = 1.0;
};

struct Case {
    std::string name;
    uint64_t seed = 0;
    std::map<std::string, Fill> fills;
    std::vector<int64_t> tokens;
    std::map<uint64_t, std::vector<double>> scores;  // by position: the scores after the tokens up to it
    std::string plan;
};

// Reads one *.case file. Throws std::runtime_error with the line that is wrong.
Case ReadCase(const std::string& path);

// Every *.case file of a folder, in the order of their names.
std::vector<std::string> CaseFiles(const std::string& folder);

// `count` numbers of the weight `name`.
std::vector<float> FillWeight(std::string_view name, uint64_t seed, const Fill& fill, uint64_t count);
