#include "pair_scores.h"

#include <algorithm>
#include <exception>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace cyxwiz {

namespace {

constexpr int kPairScoresSchema = 1;

// The share of the pairs counted in `steps` that lie below `value`, the pairs
// of a step spread evenly over it.
double ShareBelow(const std::vector<uint64_t>& steps, double from, double to, double value) {
    double all = 0.0, below = 0.0;
    const double width = (to - from) / static_cast<double>(steps.size());
    for (size_t i = 0; i < steps.size(); ++i) {
        const double pairs = static_cast<double>(steps[i]);
        all += pairs;
        below += pairs * std::clamp((value - (from + static_cast<double>(i) * width)) / width, 0.0, 1.0);
    }
    return all > 0.0 ? below / all : 0.0;
}

}  // namespace

PairMistakes PairMistakesAt(const PairScores& scores, double threshold) {
    if (threshold == scores.threshold || scores.same.empty() || scores.other.empty() || !(scores.to > scores.from))
        return {scores.equal_error_rate, scores.equal_error_rate};
    const double same = ShareBelow(scores.same, scores.from, scores.to, threshold);
    const double other = ShareBelow(scores.other, scores.from, scores.to, threshold);
    return scores.cosine ? PairMistakes{same, 1.0 - other} : PairMistakes{1.0 - same, other};
}

std::string PairScoresToJson(const PairScores& scores) {
    const nlohmann::json j{{"schema", kPairScoresSchema},
                           {"compare_by", scores.cosine ? "cosine" : "distance"},
                           {"classes_are", scores.people ? "people" : "classes"},
                           {"rows", scores.rows},
                           {"classes", scores.classes},
                           {"same_pairs", scores.same_pairs},
                           {"other_pairs", scores.other_pairs},
                           {"equal_error_rate", scores.equal_error_rate},
                           {"threshold", scores.threshold},
                           {"min_detection_cost", scores.min_detection_cost},
                           {"scores",
                            {{"from", scores.from}, {"to", scores.to}, {"same", scores.same}, {"other", scores.other}}}};
    return j.dump(2);
}

std::optional<PairScores> PairScoresFromJson(const std::string& text, std::string& error) {
    try {
        const auto j = nlohmann::json::parse(text);
        if (j.at("schema").get<int>() != kPairScoresSchema)
            throw std::runtime_error("schema " + std::to_string(j.at("schema").get<int>()) + " is not known here");
        const std::string compare = j.at("compare_by").get<std::string>();
        if (compare != "cosine" && compare != "distance") throw std::runtime_error("compare_by is '" + compare + "'");
        PairScores scores;
        scores.cosine = compare == "cosine";
        scores.people = j.at("classes_are").get<std::string>() == "people";
        scores.rows = j.at("rows").get<size_t>();
        scores.classes = j.at("classes").get<size_t>();
        scores.same_pairs = j.at("same_pairs").get<uint64_t>();
        scores.other_pairs = j.at("other_pairs").get<uint64_t>();
        scores.equal_error_rate = j.at("equal_error_rate").get<double>();
        scores.threshold = j.at("threshold").get<double>();
        scores.min_detection_cost = j.at("min_detection_cost").get<double>();
        const auto& steps = j.at("scores");
        scores.from = steps.at("from").get<double>();
        scores.to = steps.at("to").get<double>();
        scores.same = steps.at("same").get<std::vector<uint64_t>>();
        scores.other = steps.at("other").get<std::vector<uint64_t>>();
        if (scores.same.size() != scores.other.size()) throw std::runtime_error("its two counts differ in length");
        return scores;
    } catch (const std::exception& e) {
        error = std::string("the pair scores cannot be read: ") + e.what();
        return std::nullopt;
    }
}

}  // namespace cyxwiz
