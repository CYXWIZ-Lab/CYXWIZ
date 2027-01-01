// The choice of the next token from a model's scores, on a vocabulary of a
// published model's size: the tokens, every reported chance and the candidates
// kept are, bit for bit, those of the plain rule written out below, for every
// setting. So the choice can be made faster, and never different.
// Run by test_language_model_generation.

#include "core/language_model_generation.h"
#include "core/text_runtime/text_runtime.h"

#include <cyxwiz/portable_random.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Config = cyxwiz::LanguageModelGenerationConfig;
using Candidate = cyxwiz::NextTokenCandidate;
using Tokens = std::vector<int64_t>;

constexpr size_t kVocabulary = 49152;
constexpr float kNever = -std::numeric_limits<float>::infinity();

void Check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: the next token: " << what << "\n";
        std::exit(1);
    }
}

uint64_t Mixed(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// How the scores of a vocabulary lie
enum class Shape { Flat, Wide, Steps, NearTies };
constexpr Shape kShapes[] = {Shape::Flat, Shape::Wide, Shape::Steps, Shape::NearTies};
const char* const kShapeNames[] = {"flat", "wide", "in steps", "near ties"};

void FillScores(Shape shape, uint64_t seed, std::vector<float>& scores, size_t count) {
    scores.resize(count);
    for (size_t i = 0; i < count; ++i) {
        const uint64_t bits = Mixed(seed + i);
        const double u = static_cast<double>(bits >> 11) / 9007199254740992.0;  // 2^53
        switch (shape) {
            case Shape::Flat: scores[i] = static_cast<float>(8.0 * u - 4.0); break;
            // Most chances are too small for 32 bits, and a few tokens hold the rest
            case Shape::Wide: scores[i] = static_cast<float>(-300.0 * u + 12.0 * u * u * u * u); break;
            // Thousands of equal scores: the lower token first
            case Shape::Steps: scores[i] = static_cast<float>(static_cast<int>(bits % 41)) * 0.5f - 6.0f; break;
            // The chances of the best ones differ in their last bit: dividing by the sum can make them equal
            case Shape::NearTies:
                scores[i] = bits % 499 == 0 ? static_cast<float>(bits / 499 % 7) * -6e-8f : static_cast<float>(6.0 * u - 11.0);
                break;
        }
    }
}

// Gives scores by rule: they depend on the last two tokens and the position, as a model's do
class RuledScores final : public cyxwiz::TextRuntime {
public:
    RuledScores(Shape shape, uint64_t seed, size_t count = kVocabulary) : shape_(shape), seed_(seed), count_(count) {}
    bool Next(const int64_t* tokens, size_t count, size_t at, std::vector<float>& scores, const std::function<bool()>& = {}) override {
        held_.resize(at);
        held_.insert(held_.end(), tokens, tokens + count);
        const uint64_t before = held_.size() > 1 ? static_cast<uint64_t>(held_[held_.size() - 2]) : 0;
        FillScores(shape_, Mixed(seed_ ^ static_cast<uint64_t>(held_.back()) * 65537 ^ before * 257 ^ held_.size()), scores, count_);
        return true;
    }
    const Tokens& HeldTokens() const override { return held_; }
    void Clear() override { held_.clear(); }
    cyxwiz::TextRuntimeFacts Facts() const override { return {"scores by rule", true}; }

private:
    Shape shape_;
    uint64_t seed_;
    size_t count_;
    Tokens held_;
};

// ---------------------------------------------------------------------------------------------------------------
// The plain rule
// ---------------------------------------------------------------------------------------------------------------

std::vector<Candidate> PlainDistribution(const std::vector<float>& scores, const Config& config) {
    std::vector<Candidate> all;
    float best = kNever;
    for (size_t i = 0; i < scores.size(); ++i) {
        const float scaled = scores[i] / config.temperature;
        best = (std::max)(best, scaled);
        all.push_back({static_cast<int64_t>(i), scaled});
    }
    double sum = 0.0;
    for (Candidate& each : all) {
        const double value = std::exp(static_cast<double>(each.probability - best));
        each.probability = static_cast<float>(value);
        sum += value;
    }
    for (Candidate& each : all) each.probability = static_cast<float>(static_cast<double>(each.probability) / sum);
    // The most likely first; of equal ones, the lower token
    std::sort(all.begin(), all.end(),
              [](const Candidate& a, const Candidate& b) { return a.probability != b.probability ? a.probability > b.probability : a.token_id < b.token_id; });
    if (config.top_k > 0 && all.size() > config.top_k) all.resize(config.top_k);
    if (config.min_p > 0.0f) {
        const float floor = all.front().probability * config.min_p;
        size_t keep = 1;
        while (keep < all.size() && all[keep].probability >= floor) ++keep;
        all.resize(keep);
    }
    if (config.top_p < 1.0f) {
        float reached = 0.0f;
        size_t keep = 0;
        while (keep < all.size()) {
            reached += all[keep++].probability;
            if (reached >= config.top_p) break;
        }
        all.resize(keep);
    }
    // In this order, and in 32 bits: a chance is divided by what this sum is, rounding included
    float kept = 0.0f;
    for (const Candidate& each : all) kept += each.probability;
    for (Candidate& each : all) each.probability /= kept;
    return all;
}

size_t g_not_the_first = 0;  // greedy choices of a token that the division made as likely as the first

struct Chosen {
    int64_t token_id = 0;
    float probability = 0.0f;
    std::vector<Candidate> candidates;
};

Chosen PlainChoice(const std::vector<float>& scores, const Config& config, std::mt19937& rng) {
    Chosen choice;
    choice.candidates = PlainDistribution(scores, config);
    size_t chosen = 0;
    if (config.sampling_mode == cyxwiz::LanguageModelSamplingMode::Greedy) {
        // Of all of them the most likely; of those that are equal after the division, the lowest token
        const auto best = std::max_element(choice.candidates.begin(), choice.candidates.end(), [](const Candidate& a, const Candidate& b) {
            return a.probability == b.probability ? a.token_id > b.token_id : a.probability < b.probability;
        });
        chosen = static_cast<size_t>(best - choice.candidates.begin());
        g_not_the_first += chosen != 0;
    } else {
        std::vector<double> weights;
        for (const Candidate& each : choice.candidates) weights.push_back(each.probability);
        chosen = cyxwiz::portable::Discrete(rng, weights);
        if (chosen >= choice.candidates.size()) chosen = 0;
    }
    choice.token_id = choice.candidates[chosen].token_id;
    choice.probability = choice.candidates[chosen].probability;
    return choice;
}

void PlainPenalties(std::vector<float>& scores, const Tokens& text, size_t prompt, const Config& config) {
    if (config.repetition_penalty > 1.0f)
        for (const int64_t id : std::set<int64_t>(text.begin(), text.end())) {
            float& score = scores[static_cast<size_t>(id)];
            score = score > 0.0f ? score / config.repetition_penalty : score * config.repetition_penalty;
        }
    if (config.frequency_penalty > 0.0f || config.presence_penalty > 0.0f)
        for (const int64_t id : std::set<int64_t>(text.begin() + static_cast<std::ptrdiff_t>(prompt), text.end())) {
            const auto times = static_cast<size_t>(std::count(text.begin() + static_cast<std::ptrdiff_t>(prompt), text.end(), id));
            scores[static_cast<size_t>(id)] -= config.frequency_penalty * times + config.presence_penalty;
        }
    if (const size_t n = config.no_repeat_ngram_size; n > 0)
        for (size_t start = 0; start + n <= text.size(); ++start)
            if (std::equal(text.begin() + static_cast<std::ptrdiff_t>(start), text.begin() + static_cast<std::ptrdiff_t>(start + n - 1), text.end() - static_cast<std::ptrdiff_t>(n - 1)))
                scores[static_cast<size_t>(text[start + n - 1])] = kNever;
    for (const int64_t id : config.blocked_token_ids)
        if (id >= 0 && static_cast<size_t>(id) < scores.size()) scores[static_cast<size_t>(id)] = kNever;
}

std::vector<cyxwiz::LanguageModelGenerationStep> PlainSteps(cyxwiz::TextRuntime& runtime, const Tokens& prompt, const Config& config, uint32_t seed) {
    std::vector<cyxwiz::LanguageModelGenerationStep> steps;
    std::mt19937 rng(seed);
    Tokens text = prompt;
    for (size_t i = 0; i < config.max_new_tokens; ++i) {
        std::vector<float> scores;
        runtime.Next(text.data(), text.size(), 0, scores);
        if (config.token_count > 0 && scores.size() > config.token_count) scores.resize(config.token_count);
        PlainPenalties(scores, text, prompt.size(), config);
        auto choice = PlainChoice(scores, config, rng);
        steps.push_back({i, text.size(), choice.token_id, choice.probability, std::move(choice.candidates)});
        text.push_back(choice.token_id);
    }
    return steps;
}

// ---------------------------------------------------------------------------------------------------------------

bool Same(float a, float b) { return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b); }

bool Same(const std::vector<Candidate>& a, const std::vector<Candidate>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [](const Candidate& x, const Candidate& y) { return x.token_id == y.token_id && Same(x.probability, y.probability); });
}

void CheckSteps(const std::string& what, const std::vector<cyxwiz::LanguageModelGenerationStep>& steps, const std::vector<cyxwiz::LanguageModelGenerationStep>& plain) {
    Check(steps.size() == plain.size(), what + ": " + std::to_string(steps.size()) + " tokens");
    for (size_t i = 0; i < steps.size(); ++i) {
        const auto &a = steps[i], &b = plain[i];
        const std::string where = what + ", token " + std::to_string(i) + ": ";
        Check(a.token_id == b.token_id, where + std::to_string(a.token_id) + " was chosen, and the rule chooses " + std::to_string(b.token_id));
        Check(Same(a.probability, b.probability), where + "another chance, " + std::to_string(a.probability) + " for " + std::to_string(b.probability));
        Check(a.step_index == b.step_index && a.input_length == b.input_length, where + "another place");
        Check(a.candidates.size() == b.candidates.size(), where + std::to_string(a.candidates.size()) + " candidates for " + std::to_string(b.candidates.size()));
        Check(Same(a.candidates, b.candidates), where + "other candidates");
    }
}

struct Setting {
    std::string name;
    std::function<void(Config&)> set;
};

std::vector<Setting> Settings() {
    const auto sampled = [](Config& c, float temperature) {
        c.sampling_mode = cyxwiz::LanguageModelSamplingMode::Multinomial;
        c.temperature = temperature;
    };
    return {
        {"greedy", [](Config&) {}},
        {"greedy, temperature 0.7", [](Config& c) { c.temperature = 0.7f; }},
        {"greedy, temperature 3", [](Config& c) { c.temperature = 3.0f; }},
        {"greedy, top-k 30", [](Config& c) { c.top_k = 30; }},
        {"greedy, top-p 0.9", [](Config& c) { c.top_p = 0.9f; }},
        {"greedy, min-p 0.05", [](Config& c) { c.min_p = 0.05f; }},
        {"sampled", [=](Config& c) { sampled(c, 1.0f); }},
        {"sampled, temperature 0.7", [=](Config& c) { sampled(c, 0.7f); }},
        {"sampled, temperature 5", [=](Config& c) { sampled(c, 5.0f); }},
        {"top-k 1", [=](Config& c) { sampled(c, 1.0f), c.top_k = 1; }},
        {"top-k 50", [=](Config& c) { sampled(c, 2.0f), c.top_k = 50; }},
        {"top-k of all", [=](Config& c) { sampled(c, 2.0f), c.top_k = 2 * kVocabulary; }},
        {"top-p 0.5", [=](Config& c) { sampled(c, 1.0f), c.top_p = 0.5f; }},
        {"top-p 0.99", [=](Config& c) { sampled(c, 1.0f), c.top_p = 0.99f; }},
        {"top-p 0.999999", [=](Config& c) { sampled(c, 1.0f), c.top_p = 0.999999f; }},
        {"min-p 0.02", [=](Config& c) { sampled(c, 1.0f), c.min_p = 0.02f; }},
        {"min-p 0.99", [=](Config& c) { sampled(c, 1.0f), c.min_p = 0.99f; }},
        {"top-k 100, top-p 0.8, min-p 0.01", [=](Config& c) { sampled(c, 1.5f), c.top_k = 100, c.top_p = 0.8f, c.min_p = 0.01f; }},
        {"repetition penalty", [](Config& c) { c.repetition_penalty = 1.3f; }},
        {"frequency and presence penalties", [=](Config& c) { sampled(c, 1.0f), c.frequency_penalty = 0.5f, c.presence_penalty = 0.4f; }},
        {"no 1 token twice", [](Config& c) { c.no_repeat_ngram_size = 1; }},
        {"no 2 tokens twice", [=](Config& c) { sampled(c, 0.3f), c.no_repeat_ngram_size = 2; }},
        {"blocked tokens", [](Config& c) { c.blocked_token_ids = {0, 17, 40000, 99999999, -4}; }},
        {"fewer tokens than scores", [](Config& c) { c.token_count = 49000; }},
        {"every setting at once", [=](Config& c) {
             sampled(c, 1.7f);
             c.top_k = 200, c.top_p = 0.95f, c.min_p = 0.001f, c.repetition_penalty = 1.1f, c.frequency_penalty = 0.2f;
             c.presence_penalty = 0.1f, c.no_repeat_ngram_size = 3, c.blocked_token_ids = {1, 2, 3}, c.token_count = 48000;
         }},
    };
}

const Tokens kPrompt = {5, 900, 41000, 900, 7, 5, 900};

void CheckAll() {
    size_t replies = 0;
    for (size_t shape = 0; shape < std::size(kShapes); ++shape)
        for (const Setting& setting : Settings()) {
            Config config;
            config.max_new_tokens = 3;
            setting.set(config);
            const auto seed = static_cast<uint32_t>(11 + shape);
            RuledScores same(kShapes[shape], 3 + shape);
            auto plain = PlainSteps(same, kPrompt, config, seed);
            for (const size_t kept : {2 * kVocabulary, size_t{0}, size_t{60}, size_t{5}, size_t{1}}) {  // falling, with 0 for all
                config.candidates_kept = kept;
                for (auto& step : plain)
                    if (kept > 0 && step.candidates.size() > kept) step.candidates.resize(kept);
                const std::string what = std::string("scores ") + kShapeNames[shape] + ", " + setting.name + ", " + std::to_string(kept) + " candidates kept";
                RuledScores runtime(kShapes[shape], 3 + shape);
                std::vector<cyxwiz::LanguageModelGenerationStep> told;
                config.on_step = [&](const cyxwiz::LanguageModelGenerationStep& step) { told.push_back(step); };
                const auto reply = cyxwiz::GenerateTokenIdsWithReport(runtime, kPrompt, config, seed);
                CheckSteps(what, reply.steps, plain);
                CheckSteps(what + ", as told while it writes", told, plain);
                ++replies;
            }
        }

    // One object from rows of other lengths, one after another: nothing of a row is left for the next
    for (size_t shape = 0; shape < std::size(kShapes); ++shape)
        for (const Setting& setting : Settings()) {
            Config config;
            setting.set(config);
            cyxwiz::NextTokenChoice choice(config);
            std::mt19937 rng(9), plain_rng(9);
            for (const size_t count : {5000, 300, 7000}) {
                std::vector<float> row;
                FillScores(kShapes[shape], count, row, count);
                const std::string what = std::string("the choice from ") + std::to_string(count) + " scores " + kShapeNames[shape] + ", " + setting.name;
                const Candidate chosen = choice.Choose(row, rng);
                Chosen plain = PlainChoice(row, config, plain_rng);
                Check(chosen.token_id == plain.token_id && Same(chosen.probability, plain.probability) && rng == plain_rng, what);
                Check(Same(choice.Candidates(), plain.candidates) && Same(choice.Candidates(2 * count), plain.candidates), what + ", what it was chosen from");
                plain.candidates.resize((std::min)(plain.candidates.size(), size_t{3}));
                Check(Same(choice.Candidates(3), plain.candidates), what + ", the first three");
            }
        }

    Check(g_not_the_first > 0, "no two tokens were made equally likely by the division");

    // A runtime that gives no score at all
    bool empty_refused = false;
    try {
        RuledScores none(Shape::Flat, 1, 0);
        (void)cyxwiz::GenerateTokenIdsWithReport(none, kPrompt, {});
    } catch (const std::invalid_argument&) {
        empty_refused = true;
    } catch (const std::exception& thrown) {
        Check(false, std::string("no score at all: ") + thrown.what());
    }
    Check(empty_refused, "no score at all is refused as an argument");

    // Scores no chance can be made of
    for (const float wrong : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), kNever}) {
        std::vector<float> scores(100, wrong == kNever ? kNever : 1.0f);
        scores[7] = wrong;
        cyxwiz::NextTokenChoice choice(Config{});
        std::mt19937 rng(1);
        Check(choice.Choose({1.0f, 2.0f}, rng).token_id == 1 && choice.Candidates().size() == 2, "a choice before");
        bool refused = false;
        try {
            (void)choice.Choose(scores, rng);
        } catch (const std::runtime_error&) {
            refused = true;
        }
        Check(refused && choice.Candidates().empty(), "scores that are not numbers are refused, and nothing is left of the choice before");
        Check(choice.Choose({3.0f, 2.0f}, rng).token_id == 0 && choice.Candidates().size() == 2, "the next choice is right");
    }

    // No score, and settings that cannot be used
    const auto refused_as_argument = [](const std::function<void()>& call) {
        try {
            call();
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    cyxwiz::NextTokenChoice choice(Config{});
    std::mt19937 rng(1);
    (void)choice.Choose({1.0f, 2.0f}, rng);
    Check(refused_as_argument([&] { (void)choice.Choose({}, rng); }) && choice.Candidates().empty(), "a choice from no score is refused as an argument");
    Config wrong;
    wrong.temperature = 0.0f;
    Check(refused_as_argument([&] { cyxwiz::NextTokenChoice never(wrong); }), "settings that cannot be used are refused");

    // Beams: the tokens as they were when this was written. Not where scores are equal: their order is the library's.
    const std::vector<Tokens> wanted = {{10883, 24791, 4819, 34292, 44589}, {11722, 12390, 9201, 9804, 22674}};
    for (size_t shape = 0; shape < wanted.size(); ++shape) {
        Config config;
        config.max_new_tokens = 5;
        config.num_beams = 3;
        config.repetition_penalty = 1.2f;
        config.include_prompt = false;
        RuledScores runtime(kShapes[shape], 3 + shape);
        const auto reply = cyxwiz::GenerateTokenIdsWithReport(runtime, kPrompt, config);
        std::string got;
        for (const int64_t id : reply.token_ids) got += std::to_string(id) + " ";
        Check(reply.token_ids == wanted[shape], std::string("3 beams, scores ") + kShapeNames[shape] + ": " + got);
    }
    std::cout << "The next token: " << replies << " replies of " << kVocabulary << " scores a token are those of the plain rule, bit for bit\n";
}

}  // namespace

void TestNextToken() {
    try {
        CheckAll();
    } catch (const std::exception& thrown) {
        Check(false, thrown.what());
    }
}
