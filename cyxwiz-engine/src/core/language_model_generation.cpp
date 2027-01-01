#include "language_model_generation.h"

#include "executable_model.h"
#include "text_runtime/layer_runtime.h"
#include "training_generation_preview_settings.h"
#include <cyxwiz/sequential.h>
#include "algorithms/arrayfire_backend_utils.h"
#include "cyxwiz/portable_random.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {

size_t RemainingGenerationBudget(size_t max_new_remaining,
                                 size_t current_sequence_length,
                                 size_t max_context_tokens) {
    if (max_context_tokens == 0) {
        return max_new_remaining;
    }
    if (current_sequence_length >= max_context_tokens) {
        return 0;
    }
    return std::min(max_new_remaining,
                    max_context_tokens - current_sequence_length);
}

} // namespace

namespace cyxwiz {

std::string LanguageModelGenerationStopReasonName(
    LanguageModelGenerationStopReason reason) {
    switch (reason) {
        case LanguageModelGenerationStopReason::MaxTokens:
            return "max_tokens";
        case LanguageModelGenerationStopReason::EosToken:
            return "eos";
        case LanguageModelGenerationStopReason::Error:
            return "error";
        case LanguageModelGenerationStopReason::UserCancelled:
            return "user_cancel";
        case LanguageModelGenerationStopReason::StopText:
            return "stop_text";
    }
    return "unknown";
}

void ApplyGenerationDecoding(const TrainingGenerationPreviewSettings& s,
                             LanguageModelGenerationConfig& config) {
    config.repetition_penalty = s.repetition_penalty;
    config.frequency_penalty = s.frequency_penalty;
    config.presence_penalty = s.presence_penalty;
    config.no_repeat_ngram_size = static_cast<size_t>(std::max(0, s.no_repeat_ngram));
    config.sampling_mode = LanguageModelSamplingMode::Greedy;
    config.num_beams = 1;
    if (s.decoding == GenerationPreviewDecoding::Sampling) {
        config.sampling_mode = LanguageModelSamplingMode::Multinomial;
        config.temperature = s.temperature;
        config.top_k = static_cast<size_t>(std::max(0, s.top_k));
        config.top_p = s.top_p;
        config.min_p = s.min_p;
    } else if (s.decoding == GenerationPreviewDecoding::Beam) {
        config.num_beams = static_cast<size_t>(std::max(2, s.num_beams));
        config.length_penalty = s.length_penalty;
    }
}

std::vector<std::string> ValidateLanguageModelGenerationConfig(
    const LanguageModelGenerationConfig& config) {
    std::vector<std::string> issues;
    if (config.max_new_tokens == 0) {
        issues.emplace_back("max_new_tokens must be greater than 0");
    }
    if (!std::isfinite(config.temperature) || config.temperature <= 0.0f) {
        issues.emplace_back("temperature must be finite and greater than 0");
    }
    if (!std::isfinite(config.top_p) ||
        config.top_p <= 0.0f ||
        config.top_p > 1.0f) {
        issues.emplace_back("top_p must be finite and in the range (0, 1]");
    }
    if (!std::isfinite(config.repetition_penalty) ||
        config.repetition_penalty < 1.0f) {
        issues.emplace_back("repetition_penalty must be finite and at least 1");
    }
    if (!std::isfinite(config.min_p) || config.min_p < 0.0f || config.min_p >= 1.0f) {
        issues.emplace_back("min_p must be in the range [0, 1)");
    }
    if (!std::isfinite(config.frequency_penalty) || config.frequency_penalty < 0.0f ||
        !std::isfinite(config.presence_penalty) || config.presence_penalty < 0.0f) {
        issues.emplace_back("frequency and presence penalties must be finite and at least 0");
    }
    if (config.num_beams == 0) {
        issues.emplace_back("num_beams must be at least 1");
    }
    if (!std::isfinite(config.length_penalty)) {
        issues.emplace_back("length_penalty must be finite");
    }
    if (config.eos_token_id >= 0 &&
        std::find(config.blocked_token_ids.begin(), config.blocked_token_ids.end(), config.eos_token_id) !=
            config.blocked_token_ids.end()) {
        issues.emplace_back("blocked_token_ids must not hold the end token");
    }
    return issues;
}

std::vector<int64_t> BlockedGenerationTokenIds(int64_t pad_token_id, int64_t eos_token_id) {
    if (pad_token_id < 0 || pad_token_id == eos_token_id) return {};
    return {pad_token_id};
}

void RequireValidLanguageModelGenerationConfig(
    const LanguageModelGenerationConfig& config) {
    const auto issues = ValidateLanguageModelGenerationConfig(config);
    if (!issues.empty()) {
        std::string message = "invalid language-model generation config:";
        for (const auto& issue : issues) {
            message += " " + issue + ";";
        }
        throw std::invalid_argument(message);
    }
}

NextTokenChoice::NextTokenChoice(const LanguageModelGenerationConfig& config)
    : temperature_(config.temperature), top_k_(config.top_k), top_p_(config.top_p), min_p_(config.min_p),
      greedy_(config.sampling_mode == LanguageModelSamplingMode::Greedy) {
    RequireValidLanguageModelGenerationConfig(config);
}

// The most likely first; of equal ones, the lower token: what a comparing sort
// gives, without its comparisons, which took most of a token's choice with a
// large vocabulary. The candidates come with their tokens rising and chances
// from 0 to 1. Of two such numbers the larger has the larger bits, and the bits
// of 1 are below 2^30: three rounds of ten bits, each of which leaves equals in
// their order.
void NextTokenChoice::SortByChance() {
    constexpr size_t kRounds = 3, kBits = 10, kDigits = size_t{1} << kBits;
    const auto digit = [](const TokenChance& candidate, size_t round) {  // 0 for the largest
        return kDigits - 1 - ((std::bit_cast<uint32_t>(candidate.probability) >> (round * kBits)) & (kDigits - 1));
    };
    std::array<std::array<size_t, kDigits>, kRounds> starts{};
    for (const auto& candidate : candidates_)
        for (size_t round = 0; round < kRounds; ++round) ++starts[round][digit(candidate, round)];
    spare_.resize(candidates_.size());
    for (size_t round = 0; round < kRounds; ++round) {
        size_t start = 0;
        for (size_t& each : starts[round]) start += std::exchange(each, start);
        for (const auto& candidate : candidates_) spare_[starts[round][digit(candidate, round)]++] = candidate;
        candidates_.swap(spare_);
    }
}

NextTokenCandidate NextTokenChoice::Choose(const std::vector<float>& scores, std::mt19937& rng) {
    candidates_.clear();
    if (scores.empty()) throw std::invalid_argument("The model gave no scores to choose the next token from.");
    if (scores.size() > std::numeric_limits<uint32_t>::max())
        throw std::invalid_argument("The next token can be chosen from at most 4294967295 scores.");
    const auto require_chances = [this](double sum) {
        if (sum > 0.0 && std::isfinite(sum)) return;
        candidates_.clear();
        throw std::runtime_error(
            "The next token cannot be chosen: a score of the model is not a finite number, or every token is blocked.");
    };
    candidates_.reserve(scores.size());
    float max_scaled = -std::numeric_limits<float>::infinity();
    for (size_t token = 0; token < scores.size(); ++token) {
        const float scaled = scores[token] / temperature_;
        max_scaled = std::max(max_scaled, scaled);
        candidates_.push_back({static_cast<uint32_t>(token), scaled});
    }

    double exp_sum = 0.0;
    for (auto& candidate : candidates_) {
        const double value = std::exp(static_cast<double>(candidate.probability - max_scaled));
        candidate.probability = static_cast<float>(value);
        exp_sum += value;
    }
    require_chances(exp_sum);
    for (auto& candidate : candidates_)
        candidate.probability = static_cast<float>(static_cast<double>(candidate.probability) / exp_sum);

    SortByChance();

    if (top_k_ > 0 && candidates_.size() > top_k_) candidates_.resize(top_k_);
    if (min_p_ > 0.0f) {
        const float floor = candidates_.front().probability * min_p_;
        size_t keep = 1;
        while (keep < candidates_.size() && candidates_[keep].probability >= floor) ++keep;
        candidates_.resize(keep);
    }
    if (top_p_ < 1.0f) {
        float cumulative = 0.0f;
        size_t keep = 0;
        while (keep < candidates_.size()) {
            cumulative += candidates_[keep++].probability;
            if (cumulative >= top_p_) break;
        }
        candidates_.resize(keep);
    }

    // In this order: a 32-bit sum depends on it, and every chance told is divided by the sum
    float filtered_sum = 0.0f;
    for (const auto& candidate : candidates_) filtered_sum += candidate.probability;
    require_chances(filtered_sum);
    for (auto& candidate : candidates_) candidate.probability /= filtered_sum;

    size_t chosen = 0;
    if (greedy_) {
        // The division by their sum can have made the first ones equal: the lowest token of them
        for (size_t i = 1; i < candidates_.size() && candidates_[i].probability == candidates_[0].probability; ++i)
            if (candidates_[i].token_id < candidates_[chosen].token_id) chosen = i;
    } else {
        weights_.clear();
        weights_.reserve(candidates_.size());
        for (const auto& candidate : candidates_) weights_.push_back(candidate.probability);
        chosen = cyxwiz::portable::Discrete(rng, weights_);
        if (chosen >= candidates_.size()) chosen = 0;  // no weight above 0: the first candidate
    }
    return {candidates_[chosen].token_id, candidates_[chosen].probability};
}

std::vector<NextTokenCandidate> NextTokenChoice::Candidates(size_t count) const {
    if (count == 0 || count > candidates_.size()) count = candidates_.size();
    std::vector<NextTokenCandidate> first;
    first.reserve(count);
    for (size_t i = 0; i < count; ++i) first.push_back({candidates_[i].token_id, candidates_[i].probability});
    return first;
}

namespace {

// Penalties on one row of next-token logits, given every token so far
// (`generated`) and how many of them are new (the rest is the prompt).
void ApplyLogitPenalties(std::vector<float>& logits, const std::vector<int64_t>& generated, size_t prompt_length,
                         const LanguageModelGenerationConfig& config) {
    const auto valid = [&logits](int64_t id) { return id >= 0 && static_cast<size_t>(id) < logits.size(); };
    if (config.repetition_penalty > 1.0f) {
        std::vector<bool> penalized(logits.size(), false);
        for (const int64_t id : generated) {
            if (!valid(id) || penalized[static_cast<size_t>(id)]) continue;
            penalized[static_cast<size_t>(id)] = true;
            float& value = logits[static_cast<size_t>(id)];
            value = value > 0.0f ? value / config.repetition_penalty : value * config.repetition_penalty;
        }
    }
    if (config.frequency_penalty > 0.0f || config.presence_penalty > 0.0f) {
        std::vector<size_t> counts(logits.size(), 0);
        for (size_t i = prompt_length; i < generated.size(); ++i)
            if (valid(generated[i])) ++counts[static_cast<size_t>(generated[i])];
        for (size_t id = 0; id < counts.size(); ++id)
            if (counts[id]) logits[id] -= config.frequency_penalty * counts[id] + config.presence_penalty;
    }
    const size_t n = config.no_repeat_ngram_size;
    if (n > 0 && generated.size() + 1 >= n) {
        // The last n-1 tokens followed by any token that followed them before.
        const size_t context = n - 1;
        const size_t tail = generated.size() - context;
        for (size_t start = 0; start + n <= generated.size(); ++start) {
            if (!std::equal(generated.begin() + static_cast<std::ptrdiff_t>(start),
                            generated.begin() + static_cast<std::ptrdiff_t>(start + context),
                            generated.begin() + static_cast<std::ptrdiff_t>(tail)))
                continue;
            const int64_t banned = generated[start + context];
            if (valid(banned)) logits[static_cast<size_t>(banned)] = -std::numeric_limits<float>::infinity();
        }
    }
    // Last, so that no penalty above gives a blocked token a score again.
    for (const int64_t id : config.blocked_token_ids)
        if (valid(id)) logits[static_cast<size_t>(id)] = -std::numeric_limits<float>::infinity();
}

// Where a runtime goes on with `text`: after the tokens it holds of it. At
// least one token is left to read, for its scores.
size_t HeldOf(const TextRuntime& runtime, const std::vector<int64_t>& text) {
    const std::vector<int64_t>& held = runtime.HeldTokens();
    const size_t most = std::min(held.size(), text.size() - 1);
    return static_cast<size_t>(
        std::mismatch(held.begin(), held.begin() + static_cast<std::ptrdiff_t>(most), text.begin()).first - held.begin());
}

// The scores of the token after `text`, which is read from `at` on. False:
// cancelled, and nothing is held.
bool ScoresAfter(TextRuntime& runtime, const std::vector<int64_t>& text, size_t at,
                 const LanguageModelGenerationConfig& config, std::vector<float>& scores) {
    if (!runtime.Next(text.data() + at, text.size() - at, at, scores, config.should_cancel)) return false;
    if (config.token_count > 0 && scores.size() > config.token_count) scores.resize(config.token_count);
    return true;
}

// Goes on with what `runtime` holds of the prompt.
LanguageModelGenerationResult GenerateWithRuntime(
    TextRuntime& runtime,
    const std::vector<int64_t>& prompt_ids,
    const LanguageModelGenerationConfig& config,
    uint32_t seed,
    bool keep_steps) {

    NextTokenChoice choice(config);  // refuses settings that cannot be used
    if (prompt_ids.empty()) {
        throw std::invalid_argument(
            "GenerateTokenIdsWithReport requires at least one prompt token");
    }
    if (config.max_context_tokens > 0 &&
        prompt_ids.size() >= config.max_context_tokens) {
        throw std::invalid_argument(
            "GenerateTokenIdsWithReport prompt length meets or exceeds available generation context");
    }

    LanguageModelGenerationResult result;
    result.prompt_length = prompt_ids.size();
    result.max_new_tokens = config.max_new_tokens;
    result.remaining_budget = RemainingGenerationBudget(
        config.max_new_tokens,
        prompt_ids.size(),
        config.max_context_tokens);
    result.include_prompt = config.include_prompt;
    result.stop_reason = LanguageModelGenerationStopReason::MaxTokens;

    std::vector<int64_t> generated = prompt_ids;
    std::vector<int64_t> new_tokens;
    new_tokens.reserve(config.max_new_tokens);
    if (keep_steps) result.steps.reserve(config.max_new_tokens);

    std::mt19937 rng(seed);
    const bool keeps = config.use_kv_cache && runtime.Facts().keeps_positions;
    std::vector<float> logits_values;
    for (size_t step = 0; step < config.max_new_tokens; ++step) {
        if (config.should_cancel && config.should_cancel()) {
            result.stop_reason = LanguageModelGenerationStopReason::UserCancelled;
            break;
        }
        if (config.max_context_tokens > 0 &&
            generated.size() >= config.max_context_tokens) {
            break;
        }

        // The prompt once (from where the runtime already holds it), then
        // only the newest token. Without the cache, the whole text each time.
        const size_t at = !keeps ? 0 : step == 0 ? HeldOf(runtime, generated) : generated.size() - 1;
        if (!ScoresAfter(runtime, generated, at, config, logits_values)) {
            result.stop_reason = LanguageModelGenerationStopReason::UserCancelled;
            break;
        }
        if (step == 0) {
            result.used_kv_cache = keeps;
            result.reused_cache_tokens = at;
        }
        ApplyLogitPenalties(logits_values, generated, prompt_ids.size(), config);
        const NextTokenCandidate chosen = choice.Choose(logits_values, rng);

        // The IDs-only caller may stream the current distribution, but it
        // does not need the previous tokens' vocabulary-sized distributions.
        LanguageModelGenerationStep current{
            step, generated.size(), chosen.token_id, chosen.probability,
            choice.Candidates(config.candidates_kept)};
        if (keep_steps) result.steps.push_back(std::move(current));
        generated.push_back(chosen.token_id);
        new_tokens.push_back(chosen.token_id);
        result.remaining_budget = RemainingGenerationBudget(
            config.max_new_tokens - new_tokens.size(),
            generated.size(),
            config.max_context_tokens);
        if (config.on_step) config.on_step(keep_steps ? result.steps.back() : current);

        if (config.eos_token_id >= 0 &&
            chosen.token_id == config.eos_token_id) {
            result.stop_reason = LanguageModelGenerationStopReason::EosToken;
            break;
        }
        if (config.stop_check && config.stop_check(new_tokens)) {
            result.stop_reason = LanguageModelGenerationStopReason::StopText;
            break;
        }
    }

    result.new_token_ids = new_tokens;
    result.token_ids = config.include_prompt ? generated : new_tokens;
    return result;
}

// Beam search. Deterministic; penalties and the stop check apply per beam.
// A beam is read from where it leaves the text that `runtime` holds, the beam
// read before it; a runtime that keeps no positions computes each whole.
LanguageModelGenerationResult GenerateBeamSearch(
    TextRuntime& runtime,
    const std::vector<int64_t>& prompt_ids,
    const LanguageModelGenerationConfig& config) {
    RequireValidLanguageModelGenerationConfig(config);
    if (prompt_ids.empty()) throw std::invalid_argument("GenerateBeamSearch requires at least one prompt token");
    if (config.max_context_tokens > 0 && prompt_ids.size() >= config.max_context_tokens)
        throw std::invalid_argument("GenerateBeamSearch prompt length meets or exceeds available generation context");
    struct Beam {
        std::vector<int64_t> tokens;  // Prompt and new tokens.
        double log_probability = 0.0;
        LanguageModelGenerationStopReason stop = LanguageModelGenerationStopReason::MaxTokens;
    };
    const auto score = [&](const Beam& beam) {
        const size_t length = std::max<size_t>(1, beam.tokens.size() - prompt_ids.size());
        return beam.log_probability / std::pow(static_cast<double>(length), config.length_penalty);
    };
    std::vector<Beam> alive = {{prompt_ids, 0.0}};
    std::vector<Beam> finished;
    bool cancelled = false;
    const bool keeps = config.use_kv_cache && runtime.Facts().keeps_positions;
    const size_t reused = keeps ? HeldOf(runtime, prompt_ids) : 0;
    size_t steps = 0;
    for (; steps < config.max_new_tokens && !alive.empty(); ++steps) {
        if (config.should_cancel && config.should_cancel()) {
            cancelled = true;
            break;
        }
        if (config.max_context_tokens > 0 && alive.front().tokens.size() >= config.max_context_tokens) break;
        struct Option {
            size_t beam;
            int64_t token;
            double log_probability;
        };
        std::vector<Option> options;
        std::vector<float> logits;
        for (size_t b = 0; b < alive.size(); ++b) {
            const auto& tokens = alive[b].tokens;
            if (!ScoresAfter(runtime, tokens, keeps ? HeldOf(runtime, tokens) : 0, config, logits)) {
                cancelled = true;
                break;
            }
            ApplyLogitPenalties(logits, tokens, prompt_ids.size(), config);
            const float max_logit = *std::max_element(logits.begin(), logits.end());
            double sum = 0.0;
            for (const float value : logits) sum += std::exp(static_cast<double>(value - max_logit));
            const double log_sum = std::log(sum) + max_logit;
            std::vector<size_t> order(logits.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = i;
            const size_t take = std::min(order.size(), config.num_beams * 2);
            std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(take), order.end(),
                              [&logits](size_t a, size_t c) { return logits[a] > logits[c]; });
            for (size_t i = 0; i < take; ++i) {
                if (!std::isfinite(logits[order[i]])) continue;
                options.push_back({b, static_cast<int64_t>(order[i]),
                                   alive[b].log_probability + logits[order[i]] - log_sum});
            }
        }
        if (cancelled) break;
        std::sort(options.begin(), options.end(),
                  [](const Option& a, const Option& c) { return a.log_probability > c.log_probability; });
        std::vector<Beam> next;
        for (const auto& option : options) {
            if (next.size() >= config.num_beams) break;
            Beam beam = alive[option.beam];
            beam.tokens.push_back(option.token);
            beam.log_probability = option.log_probability;
            const std::vector<int64_t> fresh(beam.tokens.begin() + static_cast<std::ptrdiff_t>(prompt_ids.size()),
                                             beam.tokens.end());
            if (config.eos_token_id >= 0 && option.token == config.eos_token_id) {
                beam.stop = LanguageModelGenerationStopReason::EosToken;
                finished.push_back(std::move(beam));
            } else if (config.stop_check && config.stop_check(fresh)) {
                beam.stop = LanguageModelGenerationStopReason::StopText;
                finished.push_back(std::move(beam));
            } else {
                next.push_back(std::move(beam));
            }
        }
        alive = std::move(next);
        // Done once the best finished beam beats every live one.
        if (!finished.empty() && !alive.empty()) {
            double best_finished = -std::numeric_limits<double>::infinity();
            for (const auto& beam : finished) best_finished = std::max(best_finished, score(beam));
            bool any_better = false;
            for (const auto& beam : alive) any_better |= score(beam) > best_finished;
            if (!any_better) break;
        }
    }
    for (auto& beam : alive) {
        if (cancelled) beam.stop = LanguageModelGenerationStopReason::UserCancelled;
        finished.push_back(std::move(beam));
    }
    if (finished.empty()) throw std::runtime_error("GenerateBeamSearch produced no sequence");
    const auto best = std::max_element(finished.begin(), finished.end(),
                                       [&score](const Beam& a, const Beam& c) { return score(a) < score(c); });
    LanguageModelGenerationResult result;
    result.prompt_length = prompt_ids.size();
    result.max_new_tokens = config.max_new_tokens;
    result.include_prompt = config.include_prompt;
    result.stop_reason = best->stop;
    result.new_token_ids.assign(best->tokens.begin() + static_cast<std::ptrdiff_t>(prompt_ids.size()),
                                best->tokens.end());
    result.token_ids = config.include_prompt ? best->tokens : result.new_token_ids;
    if (!result.new_token_ids.empty()) {
        result.used_kv_cache = keeps;
        result.reused_cache_tokens = reused;
    }
    for (size_t i = 0; i < result.new_token_ids.size(); ++i)
        result.steps.push_back({i, prompt_ids.size() + i, result.new_token_ids[i], 0.0f, {}});
    result.remaining_budget = RemainingGenerationBudget(config.max_new_tokens - result.new_token_ids.size(),
                                                        best->tokens.size(), config.max_context_tokens);
    if (config.on_step)
        for (const auto& step : result.steps) config.on_step(step);
    return result;
}

// Every call computes all positions again: beam search, and a model without a cache.
LayerRuntimeSettings WholeTextSettings() {
    LayerRuntimeSettings settings;
    settings.keep_positions = false;
    return settings;
}

LanguageModelGenerationResult GenerateSequential(
    SequentialModel& model,
    const std::vector<int64_t>& prompt_ids,
    const LanguageModelGenerationConfig& config,
    uint32_t seed,
    bool keep_steps) {
    if (config.num_beams > 1) {
        if (config.reuse_cache) config.reuse_cache->clear();
        return GenerateBeamSearch(*MakeLayerRuntime(model, WholeTextSettings()), prompt_ids, config);
    }
    const bool use_cache = config.use_kv_cache && model.SupportsIncrementalDecoding();
    // A reused cache must hold exactly the start of this prompt and leave at
    // least one token to feed; otherwise it is emptied (offset 0 resets it).
    auto* reuse = use_cache ? config.reuse_cache : nullptr;
    if (config.reuse_cache && !use_cache) config.reuse_cache->clear();
    const bool continues =
        reuse && reuse->size() < prompt_ids.size() && std::equal(reuse->begin(), reuse->end(), prompt_ids.begin());
    struct CacheRelease {  // free cached keys/values however generation ends
        SequentialModel& model;
        bool active;
        std::vector<int64_t>* reuse;
        ~CacheRelease() {
            if (!active) return;
            model.ResetIncrementalState();
            if (reuse) reuse->clear();
        }
    } cache_release{model, use_cache, reuse};
    LayerRuntimeSettings settings;
    settings.keep_positions = use_cache;
    settings.tokens_at_once = config.prompt_tokens_at_once;
    if (continues) settings.held = *reuse;
    const auto runtime = MakeLayerRuntime(model, std::move(settings));
    auto result = GenerateWithRuntime(*runtime, prompt_ids, config, seed, keep_steps);
    // Cancellation before the first forward leaves the prompt unevaluated.
    // Let CacheRelease discard the stale prefix and the model state together.
    if (reuse && !result.new_token_ids.empty()) {
        // Every token fed: the prompt and each new token except the last
        // (which no forward has seen yet).
        *reuse = runtime->HeldTokens();
        cache_release.active = false;  // kept for the next call
    }
    return result;
}

}  // namespace

LanguageModelGenerationResult GenerateTokenIdsWithReport(
    SequentialModel& model,
    const std::vector<int64_t>& prompt_ids,
    const LanguageModelGenerationConfig& config,
    uint32_t seed) {
    return GenerateSequential(model, prompt_ids, config, seed, /*keep_steps=*/true);
}

LanguageModelGenerationResult GenerateTokenIdsWithReport(
    IExecutableModel& model,
    const std::vector<int64_t>& prompt_ids,
    const LanguageModelGenerationConfig& config,
    uint32_t seed) {
    if (auto* sequential = model.AsSequentialModel())
        return GenerateTokenIdsWithReport(*sequential, prompt_ids, config, seed);
    if (config.reuse_cache) config.reuse_cache->clear();
    const auto runtime = MakeLayerRuntime(model, WholeTextSettings());
    if (config.num_beams > 1) return GenerateBeamSearch(*runtime, prompt_ids, config);
    return GenerateWithRuntime(*runtime, prompt_ids, config, seed, /*keep_steps=*/true);
}

LanguageModelGenerationResult GenerateTokenIdsWithReport(
    TextRuntime& runtime,
    const std::vector<int64_t>& prompt_ids,
    const LanguageModelGenerationConfig& config,
    uint32_t seed) {
    if (!config.reuse_cache) runtime.Clear();
    struct Release {  // nothing stays held, however generation ends, unless the caller goes on with it
        TextRuntime& runtime;
        std::vector<int64_t>* reuse;
        bool active = true;
        ~Release() {
            if (!active) return;
            runtime.Clear();
            if (reuse) reuse->clear();
        }
    } release{runtime, config.reuse_cache};
    auto result = config.num_beams > 1 ? GenerateBeamSearch(runtime, prompt_ids, config)
                                       : GenerateWithRuntime(runtime, prompt_ids, config, seed, /*keep_steps=*/true);
    if (config.reuse_cache) {
        *config.reuse_cache = runtime.HeldTokens();
        release.active = false;
    }
    return result;
}

std::vector<int64_t> GenerateTokenIdsWithConfig(
    SequentialModel& model,
    const std::vector<int64_t>& prompt_ids,
    const LanguageModelGenerationConfig& config,
    uint32_t seed) {
    return GenerateSequential(model, prompt_ids, config, seed, /*keep_steps=*/false).token_ids;
}
} // namespace cyxwiz
