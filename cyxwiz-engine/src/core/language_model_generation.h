#pragma once

#include <cstddef>
#include <functional>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace cyxwiz {

struct TrainingGenerationPreviewSettings;
class IExecutableModel;
class SequentialModel;
class TextRuntime;
struct LanguageModelGenerationStep;

enum class LanguageModelSamplingMode {
    Greedy,
    Multinomial
};

enum class LanguageModelGenerationStopReason {
    MaxTokens,
    EosToken,
    Error,
    UserCancelled,
    StopText  // The caller's stop check matched, for example a stop text in the decoded output.
};

std::string LanguageModelGenerationStopReasonName(
    LanguageModelGenerationStopReason reason);

struct LanguageModelGenerationConfig {
    size_t max_new_tokens = 32;
    float temperature = 1.0f;
    size_t top_k = 0;
    float top_p = 1.0f;
    int64_t eos_token_id = -1;
    LanguageModelSamplingMode sampling_mode = LanguageModelSamplingMode::Greedy;
    bool include_prompt = true;
    size_t max_context_tokens = 0;
    std::function<bool()> should_cancel; // Called between tokens; no callback preserves legacy behavior.
    // Called after each new token with all new tokens so far; true ends
    // generation with StopReason::StopText (the caller decodes and matches).
    std::function<bool(const std::vector<int64_t>&)> stop_check;
    // Divides positive logits (multiplies negative ones) of tokens already in
    // the prompt or output by this factor; 1 = off.
    float repetition_penalty = 1.0f;
    // Called after each new token, before the stop checks (streaming).
    std::function<void(const LanguageModelGenerationStep&)> on_step;
    // Keeps candidates whose probability is at least min_p times the most
    // likely one's (after temperature and top-k); 0 = off.
    float min_p = 0.0f;
    // Subtracted from the logit of each token already generated: frequency
    // times its count, presence once; 0 = off.
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    // A token that would repeat an n-gram of this size already in the prompt
    // or output is never chosen; 0 = off.
    size_t no_repeat_ngram_size = 0;
    // Beam search with this many beams when above 1 (deterministic; scores are
    // summed log-probabilities divided by length^length_penalty).
    size_t num_beams = 1;
    float length_penalty = 1.0f;
    // Layer stacks with a KV cache: the token IDs the model's cache holds from
    // the previous call. When the new prompt starts with them, only the rest
    // is fed (a chat's earlier turns are not recomputed), and on return it
    // holds what the cache now covers. Nullptr: the cache is emptied at the
    // start and released at the end.
    std::vector<int64_t>* reuse_cache = nullptr;
    // Reuse attention keys/values between tokens when every module supports
    // incremental decoding (same tokens as full recomputation, much faster).
    bool use_kv_cache = true;
    // With the cache, the model's layers read a prompt this many tokens at a
    // time (0 = all at once): they hold the values of one part, not of the
    // whole prompt, and should_cancel is asked after each part but the last.
    // A runtime the caller keeps reads in parts of its own, and asks between them.
    size_t prompt_tokens_at_once = 128;
    // How many candidates each step reports, the most likely first (0 = all):
    // all of them is an entry for every token of the vocabulary, kept until
    // the reply is done.
    size_t candidates_kept = 0;
    // The tokenizer's size when the model gives more scores than that (some
    // published models are wider): an id without a token is never chosen. 0 = all.
    size_t token_count = 0;
    // Token IDs that are never chosen, by greedy, sampling or beam search:
    // their logits become -infinity after the penalties. IDs outside the
    // vocabulary are ignored; the end token is refused. Callers that hold a
    // tokenizer fill it with BlockedGenerationTokenIds.
    std::vector<int64_t> blocked_token_ids;
};

struct NextTokenCandidate {
    int64_t token_id = 0;
    float probability = 0.0f;
};

struct LanguageModelGenerationStep {
    size_t step_index = 0;
    size_t input_length = 0;
    int64_t token_id = 0;
    float probability = 0.0f;
    std::vector<NextTokenCandidate> candidates;
};

struct LanguageModelGenerationResult {
    std::vector<int64_t> token_ids;
    std::vector<int64_t> new_token_ids;
    std::vector<LanguageModelGenerationStep> steps;
    LanguageModelGenerationStopReason stop_reason =
        LanguageModelGenerationStopReason::MaxTokens;
    size_t prompt_length = 0;
    size_t max_new_tokens = 0;
    size_t remaining_budget = 0;
    bool include_prompt = true;
    bool used_kv_cache = false;  // true when the KV-cached path produced the tokens
    size_t reused_cache_tokens = 0;  // prompt tokens taken from the previous call's cache
};

// The decoding settings (greedy, sampling or beam search, and the
// penalties) of generation previews and the LM Generation panel.
void ApplyGenerationDecoding(const TrainingGenerationPreviewSettings& settings,
                             LanguageModelGenerationConfig& config);

std::vector<std::string> ValidateLanguageModelGenerationConfig(
    const LanguageModelGenerationConfig& config);

void RequireValidLanguageModelGenerationConfig(
    const LanguageModelGenerationConfig& config);

// What generation must never write for a tokenizer with this padding token.
// The padding token is not text: it decodes to nothing, so an answer that
// holds it silently loses a piece. A model can still prefer it: an Embedding
// keeps its padding row at zero, and an output layer tied to that table
// (logits = h E^T, no bias) therefore scores the padding token exactly 0 at
// every position, above every real token wherever those all score below 0.
// Empty when there is no padding token (negative) or it is the end token.
std::vector<int64_t> BlockedGenerationTokenIds(int64_t pad_token_id, int64_t eos_token_id);

// Chooses one token after another from a model's scores, greedily or by
// sampling, with the temperature, top-k, min-p and top-p of `config`. Its
// memory is kept between them, so that the next one takes none. The penalties
// and the blocked tokens depend on the text and are applied to the scores
// before. Beam search chooses among whole texts and does not use this.
class NextTokenChoice {
public:
    // Throws std::invalid_argument for settings that cannot be used.
    explicit NextTokenChoice(const LanguageModelGenerationConfig& config);

    // From one score for each token of the vocabulary. Throws
    // std::invalid_argument when there is none, and std::runtime_error when no
    // chance can be made of them.
    NextTokenCandidate Choose(const std::vector<float>& scores, std::mt19937& rng);

    // What the last token was chosen from, with their chances, the most likely
    // first: the first `count`, 0 for all. Empty after a Choose that threw.
    std::vector<NextTokenCandidate> Candidates(size_t count = 0) const;

private:
    // A NextTokenCandidate of half its size: every token of a vocabulary has one.
    struct TokenChance {
        uint32_t token_id;
        float probability;
    };
    void SortByChance();

    float temperature_;
    size_t top_k_;
    float top_p_;
    float min_p_;
    bool greedy_;
    std::vector<TokenChance> candidates_, spare_;
    std::vector<float> weights_;
};

LanguageModelGenerationResult GenerateTokenIdsWithReport(
    SequentialModel& model,
    const std::vector<int64_t>& prompt_ids,
    const LanguageModelGenerationConfig& config,
    uint32_t seed = 5489u);

// Any executable model whose Forward maps Int64 [1, seq] token IDs to Float32
// [1, seq, vocab] logits: a layer stack (KV-cached when it supports it) or a
// graph with branches (each token recomputes the whole sequence).
LanguageModelGenerationResult GenerateTokenIdsWithReport(
    IExecutableModel& model,
    const std::vector<int64_t>& prompt_ids,
    const LanguageModelGenerationConfig& config,
    uint32_t seed = 5489u);

// With a runtime the caller made and keeps beside the model (ChooseTextRuntime).
// The runtime alone knows the text it holds: with config.reuse_cache it goes on
// from the longest start that text and the prompt share, whatever the vector
// says, and the vector gets what it then holds; without, it holds nothing
// before and after.
LanguageModelGenerationResult GenerateTokenIdsWithReport(
    TextRuntime& runtime,
    const std::vector<int64_t>& prompt_ids,
    const LanguageModelGenerationConfig& config,
    uint32_t seed = 5489u);

std::vector<int64_t> GenerateTokenIdsWithConfig(
    SequentialModel& model,
    const std::vector<int64_t>& prompt_ids,
    const LanguageModelGenerationConfig& config,
    uint32_t seed = 5489u);

} // namespace cyxwiz
