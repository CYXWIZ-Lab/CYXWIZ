#pragma once
#include "human_feedback.h"

#include <cstdint>
#include <memory>

namespace cyxwiz {
class GenerationTokenizer;
}
namespace cyxwiz::rollout {

struct Prompt {
    std::string id, text, format;
};

struct Request {
    feedback::Decoder policy, reference, reward;
    std::string scorer, prompts; // Paths. Use Collect's overload for in-memory datasets.
    int per_group = 4, max_tokens = 2;
    uint32_t seed = 286;
};
struct Hooks {
    std::function<bool()> cancelled;
    std::function<void(const std::string&, size_t, size_t)> progress;
};
struct Snapshot {
    std::string policy, reference, scorer, reward_decoder, tokenizer, format, prompt_set, route;
    std::vector<int64_t> blocked;
    int64_t eos = -1, pad = -1;
    size_t vocabulary = 0, context = 0;
    uint32_t seed = 0;
    int per_group = 0, max_tokens = 0;
};
enum class Stop { Eos, Limit, Context };
struct Action {
    uint32_t id;
    float old_logp, replay_logp, reference_logp;
};
struct Answer {
    uint32_t seed = 0;
    Stop stop = Stop::Limit;
    float reward = 0, replay_kl = 0, reference_kl = 0;
    std::vector<Action> actions;
    std::string text;
};
struct Group {
    std::string id, prompt;
    std::vector<int64_t> prompt_ids;
    std::vector<Answer> answers;
    // Packed, unpadded trace. Only the suffix starting at prompt_ids.size() is an action.
    bool Mask(size_t position, const Answer& answer) const {
        return position >= prompt_ids.size() && position - prompt_ids.size() < answer.actions.size();
    }
};
struct Metrics {
    size_t responses = 0, actions = 0, eos = 0, context = 0, constant_groups = 0;
    double reward = 0, ratio_error = 0, replay_kl = 0, reference_kl = 0;
    float lowest = 0, highest = 0;
};
struct Batch {
    Snapshot snapshot;
    // Retain only the tokenizer for visible inspector rows. No model or logits.
    std::shared_ptr<const GenerationTokenizer> tokenizer;
    std::vector<Group> groups;
    Metrics metrics;
    std::string seal;
};
using Result = std::shared_ptr<const Batch>;

std::vector<Prompt> ReadPrompts(const std::string& jsonl);
uint32_t StreamSeed(uint32_t seed, size_t group, size_t slot);
const char* Label(Stop reason);
Result Collect(const Request& request, const Hooks& hooks = {});
Result Collect(const Request& request, const std::vector<Prompt>& prompts, const Hooks& hooks = {});
// Recheck identity and integrity at handoff, including after a policy change.
Metrics Validate(const Batch& batch, const std::string& expected_policy);
std::string Export(const Batch& batch, const std::string& expected_policy);
void ExportFile(const Batch& batch, const Request& request, const std::string& path);

} // namespace cyxwiz::rollout
