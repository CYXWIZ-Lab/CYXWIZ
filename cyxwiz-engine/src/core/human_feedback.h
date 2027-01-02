#pragma once

#include <array>
#include <functional>
#include <string>
#include <vector>

namespace cyxwiz::feedback {

enum class Choice { Pending, First, Second, Tie, Abstain, Conflict };
enum class Split { Train, Validation, Test };
struct Review {
    std::string reviewer, note, time;
    Choice choice = Choice::Pending;
    bool swapped = false;
};
struct Pair {
    std::string id, prompt_id, prompt, first, second, source, format;
    Split split = Split::Train;
    std::vector<Review> history;
    bool swapped = false;
};
using Pairs = std::vector<Pair>;
struct Summary {
    size_t saved = 0, ties = 0, abstentions = 0, conflicts = 0;
    std::array<size_t, 3> ranked{};
    std::string Blocker() const;
    void Replace(Split split, Choice before, Choice after);
};
const char* Label(Choice choice);
const char* Label(Split split);
Choice Decision(const Pair& pair);
Summary Describe(const Pairs& pairs);
// Pass the same remaining-byte counter from Import to Record for editable
// queues. A new review must fit in a reloadable log before it is applied.
void Record(Pair& pair, const std::string& reviewer, Choice choice, const std::string& note,
            size_t* remaining = nullptr);
Pairs Import(const std::string& jsonl, unsigned seed, size_t* remaining = nullptr);
// Validate the whole batch, including collisions against existing rows, before appending.
void Append(Pairs& pairs, const std::string& jsonl, unsigned seed, size_t* remaining = nullptr);
std::string Export(const Pairs& pairs);
void Write(const std::string& path, const std::string& text);
std::string Read(const std::string& path);

struct Decoder {
    std::string graph, checkpoint, project_root, package;
};
struct Options {
    int epochs = 20;
    float rate = 0.05f;
};
struct Metrics {
    int count = 0, wins = 0, ties = 0, unequal = 0, longer = 0;
    double loss = 0, margin = 0;
};
struct Epoch {
    Metrics train, validation;
};
struct Scorer {
    std::string decoder_id, tokenizer_id, dataset_id, format, device;
    std::vector<float> weights;
    int epoch = 0;
    Options options;
    Epoch best;
    Metrics test;
};
struct Hooks {
    std::function<bool()> cancelled;
    std::function<void(const std::string&)> status;
    std::function<void(const Epoch&)> epoch;
};
Scorer Train(const Decoder&, const Pairs&, const Options&, const Hooks& = {});
Metrics Evaluate(const Decoder&, const Pairs&, const Scorer&, const Hooks& = {});
// Score one answer using the same frozen model and input contract as training.
float Score(const Decoder&, const Scorer&, const std::string& prompt, const std::string& answer);
std::string Freeze(const Scorer&);
Scorer Restore(const std::string& text);
std::string Digest(const std::string& text);

} // namespace cyxwiz::feedback
