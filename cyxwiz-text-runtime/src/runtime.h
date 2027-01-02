#pragma once

// A plan with its weights and the text it holds: gives the scores of the next token.

#include "graph.h"
#include "hardware.h"
#include "inputs.h"
#include "memory.h"
#include "plan.h"
#include "program.h"

#include "cyxwiz_text_runtime.h"

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace cyxwiz::text_runtime {

struct Sizes {
    uint64_t weights = 0;
    uint64_t cache = 0;
    uint64_t working = 0;
    uint64_t all = 0;       // the three together: in the device's memory
    uint64_t computer = 0;  // in the computer's, beside a graphics card's
};

// What the caller's options are for this plan, on a device that is opened with it. Throws Refused or Failed.
Settings ReadSettings(const Plan& plan, uint32_t device, uint32_t threads, uint64_t positions, uint64_t longest_part);

// A plan read, checked and worked out, with nothing of the model's size taken.
struct Blueprint {
    Blueprint(Plan read, const Settings& chosen);

    Plan plan;
    Settings settings;
    Program program;
    Layout layout;
    Sizes sizes;
};

class Runtime {
public:
    // Takes the memory the blueprint tells. Throws Failed.
    explicit Runtime(std::unique_ptr<Blueprint> blueprint);

    // Each throws Refused, and then nothing has changed; or Failed.
    void Give(std::string_view name, const uint64_t* shape, uint32_t dimensions, uint32_t type, const void* numbers, uint64_t bytes);
    void Ready();

    // False when `cancel` said to stop. Throws Refused (nothing changed) or Failed (nothing held).
    bool Next(const int64_t* tokens, uint64_t count, uint64_t at, float* scores, uint64_t scores_count, cyxwiz_text_runtime_cancel cancel,
              void* cancel_user);

    // Throws Failed; nothing is held all the same.
    void Clear() { Drop(0); }
    uint64_t Held() const { return held_; }
    cyxwiz_text_runtime_facts Facts() const;

private:
    void CheckNext(const int64_t* tokens, uint64_t count, uint64_t at, const float* scores, uint64_t scores_count) const;
    // Computes parts of made-up tokens: a graphics card's programs are built then, and the library takes its memory.
    void WarmUp();
    void ComputePart(const int64_t* tokens, uint64_t count, uint64_t at, bool scores_wanted, size_t steps = Graph::kAllSteps);
    // Holds the first `at` positions only. Throws Failed, and they are not held all the same.
    void Drop(uint64_t at);
    // After an error, whose words are the ones to keep: holds nothing.
    void DropAll();

    std::unique_ptr<Blueprint> blueprint_;
    MemoryCount memory_;
    Store store_;
    Graph graph_;
    InputNumbers numbers_;
    Hardware hardware_;
    uint64_t weights_bytes_ = 0;
    uint64_t cache_bytes_ = 0;
    Block description_;  // of the graph's tensors
    Context context_;

    std::vector<bool> given_;
    bool ready_ = false;
    uint64_t taken_when_ready_ = 0;
    uint64_t jobs_ = 0;
    uint64_t held_ = 0;
    // The caches' rows from here on are zeros
    uint64_t written_ = 0;
    // The part the graph is built for; 0: none
    uint64_t built_tokens_ = 0;
    uint64_t built_keys_ = 0;
};

}  // namespace cyxwiz::text_runtime
