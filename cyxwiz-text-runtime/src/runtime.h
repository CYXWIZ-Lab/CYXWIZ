#pragma once

// A plan with its weights and the text it holds: gives the scores of the next token.

#include "graph.h"
#include "inputs.h"
#include "memory.h"
#include "plan.h"
#include "program.h"

#include "cyxwiz_text_runtime.h"
#include "ggml-cpu.h"

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace cyxwiz::text_runtime {

struct Sizes {
    uint64_t weights = 0;
    uint64_t cache = 0;
    uint64_t working = 0;
    uint64_t all = 0;  // the three together
};

// What the caller's options are for this plan. Throws Refused.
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

struct PoolDeleter {
    void operator()(ggml_threadpool* pool) const { ggml_threadpool_free(pool); }
};

class Runtime {
public:
    // Takes the memory the blueprint tells. Throws Failed.
    explicit Runtime(std::unique_ptr<Blueprint> blueprint);

    // Each throws Refused, and then nothing has changed.
    void Give(std::string_view name, const uint64_t* shape, uint32_t dimensions, uint32_t type, const void* numbers, uint64_t bytes);
    void Ready();

    // False when `cancel` said to stop. Throws Refused (nothing changed) or Failed (nothing held).
    bool Next(const int64_t* tokens, uint64_t count, uint64_t at, float* scores, uint64_t scores_count, cyxwiz_text_runtime_cancel cancel,
              void* cancel_user);

    void Clear() { Drop(0); }
    uint64_t Held() const { return held_; }
    cyxwiz_text_runtime_facts Facts() const;

private:
    void CheckNext(const int64_t* tokens, uint64_t count, uint64_t at, const float* scores, uint64_t scores_count) const;
    void ComputePart(const int64_t* tokens, uint64_t count, uint64_t at);
    // Holds the first `at` positions only.
    void Drop(uint64_t at);

    std::unique_ptr<Blueprint> blueprint_;
    MemoryCount memory_;
    Store store_;
    Graph graph_;
    InputNumbers numbers_;
    Block description_;  // of the graph's tensors
    Block arena_;        // their numbers
    Block work_;         // what the threads use on the side
    Context context_;
    std::unique_ptr<ggml_threadpool, PoolDeleter> pool_;
    ggml_cplan computing_ = {};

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
