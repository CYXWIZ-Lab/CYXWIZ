#pragma once

// A module file behind TextRuntime: it holds its own copy of the weights and
// computes the scores of a model's plan.

#include "core/text_runtime/module_file.h"
#include "core/text_runtime/text_plan.h"
#include "core/text_runtime/text_runtime.h"
#include "core/text_runtime/text_weights.h"

namespace cyxwiz {

struct ModuleRuntimeSettings {
    uint64_t positions = 0;     // the most held at once: above 0, and not above the plan's longest text
    uint64_t longest_part = 0;  // tokens computed as one job at most; 0: the module chooses
    uint32_t threads = 0;       // 0: the module chooses
};

class ModuleRuntime final : public TextRuntime {
public:
    // What a runtime would hold, told before anything of that size is taken.
    static cyxwiz_text_runtime_sizes Sizes(const TextModuleFile& file, const TextPlan& plan,
                                           const ModuleRuntimeSettings& settings);

    // Takes the memory and every weight. Like Sizes, throws std::runtime_error
    // in the module's words; nothing is held then.
    ModuleRuntime(std::shared_ptr<const TextModuleFile> file, const TextPlan& plan,
                  const ModuleRuntimeSettings& settings, const TextWeights& weights);
    ~ModuleRuntime() override;
    ModuleRuntime(const ModuleRuntime&) = delete;
    ModuleRuntime& operator=(const ModuleRuntime&) = delete;

    bool Next(const int64_t* tokens, size_t count, size_t at, std::vector<float>& scores,
              const std::function<bool()>& cancel = {}) override;
    const std::vector<int64_t>& HeldTokens() const override { return tokens_; }
    void Clear() override;
    TextRuntimeFacts Facts() const override { return {file_->Name(), true, file_->Info().level, bytes_}; }

    // The module's own counters: bytes held, jobs, memory taken since it was ready.
    cyxwiz_text_runtime_facts Counters() const;

private:
    std::shared_ptr<const TextModuleFile> file_;
    cyxwiz_text_runtime* runtime_ = nullptr;
    size_t score_width_ = 0;
    uint64_t bytes_ = 0;  // all it holds, once it is ready: the file may not be asked while it writes
    std::vector<int64_t> tokens_;
};

}  // namespace cyxwiz
