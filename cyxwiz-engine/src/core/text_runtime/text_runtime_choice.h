#pragma once

// What writes the text of a loaded model: a text runtime module file beside
// the program, or the model's own layers with the reason.

#include "core/text_runtime/text_runtime.h"
#include "core/text_runtime/text_weights.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace cyxwiz {

struct TextRuntimeChoice {
    // Null: the model's own layers write its text. Else it has its own copy of
    // the weights and belongs beside the model, for as long as the model.
    std::shared_ptr<TextRuntime> runtime;
    // Why the layers write it, in a user's words; empty with a runtime.
    std::string reason;
};

struct TextRuntimeNeeds {
    // The longest text it will hold, the prompt with its reply. 0: not known,
    // and then a model whose tables have no end is left to its layers.
    size_t positions = 0;
    // The tokenizer's tokens: each must have a score, and a row in the model's
    // token table, because a token that is chosen is read next.
    size_t tokens = 0;
    // For tests: another folder than the program's, another free memory than
    // the computer's, and the threads that compute.
    std::filesystem::path folder;
    std::optional<uint64_t> free_bytes;
    uint32_t threads = 0;
};

// Chooses once, when a model is loaded; the log says in one line what was
// chosen and why. `model`: null for a graph with branches, which has no plan.
// The calling thread's device must be the model's. Never throws for a model
// or a file that cannot be used: that is a reason.
TextRuntimeChoice ChooseTextRuntime(const SequentialModel* model, const TextWeights& weights,
                                    const TextRuntimeNeeds& needs);

// What belongs to the model and keeps every text runtime from running it, as
// words that follow "cannot run this model: "; empty: nothing. It is the check
// ChooseTextRuntime makes first, with the same meaning of its arguments; what
// only the computer or a module file can refuse is not in it. Reads the
// layers' settings only. Never throws: what fails while it is asked is in the
// log, and the answer is that it is not known (no value).
std::optional<std::string> WhyTextRuntimeCannotRun(const SequentialModel* model, size_t tokens, size_t positions);

// The model's layers, for a reason the caller knows; the log says it.
TextRuntimeChoice ChooseLayers(std::string reason);

}  // namespace cyxwiz
