#pragma once

// What writes a language model's text, in the words every screen uses. Pure
// data in and out (no ImGui).

#include "core/text_runtime/text_runtime_choice.h"

#include <cstdint>
#include <string>

namespace cyxwiz {

// The name of what writes a model's text, on every screen
inline constexpr const char* kTextWrittenBy = "Text written by";

// All empty for a model that writes no text.
struct TextRuntimePresentation {
    std::string written_by;  // "Text runtime (CPU, AVX2)", or "The model's layers"
    std::string memory;      // only with a runtime: "890 MB, beside the model's own 513 MB"
    std::string note;        // only with the layers: why, whole
};

// `model_bytes`: what the model's own weights take. 0: not told, and `memory`
// is what the runtime holds, alone.
TextRuntimePresentation PresentTextRuntime(const TextRuntimeChoice& choice, uint64_t model_bytes = 0);

// The line of a served model's card; empty when there is nothing to say.
std::string ServedTextLine(const TextRuntimePresentation& text);

}  // namespace cyxwiz
