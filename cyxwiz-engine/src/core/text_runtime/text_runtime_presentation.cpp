#include "core/text_runtime/text_runtime_presentation.h"

#include "core/compiled_node_presentation.h"
#include "core/data_budget.h"

namespace cyxwiz {
namespace {

// A module file names its processor level as its library does; processors are
// sold with other words. A level without such words keeps its file's.
std::string LevelName(const std::string& level) {
    if (level == "haswell") return "AVX2";
    if (level == "skylakex") return "AVX-512";
    return level;
}

// "891 MB", as the reasons say it; a small model's in KB, never "0 MB"
std::string MemoryText(uint64_t bytes) { return bytes < 1024 * 1024 ? FormatCompiledBytes(bytes) : FormatDataBytes(bytes); }

}  // namespace

TextRuntimePresentation PresentTextRuntime(const TextRuntimeChoice& choice, uint64_t model_bytes) {
    TextRuntimePresentation text;
    if (!choice.runtime) {
        if (!choice.reason.empty()) text.written_by = "The model's layers";
        text.note = choice.reason;
        return text;
    }
    const TextRuntimeFacts facts = choice.runtime->Facts();
    text.written_by = "Text runtime (CPU" + (facts.level.empty() ? "" : ", " + LevelName(facts.level)) + ")";
    if (facts.bytes > 0) text.memory = MemoryText(facts.bytes) + (model_bytes > 0 ? ", beside the model's own " + MemoryText(model_bytes) : "");
    return text;
}

std::string ServedTextLine(const TextRuntimePresentation& text) {
    if (text.written_by.empty()) return {};
    return std::string(kTextWrittenBy) + ": " + text.written_by + (text.memory.empty() ? "" : " \xC2\xB7 " + text.memory);
}

}  // namespace cyxwiz
