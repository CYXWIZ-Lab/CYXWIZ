#include "core/text_runtime/text_runtime_choice.h"

#include "core/data_budget.h"
#include "core/device_label.h"
#include "core/text_runtime/module_runtime.h"
#include "core/user_folders.h"

#include <cyxwiz/device_memory.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <new>
#include <stdexcept>
#include <utility>

namespace cyxwiz {
namespace {

#if defined(CYXWIZ_BUILT_WITH_TEXT_RUNTIME)
constexpr const char* kNoFile =
    "There is no text runtime file (cyxwiz-text-runtime-cpu-...) in the program's folder. Install the Engine again to get it.";
#else
constexpr const char* kNoFile = "This Engine was built without the text runtime, and no file of it (cyxwiz-text-runtime-cpu-...) is in the program's folder.";
#endif

// The module file to use. Every other one is told in the log.
std::shared_ptr<const TextModuleFile> BestFile(const std::filesystem::path& folder) {
    const TextModuleFiles files = FindTextModuleFiles(folder);
    std::string others;
    bool damaged = false;
    for (const auto& other : files.others) {
        others += (others.empty() ? "" : "; ") + other.name + ": " + other.why;
        damaged = damaged || !other.for_another_processor;
        spdlog::log(other.for_another_processor ? spdlog::level::debug : spdlog::level::warn, "Text runtime: the file {} is not used: {}", other.name, other.why);
    }
    if (!files.usable.empty()) return files.usable.front();
    if (others.empty()) throw std::runtime_error(kNoFile);
    throw std::runtime_error("No text runtime file in the program's folder can be used (" + others + ")." +
                             (damaged ? " Install the Engine again to replace them." : ""));
}

// What belongs to a model and no user can change: how the text runtime runs it, or why none can.
struct ModelFit {
    TextPlan plan;
    size_t positions = 0;  // the tokens of text to hold
    std::string reason;    // whole sentences, for a model that is opened; empty: it can be run
    std::string words;     // the same, to follow "cannot run this model: "
};

// `tokens` and `positions`: TextRuntimeNeeds
ModelFit FitOf(const SequentialModel* model, size_t tokens, size_t positions) {
    const auto no = [](const std::string& why) { return ModelFit{{}, 0, "The model " + why + ".", "it " + why}; };
    if (!model) {
        const std::string why = "graph has branches";
        return {{}, 0, "The model's " + why + ", and the text runtime runs only models whose layers follow one another.", "its " + why};
    }
    TextPlanMade made = MakeTextPlan(*model);
    if (!made.made) return {{}, 0, "The text runtime cannot run a layer of this model: " + made.reason, made.reason};
    const std::string but = ", and its tokenizer has " + std::to_string(tokens);
    if (made.plan.score_width < tokens) return no("gives scores for " + std::to_string(made.plan.score_width) + " tokens" + but);
    if (made.plan.vocabulary < tokens) return no("can read " + std::to_string(made.plan.vocabulary) + " different tokens" + but);
    const size_t longest = made.plan.longest_text;
    const size_t held = positions == 0 ? longest : longest == 0 ? positions : (std::min)(positions, longest);
    if (held == 0) return no("does not say how long its context is, and the text runtime must know how many tokens to hold");
    return {std::move(made.plan), held, {}, {}};
}

// Throws with the reason the layers write the text.
std::shared_ptr<TextRuntime> MakeRuntime(const SequentialModel* model, const TextWeights& weights, const TextRuntimeNeeds& needs) {
    const ModelFit fit = FitOf(model, needs.tokens, needs.positions);
    if (!fit.reason.empty()) throw std::runtime_error(fit.reason);
    const TextPlan& plan = fit.plan;
    const size_t positions = fit.positions;

    const Device* const device = Device::GetCurrentDevice();
    if (!device || device->GetType() != DeviceType::CPU)
        throw std::runtime_error("The model is on " + (device ? CurrentDeviceLabel() : std::string("an unknown device")) +
                                 ", and the text runtime computes on the processor only. To use it, choose the CPU in Preferences > Devices and open the model again.");
    const auto file = BestFile(needs.folder.empty() ? core::ExecutableDirectory() : needs.folder);

    ModuleRuntimeSettings settings;
    settings.positions = positions;
    settings.threads = needs.threads;
    const auto sizes = ModuleRuntime::Sizes(*file, plan, settings);
    const uint64_t needed = sizes.weights_bytes + sizes.cache_bytes + sizes.working_bytes;
    FreeUnusedDeviceMemory();  // on the processor, what loading the model left is the computer's memory
    uint64_t available = 0;    // 0: not known, and then it is only tried
    if (needs.free_bytes) {
        available = *needs.free_bytes;
    } else {
        cyxwiz_text_runtime_device processor{};
        processor.struct_bytes = sizeof processor;
        if (file->device_get(0, &processor, nullptr, 0) == CYXWIZ_TEXT_RUNTIME_OK) available = processor.free_bytes;
    }
    if (available != 0 && needed > available)
        throw std::runtime_error("The text runtime needs " + FormatDataBytes(needed) + " of memory, " + FormatDataBytes(sizes.weights_bytes) +
                                 " for its copy of the weights and " + FormatDataBytes(needed - sizes.weights_bytes) + " to read and hold " + std::to_string(positions) +
                                 " tokens of text, and " + FormatDataBytes(available) + " is free. To use it, close other programs and open the model again.");

    auto runtime = std::make_shared<ModuleRuntime>(file, plan, settings, weights);
    spdlog::info("Text runtime: {} writes this model's text, because the model is on the processor and the file is the best for it ({} threads, {} tokens of text, {})",
                 file->Name(), runtime->Counters().threads, positions, FormatDataBytes(needed));
    return runtime;
}

}  // namespace

std::optional<std::string> WhyTextRuntimeCannotRun(const SequentialModel* model, size_t tokens, size_t positions) {
    try {
        return FitOf(model, tokens, positions).words;
    } catch (const std::exception& error) {
        spdlog::warn("Text runtime: whether it can run the model is not known: {}", error.what());
        return std::nullopt;
    }
}

TextRuntimeChoice ChooseLayers(std::string reason) {
    spdlog::info("Text runtime: the model's own layers write its text. {}", reason);
    return {nullptr, std::move(reason)};
}

TextRuntimeChoice ChooseTextRuntime(const SequentialModel* model, const TextWeights& weights, const TextRuntimeNeeds& needs) {
    try {
        return {MakeRuntime(model, weights, needs), {}};
    } catch (const std::bad_alloc&) {
        return ChooseLayers("The text runtime's copy of the weights does not fit in this computer's memory. To use it, close other programs and open the model again.");
    } catch (const std::exception& reason) {
        return ChooseLayers(reason.what());
    }
}

}  // namespace cyxwiz
