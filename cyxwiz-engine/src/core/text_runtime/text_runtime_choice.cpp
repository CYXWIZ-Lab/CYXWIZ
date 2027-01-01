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

// Throws with the reason the layers write the text.
std::shared_ptr<TextRuntime> MakeRuntime(const SequentialModel* model, const TextWeights& weights, const TextRuntimeNeeds& needs) {
    // First what belongs to the model and no user can change
    if (!model) throw std::runtime_error("The model's graph has branches, and the text runtime runs only models whose layers follow one another.");
    const TextPlanMade made = MakeTextPlan(*model);
    if (!made.made) throw std::runtime_error("The text runtime cannot run a layer of this model: " + made.reason);
    const TextPlan& plan = made.plan;
    if (plan.score_width < needs.tokens)
        throw std::runtime_error("The model gives scores for " + std::to_string(plan.score_width) + " tokens, and its tokenizer has " + std::to_string(needs.tokens) + ".");
    if (plan.vocabulary < needs.tokens)
        throw std::runtime_error("The model can read " + std::to_string(plan.vocabulary) + " different tokens, and its tokenizer has " + std::to_string(needs.tokens) + ".");
    const size_t positions = needs.positions == 0 ? plan.longest_text : plan.longest_text == 0 ? needs.positions : (std::min)(needs.positions, plan.longest_text);
    if (positions == 0) throw std::runtime_error("The model does not say how long its context is, and the text runtime must know how many tokens to hold.");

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
