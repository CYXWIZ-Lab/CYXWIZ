#pragma once

// A published language model's folder made into one .cyxmodel: its graph from
// config.json by a model layout, its weights, its tokenizer and its chat
// settings. What the Open Model File window shows and starts; no ImGui.

#include "model_format.h"
#include "model_memory_estimate.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

using ModelFacts = std::vector<std::pair<std::string, std::string>>;

struct PublishedModel {
    // A config.json beside the weights names a model_type. False: the file is
    // weights only, and nothing here says more.
    bool found = false;
    std::filesystem::path weights;  // the .safetensors file
    std::string settings;           // ReadPublishedModelFolder's JSON
    ModelFacts facts;               // Family, Parameters, Blocks, Vocabulary, Chat format, Weights, Also needed
    std::vector<std::string> notes;
    std::string problem;            // why it cannot be imported; empty: it can
    std::string remedy;             // what to do about it
    std::filesystem::path missing;  // the file it waits for, when that is the problem

    size_t tensors = 0;
    uint64_t parameters = 0;
    size_t longest_context = 0;           // tokens
    uint64_t cache_bytes_per_token = 0;   // a chat's keys and values

    size_t bytes_a_weight = sizeof(float);  // in a package: 2 when the file is in one 16-bit type

    uint64_t train_bytes = 0;               // the least a training run holds; 0: not known
    DeviceMemory device;                    // the one it would run on

    uint64_t WeightBytes() const { return parameters * sizeof(float); }  // once loaded
    uint64_t PackageBytes() const { return parameters * bytes_a_weight; }
};

// Reads the settings and the file's names and shapes, not its values: whether
// the Engine can build the model, every tensor has its place in it, and it has
// no more parameters than a package counts.
PublishedModel LookAtPublishedModel(const std::filesystem::path& weights,
                                    uint64_t most_parameters = kMostPackageParameters);

// Whether the device holds a chat of `context` tokens, and training. Nothing is
// refused for it: the package may be meant for another PC.
struct MemoryLine {
    std::string what;  // "Chat", "Train"
    std::string text;
    bool fits = true;
};
std::vector<MemoryLine> MemoryLines(const PublishedModel& model, size_t context);

// 1,024, 2,048, ... up to the longest, and the longest itself.
std::vector<size_t> ContextChoices(size_t longest);

struct PublishedModelImport {
    size_t context = 0;             // tokens; 0: the longest
    std::filesystem::path package;  // the .cyxmodel to write; an existing one is replaced
};

// What an import does, in order. Its progress is an index into them.
std::vector<std::string> ImportSteps(const PublishedModel& model);
using ImportProgress = std::function<void(size_t step)>;

// On the calling thread and the selected device. All or nothing: when a tensor
// has no place, a layer no weights, or the model gives no scores, nothing is
// written. Returns the facts of the package, and whether the text runtime can
// run the model, when that is known; throws std::runtime_error with a reason
// for the user.
ModelFacts ImportPublishedModel(const PublishedModel& model, const PublishedModelImport& request,
                                const std::function<bool()>& cancel = {}, const ImportProgress& progress = {});

}  // namespace cyxwiz
