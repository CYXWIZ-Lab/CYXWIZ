#pragma once
#include "human_feedback.h"

#include "executable_model.h"
#include "execution_device_context.h"
#include "language_model_loader.h"
#include "sha256_digest.h"

#include <cyxwiz/sequential.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <map>
#include <set>
#include <stdexcept>

namespace cyxwiz::feedback::frozen {
namespace fs = std::filesystem;
using Ids = std::vector<int64_t>;

inline void Check(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
inline void Poll(const Hooks& hooks) {
    if (hooks.cancelled && hooks.cancelled()) throw std::runtime_error("Reward training stopped.");
}
inline void Status(const Hooks& hooks, const std::string& text) {
    if (hooks.status) hooks.status(text);
}
inline std::string FileId(const fs::path& path) {
    std::string id, error;
    if (!Sha256File(path, id, error)) throw std::runtime_error(error);
    return id;
}
inline std::string Identity(const Decoder& source) {
    if (!source.package.empty()) return FileId(source.package);
    Check(!source.graph.empty() && !source.checkpoint.empty(), "Choose a graph and its checkpoint.");
    const auto root = fs::path(source.checkpoint);
    Check(fs::is_regular_file(root / "model/parameters.bin"),
          "Choose an individual checkpoint with model/parameters.bin.");
    std::string id = FileId(source.graph) + FileId(root / "model/parameters.bin");
    for (const char* name : {"manifest.json", "tokenizer/config.json", "tokenizer/sequence.json"}) {
        if (fs::is_regular_file(root / name)) id += FileId(root / name);
    }
    return Digest(id);
}
inline ExecutionDeviceContext SelectDevice() {
    if (auto chosen = Device::GetProcessDevice()) {
        Check(chosen->type != DeviceType::ONEAPI || IsUncertifiedOneAPITrainingEnabled(),
              "oneAPI training is disabled. Select a verified training device.");
        auto result = Device(chosen->type, chosen->device_id).ActivateExact(false);
        Check(result.success, result.message);
    }
    Check(af::getActiveBackend() != AF_BACKEND_ONEAPI || IsUncertifiedOneAPITrainingEnabled(),
          "oneAPI training is disabled.");
    auto context = CaptureCurrentExecutionDeviceContext(ExecutionPolicy::Strict);
    Check(context.valid, "Cannot bind the selected ArrayFire device.");
    return context;
}

// Private evaluation-only model. No session weights, optimizer or training caches
// are shared with generation or an active training job.
struct Encoder {
    LoadedLanguageModel loaded;
    SequentialModel* layers = nullptr;
    std::string id;
    int64_t eos = -1;

    Encoder(const Decoder& source, const Hooks& hooks) {
        Poll(hooks);
        Status(hooks, "Checking the frozen decoder");
        id = Identity(source);
        LanguageModelLoadRequest req;
        req.source = source.package.empty() ? LanguageModelLoadRequest::Source::Checkpoint
                                            : LanguageModelLoadRequest::Source::Package;
        req.project_root = source.project_root;
        req.graph_path = source.graph;
        req.checkpoint_path = source.checkpoint;
        req.package_path = source.package;
        loaded = LoadLanguageModel(req, hooks.cancelled,
                                   [&](const std::string& step, int, int) { Status(hooks, step); });
        Poll(hooks);
        const auto* ctx = CurrentExecutionDeviceContext();
        Check(ctx && ctx->effective_backend == ArrayFireBackendNameForContext(af::getActiveBackend()) &&
                  ctx->effective_device_id == af::getDevice(),
              "The device changed while loading the decoder.");
        Check(Identity(source) == id, "Decoder files changed during loading. Reload the checkpoint.");
        layers = loaded.model->AsSequentialModel();
        Check(layers && layers->Size() > 1,
              "Choose a sequential causal decoder with a final vocabulary projection.");
        const Module* output = layers->GetModule(layers->Size() - 1);
        Check(dynamic_cast<const TiedOutputProjectionModule*>(output) ||
                  dynamic_cast<const TimeDistributedDenseModule*>(output),
              "The decoder needs a tied output projection or time-distributed dense output.");
        layers->SetTraining(false);
        eos = loaded.tokenizer->EosId();
        Check(eos >= 0 && static_cast<size_t>(eos) < loaded.tokenizer->VocabularySize() &&
                  eos != loaded.tokenizer->PadId(),
              "The tokenizer needs a distinct EOS token.");
        Check(loaded.settings.context > 0 && !loaded.tokenizer->Sha256().empty(),
              "Missing tokenizer or context.");
    }
    Ids Encode(const std::string& text) const {
        auto ids = loaded.tokenizer->Encode(text);
        Check(!ids.empty() && std::find(ids.begin(), ids.end(), eos) == ids.end(),
              "Empty token sequence or embedded EOS.");
        return ids;
    }
    af::array Feature(const Ids& prompt, const Ids& answer) const {
        Ids tokens(prompt);
        tokens.insert(tokens.end(), answer.begin(), answer.end());
        tokens.push_back(eos);
        Check(tokens.size() <= static_cast<size_t>(loaded.settings.context),
              "Prompt + response + EOS exceeds context.");
        auto hidden = layers->ForwardModules(Tensor({1, tokens.size()}, tokens.data(), DataType::Int64), 0,
                                             layers->Size() - 1);
        const auto& shape = hidden.Shape();
        Check(shape.size() == 3 && shape[0] == 1 && shape[1] == tokens.size() && shape[2] > 0,
              "Expected hidden states shaped [1, tokens, width].");
        // Unpadded input. The final hidden position is EOS, not its shifted prediction.
        const auto h = hidden.GetSemanticArray();
        af::array feature = af::flat(h(0, af::end, af::span)).as(f32);
        feature.eval();
        return feature;
    }
    void Match(const Scorer& s) const {
        Check(id == s.decoder_id && loaded.tokenizer->Sha256() == s.tokenizer_id,
              "Frozen scorer and decoder or tokenizer identities differ.");
    }
};

} // namespace cyxwiz::feedback::frozen
