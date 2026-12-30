#include "core/text_runtime/layer_runtime.h"

#include "core/executable_model.h"

#include "algorithms/arrayfire_backend_utils.h"
#include <cyxwiz/sequential.h>
#include <cyxwiz/tensor.h>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace cyxwiz {
namespace {

using Whole = std::function<Tensor(const Tensor&)>;
using Continued = std::function<Tensor(const Tensor&, size_t)>;

class LayerRuntime final : public TextRuntime {
public:
    // `continued` and `reset` are empty for a model without a cache.
    LayerRuntime(Whole whole, Continued continued, std::function<void()> reset, LayerRuntimeSettings settings)
        : whole_(std::move(whole)), continued_(std::move(continued)), reset_(std::move(reset)),
          part_(settings.tokens_at_once), score_count_(settings.score_count) {
        if (continued_) tokens_ = std::move(settings.held);
    }

    bool Next(const int64_t* tokens, size_t count, size_t at, std::vector<float>& scores,
              const std::function<bool()>& cancel) override {
        if (tokens == nullptr || count == 0) throw std::invalid_argument("A text runtime needs at least one token.");
        if (at > tokens_.size())
            throw std::invalid_argument("A text runtime holds " + std::to_string(tokens_.size()) +
                                        " positions and cannot continue at " + std::to_string(at) + ".");
        try {
            // The layers' cache continues where it ends, or starts again. A text
            // that changes in its middle is read again from its start.
            const bool continues = continued_ && (at == tokens_.size() || at == 0);
            tokens_.resize(at);
            tokens_.insert(tokens_.end(), tokens, tokens + count);
            const size_t first = continues ? at : 0;
            const bool done = continued_ ? Continue(first, scores, cancel) : All(scores);
            if (!done) Clear();
            return done;
        } catch (...) {
            Clear();
            throw;
        }
    }

    size_t Held() const override { return tokens_.size(); }

    void Clear() override {
        tokens_.clear();
        if (reset_) reset_();
    }

    TextRuntimeFacts Facts() const override { return {"Engine layers", static_cast<bool>(continued_)}; }

private:
    // Tokens from `first` on go through the layers' cache.
    bool Continue(size_t first, std::vector<float>& scores, const std::function<bool()>& cancel) {
        size_t left = tokens_.size() - first;
        while (part_ > 0 && left > part_) {
            const size_t at = tokens_.size() - left;
            (void)continued_(Tensor({1, part_}, tokens_.data() + at, DataType::Int64), at);
            left -= part_;
            if (cancel && cancel()) return false;
        }
        const size_t at = tokens_.size() - left;
        LastScores(continued_(Tensor({1, left}, tokens_.data() + at, DataType::Int64), at), left, scores);
        return true;
    }

    bool All(std::vector<float>& scores) {
        LastScores(whole_(Tensor({1, tokens_.size()}, tokens_.data(), DataType::Int64)), tokens_.size(), scores);
        return true;
    }

    // The last position's scores as host values, checked for shape.
    void LastScores(const Tensor& logits, size_t fed, std::vector<float>& scores) const {
        const auto& shape = logits.Shape();
        if (shape.size() != 3 || shape[0] != 1 || shape[1] != fed || shape[2] == 0 ||
            logits.GetDataType() != DataType::Float32)
            throw std::invalid_argument("The model must return Float32 [1, seq, vocab] logits to write text.");
        // Only the last position is read. The others stay on the device.
        const Tensor last = logits.Slice(1, -1);
        const ScopedArrayFireHostSyncAttribution attribution(ArrayFireHostSyncCategory::OutputMaterialization,
                                                             "GenerateTokenIdsWithReport::NextTokenLogits");
        const float* data = last.ReadData<float>();
        const size_t count = last.NumElements();
        scores.assign(data, data + (score_count_ > 0 ? (std::min)(score_count_, count) : count));
    }

    Whole whole_;
    Continued continued_;
    std::function<void()> reset_;
    size_t part_;
    size_t score_count_;
    std::vector<int64_t> tokens_;  // the text so far; with a cache, what the layers hold
};

}  // namespace

std::unique_ptr<TextRuntime> MakeLayerRuntime(SequentialModel& model, LayerRuntimeSettings settings) {
    const bool cache = settings.keep_positions && model.SupportsIncrementalDecoding();
    return std::make_unique<LayerRuntime>(
        [&model](const Tensor& input) { return model.Forward(input); },
        cache ? Continued([&model](const Tensor& input, size_t at) { return model.ForwardIncremental(input, at); }) : Continued(),
        cache ? std::function<void()>([&model] { model.ResetIncrementalState(); }) : std::function<void()>(),
        std::move(settings));
}

std::unique_ptr<TextRuntime> MakeLayerRuntime(IExecutableModel& model, LayerRuntimeSettings settings) {
    if (auto* sequential = model.AsSequentialModel()) return MakeLayerRuntime(*sequential, std::move(settings));
    return std::make_unique<LayerRuntime>([&model](const Tensor& input) { return model.Forward(input); }, Continued(),
                                          std::function<void()>(), std::move(settings));
}

}  // namespace cyxwiz
