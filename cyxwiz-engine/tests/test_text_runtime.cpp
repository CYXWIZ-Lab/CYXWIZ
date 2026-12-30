// The model's layers behind TextRuntime give the scores the model gives, however a text is fed.

#include "core/executable_model.h"
#include "core/language_model_generation.h"
#include "core/text_runtime/layer_runtime.h"

#include <cyxwiz/layers/transformer.h>
#include <cyxwiz/sequential.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr size_t kVocab = 11, kWidth = 16;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: text runtime: " << message << "\n";
        std::exit(1);
    }
}

// A decoder whose layers all have a cache: rotary positions, key/value head groups, RMSNorm.
void BuildDecoder(cyxwiz::SequentialModel& model) {
    cyxwiz::TransformerBlockOptions options;
    options.norm_type = cyxwiz::TransformerNormType::RMSNorm;
    options.ffn_type = cyxwiz::TransformerFeedForwardType::Gated;
    options.ffn_activation = cyxwiz::ActivationType::SiLU;
    options.ffn_bias = false;
    options.attention_bias = false;
    options.position_encoding = cyxwiz::TransformerPositionEncoding::Rope;
    options.num_kv_heads = 2;
    model.Add<cyxwiz::EmbeddingModule>(kVocab, kWidth);
    for (int block = 0; block < 2; ++block)
        model.Add<cyxwiz::TransformerDecoderModule>(kWidth, 4, 24, 0.0f, true, 0.0f, options);
    model.Add<cyxwiz::LayerNormModule>(std::vector<int>{static_cast<int>(kWidth)});
    model.Add<cyxwiz::TimeDistributedDenseModule>(kWidth, kVocab);
    model.SetTraining(false);
}

// A model without a cache, and one that can be told to fail.
class PlainModule : public cyxwiz::Module {
public:
    explicit PlainModule(const bool* fail) : fail_(fail) {}
    cyxwiz::Tensor Forward(const cyxwiz::Tensor& input) override {
        if (*fail_) throw std::runtime_error("the layer failed");
        const size_t seq = input.Shape().at(1);
        const int64_t* tokens = input.ReadData<int64_t>();
        // The scores say which token came last and how many there were.
        std::vector<float> scores(seq * kVocab, 0.0f);
        for (size_t at = 0; at < seq; ++at) {
            scores[at * kVocab + static_cast<size_t>(tokens[at])] = 1.0f;
            scores[at * kVocab + kVocab - 1] = static_cast<float>(at + 1);
        }
        return cyxwiz::Tensor({1, seq, kVocab}, scores.data());
    }
    cyxwiz::Tensor Backward(const cyxwiz::Tensor& grad_output) override { return grad_output; }
    std::string GetName() const override { return "PlainModule"; }

private:
    const bool* fail_;
};

// A layer whose every position depends on its own token only, so it reads just the new tokens; it says how many
// tokens each call gave it. The next token is always the one after the last.
class CountingModule : public cyxwiz::Module {
public:
    explicit CountingModule(std::vector<size_t>* calls) : calls_(calls) {}
    size_t resets = 0;   // times the layers' cache was emptied
    bool fail = false;
    cyxwiz::Tensor Forward(const cyxwiz::Tensor& input) override {
        if (fail) throw std::runtime_error("the layer failed");
        const size_t seq = input.Shape().at(1);
        calls_->push_back(seq);
        const int64_t* tokens = input.ReadData<int64_t>();
        std::vector<float> scores(seq * kVocab, 0.0f);
        for (size_t at = 0; at < seq; ++at) scores[at * kVocab + static_cast<size_t>(tokens[at] + 1) % kVocab] = 1.0f;
        return cyxwiz::Tensor({1, seq, kVocab}, scores.data());
    }
    cyxwiz::Tensor Backward(const cyxwiz::Tensor& grad_output) override { return grad_output; }
    std::string GetName() const override { return "CountingModule"; }
    IncrementalDecoding GetIncrementalDecoding() const override { return IncrementalDecoding::PositionWise; }
    void ResetIncrementalState() override { ++resets; }

private:
    std::vector<size_t>* calls_;
};

std::vector<float> ModelScores(cyxwiz::SequentialModel& model, const std::vector<int64_t>& tokens) {
    const cyxwiz::Tensor last =
        model.Forward(cyxwiz::Tensor({1, tokens.size()}, tokens.data(), cyxwiz::DataType::Int64)).Slice(1, -1);
    const float* data = last.ReadData<float>();
    return std::vector<float>(data, data + last.NumElements());
}

float Apart(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9f;
        worst = (std::max)(worst, std::fabs(a[i] - b[i]));
    }
    return worst;
}

const std::vector<int64_t> kText = {1, 4, 7, 2, 9, 3, 3, 5, 10, 0, 6, 8};
constexpr float kNear = 2e-4f;

void TestCachedLayers() {
    cyxwiz::SequentialModel model;
    BuildDecoder(model);
    std::vector<float> scores;

    // A prompt, then one token at a time: at every length the scores are the model's
    for (const bool keep : {true, false}) {
        cyxwiz::LayerRuntimeSettings settings;
        settings.keep_positions = keep;
        const auto runtime = cyxwiz::MakeLayerRuntime(model, settings);
        Check(runtime->Facts().keeps_positions == keep && runtime->Facts().name == "Engine layers" && runtime->Held() == 0,
              "it says whether it keeps positions");
        for (size_t length = 3; length <= kText.size(); ++length) {
            const size_t fed = length == 3 ? 3 : 1;
            Check(runtime->Next(kText.data() + length - fed, fed, length - fed, scores), "a text is read");
            Check(runtime->Held() == length, "it holds what it read");
            const std::vector<int64_t> so_far(kText.begin(), kText.begin() + length);
            Check(Apart(scores, ModelScores(model, so_far)) <= kNear,
                  std::string(keep ? "kept" : "computed again") + ": the model's scores at length " + std::to_string(length));
        }
        runtime->Clear();
        Check(runtime->Held() == 0, "cleared, it holds nothing");
    }

    // Read in parts of any size: the same scores, and cancel is asked after each part but the last
    const std::vector<float> whole = ModelScores(model, kText);
    for (const size_t part : {size_t(0), size_t(1), size_t(5), size_t(11), size_t(12), size_t(40)}) {
        cyxwiz::LayerRuntimeSettings settings;
        settings.tokens_at_once = part;
        const auto runtime = cyxwiz::MakeLayerRuntime(model, settings);
        size_t asked = 0;
        Check(runtime->Next(kText.data(), kText.size(), 0, scores, [&] { ++asked; return false; }), "a text in parts is read");
        const size_t parts_before_last = part == 0 || part >= kText.size() ? 0 : (kText.size() - 1) / part;
        Check(asked == parts_before_last, "parts of " + std::to_string(part) + ": cancel was asked " + std::to_string(asked) + " times");
        Check(Apart(scores, whole) <= kNear, "parts of " + std::to_string(part) + ": the model's scores");
        runtime->Clear();
    }

    // Cancelled in the middle: nothing is held, and the next text is read from its start
    {
        cyxwiz::LayerRuntimeSettings settings;
        settings.tokens_at_once = 4;
        const auto runtime = cyxwiz::MakeLayerRuntime(model, settings);
        size_t asked = 0;
        scores = {42.0f};
        Check(!runtime->Next(kText.data(), kText.size(), 0, scores, [&] { return ++asked == 2; }) && asked == 2,
              "cancel stops the reading");
        Check(runtime->Held() == 0 && scores == std::vector<float>{42.0f}, "cancelled, it holds nothing and gives no scores");
        Check(runtime->Next(kText.data(), 5, 0, scores) &&
                  Apart(scores, ModelScores(model, {kText.begin(), kText.begin() + 5})) <= kNear,
              "after a cancel a text is read from its start");
        runtime->Clear();
    }

    // A text that changes: at its end, in its middle, and from its start
    {
        const auto runtime = cyxwiz::MakeLayerRuntime(model);
        Check(runtime->Next(kText.data(), 8, 0, scores), "eight tokens");
        const std::vector<int64_t> other = {9, 9, 2};
        Check(runtime->Next(other.data(), other.size(), 3, scores) && runtime->Held() == 6, "it continues at position 3");
        Check(Apart(scores, ModelScores(model, {1, 4, 7, 9, 9, 2})) <= kNear, "what was held from position 3 on is dropped");
        Check(runtime->Next(other.data(), 1, 6, scores) && Apart(scores, ModelScores(model, {1, 4, 7, 9, 9, 2, 9})) <= kNear,
              "and the text goes on from there");
        Check(runtime->Next(other.data(), 2, 0, scores) && runtime->Held() == 2 &&
                  Apart(scores, ModelScores(model, {9, 9})) <= kNear,
              "a new text replaces the old one");
        runtime->Clear();
    }

    // What the layers hold from an earlier call is continued, not read again
    {
        const auto first = cyxwiz::MakeLayerRuntime(model);
        Check(first->Next(kText.data(), 5, 0, scores), "five tokens");
        cyxwiz::LayerRuntimeSettings settings;
        settings.held.assign(kText.begin(), kText.begin() + 5);
        const auto second = cyxwiz::MakeLayerRuntime(model, settings);
        Check(second->Held() == 5 && second->Next(kText.data() + 5, 2, 5, scores) && second->Held() == 7,
              "a second runtime continues the first one's text");
        Check(Apart(scores, ModelScores(model, {kText.begin(), kText.begin() + 7})) <= kNear, "with the model's scores");
        second->Clear();
    }

    // Fewer scores, when asked
    {
        cyxwiz::LayerRuntimeSettings settings;
        settings.score_count = 4;
        const auto runtime = cyxwiz::MakeLayerRuntime(model, settings);
        Check(runtime->Next(kText.data(), 3, 0, scores) && scores.size() == 4, "the first four scores");
        std::vector<float> all = ModelScores(model, {kText.begin(), kText.begin() + 3});
        all.resize(4);
        Check(Apart(scores, all) <= kNear, "they are the model's first four");
        runtime->Clear();
    }

    // What it refuses
    {
        const auto runtime = cyxwiz::MakeLayerRuntime(model);
        const auto refused = [&](const int64_t* tokens, size_t count, size_t at) {
            try {
                runtime->Next(tokens, count, at, scores);
            } catch (const std::invalid_argument&) {
                return true;
            }
            return false;
        };
        Check(refused(kText.data(), 0, 0) && refused(nullptr, 1, 0), "no token is refused");
        Check(refused(kText.data(), 1, 1), "a position after what it holds is refused");
        Check(runtime->Next(kText.data(), 2, 0, scores) && refused(kText.data(), 1, 3) && runtime->Held() == 2,
              "a refused call changes nothing");
        runtime->Clear();
    }
}

void TestLayersWithoutCache() {
    bool fail = false;
    cyxwiz::SequentialModel model;
    model.Add<PlainModule>(&fail);
    cyxwiz::LayerRuntimeSettings settings;
    settings.tokens_at_once = 2;                // no cache: no parts
    settings.held = {1, 2, 3};                  // and nothing to continue
    const auto runtime = cyxwiz::MakeLayerRuntime(model, settings);
    Check(!runtime->Facts().keeps_positions && runtime->Held() == 0, "a model without a cache says so");
    std::vector<float> scores;
    size_t asked = 0;
    Check(runtime->Next(kText.data(), 5, 0, scores, [&] { ++asked; return true; }) && asked == 0, "it reads a text at once");
    Check(scores.size() == kVocab && scores[9] == 1.0f && scores[kVocab - 1] == 5.0f, "the scores after the fifth token");
    Check(runtime->Next(kText.data() + 5, 1, 5, scores) && scores[3] == 1.0f && scores[kVocab - 1] == 6.0f && runtime->Held() == 6,
          "one more token: the whole text again");
    Check(runtime->Next(kText.data(), 1, 2, scores) && scores[1] == 1.0f && scores[kVocab - 1] == 3.0f && runtime->Held() == 3,
          "a text that changes in its middle");

    // A layer that fails: its words reach the caller, and nothing is held
    fail = true;
    std::string words;
    try {
        runtime->Next(kText.data(), 1, 3, scores);
    } catch (const std::runtime_error& reason) {
        words = reason.what();
    }
    Check(words == "the layer failed" && runtime->Held() == 0, "after an error nothing is held: " + words);
    fail = false;
    Check(runtime->Next(kText.data(), 2, 0, scores) && scores[kVocab - 1] == 2.0f, "and the next text is read");
}

// How much the layers read for a reply: each token once with a cache, and a text that goes on is not read again
void TestWorkForAReply() {
    using Calls = std::vector<size_t>;
    Calls calls;
    cyxwiz::SequentialModel model;
    model.Add<CountingModule>(&calls);
    const auto reply = [&](const std::vector<int64_t>& prompt, const cyxwiz::LanguageModelGenerationConfig& config) {
        calls.clear();
        return cyxwiz::GenerateTokenIdsWithReport(model, prompt, config, 1);
    };
    const auto said = [&](const std::string& what) {
        std::string text = what + ": the layers read";
        for (const size_t count : calls) text += " " + std::to_string(count);
        return text;
    };
    cyxwiz::LanguageModelGenerationConfig config;
    config.max_new_tokens = 5;
    Check(reply({1, 4, 7}, config).new_token_ids == std::vector<int64_t>({8, 9, 10, 0, 1}) && calls == Calls({3, 1, 1, 1, 1}),
          said("the prompt once, then one token for each new one"));
    config.prompt_tokens_at_once = 2;
    reply({1, 4, 7, 2, 9}, config);
    Check(calls == Calls({2, 2, 1, 1, 1, 1, 1}), said("a prompt in parts of two"));
    config.prompt_tokens_at_once = 128;

    config.use_kv_cache = false;
    reply({1, 4, 7}, config);
    Check(calls == Calls({3, 4, 5, 6, 7}), said("without the cache the whole text every time"));
    config.use_kv_cache = true;

    // The next turn of a chat: what the layers hold is not read again
    std::vector<int64_t> held;
    config.reuse_cache = &held;
    std::vector<int64_t> text = {1, 4, 7};
    const auto first = reply(text, config);
    text.insert(text.end(), first.new_token_ids.begin(), first.new_token_ids.end());
    text.push_back(2);
    const auto second = reply(text, config);
    Check(second.reused_cache_tokens == 7 && calls == Calls({2, 1, 1, 1, 1}), said("the next turn reads only what is new"));
    // A turn that does not start as the last one did is read from its start
    reply({5, 5, 5, 5}, config);
    Check(calls == Calls({4, 1, 1, 1, 1}), said("another text is read from its start"));
    config.reuse_cache = nullptr;
    model.ResetIncrementalState();

    // Beam search reads every beam whole
    config.num_beams = 2;
    config.max_new_tokens = 2;
    reply({1, 4, 7}, config);
    Check(!calls.empty() && calls.front() == 3 && *std::min_element(calls.begin(), calls.end()) == 3 &&
              *std::max_element(calls.begin(), calls.end()) == 4,
          said("beam search reads each beam whole"));
}

// With a cache: what a failure, a cancel and a changed text do to the layers, through either way of making a runtime
void TestCacheIsEmptied() {
    using Calls = std::vector<size_t>;
    Calls calls;
    auto model = std::make_shared<cyxwiz::SequentialModel>();
    model->Add<CountingModule>(&calls);
    auto& layer = *dynamic_cast<CountingModule*>(model->GetModule(0));
    cyxwiz::SequentialExecutableModel wrapped(model);
    std::vector<float> scores;
    for (const bool through_wrapper : {false, true}) {
        const std::string way = through_wrapper ? "any executable model: " : "a layer stack: ";
        cyxwiz::LayerRuntimeSettings settings;
        settings.tokens_at_once = 3;
        const auto runtime = through_wrapper ? cyxwiz::MakeLayerRuntime(static_cast<cyxwiz::IExecutableModel&>(wrapped), settings)
                                             : cyxwiz::MakeLayerRuntime(*model, settings);
        Check(runtime->Facts().keeps_positions, way + "it keeps positions");

        // A text that changes in its middle is read again from its start, once
        Check(runtime->Next(kText.data(), 8, 0, scores), way + "eight tokens");
        calls.clear();
        Check(runtime->Next(kText.data(), 2, 3, scores) && runtime->Held() == 5 && calls == Calls({3, 2}),
              way + "a text changed at position 3 is read again from its start, in parts");
        calls.clear();
        Check(runtime->Next(kText.data(), 1, 5, scores) && calls == Calls({1}), way + "and goes on with one token");

        // A layer that fails: the layers' cache is emptied, and nothing is held
        size_t resets = layer.resets;
        layer.fail = true;
        bool threw = false;
        try {
            runtime->Next(kText.data(), 1, 6, scores);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        layer.fail = false;
        Check(threw && runtime->Held() == 0 && layer.resets > resets, way + "after a failure the layers hold nothing");

        // Cancelled between two parts: the same
        Check(runtime->Next(kText.data(), 2, 0, scores), way + "two tokens");
        resets = layer.resets;
        Check(!runtime->Next(kText.data(), 7, 2, scores, [] { return true; }) && runtime->Held() == 0 && layer.resets > resets,
              way + "after a cancel the layers hold nothing");

        // A cancel callback that throws is a failure like any other
        threw = false;
        resets = layer.resets;
        try {
            runtime->Next(kText.data(), 7, 0, scores, []() -> bool { throw std::runtime_error("stop"); });
        } catch (const std::runtime_error&) {
            threw = true;
        }
        Check(threw && runtime->Held() == 0 && layer.resets > resets, way + "a cancel that throws leaves nothing held");
    }

    // More scores asked for than there are: all of them
    cyxwiz::LayerRuntimeSettings many;
    many.score_count = kVocab + 5;
    const auto runtime = cyxwiz::MakeLayerRuntime(*model, many);
    Check(runtime->Next(kText.data(), 2, 0, scores) && scores.size() == kVocab, "no more scores than the model has");
    runtime->Clear();
}

}  // namespace

void TestTextRuntime() {
    TestCachedLayers();
    TestLayersWithoutCache();
    TestWorkForAReply();
    TestCacheIsEmptied();
    std::cout << "Text runtime: the model's layers give the model's scores\n";
}
