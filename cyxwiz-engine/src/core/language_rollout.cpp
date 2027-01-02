#include "language_rollout_internal.h"
#include "algorithms/arrayfire_host_materialization.h"
#include "algorithms/arrayfire_indexed.h"
#include "algorithms/arrayfire_matmul.h"
#include "frozen_decoder.h"
#include "cyxwiz/portable_random.h"

#include <array>
#include <map>
#include <random>

namespace cyxwiz::rollout {
namespace {
using feedback::frozen::Check;
using feedback::frozen::Encoder;
using feedback::frozen::Identity;
using feedback::frozen::Ids;
using feedback::frozen::SelectDevice;

void Poll(const Hooks& h) {
    if (h.cancelled && h.cancelled()) throw std::runtime_error("Rollout stopped. Partial batch discarded.");
}
void Report(const Hooks& h, const std::string& msg, size_t done, size_t total) {
    Poll(h);
    if (h.progress) h.progress(msg, done, total);
}

// One frozen instance per distinct source. Calls on a shared instance are serialized,
// with the incremental cache closed before teacher forcing or reward scoring.
class Models {
    std::vector<std::pair<feedback::Decoder, std::unique_ptr<Encoder>>> loaded_;

public:
    Encoder& Load(const feedback::Decoder& d, const feedback::Hooks& hooks) {
        for (auto& [key, value] : loaded_)
            if (key.graph == d.graph && key.checkpoint == d.checkpoint && key.package == d.package &&
                key.project_root == d.project_root)
                return *value;
        loaded_.emplace_back(d, std::make_unique<Encoder>(d, hooks));
        return *loaded_.back().second;
    }
    void Recheck() const {
        for (const auto& [src, model] : loaded_)
            Check(Identity(src) == model->id, "Decoder changed during collection. Collect a fresh batch.");
    }
};

// Vocab by time. Skip the prompt rows before transferring or normalizing.
// The action at prompt length + j is predicted at prompt length + j - 1.
af::array LogP(const Tensor& logits, size_t length, size_t skip, const Snapshot& s, bool first) {
    const auto& shape = logits.Shape();
    Check(shape.size() == 3 && shape[0] == 1 && shape[1] == length && shape[2] == s.vocabulary &&
              logits.GetDataType() == DataType::Float32 && skip < length,
          "Expected FP32 causal logits [1, tokens, vocabulary].");
    const auto n = static_cast<dim_t>(s.vocabulary);
    const auto rows = af::moddims(logits.GetSemanticArray(), static_cast<dim_t>(length), n);
    af::array x = af::transpose(rows(af::seq(static_cast<double>(skip), af::end), af::span));
    for (auto id : s.blocked)
        x(static_cast<int>(id), af::span) = -1e30f;
    if (first) x(static_cast<int>(s.eos), 0) = -1e30f;
    auto centered = x - af::tile(af::max(x, 0), static_cast<unsigned>(n));
    af::array lp = centered - af::tile(af::log(af::sum(af::exp(centered), 0)), static_cast<unsigned>(n));
    lp.eval();
    return lp;
}

// Only the random scalar and the one selected ID cross the device boundary.
// Rank order matches Engine categorical sampling. Avoid retaining candidate lists.
uint32_t Draw(const af::array& logp, std::mt19937& rng) {
    af::array weights, order;
    SortWithIndex(weights, order, af::exp(logp), 0, false);
    const af::array cdf = af::accum(weights, 0);
    const float u = std::min(static_cast<float>(portable::Uniform01(rng)), std::nextafter(1.f, 0.f));
    const af::array target = af::tile(af::array(cdf(af::end)) * u, static_cast<unsigned>(weights.elements()));
    const af::array index = af::sum((cdf <= target).as(u32), 0);
    unsigned token;
    MaterializeArrayFireToHost(af::lookup(order, index, 0), &token, ArrayFireHostSyncCategory::OutputMaterialization,
                               "Rollout::NextToken", "arrayfire_scalar");
    return token;
}
af::array Replay(Encoder& m, const Ids& seq, size_t prompt, const Snapshot& s) {
    const auto n = seq.size() - 1;
    const auto y = m.loaded.model->Forward(Tensor({1, n}, seq.data(), DataType::Int64));
    return LogP(y, n, prompt - 1, s, true);
}

struct CacheReset {
    SequentialModel* model;
    ~CacheReset() {
        if (model) model->ResetIncrementalState();
    }
};
Answer Generate(Encoder& policy, Encoder& reference, Encoder& reward, const af::array& head,
                const Snapshot& s, const Ids& prompt, uint32_t seed, const Hooks& hooks) {
    Answer answer;
    answer.seed = seed;
    std::mt19937 rng(seed);
    Ids seq(prompt);
    const size_t budget = std::min(size_t(s.max_tokens), s.context - prompt.size());
    const auto vocab = static_cast<dim_t>(s.vocabulary);
    af::array sampled = af::constant(0, vocab, static_cast<dim_t>(budget), f32);
    std::vector<unsigned> offsets;
    const bool cache = policy.layers->SupportsIncrementalDecoding();
    {
        CacheReset reset{cache ? policy.layers : nullptr};
        for (size_t j = 0; j < budget; j++) {
            Poll(hooks);
            const size_t fed = cache && j ? 1 : seq.size();
            Tensor input({1, fed}, seq.data() + seq.size() - fed, DataType::Int64);
            const auto y = cache ? policy.layers->ForwardIncremental(input, seq.size() - fed)
                                 : policy.layers->Forward(input);
            auto lp = LogP(y, fed, fed - 1, s, j == 0);
            auto id = Draw(lp, rng);
            Check(id < s.vocabulary && !(j == 0 && id == s.eos) &&
                      std::find(s.blocked.begin(), s.blocked.end(), id) == s.blocked.end(),
                  "Invalid categorical draw. Verify logits and tokenizer.");
            sampled(af::span, static_cast<int>(j)) = lp;
            offsets.push_back(static_cast<unsigned>(j * s.vocabulary + id));
            seq.push_back(id);
            if (id == s.eos) break;
        }
    }
    const bool eos = seq.back() == s.eos;
    answer.stop = eos ? Stop::Eos : budget < size_t(s.max_tokens) ? Stop::Context : Stop::Limit;
    Ids content(seq.begin() + prompt.size(), seq.end() - int(eos));
    answer.text = policy.loaded.tokenizer->Decode(content);
    Poll(hooks);
    auto current = Replay(policy, seq, prompt.size(), s);
    Poll(hooks);
    auto ref = &policy == &reference ? current : Replay(reference, seq, prompt.size(), s);
    const auto n = static_cast<dim_t>(offsets.size());
    const af::array old = sampled(af::span, af::seq(0, static_cast<double>(n - 1)));
    const af::array idx(n, offsets.data());
    auto gather = [&](const af::array& values) { return af::lookup(af::flat(values), idx, 0); };
    auto replayKl = af::max(af::sum(af::exp(old) * (old - current), 0), 1);
    auto referenceKl = af::mean(af::sum(af::exp(current) * (current - ref), 0), 1);
    Poll(hooks);
    auto h = reward.Feature(prompt, content);
    Check(h.elements() == head.elements(), "Reward scorer width differs from the decoder.");
    const auto score = DeviceMatMulTN(h, head);
    const auto selected = af::join(0, gather(old), gather(current), gather(ref));
    const auto stats = af::join(0, af::flat(score), af::flat(replayKl), af::flat(referenceKl));
    std::vector<float> data(offsets.size() * 3 + 3);
    {
        const auto packed = af::join(0, selected, stats);
        Check(packed.type() == f32 && packed.elements() == static_cast<dim_t>(data.size()),
              "Unexpected rollout diagnostic dimensions.");
        MaterializeArrayFireToHost(packed, data.data(), ArrayFireHostSyncCategory::OutputMaterialization,
                                   "Rollout::SelectedActions", "arrayfire_column_major");
    }
    answer.reward = data[3 * n];
    answer.replay_kl = data[3 * n + 1];
    answer.reference_kl = data[3 * n + 2];
    answer.actions.reserve(offsets.size());
    for (size_t j = 0; j < offsets.size(); ++j)
        answer.actions.push_back(
            {static_cast<uint32_t>(seq[prompt.size() + j]), data[j], data[n + j], data[2 * n + j]});
    return answer;
}

void Compatible(const Encoder& p, const Encoder& m) {
    const auto& a = *p.loaded.tokenizer;
    const auto& b = *m.loaded.tokenizer;
    Check(a.Sha256() == b.Sha256() && a.VocabularySize() == b.VocabularySize() && a.Kind() == b.Kind() &&
              a.EosId() == b.EosId() && a.PadId() == b.PadId() && a.UnkId() == b.UnkId() &&
              a.BosId() == b.BosId(),
          "Policy, reference and reward tokenizers must match.");
}
} // namespace

// Defined beside serialization, to bind exactly the inputs consumed.
std::string Seal(const Batch&);
Result Collect(const Request& r, const Hooks& h) {
    Poll(h);
    return Collect(r, ReadPrompts(feedback::Read(r.prompts)), h);
}
static Result CollectImpl(const Request& r, const std::vector<Prompt>& prompts, const Hooks& h,
                          Models& models, Encoder* current, const std::string& version) {
    Check(!prompts.empty() && prompts.size() <= 10000 && r.per_group >= 1 && r.per_group <= 64 &&
              r.max_tokens >= 1 && r.max_tokens <= 8192,
          "Use 1–10,000 prompts, 1–64 answers and 1–8,192 tokens.");
    const size_t total = prompts.size() * r.per_group;
    Check(total <= 65536 && total <= 1048576u / size_t(r.max_tokens),
          "Batch exceeds 65,536 responses or 1,048,576 actions.");
    Report(h, "Checking frozen scorer", 0, total);
    const auto ctx = SelectDevice();
    ScopedActiveExecutionDeviceContext active;
    ScopedExecutionDeviceContext scope(ctx);
    auto result = std::make_shared<Batch>();
    auto& s = result->snapshot;
    auto bytes = feedback::Read(r.scorer);
    const auto scorer = feedback::Restore(bytes);
    s.scorer = feedback::Digest(bytes);
    const feedback::Hooks hooks{h.cancelled, [&](const std::string& msg) { Report(h, msg, 0, total); }, {}};
    auto& policy = current ? *current : models.Load(r.policy, hooks);
    auto& ref = models.Load(r.reference, hooks);
    auto& reward = models.Load(r.reward, hooks);
    reward.Match(scorer);
    Compatible(policy, ref);
    Compatible(policy, reward);
    result->tokenizer = policy.loaded.tokenizer;
    auto& tokenizer = *policy.loaded.tokenizer;
    s.policy = current ? version : policy.id;
    s.reference = ref.id;
    s.reward_decoder = reward.id;
    s.tokenizer = tokenizer.Sha256();
    s.format = scorer.format;
    s.route = ctx.route_identity;
    s.seed = r.seed;
    s.per_group = r.per_group;
    s.max_tokens = r.max_tokens;
    s.eos = tokenizer.EosId();
    s.pad = tokenizer.PadId();
    s.vocabulary = tokenizer.VocabularySize();
    for (auto id : {s.pad, tokenizer.UnkId(), tokenizer.BosId()}) {
        if (id < 0 || id == s.eos) continue;
        Check(static_cast<size_t>(id) < s.vocabulary, "Invalid special token.");
        if (std::find(s.blocked.begin(), s.blocked.end(), id) == s.blocked.end()) s.blocked.push_back(id);
    }
    Check(s.vocabulary > s.blocked.size() + 1 && s.vocabulary <= 1048576,
          "Invalid or unsupported vocabulary size.");
    // Reserve the scorer's EOS even if the sampler never emits one.
    s.context = static_cast<size_t>(std::min(
        {policy.loaded.settings.context, ref.loaded.settings.context, reward.loaded.settings.context - 1}));
    af::array head(static_cast<dim_t>(scorer.weights.size()), scorer.weights.data());
    std::set<std::string> ids, encoded;
    Sha256Hasher hash;
    std::string error;
    size_t textBytes = 0, tokens = 0;
    for (const auto& p : prompts) {
        Poll(h);
        Check(!p.id.empty() && !p.text.empty() && p.format == s.format && ids.insert(p.id).second,
              "Use unique prompt IDs and the frozen scorer's template version.");
        Group g;
        g.id = p.id;
        g.prompt = p.text;
        g.prompt_ids = policy.Encode(p.text);
        Check(g.prompt_ids.size() < s.context, "No response space for prompt " + p.id);
        auto steps = std::min(size_t(s.max_tokens), s.context - g.prompt_ids.size());
        Check(steps <= 16777216u / s.vocabulary && (steps + g.prompt_ids.size()) <= 67108864u / s.vocabulary,
              "Sequence exceeds the per-response verification budget. Shorten the prompt or response.");
        tokens += g.prompt_ids.size();
        Check(tokens <= 1048576, "Prompt token budget exceeded.");
        auto key = feedback::Digest(nlohmann::json(g.prompt_ids).dump());
        Check(encoded.insert(key).second, "Duplicate tokenized prompt. Use answers per prompt for groups.");
        Check(hash.Update(nlohmann::json::array({p.id, p.text, p.format, key}).dump(), error),
              "Cannot fingerprint prompts.");
        result->groups.push_back(std::move(g));
    }
    Check(hash.Finish(s.prompt_set, error), "Cannot fingerprint prompts.");
    size_t done = 0;
    for (size_t i = 0; i < result->groups.size(); i++) {
        auto& g = result->groups[i];
        g.answers.reserve(r.per_group);
        for (int k = 0; k < r.per_group; ++k) {
            Report(h, "Sampling and checking " + g.id, done, total);
            auto answer = Generate(policy, ref, reward, head, s, g.prompt_ids, StreamSeed(s.seed, i, k), h);
            textBytes += answer.text.size();
            Check(textBytes <= 32u * 1024 * 1024, "Decoded preview exceeds 32 MiB.");
            g.answers.push_back(std::move(answer));
            ++done;
        }
    }
    Report(h, "Verifying batch", done, total);
    models.Recheck();
    Check(feedback::frozen::FileId(r.scorer) == s.scorer, "Reward artifact changed. Collect again.");
    result->seal = Seal(*result);
    result->metrics = Validate(*result, s.policy);
    Poll(h);
    return result;
}
Result Collect(const Request& r, const std::vector<Prompt>& prompts, const Hooks& h) {
    Models models;
    return CollectImpl(r, prompts, h, models, nullptr, {});
}
Collector MakeCollector(Request r, const Batch& first) {
    std::vector<Prompt> prompts;
    for (auto& g : first.groups)
        prompts.push_back({g.id, g.prompt, first.snapshot.format});
    return MakeCollector(std::move(r), std::move(prompts));
}
Collector MakeCollector(Request r, std::vector<Prompt> prompts) {
    return [r = std::move(r), prompts = std::move(prompts), models = std::make_shared<Models>()](
               Encoder& current, const std::string& version, uint32_t seed, const Hooks& h) mutable {
        r.seed = seed;
        return CollectImpl(r, prompts, h, *models, &current, version);
    };
}
void CheckSources(const Batch& b, const Request& r, const std::string& path) {
    const auto& s = b.snapshot;
    // Hash each distinct checkpoint once per export even when it serves several roles.
    std::map<std::array<std::string, 3>, std::string> identities;
    auto version = [&](const feedback::Decoder& d) -> const std::string& {
        auto [it, inserted] = identities.try_emplace(std::array{d.graph, d.checkpoint, d.package});
        if (inserted) it->second = Identity(d);
        return it->second;
    };
    Check(r.per_group == s.per_group && r.seed == s.seed && r.max_tokens == s.max_tokens &&
              version(r.reference) == s.reference && version(r.reward) == s.reward_decoder &&
              feedback::frozen::FileId(r.scorer) == s.scorer,
          "The rollout sources changed. Collect a new batch.");
    if (!r.prompts.empty()) {
        const auto p = ReadPrompts(feedback::Read(r.prompts));
        Check(p.size() == b.groups.size(), "Prompt dataset changed.");
        for (size_t i = 0; i < p.size(); ++i)
            Check(p[i].id == b.groups[i].id && p[i].text == b.groups[i].prompt && p[i].format == s.format,
                  "Prompt dataset changed.");
    }
    // A new file in a checkpoint may shadow a missing tokenizer or manifest. Check
    // the destination even if it does not exist yet. Also reject hard-link aliases.
    const bool exists = std::filesystem::exists(path);
    auto safe = [&](const std::string& input) {
        if (exists && !input.empty() && std::filesystem::exists(input))
            Check(!std::filesystem::equivalent(input, path), "Choose a separate export file.");
    };
    safe(r.prompts);
    safe(r.scorer);
    for (const auto* model : {&r.policy, &r.reference, &r.reward}) {
        safe(model->graph);
        safe(model->package);
        if (!model->checkpoint.empty()) {
            auto rel = std::filesystem::relative(path, model->checkpoint);
            Check(rel.empty() || *rel.begin() == "..", "Export outside checkpoint folders.");
        }
    }
    Check(version(r.policy) == s.policy, "Stale policy. Collect a fresh batch.");
}
void ExportFile(const Batch& b, const Request& r, const std::string& path) {
    CheckSources(b, r, path);
    feedback::Write(path, Export(b, b.snapshot.policy));
}
} // namespace cyxwiz::rollout
