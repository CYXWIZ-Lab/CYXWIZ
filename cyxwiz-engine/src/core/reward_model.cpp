#include "frozen_decoder.h"
#include "algorithms/arrayfire_host_materialization.h"
#include "algorithms/arrayfire_matmul.h"
#include "reward_fit.h"

namespace cyxwiz::feedback {
namespace {
using namespace frozen;
using Json = nlohmann::json;
using detail::Features;
struct Dataset {
    std::array<Features, 3> sets;
    std::string id;
};

// Cache signed feature differences, never token logits or two graphs per pair.
// Preflight the tokenized groups before any update, including sealed test IDs.
Dataset Prepare(const Encoder& enc, const Pairs& pairs, bool test, const Hooks& hooks) {
    const auto summary = Describe(pairs);
    Check(summary.Blocker().empty(), summary.Blocker());
    Dataset out;
    std::array<std::vector<float>, 3> lengths;
    std::map<std::string, Split> seen;
    std::set<std::string> comparisons;
    Sha256Hasher hash;
    std::string error;
    size_t index = 0, width = 0;
    for (const auto& p : pairs) {
        Poll(hooks);
        ++index;
        const auto vote = Decision(p);
        if (vote != Choice::First && vote != Choice::Second) continue;
        if (index == 1 || index % 16 == 0)
            Status(hooks, "Encoding pair " + std::to_string(index) + " of " + std::to_string(pairs.size()));
        try {
            Check(p.format == pairs.front().format, "Mixed template versions.");
            const auto prompt = enc.Encode(p.prompt);
            const auto prompt_key = Digest(Json(prompt).dump());
            Check(seen.emplace(prompt_key, p.split).first->second == p.split, "Tokenized prompt crosses splits.");
            const auto a = enc.Encode(vote == Choice::First ? p.first : p.second);
            const auto b = enc.Encode(vote == Choice::First ? p.second : p.first);
            Check(a != b, "Answers are identical after tokenization.");
            Check(prompt.size() + std::max(a.size(), b.size()) + 1 <=
                      static_cast<size_t>(enc.loaded.settings.context),
                  "Prompt + response + EOS exceeds context. Shorten the pair.");
            const auto key = Digest(Json::array({prompt_key, std::min(a, b), std::max(a, b)}).dump());
            Check(comparisons.insert(key).second, "Repeated tokenized comparison.");
            Check(hash.Update(
                      Json::array({p.id, p.prompt_id, p.source, p.format, Label(p.split), key, a < b}).dump(),
                      error),
                  "Cannot fingerprint comparisons.");
            if ((p.split == Split::Test) != test) continue;
            const auto part = static_cast<size_t>(p.split);
            auto& f = out.sets[part];
            const auto first = enc.Feature(prompt, a);
            const auto second = enc.Feature(prompt, b);
            if (!width) width = static_cast<size_t>(first.elements());
            Check(width == static_cast<size_t>(first.elements()) && first.dims() == second.dims(),
                  "Hidden width changed between answers.");
            if (!f.count) {
                const size_t columns = test ? summary.ranked[2] : summary.ranked[0] + summary.ranked[1];
                Check(width <= 128u * 1024u * 1024u / columns,
                      "Feature cache exceeds 512 MiB. Use a smaller split.");
                f.x = af::constant(0, static_cast<dim_t>(width), static_cast<dim_t>(summary.ranked[part]), f32);
            }
            f.x(af::span, f.count++) = first - second;
            lengths[part].push_back(a.size() == b.size() ? 0.f : a.size() > b.size() ? 1.f : -1.f);
        } catch (const std::exception& e) {
            throw std::runtime_error("Pair " + p.id + " - " + e.what());
        }
    }
    for (size_t i = 0; i < out.sets.size(); ++i) {
        auto& f = out.sets[i];
        if (f.count) f.length = af::array(f.count, lengths[i].data());
    }
    Check(hash.Finish(out.id, error), "Cannot finish comparison fingerprint.");
    return out;
}
af::array Margins(const Features& f, const af::array& w) {
    Check(f.x.dims(0) == w.elements(), "Scorer has the wrong hidden width.");
    return DeviceMatMulTN(f.x, w);
}
af::array Totals(const Features& f, const af::array& m) {
    const auto loss = af::max(-m, 0.0) + af::log1p(af::exp(-af::abs(m)));
    const auto scores = af::join(0, af::sum(loss, 0), af::sum(m, 0), af::sum((m > 0).as(f32), 0));
    const auto lengths = af::join(0, af::sum((m == 0).as(f32), 0), af::sum(af::abs(f.length), 0),
                                  af::sum((f.length * m > 0).as(f32), 0));
    return af::join(0, scores, lengths);
}
Metrics Report(int count, const float* t) {
    Check(count > 0 && std::isfinite(t[0]) && std::isfinite(t[1]),
          "Non-finite reward metrics. Check the inputs and step size.");
    return {count, int(t[2]), int(t[3]), int(t[4]), int(t[5]), double(t[0]) / count, double(t[1]) / count};
}
} // namespace

Scorer Train(const Decoder& source, const Pairs& pairs, const Options& options, const Hooks& hooks) {
    Check(options.epochs > 0 && options.epochs <= 10000 && options.rate > 0 && options.rate <= 1,
          "Use 1 to 10,000 epochs and a positive learning rate up to 1.");
    const auto context = SelectDevice();
    ScopedActiveExecutionDeviceContext active;
    ScopedExecutionDeviceContext scope(context);
    const Encoder encoder(source, hooks);
    auto data = Prepare(encoder, pairs, false, hooks);
    const auto& t = data.sets[0];
    const auto& v = data.sets[1];
    Scorer s;
    s.options = options;
    s.format = pairs.front().format;
    s.decoder_id = encoder.id;
    s.tokenizer_id = encoder.loaded.tokenizer->Sha256();
    s.dataset_id = data.id;
    s.device = context.route_identity + " " + context.device_name;
    detail::Fit(t, v, s, hooks);
    Check(s.best.train.ties < s.best.train.count,
          "The decoder gave no ranking signal. Use a contextual decoder or check the comparisons.");
    return s;
}

void detail::Fit(const Features& t, const Features& v, Scorer& s, const Hooks& hooks) {
    const auto& options = s.options;
    Check(t.count > 0 && v.count > 0 && t.x.dims(1) == t.count && v.x.dims(1) == v.count &&
              t.x.dims(0) == v.x.dims(0) && t.length.elements() == t.count && v.length.elements() == v.count,
          "Incompatible reward features.");
    af::array w = af::constant(0, t.x.dims(0), f32), best;
    // The zero head has zero initial margins. Reuse each post-update
    // training prediction for the next gradient rather than issuing a second GEMV.
    af::array m = af::constant(0, t.count, f32);
    Status(hooks, "Fitting the scalar head on " + s.device);
    for (int i = 1; i <= options.epochs; ++i) {
        Poll(hooks);
        const auto z = af::exp(-af::abs(m));
        const auto factor = af::select(m >= 0, z, af::constant(1, m.dims(), f32)) / (1.f + z);
        w = w + (options.rate / static_cast<float>(t.count)) * DeviceMatMul(t.x, factor);
        w.eval();
        // A single bounded UI reporting transfer per epoch, including validation.
        float totals[12];
        m = Margins(t, w);
        MaterializeArrayFireToHost(af::join(0, Totals(t, m), Totals(v, Margins(v, w))), totals,
                                   ArrayFireHostSyncCategory::MetricScalarReadback, "RewardModel::Fit",
                                   "arrayfire_aggregate_vector");
        Epoch epoch{Report(t.count, totals), Report(v.count, totals + 6)};
        if (!s.epoch || epoch.validation.loss < s.best.validation.loss) {
            s.epoch = i;
            s.best = epoch;
            best = w;
        }
        if (hooks.epoch) hooks.epoch(epoch);
    }
    Poll(hooks);
    s.weights.resize(static_cast<size_t>(best.elements()));
    MaterializeArrayFireToHost(best, s.weights.data(), ArrayFireHostSyncCategory::CheckpointOutput,
                               "RewardModel::Checkpoint", "arrayfire_column_major");
}

Metrics Evaluate(const Decoder& source, const Pairs& pairs, const Scorer& s, const Hooks& hooks) {
    const auto context = SelectDevice();
    ScopedActiveExecutionDeviceContext active;
    ScopedExecutionDeviceContext scope(context);
    const Encoder encoder(source, hooks);
    encoder.Match(s);
    const auto data = Prepare(encoder, pairs, true, hooks);
    Check(data.id == s.dataset_id && !s.weights.empty(), "Rankings changed. Fit a new scorer.");
    Poll(hooks);
    const auto& f = data.sets[2];
    float result[6];
    const auto totals = Totals(f, Margins(f, af::array(s.weights.size(), s.weights.data())));
    MaterializeArrayFireToHost(totals, result, ArrayFireHostSyncCategory::MetricScalarReadback,
                               "RewardModel::Evaluate", "arrayfire_aggregate_vector");
    return Report(f.count, result);
}

float Score(const Decoder& source, const Scorer& s, const std::string& prompt, const std::string& answer) {
    const auto context = SelectDevice();
    ScopedActiveExecutionDeviceContext active;
    ScopedExecutionDeviceContext scope(context);
    const Encoder encoder(source, {});
    encoder.Match(s);
    const auto h = encoder.Feature(encoder.Encode(prompt), encoder.Encode(answer));
    Check(static_cast<size_t>(h.elements()) == s.weights.size(), "Wrong scorer width.");
    float result;
    MaterializeArrayFireToHost(DeviceMatMulTN(h, af::array(s.weights.size(), s.weights.data())), &result,
                               ArrayFireHostSyncCategory::MetricScalarReadback, "RewardModel::Score",
                               "arrayfire_scalar");
    Check(std::isfinite(result), "Non-finite reward.");
    return result;
}

namespace {
void Validate(const Scorer& s) {
    Check(s.decoder_id.size() == 64 && s.dataset_id.size() == 64 && s.tokenizer_id.size() == 64 &&
              !s.format.empty() && !s.weights.empty() && s.weights.size() <= 1048576 &&
              std::all_of(s.weights.begin(), s.weights.end(), [](float w) { return std::isfinite(w); }) &&
              s.epoch > 0 && s.options.epochs >= s.epoch && s.options.epochs <= 10000 && s.options.rate > 0 &&
              s.options.rate <= 1,
          "Invalid reward head or provenance.");
    for (auto m : {s.best.train, s.best.validation, s.test}) {
        Check(m.count > 0 && m.wins >= 0 && m.wins <= m.count && m.ties >= 0 && m.ties <= m.count - m.wins &&
                  m.unequal >= 0 && m.unequal <= m.count && m.longer >= 0 && m.longer <= m.unequal &&
                  std::isfinite(m.loss) && m.loss >= 0 && std::isfinite(m.margin),
              "Evaluate the selected checkpoint before freezing it.");
    }
}
Json SaveMetrics(const Metrics& m) {
    return {{"count", m.count},   {"wins", m.wins}, {"ties", m.ties},    {"unequal", m.unequal},
            {"longer", m.longer}, {"loss", m.loss}, {"margin", m.margin}};
}
Metrics ReadMetrics(const Json& j) {
    return {j.at("count").get<int>(),    j.at("wins").get<int>(),   j.at("ties").get<int>(),
            j.at("unequal").get<int>(),  j.at("longer").get<int>(), j.at("loss").get<double>(),
            j.at("margin").get<double>()};
}
} // namespace

std::string Freeze(const Scorer& s) {
    Validate(s);
    Json payload = {{"schema", "cyxwiz.reward.v1"},
                    {"pooling", "final-eos"},
                    {"objective", "pairwise-logistic"},
                    {"decoder", s.decoder_id},
                    {"tokenizer", s.tokenizer_id},
                    {"comparisons", s.dataset_id},
                    {"template", s.format},
                    {"device", s.device},
                    {"epoch", s.epoch},
                    {"epochs", s.options.epochs},
                    {"rate", s.options.rate},
                    {"weights", s.weights},
                    {"train", SaveMetrics(s.best.train)},
                    {"validation", SaveMetrics(s.best.validation)},
                    {"test", SaveMetrics(s.test)}};
    return Json{{"payload", payload}, {"sha256", Digest(payload.dump())}}.dump(2);
}
Scorer Restore(const std::string& text) {
    const auto doc = Json::parse(text);
    const auto& j = doc.at("payload");
    Check(doc.at("sha256") == Digest(j.dump()) && j.at("schema") == "cyxwiz.reward.v1" &&
              j.at("pooling") == "final-eos" && j.at("objective") == "pairwise-logistic",
          "Damaged or unsupported reward scorer.");
    Scorer s;
    j.at("decoder").get_to(s.decoder_id);
    j.at("tokenizer").get_to(s.tokenizer_id);
    j.at("comparisons").get_to(s.dataset_id);
    j.at("template").get_to(s.format);
    j.at("device").get_to(s.device);
    j.at("epoch").get_to(s.epoch);
    j.at("epochs").get_to(s.options.epochs);
    j.at("rate").get_to(s.options.rate);
    j.at("weights").get_to(s.weights);
    s.best = {ReadMetrics(j.at("train")), ReadMetrics(j.at("validation"))};
    s.test = ReadMetrics(j.at("test"));
    Validate(s);
    return s;
}

} // namespace cyxwiz::feedback
