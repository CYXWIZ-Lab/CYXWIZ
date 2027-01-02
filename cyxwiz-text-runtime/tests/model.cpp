#include "model.h"

#include "checks.h"

Target g_target;

cyxwiz_text_runtime_options Options(uint64_t positions, uint64_t longest_part, uint32_t threads) {
    cyxwiz_text_runtime_options options = {};
    options.struct_bytes = sizeof(options);
    options.positions = positions;
    options.longest_part = longest_part;
    options.threads = threads;
    options.device = g_target.device;
    return options;
}

bool Counted(const Said& said) {
    if (!g_target.card) return said.status == CYXWIZ_TEXT_RUNTIME_OK;
    return said.status == CYXWIZ_TEXT_RUNTIME_REFUSED && said.words.find(" takes in one piece") != std::string::npos;
}

Weights FillWeights(const cyxwiz::text_runtime::Plan& plan, uint64_t seed, const std::map<std::string, Fill>& fills, const Fill& usual) {
    Weights weights;
    for (const cyxwiz::text_runtime::Weight& weight : plan.weights) {
        uint64_t count = 1;
        for (const uint64_t dimension : weight.shape) count *= dimension;
        const auto fill = fills.find(weight.name);
        weights[weight.name] = FillWeight(weight.name, seed, fill != fills.end() ? fill->second : usual, count);
    }
    return weights;
}

Said Model::Create(const std::string& plan, const cyxwiz_text_runtime_options& options) {
    file_.destroy(runtime_);
    char words[kWords] = {};
    const int status = file_.create(plan.data(), plan.size(), &options, &runtime_, words, sizeof(words));
    CHECK((status == CYXWIZ_TEXT_RUNTIME_OK) == (runtime_ != nullptr));
    return {status, words};
}

Said Model::Give(const std::string& name, const std::vector<uint64_t>& shape, const std::vector<float>& numbers) {
    char words[kWords] = {};
    const int status = file_.weight(runtime_, name.c_str(), shape.data(), static_cast<uint32_t>(shape.size()), CYXWIZ_TEXT_RUNTIME_FLOAT32,
                                    numbers.data(), numbers.size() * sizeof(float), words, sizeof(words));
    return {status, words};
}

Said Model::GiveAll(const cyxwiz::text_runtime::Plan& plan, const Weights& weights) {
    for (const cyxwiz::text_runtime::Weight& weight : plan.weights) {
        const Said said = Give(weight.name, weight.shape, weights.at(weight.name));
        if (said.status != CYXWIZ_TEXT_RUNTIME_OK) return said;
    }
    return {CYXWIZ_TEXT_RUNTIME_OK, {}};
}

Said Model::Ready() {
    char words[kWords] = {};
    const int status = file_.ready(runtime_, words, sizeof(words));
    return {status, words};
}

bool Model::Start(const std::string& plan, const Weights& weights, const cyxwiz_text_runtime_options& options) {
    const Said created = Create(plan, options);
    if (!CHECK_SAYING(created.status == CYXWIZ_TEXT_RUNTIME_OK, created.words)) return false;
    const Said given = GiveAll(cyxwiz::text_runtime::ReadPlan(plan), weights);
    if (!CHECK_SAYING(given.status == CYXWIZ_TEXT_RUNTIME_OK, given.words)) return false;
    const Said ready = Ready();
    return CHECK_SAYING(ready.status == CYXWIZ_TEXT_RUNTIME_OK, ready.words);
}

Said Model::Next(const std::vector<int64_t>& tokens, uint64_t at, std::vector<float>& scores, cyxwiz_text_runtime_cancel cancel, void* user) {
    scores.resize(static_cast<size_t>(Facts().score_width));
    char words[kWords] = {};
    const int status = file_.next(runtime_, tokens.data(), tokens.size(), at, scores.data(), scores.size(), cancel, user, words, sizeof(words));
    return {status, words};
}

cyxwiz_text_runtime_facts Model::Facts() const {
    cyxwiz_text_runtime_facts facts = {};
    facts.struct_bytes = sizeof(facts);
    CHECK(file_.facts_get(runtime_, &facts) == CYXWIZ_TEXT_RUNTIME_OK);
    return facts;
}
