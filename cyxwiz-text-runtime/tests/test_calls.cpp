// What a caller can do wrong with a runtime, and stopping.

#include "checks.h"
#include "model.h"
#include "sample_plans.h"
#include "tests.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace module = cyxwiz::text_runtime;

void Refused(const Said& said, const char* reason) {
    CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_REFUSED, said.words);
    CHECK_SAYING(said.words.find(reason) != std::string::npos, said.words);
}

void Fine(const Said& said) { CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_OK && said.words.empty(), said.words); }

}  // namespace

void TestWeights(const ModuleFile& file) {
    const module::Plan plan = module::ReadPlan(kFullPlan);
    const Weights weights = FillWeights(plan, 5, {}, {0.0, 0.5});
    Model model(file);
    Fine(model.Create(kFullPlan, Options(16)));
    const std::vector<float>& numbers = weights.at("a.k");  // [4, 8]

    Refused(model.Give("a.K", {4, 8}, numbers), "'a.K' is not in the plan");
    Refused(model.Give("", {4, 8}, numbers), "is not in the plan");
    Refused(model.Give("a.k", {8, 4}, numbers), "has the shape [8, 4]; the plan says [4, 8]");
    Refused(model.Give("a.k", {32}, numbers), "has the shape [32]; the plan says [4, 8]");
    Refused(model.Give("a.k", {4, 8, 1}, numbers), "has the shape [4, 8, 1]");
    Refused(model.Give("a.k", {4, 8, 1, 1, 1, 1}, numbers), "has the shape [4, 8, 1, 1] and more");
    Refused(model.Give("a.k", {}, numbers), "has no shape; the plan says [4, 8]");
    Refused(model.Give("a.k", {4, 8}, std::vector<float>(31, 0.0f)), "comes with 124 bytes; its shape [4, 8] has 128");
    Refused(model.Give("a.k", {4, 8}, std::vector<float>(33, 0.0f)), "comes with 132 bytes");
    char words[kWords] = {};
    const uint64_t shape[2] = {4, 8};
    CHECK(file.weight(model.Raw(), "a.k", shape, 2, 1, numbers.data(), 128, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK_SAYING(std::string(words).find("has the type 1") != std::string::npos, words);
    for (const float wrong : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()})
        for (const size_t place : {size_t{0}, size_t{17}, size_t{31}}) {
            std::vector<float> damaged = numbers;
            damaged[place] = wrong;
            Refused(model.Give("a.k", {4, 8}, damaged), ("not finite, number " + std::to_string(place)).c_str());
        }
    // None of these was kept: the weight is still missing, and is taken now
    Refused(model.Ready(), "'a.k' was not given, and 20 more");
    Fine(model.Give("a.k", {4, 8}, numbers));
    Refused(model.Give("a.k", {4, 8}, numbers), "was given before");
    // From an address no float would have
    std::vector<char> odd(1 + 4 * sizeof(float));
    std::memcpy(odd.data() + 1, weights.at("a.kb").data(), 4 * sizeof(float));
    const uint64_t four[1] = {4};
    CHECK(file.weight(model.Raw(), "a.kb", four, 1, 0, odd.data() + 1, 16, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_OK);
    for (const module::Weight& weight : plan.weights)
        if (weight.name != "a.k" && weight.name != "a.kb" && weight.name != "pos") Fine(model.Give(weight.name, weight.shape, weights.at(weight.name)));
    Refused(model.Ready(), "'pos' was not given.");
    std::vector<float> scores;
    Refused(model.Next({1}, 0, scores), "is not ready");
    Fine(model.Give("pos", {16, 8}, weights.at("pos")));
    Fine(model.Ready());
    Refused(model.Give("pos", {16, 8}, weights.at("pos")), "after the runtime was made ready");
    Fine(model.Next({1}, 0, scores));

    // The caller's numbers are copied: changing them afterwards changes nothing
    Weights mine = weights;
    Model first(file);
    CHECK(first.Start(kFullPlan, mine, Options(16)));
    for (auto& [name, own] : mine) std::fill(own.begin(), own.end(), 99.0f);
    std::vector<float> again;
    Fine(first.Next({1}, 0, again));
    CHECK(again == scores);
}

void TestNext(const ModuleFile& file) {
    const module::Plan plan = module::ReadPlan(kFullPlan);
    const Weights weights = FillWeights(plan, 6, {}, {0.0, 0.5});
    Model model(file);
    if (!CHECK(model.Start(kFullPlan, weights, Options(16, 5)))) return;
    std::vector<float> held_scores;
    Fine(model.Next({1, 2, 3, 4}, 0, held_scores));
    const uint64_t jobs = model.Facts().jobs;

    // Everything refused leaves the text and the scores as they were
    std::vector<float> scores(7, -5.0f);
    const std::vector<float> before = scores;
    const auto refused = [&](const std::vector<int64_t>& tokens, uint64_t at, const char* reason) {
        Refused(model.Next(tokens, at, scores), reason);
        CHECK(model.Held() == 4 && scores == before && model.Facts().jobs == jobs);
    };
    refused({}, 4, "No token was given");
    refused({1}, 5, "start at position 5, and 4 positions are held");
    refused({1}, UINT64_MAX, "positions are held");
    refused({7}, 4, "Token 7 at position 4 is outside the vocabulary of 7");
    refused({1, -1}, 4, "Token -1 at position 5 is outside the vocabulary");
    refused({1, 2, INT64_MIN}, 0, "Token -9223372036854775808 at position 2");
    refused({int64_t{1} << 32}, 4, "Token 4294967296 at position 4");
    refused(std::vector<int64_t>(13, 1), 4, "13 tokens from position 4 on do not fit the 16 positions");
    refused(std::vector<int64_t>(17, 1), 0, "do not fit the 16 positions");
    char words[kWords] = {};
    const int64_t token = 1;
    for (const uint64_t count : {uint64_t{0}, uint64_t{6}, uint64_t{8}}) {
        CHECK(file.next(model.Raw(), &token, 1, 4, scores.data(), count, nullptr, nullptr, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
        CHECK_SAYING(std::string(words).find("the model gives 7") != std::string::npos, words);
    }
    // A count no memory holds is not looked at token by token
    CHECK(file.next(model.Raw(), &token, UINT64_MAX, 4, scores.data(), 7, nullptr, nullptr, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED);
    CHECK(model.Held() == 4);

    // The text goes on as if nothing had happened
    std::vector<float> after;
    Fine(model.Next({5, 6}, 4, after));
    CHECK(model.Held() == 6);
    Model fresh(file);
    CHECK(fresh.Start(kFullPlan, weights, Options(16, 5)));
    std::vector<float> whole;
    Fine(fresh.Next({1, 2, 3, 4, 5, 6}, 0, whole));
    for (size_t i = 0; i < whole.size(); ++i) CHECK(std::abs(whole[i] - after[i]) < 1e-5f);

    // Full to the last position, then given anew
    Fine(model.Next(std::vector<int64_t>(10, 2), 6, after));
    CHECK(model.Held() == 16);
    Refused(model.Next({1}, 16, after), "do not fit the 16 positions");
    Fine(model.Next({1}, 15, after));
    CHECK(model.Held() == 16);
    Fine(model.Next({1}, 0, after));
    CHECK(model.Held() == 1);
}

void TestCancel(const ModuleFile& file) {
    struct Asked {
        int times = 0;
        int stop_at = 0;
        const ModuleFile* file = nullptr;
        cyxwiz_text_runtime* runtime = nullptr;
        uint64_t held = 0;
    };
    const auto ask = [](void* user) {
        auto* const asked = static_cast<Asked*>(user);
        ++asked->times;
        asked->held = asked->file->held(asked->runtime);
        return asked->times == asked->stop_at ? 1 : 0;
    };
    const module::Plan plan = module::ReadPlan(kFullPlan);
    const Weights weights = FillWeights(plan, 7, {}, {0.0, 0.5});
    Model model(file);
    if (!CHECK(model.Start(kFullPlan, weights, Options(16, 3)))) return;
    const std::vector<int64_t> text = {1, 2, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5};
    std::vector<float> wanted;
    Fine(model.Next(text, 0, wanted));

    for (int stop_at = 1; stop_at <= 3; ++stop_at) {
        Asked asked{0, stop_at, &file, model.Raw(), 0};
        const uint64_t jobs = model.Facts().jobs;
        std::vector<float> scores(7, -5.0f);
        const Said said = model.Next(text, 0, scores, ask, &asked);
        CHECK(said.status == CYXWIZ_TEXT_RUNTIME_CANCELLED);
        CHECK_SAYING(said.words.find("nothing is held") != std::string::npos, said.words);
        CHECK(asked.times == stop_at);
        CHECK(asked.held == static_cast<uint64_t>(3 * stop_at));  // the parts already read
        CHECK(model.Held() == 0);
        CHECK(model.Facts().jobs == jobs + static_cast<uint64_t>(stop_at));
        CHECK(scores == std::vector<float>(7, -5.0f));
        // The next call works
        Fine(model.Next(text, 0, scores));
        CHECK(scores == wanted);
    }
    // Four parts: asked three times, between them
    Asked asked{0, -1, &file, model.Raw(), 0};
    std::vector<float> scores;
    Fine(model.Next(text, 0, scores, ask, &asked));
    CHECK(asked.times == 3);
    // One part: never asked
    asked.times = 0;
    asked.stop_at = 1;
    Fine(model.Next({1, 2, 3}, 12, scores, ask, &asked));
    CHECK(asked.times == 0 && model.Held() == 15);
}

namespace {

// `more`: at the end of the attention's line. The two ways attention is computed look at rows nobody sees differently.
void ReadNotFinite(const ModuleFile& file, const std::string& more) {
    // Weights that are finite and far too large: numbers inside become infinite
    const std::string plan =
        "text plan 1: vocabulary 3, scores v2 of 3, longest text any, caches 1\n"
        "v0 [4] = tokens t, 3 rows\n"
        "v1 [4] = attention(v0) cache 0, heads 2, key heads 2, head width 2, scale 1, q a, k a, v a, out a" + more + "\n"
        "v2 [3] = linear(v1) h\n"
        "weight a [4, 4]\n"
        "weight h [3, 4]\n"
        "weight t [3, 4]\n";
    Weights weights = FillWeights(module::ReadPlan(plan), 8, {}, {0.0, 1.0});
    // Token 2 alone is too large
    std::fill(weights["t"].begin() + 8, weights["t"].end(), 3e38f);
    Model model(file);
    if (!CHECK(model.Start(plan, weights, Options(200, 100)))) return;
    std::vector<float> wanted;
    Fine(model.Next({0, 1, 0}, 0, wanted));
    std::vector<float> scores(3, -5.0f);
    Said said = model.Next({2}, 3, scores);
    CHECK(said.status == CYXWIZ_TEXT_RUNTIME_FAILED);
    CHECK_SAYING(said.words.find("after position 3 are not finite") != std::string::npos, said.words);
    CHECK(model.Held() == 0 && scores == std::vector<float>(3, -5.0f));
    // Nothing of it is left in the memory of the text, however the next one is read
    Fine(model.Next({0, 1, 0}, 0, scores));
    CHECK(scores == wanted);
    std::vector<int64_t> long_text(100, 0);
    for (size_t i = 0; i < long_text.size(); i += 2) long_text[i] = 1;
    std::vector<float> long_wanted;
    Fine(model.Next(long_text, 0, long_wanted));
    std::vector<int64_t> bad = long_text;
    bad[90] = 2;
    CHECK(model.Next(bad, 0, scores).status == CYXWIZ_TEXT_RUNTIME_FAILED);
    CHECK(model.Held() == 0);
    Fine(model.Next({long_text.begin(), long_text.begin() + 70}, 0, scores));
    for (size_t i = 70; i < long_text.size(); ++i) Fine(model.Next({long_text[i]}, i, scores));
    for (size_t i = 0; i < scores.size(); ++i) CHECK(std::abs(scores[i] - long_wanted[i]) < 1e-5f);
}

}  // namespace

void TestNotFinite(const ModuleFile& file) {
    ReadNotFinite(file, "");
    ReadNotFinite(file, ", distance slopes 0.5 0.25");
}
