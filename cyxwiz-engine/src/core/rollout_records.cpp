#include "language_rollout.h"
#include "sha256_digest.h"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <string_view>

namespace cyxwiz::rollout {
namespace {
using Json = nlohmann::json;
void Require(bool ok, const char* msg) {
    if (!ok) throw std::invalid_argument(msg);
}
std::string Field(const Json& row, const char* name) {
    auto t = row.at(name).get<std::string>();
    Require(t.find_first_not_of(" \t\r\n") != std::string::npos && t.find('\0') == std::string::npos,
            "Expected a non-empty prompt, ID and template.");
    return t;
}
Json Header(const Snapshot& s) {
    return {{"schema", "cyxwiz.rollout.v1"},
            {"policy", s.policy},
            {"reference", s.reference},
            {"reward_decoder", s.reward_decoder},
            {"scorer", s.scorer},
            {"tokenizer", s.tokenizer},
            {"template", s.format},
            {"prompt_set", s.prompt_set},
            {"device", s.route},
            {"seed", s.seed},
            {"per_group", s.per_group},
            {"max_tokens", s.max_tokens},
            {"context", s.context},
            {"vocabulary", s.vocabulary},
            {"blocked", s.blocked},
            {"pad", s.pad},
            {"eos", s.eos},
            {"min_content", 1},
            {"sampling", "categorical"},
            {"temperature", 1},
            {"top_k", 0},
            {"top_p", 1},
            {"rng", "mt19937 / high-low 53 / group-slot v1 / ranked FP32"}};
}
} // namespace

std::vector<Prompt> ReadPrompts(const std::string& jsonl) {
    Require(jsonl.size() <= 16 * 1024 * 1024, "Prompt input exceeds 16 MiB.");
    std::vector<Prompt> prompts;
    std::set<std::string> seen;
    size_t line = 0;
    std::string_view input(jsonl);
    while (!input.empty()) {
        ++line;
        const auto t = input.substr(0, input.find('\n'));
        input.remove_prefix(t.size() + (t.size() < input.size()));
        if (t.find_first_not_of(" \r\t") == std::string_view::npos) continue;
        try {
            Require(prompts.size() < 10000, "Too many prompts.");
            const auto row = Json::parse(t.begin(), t.end());
            Prompt p{Field(row, "id"), Field(row, "prompt"), Field(row, "template")};
            Require(seen.insert(p.id).second, "Duplicate prompt ID.");
            Require(prompts.empty() || p.format == prompts.front().format, "Mixed template versions.");
            prompts.push_back(std::move(p));
        } catch (const std::exception& e) {
            throw std::invalid_argument("Prompt line " + std::to_string(line) + " - " + e.what());
        }
    }
    Require(!prompts.empty(), "No prompts found.");
    return prompts;
}
uint32_t StreamSeed(uint32_t seed, size_t group, size_t slot) {
    return seed + 0x9e3779b9u * static_cast<uint32_t>(group) + 0x85ebca6bu * static_cast<uint32_t>(slot);
}
const char* Label(Stop reason) {
    switch (reason) {
    case Stop::Eos:
        return "EOS";
    case Stop::Context:
        return "Context";
    case Stop::Limit:
        return "Token limit";
    }
    return "Invalid";
}

// Local immutable handoff guard. The portable JSON representation has its own schema.
// Exclude presentation strings and derived metrics. Hash only packed, initialized fields.
std::string Seal(const Batch& b) {
    Sha256Hasher hash;
    std::string err, digest;
    auto put = [&](std::string_view bytes) {
        if (!hash.Update(bytes, err)) throw std::runtime_error(err);
    };
    put(Header(b.snapshot).dump());
    static_assert(sizeof(Action) == 4 * sizeof(uint32_t));
    for (const auto& g : b.groups) {
        put(Json::array({g.id, g.prompt, g.prompt_ids, g.answers.size()}).dump());
        for (const auto& a : g.answers) {
            put(Json::array({a.seed, Label(a.stop), a.reward, a.replay_kl, a.reference_kl, a.actions.size()})
                    .dump());
            if (!a.actions.empty())
                put(std::string_view(reinterpret_cast<const char*>(a.actions.data()),
                                     a.actions.size() * sizeof(Action)));
        }
    }
    if (!hash.Finish(digest, err)) throw std::runtime_error(err);
    return digest;
}

Metrics Validate(const Batch& b, const std::string& expected) {
    const auto& s = b.snapshot;
    Require(!expected.empty() && s.policy == expected, "Stale policy. Recollect with the current version.");
    Require(s.per_group > 0 && s.max_tokens > 0 && !b.groups.empty() && s.eos >= 0 &&
                size_t(s.eos) < s.vocabulary,
            "Invalid batch settings.");
    Metrics m;
    for (size_t i = 0; i < b.groups.size(); ++i) {
        const auto& g = b.groups[i];
        Require(g.answers.size() == size_t(s.per_group) && !g.prompt_ids.empty() &&
                    g.prompt_ids.size() < s.context,
                "Incomplete prompt group.");
        bool flat = true;
        for (size_t k = 0; k < g.answers.size(); ++k) {
            const auto& a = g.answers[k];
            const size_t n = a.actions.size();
            Require(a.seed == StreamSeed(s.seed, i, k), "Random stream mismatch.");
            Require(std::isfinite(a.reward) && std::isfinite(a.replay_kl) && std::isfinite(a.reference_kl),
                    "Missing or non-finite reward or KL.");
            Require(a.replay_kl >= -1e-6f && a.replay_kl <= 1e-6f && a.reference_kl >= -1e-6f,
                    "Replay KL failed.");
            const size_t space = s.context - g.prompt_ids.size();
            Require(n > 0 && n <= std::min(space, size_t(s.max_tokens)), "Empty or overlong response.");
            const bool eos = a.actions.back().id == s.eos;
            Require(eos ? a.stop == Stop::Eos
                        : n == std::min(space, size_t(s.max_tokens)) &&
                              a.stop == (space < size_t(s.max_tokens) ? Stop::Context : Stop::Limit),
                    "Incorrect terminal reason.");
            for (size_t j = 0; j < n; ++j) {
                const auto& x = a.actions[j];
                Require(x.id < s.vocabulary &&
                            std::find(s.blocked.begin(), s.blocked.end(), x.id) == s.blocked.end() &&
                            (x.id != s.eos || (j > 0 && j + 1 == n)),
                        "Invalid or masked action.");
                for (float lp : {x.old_logp, x.replay_logp, x.reference_logp})
                    Require(std::isfinite(lp) && lp <= 1e-6f, "Invalid token probability.");
                const double diff = std::abs(std::expm1(double(x.replay_logp) - x.old_logp));
                Require(diff <= 1e-5,
                        "Policy replay ratio differs from 1. Check causal alignment and sampling.");
                m.ratio_error = std::max(m.ratio_error, diff);
            }
            if (!m.responses) m.lowest = m.highest = a.reward;
            m.lowest = std::min(m.lowest, a.reward);
            m.highest = std::max(m.highest, a.reward);
            ++m.responses;
            m.actions += n;
            m.eos += eos;
            m.context += a.stop == Stop::Context;
            m.reward += a.reward;
            m.replay_kl = std::max(m.replay_kl, double(a.replay_kl));
            m.reference_kl += std::max(0., double(a.reference_kl)) * n;
            flat = flat && a.reward == g.answers.front().reward;
        }
        m.constant_groups += flat;
    }
    Require(!b.seal.empty() && Seal(b) == b.seal, "Batch contents or model identity changed. Recollect.");
    m.reward /= m.responses;
    m.reference_kl /= m.actions;
    return m;
}

std::string Export(const Batch& b, const std::string& expected) {
    Validate(b, expected);
    std::string out = "{\"settings\":" + Header(b.snapshot).dump() + ",\"groups\":[";
    for (size_t i = 0; i < b.groups.size(); ++i) {
        const auto& g = b.groups[i];
        if (i) out += ',';
        out += "{\"id\":" + Json(g.id).dump() + ",\"prompt_ids\":" + Json(g.prompt_ids).dump() +
               ",\"answers\":[";
        for (size_t k = 0; k < g.answers.size(); ++k) {
            const auto& a = g.answers[k];
            if (k) out += ',';
            Json row = {{"slot", k},
                        {"seed", a.seed},
                        {"draws", a.actions.size()},
                        {"stop", Label(a.stop)},
                        {"reward", a.reward},
                        {"max_replay_kl", a.replay_kl},
                        {"mean_reference_kl", a.reference_kl},
                        {"mask_start", g.prompt_ids.size()}};
            for (const auto& x : a.actions) {
                row["ids"].push_back(x.id);
                row["old"].push_back(x.old_logp);
                row["replay"].push_back(x.replay_logp);
                row["ref"].push_back(x.reference_logp);
            }
            out += row.dump();
            Require(out.size() <= 128u * 1024 * 1024, "Export exceeds 128 MiB. Reduce batch size.");
        }
        out += "]}";
    }
    return out + "]}";
}
} // namespace cyxwiz::rollout
