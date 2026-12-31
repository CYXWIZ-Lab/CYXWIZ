#include "evaluation_report.h"

#include "../rl_graph_compile.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>

namespace cyxwiz::rl {
namespace {

const char* KindKey(EvaluationPlayer::Kind kind) {
    switch (kind) {
        case EvaluationPlayer::Kind::NoAction: return "no_action";
        case EvaluationPlayer::Kind::RandomActions: return "random_actions";
        case EvaluationPlayer::Kind::Policy: break;
    }
    return "policy";
}

// The environment's name for the ending; "ended_early" when it has none
std::string Ended(const EvaluatedCondition& condition, const EvaluatedEpisode& episode) {
    if (!episode.terminated) return "step_limit";
    const auto i = static_cast<size_t>(episode.ending);
    return episode.ending >= 0 && i < condition.endings.size() ? condition.endings[i] : "ended_early";
}

std::string Field(const std::string& text) {
    if (text.find_first_of(",\"\r\n") == std::string::npos) return text;
    std::string quoted = "\"";
    for (const char c : text) quoted += c == '"' ? std::string("\"\"") : std::string(1, c);
    return quoted + "\"";
}

// The shortest text that reads back as the same number, whatever the locale
std::string Number(double value) {
    char text[64];
    const auto end = std::to_chars(text, text + sizeof(text), value);
    return {text, end.ptr};
}

}  // namespace

const char* EvaluationUseKey(EvaluationUse use) {
    switch (use) {
        case EvaluationUse::SeenInTraining: return "seen_in_training";
        case EvaluationUse::HeldOut: return "held_out";
        case EvaluationUse::Unmarked: break;
    }
    return "not_said";
}

std::string EvaluationJson(const EvaluationRecord& record) {
    using json = nlohmann::ordered_json;
    const auto& spec = record.spec;
    json players = json::array(), conditions = json::array(), results = json::array();
    for (size_t p = 0; p < spec.players.size(); ++p) {
        const auto& player = spec.players[p];
        json entry = {{"name", player.name}, {"kind", KindKey(player.kind)}};
        if (p < record.sources.size() && !record.sources[p].file.empty()) {
            entry["file"] = record.sources[p].file;
            if (!record.sources[p].sha256.empty()) entry["sha256"] = record.sources[p].sha256;
        }
        if (player.policy) {
            entry["learner"] = RLAlgorithmName(player.policy->config.algorithm);
            entry["trained_steps"] = player.policy->steps;
            entry["training_seed"] = RLSeed(player.policy->config);
            entry["settings"] = player.policy->config.environment_settings;
        }
        players.push_back(std::move(entry));
    }
    for (const auto& c : spec.conditions)
        conditions.push_back({{"name", c.name}, {"use", EvaluationUseKey(c.use)}, {"seed", c.seed}, {"settings", c.settings}});
    for (size_t p = 0; p < record.results.size() && p < spec.players.size(); ++p)
        for (size_t c = 0; c < record.results[p].size() && c < spec.conditions.size(); ++c) {
            const auto& part = record.results[p][c];
            json episodes = json::array();
            for (const auto& e : part.episodes)
                episodes.push_back({{"return", e.total_return}, {"steps", e.steps}, {"ended", Ended(part, e)},
                                    {"initial_observation_sha256", e.initial_observation_sha256}});
            results.push_back({{"player", spec.players[p].name},
                               {"condition", spec.conditions[c].name},
                               {"mean_return", part.MeanReturn()},
                               {"episodes", std::move(episodes)}});
        }
    const json report = {{"format", "cyxwiz.rl_evaluation"},
                         {"version", 1},
                         {"complete", record.complete},
                         {"environment", spec.environment_key},
                         {"settings", spec.environment_settings},
                         {"episodes_each", spec.episodes},
                         {"goals", record.goals},
                         {"players", std::move(players)},
                         {"conditions", std::move(conditions)},
                         {"results", std::move(results)}};
    // A file name or a plugin's text that is not UTF-8 does not lose the report
    return report.dump(2, ' ', false, json::error_handler_t::replace) + "\n";
}

std::string EvaluationCsv(const EvaluationRecord& record) {
    const auto& spec = record.spec;
    std::string csv = "condition,use,seed,start,player,return,steps,ended\n";
    for (size_t c = 0; c < spec.conditions.size(); ++c) {
        size_t starts = 0;
        for (const auto& player : record.results)
            if (c < player.size()) starts = std::max(starts, player[c].episodes.size());
        const auto& condition = spec.conditions[c];
        const std::string head = Field(condition.name) + "," + EvaluationUseKey(condition.use) + "," + std::to_string(condition.seed);
        for (size_t i = 0; i < starts; ++i)
            for (size_t p = 0; p < record.results.size() && p < spec.players.size(); ++p) {
                if (c >= record.results[p].size() || i >= record.results[p][c].episodes.size()) continue;
                const auto& part = record.results[p][c];
                const auto& e = part.episodes[i];
                csv += head + "," + std::to_string(i + 1) + "," + Field(spec.players[p].name) + "," + Number(e.total_return) +
                       "," + std::to_string(e.steps) + "," + Field(Ended(part, e)) + "\n";
            }
    }
    return csv;
}

}  // namespace cyxwiz::rl
