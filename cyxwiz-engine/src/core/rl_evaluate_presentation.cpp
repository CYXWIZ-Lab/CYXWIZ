#include "rl_evaluate_presentation.h"

#include "rl/engine_terms.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <optional>
#include <set>

namespace cyxwiz::rl_evaluate {
namespace {

using rl::EvaluatedCondition;
using rl::EvaluatedEpisode;
using rl::EvaluationUse;
using All = std::vector<std::vector<EvaluatedCondition>>;

constexpr const char* kStepLimit = "Reached the step limit";
constexpr const char* kEndedEarly = "Ended early";

std::string Fixed(double value, int digits) {
    char text[64];
    std::snprintf(text, sizeof(text), "%.*f", digits, value);
    return text;
}

std::string Counted(size_t n, const char* one) { return std::to_string(n) + " " + one + (n == 1 ? "" : "s"); }

// "Ground, Look ahead": settings by their names in the environment's list
std::string Labels(const plugin::PluginEnvironmentInfo& info, const std::set<std::string>& keys) {
    std::string text;
    const auto add = [&text](const std::string& label) { text += (text.empty() ? "" : ", ") + label; };
    std::set<std::string> left = keys;
    for (const auto& s : info.settings)
        if (left.erase(s.key)) add(s.label);
    for (const auto& key : left) add(key == rl::kEngineTermsSetting ? "Python terms" : key);
    return text;
}

const EvaluatedCondition* Part(const All& results, size_t player, size_t condition) {
    return player < results.size() && condition < results[player].size() ? &results[player][condition] : nullptr;
}

std::string RawEnding(const EvaluatedCondition& condition, const EvaluatedEpisode& episode) {
    const auto i = static_cast<size_t>(episode.ending);
    return episode.ending >= 0 && i < condition.endings.size() ? condition.endings[i] : std::string();
}

std::string EndedText(const EvaluatedCondition& condition, const EvaluatedEpisode& episode) {
    if (!episode.terminated) return kStepLimit;
    const std::string raw = RawEnding(condition, episode);
    return raw.empty() ? kEndedEarly : EndingText(raw);
}

bool IsGoal(const std::vector<std::string>& goals, const std::string& raw) {
    return !raw.empty() && std::find(goals.begin(), goals.end(), raw) != goals.end();
}

// Every way an episode ended: the goals, the step limit, then the others as the environment lists them
std::vector<Ending> Endings(const std::vector<std::string>& goals, const All& results) {
    std::vector<Ending> endings;
    for (const auto& goal : goals) endings.push_back({EndingText(goal), Tone::Good});
    endings.push_back({kStepLimit, goals.empty() ? Tone::Good : Tone::Plain});
    std::set<std::string> met;
    std::vector<std::string> listed;
    for (const auto& player : results)
        for (const auto& condition : player) {
            for (const auto& name : condition.endings)
                if (!IsGoal(goals, name) && std::find(listed.begin(), listed.end(), name) == listed.end()) listed.push_back(name);
            for (const auto& episode : condition.episodes)
                if (episode.terminated) met.insert(RawEnding(condition, episode));
        }
    bool first = true;
    const auto add = [&](std::string text) {
        endings.push_back({std::move(text), first ? Tone::Caution : Tone::Other});
        first = false;
    };
    for (const auto& name : listed)
        if (met.count(name)) add(EndingText(name));
    if (met.count("")) add(kEndedEarly);
    return endings;
}

// One player over the conditions of one use
struct Group {
    size_t conditions = 0, episodes = 0, goal = 0, early = 0;
    double mean_return = 0.0;  // of the conditions' means
};

Group Sum(const rl::EvaluationSpec& spec, const std::vector<std::string>& goals, const All& results, size_t player,
          EvaluationUse use) {
    Group group;
    for (size_t c = 0; c < spec.conditions.size(); ++c) {
        if (spec.conditions[c].use != use) continue;
        // Only what every player has finished: means over different conditions do not compare
        bool all = true;
        for (size_t p = 0; p < spec.players.size(); ++p) all = all && Part(results, p, c);
        if (!all) continue;
        const auto& part = *Part(results, player, c);
        ++group.conditions;
        group.mean_return += part.MeanReturn();
        for (const auto& episode : part.episodes) {
            ++group.episodes;
            const bool goal = episode.terminated && IsGoal(goals, RawEnding(part, episode));
            group.goal += goal;
            group.early += episode.terminated && !goal;
        }
    }
    if (group.conditions) group.mean_return /= static_cast<double>(group.conditions);
    return group;
}

std::string Of(size_t n, size_t all) { return std::to_string(n) + " of " + std::to_string(all); }

}  // namespace

uint64_t ConditionSeed(uint64_t first_seed, size_t condition) {
    return first_seed + static_cast<uint64_t>(condition) * static_cast<uint64_t>(rl::kMaxEvaluationEpisodes);
}

const char* UseText(EvaluationUse use) {
    switch (use) {
        case EvaluationUse::HeldOut: return "Held out";
        case EvaluationUse::SeenInTraining: return "Seen in training";
        case EvaluationUse::Unmarked: break;
    }
    return "Not said";
}

std::string SettingsText(const plugin::PluginEnvironmentInfo& info, const std::map<std::string, std::string>& settings) {
    const auto option = [](const plugin::PluginEnvironmentSetting& s, const std::string& value) {
        for (const auto& o : s.options)
            if (o.value == value) return o.label;
        return value;
    };
    std::string text;
    size_t known = 0;
    const auto add = [&text](const std::string& part) { text += (text.empty() ? "" : ", ") + part; };
    for (const auto& s : info.settings) {  // the environment's order
        const auto it = settings.find(s.key);
        if (it == settings.end()) continue;
        ++known;
        std::string value = it->second;
        switch (s.kind) {
            case plugin::PluginSettingKind::Flag: value = value == "1" ? "on" : "off"; break;
            case plugin::PluginSettingKind::Choice: value = option(s, value); break;
            case plugin::PluginSettingKind::Choices: {
                std::string joined;
                for (size_t start = 0; start <= value.size();) {
                    const size_t comma = std::min(value.find(',', start), value.size());
                    if (comma > start) joined += (joined.empty() ? "" : " + ") + option(s, value.substr(start, comma - start));
                    start = comma + 1;
                }
                value = joined.empty() ? "none" : joined;
                break;
            }
            case plugin::PluginSettingKind::Number:
                if (!s.unit.empty()) value += " " + s.unit;
                break;
        }
        add(s.label + " " + value);
    }
    if (known < settings.size())  // the evaluator refuses these: they are shown so the user can see which
        for (const auto& [key, value] : settings)
            if (std::none_of(info.settings.begin(), info.settings.end(), [&](const auto& s) { return s.key == key; }))
                add(key + " " + value);
    return text.empty() ? "The policy's own settings" : text;
}

std::string UniqueName(const std::vector<Draft>& drafts, const std::string& name) {
    const auto taken = [&](const std::string& n) {
        return std::any_of(drafts.begin(), drafts.end(), [&](const Draft& d) { return d.name == n; });
    };
    std::string unique = name;
    for (int i = 2; taken(unique); ++i) unique = name + " " + std::to_string(i);
    return unique;
}

std::string SizeText(size_t conditions, int episodes, size_t policies, size_t baselines) {
    std::string text = Counted(conditions, "condition") + " \xC3\x97 " + Counted(static_cast<size_t>(episodes), "episode") +
                       " \xC3\x97 ";
    if (!baselines) return text + std::to_string(policies) + (policies == 1 ? " policy" : " policies");
    return text + Counted(policies + baselines, "player");
}

std::string ProgressText(const rl::EvaluationSpec& spec, size_t parts_done) {
    const size_t conditions = spec.conditions.size(), parts = conditions * spec.players.size();
    if (!parts) return {};
    const size_t at = std::min(parts_done, parts - 1);
    return "Condition " + std::to_string(at % conditions + 1) + " of " + std::to_string(conditions) + ", " +
           spec.players[at / conditions].name + " \xC2\xB7 " + Of(std::min(parts_done, parts), parts) + " parts done";
}

std::string EndingText(const std::string& name) {
    std::string text = name;
    std::replace(text.begin(), text.end(), '_', ' ');
    if (!text.empty()) text[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(text[0])));
    return text;
}

Results BuildResults(const rl::EvaluationSpec& spec, const std::vector<std::string>& goals, const All& results) {
    Results out;
    for (const auto& player : spec.players) out.players.push_back(player.name);
    out.endings = Endings(goals, results);

    for (size_t c = 0; c < spec.conditions.size(); ++c) {
        Row row{spec.conditions[c].name, spec.conditions[c].use, {}};
        bool any = false;
        for (size_t p = 0; p < spec.players.size(); ++p) {
            Cell cell;
            if (const auto* part = Part(results, p, c)) {
                any = cell.done = true;
                cell.mean_return = Fixed(part->MeanReturn(), 1);
                cell.counts.assign(out.endings.size(), 0);
                for (const auto& episode : part->episodes) {
                    const std::string ended = EndedText(*part, episode);
                    for (size_t e = 0; e < out.endings.size(); ++e)
                        if (out.endings[e].text == ended) {
                            ++cell.counts[e];
                            break;
                        }
                }
                for (size_t e = 0; e < out.endings.size(); ++e)
                    if (cell.counts[e])
                        cell.hover += (cell.hover.empty() ? "" : ", ") + std::to_string(cell.counts[e]) + " " + out.endings[e].text;
            }
            row.cells.push_back(std::move(cell));
        }
        if (any) out.rows.push_back(std::move(row));
    }

    const size_t players = spec.players.size();
    if (!players) return out;
    const auto tile = [&](std::string label, EvaluationUse use, const auto& value) {
        if (!Sum(spec, goals, results, 0, use).conditions) return;
        Tile t{std::move(label), value(Sum(spec, goals, results, 0, use)), {}};
        for (size_t p = 1; p < players; ++p)
            t.others.push_back(spec.players[p].name + " " + value(Sum(spec, goals, results, p, use)));
        out.tiles.push_back(std::move(t));
    };
    const auto mean = [](const Group& g) { return Fixed(g.mean_return, 0); };
    tile("Mean return, seen in training", EvaluationUse::SeenInTraining, mean);
    tile("Mean return, held out", EvaluationUse::HeldOut, mean);
    const bool held = Sum(spec, goals, results, 0, EvaluationUse::HeldOut).conditions > 0;
    const EvaluationUse judged = held ? EvaluationUse::HeldOut : EvaluationUse::SeenInTraining;
    const std::string where = held ? ", held out" : ", seen in training";
    if (!goals.empty()) {
        tile((goals.size() == 1 ? EndingText(goals[0]) : std::string("Reached a goal")) + where, judged,
             [](const Group& g) { return Of(g.goal, g.episodes); });
    } else {
        // Named after the ending when there is only one besides the step limit
        tile((out.endings.size() == 2 ? out.endings[1].text : std::string(kEndedEarly)) + where, judged,
             [](const Group& g) { return Of(g.early, g.episodes); });
    }

    // The first policy against the one it is compared with: a baseline is no choice to make
    std::optional<size_t> other;
    for (size_t p = 1; p < players && !other; ++p)
        if (spec.players[p].kind == rl::EvaluationPlayer::Kind::Policy) other = p;
    if (!other || spec.players[0].kind != rl::EvaluationPlayer::Kind::Policy) return out;
    const Group a = Sum(spec, goals, results, 0, judged), b = Sum(spec, goals, results, *other, judged);
    if (!a.episodes || a.mean_return == b.mean_return) return out;
    const bool first = a.mean_return > b.mean_return;
    const Group& more = first ? a : b;
    const Group& less = first ? b : a;
    const std::string on = held ? "On held-out conditions " : "On conditions seen in training ";
    const std::string& name = spec.players[first ? 0 : *other].name;
    if (!goals.empty() && more.goal < less.goal)
        out.caution = on + name + " earns more but reaches the goal less often (" + Of(more.goal, more.episodes) + " against " +
                      std::to_string(less.goal) + "). Compare both before choosing.";
    else if (goals.empty() && more.early > less.early)
        out.caution = on + name + " earns more but more of its episodes ended early (" + Of(more.early, more.episodes) +
                      " against " + std::to_string(less.early) + "). Compare both before choosing.";
    return out;
}

std::string OwnSettingsNote(const plugin::PluginEnvironmentInfo& info, const rl::EvaluationSpec& spec) {
    std::set<std::string> keys;
    for (const auto& condition : spec.conditions)
        for (auto& key : rl::OwnSettings(info, spec, condition)) keys.insert(std::move(key));
    if (keys.empty()) return {};
    return "The policies were trained with different settings. Where a condition does not set them, each plays its own: " +
           Labels(info, keys) + ".";
}

Opened OpenCondition(const plugin::PluginEnvironmentInfo& info, const rl::EvaluationSpec& spec,
                     const std::vector<std::string>& goals, const All& results, size_t condition) {
    Opened out;
    if (condition >= spec.conditions.size()) return out;
    out.title = spec.conditions[condition].name;
    out.use = spec.conditions[condition].use;
    const size_t players = spec.players.size();
    out.subtitle = Counted(static_cast<size_t>(spec.episodes), "start");
    const auto own = rl::OwnSettings(info, spec, spec.conditions[condition]);
    if (!own.empty()) out.subtitle += "; each policy with its own " + Labels(info, {own.begin(), own.end()});
    else if (players > 1) out.subtitle += players == 2 ? ", the same for both" : ", the same for all";
    out.starts.assign(static_cast<size_t>(spec.episodes), std::vector<StartCell>(players));
    for (size_t p = 0; p < players; ++p) {
        const auto* part = Part(results, p, condition);
        if (!part) continue;
        for (size_t i = 0; i < part->episodes.size() && i < out.starts.size(); ++i) {
            const auto& episode = part->episodes[i];
            auto& cell = out.starts[i][p];
            cell.done = true;
            cell.total_return = Fixed(episode.total_return, 1);
            cell.ended = episode.terminated ? EndedText(*part, episode) + " at " + std::to_string(episode.steps) : "Step limit";
            if (episode.terminated) cell.tone = IsGoal(goals, RawEnding(*part, episode)) ? Tone::Good : Tone::Caution;
        }
    }
    const auto *first = Part(results, 0, condition), *second = Part(results, 1, condition);
    if (first && second) {
        const auto d = rl::CompareReturns(*first, *second);
        if (d.starts > 1)
            out.difference = spec.players[1].name + " less " + spec.players[0].name + ", start by start: mean " +
                             Fixed(d.mean, 1) + ", spread " + Fixed(d.deviation, 1);
    }
    return out;
}

}  // namespace cyxwiz::rl_evaluate
