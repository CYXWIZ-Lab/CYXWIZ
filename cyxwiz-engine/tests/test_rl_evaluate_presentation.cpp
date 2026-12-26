// What the Evaluate tab says (core/rl_evaluate_presentation), and its report (core/rl/evaluation_report).

#include "../src/core/rl/evaluation_report.h"
#include "../src/core/rl_evaluate_presentation.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace cyxwiz;
using namespace cyxwiz::rl_evaluate;
using rl::EvaluatedCondition;
using rl::EvaluationPlayer;
using rl::EvaluationUse;

namespace {

int failures = 0;
void Check(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::printf("FAIL: %s\n", what.c_str());
}
void Same(const std::string& got, const std::string& want) { Check(got == want, "got '" + got + "', want '" + want + "'"); }

// `falls` of `n` episodes end by ending 0, the others at the step limit
EvaluatedCondition Played(double mean, int falls, int n, std::vector<std::string> endings = {"tipped_over"}) {
    EvaluatedCondition c;
    c.endings = std::move(endings);
    for (int i = 0; i < n; ++i) c.episodes.push_back({mean, i < falls ? 311 : 1000, i < falls, i < falls ? 0 : -1});
    return c;
}

// Two Go1 policies as measured: a mean return and falls out of 10 a condition
rl::EvaluationSpec Go1() {
    rl::EvaluationSpec spec;
    spec.players = {{"go1_rough_look", EvaluationPlayer::Kind::Policy, nullptr}, {"go1_flat", EvaluationPlayer::Kind::Policy, nullptr}};
    spec.conditions = {{"Rough 0.5", {}, 1, EvaluationUse::SeenInTraining},
                       {"Steps 0.75", {}, 2, EvaluationUse::HeldOut},
                       {"Obstacles 0.75", {}, 3, EvaluationUse::HeldOut}};
    spec.episodes = 10;
    return spec;
}

void CheckSetUp() {
    plugin::PluginEnvironmentInfo info;
    info.settings = {{"grounds", "Grounds", "", "", plugin::PluginSettingKind::Choices, {{"rough", "Rough"}, {"slopes", "Slopes"}}},
                     {"difficulty", "Difficulty", "0", ""},
                     {"look_ahead", "Look ahead", "0", "", plugin::PluginSettingKind::Flag},
                     {"push", "Push speed", "0", "", plugin::PluginSettingKind::Number, {}, "", 0.0, 0.0, "m/s"}};
    Same(SettingsText(info, {}), "The policy's own settings");
    Same(SettingsText(info, {{"difficulty", "0.5"}, {"grounds", "rough,slopes"}}), "Grounds Rough + Slopes, Difficulty 0.5");
    Same(SettingsText(info, {{"grounds", ""}, {"look_ahead", "1"}, {"push", "2"}}), "Grounds none, Look ahead on, Push speed 2 m/s");
    Same(SettingsText(info, {{"gone", "3"}}), "gone 3");
    Same(UniqueName({{"Slopes", {}, {}}, {"Slopes 2", {}, {}}}, "Slopes"), "Slopes 3");
    Same(UniqueName({}, "Slopes"), "Slopes");
    Same(SizeText(8, 10, 2, 0), "8 conditions \xC3\x97 10 episodes \xC3\x97 2 policies");
    Same(SizeText(1, 1, 1, 0), "1 condition \xC3\x97 1 episode \xC3\x97 1 policy");
    Same(SizeText(2, 5, 1, 2), "2 conditions \xC3\x97 5 episodes \xC3\x97 3 players");
    Check(ConditionSeed(kFirstSeed, 0) == kFirstSeed && ConditionSeed(5, 2) - ConditionSeed(5, 1) >= rl::kMaxEvaluationEpisodes,
          "no two conditions share a start");
    Same(EndingText("tipped_over"), "Tipped over");
    const auto spec = Go1();
    Same(ProgressText(spec, 0), "Condition 1 of 3, go1_rough_look \xC2\xB7 0 of 6 parts done");
    Same(ProgressText(spec, 4), "Condition 2 of 3, go1_flat \xC2\xB7 4 of 6 parts done");
    Same(ProgressText(spec, 6), "Condition 3 of 3, go1_flat \xC2\xB7 6 of 6 parts done");
}

void CheckResults() {
    const auto spec = Go1();
    std::vector<std::vector<EvaluatedCondition>> results = {
        {Played(913.8, 0, 10), Played(406.5, 6, 10), Played(414.7, 8, 10)},
        {Played(450.9, 0, 10), Played(338.6, 7, 10), Played(366.9, 2, 10)}};
    const auto r = BuildResults(spec, {}, results);
    Check(r.endings.size() == 2 && r.endings[0].tone == Tone::Good && r.endings[1].text == "Tipped over" &&
              r.endings[1].tone == Tone::Caution,
          "without a goal, lasting is good");
    Check(r.rows.size() == 3 && r.rows[1].cells[0].counts == std::vector<int>({4, 6}), "a row counts how episodes ended");
    Same(r.rows[1].cells[0].mean_return, "406.5");
    Same(r.rows[1].cells[0].hover, "4 Reached the step limit, 6 Tipped over");
    Check(r.tiles.size() == 3, "three tiles");
    if (r.tiles.size() == 3) {
        Same(r.tiles[0].value + " | " + r.tiles[0].others[0], "914 | go1_flat 451");
        Same(r.tiles[1].value, "411");
        Same(r.tiles[2].label + ": " + r.tiles[2].value + " | " + r.tiles[2].others[0],
             "Tipped over, held out: 14 of 20 | go1_flat 9 of 20");
    }
    Same(r.caution, "On held-out conditions go1_rough_look earns more but more of its episodes ended early (14 of 20 against 9). "
                    "Compare both before choosing.");

    // Stopped half way: the tiles compare only what both played
    results[1].resize(2);
    const auto part = BuildResults(spec, {}, results);
    Check(part.rows.size() == 3 && !part.rows[2].cells[1].done, "a condition only one has played is a row");
    Check(part.tiles.size() == 3 && part.tiles.back().value == "6 of 10", "and in no tile");
    Check(BuildResults(spec, {}, {}).rows.empty() && BuildResults(spec, {}, {}).tiles.empty(), "nothing yet: nothing");

    // Two endings besides the limit: the tile names neither
    auto other = Played(1.0, 1, 10, {"too_low"});
    const auto two = BuildResults(spec, {}, {{Played(1, 1, 10), Played(2, 1, 10), other}, {other, other, other}});
    Check(two.endings.size() == 3 && two.endings[2].tone == Tone::Other, "each ending has its place");
    Check(!two.tiles.empty() && two.tiles.back().label == "Ended early, held out", "the tile covers them all");
    // An environment that names no endings
    const auto unnamed = BuildResults(spec, {}, {{Played(1, 1, 10, {})}, {Played(1, 0, 10, {})}});
    Check(unnamed.endings.size() == 2 && unnamed.endings[1].text == "Ended early", "an ending without a name");
}

void CheckGoal() {
    rl::EvaluationSpec spec;
    spec.players = {{"a", EvaluationPlayer::Kind::Policy, nullptr}, {"b", EvaluationPlayer::Kind::Policy, nullptr}};
    spec.conditions = {{"Bay A09", {}, 1, EvaluationUse::HeldOut}};
    spec.episodes = 4;
    EvaluatedCondition a, b;
    a.endings = b.endings = {"collision", "parked"};
    a.episodes = {{9, 10, true, 1}, {9, 12, true, 0}, {9, 50, false, -1}, {9, 50, false, -1}};
    b.episodes = {{5, 10, true, 1}, {5, 12, true, 1}, {5, 50, false, -1}, {5, 50, false, -1}};
    const auto r = BuildResults(spec, {"parked"}, {{a}, {b}});
    Check(r.endings.size() == 3 && r.endings[0].text == "Parked" && r.endings[0].tone == Tone::Good &&
              r.endings[1].tone == Tone::Plain && r.endings[2].text == "Collision",
          "the goal comes first, and the step limit is no success");
    Check(!r.tiles.empty() && r.tiles.back().label == "Parked, held out" && r.tiles.back().value == "1 of 4", "the goal's tile");
    Check(r.caution.find("a earns more but reaches the goal less often (1 of 4 against 2)") != std::string::npos,
          "return against the goal: " + r.caution);

    const auto open = OpenCondition({}, spec, {"parked"}, {{a}, {b}}, 0);
    Check(open.starts.size() == 4 && open.starts[0].size() == 2, "a row a start, a cell a player");
    Same(open.subtitle, "4 starts, the same for both");
    // Two trained with different settings each play their own where the condition leaves them
    plugin::PluginEnvironmentInfo info;
    info.settings = {{"wind", "Wind", "0", ""}, {"slope", "Slope", "0", ""}};
    auto own = spec;
    for (auto& player : own.players) player.policy = std::make_shared<rl::TrainedPolicy>();
    own.players[1].policy->config.environment_settings = {{"wind", "2"}, {"slope", "0.0"}};
    Same(OpenCondition(info, own, {"parked"}, {{a}, {b}}, 0).subtitle, "4 starts; each policy with its own Wind");
    Same(OwnSettingsNote(info, own),
         "The policies were trained with different settings. Where a condition does not set them, each plays its own: Wind.");
    own.conditions[0].settings["wind"] = "1";
    Same(OwnSettingsNote(info, own), "");
    Same(OpenCondition(info, own, {"parked"}, {{a}, {b}}, 0).subtitle, "4 starts, the same for both");
    Same(open.starts[0][0].ended, "Parked at 10");
    Check(open.starts[0][0].tone == Tone::Good && open.starts[1][0].tone == Tone::Caution, "the goal is green, a collision is not");
    Same(open.starts[2][0].ended, "Step limit");
    Same(open.difference, "b less a, start by start: mean -4.0, spread 0.0");
    Check(!OpenCondition({}, spec, {}, {{a}}, 0).starts[0][1].done, "a player that has not played it");
    Check(OpenCondition({}, spec, {}, {}, 9).starts.empty(), "a condition that is not there");
}

void CheckReport() {
    rl::EvaluationRecord record;
    record.spec.environment_key = "cyxwiz.test:Track";
    record.spec.environment_settings = {{"wind", "0"}};
    record.spec.players = {{"a, \"fast\"", EvaluationPlayer::Kind::Policy, nullptr},
                           {"Random actions", EvaluationPlayer::Kind::RandomActions, nullptr}};
    record.spec.conditions = {{"Windy", {{"wind", "0.4"}}, 2000000, EvaluationUse::HeldOut}, {"Calm", {}, 2001000, EvaluationUse::Unmarked}};
    record.spec.episodes = 2;
    record.sources = {{"a.cyxmodel", "abc"}};
    record.complete = false;
    EvaluatedCondition part;
    part.endings = {"fell"};
    part.episodes = {{0.1, 7, true, 0}, {2.5, 50, false, -1}};
    record.results = {{part}, {part}};
    const auto csv = rl::EvaluationCsv(record);
    Same(csv.substr(0, csv.find('\n')), "condition,use,seed,start,player,return,steps,ended");
    Check(csv.find("Windy,held_out,2000000,1,\"a, \"\"fast\"\"\",0.1,7,fell\n") != std::string::npos, "a row an episode: " + csv);
    Check(csv.find("Windy,held_out,2000000,2,Random actions,2.5,50,step_limit\n") != std::string::npos, "every player's");
    Check(csv.find("Calm") == std::string::npos, "what was not played is not there");
    const auto json = nlohmann::json::parse(rl::EvaluationJson(record), nullptr, false);
    Check(!json.is_discarded() && json["format"] == "cyxwiz.rl_evaluation" && json["complete"] == false, "the JSON reads back");
    if (json.is_discarded()) return;
    Check(json["players"][0]["sha256"] == "abc" && json["players"][1]["kind"] == "random_actions" &&
              !json["players"][1].contains("file"),
          "who played");
    Check(json["conditions"][0]["settings"]["wind"] == "0.4" && json["conditions"][1]["use"] == "not_said", "on what");
    Check(json["results"].size() == 2 && json["results"][0]["episodes"][0]["return"] == 0.1 &&
              json["results"][0]["episodes"][0]["ended"] == "fell",
          "and every episode");
}

}  // namespace

int main() {
    CheckReport();
    CheckSetUp();
    CheckResults();
    CheckGoal();
    if (!failures) std::printf("rl_evaluate_presentation: passed\n");
    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
