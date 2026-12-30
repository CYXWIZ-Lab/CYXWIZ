// How a plugin's environments cross to the Engine (plugin/environment_api.h).
//
// The keys: every description as JSON, held against the text written down
// here and read back, with nlohmann as the second reader. This text is the
// frozen one: a check that fails after a change means plugins already built
// would be read wrongly.
// The Engine's side: plugins that answer wrongly, and libraries that are only
// environments (one in C, one in C++) which load, are checked and train.
#include "../src/core/executable_model.h"
#include "../src/core/rl/ppo_trainer.h"
#include "../src/core/rl/task_check.h"
#include "../src/plugin/environment_client.h"
#include "../src/plugin/environment_plugin.h"
#include "../src/plugin/plugin_manager.h"
#include "../src/plugin/registries/plugin_environment_registry.h"
#include "../src/plugin/registries/plugin_task_registry.h"
#include "algorithms/arrayfire_backend_utils.h"

#include <cyxwiz/sequential.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef C_PLUGIN
#error "C_PLUGIN and CPP_PLUGIN must name the test plugin libraries"
#endif

namespace fs = std::filesystem;
using namespace cyxwiz::plugin;
using nlohmann::json;

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::printf("FAIL %s\n", what.c_str());
}

// ---------------------------------------------------------------- the keys

// `value` is written as `expected`, and `expected` is read as `value`
template <class T> void BothWays(const char* what, const T& value, const char* expected) {
    const json wanted = json::parse(expected);
    const std::string written = text::Writer::Text(value);
    const json got = json::parse(written, nullptr, false);
    Check(got == wanted, std::string(what) + " is written as " + written);
    T read;
    std::string error;
    Check(text::Reader::Read(expected, read, error), std::string(what) + " is not read: " + error);
    Check(text::Writer::Text(read) == written, std::string(what) + " is read as " + text::Writer::Text(read));
}

void CheckKeys() {
    // A member added to one of these does not compile here: give it a key in
    // environment_text.h, and its key and value below
    PluginEnvironmentSetting setting{"speed", "Speed", "0.5", "How fast", PluginSettingKind::Choice, {{"a", "A"}}, "More",
                                     -1.5, 2.5, "m/s"};
    [[maybe_unused]] const auto& [s1, s2, s3, s4, s5, s6, s7, s8, s9, s10] = setting;
    PluginObservationGroup group{"Joints", 6, "rad", false};
    [[maybe_unused]] const auto& [g1, g2, g3, g4] = group;
    PluginEnvironmentAction push{"Push", "N", -1.0f, 1.0f, 0, {}}, side{"Side", "", push.low, push.high, 2, {"left", "right"}};
    [[maybe_unused]] const auto& [a1, a2, a3, a4, a5, a6] = push;
    PluginEnvironmentQuantity quantity{"cart.x", "Cart", "Carts", "Where", 3, "m"};
    [[maybe_unused]] const auto& [q1, q2, q3, q4, q5, q6] = quantity;

    PluginEnvironmentInfo info;
    info.id = "Line-v0";
    info.name = "Line \"1\"\\\n\t\x01 \xC3\xA9";
    info.description = "D";
    info.category = "C";
    info.observation = {{"Place", 1}, group};
    info.actions = {push, side, {}};
    info.max_episode_steps = 500;
    info.step_seconds = 0.02;
    info.view_panel_id = "panel";
    info.settings = {setting};
    info.reward_terms = {{"reach", "n"}};
    info.endings = {"fell"};
    info.task_setting = "task";
    info.quantities = {quantity};
    info.restarts_copies = true;
    const char* line = R"({"id":"Line-v0","name":"Line \"1\"\\\n\t\u0001 é","description":"D","category":"C",
        "observation":[{"name":"Place","size":1,"unit":"","policy_sees":true},
                       {"name":"Joints","size":6,"unit":"rad","policy_sees":false}],
        "actions":[{"name":"Push","unit":"N","low":-1.0,"high":1.0,"choices":0,"choice_names":[]},
                   {"name":"Side","unit":"","low":-1.0,"high":1.0,"choices":2,"choice_names":["left","right"]},
                   {"name":"","unit":"","low":null,"high":null,"choices":0,"choice_names":[]}],
        "max_episode_steps":500,"step_seconds":0.02,"view_panel":"panel",
        "settings":[{"key":"speed","label":"Speed","default":"0.5","description":"How fast","kind":"choice",
                     "options":[{"value":"a","label":"A"}],"section":"More","min":-1.5,"max":2.5,"unit":"m/s"}],
        "reward_terms":[{"name":"reach","note":"n"}],"endings":["fell"],"task_setting":"task",
        "quantities":[{"name":"cart.x","label":"Cart","group":"Carts","description":"Where","size":3,"unit":"m"}],
        "restarts_copies":true})";
    BothWays("an environment", info, line);
    BothWays("the list of environments", text::EnvironmentList{{info}},
             (std::string("{\"environments\":[") + line + "]}").c_str());
    // Each one's size, as far as the compiler tells: a member added to it
    static_assert(sizeof(PluginEnvironmentInfo) == 6 * sizeof(std::string) + 6 * sizeof(std::vector<int>) + 24,
                  "a member was added to PluginEnvironmentInfo: give it a key, and its value above");

    PluginEnvironmentRules rules{"Physics", "Source", {}};
    const char* kinds[] = {"start", "observation", "action", "reward", "ending", "during"};
    json rule_list = json::array();
    for (int k = 0; k < 6; ++k) {
        rules.rules.push_back({static_cast<PluginRuleKind>(k), "N", "T", "m", k + 1});
        rule_list.push_back({{"kind", kinds[k]}, {"name", "N"}, {"text", "T"}, {"unit", "m"}, {"size", k + 1}});
    }
    BothWays("rules", rules, json({{"physics", "Physics"}, {"source", "Source"}, {"rules", rule_list}}).dump().c_str());

    BothWays("an evaluation", PluginEnvironmentEvaluation{{{"Wide", "Sees more", {{"wide", "1"}, {"a b", "\""}}}}, {"fell"}},
             R"({"conditions":[{"name":"Wide","text":"Sees more","settings":{"a b":"\"","wide":"1"}}],"goals":["fell"]})");
    BothWays("a coverage", PluginTrainingCoverage{true, "flat ground"}, R"({"covered":true,"trained_on":"flat ground"})");

    PluginTaskDescription tasks;
    const char* groups[] = {"observations", "rewards", "ends", "start", "actions"};
    const char* parameters[] = {"number", "numbers", "choice", "flag", "part", "parts", "text"};
    json kind_list = json::array();
    for (int g = 0; g < kPluginTaskGroupCount; ++g) {
        PluginTaskTermKind kind{static_cast<PluginTaskGroup>(g), "speed", "Speed", "How fast", {}};
        json parameter_list = json::array();
        for (int p = 0; g == 0 && p < 7; ++p) {
            kind.parameters.push_back({"axis", "Axis", "Which", static_cast<PluginTaskParameterKind>(p), "body", {{"x", "X"}}, 3,
                                       "m", true, "x"});
            parameter_list.push_back({{"key", "axis"}, {"label", "Axis"}, {"description", "Which"}, {"kind", parameters[p]},
                                      {"part_kind", "body"}, {"options", {{{"value", "x"}, {"label", "X"}}}}, {"count", 3},
                                      {"unit", "m"}, {"required", true}, {"default", "x"}});
        }
        tasks.kinds.push_back(kind);
        kind_list.push_back({{"group", groups[g]}, {"kind", "speed"}, {"label", "Speed"}, {"description", "How fast"},
                             {"parameters", parameter_list}});
    }
    tasks.file_extension = ".task.json";
    tasks.file_label = "Task";
    tasks.models_panel_id = "robots";
    BothWays("tasks", tasks,
             json({{"kinds", kind_list}, {"fields", json::array()}, {"file_extension", ".task.json"}, {"file_label", "Task"},
                   {"models_panel", "robots"}})
                 .dump()
                 .c_str());
    BothWays("task models", text::TaskModels{{{"go1.xml", "Go1"}}}, R"({"models":[{"reference":"go1.xml","label":"Go1"}]})");
    PluginTaskCheck check;
    check.fits = true;
    check.message = "Fits";
    check.group = 1;
    check.term = 2;
    check.key = "body";
    check.terms = {{}, {{"n", "v", "d"}}};
    check.group_notes = {"", "46"};
    check.parts = {{"body", {"trunk"}, "From the model"}};
    check.advice = "A";
    BothWays("a checked task", check,
             R"({"fits":true,"message":"Fits","group":1,"term":2,"key":"body","terms":[[],[{"note":"n","value":"v","detail":"d"}]],
                 "group_notes":["","46"],"parts":[{"kind":"body","names":["trunk"],"note":"From the model"}],"advice":"A"})");

    BothWays("stats", text::Stats{{{"Level", "2", "rising"}}}, R"({"stats":[{"label":"Level","value":"2","note":"rising"}]})");
    BothWays("a label", PluginShownCopyLabel{"Update 3", "Training", {{"Networks of", "3"}}, true},
             R"({"subtitle":"Update 3","status":"Training","rows":[["Networks of","3"]],"watch_only":true})");
    BothWays("a selection", text::Selected{7}, R"({"width":7})");
    BothWays("a question", text::Question{"Line-v0", {{"a", "1"}}, {{"b", "2"}}, {{"c", "3"}}, 4, "t", "p"},
             R"({"environment":"Line-v0","settings":{"a":"1"},"trained":{"b":"2"},"played":{"c":"3"},"count":4,"task":"t","path":"p"})");
    BothWays("a question to a batch", text::BatchQuestion{{"x", "y"}, 2, "Best"}, R"({"names":["x","y"],"copy":2,"name":"Best"})");
}

// What a key that is not there stands for. Plugins leave keys out, so these are as frozen as the keys:
// changing the C++ struct's own default must not change what an old plugin says.
template <class T> void Default(const char* what, const char* expected) {
    T read;
    std::string error;
    Check(text::Reader::Read("{}", read, error), std::string(what) + " without keys is not read: " + error);
    Check(json::parse(text::Writer::Text(read), nullptr, false) == json::parse(expected),
          std::string(what) + " without keys is " + text::Writer::Text(read));
}

void CheckDefaults() {
    Default<text::EnvironmentList>("a list of environments", R"({"environments":[]})");
    Default<text::TaskModels>("a list of task models", R"({"models":[]})");
    Default<text::Stats>("a list of numbers", R"({"stats":[]})");
    Default<text::Selected>("a selection", R"({"width":0})");
    Default<text::Question>("a question", R"({"environment":"","settings":{},"trained":{},"played":{},"count":0,"task":"","path":""})");
    Default<text::BatchQuestion>("a question to a batch", R"({"names":[],"copy":-1,"name":""})");
    Default<PluginSettingOption>("an option", R"({"value":"","label":""})");
    // null: no limit
    Default<PluginEnvironmentSetting>("a setting", R"({"key":"","label":"","default":"","description":"","kind":"number",
        "options":[],"section":"","min":null,"max":null,"unit":""})");
    Default<PluginEnvironmentStat>("a number", R"({"label":"","value":"","note":""})");
    Default<PluginShownCopyLabel>("a label", R"({"subtitle":"","status":"","rows":[],"watch_only":false})");
    Default<PluginEnvironmentRewardTerm>("a reward term", R"({"name":"","note":""})");
    Default<PluginEnvironmentQuantity>("a quantity", R"({"name":"","label":"","group":"","description":"","size":1,"unit":""})");
    Default<PluginObservationGroup>("a group", R"({"name":"","size":1,"unit":"","policy_sees":true})");
    Default<PluginEnvironmentAction>("an action",
                                     R"({"name":"","unit":"","low":null,"high":null,"choices":0,"choice_names":[]})");
    Default<PluginEnvironmentInfo>("an environment", R"({"id":"","name":"","description":"","category":"","observation":[],
        "actions":[],"max_episode_steps":0,"step_seconds":0,"view_panel":"","settings":[],"reward_terms":[],"endings":[],
        "task_setting":"","quantities":[],"restarts_copies":false})");
    Default<PluginEnvironmentRule>("a rule", R"({"kind":"start","name":"","text":"","unit":"","size":1})");
    Default<PluginEnvironmentRules>("rules", R"({"physics":"","source":"","rules":[]})");
    Default<PluginEvaluationCondition>("a condition", R"({"name":"","text":"","settings":{}})");
    Default<PluginEnvironmentEvaluation>("an evaluation", R"({"conditions":[],"goals":[]})");
    Default<PluginTrainingCoverage>("a coverage", R"({"covered":false,"trained_on":""})");
    Default<PluginTaskParameter>("a parameter", R"({"key":"","label":"","description":"","kind":"number","part_kind":"",
        "options":[],"count":0,"unit":"","required":false,"default":""})");
    Default<PluginTaskTermKind>("a term kind", R"({"group":"observations","kind":"","label":"","description":"","parameters":[]})");
    Default<PluginTaskDescription>("tasks", R"({"kinds":[],"fields":[],"file_extension":"","file_label":"","models_panel":""})");
    Default<PluginTaskModel>("a task model", R"({"reference":"","label":""})");
    Default<PluginTaskParts>("parts", R"({"kind":"","names":[],"note":""})");
    Default<PluginTaskTermSummary>("a term's summary", R"({"note":"","value":"","detail":""})");
    Default<PluginTaskCheck>("a checked task", R"({"fits":false,"message":"","group":-1,"term":-1,"key":"","terms":[],
        "group_notes":[],"parts":[],"advice":""})");
}

void CheckReading() {
    const auto refused = [](const std::string& given, const std::string& reason) {
        text::EnvironmentList list;
        std::string error;
        const bool read = text::Reader::Read(given, list, error);
        Check(!read && error == reason, given + ": expected '" + reason + "', got '" + error + "'");
    };
    refused(R"({"environments":[{},{},{"settings":[{"min":"a"}]}]})", "environments[2].settings[0].min is not a number");
    refused(R"({"environments":{}})", "environments is not a list");
    refused("[]", "the text is not an object");
    refused(R"({"environments":[{"id":3}]})", "environments[0].id is not text");
    refused(R"({"environments":[{"restarts_copies":1}]})", "environments[0].restarts_copies is not true or false");
    refused(R"({"environments":[{"max_episode_steps":1.5}]})", "environments[0].max_episode_steps is not a whole number in range");
    refused(R"({"environments":[{"max_episode_steps":3e9}]})", "environments[0].max_episode_steps is not a whole number in range");
    refused(R"({"environments":[{"step_seconds":1e999}]})",
            "environments[0].step_seconds is a number too large or too small to hold");
    refused(R"({"environments":[{"actions":[{"low":-1e39}]}]})",
            "environments[0].actions[0].low is a number too large or too small to hold");
    refused(R"({"environments":[{"settings":[{"kind":"slider"}]}]})",
            "environments[0].settings[0].kind is 'slider', a kind this side does not know");
    refused("{\"environments\":[{\"name\":\"caf\xE9\"}]}", "environments[0].name is not UTF-8");
    refused("", "it is not JSON at byte 0");
    refused("{} {}", "it is not JSON at byte 3");
    refused(R"({"environments":[{}],})", "it is not JSON at byte 21");
    refused(R"({"later":)" + std::string(100, '[') + std::string(100, ']') + "}", "later" + [] {
        std::string places;
        for (int i = 0; i < 63; ++i) places += "[0]";
        return places;
    }() + " is too deep");

    const auto info = [](const std::string& given) {
        text::EnvironmentList list;
        std::string error;
        const bool read = text::Reader::Read(R"({"environments":[)" + given + "]}", list, error);
        Check(read && list.environments.size() == 1, given + ": " + error);
        return read && !list.environments.empty() ? list.environments[0] : PluginEnvironmentInfo{};
    };
    const auto later = info(R"({"a":{"b":[1,-2.5e-3,true,false,null,"x",{"c":[]}]},"id":"Line","max_episode_steps":null})");
    Check(later.id == "Line" && later.max_episode_steps == 0, "keys it does not know are skipped, null is the default");
    const auto spoken = info(R"({"name":"\u0041\u00e9\u20ac\ud83d\ude00\/\b\f"})");
    Check(spoken.name == "A\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80/\b\f", "escaped characters are read");
    // A limit keeps its bits, whatever they are
    for (const float limit : {0.1f, 1.0f / 3.0f, std::numeric_limits<float>::max(), std::numeric_limits<float>::min(),
                              std::numeric_limits<float>::denorm_min(), -0.0f, 16777217.0f}) {
        PluginEnvironmentInfo one;
        one.actions = {{.low = -limit, .high = limit}};
        const auto back = info(text::Writer::Text(one));
        Check(back.actions.size() == 1 && back.actions[0].low == -limit && back.actions[0].high == limit &&
                  std::signbit(back.actions[0].high) == std::signbit(limit),
              "the limit " + std::to_string(limit) + " keeps its bits");
    }
    const auto open = info(R"({"actions":[{"low":-2}]})");
    Check(open.actions[0].low == -2.0f && open.actions[0].high == std::numeric_limits<float>::infinity(),
          "a limit that is not given is none");
    const auto range = info(R"({"settings":[{"key":"slope","max":10},{"key":"load","min":1}]})").settings;
    Check(range.size() == 2 && std::isinf(range[0].min) && range[0].max == 10.0 && range[1].min == 1.0 && std::isinf(range[1].max),
          "a setting's range may have one side");
}

// Whether nlohmann finds it to be JSON. It cannot tell for a text with a number too large for a double: JSON
// allows one (under a key nobody knows it is skipped), and nlohmann stops there.
std::optional<bool> IsJson(const std::string& given) {
    try {
        return !json::parse(given).is_discarded();
    } catch (const json::out_of_range&) {
        return std::nullopt;
    } catch (const json::exception&) {
        return false;
    }
}

// Damaged text: nothing is accepted that is not JSON, and nothing breaks
void CheckDamagedText() {
    PluginEnvironmentInfo info;
    info.id = "Line-v0";
    info.name = "\xC3\xA9 \"x\"";
    info.observation = {{"State", 2, "m"}};
    info.actions = {{.low = -1.25f, .high = 1e6f}};
    info.settings = {{"a", "A", "1", "D", PluginSettingKind::Flag, {{"v", "l"}}}};
    const std::string whole = text::Writer::Text(text::EnvironmentList{{info}});
    text::EnvironmentList list;
    std::string error;
    for (size_t size = 0; size < whole.size(); ++size)
        Check(!text::Reader::Read(std::string_view(whole).substr(0, size), list, error) && !error.empty(),
              "text cut at " + std::to_string(size) + " is refused");
    std::mt19937 random(1);
    const std::string bytes = "\"\\{}[],:0123456789eE+-.untrfalse \n\x01\xC3\xA9\xFF";
    int accepted = 0;
    for (int n = 0; n < 60000; ++n) {
        std::string damaged = whole;
        for (uint32_t change = random() % 3 + 1; change > 0; --change) {
            const size_t at = random() % damaged.size();
            const char byte = bytes[random() % bytes.size()];
            switch (random() % 3) {
                case 0: damaged[at] = byte; break;
                case 1: damaged.insert(at, 1, byte); break;
                default: damaged.erase(at, random() % 4 + 1);
            }
        }
        const bool read = text::Reader::Read(damaged, list, error);
        accepted += read;
        const std::optional<bool> is_json = IsJson(damaged);
        if (read != error.empty() || (read && is_json == false)) {
            Check(false, "damaged text is read, though it is not JSON: " + damaged);
            break;
        }
        if (!read && error.find("not JSON") != std::string::npos && is_json == true) {
            Check(false, "JSON is refused as not JSON (" + error + "): " + damaged);
            break;
        }
    }
    // The one that random damage finds seldom
    Check(text::Reader::Read(R"({"later":1e506,"environments":[]})", list, error), "a number nobody asks for is skipped: " + error);
    Check(accepted > 1000, "some damage leaves it readable: " + std::to_string(accepted));
}

// ---------------------------------------------------------------- plugins that answer wrongly

// A plugin whose functions the test sets
struct Wrong {
    std::function<int32_t(const std::string& question, const CyxwizText* say)> answer;
    CyxwizEnvironmentBatch batch{};
    const CyxwizEnvironmentBatch* gives = nullptr;  // in place of `batch`, when set
    int released = 0;
    CyxwizEnvironmentApi api{CYXWIZ_ENVIRONMENT_API_VERSION, sizeof(CyxwizEnvironmentApi), this, &Ask, &Create, &Extension, &Close};

    static int32_t Ask(void* self, const char* question, const char*, const CyxwizText* say) {
        return static_cast<Wrong*>(self)->answer(question, say);
    }
    static int32_t Create(void* self, const char*, const CyxwizEnvironmentBatch** batch, const CyxwizText* say) {
        auto& wrong = *static_cast<Wrong*>(self);
        const int32_t reply = wrong.answer("create", say);
        if (reply == CYXWIZ_DONE && wrong.gives) *batch = wrong.gives;
        else if (reply == CYXWIZ_DONE && wrong.batch.size) *batch = &wrong.batch;
        return reply;
    }
    static const void* Extension(void*, const char*) { return nullptr; }
    static void Close(void*) {}
};

int32_t Say(const CyxwizText* say, const std::string& words, int32_t reply = CYXWIZ_DONE) {
    say->write(say->to, words.data(), words.size());
    return reply;
}

constexpr const char* kId = "com.example.wrong";
constexpr const char* kLine = R"({"id":"Line-v0","name":"Line","observation":[{"name":"x"}],"actions":[{}]})";

void CheckWrongPlugins() {
    auto& registry = PluginEnvironmentRegistry::Instance();
    const size_t before = registry.GetCount();
    const auto offered = [&](const CyxwizEnvironmentApi* api, PluginReply reply, const std::string& words) {
        const auto offer = registry.Register(kId, api, nullptr);
        Check(offer.reply == reply && offer.words.find(words) != std::string::npos && offer.listed == 0,
              "expected '" + words + "', got '" + offer.words + "'");
    };
    Wrong wrong;
    offered(nullptr, PluginReply::Refused, "It gives none.");
    auto api = wrong.api;
    api.version = 2;
    offered(&api, PluginReply::Refused, "They are for version 2 of plugin/environment_api.h, and this Engine reads version 1.");
    api = wrong.api;
    api.size = 16;
    offered(&api, PluginReply::Refused, "Not all of their functions are there.");
    api = wrong.api;
    api.create = nullptr;
    offered(&api, PluginReply::Refused, "Not all of their functions are there.");
    // Functions that are nowhere are the plugin's failure, not the Engine's
    offered(reinterpret_cast<const CyxwizEnvironmentApi*>(uintptr_t{8}), PluginReply::Refused,
            "They cannot be read: Plugin 'com.example.wrong' crashed during the reading of its environment functions");

    wrong.answer = [](const std::string&, const CyxwizText* say) { return Say(say, R"({"environments":[{"id":7}]})"); };
    offered(&wrong.api, PluginReply::Refused,
            "The plugin com.example.wrong gives an answer that cannot be read: environments[0].id is not text.");
    wrong.answer = [](const std::string&, const CyxwizText* say) { return Say(say, "No licence.", CYXWIZ_REFUSED); };
    offered(&wrong.api, PluginReply::Refused, "No licence.");
    wrong.answer = [](const std::string&, const CyxwizText* say) { return Say(say, "Why 7?", 7); };
    offered(&wrong.api, PluginReply::Refused, "Why 7?");
    // Its words in the PC's code page, as a system error in a Release's what() is
    wrong.answer = [](const std::string&, const CyxwizText* say) {
        return Say(say, "Acc\xE8s refus\xE9 \xC3\xA0 \xE2\x82", CYXWIZ_REFUSED);
    };
    offered(&wrong.api, PluginReply::Refused,
            "Acc\xEF\xBF\xBDs refus\xEF\xBF\xBD \xC3\xA0 \xEF\xBF\xBD\xEF\xBF\xBD");
    wrong.answer = [](const std::string&, const CyxwizText*) { return CYXWIZ_UNKNOWN; };
    offered(&wrong.api, PluginReply::NotOffered, "");
    wrong.answer = [](const std::string&, const CyxwizText* say) {
        const std::string much(size_t{1} << 20, ' ');
        for (int i = 0; i < 80; ++i) Say(say, much);
        return Say(say, "{}");
    };
    offered(&wrong.api, PluginReply::Refused, "says more than 64 MB at once");
    wrong.answer = [](const std::string&, const CyxwizText*) -> int32_t {
        volatile int* nowhere = nullptr;
        *nowhere = 1;
        return CYXWIZ_DONE;
    };
    offered(&wrong.api, PluginReply::Failed, "crashed during environments");
    Check(registry.GetCount() == before, "none of them adds an environment");

    // Copies that are not as described
    const auto listed = [](const std::string& question, const CyxwizText* say) {
        if (question == "environments") return Say(say, std::string(R"({"environments":[)") + kLine + "]}");
        if (question == "describe") return Say(say, kLine);
        return question == "create" ? CYXWIZ_DONE : CYXWIZ_UNKNOWN;
    };
    wrong.answer = listed;
    Check(registry.Register(kId, &wrong.api, nullptr).listed == 1, "a right one is added");
    const auto made = [&](const std::string& words) {
        std::string error;
        const bool none = registry.Create(std::string(kId) + ":Line-v0", {}, 2, error) == nullptr;
        Check(none && error.find(words) != std::string::npos, "expected '" + words + "', got '" + error + "'");
    };
    made("could not create Line");  // done, with no copies
    const CyxwizEnvironmentBatch good{
        sizeof(CyxwizEnvironmentBatch), &wrong, 2, 1, 1, 0, 0, 0,
        [](void*, uint64_t, float* out, const CyxwizText*) -> int32_t { return out[0] = out[1] = 0.0f, CYXWIZ_DONE; },
        [](void*, const CyxwizEnvironmentStep*, const CyxwizText* say) -> int32_t {
            return Say(say, "The rail is wet.", CYXWIZ_REFUSED);
        },
        [](void*, const uint8_t*, float*, const CyxwizText*) -> int32_t { return CYXWIZ_UNKNOWN; },
        [](void*, float*, float*, const CyxwizText*) -> int32_t { return CYXWIZ_UNKNOWN; },
        [](void*, const char*, const char*, const CyxwizText*) -> int32_t { return CYXWIZ_UNKNOWN; },
        [](void*, const char*) -> const void* { return nullptr; },
        [](void* self) { ++static_cast<Wrong*>(self)->released; }};
    wrong.batch = good;
    wrong.batch.step = nullptr;
    made("copies without all of their functions");
    Check(wrong.released == 1, "copies without a function are released all the same: their table has its release");
    wrong.batch = good;
    wrong.batch.size = 40;
    made("copies without all of their functions");
    Check(wrong.released == 1, "a table too short to hold a release is left alone");
    wrong.batch = good;
    wrong.batch.release = nullptr;
    made("copies without all of their functions");
    Check(wrong.released == 1, "as one without it");
    wrong.batch = good;
    wrong.batch.observation_size = 2;
    made("do not match the environment it describes");
    Check(wrong.released == 2, "copies that do not match are released");
    // A table that is nowhere is the plugin's failure, not the Engine's
    wrong.gives = reinterpret_cast<const CyxwizEnvironmentBatch*>(uintptr_t{8});
    made("crashed during create environments");
    wrong.gives = nullptr;
    // Copies made with more words than the Engine reads are not taken, and are given back
    wrong.batch = good;
    wrong.answer = [&](const std::string& question, const CyxwizText* say) -> int32_t {
        if (question != "create") return listed(question, say);
        const std::string much(size_t{1} << 20, ' ');
        for (int i = 0; i < 80; ++i) Say(say, much);
        return CYXWIZ_DONE;
    };
    made("says more than 64 MB at once");
    Check(wrong.released == 3, "copies made with too many words are released");
    wrong.answer = listed;
    wrong.batch = good;
    wrong.batch.reward_terms = 3;
    made("write 3 reward terms and 0 endings, but it describes 0 and 0");
    wrong.batch = good;
    wrong.batch.reserved = 1;
    made("with a number in `reserved`, which must be 0");
    wrong.batch = good;
    std::string error;
    {
        auto batch = registry.Create(std::string(kId) + ":Line-v0", {}, 2, error);
        Check(batch != nullptr, "right copies are made: " + error);
        float x[2], rewards[2];
        uint8_t ended[2], cut[2];
        const float push[2] = {};
        PluginEnvironmentStepBuffers out;
        out.observations = x;
        out.rewards = rewards;
        out.terminated = ended;
        out.truncated = cut;
        out.final_observations = x;
        Check(batch && batch->Reset(1, x, error) && !batch->Step(push, out, error) && error == "The rail is wet.",
              "a step that is refused says why: " + error);
        Check(batch && !batch->ShowCopy(0, error) && batch->Stats().empty(), "what they do not know is not offered");
        const uint8_t which[2] = {1, 0};
        Check(batch && !batch->RestartCopies(which, x, error) &&
                  error == "The plugin com.example.wrong did not restart copies of Line.",
              "nor started again: " + error);
    }
    Check(wrong.released == 6, "and they are released once");

    // A description that cannot be: the reason, whatever the list said
    for (const auto& [spaces, words] : std::initializer_list<std::pair<const char*, const char*>>{
             {R"("actions":[{}])", "it observes nothing"},
             {R"("observation":[{"name":""}],"actions":[{}])", "a group of its observation has no name"},
             {R"("observation":[{"name":"x","size":0}],"actions":[{}])", "the observation group 'x' has no numbers"},
             {R"("observation":[{"name":"push","policy_sees":false}],"actions":[{}])", "its policy sees nothing"},
             {R"("observation":[{"name":"x"},{"name":"push","policy_sees":false},{"name":"y"}],"actions":[{}])",
              "the observation group 'y' comes after one the policy does not see"},
             {R"("observation":[{"name":"x","size":2147483647},{"name":"y"}],"actions":[{}])",
              "it observes more numbers than can be counted"},
             {R"("observation":[{"name":"x"}])", "it takes no action"},
             {R"("observation":[{"name":"x"}],"actions":[{},{"choices":1}])", "action 1 needs 2 or more choices"},
             {R"("observation":[{"name":"x"}],"actions":[{"name":"gear","choices":3,"choice_names":["low"]}])",
              "the action 'gear' names 1 of its 3 choices"},
             {R"("observation":[{"name":"x"}],"actions":[{"low":1,"high":-1}])", "action 0 has its low limit above its high one"},
             {R"("observation":[{"name":"x"},{"name":"x"}],"actions":[{}])", "two observation groups are named 'x'"},
             {R"("observation":[{"name":"x"}],"actions":[{"name":"hip"},{},{},{"name":"hip"}])", "two actions are named 'hip'"},
             {R"("max_episode_steps":-1)", "its episode limit is below 0"},
             {R"("step_seconds":-0.02)", "its step takes less than 0 s"},
             {R"("settings":[{"label":"Slope"}])", "a setting has no key"},
             {R"("settings":[{"key":"slope","min":2,"max":1}])", "the setting 'slope' has its min above its max"},
             {R"("settings":[{"key":"slope"},{"key":"slope"}])", "two settings have the key 'slope'"},
             {R"("reward_terms":[{"name":"forward"},{"name":"forward"}])", "two reward terms are named 'forward'"},
             {R"("endings":["fell","fell"])", "two endings are named 'fell'"},
             {R"("quantities":[{"name":"speed"},{"name":"speed"}])", "two quantities are named 'speed'"}}) {
        wrong.answer = [&, given = std::string(R"({"id":"Line-v0","name":"Line",)") + spaces + "}"](
                           const std::string& question, const CyxwizText* say) {
            return question == "describe" ? Say(say, given) : listed(question, say);
        };
        PluginEnvironmentRegistry::Environment described;
        const bool refused = !registry.Describe(std::string(kId) + ":Line-v0", {}, described, error);
        Check(refused && error.find(std::string("described Line wrongly: ") + words) != std::string::npos,
              std::string("expected '") + words + "', got '" + error + "'");
    }
    registry.RemoveByPlugin(kId);
}

// ---------------------------------------------------------------- libraries that are only environments

// This run's own: two source trees may be tested at once
const fs::path& TestFolder() {
    static const fs::path folder =
        fs::temp_directory_path() / ("cyxwiz_test_plugin_environment_api_" + std::to_string(std::random_device{}()));
    return folder;
}

fs::path PluginFolder(const std::string& name, const fs::path& library, const std::string& permissions) {
    const fs::path folder = TestFolder() / name;
    fs::create_directories(folder);
    fs::copy_file(library, folder / library.filename(), fs::copy_options::overwrite_existing);
    const json file = {{"library", library.filename().string()}};
    std::ofstream(folder / "plugin.json") << json({{"id", "com.test." + name}, {"name", name}, {"version", "1.0.0"},
                                                   {"api_version", "1.9.0"}, {"permissions", json::parse(permissions)},
                                                   {"platforms", {{"windows", file}, {"linux", file}, {"macos", file}}}});
    return folder;
}

void CheckTask(const std::string& key) {
    cyxwiz::rl::TaskCheckSpec spec;
    spec.environment_key = key;
    const auto result = cyxwiz::rl::RunTaskCheck(spec);
    std::string wrong;
    for (const auto& finding : result.findings)
        if (finding.outcome == cyxwiz::rl::TaskCheckOutcome::Failed) wrong += finding.checked + ": " + finding.text + " ";
    Check(result.Verdict() == cyxwiz::rl::TaskCheckVerdict::Passed, key + " passes the task check: " + wrong);
}

std::unique_ptr<cyxwiz::IExecutableModel> Mlp(size_t in, size_t out, float output_gain) {
    auto model = std::make_shared<cyxwiz::SequentialModel>();
    model->Add<cyxwiz::LinearModule>(in, 32);
    model->Add<cyxwiz::TanhModule>();
    model->Add<cyxwiz::LinearModule>(32, out);
    auto executable = std::make_unique<cyxwiz::SequentialExecutableModel>(model);
    cyxwiz::rl::InitializeLikeStableBaselines3(*executable, output_gain);
    return executable;
}

cyxwiz::rl::TrainingEnvironment Training(const std::shared_ptr<EnvironmentBatch>& batch) {
    cyxwiz::rl::TrainingEnvironment environment;
    environment.info = batch->Info();
    environment.count = batch->Count();
    environment.reset = [batch](uint64_t seed, float* out, std::string& why) { return batch->Reset(seed, out, why); };
    environment.step = [batch](const float* actions, const PluginEnvironmentStepBuffers& out, std::string& why) {
        return batch->Step(actions, out, why);
    };
    return environment;
}

// What a learner would learn wrongly it refuses, before it trains
void CheckNotLearned(const std::string& key, const std::string& words) {
    std::string error;
    const std::shared_ptr<EnvironmentBatch> batch = PluginEnvironmentRegistry::Instance().Create(key, {}, 2, error);
    Check(batch != nullptr, key + ": " + error);
    if (!batch) return;
    const auto environment = Training(batch);
    const auto observed = static_cast<size_t>(environment.info.ObservationSize());
    cyxwiz::rl::PpoTrainer trainer(environment, Mlp(observed, 2, 0.01f), Mlp(observed, 1, 1.0f), {});
    Check(!trainer.Train(nullptr, error) && error == words, "expected '" + words + "', got '" + error + "'");
}

// PPO finds which side the light is on: 25 of 25, where guessing gives 12.5
void CheckTrains(const std::string& key) {
    std::string error;
    const std::shared_ptr<EnvironmentBatch> batch = PluginEnvironmentRegistry::Instance().Create(key, {}, 8, error);
    Check(batch != nullptr, key + ": " + error);
    if (!batch) return;
    cyxwiz::SeedCurrentArrayFireRandomEngine(1);
    const auto environment = Training(batch);
    cyxwiz::rl::PpoConfig config;
    config.n_steps = 128;
    config.batch_size = 64;
    config.total_timesteps = 16384;
    config.learning_rate = 3e-3f;
    config.seed = 1;
    float first = -1.0f, last = -1.0f;
    cyxwiz::rl::PpoTrainer trainer(environment, Mlp(1, 2, 0.01f), Mlp(1, 1, 1.0f), config);
    const bool trained = trainer.Train(
        [&](const cyxwiz::rl::PpoUpdateMetrics& m) {
            last = m.mean_episode_return;
            if (first < 0.0f) first = last;
        },
        error);
    Check(trained && first < 18.0f && last > 23.0f,
          "PPO learns it: from " + std::to_string(first) + " to " + std::to_string(last) + " of 25. " + error);
}

// A plugin of tasks alone, through the C++ classes. It counts the checks that come while another is answered.
struct TasksAlone final : ITaskProvider {
    PluginTaskDescription DescribeTasks() override { return {}; }
    std::vector<PluginTaskModel> GetTaskModels() override { return {}; }
    PluginTaskCheck CheckTask(const std::string&) override {
        if (inside.fetch_add(1) != 0) ++together;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        --inside;
        ++asked;
        return {};
    }
    std::atomic<int> inside{0}, together{0}, asked{0};
    bool WriteTaskFile(const std::string&, const std::string&, std::string&) override { return false; }
    bool ReadTaskFile(const std::string&, std::string&, std::string&) override { return false; }
};

// It has no environments, says so to each question about them, and still answers about its tasks
void CheckTasksAlone() {
    TasksAlone tasks;
    PluginEnvironments plugin(nullptr, nullptr, nullptr, &tasks);
    const std::string id = "com.example.tasks";
    auto& registry = PluginEnvironmentRegistry::Instance();
    const size_t before = registry.GetCount();
    const auto offer = registry.Register(id, plugin.Api(), nullptr);
    Check(offer.reply == PluginReply::NotOffered && offer.listed == 0 && registry.GetCount() == before,
          "a plugin of tasks alone offers no environments: " + offer.words);
    const EnvironmentClient client(id, plugin.Api(), nullptr);
    text::Question asked;
    asked.environment = "Line-v0";
    asked.count = 1;
    PluginReply reply = PluginReply::Done;
    std::string words;
    const bool none = client.Create(asked, reply, words) == nullptr;
    Check(none && reply == PluginReply::Refused && words == "This plugin has no environments.",
          "it makes none, and says so: " + words);
    PluginEnvironmentInfo info;
    reply = client.Ask("describe", asked, info, words);
    Check(reply == PluginReply::NotOffered, "it describes none: " + words);
    PluginTaskDescription described;
    reply = client.Ask("tasks", {}, described, words);
    Check(reply == PluginReply::Done, "it still answers about its tasks: " + words);

    // Its task questions come to it one at a time, whichever threads ask them: the door promises it
    auto& task_registry = PluginTaskRegistry::Instance();
    Check(task_registry.Register(id, plugin.Api(), nullptr).reply == PluginReply::Done, "its tasks are added");
    std::vector<std::thread> askers;
    for (int i = 0; i < 4; ++i)
        askers.emplace_back([&] {
            for (int n = 0; n < 5; ++n) {
                PluginTaskCheck checked;
                std::string why;
                task_registry.Check(id, "{}", checked, why);
            }
        });
    for (auto& asker : askers) asker.join();
    Check(tasks.asked == 20 && tasks.together == 0,
          "its tasks are asked one at a time: " + std::to_string(tasks.together.load()) + " of " +
              std::to_string(tasks.asked.load()) + " checks came during another");
    task_registry.RemoveByPlugin(id);
}

void CheckEnvironmentOnlyPlugins() {
    auto& manager = PluginManager::Instance();
    auto& registry = PluginEnvironmentRegistry::Instance();
    const auto start = [&](const std::string& name, const fs::path& folder) {
        const bool started = manager.LoadPlugin(folder) && manager.InitializePlugin("com.test." + name);
        const auto* plugin = manager.GetLoadedPlugin("com.test." + name);
        Check(plugin != nullptr, name + " is loaded");
        return std::pair(started, plugin);
    };
    {
        const fs::path folder = PluginFolder("rail", C_PLUGIN, R"(["Training"])");
        const auto [started, plugin] = start("rail", folder);
        Check(started && plugin && plugin->skipped_nodes.empty(), "a plugin written in C starts, with no fingerprint asked");
        CheckTask("com.test.rail:Rail-v0");
        std::string error;
        auto batch = registry.Create("com.test.rail:Rail-v0", {}, 3, error);
        manager.UnloadPlugin("com.test.rail");
        PluginEnvironmentRegistry::Environment gone;
        Check(!registry.Find("com.test.rail:Rail-v0", gone), "its environment goes with it");
        float places[3] = {9.0f, 9.0f, 9.0f};
        Check(batch && batch->Reset(3, places, error) && places[0] <= 0.5f && places[2] >= -0.5f,
              "copies that still run keep its library: " + error);
        Check(!fs::exists(folder / "closed.txt"), "it is not closed while copies of it run");
        // Started again while the library of the first start is still held: the same one, on Windows
        const auto [again, second] = start("rail", folder);
        Check(again && second, "it starts again before the first start is closed");
        const auto closed = [&] {
            std::string said;
            std::getline(std::ifstream(folder / "closed.txt"), said);
            return said;
        };
        batch.reset();
        Check(closed() == "closed 0", "it is closed after the last of them is released: '" + closed() + "'");
        fs::remove(folder / "closed.txt");
        CheckTask("com.test.rail:Rail-v0");
        Check(!fs::exists(folder / "closed.txt"), "closing the first start leaves the second as it was");
        manager.UnloadPlugin("com.test.rail");
        Check(closed() == "closed 0", "and the second is closed on its own: '" + closed() + "'");
    }
    const fs::path folder = PluginFolder("lights", CPP_PLUGIN, R"(["Training"])");
    {
        const auto [started, plugin] = start("lights", folder);
        Check(!started && plugin && plugin->state == PluginState::Failed,
              "a plugin whose class throws at its start does not start");
        manager.UnloadPlugin("com.test.lights");
    }
    std::ofstream(folder / "lights.txt") << 25;
    for (int time = 0; time < 2; ++time) {  // started, stopped and started again
        const auto [started, plugin] = start("lights", folder);
        Check(started && plugin && plugin->skipped_nodes.empty(), "a plugin written in C++ starts, and reads its own folder");
        CheckTask("com.test.lights:Lights-v0");
        std::string error;
        const float third[1] = {3.0f};
        float light[1], rewards[1];
        uint8_t ended[1], cut[1];
        PluginEnvironmentStepBuffers out;
        out.observations = out.final_observations = light;
        out.rewards = rewards;
        out.terminated = ended;
        out.truncated = cut;
        auto batch = registry.Create("com.test.lights:Lights-v0", {}, 1, error);
        Check(batch && batch->Reset(1, light, error) && !batch->Step(third, out, error) && error == "Say 0 (left) or 1 (right).",
              "what its code throws is the reason: " + error);
        batch.reset();
        if (time == 1) {
            CheckTrains("com.test.lights:Lights-v0");
            // Several choices, and numbers beside a choice, are played as they are described
            CheckTask("com.test.lights:Signals-v0");
            CheckTask("com.test.lights:Dimmer-v0");
            CheckNotLearned("com.test.lights:Signals-v0",
                            "Signals gives observations that only a value network may see ('Answer'), which the "
                            "Engine's learners do not use yet.");
            CheckNotLearned("com.test.lights:Dimmer-v0",
                            "Dimmer takes 2 actions a step with choices among them; the Engine's learners give one "
                            "choice, or numbers.");
        }
        manager.UnloadPlugin("com.test.lights");
    }
    {
        const auto [started, plugin] = start("quiet", PluginFolder("quiet", C_PLUGIN, "[]"));
        Check(started && plugin && plugin->skipped_nodes.size() == 1 &&
                  plugin->skipped_nodes[0] == "Environments: the plugin does not ask for the Training permission",
              "without the permission in plugin.json its environments are left out, with the reason");
        manager.UnloadPlugin("com.test.quiet");
    }
}

// ---------------------------------------------------------------- copies saved and taken back

// Counters: copy i of a batch reset with a seed starts at seed + i and counts on by its action. The ones
// that save give their counters as bytes and take them back (plugin/interfaces/i_environment_batch_state.h).
class Counters final : public IEnvironmentBatch, public IEnvironmentBatchState {
public:
    Counters(int count, bool saves) : saves_(saves), at_(static_cast<size_t>(count)) {}
    int Count() const override { return static_cast<int>(at_.size()); }
    int ObservationSize() const override { return 1; }
    int ActionSize() const override { return 1; }
    bool Reset(uint64_t seed, float* observations) override {
        for (size_t i = 0; i < at_.size(); ++i) observations[i] = at_[i] = static_cast<float>(seed + i);
        started_ = true;
        return true;
    }
    bool Step(const float* actions, const PluginEnvironmentStepBuffers& out) override {
        if (!started_) {
            error_ = "Reset the counters first.";
            return false;
        }
        for (size_t i = 0; i < at_.size(); ++i) {
            out.observations[i] = at_[i] += actions[i];
            out.rewards[i] = 1.0f;
            out.terminated[i] = out.truncated[i] = 0;
        }
        return true;
    }
    std::string LastError() const override { return error_; }
    void Release() override { delete this; }

    bool CanSaveState() const override { return saves_; }
    bool SaveState(std::vector<uint8_t>& state) override {
        if (jammed) throw std::runtime_error("The counters are jammed.");
        if (sealed) {
            error_ = "The counters are sealed.";
            return false;
        }
        if (hollow) return true;
        state.resize(at_.size() * sizeof(float));
        std::memcpy(state.data(), at_.data(), state.size());
        return true;
    }
    bool RestoreState(const uint8_t* state, size_t size) override {
        if (size != at_.size() * sizeof(float)) {
            error_ = "These are " + std::to_string(size / sizeof(float)) + " counters, not " + std::to_string(at_.size()) + ".";
            return false;
        }
        std::memcpy(at_.data(), state, size);
        started_ = true;
        return true;
    }

    static inline bool jammed = false;  // SaveState throws
    static inline bool sealed = false;  // SaveState says no
    static inline bool hollow = false;  // SaveState says yes and gives no bytes

private:
    const bool saves_;
    bool started_ = false;
    std::vector<float> at_;
    std::string error_;
};

struct CounterPlugin final : IEnvironmentProvider {
    std::vector<PluginEnvironmentInfo> GetEnvironments() override {
        PluginEnvironmentInfo saved;
        saved.id = "Counters-v0";
        saved.name = "Counters";
        saved.observation = {{"Count", 1}};
        saved.actions = {{.low = -1.0f, .high = 1.0f}};
        PluginEnvironmentInfo plain = saved;
        plain.id = "PlainCounters-v0";
        plain.name = "Plain counters";
        return {saved, plain};
    }
    PluginEnvironmentCreateResult CreateEnvironments(const std::string& id, const std::map<std::string, std::string>&,
                                                     int count) override {
        return {new Counters(count, id == "Counters-v0"), {}};
    }
};

// What a batch gives over some steps
struct Played {
    std::vector<float> observations, rewards, final_observations;
    std::vector<uint8_t> terminated, truncated;
    bool operator==(const Played&) const = default;
};

// Steps `batch` with `actions` (a row of the count's actions a step) and adds what it gives to `played`
bool Play(EnvironmentBatch& batch, int observation_size, const std::vector<std::vector<float>>& actions, Played& played,
          std::string& error) {
    const size_t count = static_cast<size_t>(batch.Count());
    std::vector<float> observations(count * static_cast<size_t>(observation_size)), final_observations(observations.size()),
        rewards(count);
    std::vector<uint8_t> terminated(count), truncated(count);
    PluginEnvironmentStepBuffers out;
    out.observations = observations.data();
    out.final_observations = final_observations.data();
    out.rewards = rewards.data();
    out.terminated = terminated.data();
    out.truncated = truncated.data();
    for (const auto& row : actions) {
        std::fill(final_observations.begin(), final_observations.end(), 0.0f);
        if (!batch.Step(row.data(), out, error)) return false;
        played.observations.insert(played.observations.end(), observations.begin(), observations.end());
        played.final_observations.insert(played.final_observations.end(), final_observations.begin(), final_observations.end());
        played.rewards.insert(played.rewards.end(), rewards.begin(), rewards.end());
        played.terminated.insert(played.terminated.end(), terminated.begin(), terminated.end());
        played.truncated.insert(played.truncated.end(), truncated.begin(), truncated.end());
    }
    return true;
}

// The C++ classes: a batch that is an IEnvironmentBatchState offers its state by name, and the Engine's batch
// saves and takes back through it
void CheckSavedCopiesOfClasses() {
    CounterPlugin counters;
    PluginEnvironments plugin(&counters);
    const std::string id = "com.example.counters";
    auto& registry = PluginEnvironmentRegistry::Instance();
    Check(registry.Register(id, plugin.Api(), nullptr).listed == 2, "the counters are added");

    // The functions themselves, as a plugin gives them
    {
        const EnvironmentClient client(id, plugin.Api(), nullptr);
        text::Question asked;
        asked.environment = "Counters-v0";
        asked.count = 2;
        PluginReply reply = PluginReply::Refused;
        std::string words;
        const CyxwizEnvironmentBatch* made = client.Create(asked, reply, words);
        Check(made != nullptr, "counters are made: " + words);
        if (made) {
            const auto* state = static_cast<const CyxwizEnvironmentState*>(made->extension(made->self, CYXWIZ_ENVIRONMENT_STATE_NAME));
            Check(state && state->size == sizeof(CyxwizEnvironmentState) && state->save && state->restore,
                  "a batch that is an IEnvironmentBatchState gives its state functions by their name");
            Check(!made->extension(made->self, "cyxwiz.environment.state.2") && !made->extension(made->self, "") &&
                      !made->extension(made->self, nullptr),
                  "and nothing by another name");
            ReleaseEnvironmentBatch(id, made);
        }
        asked.environment = "PlainCounters-v0";
        made = client.Create(asked, reply, words);
        Check(made && !made->extension(made->self, CYXWIZ_ENVIRONMENT_STATE_NAME),
              "a batch that says it cannot save gives none: " + words);
        if (made) ReleaseEnvironmentBatch(id, made);
    }

    std::string error;
    auto first = registry.Create(id + ":Counters-v0", {}, 3, error);
    auto second = registry.Create(id + ":Counters-v0", {}, 3, error);
    auto fewer = registry.Create(id + ":Counters-v0", {}, 2, error);
    auto plain = registry.Create(id + ":PlainCounters-v0", {}, 3, error);
    Check(first && second && fewer && plain, "batches of counters: " + error);
    if (!first || !second || !fewer || !plain) return;
    Check(first->CanSaveState() && !plain->CanSaveState(), "the Engine's batch knows which of them saves its copies");
    std::vector<uint8_t> state{1, 2, 3};
    Check(!plain->SaveState(state, error) && error == "Plain counters does not save its copies." && state.empty() &&
              !plain->RestoreState(state, error) && error == "Plain counters does not take saved copies back.",
          "one that does not is not asked: " + error);
    Check(!first->SaveState(state, error) && error == "Reset the environments before their copies are saved.",
          "copies are saved after a Reset: " + error);
    float at[3];
    const std::vector<std::vector<float>> moves{{1.0f, 0.5f, -1.0f}, {0.25f, 0.25f, 0.25f}};
    Played before, played_first, played_second;
    Check(first->Reset(5, at, error) && Play(*first, 1, moves, before, error) && first->SaveState(state, error) &&
              state.size() == 3 * sizeof(float),
          "counters save their copies: " + error);
    float saved[3] = {};
    if (state.size() == sizeof(saved)) std::memcpy(saved, state.data(), sizeof(saved));
    Check(saved[0] == 6.25f && saved[1] == 6.75f && saved[2] == 6.25f, "the bytes are the plugin's own, whole");
    // A batch that was never reset takes them and goes on as the first does
    Check(second->RestoreState(state, error) && Play(*first, 1, moves, played_first, error) &&
              Play(*second, 1, moves, played_second, error) && played_first == played_second &&
              played_second.observations.size() == 6 && played_second.observations[3] == 7.5f,
          "a batch that takes them back steps to the same numbers: " + error);
    Check(!fewer->RestoreState(state, error) && error == "These are 3 counters, not 2.",
          "the plugin's reason for refusing them is the Engine's: " + error);
    Played none;
    const uint8_t which[2] = {1, 0};
    Check(!Play(*fewer, 1, {{0.0f, 0.0f}}, none, error) &&
              error == "Reset the environments before stepping them: they did not take their saved copies back." &&
              !fewer->RestartCopies(which, at, error) && error == "Reset the environments before a copy is started again." &&
              !fewer->SaveState(state, error) && error == "Reset the environments before their copies are saved.",
          "copies that were refused wait for a Reset: " + error);
    Check(fewer->Reset(1, at, error) && Play(*fewer, 1, {{0.0f, 0.0f}}, none, error) && fewer->SaveState(state, error) &&
              state.size() == 2 * sizeof(float),
          "and go on after it: " + error);
    Counters::jammed = true;
    Check(!first->SaveState(state, error) && error == "The counters are jammed." && state.empty(),
          "what the plugin's code throws while it saves is the reason: " + error);
    Counters::jammed = false;
    Counters::sealed = true;
    state = {1, 2, 3};
    Check(!first->SaveState(state, error) && error == "The counters are sealed." && state.empty(),
          "as is what its code says of a save it refuses: " + error);
    Counters::sealed = false;
    Counters::hollow = true;
    state = {1, 2, 3};
    Check(!first->SaveState(state, error) && error == "The plugin " + id + " gave no bytes for the copies of Counters." &&
              state.empty() && Play(*first, 1, moves, played_first, error),
          "a save that says yes and gives no bytes has failed, and the batch goes on: " + error);
    Counters::hollow = false;
    Check(!first->RestoreState({}, error) && error == "No copies of Counters were saved." &&
              Play(*first, 1, moves, played_first, error),
          "no bytes are no copies: the plugin is not asked, and the batch goes on: " + error);
    first.reset();
    second.reset();
    fewer.reset();
    plain.reset();
    registry.RemoveByPlugin(id);
}

// A plugin written against the C functions, which gives them wrongly. Its state functions are the test's.
struct WrongState {
    static inline const CyxwizEnvironmentState* offers = nullptr;  // what its batches' `extension` answers
    static inline bool extension_crashes = false;
    static inline std::function<int32_t(const CyxwizBytes*, const CyxwizText*)> save;
    static inline std::function<int32_t(const uint8_t*, uint64_t, const CyxwizText*)> restore;
    static inline int saves = 0;

    static int32_t Save(void*, const CyxwizBytes* bytes, const CyxwizText* say) {
        ++saves;
        return save(bytes, say);
    }
    static int32_t Restore(void*, const uint8_t* bytes, uint64_t size, const CyxwizText* say) { return restore(bytes, size, say); }
    static const void* Extension(void*, const char* name) {
        if (extension_crashes) {
            volatile int* nowhere = nullptr;
            *nowhere = 1;
        }
        return name && std::string(name) == CYXWIZ_ENVIRONMENT_STATE_NAME ? offers : nullptr;
    }
};

void CheckSavedCopiesOfWrongPlugins() {
    auto& registry = PluginEnvironmentRegistry::Instance();
    Wrong wrong;
    wrong.answer = [](const std::string& question, const CyxwizText* say) {
        if (question == "environments") return Say(say, std::string(R"({"environments":[)") + kLine + "]}");
        if (question == "describe") return Say(say, kLine);
        return question == "create" ? CYXWIZ_DONE : CYXWIZ_UNKNOWN;
    };
    wrong.batch = {sizeof(CyxwizEnvironmentBatch), &wrong, 2, 1, 1, 0, 0, 0,
                   [](void*, uint64_t, float* out, const CyxwizText*) -> int32_t { return out[0] = out[1] = 0.0f, CYXWIZ_DONE; },
                   [](void*, const CyxwizEnvironmentStep* step, const CyxwizText*) -> int32_t {
                       for (int i = 0; i < 2; ++i) {
                           step->observations[i] = step->rewards[i] = 1.0f;
                           step->terminated[i] = step->truncated[i] = 0;
                       }
                       return CYXWIZ_DONE;
                   },
                   [](void*, const uint8_t*, float*, const CyxwizText*) -> int32_t { return CYXWIZ_UNKNOWN; },
                   [](void*, float*, float*, const CyxwizText*) -> int32_t { return CYXWIZ_UNKNOWN; },
                   [](void*, const char*, const char*, const CyxwizText*) -> int32_t { return CYXWIZ_UNKNOWN; },
                   &WrongState::Extension,
                   [](void* self) { ++static_cast<Wrong*>(self)->released; }};
    Check(registry.Register(kId, &wrong.api, nullptr).listed == 1, "a plugin of C functions is added");
    const std::string key = std::string(kId) + ":Line-v0";
    std::string error;
    const auto make = [&] { return registry.Create(key, {}, 2, error); };

    WrongState::offers = nullptr;
    auto batch = make();
    Check(batch && !batch->CanSaveState(), "copies that offer no state are trained on, and not saved: " + error);
    CyxwizEnvironmentState group{sizeof(CyxwizEnvironmentState), &WrongState::Save, &WrongState::Restore};
    WrongState::offers = &group;
    group.size = 16;
    batch = make();
    Check(batch && !batch->CanSaveState(), "state functions that are not all there are not called: " + error);
    group.size = sizeof(CyxwizEnvironmentState);
    group.restore = nullptr;
    batch = make();
    Check(batch && !batch->CanSaveState(), "nor a null one: " + error);
    group.restore = &WrongState::Restore;
    WrongState::offers = reinterpret_cast<const CyxwizEnvironmentState*>(uintptr_t{8});
    batch = make();
    Check(!batch && error.find("crashed during create environments") != std::string::npos,
          "state functions that are nowhere are the plugin's failure: " + error);
    WrongState::offers = &group;
    WrongState::extension_crashes = true;
    batch = make();
    Check(!batch && error.find("crashed during create environments") != std::string::npos,
          "as is an `extension` that crashes: " + error);
    WrongState::extension_crashes = false;

    batch = make();
    Check(batch && batch->CanSaveState(), "right state functions are taken: " + error);
    if (!batch) return;
    std::vector<uint8_t> state;
    float x[2];
    WrongState::saves = 0;
    WrongState::save = [](const CyxwizBytes*, const CyxwizText*) { return CYXWIZ_DONE; };
    Check(!batch->SaveState(state, error) && WrongState::saves == 0, "the plugin is not asked to save copies that were never reset");
    Check(batch->Reset(1, x, error), "its copies are reset: " + error);
    // Bytes in pieces, with pieces of nothing among them
    WrongState::save = [](const CyxwizBytes* bytes, const CyxwizText*) {
        const uint8_t pieces[] = {7, 8, 9};
        bytes->write(bytes->to, pieces, 2);
        bytes->write(bytes->to, nullptr, 0);
        bytes->write(bytes->to, pieces, 0);
        bytes->write(bytes->to, pieces + 2, 1);
        return CYXWIZ_DONE;
    };
    Check(batch->SaveState(state, error) && state == std::vector<uint8_t>{7, 8, 9}, "bytes given in pieces are joined: " + error);
    // A piece with a size and no address is the plugin's mistake: the save has failed, it is not fewer bytes
    WrongState::save = [](const CyxwizBytes* bytes, const CyxwizText*) {
        const uint8_t pieces[] = {7, 8, 9};
        bytes->write(bytes->to, pieces, 2);
        bytes->write(bytes->to, nullptr, 5);
        bytes->write(bytes->to, pieces + 2, 1);
        return CYXWIZ_DONE;
    };
    Check(!batch->SaveState(state, error) &&
              error == "The plugin com.example.wrong gave bytes at no address for the copies of Line." && state.empty(),
          "a piece with a size and no address fails the save: " + error);
    WrongState::save = [](const CyxwizBytes*, const CyxwizText*) { return CYXWIZ_DONE; };
    Check(!batch->SaveState(state, error) && error == "The plugin com.example.wrong gave no bytes for the copies of Line." &&
              state.empty(),
          "as does a save that gives no bytes: " + error);
    WrongState::save = [](const CyxwizBytes* bytes, const CyxwizText* say) {
        const uint8_t half[] = {1, 2};
        bytes->write(bytes->to, half, 2);
        return Say(say, "The disk of the rail is full.", CYXWIZ_REFUSED);
    };
    Check(!batch->SaveState(state, error) && error == "The disk of the rail is full." && state.empty(),
          "a save that is refused says why, and leaves no bytes: " + error);
    WrongState::save = [](const CyxwizBytes*, const CyxwizText*) { return CYXWIZ_UNKNOWN; };
    Check(!batch->SaveState(state, error) && error == "The plugin com.example.wrong did not save the copies of Line.",
          "one that gives no reason is named: " + error);
    WrongState::save = [](const CyxwizBytes*, const CyxwizText*) -> int32_t {
        volatile int* nowhere = nullptr;
        *nowhere = 1;
        return CYXWIZ_DONE;
    };
    Check(!batch->SaveState(state, error) &&
              error.find("The plugin com.example.wrong failed to save the copies of Line: ") == 0 &&
              error.find("crashed") != std::string::npos,
          "a save that crashes is the plugin's failure: " + error);
    // More than the Engine takes: the bytes past its limit are not even read
    WrongState::save = [](const CyxwizBytes* bytes, const CyxwizText*) {
        const uint8_t one = 1;
        bytes->write(bytes->to, &one, 1);
        bytes->write(bytes->to, &one, EnvironmentBatch::kMaxStateBytes);
        bytes->write(bytes->to, &one, 1);
        return CYXWIZ_DONE;
    };
    Check(!batch->SaveState(state, error) && error == "The plugin com.example.wrong gives more than 1 GB for the copies of Line." &&
              state.empty(),
          "copies of more than 1 GB are not taken: " + error);

    // Taken back: the plugin gets the bytes as they are
    static std::vector<uint8_t> given;
    WrongState::restore = [](const uint8_t* bytes, uint64_t size, const CyxwizText*) {
        given.assign(bytes, bytes + size);
        return CYXWIZ_DONE;
    };
    auto fresh = make();
    Played played;
    Check(fresh && fresh->RestoreState({4, 5, 6}, error) && given == std::vector<uint8_t>{4, 5, 6} &&
              Play(*fresh, 1, {{0.0f, 0.0f}}, played, error),
          "copies taken back are stepped without a Reset: " + error);
    given = {9};
    Check(!fresh->RestoreState({}, error) && error == "No copies of Line were saved." && given == std::vector<uint8_t>{9} &&
              Play(*fresh, 1, {{0.0f, 0.0f}}, played, error),
          "no bytes are not handed to the plugin, and the batch goes on: " + error);
    WrongState::restore = [](const uint8_t*, uint64_t, const CyxwizText* say) {
        return Say(say, "These are the copies of another rail.", CYXWIZ_REFUSED);
    };
    Check(batch->RestoreState({4, 5, 6}, error) == false && error == "These are the copies of another rail." &&
              !Play(*batch, 1, {{0.0f, 0.0f}}, played, error) &&
              error == "Reset the environments before stepping them: they did not take their saved copies back.",
          "copies that are refused back say why, and wait for a Reset: " + error);
    Check(batch->Reset(1, x, error) && Play(*batch, 1, {{0.0f, 0.0f}}, played, error), "which lets them go on: " + error);
    WrongState::restore = [](const uint8_t*, uint64_t, const CyxwizText*) -> int32_t {
        volatile int* nowhere = nullptr;
        *nowhere = 1;
        return CYXWIZ_DONE;
    };
    Check(!batch->RestoreState({4, 5, 6}, error) &&
              error.find("The plugin com.example.wrong failed to take back the copies of Line: ") == 0,
          "a restore that crashes is the plugin's failure: " + error);
    batch.reset();
    fresh.reset();
    WrongState::offers = nullptr;
    WrongState::save = nullptr;
    WrongState::restore = nullptr;
    registry.RemoveByPlugin(kId);
}

// The Engine's own Cart Pole: copies taken back go on bit for bit, and what is not theirs is refused
void CheckSavedCartPole() {
    auto& registry = PluginEnvironmentRegistry::Instance();
    const std::string key = "cyxwiz.builtin:CartPole-v1";
    std::string error;
    const auto make = [&](int count, const std::map<std::string, std::string>& settings = {}) {
        auto batch = registry.Create(key, settings, count, error);
        if (batch && !batch->SelectQuantities({"pole.angle", "episode.steps"}, error)) batch.reset();
        Check(batch != nullptr, "Cart Pole copies: " + error);
        return batch;
    };
    // Episodes of 20 steps: a copy pushed one way falls before, one pushed to and fro is cut at the limit
    const std::map<std::string, std::string> twenty{{"max_episode_steps", "20"}};
    auto first = make(5, twenty), second = make(5, twenty), running = make(5, twenty), fewer = make(4, twenty),
         longer_episodes = make(5, {{"max_episode_steps", "50"}});
    if (!first || !second || !running || !fewer || !longer_episodes) return;
    Check(first->CanSaveState(), "Cart Pole saves its copies");
    const auto pushes = [](int steps, int from) {
        std::vector<std::vector<float>> rows;
        for (int s = from; s < from + steps; ++s) {
            rows.emplace_back();
            for (int i = 0; i < 5; ++i) rows.back().push_back(i >= 3 ? static_cast<float>(i - 3) : static_cast<float>((s / (i + 1)) % 2));
        }
        return rows;
    };
    std::vector<float> start(20);
    Played before, on_first, on_second, on_running, other;
    std::vector<uint8_t> state, end_first, end_second;
    // On to the next step that ends an episode: the copies are saved with one of them at its end, whose last
    // numbers its final quantities still give
    int played = 133;
    bool stepped = first->Reset(7, start.data(), error) && Play(*first, 4, pushes(played, 0), before, error);
    const auto one_ended = [&] {
        for (size_t i = before.terminated.size() - 5; i < before.terminated.size(); ++i)
            if (before.terminated[i] || before.truncated[i]) return true;
        return false;
    };
    while (stepped && !one_ended() && played < 200) {
        stepped = Play(*first, 4, pushes(1, played), before, error);
        ++played;
    }
    Check(stepped && one_ended() && first->SaveState(state, error),
          "copies in the middle of their episodes are saved, one of them at its end: " + error);
    int fell = 0, cut = 0;
    for (const uint8_t ended : before.terminated) fell += ended;
    for (const uint8_t ended : before.truncated) cut += ended;
    Check(fell > 5 && cut > 5, "episodes ended by a fall and at the step limit before: " + std::to_string(fell) + ", " + std::to_string(cut));
    float values[10] = {}, final_values[10] = {}, restored[10] = {}, restored_final[10] = {};
    Check(second->RestoreState(state, error) && first->ReadQuantities(values, final_values, error) &&
              second->ReadQuantities(restored, restored_final, error) && std::equal(values, values + 10, restored) &&
              std::equal(final_values, final_values + 10, restored_final) &&
              std::any_of(final_values, final_values + 10, [](float value) { return value != 0.0f; }),
          "a batch that takes them back has their quantities, and the last ones of the copy that ended: " + error);
    Check(Play(*first, 4, pushes(200, played), on_first, error) && Play(*second, 4, pushes(200, played), on_second, error) &&
              on_first == on_second && first->SaveState(end_first, error) && second->SaveState(end_second, error) &&
              end_first == end_second && !end_first.empty(),
          "and goes on to the same numbers, bit for bit, through episodes that end: " + error);
    // One that has run on its own takes them as well
    Check(running->Reset(99, start.data(), error) && Play(*running, 4, pushes(40, 3), other, error) &&
              running->RestoreState(state, error) && Play(*running, 4, pushes(200, played), on_running, error) &&
              on_running == on_first,
          "a batch that was already stepped takes them too: " + error);

    Check(!fewer->RestoreState(state, error) && error == "The saved copies are 5 of episodes of 20 steps; these are 4 of 20.",
          "copies of another count are refused: " + error);
    Check(!longer_episodes->RestoreState(state, error) &&
              error == "The saved copies are 5 of episodes of 20 steps; these are 5 of 50.",
          "as are those of other settings: " + error);
    const auto refused = [&](std::vector<uint8_t> bytes, const std::string& words, const std::string& what) {
        auto batch = make(5, twenty);
        Check(batch && !batch->RestoreState(bytes, error) && error == words, what + ": " + error);
    };
    refused({}, "No copies of Cart Pole were saved.", "no bytes are no copies, and are not handed to Cart Pole");
    refused({'n', 'o', 't', ' ', 'm', 'i', 'n', 'e', 0, 0, 0, 0}, "These are not the saved copies of a Cart Pole of this Engine.",
            "nor are another program's");
    refused(std::vector<uint8_t>(state.begin(), state.end() - 1), "The saved copies of Cart Pole are damaged.",
            "copies cut short are refused");
    auto longer = state;
    longer.push_back(0);
    refused(longer, "The saved copies of Cart Pole are damaged.", "as are copies with more behind them");
    auto not_a_number = state;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::memcpy(not_a_number.data() + 12, &nan, sizeof(nan));  // the first copy's cart position
    refused(not_a_number, "The saved copies of Cart Pole are damaged.", "and copies that hold what is not a number");
    // After the 12 bytes of the head each copy is 81: its steps are at byte 40, and its last one says whether it
    // ended in the step before
    const auto with_steps = [&](int32_t steps) {
        auto bytes = state;
        std::memcpy(bytes.data() + 12 + 40, &steps, sizeof(steps));
        return bytes;
    };
    refused(with_steps(20), "The saved copies of Cart Pole are damaged.", "a copy at a step its episodes never reach");
    refused(with_steps(-1), "The saved copies of Cart Pole are damaged.", "or before its start");
    auto neither = state;
    neither[12 + 80] = 2;
    refused(neither, "The saved copies of Cart Pole are damaged.", "and a yes or no that is neither");

    // A batch that was running and did not take copies back is in no known state: every call but a Reset is
    // refused, and a Reset brings it back
    auto lost = make(5, twenty);
    if (!lost) return;
    float now[10] = {}, last[10] = {};
    const uint8_t which[5] = {1, 0, 0, 0, 0};
    std::vector<uint8_t> bytes{1, 2, 3};
    Played none;
    Check(lost->Reset(3, start.data(), error) && Play(*lost, 4, pushes(3, 0), none, error) &&
              lost->ReadQuantities(now, last, error) && !lost->RestoreState(neither, error) &&
              error == "The saved copies of Cart Pole are damaged.",
          "a running batch refuses damaged copies: " + error);
    Check(!lost->SaveState(bytes, error) && error == "Reset the environments before their copies are saved." && bytes.empty(),
          "after that its copies are not saved: " + error);
    Check(!lost->RestartCopies(which, start.data(), error) && error == "Reset the environments before a copy is started again.",
          "no copy is started again: " + error);
    Check(!lost->ReadQuantities(now, last, error) && error == "Reset the environments before their quantities are read.",
          "its quantities are not read: " + error);
    Check(!Play(*lost, 4, pushes(1, 3), none, error) &&
              error == "Reset the environments before stepping them: they did not take their saved copies back.",
          "and it is not stepped: " + error);
    Check(lost->Reset(3, start.data(), error) && lost->ReadQuantities(now, last, error) &&
              lost->RestartCopies(which, start.data(), error) && Play(*lost, 4, pushes(3, 0), none, error) &&
              lost->SaveState(bytes, error) && !bytes.empty(),
          "a Reset brings it back: " + error);
}

// A plugin's own library, written against the C++ classes: its copies are saved and taken back across the door
void CheckSavedCopiesOfLibrary() {
    auto& manager = PluginManager::Instance();
    auto& registry = PluginEnvironmentRegistry::Instance();
    const fs::path folder = PluginFolder("lamps", CPP_PLUGIN, R"(["Training"])");
    std::ofstream(folder / "lights.txt") << 5;  // episodes of five steps
    const bool started = manager.LoadPlugin(folder) && manager.InitializePlugin("com.test.lamps");
    Check(started, "a plugin whose batches save their copies starts");
    if (started) {
        std::string error;
        auto first = registry.Create("com.test.lamps:Lights-v0", {}, 2, error);
        auto second = registry.Create("com.test.lamps:Lights-v0", {}, 2, error);
        auto three = registry.Create("com.test.lamps:Lights-v0", {}, 3, error);
        std::vector<uint8_t> state;
        float seen[3];
        Played before, on_first, on_second;
        const std::vector<std::vector<float>> sides{{0.0f, 1.0f}, {1.0f, 1.0f}, {0.0f, 0.0f}, {1.0f, 0.0f}};
        Check(first && second && three && first->CanSaveState() && first->Reset(4, seen, error) &&
                  Play(*first, 1, sides, before, error) && first->SaveState(state, error) && !state.empty(),
              "its library saves its copies: " + error);
        Check(second && second->RestoreState(state, error) && Play(*first, 1, sides, on_first, error) &&
                  Play(*second, 1, sides, on_second, error) && on_first == on_second,
              "and a batch that takes them back goes on to the same numbers, through an episode's end: " + error);
        int cut = 0;
        for (const uint8_t ended : on_second.truncated) cut += ended;
        Check(cut == 2, "both copies' episodes ended on the way (" + std::to_string(cut) + ")");
        Check(three && !three->RestoreState(state, error) && error == "These are not the lights of 3 copies.",
              "what its code says of copies it refuses is the reason: " + error);
    }
    manager.UnloadPlugin("com.test.lamps");
}

// A plugin the Engine holds by its C++ class, which gives its environments through the same functions
void CheckMixedPlugin() {
    auto& manager = PluginManager::Instance();
    const fs::path folder = PluginFolder("mixed", MIXED_PLUGIN, R"(["Training"])");
    for (const bool old_way : {false, true}) {
        if (old_way) std::ofstream(folder / "old_way.txt") << "yes";
        const bool started = manager.LoadPlugin(folder) && manager.InitializePlugin("com.test.mixed");
        const auto* plugin = manager.GetLoadedPlugin("com.test.mixed");
        Check(started && plugin, "a plugin with environments beside its other parts starts");
        PluginEnvironmentRegistry::Environment found;
        const bool offered = PluginEnvironmentRegistry::Instance().Find("com.test.mixed:Counter-v0", found);
        if (!old_way) {
            Check(offered && plugin && plugin->skipped_nodes.empty(), "and offers its environment");
            CheckTask("com.test.mixed:Counter-v0");
        } else {
            Check(!offered && plugin && plugin->skipped_nodes.size() == 1 &&
                      plugin->skipped_nodes[0].find("not as an IEnvironmentProvider") != std::string::npos,
                  "one that gives them as before plugin API 1.9 is told how to give them now");
        }
        manager.UnloadPlugin("com.test.mixed");
    }
}

}  // namespace

int main() {
    CheckKeys();
    CheckDefaults();
    CheckReading();
    CheckDamagedText();
    CheckWrongPlugins();
    CheckSavedCopiesOfClasses();
    CheckSavedCopiesOfWrongPlugins();
    CheckSavedCartPole();
    CheckTasksAlone();
    CheckEnvironmentOnlyPlugins();
    CheckSavedCopiesOfLibrary();
    CheckMixedPlugin();
    std::error_code ignored;
    fs::remove_all(TestFolder(), ignored);
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("test_plugin_environment_api: all checks passed\n");
    return 0;
}
