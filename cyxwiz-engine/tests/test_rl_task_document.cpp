// The task document: the terms of the five task nodes, the task's settings
// and its own numbers, composed into the text a plugin's ITaskProvider reads
// and read back (TOFIX257 B1). No device, no plugin.

#include "core/rl/task_document.h"

#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace cyxwiz::rl;

int failures = 0;
void Check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

// The walking task's rewards, as the Rewards node keeps them
std::vector<TaskTerm> WalkRewards() {
    TaskTerm forward{"travel_speed", "forward", {}};
    forward.Set("body", TaskValue::Text("trunk"));
    forward.Set("axis", TaskValue::Text("x"));
    forward.Set("up_to", TaskValue::Setting("top_speed"));
    forward.Set("weight", TaskValue::Setting("forward_weight"));
    TaskTerm alive{"alive", "alive", {}};
    alive.Set("weight", TaskValue::Number(0.2));
    TaskTerm smooth{"action_rate", "smooth", {}};
    smooth.Set("weight", TaskValue::Setting("smooth_weight", -1.0));
    return {forward, alive, smooth};
}

std::vector<TaskSetting> WalkSettings() {
    TaskSetting top{"top_speed", "Top speed", 1.0, "m/s"};
    TaskSetting forward{"forward_weight", "Forward weight", 2.0};
    TaskSetting smooth{"smooth_weight", "Smooth action weight", 0.01};
    smooth.description = "How much a jerky action costs";
    smooth.has_min = true;
    smooth.has_max = true;
    smooth.max = 1.0;
    TaskSetting skip{"frame_skip", "Frame skip", 10.0};
    skip.integer = true;
    skip.has_min = true;
    skip.min = 1.0;
    return {top, forward, smooth, skip};
}

void CheckTerms() {
    const auto rewards = WalkRewards();
    const std::string text = WriteTaskTerms(rewards);
    Check(text ==
              R"([{"kind":"travel_speed","name":"forward","params":{"body":"trunk","axis":"x","up_to":{"setting":"top_speed","times":1.0},"weight":{"setting":"forward_weight","times":1.0}}},)"
              R"({"kind":"alive","name":"alive","params":{"weight":0.2}},)"
              R"({"kind":"action_rate","name":"smooth","params":{"weight":{"setting":"smooth_weight","times":-1.0}}}])",
          "a node's terms are written as a list, parameters in the order given: " + text);
    std::vector<TaskTerm> read;
    std::string error;
    Check(ReadTaskTerms(text, read, error) && read.size() == 3, "the terms are read back: " + error);
    bool same = read.size() == rewards.size();
    for (size_t i = 0; same && i < read.size(); ++i)
        same = read[i].kind == rewards[i].kind && read[i].name == rewards[i].name && read[i].params == rewards[i].params;
    Check(same, "what is read is what was written");
    Check(ReadTaskTerms("", read, error) && read.empty(), "a node with no text has no terms");

    // Every kind of value
    TaskTerm every{"random_target", "goal", {}};
    every.Set("low", TaskValue::Numbers({-0.5, 0.0, 0.25}));
    every.Set("joints", TaskValue::Texts({"hip", "knee"}));
    every.Set("none", TaskValue::Texts({}));
    every.Set("relative", TaskValue::Flag(true));
    every.Set("left_out", TaskValue{});
    const std::string every_text = WriteTaskTerms({every});
    Check(every_text.find("left_out") == std::string::npos, "a value that is not set is not written");
    Check(ReadTaskTerms(every_text, read, error) && read.size() == 1 && read[0].params.size() == 3, "every kind is read: " + error);
    Check(read[0].Find("low") && read[0].Find("low")->kind == TaskValue::Kind::Numbers &&
              read[0].Find("low")->numbers == std::vector<double>{-0.5, 0.0, 0.25},
          "a list of numbers");
    Check(read[0].Find("joints") && read[0].Find("joints")->texts == std::vector<std::string>{"hip", "knee"},
          "a list of names");
    Check(!read[0].Find("none") && every_text.find("none") == std::string::npos,
          "a list the user emptied is not written: the term then uses its default, as with no value");
    {
        // An empty list written by hand still reads (as no names)
        std::vector<TaskTerm> by_hand;
        Check(ReadTaskTerms(R"([{"kind":"k","name":"n","params":{"none":[]}}])", by_hand, error) && by_hand.size() == 1 &&
                  by_hand[0].Find("none") && by_hand[0].Find("none")->kind == TaskValue::Kind::Texts &&
                  by_hand[0].Find("none")->texts.empty(),
              "an empty list in the text reads as no names: " + error);
        // Text that is not UTF-8 (a name pasted from another encoding) is written, not thrown
        TaskTerm odd{"travel_speed", "f\xFFrward", {}};
        odd.Set("body", TaskValue::Text("tr\xE9nk"));
        const std::string odd_text = WriteTaskTerms({odd});
        Check(!odd_text.empty() && odd_text.find("travel_speed") != std::string::npos &&
                  odd_text.find("\xEF\xBF\xBD") != std::string::npos && ReadTaskTerms(odd_text, by_hand, error) &&
                  by_hand.size() == 1,
              "bytes that are not UTF-8 are written as the replacement character: " + odd_text);
    }
    Check(read[0].Find("relative") && read[0].Find("relative")->kind == TaskValue::Kind::Flag && read[0].Find("relative")->flag,
          "a flag");

    // Set keeps a parameter's place; Erase removes it
    TaskTerm term = rewards[0];
    term.Set("axis", TaskValue::Text("y"));
    Check(term.params.size() == 4 && term.params[1].first == "axis" && term.params[1].second.text == "y",
          "changing a parameter keeps its place");
    term.Erase("up_to");
    Check(term.params.size() == 3 && !term.Find("up_to") && term.Find("weight"), "a parameter is removed");

    // Text that is not a list of terms
    Check(!ReadTaskTerms("{", read, error) && error == "The node's terms cannot be read: the text is damaged.", "damaged text: " + error);
    Check(!ReadTaskTerms("{}", read, error) && error == "The node's terms must be a list of terms.", "not a list: " + error);
    Check(!ReadTaskTerms(R"([{"name":"x"}])", read, error) && error == "The node's terms, term 1 has no kind.", "no kind: " + error);
    Check(!ReadTaskTerms(R"([{"kind":"alive","params":{"weight":[1,"a"]}}])", read, error) &&
              error == "The node's terms, term 1: 'weight' is not a number, a word, a list of either, or a setting.",
          "a mixed list is no value: " + error);
    Check(!ReadTaskTerms(R"([{"kind":"alive","params":{"weight":{"times":2}}}])", read, error),
          "an object that names no setting is no value");
    Check(ReadTaskTerms(R"([{"kind":"alive","params":{"weight":{"setting":"w"}}}])", read, error) &&
              read[0].params[0].second == TaskValue::Setting("w", 1.0),
          "a setting without a factor is the setting itself: " + error);
}

void CheckSettingsAndFields() {
    const auto settings = WalkSettings();
    const std::string text = WriteTaskSettings(settings);
    Check(text ==
              R"([{"key":"top_speed","label":"Top speed","value":1.0,"unit":"m/s"},)"
              R"({"key":"forward_weight","label":"Forward weight","value":2.0},)"
              R"({"key":"smooth_weight","label":"Smooth action weight","value":0.01,"description":"How much a jerky action costs","min":0.0,"max":1.0},)"
              R"({"key":"frame_skip","label":"Frame skip","value":10.0,"min":1.0,"integer":true}])",
          "the settings are written with what they have: " + text);
    std::vector<TaskSetting> read;
    std::string error;
    Check(ReadTaskSettings(text, read, error) && read.size() == 4, "the settings are read back: " + error);
    Check(read[0].unit == "m/s" && !read[0].has_min && !read[0].has_max && !read[0].integer && read[2].has_min &&
              read[2].min == 0.0 && read[2].has_max && read[2].max == 1.0 &&
              read[2].description == "How much a jerky action costs" && read[3].integer && read[3].min == 1.0 && !read[3].has_max,
          "a setting keeps its unit, bounds, description and whole-number rule");
    Check(ReadTaskSettings("", read, error) && read.empty(), "no text, no settings");
    Check(!ReadTaskSettings(R"([{"key":"a"}])", read, error) && error == "Task setting 1 needs a key and a number.",
          "a setting without a number: " + error);
    Check(!ReadTaskSettings(R"({"a":1})", read, error) && error == "The task settings must be a list.", "not a list: " + error);

    const TaskValues fields = {{"frame_skip", TaskValue::Setting("frame_skip")}, {"max_episode_steps", TaskValue::Number(500)}};
    const std::string fields_text = WriteTaskFields(fields);
    Check(fields_text == R"({"frame_skip":{"setting":"frame_skip","times":1.0},"max_episode_steps":500.0})",
          "the task's own numbers: " + fields_text);
    TaskValues read_fields;
    Check(ReadTaskFields(fields_text, read_fields, error) && read_fields == fields, "and read back: " + error);
    Check(ReadTaskFields("", read_fields, error) && read_fields.empty(), "no text, no numbers");

    double value = 0.0;
    Check(ResolveTaskNumber(TaskValue::Number(0.2), settings, value) && value == 0.2, "a number is itself");
    Check(ResolveTaskNumber(TaskValue::Setting("smooth_weight", -1.0), settings, value) && value == -0.01,
          "a setting times its factor");
    Check(!ResolveTaskNumber(TaskValue::Setting("gone"), settings, value), "a setting that is not there");
    Check(!ResolveTaskNumber(TaskValue::Text("x"), settings, value), "a word is no number");
}

TaskDocument WalkDocument() {
    TaskDocument document;
    document.model = "menagerie:unitree_go1/scene.xml";
    document.fields = {{"frame_skip", TaskValue::Setting("frame_skip")}, {"max_episode_steps", TaskValue::Number(500)}};
    document.settings = WalkSettings();
    TaskTerm joints{"joint_positions", "joints", {}};
    document.groups[0] = {joints};
    document.groups[1] = WalkRewards();
    TaskTerm tipped{"tilt_beyond", "tipped_over", {}};
    tipped.Set("body", TaskValue::Text("trunk"));
    tipped.Set("angle", TaskValue::Number(1.0));
    document.groups[2] = {tipped};
    TaskTerm home{"keyframe", "keyframe", {}};
    home.Set("keyframe", TaskValue::Text("home"));
    document.groups[3] = {home};
    return document;
}

void CheckDocument() {
    const TaskDocument document = WalkDocument();
    const std::string text = WriteTaskDocument(document);
    Check(text.rfind(R"({"format":1,"model":"menagerie:unitree_go1/scene.xml","fields":{"frame_skip":)", 0) == 0,
          "the document starts with its format, model and numbers: " + text.substr(0, 90));
    Check(text.find(R"("observations":[{"kind":"joint_positions","name":"joints","params":{}}])") != std::string::npos &&
              text.find(R"("ends":[{"kind":"tilt_beyond","name":"tipped_over","params":{"body":"trunk","angle":1.0}}])") !=
                  std::string::npos &&
              text.find(R"("start":[{"kind":"keyframe","name":"keyframe","params":{"keyframe":"home"}}],"actions":[]})") !=
                  std::string::npos,
          "the five groups are written under their keys, an empty one as an empty list");
    TaskDocument read;
    std::string error;
    Check(ReadTaskDocument(text, read, error), "the document is read back: " + error);
    Check(read.model == document.model && read.fields == document.fields && read.settings.size() == 4 &&
              read.groups[0].size() == 1 && read.groups[1].size() == 3 && read.groups[2].size() == 1 &&
              read.groups[3].size() == 1 && read.groups[4].empty() && read.groups[1][0].params == document.groups[1][0].params,
          "with its model, numbers, settings and terms");
    Check(WriteTaskDocument(read) == text, "writing what was read gives the same text");
    Check(text.find("\"about\"") == std::string::npos && read.about.empty(), "a task that says nothing about itself writes no words");
    // What a plugin's task file says about itself travels with the task, as it was given
    TaskDocument named = document;
    named.about = {{"id", "Go1Walk"}, {"name", "Go1 walk"}, {"description", "Walk forward."}};
    const std::string named_text = WriteTaskDocument(named);
    Check(named_text.find(R"("about":{"id":"Go1Walk","name":"Go1 walk","description":"Walk forward."})") != std::string::npos,
          "the task's own words are written in their order");
    Check(ReadTaskDocument(named_text, read, error) && read.about == named.about && WriteTaskDocument(read) == named_text,
          "and read back as they were: " + error);
    Check(ReadTaskDocument(R"({"about":{"name":"A","version":3,"tags":["x"]}})", read, error) &&
              read.about == TaskWords({{"name", "A"}}),
          "of a task's words, only text is kept");
    TaskWords words;
    Check(WriteTaskWords({}).empty() && ReadTaskWords("", words, error) && words.empty(), "no words are no text");
    Check(WriteTaskWords(named.about) == R"({"id":"Go1Walk","name":"Go1 walk","description":"Walk forward."})" &&
              ReadTaskWords(WriteTaskWords(named.about), words, error) && words == named.about,
          "the words alone, as the Environment node keeps them");
    Check(!ReadTaskWords("{", words, error) && error == "What the task says about itself cannot be read: the text is damaged.",
          "damaged words: " + error);

    Check(ReadTaskDocument("{}", read, error) && read.model.empty() && read.groups[1].empty(), "an empty document is an empty task");
    Check(!ReadTaskDocument("[]", read, error) && error == "The task cannot be read: it is not a task document.", "a list: " + error);
    Check(!ReadTaskDocument("{\"format\":2}", read, error) &&
              error == "The task was written in a newer format than this Engine reads.",
          "a newer format: " + error);
    Check(!ReadTaskDocument(R"({"rewards":{"a":1}})", read, error) && error == "Rewards must be a list of terms.",
          "a group that is not a list: " + error);
    Check(!ReadTaskDocument(R"({"ends":[{"kind":"contact","params":{"bodies":[[1]]}}]})", read, error) &&
              error == "Ends, term 1: 'bodies' is not a number, a word, a list of either, or a setting.",
          "a value that is none: " + error);

    Check(std::string(TaskGroupKey(0)) == "observations" && std::string(TaskGroupKey(2)) == "ends" &&
              std::string(TaskGroupKey(3)) == "start" && std::string(TaskGroupLabel(4)) == "Actions" &&
              std::string(TaskGroupKey(5)).empty() && std::string(TaskGroupLabel(-1)).empty(),
          "the groups' keys and labels");
}

void CheckProblems() {
    TaskDocument document = WalkDocument();
    Check(FindTaskProblem(document).message.empty(), "the walking task has nothing the Engine can see wrong");

    auto broken = document;
    broken.model.clear();
    auto problem = FindTaskProblem(broken);
    Check(problem.message == "Pick the model the task is about." && problem.group == -1 && problem.term == -1,
          "no model: " + problem.message);

    broken = document;
    broken.groups[1][2].name = "alive";
    problem = FindTaskProblem(broken);
    Check(problem.message == "Reward 'alive': another term of the group has this name." && problem.group == 1 &&
              problem.term == 2 && problem.key == "name",
          "two terms of a group with one name: " + problem.message);

    broken = document;
    broken.groups[2][0].name = "alive";  // the same name in another group is fine
    Check(FindTaskProblem(broken).message.empty(), "a name is unique in its group only");

    broken = document;
    broken.groups[3][0].name.clear();
    problem = FindTaskProblem(broken);
    Check(problem.message == "Start term 1 has no name." && problem.group == 3 && problem.term == 0, "no name: " + problem.message);

    broken = document;
    broken.groups[0][0].kind.clear();
    problem = FindTaskProblem(broken);
    Check(problem.message == "Observation 'joints' has no kind." && problem.key == "kind", "no kind: " + problem.message);

    broken = document;
    broken.settings.erase(broken.settings.begin());  // top_speed, which 'forward' takes
    problem = FindTaskProblem(broken);
    Check(problem.message == "Reward 'forward': 'up_to' takes the task setting 'top_speed', which is not there." &&
              problem.group == 1 && problem.term == 0 && problem.key == "up_to",
          "a term that takes a removed setting: " + problem.message);

    broken = document;
    broken.settings.pop_back();  // frame_skip, which the task's own number takes
    problem = FindTaskProblem(broken);
    Check(problem.message == "'frame_skip' takes the task setting 'frame_skip', which is not there." && problem.group == -1,
          "a number of the task that takes a removed setting: " + problem.message);

    broken = document;
    broken.settings[1].key = "top_speed";
    Check(FindTaskProblem(broken).message == "Two task settings have the key 'top_speed'.", "two settings with one key");
    broken = document;
    broken.settings[1].key.clear();
    Check(FindTaskProblem(broken).message == "A task setting has no key.", "a setting without a key");

    const auto rewards = WalkRewards();
    Check(UniqueTaskTermName(rewards, "upright") == "upright" && UniqueTaskTermName(rewards, "alive") == "alive_2",
          "a new term's name is free in its group");
    auto more = rewards;
    more.push_back({"alive", "alive_2", {}});
    Check(UniqueTaskTermName(more, "alive") == "alive_3", "and counts on past the taken ones");
}

// The shipped hopper's task as CyxSim's plugin writes it for the nodes (its test_mujoco_environments
// keeps this text as out/graph_task/hopper.document.json and pins it as kCyxSimHopper), and the same
// task as the Engine writes it (kEngineHopper, which CyxSim's test reads): the two sides are tested on
// each other's text. When a writer changes, its test fails with the new text: copy it to both tests.
const char* const kCyxSimHopper =
    R"hop({"format":1,"model":"builtin:hopper.xml","about":{"id":"Hopper-v5","name":"Hopper")hop"
    R"hop(,"description":"Make a one-legged robot hop forward: forward speed plus a reward for staying up, minus a control cost.","category":"Locomotion"})hop"
    R"hop(,"fields":{"frame_skip":{"setting":"frame_skip","times":1.0},"max_episode_steps":1000},"settings":[{"key":"frame_skip","label":"Frame skip")hop"
    R"hop(,"value":4.0,"description":"Model steps in one environment step","min":1.0,"max":1000.0,"integer":true},{"key":"reset_noise_scale")hop"
    R"hop(,"label":"Start noise","value":0.005,"description":"How far the start state is set at random from the model's rest state")hop"
    R"hop(,"min":0.0},{"key":"forward_reward_weight","label":"Forward reward weight","value":1.0,"description":"Reward per metre a second of forward speed")hop"
    R"hop(,"min":0.0},{"key":"ctrl_cost_weight","label":"Control cost weight","value":0.001,"description":"Cost per unit of squared action")hop"
    R"hop(,"min":0.0},{"key":"healthy_reward","label":"Healthy reward","value":1.0,"description":"Reward for each step that does not end the episode")hop"
    R"hop(,"min":0.0}],"observations":[{"kind":"joint_positions","name":"joint_positions","params":{"except":["rootx"]}},{"kind":"joint_velocities")hop"
    R"hop(,"name":"joint_velocities","params":{"clip":10.0}}],"rewards":[{"kind":"joint_travel_speed","name":"forward","params":{"joint":"rootx")hop"
    R"hop(,"weight":{"setting":"forward_reward_weight","times":1.0}}},{"kind":"alive","name":"healthy","params":{"weight":{"setting":"healthy_reward")hop"
    R"hop(,"times":1.0}}},{"kind":"control_cost","name":"control","params":{"weight":{"setting":"ctrl_cost_weight","times":-1.0}}}])hop"
    R"hop(,"ends":[{"kind":"state_outside","name":"state_out_of_range","params":{"except":["rootx","rootz"],"high":100.0,"low":-100.0}},{"kind":"joint_outside")hop"
    R"hop(,"name":"too_low","params":{"joint":"rootz","low":0.7}},{"kind":"joint_outside","name":"leaning","params":{"high":0.2,"joint":"rooty","low":-0.2}}])hop"
    R"hop(,"start":[{"kind":"joint_position_noise","name":"joint_position_noise","params":{"distribution":"uniform","scale":{"setting":"reset_noise_scale")hop"
    R"hop(,"times":1.0}}},{"kind":"joint_velocity_noise","name":"joint_velocity_noise","params":{"distribution":"uniform","scale":{"setting":"reset_noise_scale")hop"
    R"hop(,"times":1.0}}}],"actions":[]})hop";

const char* const kEngineHopper =
    R"hop({"format":1,"model":"builtin:hopper.xml","fields":{"frame_skip":{"setting":"frame_skip","times":1.0},"max_episode_steps":1000.0})hop"
    R"hop(,"settings":[{"key":"frame_skip","label":"Frame skip","value":4.0,"description":"Model steps in one environment step","min":1.0,"max":1000.0)hop"
    R"hop(,"integer":true},{"key":"reset_noise_scale","label":"Start noise","value":0.005)hop"
    R"hop(,"description":"How far the start state is set at random from the model's rest state","min":0.0},{"key":"forward_reward_weight")hop"
    R"hop(,"label":"Forward reward weight","value":1.0,"description":"Reward per metre a second of forward speed","min":0.0},{"key":"ctrl_cost_weight")hop"
    R"hop(,"label":"Control cost weight","value":0.001,"description":"Cost per unit of squared action","min":0.0},{"key":"healthy_reward")hop"
    R"hop(,"label":"Healthy reward","value":1.0,"description":"Reward for each step that does not end the episode","min":0.0}],"about":{"id":"Hopper-v5")hop"
    R"hop(,"name":"Hopper","description":"Make a one-legged robot hop forward: forward speed plus a reward for staying up, minus a control cost.")hop"
    R"hop(,"category":"Locomotion"},"observations":[{"kind":"joint_positions","name":"joint_positions","params":{"except":["rootx"]}},{"kind":"joint_velocities")hop"
    R"hop(,"name":"joint_velocities","params":{"clip":10.0}}],"rewards":[{"kind":"joint_travel_speed","name":"forward","params":{"joint":"rootx")hop"
    R"hop(,"weight":{"setting":"forward_reward_weight","times":1.0}}},{"kind":"alive","name":"healthy","params":{"weight":{"setting":"healthy_reward")hop"
    R"hop(,"times":1.0}}},{"kind":"control_cost","name":"control","params":{"weight":{"setting":"ctrl_cost_weight","times":-1.0}}}])hop"
    R"hop(,"ends":[{"kind":"state_outside","name":"state_out_of_range","params":{"except":["rootx","rootz"],"high":100.0,"low":-100.0}},{"kind":"joint_outside")hop"
    R"hop(,"name":"too_low","params":{"joint":"rootz","low":0.7}},{"kind":"joint_outside","name":"leaning","params":{"high":0.2,"joint":"rooty","low":-0.2}}])hop"
    R"hop(,"start":[{"kind":"joint_position_noise","name":"joint_position_noise","params":{"distribution":"uniform","scale":{"setting":"reset_noise_scale")hop"
    R"hop(,"times":1.0}}},{"kind":"joint_velocity_noise","name":"joint_velocity_noise","params":{"distribution":"uniform","scale":{"setting":"reset_noise_scale")hop"
    R"hop(,"times":1.0}}}],"actions":[]})hop";

void CheckCyxSimDocument() {
    TaskDocument document;
    std::string error;
    Check(ReadTaskDocument(kCyxSimHopper, document, error), "the document CyxSim writes reads: " + error);
    Check(document.model == "builtin:hopper.xml" && document.about.size() == 4 && document.fields.size() == 2 &&
              document.settings.size() == 5 && document.groups[0].size() == 2 && document.groups[1].size() == 3 &&
              document.groups[2].size() == 3 && document.groups[3].size() == 2 && document.groups[4].empty(),
          "with its model, words, numbers, settings and each group's terms");
    if (document.settings.size() == 5 && document.groups[1].size() == 3 && document.groups[2].size() == 3) {
        const TaskSetting& skip = document.settings[0];
        Check(skip.key == "frame_skip" && skip.value == 4.0 && skip.has_min && skip.min == 1.0 && skip.has_max &&
                  skip.max == 1000.0 && skip.integer && !document.settings[1].has_max,
              "a setting keeps its range and whether it is whole");
        const TaskValue* weight = document.groups[1][2].Find("weight");
        Check(document.groups[1][2].name == "control" && weight && *weight == TaskValue::Setting("ctrl_cost_weight", -1.0),
              "a weight taken from a setting keeps its factor");
        const TaskValue* except = document.groups[2][0].Find("except");
        Check(except && *except == TaskValue::Texts({"rootx", "rootz"}), "a list of names reads as names");
    }
    Check(FindTaskProblem(document).message.empty(), "and the Engine finds nothing wrong with it");
    // Written by the Engine it is the same task in the Engine's own order of keys (a whole number
    // keeps its ".0"); read again it is written the same
    const std::string written = WriteTaskDocument(document);
    Check(written == kEngineHopper, "the Engine writes it as the text CyxSim's test reads:\n" + written);
    TaskDocument again;
    Check(ReadTaskDocument(written, again, error) && WriteTaskDocument(again) == written,
          "and what the Engine wrote reads back as the same task: " + error);
}

}  // namespace

int main() {
    CheckTerms();
    CheckSettingsAndFields();
    CheckDocument();
    CheckProblems();
    CheckCyxSimDocument();
    if (failures == 0) std::printf("test_rl_task_document: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
