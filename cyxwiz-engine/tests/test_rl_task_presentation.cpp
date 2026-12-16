// What the task nodes show (core/rl_task_presentation.h): the rows on a task
// node, a term's fields in Properties, the Environment node's task section and
// the edits behind them, on a walking task as a plugin would describe and
// check it.

#include "core/rl_task_presentation.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace cyxwiz;
using plugin::PluginTaskCheck;
using plugin::PluginTaskDescription;
using plugin::PluginTaskGroup;
using plugin::PluginTaskParameter;
using plugin::PluginTaskParameterKind;
using plugin::PluginTaskTermKind;
using rl::TaskValue;

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
}

PluginTaskParameter Parameter(const char* key, const char* label, PluginTaskParameterKind kind, const char* unit = "",
                              const char* fallback = "", bool required = false, const char* part_kind = "") {
    PluginTaskParameter p;
    p.key = key;
    p.label = label;
    p.description = std::string("About ") + label + ".";
    p.kind = kind;
    p.unit = unit;
    p.default_value = fallback;
    p.required = required;
    p.part_kind = part_kind;
    return p;
}

PluginTaskDescription Described() {
    PluginTaskDescription d;
    PluginTaskTermKind speed{PluginTaskGroup::Rewards, "travel_speed", "Travel speed",
                             "How fast a place moves along a world axis over the step (m/s)."};
    speed.parameters = {Parameter("body", "Body", PluginTaskParameterKind::Part, "", "", false, "body"),
                        Parameter("axis", "Axis", PluginTaskParameterKind::Choice, "", "x"),
                        Parameter("up_to", "Up to", PluginTaskParameterKind::Number, "m/s"),
                        Parameter("weight", "Weight", PluginTaskParameterKind::Number, "", "1")};
    speed.parameters[1].options = {{"x", "x"}, {"y", "y"}, {"z", "z"}};
    PluginTaskTermKind upright{PluginTaskGroup::Rewards, "upright", "Upright",
                               "How upright a body is: 1 upright, 0 on its side, -1 upside down."};
    upright.parameters = {Parameter("body", "Body", PluginTaskParameterKind::Part, "", "", true, "body"),
                          Parameter("weight", "Weight", PluginTaskParameterKind::Number, "", "1")};
    PluginTaskTermKind alive{PluginTaskGroup::Rewards, "alive", "Alive", "1 for every step the episode goes on."};
    alive.parameters = {Parameter("weight", "Weight", PluginTaskParameterKind::Number, "", "1")};
    PluginTaskTermKind joints{PluginTaskGroup::Observations, "joint_positions", "Joint positions", "Every joint's position."};
    joints.parameters = {Parameter("joints", "Joints", PluginTaskParameterKind::Parts, "", "", false, "joint"),
                         Parameter("clip", "Clip", PluginTaskParameterKind::Number)};
    PluginTaskTermKind target{PluginTaskGroup::Start, "random_target", "Random target", "A place drawn at random."};
    target.parameters = {Parameter("low", "Low", PluginTaskParameterKind::Numbers, "m", "", true)};
    target.parameters[0].count = 3;
    PluginTaskTermKind reach{PluginTaskGroup::Rewards, "target_distance", "Target distance", "How far a site is from a target."};
    reach.parameters = {Parameter("target", "Target", PluginTaskParameterKind::Part, "", "", true, "target"),
                        Parameter("relative", "Relative", PluginTaskParameterKind::Flag, "", "false")};
    d.kinds = {speed, upright, alive, joints, target, reach};
    d.fields = {Parameter("max_episode_steps", "Episode limit", PluginTaskParameterKind::Number, "steps", "1000"),
                Parameter("frame_skip", "Frame skip", PluginTaskParameterKind::Number, "", "1")};
    return d;
}

rl::TaskDocument Walk() {
    rl::TaskDocument d;
    d.model = "menagerie:unitree_go1/scene.xml";
    d.settings = {{"top_speed", "Top speed", 1.0, "m/s"}, {"forward_weight", "Forward weight", 2.0}, {"frame_skip", "Frame skip", 10.0}};
    d.settings[2].integer = true;
    d.settings[2].has_min = true;
    d.settings[2].min = 1.0;
    d.settings[2].has_max = true;
    d.settings[2].max = 1000.0;
    d.fields = {{"frame_skip", TaskValue::Setting("frame_skip", 1.0)}, {"max_episode_steps", TaskValue::Number(500)}};
    rl::TaskTerm joints{"joint_positions", "joints"};
    d.groups[0] = {joints};
    rl::TaskTerm forward{"travel_speed", "forward"};
    forward.Set("body", TaskValue::Text("trunk"));
    forward.Set("axis", TaskValue::Text("x"));
    forward.Set("up_to", TaskValue::Setting("top_speed", 1.0));
    forward.Set("weight", TaskValue::Setting("forward_weight", 1.0));
    rl::TaskTerm upright{"upright", "upright"};
    upright.Set("body", TaskValue::Text("trunk"));
    upright.Set("weight", TaskValue::Number(0.2));
    rl::TaskTerm alive{"alive", "alive"};
    d.groups[1] = {forward, upright, alive};
    return d;
}

// As a plugin's check of Walk() that fits
PluginTaskCheck Fitting() {
    PluginTaskCheck c;
    c.fits = true;
    c.message = "The task fits its model: 1 observation, 3 rewards, 0 ends, 0 start terms, 0 action terms.";
    c.terms = {{{"", "12", ""}},
               {{"Travel speed of trunk along x", "\xC3\x97 2", "A step gives 0 to 2"},
                {"Upright, trunk", "\xC3\x97 0.2", "A step gives -0.2 to 0.2"},
                {"Alive", "\xC3\x97 1", "A step gives 1"}},
               {}, {}, {}};
    c.group_notes = {"12 values", "3 terms", "0 terms", "0 terms", "12 motors"};
    c.parts = {{"body", {"trunk", "FR_hip"}, "From the model's bodies."}, {"joint", {}, "From the model's joints."}, {"target", {}, ""}};
    return c;
}

void CheckNumbers() {
    using rl_task::NumberText;
    Check(NumberText(0.5) == "0.5" && NumberText(1000) == "1000" && NumberText(-0.001) == "-0.001" &&
              NumberText(-0.0) == "0" && NumberText(2) == "2" && NumberText(0.1 + 0.2) == "0.30000000000000004",
          "a number is written as it would be typed, and reads back as itself: " + NumberText(0.1 + 0.2));
    Check(NumberText(100000) == "100000" && NumberText(1000000) == "1000000" && NumberText(0.0001) == "0.0001" &&
              NumberText(-250000.5) == "-250000.5" && NumberText(1e15) == "1e+15" && NumberText(1e-7) == "1e-07",
          "in plain digits from a millionth up to fifteen digits: " + NumberText(100000) + " " +
              NumberText(0.0001) + " " + NumberText(1e15) + " " + NumberText(1e-7));
    double value = 0.0;
    Check(rl_task::ReadNumber(" 0.25 ", value) && value == 0.25 && rl_task::ReadNumber("+3", value) && value == 3.0 &&
              rl_task::ReadNumber("1e-3", value) && value == 0.001 && rl_task::ReadNumber("-7", value) && value == -7.0,
          "typed numbers are read");
    value = 9.0;
    Check(!rl_task::ReadNumber("", value) && !rl_task::ReadNumber("fast", value) && !rl_task::ReadNumber("1,5", value) &&
              !rl_task::ReadNumber("2 m", value) && !rl_task::ReadNumber("inf", value) && !rl_task::ReadNumber("nan", value) &&
              value == 9.0,
          "what is not a number is not read, and leaves the value alone");
}

void CheckNodeBody() {
    const PluginTaskDescription described = Described();
    const rl::TaskDocument walk = Walk();
    const PluginTaskCheck fits = Fitting();
    const auto rewards = rl_task::BuildNodeBody(1, walk.groups[1], &described, &fits);
    Check(rewards.line == "3 terms" && rewards.rows.size() == 3 && rewards.rows[0].name == "forward" &&
              rewards.rows[0].note == "Travel speed of trunk along x" && rewards.rows[0].value == "\xC3\x97 2" &&
              !rewards.rows[0].at_fault && rewards.rows[2].note == "Alive",
          "a checked node: the plugin's line, and each row's name, note and value");
    const auto observations = rl_task::BuildNodeBody(0, walk.groups[0], &described, &fits);
    Check(observations.line == "12 values" && observations.rows.size() == 1 && observations.rows[0].note == "Joint positions" &&
              observations.rows[0].value == "12",
          "a row the plugin gives no note for says its kind: " + observations.rows[0].note);
    // Not checked, or no plugin: the Engine's own count and the kinds' words
    const auto plain = rl_task::BuildNodeBody(1, walk.groups[1], &described, nullptr);
    Check(plain.line == "3 terms" && plain.rows[0].note == "Travel speed" && plain.rows[0].value.empty(), "an unchecked node");
    const auto unknown = rl_task::BuildNodeBody(1, walk.groups[1], nullptr, nullptr);
    Check(unknown.rows[0].note == "travel_speed" && unknown.rows[1].note == "upright", "without a plugin a row says the kind's own word");
    const auto empty = rl_task::BuildNodeBody(2, walk.groups[2], &described, nullptr);
    Check(empty.line == "No terms yet" && empty.rows.empty(), "a node without terms says so");
    Check(rl_task::BuildNodeBody(0, walk.groups[0], &described, nullptr).line == "1 term", "one term");
    // A check of another list of terms (stale) is not used for the rows
    PluginTaskCheck stale = fits;
    stale.terms[1].pop_back();
    const auto guarded = rl_task::BuildNodeBody(1, walk.groups[1], &described, &stale);
    Check(guarded.line == "3 terms" && guarded.rows[0].note == "Travel speed", "summaries of another list are not shown");
    // The term at fault is marked
    PluginTaskCheck misfit = fits;
    misfit.fits = false;
    misfit.message = "Reward 'upright': the model has no body 'trunk2'.";
    misfit.group = 1;
    misfit.term = 1;
    misfit.key = "body";
    const auto marked = rl_task::BuildNodeBody(1, walk.groups[1], &described, &misfit);
    Check(!marked.rows[0].at_fault && marked.rows[1].at_fault && !marked.rows[2].at_fault, "the term the check names is marked");
    Check(!rl_task::BuildNodeBody(0, walk.groups[0], &described, &misfit).rows[0].at_fault, "and no term of another group");
}

void CheckTermEditor() {
    const PluginTaskDescription described = Described();
    rl::TaskDocument walk = Walk();
    const PluginTaskCheck fits = Fitting();
    const auto forward = rl_task::BuildTermEditor(described, &fits, walk, 1, 0);
    Check(forward.found && forward.heading == "TERM 1 OF 3" && forward.name == "forward" && forward.kind == "travel_speed" &&
              forward.kind_known && forward.kind_label == "Travel speed" &&
              forward.kind_description == "How fast a place moves along a world axis over the step (m/s)." &&
              forward.detail == "A step gives 0 to 2" && forward.problem.empty() && forward.fields.size() == 4,
          "a term's heading, name, kind and what a step gives");
    if (forward.fields.size() == 4) {
        const auto& body = forward.fields[0];
        Check(body.key == "body" && body.label == "Body" && body.kind == PluginTaskParameterKind::Part &&
                  body.value == TaskValue::Text("trunk") && body.parts == std::vector<std::string>({"trunk", "FR_hip"}) &&
                  body.parts_note == "From the model's bodies." && !body.at_fault,
              "a part is picked from the names the check gives, with the plugin's note");
        const auto& axis = forward.fields[1];
        Check(axis.kind == PluginTaskParameterKind::Choice && axis.options.size() == 3 && axis.default_text == "x", "a choice with its words");
        const auto& up_to = forward.fields[2];
        Check(up_to.value == TaskValue::Setting("top_speed", 1.0) && up_to.unit == "m/s" && up_to.now == "1 m/s now.",
              "a setting times a factor says what it comes to: " + up_to.now);
        Check(forward.fields[3].now == "2 now.", "without a unit: " + forward.fields[3].now);
    }
    const auto upright = rl_task::BuildTermEditor(described, &fits, walk, 1, 1);
    Check(upright.heading == "TERM 2 OF 3" && upright.fields.size() == 2 && upright.fields[0].required &&
              upright.fields[1].value == TaskValue::Number(0.2) && upright.fields[1].now.empty(),
          "a typed number has no 'now' line");
    const auto alive = rl_task::BuildTermEditor(described, &fits, walk, 1, 2);
    Check(alive.fields.size() == 1 && alive.fields[0].value.kind == TaskValue::Kind::None && alive.fields[0].default_text == "1",
          "a parameter the user left alone shows what the term uses");
    // The check names a term and a parameter
    PluginTaskCheck misfit = fits;
    misfit.fits = false;
    misfit.message = "Reward 'upright': the model has no body 'trunk2'.";
    misfit.group = 1;
    misfit.term = 1;
    misfit.key = "body";
    const auto wrong = rl_task::BuildTermEditor(described, &misfit, walk, 1, 1);
    Check(wrong.problem == misfit.message && wrong.fields[0].at_fault && !wrong.fields[1].at_fault,
          "the term at fault says the plugin's reason and marks the parameter");
    Check(rl_task::BuildTermEditor(described, &misfit, walk, 1, 0).problem.empty(), "another term does not");
    // Names that are not there yet
    const auto unchecked = rl_task::BuildTermEditor(described, nullptr, walk, 1, 0);
    Check(unchecked.fields[0].parts.empty() &&
              unchecked.fields[0].parts_note == "Nothing to pick from yet: the names come from the task's model." &&
              unchecked.detail.empty(),
          "without a check there are no names to pick from, and the row says why");
    const auto joints = rl_task::BuildTermEditor(described, &fits, walk, 0, 0);
    Check(joints.fields.size() == 2 && joints.fields[0].kind == PluginTaskParameterKind::Parts &&
              joints.fields[0].parts_note == "From the model's joints. There are none.",
          "a model without such parts: " + (joints.fields.empty() ? std::string() : joints.fields[0].parts_note));
    walk.groups[1][0].Set("target", TaskValue::Text("goal"));
    walk.groups[1][0].kind = "target_distance";
    const auto reach = rl_task::BuildTermEditor(described, &fits, walk, 1, 0);
    Check(reach.fields.size() == 2 && reach.fields[0].parts_note == "There are none." &&
              reach.fields[1].kind == PluginTaskParameterKind::Flag,
          "names the task itself makes, when it makes none: " + (reach.fields.empty() ? std::string() : reach.fields[0].parts_note));
    // A setting that is gone, a kind the plugin does not have, a place that is not there
    walk = Walk();
    walk.settings.erase(walk.settings.begin());
    Check(rl_task::BuildTermEditor(described, &fits, walk, 1, 0).fields[2].now == "The task has no setting 'top_speed'.",
          "a setting that is gone is said on the row");
    walk.groups[1][2].kind = "bonus";
    const auto unknown = rl_task::BuildTermEditor(described, &fits, walk, 1, 2);
    Check(unknown.found && !unknown.kind_known && unknown.kind_label == "bonus" && unknown.fields.empty() &&
              unknown.kind_description == "The plugin behind this task has no term of this kind: pick another kind.",
          "a kind the plugin does not list");
    Check(!rl_task::BuildTermEditor(described, &fits, walk, 1, 3).found && !rl_task::BuildTermEditor(described, &fits, walk, 7, 0).found &&
              !rl_task::BuildTermEditor(described, &fits, walk, 1, -1).found,
          "no term at that place");
    Check(rl_task::GroupIntro(1) == "A step's reward is the sum of these terms, each times its weight. Pick a row on the node to change it." &&
              !rl_task::GroupIntro(0).empty() && !rl_task::GroupIntro(4).empty() && rl_task::GroupIntro(5).empty(),
          "each group says what its terms are for");
    Check(rl_task::KindsOf(described, 1).size() == 4 && rl_task::KindsOf(described, 0).size() == 1 && rl_task::KindsOf(described, 2).empty() &&
              rl_task::FindKind(described, 1, "alive") && !rl_task::FindKind(described, 0, "alive"),
          "kinds are found by group");
}

void CheckEdits() {
    const PluginTaskDescription described = Described();
    rl::TaskDocument walk = Walk();
    auto& rewards = walk.groups[1];
    const PluginTaskTermKind& alive = *rl_task::FindKind(described, 1, "alive");
    const PluginTaskTermKind& speed = *rl_task::FindKind(described, 1, "travel_speed");
    const PluginTaskTermKind& upright = *rl_task::FindKind(described, 1, "upright");
    const PluginTaskTermKind& reach = *rl_task::FindKind(described, 1, "target_distance");

    const rl::TaskTerm added = rl_task::NewTerm(alive, rewards);
    Check(added.kind == "alive" && added.name == "alive_2" && added.params.empty(), "a new term is named after its kind, uniquely: " + added.name);
    Check(rl_task::NewTerm(speed, rewards).name == "travel_speed", "a free name is taken as it is");

    // Another kind: what both take in the same form stays
    rl::TaskTerm& forward = rewards[0];
    rl_task::SetKind(forward, upright, rewards);
    Check(forward.kind == "upright" && forward.name == "forward" && forward.params.size() == 2 && forward.Find("body") &&
              forward.Find("weight") && !forward.Find("axis") && !forward.Find("up_to"),
          "a term that changes kind keeps the body and the weight, and its own name");
    rl_task::SetKind(forward, reach, rewards);
    Check(forward.kind == "target_distance" && forward.params.empty(), "nothing in common: nothing kept");
    rewards.push_back(added);
    rl_task::SetKind(rewards.back(), speed, rewards);
    Check(rewards.back().name == "travel_speed" && rewards.back().kind == "travel_speed", "a name the Engine gave follows the kind: " + rewards.back().name);
    rl_task::SetKind(rewards[2], upright, rewards);
    Check(rewards[2].name == "upright_2", "and stays unique in the group: " + rewards[2].name);
    const std::string before = rewards[1].name;
    rl_task::SetKind(rewards[1], upright, rewards);
    Check(rewards[1].name == before && rewards[1].params.size() == 2, "the same kind changes nothing");

    Check(rl_task::Rename(rewards, 0, "  go  ") && rewards[0].name == "go", "a typed name is trimmed");
    Check(rl_task::Rename(rewards, 0, "upright") && rewards[0].name == "upright_3", "a taken name gets a number: " + rewards[0].name);
    Check(!rl_task::Rename(rewards, 0, "upright") && rewards[0].name == "upright_3",
          "the taken name typed again changes nothing, and says so");
    Check(!rl_task::Rename(rewards, 0, "upright_3") && !rl_task::Rename(rewards, 0, "   ") && !rl_task::Rename(rewards, 9, "x"),
          "the same name, an empty one or no such term change nothing");

    const std::string first = rewards[0].name, second = rewards[1].name;
    Check(rl_task::Move(rewards, 0, 1) && rewards[0].name == second && rewards[1].name == first, "a term moves down");
    Check(rl_task::Move(rewards, 1, -1) && rewards[0].name == first, "and up");
    Check(!rl_task::Move(rewards, 0, -1) && !rl_task::Move(rewards, static_cast<int>(rewards.size()) - 1, 1) && !rl_task::Move(rewards, 0, 0),
          "not past either end");
    const size_t count = rewards.size();
    Check(rl_task::Remove(rewards, 1) && rewards.size() == count - 1 && rewards[0].name == first && !rl_task::Remove(rewards, 9),
          "a term is removed");

    rl::TaskTerm term{"upright", "u"};
    Check(rl_task::SetValue(term, "weight", TaskValue::Number(2)) && !rl_task::SetValue(term, "weight", TaskValue::Number(2)) &&
              rl_task::SetValue(term, "weight", TaskValue::Setting("w", 0.5)) && term.params.size() == 1,
          "a value is set once, and changed");
    Check(rl_task::SetValue(term, "weight", TaskValue{}) && term.params.empty() && !rl_task::SetValue(term, "weight", TaskValue{}),
          "a value given up is forgotten, so the term uses its default");
}

void CheckEnvironmentSection() {
    const PluginTaskDescription described = Described();
    rl::TaskDocument walk = Walk();
    const auto choices = rl_task::ModelChoices({{"menagerie:unitree_go1/scene.xml", "Unitree Go1 (scene.xml)"},
                                                {"builtin:hopper.xml", "Hopper (hopper.xml)"},
                                                {"path:C:/x.xml", ""}},
                                               walk.model);
    Check(choices.size() == 3 && choices[0].label == "Hopper (hopper.xml)" && choices[1].label == "Unitree Go1 (scene.xml)" &&
              choices[2].label == "path:C:/x.xml",
          "the models by label; one without a label by its reference");
    const auto missing = rl_task::ModelChoices({{"builtin:hopper.xml", "Hopper"}}, "menagerie:anymal_c/scene.xml");
    Check(missing.size() == 2 && missing[0].reference == "menagerie:anymal_c/scene.xml" &&
              missing[0].label == "menagerie:anymal_c/scene.xml \xC2\xB7 not on this PC",
          "a picked model the plugin does not list stays, said to be missing");
    Check(rl_task::ModelChoices({{"builtin:hopper.xml", "Hopper"}}, "").size() == 1, "nothing picked adds nothing");
    const auto unlisted = rl_task::ModelChoices({}, "builtin:hopper.xml");
    Check(unlisted.size() == 1 && unlisted[0].label == "builtin:hopper.xml",
          "a plugin that listed nothing: the picked model is shown as it is, with no claim: " + unlisted[0].label);

    PluginTaskCheck check = Fitting();
    auto status = rl_task::BuildTaskStatus("", -1, -1, &check, "");
    Check(status.fits && status.message == check.message && status.advice.empty() && status.group == -1, "a task that fits says the plugin's line");
    check.fits = false;
    check.message = "Reward 'forward': the model has no body 'trunk2'.";
    check.group = 1;
    check.term = 0;
    check.advice = "A term names a body by the name it has in the model file.";
    status = rl_task::BuildTaskStatus("", -1, -1, &check, "");
    Check(!status.fits && status.message == check.message &&
              status.advice == "Training does not start until the task fits. A term names a body by the name it has in the model file." &&
              status.group == 1 && status.term == 0,
          "a task that does not fit: the reason, what follows, and the term to show");
    check.advice.clear();
    Check(rl_task::BuildTaskStatus("", -1, -1, &check, "").advice == "Training does not start until the task fits.", "without the plugin's advice");
    status = rl_task::BuildTaskStatus("Reward 2 has no name.", 1, 1, &check, "");
    Check(!status.fits && status.message == "Reward 2 has no name." && status.group == 1 && status.term == 1,
          "what the Engine saw first is said before the plugin's check");
    status = rl_task::BuildTaskStatus("", -1, -1, nullptr, "The plugin stopped while it checked the task.");
    Check(!status.fits && status.message == "The plugin stopped while it checked the task." && status.group == -1, "a check that failed");
    Check(rl_task::BuildTaskStatus("", -1, -1, nullptr, "").message == "The task could not be checked.", "a check that was not made");

    const auto fields = rl_task::FieldRows(described, walk);
    Check(fields.size() == 2 && fields[0].key == "max_episode_steps" && fields[0].label == "Episode limit" && fields[0].unit == "steps" &&
              fields[0].value == TaskValue::Number(500) && fields[0].now.empty() && fields[1].value == TaskValue::Setting("frame_skip", 1.0) &&
              fields[1].now == "10 now." && fields[1].default_text == "1",
          "the task's own numbers in the plugin's order, typed or from a setting");
    {   // A product that is not exact in binary is said as it would be typed
        auto inexact = walk;
        for (auto& setting : inexact.settings)
            if (setting.key == "frame_skip") setting.value = 0.1;
        for (auto& field : inexact.fields)
            if (field.second.kind == TaskValue::Kind::Setting) field.second = TaskValue::Setting("frame_skip", 3.0);
        const auto rows = rl_task::FieldRows(described, inexact);
        Check(rows.size() == 2 && rows[1].now == "0.3 now.", "0.1 times 3 comes to 0.3: " + (rows.size() == 2 ? rows[1].now : std::string()));
    }
    walk.fields.clear();
    Check(rl_task::FieldRows(described, walk)[0].value.kind == TaskValue::Kind::None, "a number not given shows its default");

    walk = Walk();
    auto made = rl_task::NewSetting(walk.settings, "  Start noise ");
    Check(made.key == "start_noise" && made.label == "Start noise" && made.value == 0.0, "a new setting's key comes from its label: " + made.key);
    Check(rl_task::NewSetting(walk.settings, "Top speed").key == "top_speed_2" && rl_task::NewSetting(walk.settings, "Top  Speed!").key == "top_speed_2",
          "a taken key gets a number; signs and spaces become one underscore");
    made = rl_task::NewSetting(walk.settings, " ++ ");
    Check(made.key == "setting" && made.label == "++", "a label without letters: " + made.key);
    Check(rl_task::NewSetting(walk.settings, "").label == "setting", "no label at all is named after its key");
    Check(rl_task::SettingUses(walk, "top_speed") == 1 && rl_task::SettingUses(walk, "frame_skip") == 1 &&
              rl_task::SettingUses(walk, "forward_weight") == 1 && rl_task::SettingUses(walk, "gone") == 0,
          "how many values take a setting, the task's own numbers counted");
    rl::TaskSetting& skip = walk.settings[2];
    Check(rl_task::SetSettingValue(skip, 4.6) && skip.value == 5.0, "a whole-number setting is rounded");
    Check(rl_task::SetSettingValue(skip, 0.0) && skip.value == 1.0 && rl_task::SetSettingValue(skip, 5000.0) && skip.value == 1000.0,
          "and kept inside its bounds");
    Check(!rl_task::SetSettingValue(skip, 1000.2) && !rl_task::SetSettingValue(skip, std::nan("")) && skip.value == 1000.0,
          "the same value or no number changes nothing");
    Check(rl_task::SetSettingValue(walk.settings[0], -0.5) && walk.settings[0].value == -0.5, "a setting without bounds takes any number");
}

// A Python bundle's term among the plugin's: the list of kinds, its fields, its row and its code's line
void CheckEngineTerms() {
    constexpr const char* kHeight = "py:project.hopper.terms/TargetHeight";
    rl::EngineTermKind height;
    height.id = kHeight;
    height.label = "Target height";
    height.description = "1 at the target height, less the further the body is from it";
    height.provider = "project.hopper.terms";
    height.version = "1.0.0";
    height.approved = true;
    rl::EngineTermParameter body{"body", rl::EngineTermParameter::Kind::Quantity, "", "Position of the body"};
    body.size = 3;
    rl::EngineTermParameter target{"target_height", rl::EngineTermParameter::Kind::Number, "1.25", "Target height (m)"};
    rl::EngineTermParameter mode{"mode", rl::EngineTermParameter::Kind::Choice, "near", ""};
    mode.choices = {"near", "above"};
    height.parameters = {body, target, mode};

    PluginTaskDescription description = Described();
    const size_t plugins = description.kinds.size();
    rl_task::AddEngineKinds(description, {height});
    Check(description.kinds.size() == plugins + 1 && rl_task::KindsOf(description, 1).back()->kind == kHeight,
          "the bundle's kind comes after the plugin's");
    const PluginTaskTermKind* kind = rl_task::FindKind(description, 1, kHeight);
    if (!kind) {
        Check(false, "the bundle's kind is found");
        return;
    }
    Check(kind->description == "1 at the target height, less the further the body is from it. From the Python "
                               "bundle project.hopper.terms 1.0.0.",
          "its description says which bundle it is from: " + kind->description);
    Check(kind->parameters.size() == 4 && kind->parameters[0].required && kind->parameters[0].count == 3 &&
              kind->parameters[1].label == "Target height" && kind->parameters[2].options.size() == 2 &&
              kind->parameters[3].key == "weight" && kind->parameters[3].default_value == "1",
          "its settings are fields, the weight last");

    // Forward, the Python term, alive
    rl::TaskDocument whole;
    whole.settings = {{"pull", "Pull", 0.25}};
    whole.groups[1] = {{"travel_speed", "forward", {}}, rl_task::NewTerm(*kind, {}), {"alive", "alive", {}}};
    Check(whole.groups[1][1].name == "target_height", "a new term is named after its class: " + whole.groups[1][1].name);
    whole.groups[1][1].Set("weight", TaskValue::Setting("pull", 2.0));
    whole.groups[1][1].Set("body", TaskValue::Text("body/torso.position"));
    const rl::SplitTask split = rl::SplitTaskDocument(whole);
    Check(split.plugin.groups[1].size() == 2 && split.plugin.engine_terms[1] == 1 &&
              rl::WriteTaskDocument(split.plugin).find("\"engine_terms\":{\"rewards\":1}") != std::string::npos,
          "the plugin's part says how many terms the Engine adds: " + rl::WriteTaskDocument(split.plugin));
    PluginTaskCheck of_plugin;
    of_plugin.fits = true;
    of_plugin.message = "The task fits its model.";
    of_plugin.terms.resize(rl::kTaskGroupCount);
    of_plugin.terms[1] = {{"Travel speed", "", "0 to 2"}, {"Alive", "", "1"}};
    of_plugin.terms[1][1].value = "1";
    of_plugin.group_notes = {"", "2 terms", "", "", ""};
    const std::vector<plugin::PluginEnvironmentQuantity> quantities = {
        {"robot.positions", "Positions", "Robot", "", 6, "m"},
        {"body/torso.position", "Torso position", "Bodies", "Where it is", 3, "m"},
        {"joint/rootz.position", "", "Joints", "", 1, "m"},
        {"body/foot.position", "Foot position", "Bodies", "", 3, "m"}};
    PluginTaskCheck check = rl_task::WholeTaskCheck(whole, split, of_plugin, {height}, &quantities);
    Check(check.message == "The task fits its model. With 1 Python term.", "the whole task's line: " + check.message);
    Check(check.terms[1].size() == 3 && check.terms[1][0].note == "Travel speed" && check.terms[1][2].note == "Alive" &&
              check.terms[1][1].note == "Target height \xC2\xB7 Python" && check.terms[1][1].value == "\xC3\x97 0.5",
          "each summary is at its term's place, the Python term's with its weight");
    const auto node = rl_task::BuildNodeBody(1, whole.groups[1], &description, &check);
    Check(node.line == "3 terms" && node.rows.size() == 3 && node.rows[1].name == "target_height",
          "the node counts all its terms: " + node.line);
    auto editor = rl_task::BuildTermEditor(description, &check, whole, 1, 1);
    Check(editor.found && editor.kind_known && editor.fields.size() == 4 && editor.fields[0].quantity &&
              editor.fields[0].parts.size() == 4 &&
              editor.fields[0].parts_note == "From the environment's quantities: 3 numbers." &&
              editor.detail == "A step gives 0.5 \xC3\x97 what Target height gives for the copy",
          "its quantity is picked from the environment's: " + editor.detail);
    Check(rl_task::BuildTermEditor(description, nullptr, whole, 1, 1).fields[0].parts_note.find("plugin's own terms") !=
              std::string::npos,
          "before the environment is known, the field says what is missing");

    rl_task::FieldRow said;
    said.description = "Position of the body";
    Check(rl_task::FieldNote(said) == "Position of the body", "one sentence stays as it is written");
    said.now = "1 m now.";
    said.parts_note = "From the model's bodies.";
    Check(rl_task::FieldNote(said) == "1 m now. Position of the body. From the model's bodies.",
          "the sentences under a field are told apart: " + rl_task::FieldNote(said));

    Check(editor.leftover.empty(), "a term of its kind's own settings has nothing left over");
    // A newer bundle took a setting away: the term still has it, to be removed
    whole.groups[1][1].Set("reach", TaskValue::Number(2.0));
    editor = rl_task::BuildTermEditor(description, &check, whole, 1, 1);
    Check(editor.leftover == std::vector<std::string>{"reach"}, "a setting the kind no longer has is shown to be removed");
    Check(rl_task::SetValue(whole.groups[1][1], "reach", TaskValue{}) && !whole.groups[1][1].Find("reach"),
          "and can be removed");

    // An observation: no weight, and its row says how many numbers it adds
    rl::EngineTermKind way = height;
    way.id = "py:project.hopper.terms/WayToTarget";
    way.label = "Way to target";
    way.group = 0;
    way.size = 3;
    way.parameters = {body};
    rl_task::AddEngineKinds(description, {way});
    const PluginTaskTermKind* seen = rl_task::FindKind(description, 0, way.id);
    Check(seen && seen->parameters.size() == 1 && seen->parameters[0].key == "body", "an observation's kind has no weight");
    if (seen) {
        rl::TaskDocument observes = whole;
        observes.groups[0] = {{"joints", "joints", {}}, rl_task::NewTerm(*seen, {})};
        const PluginTaskCheck both =
            rl_task::WholeTaskCheck(observes, rl::SplitTaskDocument(observes), of_plugin, {height, way}, nullptr);
        Check(both.terms[0].size() == 2 && both.terms[0][1].note == "Way to target \xC2\xB7 Python" &&
                  both.terms[0][1].value == "3" && both.message == "The task fits its model. With 2 Python terms.",
              "its row says how many numbers the policy sees more: " + both.message);
        Check(rl_task::BuildNodeBody(0, observes.groups[0], &description, &both).line == "2 terms",
              "no count of the values before the plugin's own are known");
        PluginTaskCheck counted = of_plugin;
        counted.terms[0] = {{"all but rootx", "5", ""}};
        counted.group_notes[0] = "5 values";
        const PluginTaskCheck all =
            rl_task::WholeTaskCheck(observes, rl::SplitTaskDocument(observes), counted, {height, way}, nullptr);
        const std::string line = rl_task::BuildNodeBody(0, observes.groups[0], &description, &all).line;
        Check(line == "8 values", "the node counts the values of every term, the Python one's too: " + line);
    }

    // An ending: no weight, no number beside it, and its row says what it does
    rl::EngineTermKind low = height;
    low.id = "py:project.hopper.terms/TooLow";
    low.label = "Too low";
    low.group = 2;
    low.parameters = {body, target};
    rl_task::AddEngineKinds(description, {low});
    const PluginTaskTermKind* ends = rl_task::FindKind(description, 2, low.id);
    Check(ends && ends->parameters.size() == 2 && ends->parameters[1].key == "target_height", "an ending's kind has no weight");
    if (ends) {
        rl::TaskDocument ending = whole;
        ending.groups[2] = {rl_task::NewTerm(*ends, {})};
        const rl::SplitTask parts = rl::SplitTaskDocument(ending);
        Check(parts.plugin.engine_terms[2] == 1 && parts.plugin.groups[2].empty(), "the plugin is told of one ending it does not run");
        const PluginTaskCheck all = rl_task::WholeTaskCheck(ending, parts, of_plugin, {height, low}, nullptr);
        Check(all.terms[2].size() == 1 && all.terms[2][0].note == "Too low \xC2\xB7 Python" && all.terms[2][0].value.empty() &&
                  all.terms[2][0].detail == "Ends the episode of a copy for which Too low gives 1",
              "its row says when it ends an episode: " + all.terms[2][0].detail);
        Check(rl_task::BuildNodeBody(2, ending.groups[2], &description, &all).line == "1 term", "the Ends node counts it");
    }

    // The plugin's fault is at the term's place in the whole task
    of_plugin.fits = false;
    of_plugin.group = 1;
    of_plugin.term = 1;
    check = rl_task::WholeTaskCheck(whole, split, of_plugin, {height}, nullptr);
    Check(check.term == 2 && check.message == "The task fits its model.", "the plugin's second term is the task's third");

    // Renamed after the new kind like a plugin's
    rl::TaskTerm& changed = whole.groups[1][1];
    rl_task::SetKind(changed, *rl_task::FindKind(description, 1, "upright"), whole.groups[1]);
    Check(changed.name == "upright" && changed.Find("body") && changed.Find("weight"),
          "a term keeps what fits when its kind changes: " + changed.name);

    // The picker
    const auto choices = rl_task::QuantityChoices(quantities, 3, "");
    Check(choices.size() == 4 && choices[0].group == "Robot" && !choices[0].fits && choices[1].name == "body/torso.position" &&
              choices[1].fits && choices[2].name == "body/foot.position" && choices[2].group == "Bodies" &&
              choices[1].facts == "3 \xC2\xB7 m" && choices[1].hover == "Torso position\nWhere it is",
          "quantities by group, the ones of another size marked");
    Check(rl_task::QuantityChoices(quantities, 0, " TORSO ").size() == 1 && rl_task::QuantityChoices(quantities, 0, "bod").size() == 2 &&
              rl_task::QuantityChoices(quantities, 0, "")[0].fits,
          "a search whatever the case; a term that takes any size takes them all");

    // Its code
    auto code = rl_task::BuildTermCode(kHeight, {height});
    Check(code.shown && code.ok && code.can_view && !code.can_approve && code.line == "Its code is approved on this PC.",
          "approved code: " + code.line);
    height.approved = false;
    code = rl_task::BuildTermCode(kHeight, {height});
    Check(!code.ok && code.can_approve && code.line.find("is not approved yet. It runs only after you approve it.") != std::string::npos,
          "code not approved: " + code.line);
    height.changed = true;
    Check(rl_task::BuildTermCode(kHeight, {height}).line.find("changed since you approved it") != std::string::npos, "changed code");
    code = rl_task::BuildTermCode(kHeight, {});
    Check(code.shown && !code.can_view && !code.can_approve &&
              code.line.find("The Python bundle project.hopper.terms is not on this PC") == 0,
          "a bundle that is not here: " + code.line);
    Check(!rl_task::BuildTermCode("upright", {height}).shown, "a plugin's term has no such line");
    Check(rl_task::LeftOutOfTaskFile(0).empty() && rl_task::LeftOutOfTaskFile(1).find("Its Python term is not") == 0 &&
              rl_task::LeftOutOfTaskFile(2).find("Its 2 Python terms are not") == 0,
          "what a task file leaves out");
}

}  // namespace

int main() {
    CheckNumbers();
    CheckNodeBody();
    CheckTermEditor();
    CheckEdits();
    CheckEnvironmentSection();
    CheckEngineTerms();
    if (failures == 0) std::printf("test_rl_task_presentation: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
