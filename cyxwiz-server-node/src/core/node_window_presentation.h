// node_window_presentation.h - what the node's window shows, made of the node's
// answers. No ImGui, no question to anyone, no clock of its own, so that the
// window draws exactly what the test checks.
#pragma once

#include "core/node_jobs.h"
#include "core/start_with_computer.h"
#include "daemon.pb.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::servernode::core {

// A colour of the theme
enum class WindowTone { Dim, Good, Running, Waiting, Caution, Warning, Bad };

// What the buttons of the overview do
enum class NodeAction {
    StartNode,
    StopNode,
    SignIn,
    ChooseDevices,  // goes to the devices
    CheckDevices,
    StopCheck,
    GoOffline,
    GoOnline,
    TryNow,         // asks the server now
    OpenSettings,
};

// What the window knows
struct NodeAnswers {
    enum class Node {
        Asked,    // for the first time
        Answers,
        Late,     // it runs, and does not answer in time
        None,     // none runs
    };
    Node node = Node::Asked;
    bool startable = true;    // it is this machine's, so that the window can start it
    bool restarting = false;  // the window asked for it, and it is not back yet
    bool stopping = false;    // the window asked for it, and it still answers
    StartEntry::When starts = StartEntry::When::ByHand;  // by itself, of a node that is `startable`
    std::int64_t answered_at = 0;  // the last time
    cyxwiz::daemon::GetStatusResponse status;
    std::optional<cyxwiz::daemon::GetDevicesResponse> devices;  // empty: not known yet
    std::optional<std::vector<NodeJob>> jobs;                   // the newest first, also ended ones
    std::optional<cyxwiz::daemon::ListModelsResponse> models;   // that it serves
    // Why the node did not give the newest of a list, which is an older one then; empty: it did
    std::string devices_problem, jobs_problem, models_problem;
    std::optional<NodeAction> doing;  // what the owner asked for and is not done yet
    std::string refusal;              // why the last thing was not done
    std::string sign_out_problem;     // what the last sign-out left; it stays through a restart
};

struct WindowButton {
    NodeAction action = NodeAction::GoOffline;
    std::string label;
    std::string hint;
    bool primary = false;
    bool enabled = true;
};

struct WindowNotice {
    WindowTone tone = WindowTone::Warning;
    std::string text;
};

struct CheckNow {
    std::string text;       // "Checking Intel Iris Xe Graphics (OpenCL)"
    std::string count;      // "7 of 23"; empty: no number to show
    float fraction = 0.0f;
};

struct JobNow {
    struct Point {
        int epoch = 0;
        float loss = 0.0f;
        float height = 0.0f;  // of the highest: 0 to 1
    };
    std::string id;
    std::string name;
    std::string state;      // "epoch 7 of 20", "loading its data"
    float fraction = 0.0f;
    std::vector<std::pair<std::string, std::string>> facts;  // "Time left", "about 11 min"
    std::string loss;       // the last one; empty: not known
    std::vector<Point> curve;  // two or more, or none
};

struct LentDevice {
    std::string name;
    std::string amount;     // "6,048 MB", "Not lent"
    bool lent = false;
};

struct MachineUse {
    std::string name;       // "Graphics"
    std::string device;     // which one; can be empty
    std::string text;       // "94%", "11.1 of 23.7 GB"
    float fraction = 0.0f;
    float own = 0.0f;       // the part of `fraction` that is its owner's programs, when it matters
};

struct EndedJob {
    std::string id;
    std::string name, device, when, took, result;
    WindowTone tone = WindowTone::Good;
};
// The time that the answers speak of: now, or the last answer of a node that is late with
// the next one. What is reckoned from an old answer does not go on running.
std::int64_t TimeOf(const NodeAnswers& answers, std::int64_t now);
// In the place of a list that is not here yet, or beside one that is old. Empty: it is the newest.
std::string ListWords(const std::string& problem, bool known);

// One job of the page of all jobs, as the overview shows it
JobNow ShowJob(const NodeJob& job, std::int64_t reserved_until, std::int64_t now);
EndedJob ShowEndedJob(const NodeJob& job, std::int64_t now);

struct NodeWindow {
    bool runs = false;        // a node answers, or did a moment ago
    bool signed_out = false;  // the sign-in is all there is to show
    WindowTone tone = WindowTone::Waiting;
    std::string title;
    std::string brief;        // the same in the navigation, where there is little room
    std::string text;
    std::string text_link;    // to the settings, behind the text; empty: none
    std::vector<WindowButton> actions;
    std::optional<WindowButton> start;  // in the navigation, so on every page: no node runs
    std::string goes_on;  // where the node is when this window is closed; empty: none runs
    std::vector<WindowNotice> notices;
    // On every page of a node that does not answer in time: since when, and the same in short
    std::string late, as_of;

    std::string machine;       // its name; can be empty
    std::string devices_mark;  // in the navigation; empty: none
    std::string jobs_mark;
    std::string models_mark;

    std::optional<CheckNow> check;
    std::vector<JobNow> jobs;
    std::vector<LentDevice> lent;
    std::string lent_words;        // while there is none
    std::vector<MachineUse> use;   // what this machine measures, and no other row
    std::string own_use;           // "Your own programs 46%": what MachineUse::own is; empty: none has it
    std::vector<EndedJob> ended;   // the last three
    std::string ended_words;       // while there is none
};

NodeWindow ShowNode(const NodeAnswers& answers, std::int64_t now);

// What was not done, or only in part. Every page on which the owner can ask for
// something shows it.
std::vector<WindowNotice> NotDone(const NodeAnswers& answers);

// ---- The page of the models that the owner's own programs ask

struct ModelCard {
    std::string id, name;
    WindowTone tone = WindowTone::Good;
    std::string state{};    // "answers since 09:12"
    std::string problem{};  // why it could not be loaded; empty: it could
    std::vector<std::pair<std::string, std::string>> facts{};  // "Runs on", "Intel Iris Xe Graphics"
    std::string memory_hint{};
    std::string example{};  // a command that asks it once; empty: it does not answer now
};

// The memory that models and jobs share, of one device
struct SharedMemory {
    struct Part {
        std::string words;  // "Your models 412 MB"
        float fraction = 0.0f;
    };
    std::string device;  // "Intel Iris Xe Graphics, 6,048 MB"
    Part models, jobs, free;  // `jobs` without words: none has a part
};

struct ModelsPage {
    std::string text;     // under the title
    std::string address;  // for programs; empty: no model is served
    std::vector<ModelCard> models;
    std::vector<SharedMemory> memory;
    std::string empty;    // what to know while there is none; empty: there is one
    std::string first;    // what to do in the settings before one can be served; empty: nothing
};
// `windows`: the system whose terminal the examples are for
ModelsPage ShowModels(const cyxwiz::daemon::ListModelsResponse& models, bool windows, std::int64_t now);
// Before serving is switched off, which only the window can do. Empty: no model answers now.
std::string AskBeforeServingNothing(int models);

// ---- The sign-in card. The node signs itself in; the window only asks it to.

struct SignInNow {
    bool password_allowed = true;  // a password goes to a node on this machine only
    bool with_password = false;  // email and password instead of a code
    bool asked = false;          // the node, and it has not answered
    std::string address, code;   // where to enter it; empty: there is none
    std::int64_t code_ends = 0;
    std::string problem;         // why the last sign-in failed
};

struct SignInView {
    std::string title;
    std::string text;
    std::optional<WindowNotice> notice;
    bool shows_code = false;
    std::string code_text;     // what to do with it
    std::string code_time;     // "Valid for 9 minutes"
    bool shows_fields = false;
    std::string button;        // "Sign in", "Signing in..."
    bool button_enabled = true;
    std::string other_way;     // the link that goes from one way to the other; empty: there is one way
    std::string server;        // "cloud.example.com"
};

// The page comes from the accounts service. The system opens a program's name as
// willingly as an address, so only an address of the web is opened.
bool OpensInBrowser(const std::string& address);

// `filled`: both fields have something in them
SignInView ShowSignIn(const NodeAnswers& answers, const SignInNow& sign_in, bool filled, std::int64_t now);

}  // namespace cyxwiz::servernode::core
