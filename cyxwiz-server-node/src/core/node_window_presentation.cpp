#include "core/node_window_presentation.h"

#include "core/model_words.h"
#include "core/node_status.h"
#include "core/node_words.h"
#include "ipc/job_messages.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>

namespace cyxwiz::servernode::core {

namespace pb = cyxwiz::daemon;

namespace {

constexpr std::size_t kEndedJobs = 3;
constexpr const char* kOfflineHint = "Nobody new gets in until you go online again. Whoever has this machine now keeps it to the end.";

template <typename... Values>
std::string Text(const char* format, Values... values) {
    char text[64];
    std::snprintf(text, sizeof(text), format, values...);
    return text;
}

WindowButton Button(NodeAction action, const char* label, bool primary = false, const char* hint = "") {
    return {action, label, hint, primary};
}

WindowTone ToneOf(NodeState state) {
    switch (state) {
        case NodeState::Online: return WindowTone::Good;
        case NodeState::Training:
        case NodeState::Checking: return WindowTone::Running;
        case NodeState::NeedsAttention: return WindowTone::Warning;
        case NodeState::NoConnection:
        case NodeState::OwnWork: return WindowTone::Caution;
        case NodeState::SignedOut:
        case NodeState::NotSetUp:
        case NodeState::Offline:
        case NodeState::Connecting: break;
    }
    return WindowTone::Waiting;
}

std::vector<WindowButton> ActionsOf(const NodeStatus& node) {
    std::vector<WindowButton> actions;
    if (const auto offline = OfflineChoice(node)) {
        actions = {*offline ? Button(NodeAction::GoOffline, OfflineLabel(true), false, kOfflineHint)
                            : Button(NodeAction::GoOnline, OfflineLabel(false), node.state == NodeState::Offline)};
    }
    switch (node.state) {
        case NodeState::NoConnection:
            actions = {Button(NodeAction::OpenSettings, "Server settings"), Button(NodeAction::TryNow, "Try now", true)};
            break;
        case NodeState::Checking:
            actions = {Button(NodeAction::StopCheck, "Stop", false, "What it has not finished keeps its earlier result.")};
            break;
        case NodeState::Online:
        case NodeState::Training:
        case NodeState::Offline:
        case NodeState::OwnWork:
        case NodeState::NotSetUp:
        case NodeState::NeedsAttention:
        case NodeState::SignedOut:
        case NodeState::Connecting:
            break;
    }
    switch (node.step) {
        case NodeStep::SignIn:
            actions.push_back(Button(NodeAction::SignIn, "Sign in", true));
            break;
        case NodeStep::ChooseDevices:
            actions.push_back(Button(NodeAction::ChooseDevices, "Choose what you lend", true));
            break;
        case NodeStep::CheckOrChoose:
            actions.push_back(Button(NodeAction::ChooseDevices, "Change what you lend"));
            [[fallthrough]];
        case NodeStep::CheckDevices:
            actions.push_back(Button(NodeAction::CheckDevices, "Check devices", true,
                                     "It takes some minutes. You can go on working, and jobs wait until it is over."));
            break;
        case NodeStep::AllowTraining:
            actions.push_back(Button(NodeAction::OpenSettings, "Open the settings", true));
            break;
        case NodeStep::OtherAccount:
            actions.push_back(Button(NodeAction::SignIn, "Use another account"));
            actions.push_back(Button(NodeAction::TryNow, "Try now", true));
            break;
        case NodeStep::GoOnline:
        case NodeStep::None:
            break;
    }
    return actions;
}

const char* Doing(NodeAction action) {
    switch (action) {
        case NodeAction::StartNode: return "Starting...";
        case NodeAction::CheckDevices: return "Starting the check...";
        case NodeAction::StopCheck: return "Stopping...";
        case NodeAction::GoOffline: return "Going offline...";
        case NodeAction::GoOnline: return "Going online...";
        case NodeAction::TryNow: return "Asking...";
        case NodeAction::StopNode:  // the settings page says it
        case NodeAction::SignIn:
        case NodeAction::ChooseDevices:
        case NodeAction::OpenSettings: break;
    }
    return nullptr;
}

// "Fast Card (OpenCL): 7 of 23 checks", "Fast Card (OpenCL): speed"
CheckNow ReadCheck(const std::string& step) {
    CheckNow check;
    check.text = "Checking the devices";
    const auto colon = step.rfind(": ");
    if (colon == std::string::npos) return check;
    const std::string what = step.substr(colon + 2);
    check.text = (what == "speed" ? "Measuring " : "Checking ") + step.substr(0, colon);
    int done = 0, all = 0;
    const char* const end = what.data() + what.size();
    const auto first = std::from_chars(what.data(), end, done);
    if (first.ec != std::errc() || !std::string(first.ptr, end).starts_with(" of ")) return check;
    if (std::from_chars(first.ptr + 4, end, all).ec != std::errc() || all < 1) return check;
    check.count = std::to_string(done) + " of " + std::to_string(all);
    check.fraction = std::clamp(static_cast<float>(done) / static_cast<float>(all), 0.0f, 1.0f);
    return check;
}

// How much longer it trains, from how long it took so far; 0: too early to say
std::int64_t TimeLeft(const NodeJob& job, std::int64_t now) {
    if (job.phase != JobPhase::Training || job.started_at <= 0) return 0;
    // A job that goes on from a checkpoint did not do its first epochs here
    const double before = job.epochs > 0 && job.losses_from > 1 ? double(job.losses_from - 1) / job.epochs : 0.0;
    const double done = job.progress - before;
    const auto took = now - job.started_at;
    if (took < 10 || done < 0.01) return 0;
    return static_cast<std::int64_t>(std::llround(static_cast<double>(took) * (1.0 - job.progress) / done));
}

std::string LossText(double loss) {
    return std::abs(loss) >= 100 ? Text("%.0f", loss) : loss != 0 && std::abs(loss) < 0.001 ? Text("%.1e", loss)
                                                                                             : Text("%.3f", loss);
}

std::vector<JobNow::Point> Curve(const NodeJob& job) {
    std::vector<JobNow::Point> curve;
    for (std::size_t i = 0; i < job.losses.size(); ++i) {
        if (!std::isfinite(job.losses[i])) continue;
        curve.push_back({job.losses_from + static_cast<int>(i) * job.losses_step, job.losses[i], 0.0f});
    }
    if (curve.size() < 2) return {};
    // From 0 up; a loss below that has its own lowest
    float low = 0.0f, high = 0.0f;
    for (const auto& point : curve) {
        low = std::min(low, point.loss);
        high = std::max(high, point.loss);
    }
    for (auto& point : curve) point.height = high > low ? (point.loss - low) / (high - low) : 0.0f;
    return curve;
}

// `own`: the part that the owner's programs have of the lent card is told apart; gets it
std::vector<MachineUse> Use(const pb::GetStatusResponse& status, std::optional<float>* own) {
    std::vector<MachineUse> use;
    if (!status.has_metrics()) return use;
    const auto& metrics = status.metrics();
    const auto percent = [&](std::string name, std::string device, float part) {
        part = std::clamp(part, 0.0f, 1.0f);
        use.push_back({std::move(name), std::move(device), Text("%.0f%%", part * 100.0), part});
    };
    const auto known = std::count_if(metrics.gpus().begin(), metrics.gpus().end(), [](const auto& g) { return g.usage_known(); });
    int number = 0;
    for (const auto& gpu : metrics.gpus()) {
        if (!gpu.usage_known()) continue;
        percent(known > 1 ? "Graphics " + std::to_string(++number) : "Graphics", gpu.name(), gpu.usage_3d());
        if (!own || !gpu.jobs_train_on_it() || !gpu.others_known()) continue;
        *own = use.back().own = std::clamp(gpu.usage_others(), 0.0f, use.back().fraction);
    }
    percent("Processor", "", metrics.cpu_usage());
    if (metrics.ram_total_bytes() > 0) {
        constexpr double kGigabyte = 1024.0 * 1024.0 * 1024.0;
        const double used = static_cast<double>(metrics.ram_used_bytes()), all = static_cast<double>(metrics.ram_total_bytes());
        use.push_back({"Memory", "", Text("%.1f of %.1f GB", used / kGigabyte, all / kGigabyte), static_cast<float>(used / all)});
    }
    return use;
}

std::string LateWords(const NodeAnswers& answers, std::int64_t now) {
    return "The node has not answered since " + ClockTime(answers.answered_at, now) + ". This is how it was then.";
}

bool IsLate(const NodeAnswers& answers) { return answers.node == NodeAnswers::Node::Late && answers.answered_at > 0; }

}  // namespace

std::int64_t TimeOf(const NodeAnswers& answers, std::int64_t now) { return IsLate(answers) ? answers.answered_at : now; }

std::string ListWords(const std::string& problem, bool known) {
    if (known) return problem.empty() ? "" : problem + " What you see here is older.";
    return problem.empty() ? "Asking the node..." : problem;
}

JobNow ShowJob(const NodeJob& job, std::int64_t reserved_until, std::int64_t now) {
    JobNow shown;
    shown.id = job.id;
    shown.name = JobName(job);
    shown.fraction = std::clamp(static_cast<float>(job.progress), 0.0f, 1.0f);
    const bool counts = Runs(job.phase) && job.epochs > 0;
    shown.state = counts ? EpochWords(job) : JobPhaseName(job.phase);
    if (counts && job.phase == JobPhase::Paused) shown.state = "paused, " + shown.state;
    if (const auto left = TimeLeft(job, now); left > 0) shown.facts.push_back({"Time left", "about " + Took(left)});
    if (!job.device.empty()) shown.facts.push_back({"Runs on", job.device});
    if (std::isfinite(job.last.validation_accuracy)) {
        shown.facts.push_back({"Validation accuracy", Text("%.1f%%", job.last.validation_accuracy * 100.0)});
    } else if (std::isfinite(job.last.validation_loss)) {
        shown.facts.push_back({"Validation loss", LossText(job.last.validation_loss)});
    }
    if (reserved_until > now) {
        shown.facts.push_back({"Reserved until", ClockTime(reserved_until, now) + ", in " + Took(reserved_until - now)});
    }
    if (Runs(job.phase) && job.last.epoch > 0 && std::isfinite(job.last.loss)) shown.loss = LossText(job.last.loss);
    shown.curve = Curve(job);
    return shown;
}

EndedJob ShowEndedJob(const NodeJob& job, std::int64_t now) {
    return {job.id, JobName(job), job.device, When(job.received_at, now),
            job.started_at > 0 && job.ended_at > 0 ? Took(job.ended_at - job.started_at) : "-", Outcome(job),
            job.phase == JobPhase::Finished  ? WindowTone::Good
            : job.phase == JobPhase::Stopped ? WindowTone::Caution
                                             : WindowTone::Bad};
}

ModelsPage ShowModels(const pb::ListModelsResponse& served, bool windows, std::int64_t now) {
    ModelsPage page;
    for (const auto& model : served.models()) {
        ModelCard card{model.id(), model.name()};
        card.state = StateWords(model, now);
        if (model.state() == pb::MODEL_STATE_FAILED) {
            card.tone = WindowTone::Bad;
            card.problem = model.problem();
        } else {
            card.tone = model.state() == pb::MODEL_STATE_ANSWERS ? WindowTone::Good : WindowTone::Waiting;
            card.facts.push_back({"Format", FormatWords(model)});
            if (!model.runs_on().empty()) card.facts.push_back({"Runs on", model.runs_on()});
        }
        if (model.state() == pb::MODEL_STATE_ANSWERS) {
            card.facts.push_back({"Memory", MemoryWords(model)});
            card.memory_hint = "Reckoned: the model itself, and what a request needs besides" +
                               (model.rows_at_once() > 0 ? ", of up to " + Grouped(model.rows_at_once()) +
                                                               (model.rows_at_once() == 1 ? " row." : " rows at once.")
                                                         : ".");
            card.facts.push_back({"Requests", RequestWords(model, now)});
            if (model.requests() > 0) card.facts.push_back({"Time for one", TimeWords(model) + " on average"});
            card.example = ExampleCommand(model, served.address(), windows);
        }
        page.models.push_back(std::move(card));
    }
    if (page.models.empty()) {
        page.text = served.serving()           ? "No model is served here."
                    : served.problem().empty() ? "Serving models is switched off in the settings."
                                               : "This node serves no models: " + served.problem();
        page.first = served.serving()           ? ""
                     : served.problem().empty() ? "Switch on \"Serve models\" in the settings first."
                                                : "Choose another port in the settings, or end the program that has this one. Then start "
                                                  "the node again. Ports that are not in the settings are in the node's settings file.";
        page.empty = served.only_this_machine()
                         ? "The node can train for others at the same time. Only programs on this computer can ask your models."
                         : "The node can train for others at the same time.";
        return page;
    }
    page.address = served.address();
    page.text = served.only_this_machine() ? "Programs on this computer can ask these models. Other computers cannot."
                                           : "Programs on this computer can ask these models, and other computers can too: "
                                             "the node's settings file opens the address to your network.";
    for (const auto& room : served.rooms()) {
        const auto lent = static_cast<double>(room.lent_bytes());
        const auto part = [&](const std::string& what, std::uint64_t bytes) {
            return SharedMemory::Part{what + " " + MegabyteWords(bytes),
                                      std::clamp(static_cast<float>(static_cast<double>(bytes) / lent), 0.0f, 1.0f)};
        };
        const auto taken = room.models_bytes() + room.jobs_bytes();
        SharedMemory shared;
        shared.device = room.device() + ", " + MegabyteWords(room.lent_bytes());
        shared.models = part("Your models", room.models_bytes());
        if (room.jobs() > 0) {
            shared.jobs = part(room.jobs() == 1 ? "The job that trains" : "The " + std::to_string(room.jobs()) + " jobs", room.jobs_bytes());
        }
        shared.free = part("Free", room.lent_bytes() > taken ? room.lent_bytes() - taken : 0);
        page.memory.push_back(std::move(shared));
    }
    return page;
}

std::string AskBeforeServingNothing(int models) {
    if (models <= 0) return {};
    if (models == 1) {
        return "The model that this node serves stops answering your programs, and its memory is free again. It comes back when you "
               "switch this on again.";
    }
    return "The " + std::to_string(models) + " models that this node serves stop answering your programs, and their memory is free "
           "again. They come back when you switch this on again.";
}

NodeWindow ShowNode(const NodeAnswers& answers, std::int64_t now) {
    NodeWindow window;
    const auto finish = [&] {
        if (window.brief.empty()) window.brief = window.title;
        const auto busy = [&](WindowButton& button) {
            if (button.action == *answers.doing) {
                if (const char* words = Doing(button.action)) button.label = words;
            }
            button.enabled = false;
        };
        if (answers.doing) {
            for (auto& button : window.actions) busy(button);
            if (window.start) busy(*window.start);
        }
        for (auto& notice : NotDone(answers)) window.notices.push_back(std::move(notice));
        return window;
    };
    const bool never_answered = answers.answered_at == 0;
    if (answers.restarting) {
        window.title = "The node starts again";
        window.text = "This takes some seconds. It goes online by itself.";
        return finish();
    }
    if (answers.stopping) {
        window.title = "The node stops";
        window.text = "This takes some seconds, and longer while a job is saved.";
        return finish();
    }
    if (answers.node == NodeAnswers::Node::None && !answers.startable) {
        window.title = "The node does not answer";
        window.text = "This window looks at a node on another computer, or at another port than this machine's settings say. "
                      "Start the node there.";
        return finish();
    }
    if (answers.node == NodeAnswers::Node::None) {
        window.title = "The node is not running";
        window.text = "The node works in the background: it lends this machine and trains the jobs. While it is not running, "
                      "nobody can reserve this machine.";
        constexpr const char* kGoesOn = "It goes on in the background when you close this window.";
        window.actions = {Button(NodeAction::StartNode, "Start the node", true, kGoesOn)};
        window.start = Button(NodeAction::StartNode, "Start", false, kGoesOn);
        return finish();
    }
    if (never_answered) {
        window.title = "Asking the node";
        window.text = answers.node == NodeAnswers::Node::Late ? "The node of this machine runs and has not answered yet." : "";
        return finish();
    }

    const auto& status = answers.status;
    const NodeStatus node = ipc::ReadNodeStatus(status.node());
    window.runs = true;
    window.goes_on = "You can close this window. The node goes on in the background";
    window.goes_on += answers.startable && status.has_icon() ? ": its icon is at the clock, among the hidden icons." : ".";
    window.signed_out = node.state == NodeState::SignedOut;
    window.tone = ToneOf(node.state);
    if (IsLate(answers)) {
        window.tone = WindowTone::Caution;
        window.late = LateWords(answers, now);
        window.as_of = "as of " + ClockTime(answers.answered_at, now);
    }
    window.title = node.title;
    window.text = node.text;
    window.machine = status.machine_name();
    if (node.state == NodeState::Checking) {
        window.text = window.text.substr(0, window.text.find(" Now: "));  // that is below, with its bar
        window.check = ReadCheck(answers.devices ? answers.devices->check_step() : "");
    }
    if (node.state == NodeState::OwnWork) {
        window.brief = "Your own work";
        window.text_link = "Settings";
        const std::string lent = "that you lend";
        const auto at = window.text.find(lent);
        if (node.since > 0 && at != std::string::npos) window.text.insert(at + lent.size(), ", since " + ClockTime(node.since, now));
    }
    if (!node.notice.empty()) window.notices.push_back({WindowTone::Caution, node.notice});
    // What no button says
    if (node.step == NodeStep::None || node.step == NodeStep::OtherAccount) {
        if (!node.next_step.empty()) window.text += " " + node.next_step;
    }

    const std::vector<NodeJob> none;
    const auto& jobs = answers.jobs ? *answers.jobs : none;
    const auto at = TimeOf(answers, now);
    for (const auto& job : jobs) {
        if (!HasEnded(job.phase)) {
            window.jobs.push_back(ShowJob(job, node.reserved_until, at));
        } else if (window.ended.size() < kEndedJobs) {
            window.ended.push_back(ShowEndedJob(job, at));
        }
    }
    // Why a list is missing is said once, above; its card only says that it is
    constexpr const char* kNotKnown = "Not known.";
    window.ended_words = answers.jobs                   ? "No job has ended here yet. When one has, it is listed here with its result."
                         : answers.jobs_problem.empty() ? ListWords("", false)
                                                        : kNotKnown;
    if (status.active_jobs() > 0) window.jobs_mark = std::to_string(status.active_jobs());
    if (status.active_deployments() > 0) window.models_mark = std::to_string(status.active_deployments());
    if (node.step == NodeStep::CheckDevices || node.step == NodeStep::CheckOrChoose) window.devices_mark = "!";
    window.actions = ActionsOf(node);

    if (answers.devices) {
        const bool offered = node.state != NodeState::NotSetUp && node.state != NodeState::SignedOut;
        for (const auto& device : answers.devices->devices()) {
            const std::string amount = offered ? LentAmount(device) : "";  // else it is what the node would lend
            window.lent.push_back({device.choice().device_name(), amount.empty() ? "Not lent" : amount, !amount.empty()});
        }
    }
    window.lent_words = answers.devices                   ? "No device was found."
                        : answers.devices_problem.empty() ? ListWords("", false)
                                                          : kNotKnown;
    std::optional<float> own;
    window.use = Use(status, node.state == NodeState::OwnWork || !node.notice.empty() ? &own : nullptr);
    if (own) window.own_use = Text("Your own programs %.0f%%", *own * 100.0);

    const auto old = [&](const std::string& problem, bool known) {
        if (problem.empty()) return;
        const auto words = ListWords(problem, known);
        const bool said = std::any_of(window.notices.begin(), window.notices.end(), [&](const auto& one) { return one.text == words; });
        if (!said) window.notices.push_back({WindowTone::Caution, words});
    };
    old(answers.devices_problem, answers.devices.has_value());
    old(answers.jobs_problem, answers.jobs.has_value());
    if (!window.signed_out && !status.machine_known() && !status.machine_problem().empty()) {
        window.notices.push_back({WindowTone::Warning, "Your account does not list this machine yet: " + status.machine_problem()});
    }
    if (!window.devices_mark.empty() && answers.devices && !answers.devices->check_problem().empty()) {
        window.notices.push_back({WindowTone::Caution, answers.devices->check_problem()});
    }
    return finish();
}

std::vector<WindowNotice> NotDone(const NodeAnswers& answers) {
    std::vector<WindowNotice> notices;
    for (const auto* words : {&answers.refusal, &answers.sign_out_problem}) {
        if (!words->empty()) notices.push_back({WindowTone::Caution, *words});
    }
    return notices;
}

bool OpensInBrowser(const std::string& address) {
    return address.starts_with("https://") || address.starts_with("http://");
}

SignInView ShowSignIn(const NodeAnswers& answers, const SignInNow& sign_in, bool filled, std::int64_t now) {
    SignInView card;
    card.title = "Sign in to lend this machine";
    card.text = "Use your CyxWiz account. The node stays signed in, also after a restart.";
    if (!answers.status.central_server().empty()) card.server = ServerName(answers.status.central_server());

    if (!sign_in.problem.empty()) {
        card.notice = {WindowTone::Bad, sign_in.problem};
    } else if (auto not_done = NotDone(answers); !not_done.empty()) {
        card.notice = std::move(not_done.front());
    } else if (IsLate(answers)) {
        card.notice = {WindowTone::Caution, LateWords(answers, now)};
    } else if (answers.status.central_server_status() == pb::CONNECTION_STATUS_AUTH_REQUIRED) {
        card.notice = {WindowTone::Caution, answers.status.node().text()};  // why it counts no more
    }
    card.shows_code = !sign_in.with_password && !sign_in.code.empty();
    if (card.shows_code) {
        card.code_text = "Enter this code on the page that opens, here or on your phone, and allow this machine:";
        card.code_time = "Waiting for you. The code is valid for " + CodeTime(sign_in.code_ends - now) + ".";
        return card;
    }
    card.shows_fields = sign_in.with_password;
    card.button = sign_in.asked ? "Signing in..." : "Sign in";
    card.button_enabled = !sign_in.asked && (!sign_in.with_password || filled);
    if (sign_in.password_allowed) {
        card.other_way = sign_in.with_password ? "Sign in with a code instead" : "Use email and password instead";
    }
    return card;
}

}  // namespace cyxwiz::servernode::core
