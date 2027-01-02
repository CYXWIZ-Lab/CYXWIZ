#include "core/node_status.h"

#include <algorithm>
#include <ctime>

namespace cyxwiz::servernode::core {

namespace {

std::tm Local(std::int64_t at) {
    const auto time = static_cast<std::time_t>(at);
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &time);
#else
    localtime_r(&time, &local);
#endif
    return local;
}

// "it said no" and "it said no." both end as one sentence
std::string Sentence(std::string words) {
    if (!words.empty() && words.back() != '.' && words.back() != '!' && words.back() != '?') words += '.';
    return words;
}

// Why the sign-in no longer counts, in the words of who refused it
std::string SignInOver(const ServerLink& link) {
    if (link.reason.empty()) return "Your sign-in ran out.";
    std::string words = Sentence(link.reason);
    if (words[0] >= 'a' && words[0] <= 'z') words[0] = static_cast<char>(words[0] - 'a' + 'A');
    return words;
}

std::string NotAnswering(const NodeFacts& facts, std::int64_t now) {
    const bool sign_in = facts.link.state == ServerLink::State::NoSignInService;
    std::string text = (sign_in ? "Your sign-in is due for renewal, and the CyxWiz sign-in service"
                                : ServerName(facts.server)) + " does not answer";
    if (facts.link.since > 0) text += " since " + ClockTime(facts.link.since, now);
    return text + ".";
}

const std::string kOfflineForOthers = " You are offline for everybody else.";
const std::string kToItsEnd = " This goes on to its end.";

std::string OwnProgram(const NodeFacts& facts) {
    return facts.own_program.empty() ? "Another program of yours" : facts.own_program;
}

// The computer is not kept awake on its battery
constexpr const char* kPlugIn = "Plug this computer in: on its battery it may go to sleep, and nobody reaches the node then.";

}  // namespace

std::string ClockTime(std::int64_t at, std::int64_t now) {
    const auto then = Local(at), today = Local(now);
    char text[32];
    const bool same_day = then.tm_yday == today.tm_yday && then.tm_year == today.tm_year;
    std::strftime(text, sizeof(text), same_day ? "%H:%M" : "%d %b %H:%M", &then);
    return text;
}

std::string ServerName(const std::string& address) {
    const auto scheme = address.find("://");
    std::string name = scheme == std::string::npos ? address : address.substr(scheme + 3);
    name = name.substr(0, name.find('/'));
    if (name.rfind('[', 0) == 0) return name.substr(0, name.find(']') + 1);  // [::1]:50051
    const auto colon = name.find(':');
    if (colon != std::string::npos && name.find(':', colon + 1) == std::string::npos) name.resize(colon);
    return name.empty() ? "The server" : name;
}

std::string StepInTerminal(NodeStep step, std::string words) {
    const char* command = nullptr;
    switch (step) {
        case NodeStep::SignIn: command = "cyxwiz-node sign-in"; break;
        case NodeStep::ChooseDevices: command = "cyxwiz-node lend DEVICE"; break;
        case NodeStep::CheckDevices: command = "cyxwiz-node check-devices"; break;
        case NodeStep::CheckOrChoose: command = "cyxwiz-node check-devices, cyxwiz-node lend DEVICE"; break;
        case NodeStep::GoOnline: command = "cyxwiz-node online"; break;
        case NodeStep::AllowTraining:
        case NodeStep::OtherAccount:
        case NodeStep::None: return words;
    }
    if (words.ends_with('.')) words.pop_back();
    return words + ": " + command;
}

bool HasToStayAwake(NodeState state) {
    // Without its server: asleep it would not notice that the server answers again
    return state == NodeState::Online || state == NodeState::Training || state == NodeState::NoConnection ||
           state == NodeState::Checking || state == NodeState::Connecting || state == NodeState::OwnWork;
}

std::optional<bool> OfflineChoice(const NodeStatus& node) {
    switch (node.state) {
        case NodeState::Online:
        case NodeState::Training:
        case NodeState::OwnWork:
        case NodeState::Offline: return !node.offline;
        default: return {};
    }
}

// How it is with the central server and those who use the machine
static NodeStatus StatusAtTheServer(const NodeFacts& facts, std::int64_t now) {
    using Link = ServerLink::State;
    const auto& link = facts.link;
    NodeStatus status;
    status.since = link.since;
    status.reserved_until = facts.reserved_until > now ? facts.reserved_until : 0;
    status.offline = facts.offline && link.state != Link::NotJoined;

    if (facts.in_group) {
        status.state = NodeState::Training;
        status.title = "Training in a group";
        status.text = "This machine belongs to a training group and takes no other jobs until the group ends.";
        if (status.offline) status.text += kOfflineForOthers + kToItsEnd;
        status.since = 0;
        if (facts.on_battery) status.next_step = kPlugIn;
        return status;
    }
    // Someone's job goes on whatever happens to the server, so it comes first
    if (facts.jobs > 0 || facts.reserved_until > now) {
        status.state = NodeState::Training;
        status.title = facts.jobs > 0 ? "Training for someone" : "Reserved for someone";
        status.since = 0;
        if (facts.reserved_until > now && !status.offline) {
            status.text = "This machine is reserved until " + ClockTime(facts.reserved_until, now) + " and " +
                          (facts.jobs == 0   ? "waits for a job."
                           : facts.jobs == 1 ? "has one job."
                                             : "has " + std::to_string(facts.jobs) + " jobs.");
        } else {
            status.text = facts.jobs == 0   ? "This machine waits for a job of whoever reserved it."
                          : facts.jobs == 1 ? "One job is on this machine."
                                            : std::to_string(facts.jobs) + " jobs are on this machine.";
        }
        if (facts.checking) status.text += " The node tries its device first, and no job gets in until that is done.";
        if (link.state == Link::NotAnswering || link.state == Link::NoSignInService) {
            status.text += " " + NotAnswering(facts, now) + (facts.jobs > 0 ? " The job goes on." : "");
        } else if (link.state == Link::SignInNeeded) {
            status.text += " " + SignInOver(link) + (facts.jobs > 0 ? " The job goes on." : "");
            status.next_step = "Sign in again.";
            status.step = NodeStep::SignIn;
        }
        // Whoever has it can still get more time
        if (status.offline) {
            status.text += kOfflineForOthers +
                           (status.reserved_until > 0 ? " The reservation goes on until " + ClockTime(facts.reserved_until, now) +
                                                            ", or longer if the renter extends it."
                                                      : kToItsEnd);
        }
        if (facts.on_battery && status.next_step.empty()) status.next_step = kPlugIn;
        if (facts.jobs > 0 && facts.own_use > 0) {
            status.notice = OwnProgram(facts) + " uses " + std::to_string(facts.own_use) + "% of the graphics card, so " +
                            (facts.jobs == 1 ? "this job runs" : "these jobs run") +
                            " slower. Nothing is stopped, and your reputation score stays as it is.";
        }
        return status;
    }

    if (facts.checking) {
        status.state = NodeState::Checking;
        status.title = "Checking devices";
        status.text = facts.trying ? "The node tries whether jobs on the devices that you lend can be closed in. No job gets "
                                     "in until it knows."
                                   : "Each device trains small tests and the results are compared with known answers. Jobs "
                                     "only run on devices that pass.";
        if (!facts.check_step.empty()) status.text += " Now: " + facts.check_step;
        status.since = 0;
        return status;
    }
    if (link.state == Link::SignInNeeded) {
        status.state = NodeState::SignedOut;
        status.title = "Signed out";
        status.text = SignInOver(link) + " Nobody can reserve this machine.";
        status.next_step = "Sign in again.";
        status.step = NodeStep::SignIn;
        return status;
    }
    if (!facts.signed_in) {
        status.state = NodeState::SignedOut;
        status.title = "Signed out";
        status.text = "Nobody can reserve this machine.";
        status.next_step = "Sign in with your CyxWiz account.";
        status.step = NodeStep::SignIn;
        return status;
    }

    if (link.state == Link::NotJoined && facts.devices_problem.empty() && facts.training_allowed && !facts.device_verified) {
        status.state = NodeState::NotSetUp;
        status.title = "Not set up";
        status.text = "This machine is not offered to others yet. Jobs only run on devices that passed a check, so that "
                      "comes first; then you choose what you lend.";
        status.next_step = "Check the devices.";
        status.step = NodeStep::CheckDevices;
        return status;
    }
    status.state = NodeState::NeedsAttention;
    status.title = "Needs attention";
    if (!facts.training_allowed) {
        status.text = "Training is switched off in the settings, so this node refuses every job.";
        status.next_step = "Switch it on in the settings.";
        status.step = NodeStep::AllowTraining;
        status.since = 0;  // the server's time says nothing of when this began
        return status;
    }
    if (!facts.device_verified) {
        status.text = facts.device.empty()
                          ? "No device of this machine passed its check yet, so this node refuses every job."
                          : "Jobs would train on " + facts.device +
                                ", which has not passed its check on this machine. Until then this node refuses them.";
        status.next_step = "Check the devices.";
        status.step = NodeStep::CheckDevices;
        status.since = 0;
        return status;
    }
    if (!facts.devices_problem.empty()) {
        status.text = facts.devices_problem;
        status.next_step = "Check the devices, or choose again what you lend.";
        status.step = NodeStep::CheckOrChoose;
        status.since = 0;
        return status;
    }
    if (!facts.program_problem.empty()) {
        status.text = "Nobody can reserve this machine: " + Sentence(facts.program_problem);
        status.next_step = facts.program_next_step;
        status.since = 0;
        return status;
    }
    if (!facts.disk_problem.empty()) {
        status.text = "Nobody can reserve this machine: " + Sentence(facts.disk_problem);
        status.next_step = "Make room on the disk with the jobs' data, connect it again if it is away, or name another folder "
                           "for the data (CYXWIZ_NODE_DATA_DIR).";
        status.since = 0;
        return status;
    }
    if (link.state == Link::Refused) {
        status.text = ServerName(facts.server) + " refused this node: " + Sentence(link.reason);
        if (link.too_old) {
            status.next_step = "Whoever runs the server updates it. The node asks again every minute.";
            return status;
        }
        status.next_step = "If this machine belongs to another account, sign in with that one. The node asks again every minute.";
        status.step = NodeStep::OtherAccount;
        return status;
    }

    if (status.offline) {
        status.state = NodeState::Offline;
        status.title = "Offline, by your choice";
        status.text = "Nobody can reserve this machine until you go online again.";
        if (link.state == Link::NotAnswering || link.state == Link::NoSignInService) {
            status.text += " " + NotAnswering(facts, now);
        }
        status.next_step = "Go online when others may use it again.";
        status.step = NodeStep::GoOnline;
        status.since = 0;
        return status;
    }

    switch (link.state) {
        case Link::Connecting:
            status.state = NodeState::Connecting;
            status.title = "Connecting";
            status.text = "This node asked " + ServerName(facts.server) +
                          " and waits for its answer. Nobody can reserve this machine before that.";
            status.since = 0;
            break;
        case Link::NotAnswering:
        case Link::NoSignInService:
            status.state = NodeState::NoConnection;
            status.title = "No connection";
            status.text = NotAnswering(facts, now) +
                          " The node tries again by itself. Nobody can reserve this machine until it answers.";
            break;
        case Link::Connected:
            if (facts.own_work_since > 0) {
                status.state = NodeState::OwnWork;
                status.title = "Busy with your own work";
                status.text = (facts.own_use > 0 ? OwnProgram(facts) + " uses the graphics card that you lend. Nobody can reserve "
                                                                       "this machine meanwhile. The node"
                                                 : "Your own programs do not keep the graphics card busy any more. The node") +
                              std::string(" offers it again by itself after 5 quiet minutes.");
                status.since = facts.own_work_since;
                if (facts.on_battery) status.next_step = kPlugIn;
                break;
            }
            status.state = NodeState::Online;
            status.title = "Online and free";
            status.since = std::max(link.since, facts.not_free_until);  // free since its last job, not since it went online
            status.text = "Ready for the next job. People with a CyxWiz account can reserve this machine; the node takes "
                          "their job by itself.";
            if (facts.on_battery) status.next_step = kPlugIn;
            break;
        default:
            status.state = NodeState::NotSetUp;
            status.title = "Not set up";
            status.text = "This machine is not offered to others.";
            status.next_step = "Choose what you lend, then apply it.";
            status.step = NodeStep::ChooseDevices;
    }
    return status;
}

std::string JobsAreOpenOn(const std::string& device) {
    return "Jobs on " + device + " are not closed in: they have all the rights of your account on this computer.";
}

NodeStatus StatusOf(const NodeFacts& facts, std::int64_t now) {
    auto status = StatusAtTheServer(facts, now);
    if (facts.jobs_are_open) {
        status.text += " Jobs are not closed in here (jobs.closed_in): the program that trains them has all of your rights.";
    }
    for (const auto& device : facts.open_devices) status.text += " " + JobsAreOpenOn(device);
    for (const auto& device : facts.left_out) {
        status.text += " " + device + " is not lent: it passed its check, but does not work closed in.";
    }
    // Its owner's own models: whatever the state is, others can use the machine as before
    if (!facts.models_problem.empty()) status.text += " It serves no models: " + facts.models_problem;
    return status;
}

}  // namespace cyxwiz::servernode::core
