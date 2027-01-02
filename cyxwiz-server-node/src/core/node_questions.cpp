#include "core/node_questions.h"

namespace cyxwiz::servernode::core {

namespace {

const std::string kSomebody = "Somebody uses this machine now: a job runs, or it is reserved for one. ";
const std::string kThatEnds = "That ends, and the person who sent the job is told. ";

// The way out that costs nobody anything; whoever is offline already knows it
std::string Instead(const NodeStatus& node) {
    return node.offline ? "" : " When you go offline instead, nobody new gets in, and they keep it to the end.";
}

}  // namespace

std::string StartsWhen(StartEntry::When when) {
    if (when == StartEntry::When::WithComputer) return "with the computer";
    if (when == StartEntry::When::ByHand) return "only by hand";
#ifdef _WIN32
    return "when you sign in to Windows";
#elif defined(__APPLE__)
    return "when you sign in at this Mac";
#else
    return "when you sign in to this computer";
#endif
}

std::string ReputationCost(const std::string& act, bool surely) {
    return act + (surely ? " lowers" : " can lower") +
           " this machine's reputation score at the server, which people see when they choose a machine.";
}

// The server hears no more of such a node, and a job needs no server to go on
std::string CostOfLeaving() { return "A job that runs goes on to the end, and the reservation ends early. " + ReputationCost(); }

std::string AskBeforeStop(const NodeStatus& node, std::optional<StartEntry::When> starts, int models) {
    std::string words = node.state == NodeState::Training
                            ? kSomebody + kThatEnds + ReputationCost() + Instead(node)
                            : "Nobody can reserve this machine until the node is started again.";
    if (models > 0) {
        words += models == 1 ? " The model that it serves stops answering your programs."
                             : " The " + std::to_string(models) + " models that it serves stop answering your programs.";
    }
    if (!starts) words += " It runs on another computer, and only that one can start it again.";
    else if (*starts != StartEntry::When::ByHand) words += " The node also starts by itself " + StartsWhen(*starts) + ".";
    return words;
}

// The server counts a job that ended without a result at once. A reservation without
// one goes on when the node is back before the server missed it.
std::string AskBeforeRestart(const NodeStatus& node, bool has_job) {
    if (node.state != NodeState::Training) return {};
    return kSomebody + "A restart ends that, and the person who sent the job is told. " + ReputationCost("It", has_job);
}

std::string AskBeforeOtherServer(const NodeStatus& node, const std::string& server) {
    if (node.state == NodeState::SignedOut) return {};
    return "The node signs out of " + server + " and starts again. " +
           (node.state == NodeState::Training ? kSomebody + kThatEnds + ReputationCost() + " " : "") +
           "Then you sign in at the new server.";
}

std::string AskBeforeSignOut(const NodeStatus& node, bool has_open_devices) {
    return (node.state == NodeState::Training ? kSomebody + CostOfLeaving() + Instead(node) + " " : "") +
           "Nobody can reserve this machine any more, and it leaves the devices of your account. What you lend stays chosen "
           "for the next sign-in" + (has_open_devices ? ", but for devices on which jobs are not closed in." : ".");
}

std::string AskBeforeLendingNothing(const NodeStatus& node) {
    return node.state == NodeState::Training ? kSomebody + CostOfLeaving() + Instead(node) : "";
}

// Only Windows closes jobs in, so that only there one can be asked not to
std::string AskBeforeOpenJobs(const std::string& device) {
    return "A job on the " + device + " runs with all the rights of your Windows account. A job that somebody made for it can "
           "read, change and delete your files, and use your network.\n\n"
           "Say yes only when you trust everybody who can reserve this machine.";
}

std::string AskBeforeStopJob(const std::string& job) {
    return job + " ends now. The person who sent it is told that you stopped it. " + ReputationCost("Stopping somebody's job");
}

std::string AskBeforeStopModel(const std::string& model) {
    return model + " stops answering your programs, and its memory is free again. Its file stays; to serve it again, deploy it "
                   "from the Engine.";
}

}  // namespace cyxwiz::servernode::core
