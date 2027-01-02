#include "cli/node_commands.h"

#include "core/model_words.h"
#include "core/node_questions.h"
#include "core/node_status.h"
#include "core/node_words.h"
#include "core/path_text.h"
#include "core/start_by_hand.h"
#include "ipc/job_messages.h"
#include "ipc/node_channel.h"

#include <google/protobuf/util/json_util.h>
#include <grpcpp/grpcpp.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <memory>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace cyxwiz::servernode::cli {

namespace pb = cyxwiz::daemon;
using core::Capital, core::Grouped, core::JobName, core::Outcome, core::StartsWhen, core::Took, core::When;

namespace {

constexpr const char* kUsage = R"(Usage: cyxwiz-node COMMAND [options]

How it is doing
  status                      The node's state, what it lends and its last job
  devices                     This machine's devices: checked, how fast, lent
  jobs [--last N]             The jobs it has and had, and why one ended
  logs [--last N] [--level warning] [--follow]
  models                      The models it serves to your own programs, and their address

Whose it is
  sign-in                     Shows a code. Enter it on the website, on any device, and
                              allow this machine. Also for another machine with --node:
                              nothing secret crosses the network
  sign-in --password          Asks for your email and password instead; only on the
                              node's own machine
  sign-out [--now]            Takes this machine out of your CyxWiz account; while
                              somebody uses it only if you add --now

What it lends
  lend DEVICE [--memory MB | --threads N] [--not-closed-in]
  lend DEVICE off [--now]     DEVICE: cpu, gpu, its number in the list, or part of its name.
                              The last one, while somebody uses it, only with --now.
                              --not-closed-in: also where jobs cannot be closed in. They have
                              all of your rights then
  offline, online             Nobody new gets in while it is offline; whoever has the
                              machine now keeps it to the end
  set offer-while-in-use yes | no
                              Whether others can also have this machine while your own
                              programs keep its graphics card busy. It begins with no
  check-devices [--stop]      Checks which devices train correctly, and how fast

What it does
  stop-job [ID] [--now]       Stops the job that runs, only if you add --now
  models stop NAME            Takes a model out of the memory; nobody can ask it any more
  stop [--now]                Stops the node; while somebody uses it only if you add --now
  service [on | off]          Starts the node with this computer, or no more. Alone it
                              says how that is

Options for every command
  --json                      The node's answer for a script
  --node ADDRESS              Another address than localhost:50054

It ends with 0: done, 1: refused or failed, 2: wrong use, 3: no node runs here.
)";

struct Options {
    std::string command;
    std::vector<std::string> words;  // after the command
    std::string node = "localhost:50054";
    std::string level;
    std::optional<int> last, memory, threads;
    bool json = false, follow = false, now = false, stop = false, password = false, help = false;
    bool not_closed_in = false;
    std::vector<std::string> given;  // the options as they were typed
};

struct Command {
    const char* name;
    std::vector<std::string> options;  // of its own, beside --json and --node
};
const std::vector<Command> kCommands = {
    {"status", {}},  {"devices", {}},   {"lend", {"--memory", "--threads", "--not-closed-in", "--now"}},
    {"jobs", {"--last"}}, {"logs", {"--last", "--level", "--follow"}},
    {"offline", {}}, {"online", {}},    {"check-devices", {"--stop"}}, {"set", {}},
    {"sign-in", {"--password"}}, {"sign-out", {"--now"}}, {"stop-job", {"--now"}},
    {"stop", {"--now"}}, {"service", {}}, {"models", {}}};

// A mistake of the person who typed: said once, with exit code 2
struct WrongUse {
    std::string words;
};
// The node said no, or did not carry it out
struct Refused {
    std::string words;
};
struct NoNode {};

// Whether an address is of the computer that this is typed on
bool OnThisMachine(const std::string& node) {
    const auto host = node.substr(0, node.rfind(':'));
    return host == "localhost" || host == "127.0.0.1" || host == "[::1]";
}

int Number(const std::string& option, const std::string& text) {
    int value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc() || end != text.data() + text.size() || value < 1) {
        throw WrongUse{option + " needs a whole number, 1 or more."};
    }
    return value;
}

Options Parse(const std::vector<std::string>& arguments) {
    Options options;
    for (size_t i = 0; i < arguments.size(); ++i) {
        std::string name = arguments[i];
        std::optional<std::string> given;
        if (name.rfind("--", 0) == 0) {
            if (const auto equals = name.find('='); equals != std::string::npos) {
                given = name.substr(equals + 1);
                name.resize(equals);
            }
        }
        const auto value = [&] {
            if (given) return *given;
            if (++i >= arguments.size()) throw WrongUse{name + " needs a value."};
            return arguments[i];
        };
        const auto flag = [&](bool& on) {
            if (given) throw WrongUse{name + " takes no value."};
            on = true;
        };
        if (name == "--json") flag(options.json);
        else if (name == "--follow") flag(options.follow);
        else if (name == "--now") flag(options.now);
        else if (name == "--stop") flag(options.stop);
        else if (name == "--password") flag(options.password);
        else if (name == "--not-closed-in") flag(options.not_closed_in);
        else if (name == "--help" || name == "-h") flag(options.help);
        else if (name == "--node") options.node = value();
        else if (name == "--level") options.level = value();
        else if (name == "--last") options.last = Number(name, value());
        else if (name == "--memory") options.memory = Number(name, value());
        else if (name == "--threads") options.threads = Number(name, value());
        else if (name.rfind("-", 0) == 0 && name.size() > 1) throw WrongUse{"There is no option " + name + "."};
        else if (options.command.empty()) options.command = name;
        else options.words.push_back(arguments[i]);
        if (name.rfind("--", 0) == 0) options.given.push_back(name);
    }
    if (options.help || options.command.empty() || options.command == "help") return options;
    const auto command = std::find_if(kCommands.begin(), kCommands.end(),
                                      [&](const Command& one) { return one.name == options.command; });
    if (command == kCommands.end()) throw WrongUse{"There is no command \"" + options.command + "\". See: cyxwiz-node help"};
    for (const auto& option : options.given) {
        if (option == "--json" || option == "--node") continue;
        if (std::find(command->options.begin(), command->options.end(), option) == command->options.end()) {
            throw WrongUse{options.command + " has no option " + option + ". See: cyxwiz-node help"};
        }
    }
    return options;
}

std::string Lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

// As many characters as it shows, not bytes: names can have an accent
std::string Padded(const std::string& text, size_t width) {
    const auto shown = static_cast<size_t>(
        std::count_if(text.begin(), text.end(), [](char c) { return (static_cast<unsigned char>(c) & 0xC0) != 0x80; }));
    return shown < width ? text + std::string(width - shown, ' ') : text;
}

// Columns as wide as their longest entry. The last of a row runs on.
void PrintTable(std::ostream& out, const std::vector<std::vector<std::string>>& rows) {
    std::vector<size_t> widths;
    for (const auto& row : rows) {
        widths.resize(std::max(widths.size(), row.size()));
        for (size_t c = 0; c + 1 < row.size(); ++c) widths[c] = std::max(widths[c], Padded(row[c], 0).size());
    }
    for (const auto& row : rows) {
        std::string line = " ";
        for (size_t c = 0; c < row.size(); ++c) line += " " + (c + 1 < row.size() ? Padded(row[c], widths[c]) + "  " : row[c]);
        line.erase(line.find_last_not_of(' ') + 1);
        out << line << "\n";
    }
}

std::string Lent(const pb::NodeDevice& device) {
    const auto amount = core::LentAmount(device);
    return amount.empty() ? "no" : amount;
}

// Of a device that passed its check: through what jobs use it, and whether they are closed in then
std::string CheckedWords(const pb::NodeDevice& device) {
    if (device.choice().not_closed_in()) return "Checked (" + device.path() + "), not closed in";
    if (device.closed_in_path().empty() && !device.open_path().empty()) return "Checked, does not work closed in";
    if (device.closed_in_tried()) return "Checked (" + device.closed_in_path() + ", closed in)";
    return "Checked (" + device.path() + ")";
}

const std::string kNothing = "nothing";

std::string LentDevices(const pb::GetDevicesResponse& devices) {
    std::string list;
    for (const auto& device : devices.devices()) {
        if (!device.choice().is_enabled()) continue;
        list += (list.empty() ? "" : "; ") + device.choice().device_name() + ", " + Lent(device);
    }
    return list.empty() ? kNothing : list;
}

std::string NextStep(const pb::NodeStatus& node) {
    return core::StepInTerminal(static_cast<core::NodeStep>(node.step()), node.next_step());
}

using Start = core::StartEntry::When;

const char* StartsJson(Start when) {
    return when == Start::WithComputer ? "withComputer" : when == Start::AtSignIn ? "atSignIn" : "byHand";
}

std::int64_t Now() { return static_cast<std::int64_t>(std::time(nullptr)); }

class Commands {
public:
    Commands(const Options& options, const Terminal& terminal)
        : options_(options),
          terminal_(terminal),
          out_(terminal.out),
          stub_(pb::DaemonService::NewStub(ipc::ChannelToNode(options.node))) {}

    void Status() {
        NoWords();
        const auto status = Call(&Stub::GetStatus, pb::GetStatusRequest());
        // Of the node on this machine only
        const auto entry = terminal_.start_with_computer && OnThisMachine(options_.node)
                               ? std::optional(terminal_.start_with_computer->Now())
                               : std::nullopt;
        if (options_.json) {
            auto answer = nlohmann::ordered_json::parse(JsonText(status));
            if (entry) answer["starts"] = StartsJson(entry->when);
            out_ << answer.dump(1) << "\n";
            return;
        }
        const auto& node = status.node();
        const auto now = Now();
        out_ << node.title();
        if (node.since() > 0) out_ << " since " << core::ClockTime(node.since(), now);
        out_ << "\n  " << node.text() << "\n";
        if (!node.notice().empty()) out_ << "  " << node.notice() << "\n";
        if (!node.next_step().empty()) out_ << "  " << NextStep(node) << "\n";
        out_ << "\n";

        std::vector<std::vector<std::string>> facts;
        if (const auto server = core::ServerWords(status); !server.empty()) facts.push_back({"Server", server});
        const auto lent = LentDevices(Call(&Stub::GetDevices, pb::GetDevicesRequest()));
        const bool offered = node.state() != pb::NODE_STATE_SIGNED_OUT && node.state() != pb::NODE_STATE_NOT_SET_UP;
        facts.push_back({offered || lent == kNothing ? "Lending" : "Chosen", lent});  // still there for the next sign-in
        pb::ListJobsRequest jobs;
        jobs.set_include_completed(true);
        jobs.set_limit(1);
        const auto newest = Call(&Stub::ListJobs, jobs);
        for (const auto& message : newest.jobs()) {
            const auto job = ipc::ReadJobInfo(message);
            std::string words = JobName(job) + ": " + Outcome(job);
            if (core::HasEnded(job.phase) && job.ended_at > 0) {
                words += " (" + When(job.ended_at, now);
                if (job.started_at > 0) words += ", " + Took(job.ended_at - job.started_at);
                words += ")";
            }
            facts.push_back({core::HasEnded(job.phase) ? "Last job" : "Job", words});
        }
        if (entry) {
            facts.push_back({"Starts", StartsWhen(entry->when) +
                                           (entry->problem.empty() ? "" : ". What is wrong: cyxwiz-node service")});
        }
        PrintTable(out_, facts);
    }

    void Devices() {
        NoWords();
        const auto answer = Call(&Stub::GetDevices, pb::GetDevicesRequest());
        if (options_.json) return Json(answer);
        std::vector<std::vector<std::string>> rows{{"", "Device", "State", "Speed", "Lent"}};
        std::string problems;
        for (int i = 0; i < answer.devices_size(); ++i) {
            const auto& device = answer.devices(i);
            const bool passed = device.check() == pb::DEVICE_CHECK_PASSED;
            rows.push_back({std::to_string(i + 1), device.choice().device_name(),
                            passed                                          ? CheckedWords(device)
                            : device.check() == pb::DEVICE_CHECK_FAILED     ? "Failed its check"
                                                                            : "Not checked",
                            device.tokens_per_second() > 0
                                ? Grouped(static_cast<std::uint64_t>(std::llround(device.tokens_per_second()))) + " tokens/s"
                                : "-",
                            Lent(device)});
            if (!device.problem().empty()) problems += "  " + device.choice().device_name() + ": " + device.problem() + "\n";
            if (device.choice().not_closed_in()) {
                problems += "  " + core::JobsAreOpenOn(device.choice().device_name()) + "\n";
            } else if (!device.open_path().empty()) {
                problems += "  " + device.choice().device_name() + ": " + device.open_path() + " does not work closed in: " +
                            device.open_because() + "\n";
            }
        }
        if (answer.devices().empty()) out_ << "The node found no device.\n";
        else PrintTable(out_, rows);
        if (!problems.empty()) out_ << "\n" << problems;
        if (answer.checking()) out_ << "\nThe devices are being checked now. " << answer.check_step() << "\n";
        else if (!answer.check_problem().empty()) out_ << "\n" << answer.check_problem() << "\n";
    }

    void Lend() {
        if (options_.words.empty()) throw WrongUse{"Which device? See: cyxwiz-node devices"};
        std::string name;
        bool off = false;
        for (const auto& word : options_.words) {
            if (&word == &options_.words.back() && options_.words.size() > 1 && (word == "off" || word == "on")) {
                off = word == "off";
            } else {
                name += (name.empty() ? "" : " ") + word;
            }
        }
        if (off && (options_.memory || options_.threads || options_.not_closed_in)) {
            throw WrongUse{"off goes without --memory, --threads and --not-closed-in."};
        }

        auto answer = Call(&Stub::GetDevices, pb::GetDevicesRequest());
        std::string problem;
        const auto at = FindDevice(answer.devices(), name, problem);
        if (!at) throw WrongUse{problem};
        auto& device = *answer.mutable_devices(*at);
        auto& choice = *device.mutable_choice();
        const bool gpu = choice.device_type() == pb::DEVICE_TYPE_GPU;
        if (options_.memory && !gpu) throw WrongUse{"--memory is for a graphics card; the processor takes --threads."};
        if (options_.threads && gpu) throw WrongUse{"--threads is for the processor; a graphics card takes --memory."};
        if (options_.memory && choice.vram_total_mb() > 0 &&
            static_cast<std::uint64_t>(*options_.memory) > choice.vram_total_mb()) {
            throw WrongUse{choice.device_name() + " has " + Grouped(choice.vram_total_mb()) + " MB."};
        }
        if (options_.threads && *options_.threads > choice.cores_total()) {
            throw WrongUse{"The processor has " + std::to_string(choice.cores_total()) + " threads."};
        }
        if (options_.threads && answer.uses_all_threads() && *options_.threads < choice.cores_total()) {
            throw WrongUse{"This system cannot limit a program's threads, so the processor is lent with all " +
                           std::to_string(choice.cores_total()) + " threads or not at all."};
        }
        if (!off) LendClosedIn(device);
        choice.set_is_enabled(!off);
        if (options_.memory) choice.set_vram_allocated_mb(static_cast<std::uint64_t>(*options_.memory));
        if (options_.threads) choice.set_cores_allocated(*options_.threads);

        const bool any = std::any_of(answer.devices().begin(), answer.devices().end(),
                                     [](const auto& one) { return one.choice().is_enabled(); });
        if (!any) {
            // The last one: the node takes no part any more
            LoseNobody(core::CostOfLeaving(), "Lend nothing anyway with: cyxwiz-node lend DEVICE off --now");
            pb::DisconnectFromCentralRequest leave;
            for (const auto& one : answer.devices()) *leave.add_allocations() = one.choice();
            const auto left = Call(&Stub::DisconnectFromCentral, leave, 30);  // the server hears it first
            if (!left.success()) throw Refused{left.error_message()};
            if (options_.json) return Json(left);
            out_ << "This machine lends nothing any more.\n";
            return;
        }
        pb::SetAllocationsRequest request;
        for (const auto& one : answer.devices()) *request.add_allocations() = one.choice();
        const auto taken = Call(&Stub::SetAllocations, request, 30);  // the server gets 10 s to answer
        if (!taken.success()) throw Refused{taken.error_message()};
        if (options_.json) return Json(taken);
        // Asked again: a job can get less than was chosen
        const auto now = Call(&Stub::GetDevices, pb::GetDevicesRequest());
        out_ << (off ? "Not lent any more: " + choice.device_name() + "\n" : "") << "Lending " << LentDevices(now) << "\n";
        if (options_.memory && *at < now.devices_size() &&
            now.devices(*at).memory_for_jobs_mb() < choice.vram_allocated_mb()) {
            out_ << "Jobs use it through " << now.devices(*at).path() << ", which has no more.\n";
        }
        for (const auto& one : now.devices()) {
            if (one.choice().not_closed_in()) out_ << core::JobsAreOpenOn(one.choice().device_name()) << "\n";
        }
        if (!taken.connected_to_central()) out_ << "The node is not online yet; it goes online by itself.\n";
    }

    void Jobs() {
        NoWords();
        pb::ListJobsRequest request;
        request.set_include_completed(true);
        request.set_limit(options_.last.value_or(10));
        const auto answer = Call(&Stub::ListJobs, request);
        if (options_.json) return Json(answer);
        if (answer.jobs().empty()) {
            out_ << "No job yet.\n";
            return;
        }
        std::vector<std::vector<std::string>> rows;
        const auto now = Now();
        for (const auto& message : answer.jobs()) {
            const auto job = ipc::ReadJobInfo(message);
            const auto end = job.ended_at > 0 ? job.ended_at : now;
            rows.push_back({When(job.received_at, now), JobName(job), job.started_at > 0 ? Took(end - job.started_at) : "-",
                            Outcome(job)});
        }
        PrintTable(out_, rows);
    }

    void Models() {
        const auto& words = options_.words;
        if (!words.empty()) {
            if (words.front() != "stop") throw WrongUse{"models takes stop NAME, or nothing."};
            std::string name;
            for (size_t i = 1; i < words.size(); ++i) name += (i > 1 ? " " : "") + words[i];
            if (name.empty()) throw WrongUse{"Which model? See: cyxwiz-node models"};
            return StopModel(name);
        }
        const auto answer = Call(&Stub::ListModels, pb::ListModelsRequest());
        if (options_.json) return Json(answer);
        if (!answer.serving()) {
            out_ << "This node serves no models: "
                 << (answer.problem().empty() ? "that is switched off in its settings." : answer.problem()) << "\n";
            return;
        }
        if (answer.models().empty()) {
            out_ << "No model is served here. In the CyxWiz Engine on this computer: Deploy > Deploy to Server Node\n";
            return;
        }
        std::vector<std::vector<std::string>> rows{{"Model", "State", "Runs on", "Memory", "Requests", "Time"}};
        const auto now = Now();
        for (const auto& model : answer.models()) {
            if (model.state() == pb::MODEL_STATE_FAILED) {
                rows.push_back({model.name(), "not loaded", model.problem()});
            } else {
                rows.push_back({model.name(), core::StateWords(model, now), model.runs_on(), core::MemoryWords(model),
                                Grouped(model.requests()), core::TimeWords(model)});
            }
        }
        PrintTable(out_, rows);
        out_ << "  Address for programs on this computer: " << answer.address() << "\n";
    }

    void StopModel(const std::string& name) {
        pb::StopModelRequest request;
        request.set_model(name);
        const auto answer = Call(&Stub::StopModel, request, 60);  // the request it answers now comes first
        if (!answer.success()) throw Refused{answer.error_message()};
        if (options_.json) return Json(answer);
        out_ << "Stopped" << (answer.memory_bytes() > 0 ? ", with " + core::MegabyteWords(answer.memory_bytes()) + " free again." : ".")
             << "\n";
    }

    void Logs() {
        NoWords();
        const std::vector<std::string> levels = {"", "debug", "info", "warning", "error"};
        if (std::find(levels.begin(), levels.end(), options_.level) == levels.end()) {
            throw WrongUse{"--level is debug, info, warning or error."};
        }
        pb::GetLogsRequest request;
        request.set_limit(options_.last.value_or(20));
        request.set_level_filter(options_.level);
        const auto answer = Call(&Stub::GetLogs, request);
        for (const auto& entry : answer.entries()) Print(entry);
        if (!options_.follow) return;

        pb::StreamLogsRequest from_now;
        from_now.set_level_filter(options_.level);
        Follow(&Stub::StreamLogs, from_now, [&](const pb::LogEntry& entry) { Print(entry); });
        if (!terminal_.interrupted()) throw NoNode{};  // the log ends with its node only
    }

    void SetOffline(bool offline) {
        NoWords();
        pb::SetOfflineRequest request;
        request.set_offline(offline);
        const auto answer = Call(&Stub::SetOffline, request);
        if (!answer.success()) throw Refused{answer.error_message()};
        if (options_.json) return Json(answer);
        const auto status = Call(&Stub::GetStatus, pb::GetStatusRequest());
        out_ << status.node().title() << "\n  " << status.node().text() << "\n";
    }

    void Set() {
        const auto& words = options_.words;
        if (words.size() != 2 || words[0] != "offer-while-in-use" || (words[1] != "yes" && words[1] != "no")) {
            throw WrongUse{"set takes offer-while-in-use yes, or offer-while-in-use no."};
        }
        const bool offered = words[1] == "yes";
        // What has no "unset" goes back as it is
        const auto now = Call(&Stub::GetConfig, pb::GetConfigRequest());
        if (!now.has_offered_while_in_use()) {
            throw Refused{"The node that runs is an older version, which does not know this setting. Stop it and start it again."};
        }
        pb::SetConfigRequest request;
        request.set_node_name(now.node_name());
        request.set_central_server_address(now.central_server_address());
        request.set_max_concurrent_jobs(now.max_concurrent_jobs());
        request.set_log_level(now.log_level());
        request.set_offered_while_in_use(offered);
        const auto answer = Call(&Stub::SetConfig, request);
        if (!answer.success()) throw Refused{answer.error_message()};
        if (options_.json) return Json(answer);
        out_ << "Saved. "
             << (!answer.problem().empty() ? answer.problem()
                 : offered                 ? "This machine is offered to others while you use its graphics card too."
                                           : "This machine is offered to others only while you do not use its graphics card.")
             << "\n";
    }

    void CheckDevices() {
        NoWords();
        pb::CheckDevicesRequest request;
        request.set_stop(options_.stop);
        const auto answer = Call(&Stub::CheckDevices, request);
        if (!answer.success()) throw Refused{answer.error_message()};
        if (options_.stop) {
            if (options_.json) return Json(answer);
            out_ << "The check stops. What it has not finished keeps its earlier result.\n";
            return;
        }
        if (!options_.json) out_ << "Each device trains small tests, and the results are compared with known answers.\n"
                                    "This takes some minutes. It goes on when you press Ctrl+C here.\n";
        std::string said;
        while (!terminal_.interrupted()) {
            const auto devices = Call(&Stub::GetDevices, pb::GetDevicesRequest());
            if (!devices.checking()) {
                if (!devices.check_problem().empty()) throw Refused{devices.check_problem()};
                out_ << (options_.json ? "" : "\n");
                return Devices();
            }
            // One line for each device and one for its speed, not for each of its tests
            const std::string& step = devices.check_step();
            if (const auto colon = step.rfind(": "); !options_.json && colon != std::string::npos) {
                const std::string now = step.substr(0, colon) + (step.ends_with("speed") ? ", speed" : "");
                if (now != said) out_ << "  " << now << "\n" << std::flush;
                said = now;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        throw Refused{"The check goes on in the node. Its result: cyxwiz-node devices"};
    }

    void SignIn() {
        NoWords();
        if (options_.password) return SignInWithPassword();
        pb::SignInWithCodeEnd end;
        end.set_error_message("Not signed in.");  // when nobody waits for the end
        Follow(&Stub::SignInWithCode, pb::SignInWithCodeRequest(), [&](const pb::SignInWithCodeUpdate& update) {
            if (update.has_end()) end = update.end();
            if (options_.json) {
                if (update.has_end()) Json(update.end(), true);
                else Json(update.code(), true);
            } else if (update.has_code()) {
                const auto& code = update.code();
                out_ << "Open  " << code.address() << "\nCode  " << code.code() << "\n\nWaiting for you to allow this machine ("
                     << core::CodeTime(code.seconds()) << ")...\n";
            }
            out_ << std::flush;
        });
        if (end.no_codes()) {
            const std::string instead = end.error_message() + " Use your email and password: cyxwiz-node sign-in --password";
            if (options_.json) throw Refused{instead};
            out_ << end.error_message() << " It takes your email and password.\n";
            return SignInWithPassword(instead);
        }
        if (!end.success()) throw Refused{end.error_message()};
        if (!options_.json) SignedIn(end.account());
    }

    // `refusal`: when nobody is there to type
    void SignInWithPassword(const std::string& refusal = {}) {
        // The way to the node is not encrypted
        if (!OnThisMachine(options_.node)) {
            throw WrongUse{"Sign in on the node's own machine, or through an ssh tunnel to it: the password would cross the "
                           "network unprotected."};
        }
        const auto server = Call(&Stub::GetStatus, pb::GetStatusRequest()).central_server();
        if (!options_.json) out_ << "Your CyxWiz account at " << core::ServerName(server) << "\n";
        const auto email = terminal_.ask("  Email: ", false);
        const auto password = email && !email->empty() ? terminal_.ask("  Password: ", true) : std::nullopt;
        if (terminal_.interrupted()) throw Refused{"Not signed in."};
        if (!email && !refusal.empty()) throw Refused{refusal};
        if (!password || password->empty()) throw WrongUse{"Sign in needs an email and a password, typed in a terminal."};
        pb::SignInRequest request;
        request.set_email(*email);
        request.set_password(*password);
        const auto answer = Call(&Stub::SignIn, request, 60);
        if (!answer.success()) throw Refused{answer.error_message()};
        if (options_.json) return Json(answer);
        SignedIn(*email);
    }

    void SignOut() {
        NoWords();
        LoseNobody(core::CostOfLeaving(), "Sign out anyway with: cyxwiz-node sign-out --now");
        const auto answer = Call(&Stub::SignOut, pb::SignOutRequest(), 30);
        if (!answer.problem().empty()) throw Refused{answer.problem()};
        if (options_.json) return Json(answer);
        out_ << "Signed out. Nobody can reserve this machine.\n";
    }

    void StopJob() {
        if (options_.words.size() > 1) throw WrongUse{"One job at a time."};
        const auto running = Call(&Stub::ListJobs, pb::ListJobsRequest());
        std::string id = options_.words.empty() ? "" : options_.words.front();
        if (id.empty()) {
            if (running.jobs().empty()) throw Refused{"No job runs here."};
            if (running.jobs_size() > 1) {
                std::string list;
                for (const auto& job : running.jobs()) list += "\n  " + job.id() + "  " + job.model_name();
                throw WrongUse{"Several jobs run here. Which one?" + list};
            }
            id = running.jobs(0).id();
        }
        if (!options_.now) {
            throw Refused{core::ReputationCost("Stopping somebody's job") + "\nStop it anyway with: cyxwiz-node stop-job " + id + " --now"};
        }
        pb::CancelJobRequest request;
        request.set_job_id(id);
        const auto answer = Call(&Stub::CancelJob, request);
        if (!answer.success()) throw Refused{answer.error_message()};
        if (options_.json) return Json(answer);
        out_ << "The job stops; the person who sent it is told.\n";
    }

    void Stop() {
        NoWords();
        LoseNobody(core::ReputationCost(), "Stop it anyway with: cyxwiz-node stop --now");
        const auto answer = Call(&Stub::Shutdown, pb::ShutdownRequest());
        if (!answer.success()) throw Refused{answer.error_message()};
        // It answers until its jobs have their checkpoints and its file is written; a slow disk takes its time
        for (int i = 0; i < 1200; ++i) {
            grpc::ClientContext context;
            context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(2));
            pb::GetStatusResponse ignored;
            if (stub_->GetStatus(&context, pb::GetStatusRequest(), &ignored).error_code() == grpc::StatusCode::UNAVAILABLE) {
                if (options_.json) return Json(answer);
                out_ << "The node has stopped.\n";
                return;
            }
            if (terminal_.interrupted()) throw Refused{"The node goes on stopping."};
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
        }
        throw Refused{"The node was told to stop and still answers. See: cyxwiz-node logs"};
    }

    void Service() {
        const auto word = options_.words.empty() ? "" : options_.words.front();
        if (options_.words.size() > 1 || (word != "" && word != "on" && word != "off")) {
            throw WrongUse{"service takes on or off, or nothing."};
        }
        if (!OnThisMachine(options_.node)) throw WrongUse{"service is about the computer it is typed on. Use it on the node's own machine."};
        if (!terminal_.start_with_computer) throw Refused{"This system has no place for a program that starts with it."};
        auto& entry = *terminal_.start_with_computer;
        const auto running = Asked();
        std::string more;
        bool started = false;
        try {
            if (word == "on") {
                const auto before = entry.Now().start;
                // One that is right stays, whatever folder this is typed in
                const bool keep = !running && !before.program.empty() && core::WhatIsMissing(before).empty();
                const auto start = keep ? before : running ? HowItRuns(*running, more) : HowItWouldRun();
                const auto log = running ? std::filesystem::path() : core::LogOf(start);
                entry.On(start);
                if (!running) {
                    if (!options_.json) out_ << "The node starts...\n" << std::flush;
                    entry.StartNow();
                    WaitUntilItAnswers(log);
                    started = true;
                }
            } else if (word == "off") {
                more = entry.Off();
            }
        } catch (const std::runtime_error& e) {
            throw Refused{e.what()};
        }

        const auto now = entry.Now();
        if (const auto node = word == "on" ? Asked() : std::nullopt;
            node && more.empty() && (node->node().state() == pb::NODE_STATE_SIGNED_OUT || node->node().state() == pb::NODE_STATE_NOT_SET_UP)) {
            more = node->node().title() + ". " + NextStep(node->node());
        }
        const auto settings = core::SettingsFile(now.start);
        std::string options;
        for (const auto& argument : now.start.arguments) {
            if (argument.rfind("--config=", 0) != 0) options += (options.empty() ? "" : " ") + argument;
        }
        if (options_.json) {
            nlohmann::ordered_json answer{{"starts", StartsJson(now.when)},
                                          {"problem", now.problem},
                                          {"note", now.note},
                                          {"program", cyxwiz::PathText(now.start.program)},
                                          {"folder", cyxwiz::PathText(now.start.folder)},
                                          {"arguments", now.start.arguments},
                                          {"environment", nlohmann::ordered_json::object()},
                                          {"runs", running || started}};
            for (const auto& [name, value] : now.start.environment) answer["environment"][name] = value;
            out_ << answer.dump(1) << "\n";
            return;
        }
        if (now.when != Start::ByHand) {
            out_ << "The node starts " << StartsWhen(now.when) << " and goes online by itself.\n";
        } else if (!now.problem.empty()) {
            out_ << "The node does not start with this computer. " << now.problem << "\n  Put it right with: cyxwiz-node service on\n";
        } else {
            out_ << "The node does not start with this computer" << (word == "off" ? " any more.\n" : ".\n");
            if (word.empty()) out_ << "  Switch it on with: cyxwiz-node service on\n";
        }
        if (!now.note.empty()) out_ << "  " << now.note << "\n";
        if (!more.empty()) out_ << "  " << more << "\n";
        if (word == "off" && running) out_ << "  It runs on until you stop it: cyxwiz-node stop\n";
        if (now.start.program.empty()) return;
        std::vector<std::vector<std::string>> facts{{"Program", cyxwiz::PathText(now.start.program)},
                                                    {"Folder", cyxwiz::PathText(now.start.folder)}};
        if (!settings.empty()) facts.push_back({"Settings", cyxwiz::PathText(settings)});
        if (!options.empty()) facts.push_back({"Options", options});
        for (const auto& [name, value] : now.start.environment) facts.push_back({name, value});
        out_ << "\n";
        PrintTable(out_, facts);
    }

private:
    using Stub = pb::DaemonService::Stub;

    // A device on which jobs cannot be closed in needs the owner's word, and only such a one takes it
    void LendClosedIn(pb::NodeDevice& device) {
        auto& choice = *device.mutable_choice();
        const auto& name = choice.device_name();
        if (!options_.not_closed_in && device.closed_in_path().empty() && !device.open_path().empty()) {
            throw Refused{name + " passed its check, but does not work closed in: " + device.open_because() + "\n" +
                          (choice.not_closed_in()
                               ? "It stays lent as it is. " + core::JobsAreOpenOn(name) +
                                     "\nTo lend it no more: cyxwiz-node lend DEVICE off"
                               : core::AskBeforeOpenJobs(name) + "\nIf so: cyxwiz-node lend DEVICE --not-closed-in")};
        }
        if (options_.not_closed_in && device.open_path().empty() && device.check() == pb::DEVICE_CHECK_PASSED) {
            throw Refused{device.closed_in_tried()
                              ? "Jobs on " + name + " are closed in, through " + device.closed_in_path() +
                                    ". No other path of it would be better."
                          : device.closed_in_path().empty()
                              ? "This node closes no jobs in, so " + name + " needs no --not-closed-in: on every device they have "
                                "all the rights of its account."
                              : "Nothing is known against closing jobs in on " + name + ", so it needs no --not-closed-in."};
        }
        choice.set_not_closed_in(options_.not_closed_in);
    }

    // What takes the machine from whoever uses it needs --now
    void LoseNobody(const std::string& cost, const char* how) {
        if (options_.now) return;
        const auto node = Call(&Stub::GetStatus, pb::GetStatusRequest()).node();
        if (node.state() != pb::NODE_STATE_TRAINING) return;
        throw Refused{node.text() + "\n" + cost + "\n" +
                      (node.offline() ? "" : "To let nobody new in, and them go on to the end: cyxwiz-node offline\n") + how};
    }

    // The node that runs here; nothing when none does
    std::optional<pb::GetStatusResponse> Asked() {
        try {
            return Call(&Stub::GetStatus, pb::GetStatusRequest());
        } catch (const NoNode&) {
            return std::nullopt;
        }
    }

    // `left_out`: said when an option does not belong in every start
    static core::NodeStart HowItRuns(const pb::GetStatusResponse& status, std::string& left_out) {
        const auto& started = status.started();
        if (started.program().empty()) throw Refused{"The node that runs here is older than this command. Restart it after the update."};
        core::NodeStart start{cyxwiz::PathFromText(started.program()), cyxwiz::PathFromText(started.folder()), {}, {}};
        for (const auto& argument : started.arguments()) {
            if (argument.rfind("--group-", 0) != 0) start.arguments.push_back(argument);
            else left_out = "Without its training group: a group ends, and its ticket with it.";
        }
        for (const auto& [name, value] : started.environment()) start.environment.emplace_back(name, value);
        std::sort(start.environment.begin(), start.environment.end());  // a map has no order, and the entry says the same twice
        return start;
    }

    core::NodeStart HowItWouldRun() const {
        const auto start = core::HowItWouldRun(terminal_.programs);
        if (core::SettingsFile(start).empty()) {
            throw Refused{"The node has no settings file yet. Start it once by hand, or type this in the folder of its "
                          "server_config.yaml."};
        }
        return start;
    }

    void WaitUntilItAnswers(const std::filesystem::path& log) {
        // A slow disk and a first look for the devices take their time
        for (int i = 0; i < 240; ++i) {
            if (Asked()) return;
            if (terminal_.interrupted()) throw Refused{"The node goes on starting. How it is: cyxwiz-node status"};
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
        throw Refused{"The node was started and does not answer at " + options_.node + ". Its log says why: " + cyxwiz::PathText(log)};
    }

    void NoWords() const {
        if (!options_.words.empty()) throw WrongUse{options_.command + " does not take \"" + options_.words.front() + "\"."};
    }

    void SignedIn(const std::string& account) {
        const auto status = Call(&Stub::GetStatus, pb::GetStatusRequest());
        out_ << "Signed in as " << account << ".\n" << status.node().title() << "\n  "
             << (status.node().next_step().empty() ? status.node().text() : NextStep(status.node())) << "\n";
    }

    template <typename Request, typename Response>
    Response Call(grpc::Status (Stub::*method)(grpc::ClientContext*, const Request&, Response*), const Request& request,
                  int seconds = 10) {
        grpc::ClientContext context;
        context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(seconds));
        Response response;
        const auto status = (stub_.get()->*method)(&context, request, &response);
        if (!status.ok()) Fail(status);
        return response;
    }

    // Each message until the node ends the stream, or Ctrl+C does
    template <typename Request, typename Message, typename Each>
    void Follow(std::unique_ptr<grpc::ClientReader<Message>> (Stub::*method)(grpc::ClientContext*, const Request&),
                const Request& request, const Each& each) {
        grpc::ClientContext context;
        const auto reader = (stub_.get()->*method)(&context, request);
        std::atomic<bool> over{false};
        std::thread watch([&] {  // the reading waits for a message, and Ctrl+C must not
            while (!over && !terminal_.interrupted()) std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if (!over) context.TryCancel();
        });
        for (Message message; reader->Read(&message);) each(message);
        const auto status = reader->Finish();  // waits too: after a message that cannot be read the node goes on
        over = true;
        watch.join();
        if (status.ok() || terminal_.interrupted()) return;
        if (status.error_code() == grpc::StatusCode::CANCELLED) throw NoNode{};  // it ended
        Fail(status);
    }

    [[noreturn]] static void Fail(const grpc::Status& status) {
        if (status.error_code() == grpc::StatusCode::UNAVAILABLE) throw NoNode{};
        if (status.error_code() == grpc::StatusCode::UNIMPLEMENTED) {
            throw Refused{"The node that runs here is older than this command. Restart it after the update."};
        }
        throw Refused{status.error_code() == grpc::StatusCode::DEADLINE_EXCEEDED ? "The node did not answer in time."
                                                                                 : status.error_message()};
    }

    void Json(const google::protobuf::Message& message, bool one_line = false) { out_ << JsonText(message, one_line) << "\n"; }

    std::string JsonText(const google::protobuf::Message& message, bool one_line = false) const {
        google::protobuf::util::JsonPrintOptions print;
        print.add_whitespace = !one_line;
        print.always_print_fields_with_no_presence = true;
        std::string text;
        if (!google::protobuf::util::MessageToJsonString(message, &text, print).ok()) {
            throw Refused{"The node's answer could not be written as JSON."};
        }
        while (!text.empty() && text.back() == '\n') text.pop_back();
        return text;
    }

    void Print(const pb::LogEntry& entry) {
        if (options_.json) {
            Json(entry, true);
        } else {
            out_ << When(entry.timestamp(), Now()) << "  " << Padded(Capital(entry.level()), 8) << "  " << entry.message() << "\n";
        }
        out_ << std::flush;
    }

    const Options& options_;
    const Terminal& terminal_;
    std::ostream& out_;
    std::unique_ptr<Stub> stub_;
};

}  // namespace

std::optional<int> FindDevice(const google::protobuf::RepeatedPtrField<pb::NodeDevice>& devices, const std::string& name,
                              std::string& problem) {
    const std::string wanted = Lower(name);
    int number = 0;
    const auto [end, error] = std::from_chars(wanted.data(), wanted.data() + wanted.size(), number);
    const bool is_number = error == std::errc() && end == wanted.data() + wanted.size();
    if (is_number && number >= 1 && number <= devices.size()) return number - 1;
    std::vector<int> fits;
    for (int i = 0; i < devices.size(); ++i) {
        const auto& choice = devices[i].choice();
        const bool gpu = choice.device_type() == pb::DEVICE_TYPE_GPU;
        if (wanted == "gpu" ? gpu : wanted == "cpu" ? !gpu : Lower(choice.device_name()).find(wanted) != std::string::npos) {
            fits.push_back(i);
        }
    }
    if (fits.size() == 1) return fits.front();
    problem = fits.empty() && is_number ? "There is no device " + wanted + ". See: cyxwiz-node devices"
              : fits.empty() ? "No device of this machine is called \"" + name + "\". See: cyxwiz-node devices"
                             : "Several devices fit \"" + name + "\". Take the number from: cyxwiz-node devices";
    return std::nullopt;
}

int Run(const std::vector<std::string>& arguments, const Terminal& terminal) {
    Options options;
    try {
        options = Parse(arguments);
        if (options.help || options.command == "help") {
            terminal.out << kUsage;
            return kDone;
        }
        if (options.command.empty()) {
            terminal.err << kUsage;
            return kWrongUse;
        }
        Commands commands(options, terminal);
        const auto& command = options.command;
        if (command == "status") commands.Status();
        else if (command == "devices") commands.Devices();
        else if (command == "lend") commands.Lend();
        else if (command == "jobs") commands.Jobs();
        else if (command == "logs") commands.Logs();
        else if (command == "offline") commands.SetOffline(true);
        else if (command == "online") commands.SetOffline(false);
        else if (command == "check-devices") commands.CheckDevices();
        else if (command == "set") commands.Set();
        else if (command == "sign-in") commands.SignIn();
        else if (command == "sign-out") commands.SignOut();
        else if (command == "stop-job") commands.StopJob();
        else if (command == "service") commands.Service();
        else if (command == "models") commands.Models();
        else commands.Stop();
        return kDone;
    } catch (const WrongUse& mistake) {
        terminal.err << mistake.words << "\n";
        return kWrongUse;
    } catch (const Refused& refusal) {
        terminal.err << refusal.words << "\n";
        return kRefused;
    } catch (const NoNode&) {
        if (OnThisMachine(options.node)) {
            terminal.err << "No node runs on this machine. Start it with: cyxwiz-server-daemon\n"
                            "Or now and with the computer: cyxwiz-node service on\n";
        } else {
            terminal.err << "No node answers at " << options.node << ". A node answers other computers only when "
                            "network.ipc_address in its settings lets it.\n";
        }
        return kNoNode;
    }
}

}  // namespace cyxwiz::servernode::cli
