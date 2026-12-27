#include "cli/node_commands.h"

#include "core/node_status.h"
#include "ipc/job_messages.h"

#include <google/protobuf/util/json_util.h>
#include <grpcpp/grpcpp.h>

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
#include <thread>

namespace cyxwiz::servernode::cli {

namespace pb = cyxwiz::daemon;

namespace {

constexpr const char* kUsage = R"(Usage: cyxwiz-node COMMAND [options]

How it is doing
  status                      The node's state, what it lends and its last job
  devices                     This machine's devices: checked, how fast, lent
  jobs [--last N]             The jobs it has and had, and why one ended
  logs [--last N] [--level warning] [--follow]

Whose it is
  sign-in                     Shows a code. Enter it on the website, on any device, and
                              allow this machine. Also for another machine with --node:
                              nothing secret crosses the network
  sign-in --password          Asks for your email and password instead; only on the
                              node's own machine
  sign-out                    Takes this machine out of your CyxWiz account

What it lends
  lend DEVICE [--memory MB | --threads N]
  lend DEVICE off             DEVICE: cpu, gpu, its number in the list, or part of its name
  pause, resume               Nobody new gets in while it is paused
  check-devices [--stop]      Checks which devices train correctly, and how fast

What it does
  stop-job [ID]               Stops the job that runs
  stop [--now]                Stops the node; with a job only if you add --now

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
    std::vector<std::string> given;  // the options as they were typed
};

struct Command {
    const char* name;
    std::vector<std::string> options;  // of its own, beside --json and --node
};
const std::vector<Command> kCommands = {
    {"status", {}},  {"devices", {}},   {"lend", {"--memory", "--threads"}},
    {"jobs", {"--last"}}, {"logs", {"--last", "--level", "--follow"}},
    {"pause", {}},   {"resume", {}},    {"check-devices", {"--stop"}},
    {"sign-in", {"--password"}}, {"sign-out", {}}, {"stop-job", {}},
    {"stop", {"--now"}}};

// A mistake of the person who typed: said once, with exit code 2
struct WrongUse {
    std::string words;
};
// The node said no, or did not carry it out
struct Refused {
    std::string words;
};
struct NoNode {};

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

// Columns as wide as their longest entry
void PrintTable(std::ostream& out, const std::vector<std::vector<std::string>>& rows) {
    std::vector<size_t> widths;
    for (const auto& row : rows) {
        widths.resize(std::max(widths.size(), row.size()));
        for (size_t c = 0; c < row.size(); ++c) widths[c] = std::max(widths[c], Padded(row[c], 0).size());
    }
    for (const auto& row : rows) {
        std::string line = " ";
        for (size_t c = 0; c < row.size(); ++c) line += " " + (c + 1 < row.size() ? Padded(row[c], widths[c]) + "  " : row[c]);
        line.erase(line.find_last_not_of(' ') + 1);
        out << line << "\n";
    }
}

std::string Lent(const pb::NodeDevice& device) {
    const auto& choice = device.choice();
    if (!choice.is_enabled()) return "no";
    if (choice.device_type() == pb::DEVICE_TYPE_GPU) return Grouped(choice.vram_allocated_mb()) + " MB";
    if (choice.cores_allocated() > 0 && choice.cores_total() > 0) {
        return std::to_string(choice.cores_allocated()) + " of " + std::to_string(choice.cores_total()) + " threads";
    }
    return "yes";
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

// With the command that does it, where the node's words are about its window
std::string NextStep(const pb::NodeStatus& node) {
    const char* command = node.state() == pb::NODE_STATE_SIGNED_OUT   ? "cyxwiz-node sign-in"
                          : node.state() == pb::NODE_STATE_NOT_SET_UP ? "cyxwiz-node lend DEVICE"
                          : node.state() == pb::NODE_STATE_PAUSED     ? "cyxwiz-node resume"
                                                                      : nullptr;
    std::string words = node.next_step();
    if (!command) return words;
    if (words.ends_with('.')) words.pop_back();
    return words + ": " + command;
}

std::string Sentence(std::string words) {
    if (!words.empty()) words[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(words[0])));
    return words;
}

// "Finished", "Training, epoch 7 of 20", "Stopped: The reservation ended."
std::string Outcome(const core::NodeJob& job) {
    std::string words = Sentence(core::JobPhaseName(job.phase));
    if (core::Runs(job.phase) && job.epochs > 0) {
        words += ", epoch " + std::to_string(job.last.epoch) + " of " + std::to_string(job.epochs);
    }
    if (job.phase != core::JobPhase::Finished && core::HasEnded(job.phase) && !job.reason.empty()) words += ": " + job.reason;
    return words;
}

std::string JobName(const core::NodeJob& job) { return job.name.empty() ? job.id : job.name; }

std::int64_t Now() { return static_cast<std::int64_t>(std::time(nullptr)); }

std::tm LocalTime(std::int64_t at) {
    const auto time = static_cast<std::time_t>(at);
    std::tm local{};
#ifdef _WIN32
    localtime_s(&local, &time);
#else
    localtime_r(&time, &local);
#endif
    return local;
}

class Commands {
public:
    Commands(const Options& options, const Terminal& terminal)
        : options_(options),
          terminal_(terminal),
          out_(terminal.out),
          stub_(pb::DaemonService::NewStub(grpc::CreateChannel(options.node, grpc::InsecureChannelCredentials()))) {}

    void Status() {
        NoWords();
        const auto status = Call(&Stub::GetStatus, pb::GetStatusRequest());
        if (options_.json) return Json(status);
        const auto& node = status.node();
        const auto now = Now();
        out_ << node.title();
        if (node.since() > 0) out_ << " since " << core::ClockTime(node.since(), now);
        out_ << "\n  " << node.text() << "\n";
        if (!node.next_step().empty()) out_ << "  " << NextStep(node) << "\n";
        out_ << "\n";

        std::vector<std::vector<std::string>> facts;
        if (!status.central_server().empty()) {
            const auto link = status.central_server_status();
            facts.push_back({"Server", core::ServerName(status.central_server()) +
                                           (link == pb::CONNECTION_STATUS_CONNECTED    ? ", answers"
                                            : link == pb::CONNECTION_STATUS_CONNECTING ? ", does not answer"
                                            : link == pb::CONNECTION_STATUS_REFUSED    ? ", refuses this node"
                                                                                       : "")});
        }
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
                            passed                                          ? "Checked (" + device.path() + ")"
                            : device.check() == pb::DEVICE_CHECK_FAILED     ? "Failed its check"
                                                                            : "Not checked",
                            device.tokens_per_second() > 0
                                ? Grouped(static_cast<std::uint64_t>(std::llround(device.tokens_per_second()))) + " tokens/s"
                                : "-",
                            Lent(device)});
            if (!device.problem().empty()) problems += "  " + device.choice().device_name() + ": " + device.problem() + "\n";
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
        if (off && (options_.memory || options_.threads)) throw WrongUse{"off goes without --memory and --threads."};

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
        choice.set_is_enabled(!off);
        if (options_.memory) choice.set_vram_allocated_mb(static_cast<std::uint64_t>(*options_.memory));
        if (options_.threads) choice.set_cores_allocated(*options_.threads);

        const bool any = std::any_of(answer.devices().begin(), answer.devices().end(),
                                     [](const auto& one) { return one.choice().is_enabled(); });
        if (!any) {
            // The last one: the node takes no part any more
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
        out_ << (off ? "Not lent any more: " + choice.device_name() + "\n" : "") << "Lending " << LentDevices(answer) << "\n";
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
    }

    void Pause(bool paused) {
        NoWords();
        pb::PauseRequest request;
        request.set_paused(paused);
        const auto answer = Call(&Stub::Pause, request);
        if (!answer.success()) throw Refused{answer.error_message()};
        if (options_.json) return Json(answer);
        const auto status = Call(&Stub::GetStatus, pb::GetStatusRequest());
        out_ << status.node().title() << "\n  " << status.node().text() << "\n";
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
                const int minutes = std::max(1, (code.seconds() + 30) / 60);
                out_ << "Open  " << code.address() << "\nCode  " << code.code() << "\n\nWaiting for you to allow this machine ("
                     << minutes << (minutes == 1 ? " minute" : " minutes") << ")...\n";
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
        const std::string host = options_.node.substr(0, options_.node.rfind(':'));
        if (host != "localhost" && host != "127.0.0.1" && host != "[::1]") {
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
        pb::CancelJobRequest request;
        request.set_job_id(id);
        const auto answer = Call(&Stub::CancelJob, request);
        if (!answer.success()) throw Refused{answer.error_message()};
        if (options_.json) return Json(answer);
        out_ << "The job stops; the person who sent it is told.\n";
    }

    void Stop() {
        NoWords();
        const auto status = Call(&Stub::GetStatus, pb::GetStatusRequest());
        if (status.node().state() == pb::NODE_STATE_TRAINING && !options_.now) {
            throw Refused{status.node().text() + "\nStop it anyway with: cyxwiz-node stop --now"};
        }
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

private:
    using Stub = pb::DaemonService::Stub;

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
        over = true;
        watch.join();
        const auto status = reader->Finish();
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

    void Json(const google::protobuf::Message& message, bool one_line = false) {
        google::protobuf::util::JsonPrintOptions print;
        print.add_whitespace = !options_.follow && !one_line;  // a stream: one entry a line
        print.always_print_fields_with_no_presence = true;
        std::string text;
        if (!google::protobuf::util::MessageToJsonString(message, &text, print).ok()) {
            throw Refused{"The node's answer could not be written as JSON."};
        }
        while (!text.empty() && text.back() == '\n') text.pop_back();
        out_ << text << "\n";
    }

    void Print(const pb::LogEntry& entry) {
        if (options_.json) {
            Json(entry);
        } else {
            out_ << When(entry.timestamp(), Now()) << "  " << Padded(Sentence(entry.level()), 8) << "  " << entry.message() << "\n";
        }
        out_ << std::flush;
    }

    const Options& options_;
    const Terminal& terminal_;
    std::ostream& out_;
    std::unique_ptr<Stub> stub_;
};

}  // namespace

std::string Grouped(std::uint64_t number) {
    std::string text = std::to_string(number);
    for (auto at = static_cast<std::ptrdiff_t>(text.size()) - 3; at > 0; at -= 3) text.insert(static_cast<size_t>(at), ",");
    return text;
}

std::string Took(std::int64_t seconds) {
    if (seconds < 60) return std::to_string(std::max<std::int64_t>(seconds, 0)) + " s";
    const auto minutes = (seconds + 30) / 60;
    if (minutes < 60) return std::to_string(minutes) + " min";
    return std::to_string(minutes / 60) + " h" + (minutes % 60 ? " " + std::to_string(minutes % 60) + " min" : "");
}

std::string When(std::int64_t at, std::int64_t now) {
    if (at <= 0) return "-";
    const auto day = [](std::int64_t time) {
        const auto local = LocalTime(time);
        return std::pair(local.tm_year, local.tm_yday);
    };
    const std::string text = core::ClockTime(at, now);
    if (day(at) == day(now)) return "Today " + text;
    if (day(at) == day(now - LocalTime(now).tm_hour * 3600 - 7200)) return "Yesterday " + core::ClockTime(at, at);
    return text;
}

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
    try {
        const auto options = Parse(arguments);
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
        else if (command == "pause") commands.Pause(true);
        else if (command == "resume") commands.Pause(false);
        else if (command == "check-devices") commands.CheckDevices();
        else if (command == "sign-in") commands.SignIn();
        else if (command == "sign-out") commands.SignOut();
        else if (command == "stop-job") commands.StopJob();
        else commands.Stop();
        return kDone;
    } catch (const WrongUse& mistake) {
        terminal.err << mistake.words << "\n";
        return kWrongUse;
    } catch (const Refused& refusal) {
        terminal.err << refusal.words << "\n";
        return kRefused;
    } catch (const NoNode&) {
        terminal.err << "No node runs on this machine. Start it with: cyxwiz-server-daemon\n";
        return kNoNode;
    }
}

}  // namespace cyxwiz::servernode::cli
