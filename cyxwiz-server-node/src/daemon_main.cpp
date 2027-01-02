// daemon_main.cpp - Entry point for cyxwiz-server-daemon
// Headless service that runs training, deployment, and provides IPC for GUI

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#endif

#include <cyxwiz/cyxwiz.h>
#include "core/end_requests.h"
#include "core/folder_use.h"
#include "core/grpc_listen.h"
#include "core/path_text.h"
#include "core/secret_file.h"
#include "core/start_with_computer.h"
#include "core/stay_awake.h"
#include "common/server_address.h"
#include <spdlog/spdlog.h>
#include <iostream>
#include <memory>
#include <thread>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <tuple>
#include <grpcpp/grpcpp.h>
#include <nlohmann/json.hpp>

#ifdef _WIN32
#include "core/child_process.h"
#include "core/node_icon.h"
#include "core/node_questions.h"
#include "core/one_window.h"
#else
#include <fcntl.h>
#include <unistd.h>    // For execv
#endif
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#include "deployment_manager.h"
#include "model_services.h"
#include "core/node_memory.h"
#include "machine_account.h"
#include "node_client.h"
#include "job_executor.h"
#include "core/compute_path_evidence.h"
#include "core/compute_runtime_paths.h"
#include "core/route_qualification_snapshot.h"
#include "core/machine_compute_preference.h"
#include "core/materialization_memory_guard.h"
#include "core/training_benchmark.h"
#include "group_worker.h"
#include "core/processor.h"
#include "device_check.h"
#include "device_verification.h"
#include "node_doctor.h"
#include "job_execution_service.h"
#include "core/backend_manager.h"
#include "core/closed_in.h"
#include "core/metrics_collector.h"
#include "core/config_manager.h"
#include "core/lent_devices.h"
#include "core/lent_memory.h"
#include "core/node_jobs.h"
#include "core/node_log.h"
#include "core/node_options.h"
#include "job_limits.h"
#include "node_data_dir.h"
#include "ipc/daemon_service.h"

// Global flag for shutdown
std::atomic<bool> g_shutdown{false};
// With g_shutdown: the daemon starts anew once it has ended
std::atomic<bool> g_start_again{false};

// Asked from outside; in a signal handler
void EndNode() {
    g_start_again = false;  // also while it restarts
    g_shutdown = true;
}

void PrintUsage(const char* program) {
    std::cout << "Usage: " << program << " [options]\n"
              << "\nOptions:\n"
              << "  --ipc-address=ADDR   IPC address for GUI connection (default: localhost:50054)\n"
              << "  --server=ADDR        The CyxWiz server: https://HOST (front door), http://HOST:PORT,\n"
              << "                       or HOST (central :50051, sign-in :3002)\n"
              << "  --central-server=ADDR Central server address only (default: localhost:50051)\n"
              << "  --http-port=PORT     HTTP REST API port (default: 8082)\n"
              << "  --inference-addr=ADDR gRPC InferenceService address (default: 127.0.0.1:50057)\n"
              << "  --config=PATH        Config file (default: the first of ./config/server_config.yaml,\n"
              << "                       ./server_config.yaml, ../config/server_config.yaml, then\n"
              << "                       %APPDATA%/CyxWiz or ~/.config/cyxwiz/server_config.yaml)\n"
              << "  --group-coordinator=ADDR Join the training group this coordinator runs (HOST:PORT or\n"
              << "                       https://HOST:PORT); with --group-ticket-file\n"
              << "  --group-ticket-file=PATH File holding this node's ticket for that group; keep it to its\n"
              << "                       owner (chmod 600)\n"
              << "  --group-memory-cap-mb=N The most memory, in megabytes, a pipeline stage of that\n"
              << "                       group may hold here; a stage that needs more is refused\n"
              << "  --benchmark          Measure training throughput on each verified route, save it, exit\n"
              << "  --verify-devices     Check which devices train correctly, save the result, exit\n"
              << "                       (needed once, and again after a graphics driver update)\n"
              << "  --doctor             Check whether this node can take training jobs, then exit\n"
              << "  --help               Show this help message\n"
              << "\nThe daemon provides:\n"
              << "  - gRPC IPC service for GUI/TUI client connections\n"
              << "  - P2P service for Engine connections\n"
              << "  - Model deployment with OpenAI-compatible API\n"
              << "  - HTTP REST API for inference at http://localhost:8082/v1/predict\n"
              << "  - Job execution for distributed training\n"
              << std::endl;
}

// DaemonConfig - populated from config file + command-line overrides
struct DaemonConfig {
    bool run_benchmark = false;  // one-shot: measure, save, exit
    bool run_doctor = false;     // one-shot: readiness report, exit
    bool verify_devices = false;  // one-shot: verify the devices, save, exit
    std::string benchmark_route;  // child of --benchmark: one route
    std::string benchmark_out;
    std::string ipc_address;
    std::string p2p_address;
    std::string deployment_address;
    std::string inference_address;
    std::string central_server;
    std::string auth_api_url;  // where the sign-in is renewed
    cyxwiz::servernode::core::NodeOptions over_settings;  // those that decide over the file
    std::string config_path;
    std::string http_address;
    int http_port = 0;
    std::string group_coordinator;            // join this coordinator's training group
    std::string group_ticket_file;
    bool group_ticket_on_command_line = false;  // --group-ticket=: refused
    std::string group_memory_cap_mb;
    std::vector<std::string> options;  // those of a running node as they were given, without --config

    // From the settings with the options over them (WithOptions)
    void LoadFromNodeConfig(const cyxwiz::servernode::core::NodeConfig& cfg) {
        ipc_address = cfg.ipc_address;
        p2p_address = cfg.p2p_address;
        deployment_address = cfg.deployment_address;
        inference_address = cfg.inference_address;
        central_server = cfg.central_server;
        auth_api_url = cfg.auth_api_url;
        http_address = cfg.http_api_address;
        http_port = cfg.http_api_port;
    }
};

// This executable, to run a route's benchmark in a child process, and to start
// again. Asked at the start: an update can put another file in its place later.
std::filesystem::path CurrentExecutablePath(const char* argv0) {
#ifdef _WIN32
    wchar_t path[MAX_PATH] = {};
    const DWORD length = GetModuleFileNameW(nullptr, path, MAX_PATH);
    if (length > 0 && length < MAX_PATH) return std::filesystem::path(path);
#elif defined(__linux__)
    std::error_code ec;
    const auto path = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec) return path;
#elif defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string path(size, '\0');
    if (size > 0 && _NSGetExecutablePath(path.data(), &size) == 0) return std::filesystem::path(path.c_str());
#endif
    return std::filesystem::absolute(argv0);
}

// Starts this program anew with the same options, folder and output; called
// when all it did has ended and its ports are free.
int StartAgain(const std::filesystem::path& program, char** argv) {
#ifdef _WIN32
    (void)argv;
    STARTUPINFOEXW startup = {};
    startup.StartupInfo.cb = sizeof(startup);
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    startup.StartupInfo.hStdOutput = GetStdHandle(STD_OUTPUT_HANDLE);
    startup.StartupInfo.hStdError = GetStdHandle(STD_ERROR_HANDLE);
    // Only these go on. With the open log file the new process could not
    // rename it when it is full.
    std::vector<HANDLE> passed_on;
    for (const HANDLE handle : {startup.StartupInfo.hStdInput, startup.StartupInfo.hStdOutput,
                                startup.StartupInfo.hStdError}) {
        if (!handle || handle == INVALID_HANDLE_VALUE) continue;
        if (std::find(passed_on.begin(), passed_on.end(), handle) != passed_on.end()) continue;
        if (SetHandleInformation(handle, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT)) passed_on.push_back(handle);
    }
    SIZE_T size = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
    std::vector<std::byte> attributes(size);
    startup.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributes.data());
    std::wstring command_line = GetCommandLineW();
    PROCESS_INFORMATION process = {};
    if (!InitializeProcThreadAttributeList(startup.lpAttributeList, 1, 0, &size) ||
        (!passed_on.empty() &&
         !UpdateProcThreadAttribute(startup.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, passed_on.data(),
                                    passed_on.size() * sizeof(HANDLE), nullptr, nullptr)) ||
        !CreateProcessW(program.c_str(), command_line.data(), nullptr, nullptr, !passed_on.empty(),
                        EXTENDED_STARTUPINFO_PRESENT, nullptr, nullptr, &startup.StartupInfo, &process)) {
        spdlog::error("The node could not start again (Windows error {})", GetLastError());
        return 1;
    }
    spdlog::info("The node starts again as process {}", process.dwProcessId);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    return 0;
#else
    spdlog::info("The node starts again");
    spdlog::default_logger()->flush();
    for (int fd = 3; fd < 1024; ++fd) fcntl(fd, F_SETFD, FD_CLOEXEC);  // the log file and what else is open
    execv(program.c_str(), argv);
    spdlog::error("The node could not start again: {}", std::strerror(errno));
    return 1;
#endif
}

// Verify's provider checks, for the provider modules this process loads: a
// provider whose check failed on a device is left out there, as the Engine
// does at start. Call it once the route evidence is installed.
void ApplyVerifiedProviderChecks(const std::vector<cyxwiz::DeviceInfo>& devices) {
    const auto snapshot = cyxwiz::GetRouteQualificationSnapshot();
    if (!snapshot) return;
    const auto applied = cyxwiz::ApplyComputePathEvidence(*snapshot, devices);
    if (!applied.entries.empty()) spdlog::info("{}", applied.OutcomeLine());
}

// What this machine's device checks found: at the start, and again after a check
// while the node runs. `devices`: this machine's, found here the first time.
void LoadDeviceEvidence(std::vector<cyxwiz::DeviceInfo>& devices) {
    // Route qualification evidence for this machine (the file the Engine
    // and installer verify into): training jobs run only on qualified routes.
    const auto qualification =
        cyxwiz::LoadAndInstallRouteQualificationSnapshot(cyxwiz::GetRouteQualificationCachePath());
    if (qualification.loaded) {
        spdlog::info("Route qualification: {} route(s) from matrix {}", qualification.route_count, qualification.matrix_id);
    } else {
        spdlog::warn("Route qualification: {} - training jobs will be refused until routes are verified on this machine",
                     qualification.message);
    }

    // This machine's preferred verified route and fallback policy (the
    // Engine's Preferences > Devices), as the Engine applies them.
    const auto preference = cyxwiz::ApplyMachineComputePreference();
    if (preference.loaded && preference.config.preferred_route.has_value()) {
        spdlog::info("Compute preference: {} device {}",
                     cyxwiz::ExecutionDeviceSelectionBackendName(preference.config.preferred_route->type),
                     preference.config.preferred_route->last_device_id);
    } else {
        spdlog::info("Compute preference: none applied ({})",
                     preference.message.empty() ? "no preferred route" : preference.message);
    }
    if (devices.empty()) devices = cyxwiz::Device::GetAvailableDevices();
    ApplyVerifiedProviderChecks(devices);
}

bool LoadVerifiedRoutes(cyxwiz::RouteQualificationSnapshot& snapshot) {
    const auto qualification =
        cyxwiz::LoadAndInstallRouteQualificationSnapshot(cyxwiz::GetRouteQualificationCachePath());
    const auto installed = cyxwiz::GetRouteQualificationSnapshot();
    if (!qualification.loaded || !installed) {
        std::cerr << "No verified routes: " << qualification.message
                  << "\nVerify this machine's devices first: cyxwiz-server-daemon --verify-devices\n";
        return false;
    }
    snapshot = *installed;
    cyxwiz::ApplyMachineComputePreference();
    return true;
}

// --benchmark-route=backend:id --benchmark-out=FILE (child): one route's
// benchmark, written to FILE (FILE.error on failure).
int RunBenchmarkRouteCommand(const std::string& route, const std::string& out) {
    cyxwiz::RouteQualificationSnapshot snapshot;
    if (!LoadVerifiedRoutes(snapshot)) return 2;
    const auto colon = route.find(':');
    const std::string backend = route.substr(0, colon);
    const int device_id = colon == std::string::npos ? 0 : std::atoi(route.c_str() + colon + 1);
    const cyxwiz::RouteQualificationRecord* record = nullptr;
    for (const auto& candidate : snapshot.routes) {
        if (candidate.certified && candidate.device_id == device_id &&
            cyxwiz::ExecutionDeviceSelectionBackendName(candidate.type) == "arrayfire_" + backend) {
            record = &candidate;
        }
    }
    const auto fail = [&](const std::string& error) {
        std::ofstream(out + ".error") << error;
        std::cerr << error << "\n";
        return 1;
    };
    if (!record) return fail("route " + route + " is not verified on this machine");
    // The benchmark measures the path a job takes on this route
    ApplyVerifiedProviderChecks(cyxwiz::Device::GetAvailableDevices());
    cyxwiz::CommitExecutionDeviceSelectionState({record->type, record->device_id, record->physical_fingerprint});
    cyxwiz::TrainingBenchmarkOptions options;
    options.should_cancel = [] { return g_shutdown.load(); };
    const auto result = cyxwiz::RunTrainingBenchmark(options);
    if (!result.ok) return fail(result.error);
    std::string error;
    if (!cyxwiz::SaveTrainingBenchmarkResults(out, {result}, error)) return fail(error);
    return 0;
}

// --benchmark: the standard training benchmark on each route this machine
// verified, each in its own process (a route that crashes cannot take the
// others down), saved where registration reads it (TOFIX118 P3).
int RunBenchmarkCommand(const char* argv0) {
    cyxwiz::RouteQualificationSnapshot snapshot;
    if (!LoadVerifiedRoutes(snapshot)) return 2;
    const auto executable = CurrentExecutablePath(argv0);
    std::error_code ec;
    const auto work = std::filesystem::temp_directory_path(ec) / "cyxwiz-node-benchmark";
    std::filesystem::remove_all(work, ec);
    std::filesystem::create_directories(work, ec);
    std::cout << "Training benchmark " << cyxwiz::kTrainingBenchmarkId << ", each verified route in turn\n";

    std::vector<cyxwiz::TrainingBenchmarkResult> results;
    int index = 0;
    for (const auto& route : snapshot.routes) {
        if (!route.certified) continue;
        if (g_shutdown.load()) break;
        std::string backend = cyxwiz::ExecutionDeviceSelectionBackendName(route.type);
        if (backend.rfind("arrayfire_", 0) == 0) backend = backend.substr(10);
        const std::string name = backend + ":" + std::to_string(route.device_id);
        const auto out = work / ("route_" + std::to_string(index++) + ".json");
        std::cout << "  " << cyxwiz::servernode::DeviceTitle(route.type, route.display_name) << ": speed\n" << std::flush;
        const std::string command = "\"\"" + executable.string() + "\" --benchmark-route=" + name +
                                    " --benchmark-out=\"" + out.string() + "\" > \"" + out.string() +
                                    ".log\" 2>&1\"";
#ifdef _WIN32
        const int code = std::system(command.c_str());
#else
        const int code = std::system(command.substr(1, command.size() - 2).c_str());
#endif
        std::vector<cyxwiz::TrainingBenchmarkResult> loaded;
        std::string error;
        if (code == 0 && cyxwiz::LoadTrainingBenchmarkResults(out, loaded, error) && loaded.size() == 1) {
            const auto& r = loaded.front();
            std::cout << fmt::format("    {}, {:.0f} tokens/s, {:.1f} ms/step\n", name, r.tokens_per_second,
                                     r.step_ms_median);
            results.push_back(r);
            continue;
        }
        cyxwiz::TrainingBenchmarkResult failed;
        failed.backend = "arrayfire_" + backend;
        failed.device_id = route.device_id;
        failed.device_name = route.display_name;
        failed.physical_fingerprint = route.physical_fingerprint;
        failed.build = cyxwiz::GetVersionString();
        std::ifstream reason(out.string() + ".error");
        std::getline(reason, failed.error);
        if (failed.error.empty()) {
            failed.error = fmt::format("benchmark process ended with code {:#x} (log: {}.log)",
                                       static_cast<unsigned>(code), cyxwiz::PathText(out));
        }
        std::cout << "    " << name << ", failed, " << failed.error << "\n";
        results.push_back(failed);
    }

    std::string error;
    const auto path = cyxwiz::GetTrainingBenchmarkCachePath();
    if (!cyxwiz::SaveTrainingBenchmarkResults(path, results, error)) {
        std::cerr << error << "\n";
        return 2;
    }
    const bool any = std::any_of(results.begin(), results.end(), [](const auto& r) { return r.ok; });
    std::cout << "Saved to " << cyxwiz::PathText(path) << "\n";
    return any ? 0 : 1;
}

// --doctor: can this node take training jobs (TOFIX118 P3 S3). Exit 0 when
// ready, 1 when a check fails.
int RunDoctorCommand(const DaemonConfig& config) {
    cyxwiz::servernode::DoctorOptions options;
    options.central_server = config.central_server;
    const auto checks = cyxwiz::servernode::EvaluateNodeReadiness(cyxwiz::servernode::GatherDoctorFacts(options));
    std::cout << "\nCyxWiz Server Node readiness\n";
    for (const auto& check : checks) {
        const char* mark = check.status == cyxwiz::servernode::DoctorStatus::Ok     ? "  OK  "
                           : check.status == cyxwiz::servernode::DoctorStatus::Warn ? "  WARN"
                                                                                  : "  FAIL";
        std::cout << mark << "  " << check.name << ": " << check.detail << "\n";
    }
    const bool ready = cyxwiz::servernode::NodeIsReady(checks);
    std::cout << (ready ? "\nReady to take training jobs.\n" : "\nNot ready: fix the FAIL items above.\n");
    return ready ? 0 : 1;
}

// An unknown word for the log. Only an option's name is repeated: the rest may be a
// secret that was given in the wrong form.
std::string UnknownOption(const std::string& word) {
    const std::string name = word.substr(0, word.find('='));
    const bool plain = name.size() > 2 && name.rfind("--", 0) == 0 &&
                       name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-") == std::string::npos;
    return plain ? "This node has no option " + name : "One of the words this node was started with is no option";
}

DaemonConfig ParseArgs(int argc, char** argv) {
    DaemonConfig config;

    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--ipc-address=", 14) == 0) {
            config.ipc_address = argv[i] + 14;
        } else if (config.over_settings.Take(argv[i])) {
            // --server=, --central-server= and --http-port=
        } else if (std::strncmp(argv[i], "--inference-addr=", 17) == 0) {
            config.inference_address = argv[i] + 17;
        } else if (std::strncmp(argv[i], "--config=", 9) == 0) {
            config.config_path = argv[i] + 9;
            continue;
        } else if (std::strncmp(argv[i], "--group-coordinator=", 20) == 0) {
            config.group_coordinator = argv[i] + 20;
        } else if (std::strncmp(argv[i], "--group-ticket-file=", 20) == 0) {
            config.group_ticket_file = argv[i] + 20;
        } else if (std::strncmp(argv[i], "--group-memory-cap-mb=", 22) == 0) {
            config.group_memory_cap_mb = argv[i][22] ? argv[i] + 22 : "0";  // empty is not a number either
        } else if (std::strncmp(argv[i], "--group-ticket=", 15) == 0 || std::strcmp(argv[i], "--group-ticket") == 0) {
            config.group_ticket_on_command_line = true;
        } else if (std::strcmp(argv[i], "--benchmark") == 0) {
            config.run_benchmark = true;
        } else if (std::strcmp(argv[i], "--doctor") == 0) {
            config.run_doctor = true;
        } else if (std::strcmp(argv[i], "--verify-devices") == 0) {
            config.verify_devices = true;
        } else if (std::strncmp(argv[i], "--benchmark-route=", 18) == 0) {
            config.benchmark_route = argv[i] + 18;
        } else if (std::strncmp(argv[i], "--benchmark-out=", 16) == 0) {
            config.benchmark_out = argv[i] + 16;
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            PrintUsage(argv[0]);
            std::exit(0);
        } else {
            spdlog::warn("{}: it does nothing. The options: --help", UnknownOption(argv[i]));
            continue;
        }
        config.options.push_back(argv[i]);
    }

    return config;
}

int main(int argc, char** argv) {
    const auto program = CurrentExecutablePath(argv[0]);
    cyxwiz::servernode::core::KeepLogOfStart();
    spdlog::info("CyxWiz Server Daemon v{}", cyxwiz::GetVersionString());
    spdlog::info("========================================");

    // Command-line args first: --config chooses the config file, the others
    // override what it says.
    DaemonConfig cli_config = ParseArgs(argc, argv);
    const bool one_shot = cli_config.verify_devices || cli_config.run_doctor || cli_config.run_benchmark ||
                          !cli_config.benchmark_route.empty();
    // Before the log is there: in the usual one as well, for a node that nobody watches
    const auto refuse = [&](const std::string& why) {
        spdlog::error("{}", why);
        if (!one_shot) cyxwiz::servernode::core::StartNodeLog(cyxwiz::servernode::NodeLogFile({}, {}), "info");
        return 1;
    };
    if (cli_config.group_ticket_on_command_line) {
        return refuse("--group-ticket= puts the ticket where every user of this machine can read it "
                      "(the process list). Write it to a file only you can read and pass --group-ticket-file=PATH");
    }
    if (cli_config.group_coordinator.empty() != cli_config.group_ticket_file.empty()) {
        return refuse("--group-coordinator and --group-ticket-file go together");
    }
    uint64_t group_memory_cap_bytes = 0;
    if (!cli_config.group_memory_cap_mb.empty() &&
        (cli_config.group_coordinator.empty() ||
         !cyxwiz::servernode::ParseMemoryCapMb(cli_config.group_memory_cap_mb.c_str(), group_memory_cap_bytes))) {
        return refuse("--group-memory-cap-mb takes a whole number of megabytes above 0, and goes with --group-coordinator");
    }

    cyxwiz::servernode::core::ConfigManager config_manager;
    std::string config_path = cli_config.config_path;
    if (config_path.empty()) {
        config_path = cyxwiz::servernode::core::ConfigManager::FindConfigFile();
    } else if (!std::filesystem::exists(config_path)) {
        return refuse("--config: " + cyxwiz::PathText(config_path) + " does not exist");
    }
    if (!config_manager.Load(config_path) && !one_shot) {
        return refuse(cyxwiz::PathText(config_path) + " cannot be read, for the reason above. The node does not start without its settings.");
    }
    if (const auto& server = cli_config.over_settings.server; !server.empty()) {
        const auto endpoints = cyxwiz::protocol::ResolveServerAddress(server);
        if (!endpoints.error.empty()) return refuse("--server: " + endpoints.error);
    }
    const auto node_config = cyxwiz::servernode::core::WithOptions(config_manager.GetConfig(), cli_config.over_settings);

    // Initialize DaemonConfig from loaded config
    DaemonConfig daemon_config;
    daemon_config.LoadFromNodeConfig(node_config);
    daemon_config.config_path = config_path;

    if (!cli_config.ipc_address.empty()) daemon_config.ipc_address = cli_config.ipc_address;
    if (!cli_config.inference_address.empty()) daemon_config.inference_address = cli_config.inference_address;
    daemon_config.run_benchmark = cli_config.run_benchmark;
    daemon_config.run_doctor = cli_config.run_doctor;
    daemon_config.verify_devices = cli_config.verify_devices;
    daemon_config.benchmark_route = cli_config.benchmark_route;
    daemon_config.benchmark_out = cli_config.benchmark_out;

    // The last line of these two says how far they are, or what went wrong: to
    // their owner, and to the node that runs them
    const bool checks_devices = daemon_config.verify_devices || daemon_config.run_benchmark;
    if (checks_devices) spdlog::set_level(spdlog::level::err);

    spdlog::info("Config loaded from: {}", cyxwiz::PathText(daemon_config.config_path));

    cyxwiz::servernode::core::ListenForEnd(EndNode, [] {
        return std::string(cyxwiz::servernode::core::JobsOfThisNode().List(false).empty() ? "" : "A training job is being saved.");
    });

    // Initialize backend
    if (!cyxwiz::Initialize()) {
        const int refused = refuse("Failed to initialize backend");
        return checks_devices ? 2 : refused;  // 1: it ran, and no device passed
    }
    if (checks_devices) spdlog::set_level(spdlog::level::err);  // Initialize sets its own

    if (daemon_config.verify_devices) {
        const int code = cyxwiz::servernode::VerifyDevices(CurrentExecutablePath(argv[0]).parent_path(), std::cout,
                                                           [] { return g_shutdown.load(); });
        cyxwiz::Shutdown();
        return code;
    }
    if (daemon_config.run_doctor) {
        const int code = RunDoctorCommand(daemon_config);
        cyxwiz::Shutdown();
        return code;
    }
    if (daemon_config.run_benchmark || !daemon_config.benchmark_route.empty()) {
        const int code = daemon_config.benchmark_route.empty()
            ? RunBenchmarkCommand(argv[0])
            : RunBenchmarkRouteCommand(daemon_config.benchmark_route, daemon_config.benchmark_out);
        cyxwiz::Shutdown();
        return code;
    }

    cyxwiz::servernode::core::StartNodeLog(
        cyxwiz::servernode::NodeLogFile(node_config.log_file, config_path), node_config.log_level);

    // What this node remembers of its last run at this server; else a name of its
    // own until the server gives it an id.
    const auto user_dir = cyxwiz::servernode::NodeUserDir();
    cyxwiz::servernode::core::NodeMemoryFile node_memory(user_dir.empty() ? user_dir : user_dir / "node.json");
    std::string node_id = node_memory.Load(daemon_config.central_server, daemon_config.auth_api_url).node_id;
    if (node_id.empty()) node_id = "node_" + std::to_string(std::time(nullptr));

    spdlog::info("Node ID: {}", node_id);
    spdlog::info("IPC service: {}", daemon_config.ipc_address);
    spdlog::info("P2P service: {}", daemon_config.p2p_address);
    spdlog::info("Central server: {}", daemon_config.central_server);

    try {
        // Initialize BackendManager first - this sets up MetricsCollector, ConfigManager, etc.
        // with the settings the daemon runs with (the file, then the command line)
        cyxwiz::servernode::core::NodeConfig backend_config = node_config;
        backend_config.node_id = node_id;

        auto& backend = cyxwiz::servernode::core::BackendManager::Instance();
        if (!backend.Initialize(backend_config)) {
            spdlog::error("Failed to initialize BackendManager");
            cyxwiz::Shutdown();
            return 1;
        }
        spdlog::info("BackendManager initialized with MetricsCollector");

        // Get references from BackendManager (they're now managed by it)
        auto* metrics_collector = backend.GetMetricsCollector();
        metrics_collector->MeasureWhile([] { return cyxwiz::servernode::core::JobsOfThisNode().NotEnded() > 0; });
        auto* backend_config_mgr = backend.GetConfigManager();

        // Load config if specified
        if (!daemon_config.config_path.empty() && backend_config_mgr) {
            backend_config_mgr->Load(daemon_config.config_path);
        }
        cyxwiz::servernode::SetJobLimits(node_config.training_enabled, node_config.max_concurrent_jobs,
                                         node_config.offered_while_in_use);

        std::vector<cyxwiz::DeviceInfo> devices;
        LoadDeviceEvidence(devices);
        {
            std::vector<cyxwiz::servernode::core::NodeDeviceMemory> memory;
            for (const auto& device : devices) {
                // Of the processor its library knows only who made it
                memory.push_back({device.type, device.device_id, device.memory_total,
                                  device.type == cyxwiz::DeviceType::CPU ? cyxwiz::servernode::core::ProcessorName() : device.name,
                                  device.kind == cyxwiz::DeviceKind::GPU});
            }
            cyxwiz::servernode::core::SetNodeDeviceMemory(std::move(memory));
        }

        // Each job trains in a program of its own, which lies beside this one
#ifdef _WIN32
        const auto job_program = program.parent_path() / "cyxwiz-node-job.exe";
#else
        const auto job_program = program.parent_path() / "cyxwiz-node-job";
#endif
        cyxwiz::servernode::core::SetJobProgram(job_program);
        if (!cyxwiz::servernode::core::JobProgramProblem().why.empty()) {
            spdlog::error("The program that trains jobs is not there: {}. This node takes no jobs; install it again",
                          cyxwiz::PathText(job_program));
        }
        auto job_executor = std::make_shared<cyxwiz::servernode::JobExecutor>(node_id, job_program);
        const bool close_jobs_in = cyxwiz::servernode::core::kClosesJobsIn && node_config.jobs_closed_in;
        cyxwiz::servernode::JobLimits().jobs_are_open = cyxwiz::servernode::core::kClosesJobsIn && !close_jobs_in;
        if (close_jobs_in) {
            const auto half = cyxwiz::DetectMaterializationMemorySnapshot().total_bytes / 2;
            job_executor->CloseJobsIn({node_config.jobs_memory_mb > 0 ? std::uint64_t(node_config.jobs_memory_mb) << 20 : half,
                                       std::uint64_t(node_config.jobs_disk_gb) << 30});
        }

        // Create deployment manager
        auto deployment_manager = std::make_unique<cyxwiz::servernode::DeploymentManager>(node_memory);

        // The P2P service: Engines' jobs, and the one check of every job
        auto p2p_service = std::make_unique<cyxwiz::server_node::JobExecutionServiceImpl>();
        p2p_service->Initialize(job_executor, daemon_config.central_server,
                              node_id);
        p2p_service->SetCloudGateway(node_config.CloudGatewayAddress());

        // The central server, as this node knows it. It goes online once the ports
        // are its own (StartHeartbeat below).
        auto node_client = std::make_shared<cyxwiz::servernode::NodeClient>(
            daemon_config.central_server,
            node_id
        );
        node_client->SetAuthApiUrl(daemon_config.auth_api_url);
        node_client->OnTicketKeys([service = p2p_service.get()](const std::vector<std::string>& keys) {
            service->SetTicketKeys(keys);
        });
        node_client->RememberIn(node_memory);

        // Job outcomes and the reservation end reach the Central Server
        // through this client (TOFIX118 gap 1).
        p2p_service->SetNodeClient(node_client);

        // What the window, the terminal and the commands ask
        auto daemon_service = std::make_unique<cyxwiz::servernode::ipc::DaemonServiceImpl>(
            node_id,
            [&p2p_service](const std::string& job_id) { return p2p_service->StopForOwner(job_id); },
            [&p2p_service](bool wait) { return p2p_service->ReservedUntil(wait); },
            deployment_manager.get(),
            node_client.get(),
            node_memory,
            metrics_collector,
            backend_config_mgr
        );

        cyxwiz::servernode::core::NodeStart started{program, std::filesystem::current_path(), {},
                                                    cyxwiz::servernode::core::StartEnvironment()};
        if (std::filesystem::exists(config_path)) {  // else it runs on what is usual
            started.arguments.push_back(
                "--config=" + cyxwiz::PathText(std::filesystem::absolute(config_path).lexically_normal()));
        }
        for (const auto& option : cli_config.options) started.arguments.push_back(cyxwiz::PathText(option));
        daemon_service->SetStarted(std::move(started));

        const auto end_node = [](bool again) {
            g_start_again = again;
            g_shutdown = true;
        };
        daemon_service->SetEndDaemon(end_node);

        // The owner's check of the devices, in programs of their own
        std::error_code no_temp;
        cyxwiz::servernode::DeviceCheck device_check(
            program, user_dir.empty() ? std::filesystem::temp_directory_path(no_temp) : user_dir / "logs",
            [&](bool measured) {
                if (measured) LoadDeviceEvidence(devices);
                daemon_service->TryPaths(measured, [&](const auto& path) -> std::optional<std::string> {
                    if (device_check.Stopping()) return std::nullopt;
                    device_check.Say(cyxwiz::servernode::DeviceTitle(path.type, path.display_name) + ": a job closed in");
                    return job_executor->TryPath({path.type, path.device_id}, [&] { return device_check.Stopping(); });
                });
            },
            [&] { node_client->BeatNow(); });
        daemon_service->SetDeviceCheck(device_check);

        // The machine in its owner's account
        cyxwiz::servernode::MachineAccount machine_account(*node_client, node_memory, node_config.node_name,
                                                           [&] { return daemon_service->FindDevices(); });
        daemon_service->SetMachineAccount(machine_account);

        // What was lent before counts again before the first job can come
        daemon_service->GoOn();

        // Models for the owner's own programs. Those served before have their memory again
        // before a job can come, and the central server hears what is left.
        cyxwiz::servernode::core::SetMemoryForModels(static_cast<std::uint64_t>(std::max(node_config.memory_for_models_mb, 0)));
        cyxwiz::servernode::core::SetHoldJobs([&](bool wait, const auto& look) {
            p2p_service->HoldJobs(wait, [&](cyxwiz::servernode::core::JobsNow jobs) {
                jobs.reserved_until = std::max(jobs.reserved_until, node_client->ReservedUntil());
                look(jobs);
            });
        });
        deployment_manager->SetOnChange([&] { daemon_service->GoOn(); });
        cyxwiz::servernode::ModelServices model_services({daemon_config.deployment_address, daemon_config.inference_address,
                                                          daemon_config.http_address, daemon_config.http_port},
                                                         *deployment_manager);
        daemon_service->SetServeModels([&](bool on, bool anew) { return model_services.Serve(on, anew); },
                                       model_services.Address(), model_services.OnlyThisMachine());

        // For the window, the terminal and the commands. Its port comes first: a second node
        // that is started by mistake ends here, before it changes what the first one remembers.
        if (!daemon_service->Start(daemon_config.ipc_address)) {
            spdlog::error("Failed to start the service for the window and the commands on {}; is the port in use (another "
                          "cyxwiz-server-daemon already running)?", daemon_config.ipc_address);
            cyxwiz::Shutdown();
            return 1;
        }
        // Without a port for them the node goes on, and says so
        if (node_config.deployment_enabled) daemon_service->Serve(true, !node_config.serve_models_again);

        // Once the port is this node's own, and before a job can use the folders
        const auto data_root = cyxwiz::servernode::NodeDataRoot();
        std::optional<cyxwiz::servernode::core::FolderUse> data_folder;
        auto try_job_program = [&, before = std::string()]() mutable {
            if (!close_jobs_in || !std::filesystem::is_regular_file(job_program)) return;
            const auto problem = job_executor->TryJobProgram([] { return g_shutdown.load(); });
            if (g_shutdown) return;
            cyxwiz::servernode::core::SetJobProgram(job_program, problem);
            if (problem == before) return;
            before = problem;
            const auto trouble = cyxwiz::servernode::core::JobProgramProblem();
            if (problem.empty()) spdlog::info("Jobs can be closed in on this computer now: this node takes them");
            else spdlog::error("This node takes no jobs: {}. {}", trouble.why, trouble.next_step);
        };
        const auto use_data_folder = [&] {
            data_folder.emplace(data_root, [&data_root] {
                cyxwiz::servernode::DeleteLeftoversOfJobs(data_root, true);
                cyxwiz::servernode::core::DeleteLeftContainers(data_root);
            });
            if (!data_folder->Cleaned()) {
                spdlog::warn("What earlier jobs left in {} stays for now: another node uses the folder, or it cannot be "
                             "written", cyxwiz::PathText(data_root));
            }
            try_job_program();
        };
        if (!p2p_service->StartServer(daemon_config.p2p_address, use_data_folder)) {
            spdlog::error("Failed to start the job service on {}; is the port in use (another "
                          "cyxwiz-server-daemon already running)?", daemon_config.p2p_address);
            daemon_service->Stop();
            model_services.Serve(false);
            cyxwiz::Shutdown();
            return 1;
        }
        spdlog::info("P2P JobExecutionService started on {}", daemon_config.p2p_address);

        // The jobs of earlier runs of this node. Now that the ports are its
        // own: a second node started by mistake leaves the file alone.
        if (!user_dir.empty()) {
            cyxwiz::servernode::core::JobsOfThisNode().KeepHistoryIn(user_dir / "jobs.jsonl");
        }
        node_memory.Save();

        spdlog::info("========================================");
        spdlog::info("Server Daemon is ready!");
        spdlog::info("  IPC service (GUI):    {}", daemon_config.ipc_address);
        spdlog::info("  P2P service (Engine): {}", daemon_config.p2p_address);
        if (deployment_manager->Serving()) {
            spdlog::info("  Deployment endpoint:  {}", daemon_config.deployment_address);
            spdlog::info("  HTTP REST API:        http://{}:{}", daemon_config.http_address, daemon_config.http_port);
            spdlog::info("  Inference gRPC:       {}", daemon_config.inference_address);
        } else {
            spdlog::info("  Model services:       {}", node_config.deployment_enabled ? "not running, for the reason above"
                                                                                       : "off (deployment.enabled)");
        }
        if (node_config.training_enabled) {
            spdlog::info("  Training jobs:        up to {} at once", cyxwiz::servernode::JobLimits().max_concurrent_jobs.load());
        } else {
            spdlog::info("  Training jobs:        off (training.enabled)");
        }
        if (cyxwiz::servernode::JobLimits().jobs_are_open) {
            spdlog::warn("  Jobs are not closed in (jobs.closed_in): the program that trains them has all of your rights. Set "
                         "it to true, unless you trust everybody who can reserve this node.");
        }
        const cyxwiz::servernode::core::NodeConfig closed;
        for (const auto& [what, setting, address, closed_address] :
             {std::tuple{"Model deployment", "deployment_address", &daemon_config.deployment_address, &closed.deployment_address},
              std::tuple{"Inference", "inference_address", &daemon_config.inference_address, &closed.inference_address},
              std::tuple{"The HTTP API", "http_api_address", &daemon_config.http_address, &closed.http_api_address}}) {
            if (node_config.deployment_enabled && !cyxwiz::servernode::core::OnlyThisMachine(*address)) {
                spdlog::warn("  {} answers other machines on {} and does not check who calls. Set network.{} to {} "
                             "to close it.", what, *address, setting, *closed_address);
            }
        }
        if (!cyxwiz::servernode::core::OnlyThisMachine(daemon_config.ipc_address)) {
            spdlog::warn("  The port of the window and the commands answers other machines on {} and does not check who "
                         "calls: whoever reaches it controls this node. Set network.ipc_address to {} to close it.",
                         daemon_config.ipc_address, closed.ipc_address);
        }
        spdlog::info("========================================");

        // A training group, when the operator named one. The node's device is
        // the group's until the group ends; the node then serves as before.
        std::unique_ptr<cyxwiz::servernode::GroupWorker> group_worker;
        if (!cli_config.group_coordinator.empty()) {
            const auto ticket = cyxwiz::servernode::core::ReadSecretFile(cli_config.group_ticket_file);
            if (!ticket.error.empty()) {
                spdlog::error("Group ticket: {}", ticket.error);
            } else {
                cyxwiz::servernode::GroupWorkerOptions group_options;
                group_options.coordinator_address = cli_config.group_coordinator;
                group_options.ticket = ticket.secret;
                group_options.node_version = cyxwiz::GetVersionString();
                group_options.memory_cap_bytes = group_memory_cap_bytes;
                group_options.cloud_gateway = node_config.CloudGatewayAddress();
                group_worker = std::make_unique<cyxwiz::servernode::GroupWorker>(std::move(group_options));
                group_worker->Start();
            }
        }

        // Before the server hears of it, so that nobody gets a device that does not work
        daemon_service->TryPathsWhenDue();

        // Online by itself, when it was before this start
        node_client->StartHeartbeat();
        machine_account.Start();

        spdlog::info("Press Ctrl+C to shutdown");

        // Awake while others may use it, on the cable only; a node that is offline by choice may sleep
        cyxwiz::servernode::core::StayAwake stay_awake;
        auto keep_awake = [&, refused = false, last = std::chrono::system_clock::now()]() mutable {
            using namespace cyxwiz::servernode::core;
            const auto now = std::chrono::system_clock::now();
            if (now - last > std::chrono::seconds(30)) {  // it slept: Windows ends the request when its user sends it to sleep
                stay_awake.Set(false);
                refused = false;
                daemon_service->WasAsleep();
            }
            last = now;
            const bool needed = !OnBattery() && HasToStayAwake(daemon_service->Status().state);
            if (needed == stay_awake.On() || (needed && refused)) return;
            refused = !stay_awake.Set(needed);
            if (refused) {
                spdlog::warn("This system does not let the node keep the computer awake. Nobody reaches a node on a "
                             "sleeping computer: switch automatic sleep off in the system's settings.");
            } else {
                spdlog::info(needed ? "This computer stays awake while it is lent" : "This computer may go to sleep again");
            }
        };

#ifdef _WIN32
        // At the clock, also while no window is open
        namespace core = cyxwiz::servernode::core;
        const auto window_program = program.parent_path() / "cyxwiz-server-gui.exe";
        core::NodeIcon::Choices choices;
        if (std::filesystem::exists(window_program)) {
            choices.open_window = [&] {
                if (core::ShowNodeWindow(daemon_config.ipc_address)) return;
                cyxwiz::core::ChildProgramStart window;
                window.program = window_program;
                window.arguments = {"--daemon=" + daemon_config.ipc_address};
                window.ends_with_parent = false;
                std::string error;
                if (!cyxwiz::core::ChildProgram::Start(window, error)) throw std::runtime_error("The window did not start: " + error);
            };
        }
        choices.go_offline = [&](bool offline) {
            if (const auto problem = daemon_service->GoOffline(offline); !problem.empty()) throw std::runtime_error(problem);
        };
        choices.before_exit = [&](const core::NodeStatus& node) {
            return core::AskBeforeStop(node, core::StartsByItself(), static_cast<int>(deployment_manager->Answering()));
        };
        choices.exit = [&] {
            spdlog::info("Exit was chosen at the node's icon");
            core::CloseNodeWindow(daemon_config.ipc_address);
            end_node(false);
        };
        core::NodeIcon icon(std::move(choices));
#endif

        // Main loop - wait for shutdown signal
        for (int tenths = 1; !g_shutdown; ++tenths) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
#ifdef _WIN32
            if (tenths % 10 == 0) {
                icon.Show(daemon_service->Status());
                daemon_service->SetHasIcon(icon.Shown());
            }
#endif
            if (tenths % 50 == 0) {
                keep_awake();
                daemon_service->TryPathsWhenDue(job_executor->TakeRefusedPath());
            }
            if (tenths % 600 == 0) p2p_service->CleanUp();  // every minute
            if (tenths % 6000 == 0 && !cyxwiz::servernode::core::JobProgramProblem().why.empty()) try_job_program();
            if (tenths % 36000 == 0) {                      // every hour
                tenths = 0;
                cyxwiz::servernode::DeleteLeftoversOfJobs(data_root, false);
            }
        }

        spdlog::info("Shutting down gracefully...");
        daemon_service->NodeEnds();
#ifdef _WIN32
        icon.NodeStops();
#endif
        device_check.Stop();

        if (group_worker) {
            spdlog::info("Leaving the training group...");
            group_worker->Stop();
        }

        // By what it is worth: when the console closes or the user signs out, Windows ends
        // the node 5 s later. First the jobs' checkpoints; from here on no new job starts.
        spdlog::info("Stopping P2P JobExecutionService...");
        p2p_service->StopServer();
        spdlog::info("Stopping the jobs that still run...");
        job_executor->StopAllWithCheckpoint();
        cyxwiz::servernode::core::JobsOfThisNode().NodeStops();  // those that never ran

        // Then the goodbyes, side by side: a server that hangs holds up its own only
        std::thread account_goodbye([&] { machine_account.Stop(); });
        node_client->StopHeartbeat();
        account_goodbye.join();
        node_memory.Finish();
        spdlog::info("The jobs are saved, and every server that answers knows that this node goes");

        spdlog::info("Stopping the model services...");
        model_services.Serve(false);
        cyxwiz::servernode::core::SetHoldJobs({});

        // Last: who asked for the node's end sees by it that the ports are free, the
        // checkpoints there and the node's file written
        spdlog::info("Stopping IPC daemon service...");
        daemon_service->Stop();

        spdlog::info("Shutting down BackendManager (stops MetricsCollector)...");
        backend.Shutdown();

        spdlog::info("Server Daemon shutdown complete");

    } catch (const std::exception& e) {
        spdlog::error("Fatal error: {}", e.what());
        cyxwiz::Shutdown();
        return 1;
    }

    cyxwiz::Shutdown();
    if (!g_start_again) return 0;
    cyxwiz::servernode::core::UseThreads(0);  // the new one inherits a limit, and decides anew
    return StartAgain(program, argv);
}
