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
#include "core/grpc_listen.h"
#include "core/path_text.h"
#include "core/secret_file.h"
#include "core/start_with_computer.h"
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
#include <tuple>
#include <grpcpp/grpcpp.h>
#include <nlohmann/json.hpp>

#ifdef _WIN32
#else
#include <fcntl.h>
#include <unistd.h>    // For execv
#endif
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#include "deployment_handler.h"
#include "deployment_manager.h"
#include "core/node_memory.h"
#include "machine_account.h"
#include "node_client.h"
#include "job_executor.h"
#include "core/compute_path_evidence.h"
#include "core/compute_runtime_paths.h"
#include "core/route_qualification_snapshot.h"
#include "core/machine_compute_preference.h"
#include "core/training_benchmark.h"
#include "group_worker.h"
#include "core/processor.h"
#include "device_check.h"
#include "device_verification.h"
#include "node_doctor.h"
#include "node_service.h"
#include "job_execution_service.h"
#include "core/backend_manager.h"
#include "core/metrics_collector.h"
#include "core/config_manager.h"
#include "core/lent_devices.h"
#include "core/node_jobs.h"
#include "core/node_log.h"
#include "job_limits.h"
#include "node_data_dir.h"
#include "ipc/daemon_service.h"
#include "security/tls_config.h"
#include "security/audit_logger.h"
#include "http/openai_api_server.h"
#include "inference_handler.h"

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
              << "  --p2p-secret-file=PATH File holding the secret the central server signs Engine\n"
              << "                       tokens with ([jwt].p2p_secret); keep it to its owner (chmod 600)\n"
              << "  --group-coordinator=ADDR Join the training group this coordinator runs (HOST:PORT or\n"
              << "                       https://HOST:PORT); with --group-ticket-file\n"
              << "  --group-ticket-file=PATH File holding this node's ticket for that group; keep it to its\n"
              << "                       owner (chmod 600)\n"
              << "  --tls                Enable TLS for gRPC servers\n"
              << "  --tls-cert=PATH      Path to TLS certificate file\n"
              << "  --tls-key=PATH       Path to TLS private key file\n"
              << "  --tls-ca=PATH        Path to CA certificate (enables mutual TLS)\n"
              << "  --tls-auto           Auto-generate self-signed certificate if none exists\n"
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
    std::string node_service_address;
    std::string deployment_address;
    std::string inference_address;
    std::string central_server;
    std::string auth_api_url;  // where the sign-in is renewed
    std::string server;        // --server: the one server address
    std::string config_path;
    std::string http_address;
    int http_port = 0;
    std::string group_coordinator;            // join this coordinator's training group
    std::string group_ticket_file;
    bool group_ticket_on_command_line = false;  // --group-ticket=: refused
    std::string p2p_secret_file;
    bool p2p_secret_on_command_line = false;  // --p2p-secret=: refused
    std::string p2p_secret;                   // read from p2p_secret_file
    bool enable_tls = false;
    std::string tls_cert_path;
    std::string tls_key_path;
    std::string tls_ca_path;
    bool tls_auto = false;
    std::vector<std::string> options;  // those of a running node as they were given, without --config

    // Initialize from NodeConfig
    void LoadFromNodeConfig(const cyxwiz::servernode::core::NodeConfig& cfg) {
        ipc_address = cfg.ipc_address;
        p2p_address = cfg.p2p_address;
        node_service_address = cfg.node_service_address;
        deployment_address = cfg.deployment_address;
        inference_address = cfg.inference_address;
        central_server = cfg.CentralAddress();
        auth_api_url = cfg.AuthApiUrl();
        http_address = cfg.http_api_address;
        http_port = cfg.http_api_port;
        p2p_secret_file = cfg.p2p_secret_file;
        enable_tls = cfg.enable_tls;
        tls_cert_path = cfg.cert_path;
        tls_key_path = cfg.key_path;
        tls_ca_path = cfg.ca_path;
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
                                       static_cast<unsigned>(code), out.string());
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
    std::cout << "Saved to " << path.string() << "\n";
    return any ? 0 : 1;
}

// --doctor: can this node take training jobs (TOFIX118 P3 S3). Exit 0 when
// ready, 1 when a check fails.
int RunDoctorCommand(const DaemonConfig& config) {
    cyxwiz::servernode::DoctorOptions options;
    options.central_server = config.central_server;
    options.tls_enabled = config.enable_tls;
    options.tls_auto = config.tls_auto;
    options.tls_cert_path = config.tls_cert_path;
    options.tls_key_path = config.tls_key_path;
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

DaemonConfig ParseArgs(int argc, char** argv) {
    DaemonConfig config;

    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--ipc-address=", 14) == 0) {
            config.ipc_address = argv[i] + 14;
        } else if (std::strncmp(argv[i], "--server=", 9) == 0) {
            config.server = argv[i] + 9;
        } else if (std::strncmp(argv[i], "--central-server=", 17) == 0) {
            config.central_server = argv[i] + 17;
        } else if (std::strncmp(argv[i], "--http-port=", 12) == 0) {
            config.http_port = std::atoi(argv[i] + 12);
        } else if (std::strncmp(argv[i], "--inference-addr=", 17) == 0) {
            config.inference_address = argv[i] + 17;
        } else if (std::strncmp(argv[i], "--config=", 9) == 0) {
            config.config_path = argv[i] + 9;
            continue;
        } else if (std::strncmp(argv[i], "--p2p-secret-file=", 18) == 0) {
            config.p2p_secret_file = argv[i] + 18;
        } else if (std::strncmp(argv[i], "--p2p-secret=", 13) == 0) {
            config.p2p_secret_on_command_line = true;
        } else if (std::strncmp(argv[i], "--group-coordinator=", 20) == 0) {
            config.group_coordinator = argv[i] + 20;
        } else if (std::strncmp(argv[i], "--group-ticket-file=", 20) == 0) {
            config.group_ticket_file = argv[i] + 20;
        } else if (std::strncmp(argv[i], "--group-ticket=", 15) == 0) {
            config.group_ticket_on_command_line = true;
        } else if (std::strcmp(argv[i], "--tls") == 0) {
            config.enable_tls = true;
        } else if (std::strncmp(argv[i], "--tls-cert=", 11) == 0) {
            config.tls_cert_path = argv[i] + 11;
        } else if (std::strncmp(argv[i], "--tls-key=", 10) == 0) {
            config.tls_key_path = argv[i] + 10;
        } else if (std::strncmp(argv[i], "--tls-ca=", 9) == 0) {
            config.tls_ca_path = argv[i] + 9;
        } else if (std::strcmp(argv[i], "--tls-auto") == 0) {
            config.tls_auto = true;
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
    if (cli_config.p2p_secret_on_command_line) {
        return refuse("--p2p-secret= puts the secret where every user of this machine can read it "
                      "(the process list). Write it to a file only you can read and pass --p2p-secret-file=PATH");
    }
    if (cli_config.group_ticket_on_command_line) {
        return refuse("--group-ticket= puts the ticket where every user of this machine can read it "
                      "(the process list). Write it to a file only you can read and pass --group-ticket-file=PATH");
    }
    if (cli_config.group_coordinator.empty() != cli_config.group_ticket_file.empty()) {
        return refuse("--group-coordinator and --group-ticket-file go together");
    }

    cyxwiz::servernode::core::ConfigManager config_manager;
    std::string config_path = cli_config.config_path;
    if (config_path.empty()) {
        config_path = cyxwiz::servernode::core::ConfigManager::FindConfigFile();
    } else if (!std::filesystem::exists(config_path)) {
        return refuse("--config: " + config_path + " does not exist");
    }
    if (!config_manager.Load(config_path) && !one_shot) {
        return refuse(config_path + " cannot be read, for the reason above. The node does not start without its settings.");
    }
    const auto node_config = config_manager.GetConfig();

    // Initialize DaemonConfig from loaded config
    DaemonConfig daemon_config;
    daemon_config.LoadFromNodeConfig(node_config);
    daemon_config.config_path = config_path;

    if (!cli_config.ipc_address.empty()) daemon_config.ipc_address = cli_config.ipc_address;
    if (!cli_config.server.empty()) {
        const auto endpoints = cyxwiz::protocol::ResolveServerAddress(cli_config.server);
        if (!endpoints.error.empty()) return refuse("--server: " + endpoints.error);
        daemon_config.central_server = endpoints.central;
        daemon_config.auth_api_url = endpoints.api_base_url;
    }
    if (!cli_config.central_server.empty()) daemon_config.central_server = cli_config.central_server;
    if (cli_config.http_port > 0) daemon_config.http_port = cli_config.http_port;
    if (!cli_config.inference_address.empty()) daemon_config.inference_address = cli_config.inference_address;
    // The config's secret file is relative to the config file; --p2p-secret-file
    // to the folder the daemon starts in.
    if (!cli_config.p2p_secret_file.empty()) {
        daemon_config.p2p_secret_file = cli_config.p2p_secret_file;
    } else if (!daemon_config.p2p_secret_file.empty() &&
               std::filesystem::path(daemon_config.p2p_secret_file).is_relative()) {
        daemon_config.p2p_secret_file =
            (std::filesystem::path(config_path).parent_path() / daemon_config.p2p_secret_file).string();
    }
    if (cli_config.enable_tls) daemon_config.enable_tls = true;
    if (!cli_config.tls_cert_path.empty()) daemon_config.tls_cert_path = cli_config.tls_cert_path;
    if (!cli_config.tls_key_path.empty()) daemon_config.tls_key_path = cli_config.tls_key_path;
    if (!cli_config.tls_ca_path.empty()) daemon_config.tls_ca_path = cli_config.tls_ca_path;
    if (cli_config.tls_auto) daemon_config.tls_auto = true;
    daemon_config.run_benchmark = cli_config.run_benchmark;
    daemon_config.run_doctor = cli_config.run_doctor;
    daemon_config.verify_devices = cli_config.verify_devices;
    daemon_config.benchmark_route = cli_config.benchmark_route;
    daemon_config.benchmark_out = cli_config.benchmark_out;

    // The last line of these two says how far they are, or what went wrong: to
    // their owner, and to the node that runs them
    const bool checks_devices = daemon_config.verify_devices || daemon_config.run_benchmark;
    if (checks_devices) spdlog::set_level(spdlog::level::err);

    spdlog::info("Config loaded from: {}", daemon_config.config_path);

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

    // Engine jobs are accepted only with a token signed by the central server;
    // without the secret the node could not check them, so it does not start.
    if (daemon_config.p2p_secret_file.empty()) {
        spdlog::error("No P2P secret: pass --p2p-secret-file=PATH or set network.p2p_secret_file "
                      "(the file holds the central server's jwt.p2p_secret)");
        cyxwiz::Shutdown();
        return 1;
    }
    {
        const auto secret = cyxwiz::servernode::core::ReadSecretFile(daemon_config.p2p_secret_file);
        if (!secret.error.empty()) {
            spdlog::error("P2P secret: {}", secret.error);
            cyxwiz::Shutdown();
            return 1;
        }
        daemon_config.p2p_secret = secret.secret;
        spdlog::info("P2P secret read from {}", daemon_config.p2p_secret_file);
    }

    // What this node remembers of its last run at this server; else a name of its
    // own until the server gives it an id.
    const auto user_dir = cyxwiz::servernode::NodeUserDir();
    cyxwiz::servernode::core::NodeMemoryFile node_memory(user_dir.empty() ? user_dir : user_dir / "node.json");
    std::string node_id = node_memory.Load(daemon_config.central_server).node_id;
    if (node_id.empty()) node_id = "node_" + std::to_string(std::time(nullptr));

    spdlog::info("Node ID: {}", node_id);
    spdlog::info("IPC service: {}", daemon_config.ipc_address);
    spdlog::info("P2P service: {}", daemon_config.p2p_address);
    spdlog::info("Central server: {}", daemon_config.central_server);

    // Initialize TLS if enabled
    std::shared_ptr<grpc::ServerCredentials> server_credentials;
    auto& tls_manager = cyxwiz::servernode::security::TLSManager::Instance();

    if (daemon_config.enable_tls || daemon_config.tls_auto) {
        spdlog::info("TLS enabled, initializing...");

        // Auto-generate self-signed cert if requested and no certs provided
        if (daemon_config.tls_auto &&
            (daemon_config.tls_cert_path.empty() || daemon_config.tls_key_path.empty())) {

            std::string default_cert = "cyxwiz-daemon.crt";
            std::string default_key = "cyxwiz-daemon.key";

            // Check if certs already exist
            std::ifstream cert_test(default_cert);
            if (!cert_test.good()) {
                spdlog::info("Auto-generating self-signed TLS certificate...");
                if (cyxwiz::servernode::security::TLSConfig::GenerateSelfSigned(
                        default_cert, default_key, "cyxwiz-daemon", 365)) {
                    spdlog::info("Self-signed certificate generated");
                    daemon_config.tls_cert_path = default_cert;
                    daemon_config.tls_key_path = default_key;
                } else {
                    spdlog::error("Failed to generate self-signed certificate");
                    spdlog::warn("Falling back to insecure mode");
                    daemon_config.enable_tls = false;
                }
            } else {
                spdlog::info("Using existing certificate: {}", default_cert);
                daemon_config.tls_cert_path = default_cert;
                daemon_config.tls_key_path = default_key;
            }
        }

        // Load TLS config if we have cert paths
        if (!daemon_config.tls_cert_path.empty() && !daemon_config.tls_key_path.empty()) {
            if (tls_manager.Initialize(daemon_config.tls_cert_path,
                                       daemon_config.tls_key_path,
                                       daemon_config.tls_ca_path)) {
                server_credentials = tls_manager.GetConfig().GetServerCredentials();
                spdlog::info("TLS initialized successfully");

                // Log audit event
                cyxwiz::servernode::security::AuditLogger::Instance().Log(
                    cyxwiz::servernode::security::AuditEvent::TLS_ENABLED,
                    "system", "daemon", true, "TLS enabled for gRPC servers");
            } else {
                spdlog::error("Failed to initialize TLS - falling back to insecure mode");
                daemon_config.enable_tls = false;

                cyxwiz::servernode::security::AuditLogger::Instance().Log(
                    cyxwiz::servernode::security::AuditEvent::INVALID_CERTIFICATE,
                    "system", "daemon", false, "TLS initialization failed");
            }
        }
    }

    // Use insecure credentials if TLS not configured
    if (!server_credentials) {
        server_credentials = grpc::InsecureServerCredentials();
        spdlog::warn("Running gRPC servers WITHOUT TLS encryption");
    }

    try {
        // Initialize BackendManager first - this sets up MetricsCollector, ConfigManager, etc.
        // with the settings the daemon runs with (the file, then the command line)
        cyxwiz::servernode::core::NodeConfig backend_config = node_config;
        backend_config.node_id = node_id;
        backend_config.http_api_address = daemon_config.http_address;
        backend_config.http_api_port = daemon_config.http_port;

        auto& backend = cyxwiz::servernode::core::BackendManager::Instance();
        if (!backend.Initialize(backend_config)) {
            spdlog::error("Failed to initialize BackendManager");
            cyxwiz::Shutdown();
            return 1;
        }
        spdlog::info("BackendManager initialized with MetricsCollector");

        // Get references from BackendManager (they're now managed by it)
        auto* metrics_collector = backend.GetMetricsCollector();
        auto* backend_config_mgr = backend.GetConfigManager();

        // Load config if specified
        if (!daemon_config.config_path.empty() && backend_config_mgr) {
            backend_config_mgr->Load(daemon_config.config_path);
        }
        cyxwiz::servernode::SetJobLimits(node_config.training_enabled, node_config.max_concurrent_jobs);

        std::vector<cyxwiz::DeviceInfo> devices;
        LoadDeviceEvidence(devices);
        {
            std::vector<cyxwiz::servernode::core::NodeDeviceMemory> memory;
            for (const auto& device : devices) {
                memory.push_back({device.type, device.device_id, device.memory_total, device.name,
                                  device.kind == cyxwiz::DeviceKind::GPU});
            }
            cyxwiz::servernode::core::SetNodeDeviceMemory(std::move(memory));
        }

        // Create JobExecutor
        auto job_executor = std::make_shared<cyxwiz::servernode::JobExecutor>(node_id);

        // Create deployment manager
        auto deployment_manager = std::make_shared<cyxwiz::servernode::DeploymentManager>(node_id);

        // The P2P service: Engines' jobs, and the one check of every job
        auto p2p_service = std::make_unique<cyxwiz::server_node::JobExecutionServiceImpl>();
        p2p_service->Initialize(job_executor, daemon_config.central_server,
                              node_id, daemon_config.p2p_secret);

        // Create NodeServiceImpl
        auto node_service = std::make_unique<cyxwiz::servernode::NodeServiceImpl>(
            [&p2p_service](const cyxwiz::protocol::JobConfig& job) { return p2p_service->StartAssignedJob(job); },
            node_id
        );

        // The central server, as this node knows it. It goes online once the ports
        // are its own (StartHeartbeat below).
        auto node_client = std::make_shared<cyxwiz::servernode::NodeClient>(
            daemon_config.central_server,
            node_id
        );
        node_client->SetAuthApiUrl(daemon_config.auth_api_url);
        node_client->RememberIn(node_memory);

        // Set up callback to clear pending jobs when Central Server connection is lost
        auto* node_service_ptr = node_service.get();
        node_client->SetConnectionLostCallback([node_service_ptr]() {
            spdlog::warn("Central Server connection lost - clearing pending P2P jobs");
            if (node_service_ptr) {
                node_service_ptr->ClearAllPendingJobs();
            }
        });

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

        daemon_service->SetEndDaemon([](bool again) {
            g_start_again = again;
            g_shutdown = true;
        });

        // The owner's check of the devices, in programs of their own
        std::error_code no_temp;
        cyxwiz::servernode::DeviceCheck device_check(
            program, user_dir.empty() ? std::filesystem::temp_directory_path(no_temp) : user_dir / "logs",
            [&] {
                LoadDeviceEvidence(devices);
                daemon_service->GoOn();
            },
            [&] { node_client->BeatNow(); });
        daemon_service->SetDeviceCheck(device_check);

        // The machine in its owner's account
        cyxwiz::servernode::MachineAccount machine_account(*node_client, node_memory, node_config.node_name,
                                                           [&] { return daemon_service->FindDevices(); });
        daemon_service->SetMachineAccount(machine_account);

        // What was lent before counts again before the first job can come
        daemon_service->GoOn();

        // Create gRPC server for NodeService
        grpc::ServerBuilder node_service_builder;
        cyxwiz::servernode::core::ListenExclusively(node_service_builder,
            daemon_config.node_service_address,
            server_credentials
        );
        node_service_builder.RegisterService(node_service.get());
        auto node_grpc_server = node_service_builder.BuildAndStart();

        if (!node_grpc_server) {
            spdlog::error("Failed to start NodeService gRPC server on {}; is the port in use "
                          "(another cyxwiz-server-daemon already running)?",
                          daemon_config.node_service_address);
            cyxwiz::Shutdown();
            return 1;
        }
        spdlog::info("NodeService started on {}", daemon_config.node_service_address);
        // The central server knows the P2P port only, and sends its jobs 3 above it
        if (const int expected = cyxwiz::servernode::core::PortOf(daemon_config.p2p_address) + 3;
            cyxwiz::servernode::core::PortOf(daemon_config.node_service_address) != expected) {
            spdlog::warn("network.node_service_address: the central server sends jobs to port {}, 3 above "
                         "network.p2p_address; none it assigns will arrive at {}",
                         expected, daemon_config.node_service_address);
        }

        if (!p2p_service->StartServer(daemon_config.p2p_address)) {
            spdlog::error("Failed to start P2P JobExecutionService");
            node_grpc_server->Shutdown();
            cyxwiz::Shutdown();
            return 1;
        }
        spdlog::info("P2P JobExecutionService started on {}", daemon_config.p2p_address);

        // The model services: model deployment, the HTTP API and inference. Off
        // (deployment.enabled) opens none of them.
        cyxwiz::servernode::DeploymentHandler deployment_handler(
            daemon_config.deployment_address,
            deployment_manager
        );
        auto http_server = std::make_unique<cyxwiz::servernode::OpenAIAPIServer>(
            daemon_config.http_address,
            daemon_config.http_port,
            deployment_manager.get()
        );
        auto inference_server = std::make_unique<cyxwiz::servernode::InferenceServer>(
            daemon_config.inference_address,
            deployment_manager.get()
        );
        const auto stop_model_services = [&] {
            inference_server->Stop();
            http_server->Stop();
            deployment_handler.Stop();
        };

        if (node_config.deployment_enabled) {
            const char* failed = !deployment_handler.Start()  ? "deployment handler"
                                 : !http_server->Start()      ? "HTTP REST API server"
                                 : !inference_server->Start() ? "InferenceService"
                                                              : nullptr;
            if (failed) {
                spdlog::error("Failed to start the {}", failed);
                stop_model_services();
                p2p_service->StopServer();
                node_grpc_server->Shutdown();
                cyxwiz::Shutdown();
                return 1;
            }
        }

        // For the window, the terminal and the commands
        if (!daemon_service->Start(daemon_config.ipc_address)) {
            spdlog::error("Failed to start IPC daemon service");
            stop_model_services();
            p2p_service->StopServer();
            node_grpc_server->Shutdown();
            cyxwiz::Shutdown();
            return 1;
        }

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
        spdlog::info("  Node service:         {}", daemon_config.node_service_address);
        if (node_config.deployment_enabled) {
            spdlog::info("  Deployment endpoint:  {}", daemon_config.deployment_address);
            spdlog::info("  HTTP REST API:        http://{}:{}", daemon_config.http_address, daemon_config.http_port);
            spdlog::info("  Inference gRPC:       {}", daemon_config.inference_address);
        } else {
            spdlog::info("  Model services:       off (deployment.enabled)");
        }
        if (node_config.training_enabled) {
            spdlog::info("  Training jobs:        up to {} at once", cyxwiz::servernode::JobLimits().max_concurrent_jobs.load());
        } else {
            spdlog::info("  Training jobs:        off (training.enabled)");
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
        spdlog::info("  TLS encryption:       {}", tls_manager.IsEnabled() ? "ENABLED" : "DISABLED");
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
                group_worker = std::make_unique<cyxwiz::servernode::GroupWorker>(std::move(group_options));
                group_worker->Start();
            }
        }

        // Online by itself, when it was before this start
        node_client->StartHeartbeat();
        machine_account.Start();

        spdlog::info("Press Ctrl+C to shutdown");

        // Main loop - wait for shutdown signal
        while (!g_shutdown) std::this_thread::sleep_for(std::chrono::milliseconds(100));

        spdlog::info("Shutting down gracefully...");
        daemon_service->NodeEnds();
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
        stop_model_services();
        // With a limit: it waits for every connection to close, and an idle one can stay open
        spdlog::info("Stopping NodeService gRPC server...");
        node_grpc_server->Shutdown(std::chrono::system_clock::now() + std::chrono::seconds(2));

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
