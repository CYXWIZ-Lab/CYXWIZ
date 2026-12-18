#include "node_doctor.h"
#include "common/server_address.h"

#include "node_data_dir.h"

#include <grpcpp/grpcpp.h>

#include "core/compute_runtime_config.h"
#include "core/compute_runtime_paths.h"
#include "core/execution_device_preferences.h"

#include <cyxwiz/cyxwiz.h>
#include <spdlog/fmt/fmt.h>

#include <algorithm>
#include <chrono>
#include <fstream>

namespace cyxwiz::servernode {
namespace {

std::string RouteName(const RouteQualificationRecord& route) {
    return ExecutionDeviceSelectionBackendName(route.type) + ":" + std::to_string(route.device_id);
}

std::string Gigabytes(std::uint64_t bytes) {
    return fmt::format("{:.1f} GB", static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
}

// One of Verify's provider checks: "arrayfire_cuda:0 recurrent: <provider>
// verified", and when not verified " - <reason> at <step>: <what it found>".
// `applied` is what the check means for the module this node loads: one made
// with another module, or on a route whose evidence is not current, is no
// verdict on this node and never reads as verified.
DoctorCheck ProviderCheck(const RouteQualificationRecord& route, const ComputePathEvidence& path,
                          const ComputePathEvidenceApplied* applied) {
    std::string result = ComputePathEvidenceResultName(path.result);
    std::replace(result.begin(), result.end(), '_', ' ');
    std::string detail = RouteName(route) + " " + path.family + ": " + path.provider_id + " " + result;
    if (applied && applied->use == ComputePathEvidenceUse::OtherModule) {
        return {"Provider check", DoctorStatus::Warn,
                detail + " with another provider module than this node loads (" + applied->why +
                    "); not verified for this node's module"};
    }
    if (applied && applied->use == ComputePathEvidenceUse::StaleRoute) {
        return {"Provider check", DoctorStatus::Warn,
                detail + ", but the route's evidence is not current (" + applied->why + ")"};
    }
    if (path.result == ComputePathEvidenceResult::Verified) return {"Provider check", DoctorStatus::Ok, detail};
    std::string why = path.reason;
    if (!path.stage.empty()) why += (why.empty() ? "at " : " at ") + path.stage;
    if (!path.detail.empty()) why += (why.empty() ? "" : ": ") + path.detail;
    if (!why.empty()) detail += " - " + why;
    return {"Provider check", DoctorStatus::Warn, detail};
}

const ComputePathEvidenceApplied* AppliedTo(const std::vector<ComputePathEvidenceApplied>& applied,
                                            const RouteQualificationRecord& route, const ComputePathEvidence& path) {
    for (const auto& entry : applied) {
        if (entry.type == route.type && entry.device_id == route.device_id && entry.family == path.family &&
            entry.provider_id == path.provider_id) {
            return &entry;
        }
    }
    return nullptr;
}

}  // namespace

std::vector<DoctorCheck> EvaluateNodeReadiness(const DoctorFacts& facts) {
    std::vector<DoctorCheck> checks;
    const auto& routes = facts.capability.routes;
    size_t certified = 0;
    for (const auto& entry : routes) certified += entry.route.certified ? 1 : 0;
    std::string outdated;
    for (const auto& [name, reason] : facts.outdated_routes) {
        outdated += (outdated.empty() ? "" : "; ") + name + ": " + reason;
    }

    if (!facts.route_evidence_loaded) {
        checks.push_back({"Verified routes", DoctorStatus::Fail,
                          facts.route_evidence_message +
                              " - verify this machine's devices: cyxwiz-server-daemon --verify-devices; "
                              "training jobs are refused until then"});
    } else if (certified == 0) {
        checks.push_back({"Verified routes", DoctorStatus::Fail,
                          "no route passed verification; training jobs are refused"});
    } else if (!outdated.empty()) {
        checks.push_back({"Verified routes",
                          facts.outdated_routes.size() >= certified ? DoctorStatus::Fail : DoctorStatus::Warn,
                          outdated + " - run cyxwiz-server-daemon --verify-devices; training on it is refused until then"});
    } else {
        std::string names;
        for (const auto& entry : routes) {
            if (!entry.route.certified) continue;
            names += (names.empty() ? "" : ", ") + RouteName(entry.route);
        }
        checks.push_back({"Verified routes", DoctorStatus::Ok, std::to_string(certified) + " (" + names + ")"});
    }

    if (certified > 0) {
        std::string failed;
        for (const auto& entry : routes) {
            if (entry.route.certified && entry.benchmark && entry.benchmark_current && !entry.benchmark->ok) {
                failed += (failed.empty() ? "" : "; ") + RouteName(entry.route) + ": " + entry.benchmark->error;
            }
        }
        if (facts.capability.compute_score <= 0.0) {
            checks.push_back({"Training benchmark", DoctorStatus::Warn,
                              "no current measurement; the node reports compute score 0 - run "
                              "cyxwiz-server-daemon --benchmark" +
                                  (failed.empty() ? std::string{} : " (failed: " + failed + ")")});
        } else {
            checks.push_back({"Training benchmark", failed.empty() ? DoctorStatus::Ok : DoctorStatus::Warn,
                              fmt::format("{:.0f} tokens/s on {}", facts.capability.compute_score,
                                          facts.capability.compute_score_route) +
                                  (failed.empty() ? std::string{} : "; failed on " + failed)});
        }
    }

    // Verify's provider checks, one line each (GPU routes only). Never a
    // failure: a provider left out on a device leaves the work to ArrayFire
    for (const auto& entry : routes) {
        for (const auto& path : entry.route.compute_paths) {
            checks.push_back(ProviderCheck(entry.route, path, AppliedTo(facts.provider_checks, entry.route, path)));
        }
    }

    if (!facts.preferred_route) {
        checks.push_back({"Compute preference", DoctorStatus::Warn,
                          facts.preference_file_loaded
                              ? "no preferred route saved; jobs use the default device"
                              : "no machine compute preference; jobs use the default device"});
    } else {
        const auto& [backend, device_id] = *facts.preferred_route;
        bool verified = false;
        for (const auto& entry : routes) {
            verified = verified || (entry.route.certified &&
                                    ExecutionDeviceSelectionBackendName(entry.route.type) == backend &&
                                    entry.route.device_id == device_id);
        }
        const std::string name = backend + ":" + std::to_string(device_id);
        verified = verified && !facts.outdated_routes.contains(name);
        checks.push_back(verified ? DoctorCheck{"Compute preference", DoctorStatus::Ok, name}
                                  : DoctorCheck{"Compute preference", DoctorStatus::Fail,
                                                name + " is not a currently verified route; jobs would be refused"});
    }

    if (!facts.data_dir_writable) {
        checks.push_back({"Job data folder", DoctorStatus::Fail,
                          facts.data_dir.string() + " is not writable: " + facts.data_dir_error});
    } else if (facts.data_dir_free_bytes < kDoctorMinimumFreeBytes) {
        checks.push_back({"Job data folder", DoctorStatus::Warn,
                          facts.data_dir.string() + " has " + Gigabytes(facts.data_dir_free_bytes) +
                              " free; remote datasets may not fit (set CYXWIZ_NODE_DATA_DIR to a data drive)"});
    } else {
        checks.push_back({"Job data folder", DoctorStatus::Ok,
                          facts.data_dir.string() + " (" + Gigabytes(facts.data_dir_free_bytes) + " free)"});
    }

    checks.push_back(facts.central_server_reachable
                         ? DoctorCheck{"Central server", DoctorStatus::Ok, facts.central_server + " reachable"}
                         : DoctorCheck{"Central server", DoctorStatus::Warn,
                                       facts.central_server + " not reachable; direct Engine (P2P) jobs still work"});

    if (facts.tls_enabled && !facts.tls_files_present && !facts.tls_auto) {
        checks.push_back({"TLS", DoctorStatus::Fail, "enabled but the certificate or key file is missing"});
    } else {
        checks.push_back({"TLS", DoctorStatus::Ok,
                          facts.tls_enabled ? (facts.tls_files_present ? "certificate present" : "auto-generated")
                                            : "off"});
    }

    checks.push_back({"Environment", DoctorStatus::Ok,
                      "build " + facts.build + ", " + facts.capability.environment.os + ", fingerprint " +
                          facts.capability.environment.fingerprint.substr(0, 16)});
    return checks;
}

bool NodeIsReady(const std::vector<DoctorCheck>& checks) {
    for (const auto& check : checks) {
        if (check.status == DoctorStatus::Fail) return false;
    }
    return true;
}

DoctorFacts GatherDoctorFacts(const DoctorOptions& options) {
    DoctorFacts facts;
    facts.build = GetVersionString();

    const auto qualification = LoadAndInstallRouteQualificationSnapshot(GetRouteQualificationCachePath());
    facts.route_evidence_loaded = qualification.loaded;
    facts.route_evidence_message = qualification.message;
    facts.capability = DetectMachineCapability();
    const auto devices = Device::GetAvailableDevices();
    if (const auto snapshot = GetRouteQualificationSnapshot()) {
        facts.provider_checks = ApplyComputePathEvidence(*snapshot, devices).entries;
    }
    // A verified route whose device no longer matches its evidence (a new
    // driver, another card): jobs on it are refused until it is verified again.
    for (const auto& entry : facts.capability.routes) {
        if (!entry.route.certified) continue;
        std::string reason = "the device was not found";
        for (const auto& device : devices) {
            if (device.type != entry.route.type || device.device_id != entry.route.device_id) continue;
            const auto decision = EvaluateRouteQualification(device);
            reason = decision.qualified ? std::string{} : decision.message;
        }
        if (!reason.empty()) facts.outdated_routes[RouteName(entry.route)] = reason;
    }

    const auto preference = LoadComputeRuntimeConfig(GetComputeRuntimeConfigPath());
    facts.preference_file_loaded = preference.loaded;
    if (preference.loaded && preference.config.preferred_route) {
        facts.preferred_route = std::make_pair(ExecutionDeviceSelectionBackendName(preference.config.preferred_route->type),
                                               preference.config.preferred_route->last_device_id);
    }

    facts.data_dir = NodeDataRoot();
    std::error_code ec;
    std::filesystem::create_directories(facts.data_dir, ec);
    const auto probe = facts.data_dir / ".doctor-write-probe";
    {
        std::ofstream out(probe, std::ios::binary | std::ios::trunc);
        facts.data_dir_writable = static_cast<bool>(out << "ok");
    }
    if (!facts.data_dir_writable) facts.data_dir_error = ec ? ec.message() : "cannot create a file";
    std::filesystem::remove(probe, ec);
    const auto space = std::filesystem::space(facts.data_dir, ec);
    if (!ec) facts.data_dir_free_bytes = space.available;

    facts.central_server = options.central_server;
    if (!options.central_server.empty()) {
        auto channel = cyxwiz::protocol::CreateServerChannel(options.central_server);
        facts.central_server_reachable =
            channel->WaitForConnected(std::chrono::system_clock::now() + std::chrono::seconds(3));
    }

    facts.tls_enabled = options.tls_enabled;
    facts.tls_auto = options.tls_auto;
    facts.tls_files_present = !options.tls_cert_path.empty() && !options.tls_key_path.empty() &&
                              std::filesystem::exists(options.tls_cert_path, ec) &&
                              std::filesystem::exists(options.tls_key_path, ec);
    return facts;
}

}  // namespace cyxwiz::servernode
