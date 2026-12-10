// Measured machine capability (TOFIX118 P3 S2): verified routes joined with
// their training benchmarks, the compute score and the environment
// fingerprint.
#include "../src/core/machine_capability.h"
#include "../src/core/sha256_digest.h"

#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void Check(bool condition, const std::string& what) {
    std::cout << (condition ? "  ok   " : "  FAIL ") << what << "\n";
    if (!condition) ++g_failures;
}

cyxwiz::RouteQualificationRecord Route(cyxwiz::DeviceType type, int id, const std::string& fingerprint,
                                       bool certified) {
    cyxwiz::RouteQualificationRecord route;
    route.type = type;
    route.device_id = id;
    route.physical_fingerprint = fingerprint;
    route.driver_version = "1.0";
    route.runtime_version = "3.10.0";
    route.certified = certified;
    return route;
}

cyxwiz::TrainingBenchmarkResult Bench(const std::string& backend, int id, const std::string& fingerprint,
                                      double tokens_per_second, bool ok = true) {
    cyxwiz::TrainingBenchmarkResult result;
    result.ok = ok;
    result.backend = backend;
    result.device_id = id;
    result.physical_fingerprint = fingerprint;
    result.build = "1.2.3";
    result.tokens_per_second = tokens_per_second;
    return result;
}

}  // namespace

int main() {
    cyxwiz::RouteQualificationSnapshot snapshot;
    snapshot.matrix_id = "matrix";
    snapshot.compute_contract_id = "contract";
    snapshot.routes = {Route(cyxwiz::DeviceType::CUDA, 0, "uuid:gpu", true),
                       Route(cyxwiz::DeviceType::OPENCL, 0, "uuid:gpu", true),
                       Route(cyxwiz::DeviceType::OPENCL, 1, "uuid:igpu", false),
                       Route(cyxwiz::DeviceType::CPU, 0, "", true)};

    std::cout << "compute score\n";
    auto capability = cyxwiz::BuildMachineCapability(
        snapshot,
        {Bench("arrayfire_cuda", 0, "uuid:gpu", 20000.0), Bench("arrayfire_opencl", 0, "uuid:gpu", 15000.0),
         Bench("arrayfire_opencl", 1, "uuid:igpu", 90000.0), Bench("arrayfire_cpu", 0, "", 0.0, false)},
        "1.2.3");
    Check(capability.routes.size() == 4, "every verified route is listed");
    Check(capability.compute_score == 20000.0 && capability.compute_score_route == "arrayfire_cuda:0",
          "score is the fastest current benchmark on a certified route");
    Check(capability.routes[2].benchmark && capability.routes[2].benchmark_current,
          "an uncertified route keeps its benchmark but does not score");
    Check(capability.routes[3].benchmark && !capability.routes[3].benchmark->ok,
          "a failed benchmark is reported, not scored");

    std::cout << "staleness\n";
    auto other_build = cyxwiz::BuildMachineCapability(snapshot, {Bench("arrayfire_cuda", 0, "uuid:gpu", 20000.0)},
                                                      "1.2.4");
    Check(!other_build.routes[0].benchmark_current && other_build.compute_score == 0.0,
          "a benchmark from another build is not current");
    auto swapped = cyxwiz::BuildMachineCapability(snapshot, {Bench("arrayfire_cuda", 0, "uuid:other", 20000.0)},
                                                  "1.2.3");
    Check(!swapped.routes[0].benchmark_current && swapped.compute_score == 0.0,
          "a benchmark from another physical device is not current");
    auto old_benchmark = Bench("arrayfire_cuda", 0, "uuid:gpu", 20000.0);
    old_benchmark.benchmark_id = "cyxwiz-causal-lm-train-v0";
    Check(!cyxwiz::BuildMachineCapability(snapshot, {old_benchmark}, "1.2.3").routes[0].benchmark_current,
          "another benchmark version is not current");
    auto none = cyxwiz::BuildMachineCapability(snapshot, {}, "1.2.3");
    Check(!none.routes[0].benchmark && none.compute_score == 0.0, "no benchmark: score 0");

    std::cout << "environment fingerprint\n";
    Check(capability.environment.fingerprint.size() == 64, "fingerprint is SHA-256 hex");
    Check(none.environment.fingerprint == capability.environment.fingerprint,
          "benchmarks do not change the fingerprint");
    Check(other_build.environment.fingerprint != capability.environment.fingerprint,
          "another build changes the fingerprint");
    auto new_driver = snapshot;
    new_driver.routes[0].driver_version = "2.0";
    Check(cyxwiz::BuildMachineCapability(new_driver, {}, "1.2.3").environment.fingerprint !=
              capability.environment.fingerprint,
          "a driver update changes the fingerprint");
    Check(capability.environment.cyxwiz_build == "1.2.3" && capability.environment.route_matrix_id == "matrix" &&
              !capability.environment.os.empty(),
          "environment names build, OS and route matrix");

    // Verify's provider checks on a GPU route (the compute path standard):
    // the module checked and the result are part of the environment
    std::cout << "provider checks in the fingerprint\n";
    {
        // A machine with no provider evidence keeps the fingerprint it had
        // before provider checks were added: build|OS|matrix|contract, then
        // per route its name, identity, driver, runtime and verdict
        std::string identity = "1.2.3|" + capability.environment.os + "|matrix|contract";
        identity += "|arrayfire_cuda:0,uuid:gpu,1.0,3.10.0,certified";
        identity += "|arrayfire_opencl:0,uuid:gpu,1.0,3.10.0,certified";
        identity += "|arrayfire_opencl:1,uuid:igpu,1.0,3.10.0,not_certified";
        identity += "|arrayfire_cpu:0,,1.0,3.10.0,certified";
        cyxwiz::Sha256Hasher hasher;
        std::string expected;
        std::string error;
        Check(hasher.Update(identity, error) && hasher.Finish(expected, error), "reference digest computed");
        Check(capability.environment.fingerprint == expected,
              "without provider evidence the fingerprint is the one it was before");
    }
    cyxwiz::ComputePathEvidence checked;
    checked.family = "recurrent";
    checked.provider_id = "cyxwiz.nvidia-cublas-cell";
    checked.status = "shipped";
    checked.result = cyxwiz::ComputePathEvidenceResult::Verified;
    checked.module_file = "cyxwiz_provider_nvidia.dll";
    checked.module_version = "0.8.0";
    checked.module_abi = 4;
    checked.module_sha256 = std::string(64, 'a');
    checked.check_ms = 120.0;
    auto with_checks = snapshot;
    with_checks.routes[0].compute_paths = {checked};
    const auto fingerprint_of = [](const cyxwiz::RouteQualificationSnapshot& s) {
        return cyxwiz::BuildMachineCapability(s, {}, "1.2.3").environment.fingerprint;
    };
    const std::string checked_fingerprint = fingerprint_of(with_checks);
    Check(checked_fingerprint.size() == 64 && checked_fingerprint != capability.environment.fingerprint,
          "a provider check on a route changes the fingerprint");
    Check(cyxwiz::BuildMachineCapability(with_checks, {}, "1.2.3").routes[0].route.compute_paths.size() == 1,
          "the route's capability carries its provider checks");
    auto other_module = with_checks;
    other_module.routes[0].compute_paths[0].module_sha256 = std::string(64, 'b');
    Check(fingerprint_of(other_module) != checked_fingerprint, "another provider module hash changes the fingerprint");
    auto other_version = with_checks;
    other_version.routes[0].compute_paths[0].module_version = "0.9.0";
    Check(fingerprint_of(other_version) != checked_fingerprint, "another provider module version changes the fingerprint");
    auto failed = with_checks;
    failed.routes[0].compute_paths[0].result = cyxwiz::ComputePathEvidenceResult::Failed;
    failed.routes[0].compute_paths[0].reason = "provider_failed_verification";
    Check(fingerprint_of(failed) != checked_fingerprint, "another check result changes the fingerprint");
    auto timed_out = failed;
    timed_out.routes[0].compute_paths[0].result = cyxwiz::ComputePathEvidenceResult::TimedOut;
    Check(fingerprint_of(timed_out) != fingerprint_of(failed), "each result is its own fingerprint");
    auto measured_again = with_checks;
    measured_again.routes[0].compute_paths[0].check_ms = 95.0;
    measured_again.routes[0].compute_paths[0].largest_difference = 1e-6;
    measured_again.routes[0].compute_paths[0].detail = "checked again";
    Check(fingerprint_of(measured_again) == checked_fingerprint,
          "the check's time, difference and wording do not change the fingerprint");
    Check(fingerprint_of(with_checks) == checked_fingerprint, "the fingerprint is stable");

    std::cout << (g_failures == 0 ? "PASS" : "FAILED") << " (" << g_failures << " failures)\n";
    return g_failures == 0 ? 0 : 1;
}
