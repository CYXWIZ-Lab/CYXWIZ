#include "../src/core/compute_device_presentation.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

int g_checks = 0;

void Check(bool condition, const std::string& message) {
    ++g_checks;
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

void CheckEq(const std::string& got, const std::string& want, const std::string& message) {
    Check(got == want, message + "\n  got:  " + got + "\n  want: " + want);
}

cyxwiz::RouteQualificationRecord Record(cyxwiz::DeviceType type, int id,
                                        std::string name, double median_ms) {
    cyxwiz::RouteQualificationRecord r;
    r.type = type;
    r.device_id = id;
    r.display_name = std::move(name);
    r.operation_count = cyxwiz::kRouteQualificationOperationCount;
    r.pass_count = r.operation_count;
    r.certified = true;
    if (median_ms > 0.0) {
        r.benchmark_id = cyxwiz::kRoutePerformanceBenchmarkId;
        r.benchmark_sample_count = 5;
        r.benchmark_iterations_per_sample = 3;
        r.benchmark_median_iteration_ms = median_ms;
    }
    return r;
}

cyxwiz::ComputeRouteInput Input(cyxwiz::RouteQualificationRecord record,
                                std::string pack) {
    cyxwiz::ComputeRouteInput input;
    input.type = record.type;
    input.device_id = record.device_id;
    input.evidence = std::move(record);
    input.pack_label = std::move(pack);
    return input;
}

const cyxwiz::ComputeDeviceCard* Find(
    const std::vector<cyxwiz::ComputeDeviceCard>& cards, const std::string& title) {
    for (const auto& card : cards) {
        if (card.title == title) return &card;
    }
    return nullptr;
}

bool HasDetail(const cyxwiz::ComputeRouteView& view, const std::string& key) {
    return std::any_of(view.details.begin(), view.details.end(),
                       [&](const cyxwiz::ComputeDetail& d) { return d.first == key; });
}

// The dev box results from 2026-09-25 (tofix119).
void TestGroupsRoutesByPhysicalDevice() {
    using cyxwiz::DeviceType;
    auto cpu = Record(DeviceType::CPU, 0, "Intel", 6.84);
    auto cuda = Record(DeviceType::CUDA, 0, "NVIDIA_GeForce_GTX_1050_Ti", 0.455);
    cuda.physical_fingerprint = "uuid:5cfa";
    auto ocl_gtx = Record(DeviceType::OPENCL, 0, "NVIDIA_GeForce_GTX_1050_Ti", 0.92);
    auto ocl_uhd = Record(DeviceType::OPENCL, 1, "Intel(R)_UHD_Graphics_630", 12.0);
    ocl_uhd.device_kind = cyxwiz::DeviceKind::GPU;
    ocl_uhd.device_kind_known = true;
    auto ocl_cpu = Record(DeviceType::OPENCL, 2,
                          "Intel(R)_Core(TM)_i7-8750H_CPU_@ 2.20GHz", 8.33);
    ocl_cpu.device_kind = cyxwiz::DeviceKind::CPU;
    ocl_cpu.device_kind_known = true;
    auto oneapi = Record(DeviceType::ONEAPI, 0, "", 0.0);
    oneapi.certified = false;
    oneapi.pass_count = 3;
    oneapi.crash_count = 1;
    oneapi.not_run_count = oneapi.operation_count - 4;
    oneapi.failure.category = cyxwiz::RouteFailureCategory::ChildProcessCrash;
    oneapi.failure.stage = cyxwiz::RouteFailureStage::Operation;
    oneapi.failure.operation = "randu";
    oneapi.failure.probe_stage = "create_begin";
    oneapi.failure.error_code = -1073741819;
    oneapi.failure.observed_fact = "Operation 'randu' terminated its isolated child process";

    const auto cards = cyxwiz::BuildComputeDeviceCards(
        {Input(cpu, "Engine base"), Input(cuda, "CUDA pack"),
         Input(ocl_gtx, "OpenCL pack"), Input(ocl_uhd, "OpenCL pack"),
         Input(ocl_cpu, "OpenCL pack"), Input(oneapi, "oneAPI pack")},
        cyxwiz::ComputeFastestRoute{DeviceType::CUDA, 0, 0.455});

    Check(cards.size() == 4, "GTX, UHD, unnamed oneAPI and CPU cards");
    const auto* gtx = Find(cards, "NVIDIA GeForce GTX 1050 Ti");
    Check(gtx && gtx->routes.size() == 2, "CUDA and OpenCL share the GTX card");
    Check(gtx->routes[0].route_label == "CUDA", "CUDA is listed first on the GTX");
    Check(gtx->recommended_route == "CUDA", "fastest verified route recommended");
    Check(gtx->recommendation_reason.find("fastest verified route on this machine") !=
              std::string::npos, "machine-wide fastest is called out");

    const auto* host = Find(cards, "Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz");
    Check(host && host->routes.size() == 2, "native CPU and OpenCL CPU share a card");
    Check(host->routes[0].type == DeviceType::CPU, "native CPU route first");
    Check(host->recommended_route == "CPU", "faster native CPU route recommended");
    Check(cards.back().title == host->title, "CPU card is listed last");

    const auto* unnamed = Find(cards, "oneAPI device 0");
    Check(unnamed != nullptr, "unnamed oneAPI route keeps its own card");
    const auto& crash = unnamed->routes.front();
    Check(crash.status == cyxwiz::ComputeRouteStatus::NotSupported,
          "a crash means not supported on this device");
    Check(crash.summary.find("randu") != std::string::npos, "summary names the operation");
    Check(HasDetail(crash, "Error code") && HasDetail(crash, "Probe stage") &&
              HasDetail(crash, "Operations") && HasDetail(crash, "Observed"),
          "failure facts are kept in Details");
    Check(unnamed->recommended_route.empty(), "nothing recommended without a verified route");
}

void TestOpenClPreferredOverOneApiOnIntelGpu() {
    using cyxwiz::DeviceType;
    auto ocl = Record(DeviceType::OPENCL, 0, "Intel(R) Iris(R) Xe Graphics", 9.0);
    auto oneapi = Record(DeviceType::ONEAPI, 0, "Intel(R) Iris(R) Xe Graphics", 4.0);
    const auto cards = cyxwiz::BuildComputeDeviceCards(
        {Input(oneapi, "oneAPI pack"), Input(ocl, "OpenCL pack")});
    Check(cards.size() == 1, "same Intel GPU forms one card");
    Check(cards.front().recommended_route == "OpenCL",
          "OpenCL preferred on Intel GPUs even when oneAPI measured faster");
    Check(cards.front().recommendation_reason.find(cyxwiz::kOneApiLeftOut) != std::string::npos,
          "reason says why oneAPI is left out");
    const auto alone = cyxwiz::BuildComputeDeviceCards({Input(oneapi, "oneAPI pack")});
    Check(alone.front().recommended_route.empty() &&
              alone.front().recommendation_reason.find("verify OpenCL") != std::string::npos &&
              alone.front().recommendation_reason.find(cyxwiz::kOneApiLeftOut) != std::string::npos,
          "oneAPI is not recommended even as the only verified route");
}

void TestEnumeratedUnverifiedRouteCanBeVerified() {
    cyxwiz::ComputeRouteInput input;
    input.type = cyxwiz::DeviceType::OPENCL;
    input.device_id = 1;
    cyxwiz::DeviceInfo device;
    device.type = input.type;
    device.device_id = 1;
    device.name = "Intel(R) UHD Graphics 630";
    device.name_known = true;
    device.kind = cyxwiz::DeviceKind::GPU;
    device.device_selectable = true;
    input.device = device;
    cyxwiz::ComputeRouteSelectionState selection;
    selection.saved = true;
    input.selection = selection;
    const auto cards = cyxwiz::BuildComputeDeviceCards({input});
    const auto& route = cards.front().routes.front();
    Check(route.status == cyxwiz::ComputeRouteStatus::NotVerifiedYet, "no evidence yet");
    Check(route.can_verify && route.verify_label == "Verify", "offers a single-route Verify");
    Check(route.selectable, "enumerated selectable route");
    Check(std::find(route.badges.begin(), route.badges.end(), "Saved") != route.badges.end(),
          "selection badges are kept");
    Check(HasDetail(route, "PCI") && HasDetail(route, "Memory") &&
              HasDetail(route, "Selectable"),
          "device identity facts are kept in Details");
}

void TestInstallerInputsAreReadOnly() {
    cyxwiz::RouteQualificationSnapshot snapshot;
    snapshot.routes.push_back(Record(cyxwiz::DeviceType::CUDA, 0, "GPU", 1.0));
    const auto inputs = cyxwiz::ComputeRouteInputsFromEvidence(snapshot);
    const auto cards = cyxwiz::BuildComputeDeviceCards(inputs);
    Check(!cards.front().routes.front().can_verify,
          "the installer shows results but verifies in the Engine");
    Check(cards.front().routes.front().pack_label == "CUDA pack", "pack label from evidence");
}


// ---- The GPU provider line (compute path standard, Verify's provider checks)

// This machine's evidence after Verify (2026-12-03): a GeForce GTX 1050 Ti on
// CUDA and OpenCL, both providers verified. As the Engine saved it.
const char* kRealEvidence = R"json({"base_pack_id":null,"captured_at":"2026-12-03T23:14:14Z","compute_contract_id":"cyxwiz-arrayfire-training-v1","matrix_id":"cyxwiz-route-qualification-v1","operation_manifest_id":"arrayfire-route-ops-v3","pack_id":"local-arrayfire-installation","report_sha256":null,"runtime_generation":null,"runtime_set_id":null,"schema":1,"routes":[
{"backend":"cuda","benchmark_id":null,"benchmark_iterations_per_sample":null,"benchmark_median_iteration_ms":null,"benchmark_message":null,"benchmark_sample_count":null,"certified":true,"crash_count":0,"device_id":0,"device_kind":"gpu","display_name":"NVIDIA GeForce GTX 1050 Ti","driver_version":null,"failure_count":0,"identity_source":"device_inventory_stable_identity","not_run_count":0,"operation_count":23,"pack_id":null,"pass_count":23,"physical_fingerprint":"uuid:5cfa5851166df8752c8d2b640a86b2ea","provider":"NVIDIA CUDA","runtime_version":"3.10.0","timeout_count":0,"unavailable_count":0,"compute_paths":[
{"check_ms":3423.6225,"detail":null,"family":"device_probe","largest_difference":0.0,"module_abi":4,"module_file":"cyxwiz-nvidia-provider.dll","module_sha256":"88c2abbf8c1d3bf72050ed31c33c98f0d3f72eb38bc7ffb35926972997369449","module_version":"cyxwiz.nvidia-cublas-cell 0.8.0-conv2d / CUDA runtime 12060 / cuBLAS 120600 / devices 1 / sm_61","provider_id":"cyxwiz.nvidia-cublas-cell","reason":null,"result":"verified","stage":null,"status":"shipped"},
{"check_ms":1159.6361,"detail":null,"family":"recurrent","largest_difference":6.385262279513092e-07,"module_abi":4,"module_file":"cyxwiz-nvidia-provider.dll","module_sha256":"88c2abbf8c1d3bf72050ed31c33c98f0d3f72eb38bc7ffb35926972997369449","module_version":"cyxwiz.nvidia-cublas-cell 0.8.0-conv2d / CUDA runtime 12060 / cuBLAS 120600 / devices 1 / sm_61","provider_id":"cyxwiz.nvidia-cublas-cell","reason":null,"result":"verified","stage":null,"status":"shipped"},
{"check_ms":4260.4088,"detail":null,"family":"fused_attention","largest_difference":1.1523233142662236e-06,"module_abi":4,"module_file":"cyxwiz-nvidia-provider.dll","module_sha256":"88c2abbf8c1d3bf72050ed31c33c98f0d3f72eb38bc7ffb35926972997369449","module_version":"cyxwiz.nvidia-cublas-cell 0.8.0-conv2d / CUDA runtime 12060 / cuBLAS 120600 / devices 1 / sm_61","provider_id":"cyxwiz.nvidia-cublas-cell","reason":null,"result":"verified","stage":null,"status":"shipped"},
{"check_ms":84.3645,"detail":null,"family":"convolution_2d","largest_difference":2.811440482296992e-07,"module_abi":4,"module_file":"cyxwiz-nvidia-provider.dll","module_sha256":"88c2abbf8c1d3bf72050ed31c33c98f0d3f72eb38bc7ffb35926972997369449","module_version":"cyxwiz.nvidia-cublas-cell 0.8.0-conv2d / CUDA runtime 12060 / cuBLAS 120600 / devices 1 / sm_61","provider_id":"cyxwiz.nvidia-cublas-cell","reason":null,"result":"verified","stage":null,"status":"shipped"},
{"check_ms":4.073,"detail":null,"family":"fused_mlp","largest_difference":2.0618741328346504e-07,"module_abi":4,"module_file":"cyxwiz-nvidia-provider.dll","module_sha256":"88c2abbf8c1d3bf72050ed31c33c98f0d3f72eb38bc7ffb35926972997369449","module_version":"cyxwiz.nvidia-cublas-cell 0.8.0-conv2d / CUDA runtime 12060 / cuBLAS 120600 / devices 1 / sm_61","provider_id":"cyxwiz.nvidia-cublas-cell","reason":null,"result":"verified","stage":null,"status":"shipped"},
{"check_ms":21.5425,"detail":null,"family":"joint_adam","largest_difference":0.0,"module_abi":4,"module_file":"cyxwiz-nvidia-provider.dll","module_sha256":"88c2abbf8c1d3bf72050ed31c33c98f0d3f72eb38bc7ffb35926972997369449","module_version":"cyxwiz.nvidia-cublas-cell 0.8.0-conv2d / CUDA runtime 12060 / cuBLAS 120600 / devices 1 / sm_61","provider_id":"cyxwiz.nvidia-cublas-cell","reason":null,"result":"verified","stage":null,"status":"shipped"},
{"check_ms":2.1212,"detail":null,"family":"ppo_sample","largest_difference":1.2522059172489737e-07,"module_abi":4,"module_file":"cyxwiz-nvidia-provider.dll","module_sha256":"88c2abbf8c1d3bf72050ed31c33c98f0d3f72eb38bc7ffb35926972997369449","module_version":"cyxwiz.nvidia-cublas-cell 0.8.0-conv2d / CUDA runtime 12060 / cuBLAS 120600 / devices 1 / sm_61","provider_id":"cyxwiz.nvidia-cublas-cell","reason":null,"result":"verified","stage":null,"status":"shipped"},
{"check_ms":6.2559,"detail":null,"family":"ppo_loss","largest_difference":1.943728288555017e-07,"module_abi":4,"module_file":"cyxwiz-nvidia-provider.dll","module_sha256":"88c2abbf8c1d3bf72050ed31c33c98f0d3f72eb38bc7ffb35926972997369449","module_version":"cyxwiz.nvidia-cublas-cell 0.8.0-conv2d / CUDA runtime 12060 / cuBLAS 120600 / devices 1 / sm_61","provider_id":"cyxwiz.nvidia-cublas-cell","reason":null,"result":"verified","stage":null,"status":"shipped"},
{"check_ms":152.387,"detail":null,"family":"ppo_gae","largest_difference":1.31836896664922e-07,"module_abi":4,"module_file":"cyxwiz-nvidia-provider.dll","module_sha256":"88c2abbf8c1d3bf72050ed31c33c98f0d3f72eb38bc7ffb35926972997369449","module_version":"cyxwiz.nvidia-cublas-cell 0.8.0-conv2d / CUDA runtime 12060 / cuBLAS 120600 / devices 1 / sm_61","provider_id":"cyxwiz.nvidia-cublas-cell","reason":null,"result":"verified","stage":null,"status":"shipped"}
]},
{"backend":"opencl","benchmark_id":null,"benchmark_iterations_per_sample":null,"benchmark_median_iteration_ms":null,"benchmark_message":null,"benchmark_sample_count":null,"certified":true,"crash_count":0,"device_id":0,"device_kind":"gpu","display_name":"NVIDIA GeForce GTX 1050 Ti","driver_version":"581.57","failure_count":0,"identity_source":"device_inventory_stable_identity","not_run_count":0,"operation_count":23,"pack_id":null,"pass_count":23,"physical_fingerprint":"uuid:5cfa5851166df8752c8d2b640a86b2ea","provider":"NVIDIA Corporation","runtime_version":"3.10.0","timeout_count":0,"unavailable_count":0,"compute_paths":[
{"check_ms":1185.7007,"detail":null,"family":"device_probe","largest_difference":0.0,"module_abi":4,"module_file":"cyxwiz-opencl-provider.dll","module_sha256":"3772ea5437fcce3fdcb32b805b07b2de282f946dcd007e0dd17503ae62bad7cd","module_version":"cyxwiz.opencl-cell 0.4.0-retention-floor / OpenCL GPU devices 2 / GEMM built-in tiled kernels / device0 'NVIDIA GeForce GTX 1050 Ti' (NVIDIA Corporation, OpenCL 3.0 CUDA) / device1 'Intel(R) UHD Graphics 630' (Intel(R) Corporation, OpenCL 3.0 NEO)","provider_id":"cyxwiz.opencl-cell","reason":null,"result":"verified","stage":null,"status":"experimental"},
{"check_ms":1031.7928,"detail":null,"family":"recurrent","largest_difference":3.8007513568530316e-07,"module_abi":4,"module_file":"cyxwiz-opencl-provider.dll","module_sha256":"3772ea5437fcce3fdcb32b805b07b2de282f946dcd007e0dd17503ae62bad7cd","module_version":"cyxwiz.opencl-cell 0.4.0-retention-floor / OpenCL GPU devices 2 / GEMM built-in tiled kernels / device0 'NVIDIA GeForce GTX 1050 Ti' (NVIDIA Corporation, OpenCL 3.0 CUDA) / device1 'Intel(R) UHD Graphics 630' (Intel(R) Corporation, OpenCL 3.0 NEO)","provider_id":"cyxwiz.opencl-cell","reason":null,"result":"verified","stage":null,"status":"experimental"},
{"check_ms":6902.0684,"detail":null,"family":"fused_attention","largest_difference":1.20242444841534e-06,"module_abi":4,"module_file":"cyxwiz-opencl-provider.dll","module_sha256":"3772ea5437fcce3fdcb32b805b07b2de282f946dcd007e0dd17503ae62bad7cd","module_version":"cyxwiz.opencl-cell 0.4.0-retention-floor / OpenCL GPU devices 2 / GEMM built-in tiled kernels / device0 'NVIDIA GeForce GTX 1050 Ti' (NVIDIA Corporation, OpenCL 3.0 CUDA) / device1 'Intel(R) UHD Graphics 630' (Intel(R) Corporation, OpenCL 3.0 NEO)","provider_id":"cyxwiz.opencl-cell","reason":null,"result":"verified","stage":null,"status":"experimental"}
]}
]})json";

cyxwiz::RouteQualificationSnapshot RealSnapshot() {
    const auto path = std::filesystem::temp_directory_path() / "cyxwiz_compute_device_presentation_evidence.json";
    {
        std::ofstream out(path, std::ios::binary);
        out << kRealEvidence;
    }
    const auto loaded = cyxwiz::LoadAndInstallRouteQualificationSnapshot(path);
    std::filesystem::remove(path);
    Check(loaded.loaded, "the real evidence loads: " + loaded.message);
    const auto snapshot = cyxwiz::GetRouteQualificationSnapshot();
    Check(snapshot.has_value() && snapshot->routes.size() == 2, "two routes in the real evidence");
    return *snapshot;
}

const cyxwiz::ComputeRouteView* FindRoute(const std::vector<cyxwiz::ComputeDeviceCard>& cards,
                                          cyxwiz::DeviceType type, int id) {
    for (const auto& card : cards)
        for (const auto& route : card.routes)
            if (route.type == type && route.device_id == id) return &route;
    return nullptr;
}

std::string DetailOf(const std::vector<cyxwiz::ComputeDetail>& details, const std::string& key) {
    for (const auto& detail : details)
        if (detail.first == key) return detail.second;
    return {};
}

cyxwiz::DeviceInfo GpuDevice(cyxwiz::DeviceType type, int id, std::string name) {
    cyxwiz::DeviceInfo device;
    device.type = type;
    device.device_id = id;
    device.name = std::move(name);
    device.name_known = true;
    device.kind = cyxwiz::DeviceKind::GPU;
    device.device_selectable = true;
    return device;
}

// The Engine's inputs: every route enumerated, the evidence of the snapshot,
// what the Engine applied (here: every check verified for the loaded module)
std::vector<cyxwiz::ComputeRouteInput> EngineInputs(const cyxwiz::RouteQualificationSnapshot& snapshot) {
    std::vector<cyxwiz::ComputeRouteInput> inputs;
    for (const auto& record : snapshot.routes) {
        cyxwiz::ComputeRouteInput input;
        input.type = record.type;
        input.device_id = record.device_id;
        input.device = GpuDevice(record.type, record.device_id, record.display_name);
        input.evidence = record;
        input.checked_at = snapshot.captured_at;
        input.pack_label = record.type == cyxwiz::DeviceType::CUDA ? "CUDA pack" : "OpenCL pack";
        for (const auto& entry : record.compute_paths) {
            cyxwiz::ComputePathEvidenceApplied applied;
            applied.type = record.type;
            applied.device_id = record.device_id;
            applied.family = entry.family;
            applied.provider_id = entry.provider_id;
            applied.result = entry.result;
            applied.use = cyxwiz::ComputePathEvidenceUse::Verified;
            input.provider_use.push_back(applied);
        }
        cyxwiz::ComputeRouteSelectionState selection;
        selection.training_authorized = true;
        input.selection = selection;
        inputs.push_back(std::move(input));
    }
    // The processor, and the Intel GPU's OpenCL route, not verified yet
    cyxwiz::ComputeRouteInput cpu;
    cpu.type = cyxwiz::DeviceType::CPU;
    cpu.device = GpuDevice(cyxwiz::DeviceType::CPU, 0, "Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz");
    cpu.device->kind = cyxwiz::DeviceKind::CPU;
    cpu.evidence = Record(cyxwiz::DeviceType::CPU, 0, "Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz", 6.84);
    inputs.push_back(std::move(cpu));
    cyxwiz::ComputeRouteInput uhd;
    uhd.type = cyxwiz::DeviceType::OPENCL;
    uhd.device_id = 1;
    uhd.device = GpuDevice(cyxwiz::DeviceType::OPENCL, 1, "Intel(R) UHD Graphics 630");
    inputs.push_back(std::move(uhd));
    // OpenCL on the processor: a processor route, no provider
    cyxwiz::ComputeRouteInput ocl_cpu;
    ocl_cpu.type = cyxwiz::DeviceType::OPENCL;
    ocl_cpu.device_id = 2;
    ocl_cpu.device = GpuDevice(cyxwiz::DeviceType::OPENCL, 2, "Intel(R) Core(TM) i7-8750H CPU @ 2.20GHz");
    ocl_cpu.device->kind = cyxwiz::DeviceKind::CPU;
    inputs.push_back(std::move(ocl_cpu));
    return inputs;
}

cyxwiz::ComputePathEvidence* EntryOf(cyxwiz::ComputeRouteInput& input, const std::string& family) {
    for (auto& entry : input.evidence->compute_paths)
        if (entry.family == family) return &entry;
    return nullptr;
}

void SetUse(cyxwiz::ComputeRouteInput& input, const std::string& family, cyxwiz::ComputePathEvidenceUse use,
            std::string why = {}) {
    for (auto& applied : input.provider_use)
        if (applied.family == family) {
            applied.use = use;
            applied.why = why;
        }
}

void TestRealEvidenceVerifiedProviders() {
    using cyxwiz::DeviceType;
    const auto snapshot = RealSnapshot();
    const auto cards = cyxwiz::BuildComputeDeviceCards(EngineInputs(snapshot));

    const auto* cuda = FindRoute(cards, DeviceType::CUDA, 0);
    Check(cuda && cuda->status == cyxwiz::ComputeRouteStatus::Verified, "CUDA route verified");
    Check(cuda->provider.has_value(), "a GPU route has one provider line");
    const auto& nv = *cuda->provider;
    Check(nv.state == cyxwiz::ComputeProviderState::Verified &&
              nv.status == cyxwiz::ComputeRouteStatus::Verified,
          "the NVIDIA provider is verified");
    CheckEq(nv.name, "NVIDIA provider 0.8.0", "friendly name and short version");
    CheckEq(nv.state_text, "verified", "status word");
    CheckEq(nv.text, "Runs recurrent layers, attention, Conv2D, RL networks, Adam and PPO on this device.",
            "what it runs, never the individual checks");
    Check(nv.badge.empty(), "no badge for a verified provider");
    Check(nv.text.find("Device access") == std::string::npos && nv.text.find("PPO loss") == std::string::npos &&
              nv.text.find("sm_61") == std::string::npos,
          "the surface lists no checks and no runtime facts");
    CheckEq(DetailOf(nv.details, "Provider"), "NVIDIA provider (cyxwiz.nvidia-cublas-cell), shipped", "provider id");
    CheckEq(DetailOf(nv.details, "Result"), "Verified: 9 of 9 checks", "result");
    CheckEq(DetailOf(nv.details, "Module file"), "cyxwiz-nvidia-provider.dll", "module file");
    CheckEq(DetailOf(nv.details, "Version"), "0.8.0-conv2d \xC2\xB7 ABI 4", "version and ABI");
    CheckEq(DetailOf(nv.details, "SHA-256"), "88c2abbf8c1d...97369449", "short SHA-256");
    CheckEq(DetailOf(nv.details, "Built for"),
            "CUDA runtime 12.6 \xC2\xB7 cuBLAS 12.6 \xC2\xB7 1 device \xC2\xB7 sm_61",
            "what it was built for, from Version()");
    CheckEq(DetailOf(nv.details, "Checked at"), "2026-12-03 23:14 UTC", "checked at");
    CheckEq(DetailOf(nv.details, "Check time"), "9.1 s", "total check time");
    Check(nv.checks.size() == 9, "one row per check");
    CheckEq(nv.checks[0].what, "Device access", "device probe first");
    CheckEq(nv.checks[0].largest_difference, "0", "exact device probe");
    CheckEq(nv.checks[0].check_time, "3.42 s", "seconds over a second");
    CheckEq(nv.checks[1].what, "Recurrent layers (RNN, LSTM, GRU)", "recurrent row");
    CheckEq(nv.checks[1].largest_difference, "6.4e-07", "recurrent difference");
    CheckEq(nv.checks[2].what, "Attention", "attention row");
    CheckEq(nv.checks[2].largest_difference, "1.2e-06", "attention difference");
    CheckEq(nv.checks[3].check_time, "84 ms", "milliseconds under a second");
    CheckEq(nv.checks[4].what, "RL networks (fused MLP)", "fused MLP row");
    CheckEq(nv.checks[8].what, "PPO advantages (GAE)", "GAE row");
    Check(std::all_of(nv.checks.begin(), nv.checks.end(),
                      [](const cyxwiz::ComputeProviderCheckRow& r) { return r.result == "Verified"; }),
          "every check verified");
    CheckEq(nv.checks_note, "Limit: 0.0001 of the largest value. Device access must match exactly.", "note");
    Check(cuda->verify_hover.find("GPU provider") != std::string::npos, "Verify again also checks the provider");
    Check(std::find(cuda->badges.begin(), cuda->badges.end(), "Training ready") != cuda->badges.end(),
          "the route stays training ready");

    const auto* ocl = FindRoute(cards, DeviceType::OPENCL, 0);
    Check(ocl && ocl->provider.has_value(), "OpenCL route has a provider line");
    CheckEq(ocl->provider->name, "OpenCL provider 0.4.0 (experimental)", "experimental provider");
    CheckEq(ocl->provider->text, "Runs recurrent layers and attention on this device.", "what OpenCL runs");
    CheckEq(DetailOf(ocl->provider->details, "Result"), "Verified: 3 of 3 checks", "OpenCL result");
    Check(DetailOf(ocl->provider->details, "Built for").rfind("2 OpenCL GPU devices \xC2\xB7 ", 0) == 0,
          "OpenCL built-for facts: " + DetailOf(ocl->provider->details, "Built for"));

    const auto* cpu = FindRoute(cards, DeviceType::CPU, 0);
    Check(cpu && !cpu->provider.has_value(), "a processor route has no provider line");
    Check(cpu->verify_hover.find("provider") == std::string::npos, "no provider in the processor's hover");
    const auto* ocl_cpu = FindRoute(cards, DeviceType::OPENCL, 2);
    Check(ocl_cpu && !ocl_cpu->provider.has_value(), "OpenCL on the processor has no provider line");

    const auto* uhd = FindRoute(cards, DeviceType::OPENCL, 1);
    Check(uhd && uhd->status == cyxwiz::ComputeRouteStatus::NotVerifiedYet, "Intel GPU not verified yet");
    Check(uhd->provider.has_value(), "an unverified GPU route still names its provider");
    CheckEq(uhd->provider->name, "OpenCL provider 0.4.0 (experimental)",
            "the version of the module another route checked");
    CheckEq(uhd->provider->state_text, "checked when you verify the route", "before any Verify");
    Check(uhd->provider->text.empty() && uhd->provider->checks.empty(), "one line, no checks");
}

const cyxwiz::ComputeDeviceCard* CardWithRoute(const std::vector<cyxwiz::ComputeDeviceCard>& cards,
                                               cyxwiz::DeviceType type, int id) {
    for (const auto& card : cards)
        for (const auto& route : card.routes)
            if (route.type == type && route.device_id == id) return &card;
    return nullptr;
}

// A GPU below compute capability 7.5 (the GTX 1050 Ti's sm_61, read by Verify's
// NVIDIA provider check): the reason says CUDA deprecates it; the recommended
// route is the same as for a newer GPU.
void TestCudaDeprecationSentence() {
    using cyxwiz::DeviceType;
    const std::string sentence =
        "CUDA marks this GPU as deprecated (compute capability 6.1, below 7.5); OpenCL is the other route.";
    const auto snapshot = RealSnapshot();
    const auto cards = cyxwiz::BuildComputeDeviceCards(EngineInputs(snapshot));
    const auto* gtx = CardWithRoute(cards, DeviceType::CUDA, 0);
    Check(gtx != nullptr, "the GTX card");
    Check(gtx->recommendation_reason.find(sentence) != std::string::npos,
          "sm_61 is named deprecated: " + gtx->recommendation_reason);

    // The same evidence for a compute capability 8.6 GPU, and for a provider that saw two CUDA devices
    const auto rewrite = [&snapshot](const std::string& from, const std::string& to) {
        auto inputs = EngineInputs(snapshot);
        for (auto& input : inputs) {
            if (!input.evidence) continue;
            for (auto& entry : input.evidence->compute_paths) {
                const size_t at = entry.module_version.find(from);
                if (at != std::string::npos) entry.module_version.replace(at, from.size(), to);
            }
        }
        return cyxwiz::BuildComputeDeviceCards(inputs);
    };
    const auto newer = rewrite("sm_61", "sm_86");
    const auto* newer_card = CardWithRoute(newer, DeviceType::CUDA, 0);
    Check(newer_card && newer_card->recommendation_reason.find("deprecated") == std::string::npos,
          "no sentence at 8.6: " + (newer_card ? newer_card->recommendation_reason : std::string()));
    Check(newer_card && newer_card->recommended_route == gtx->recommended_route && !gtx->recommended_route.empty(),
          "the sentence leaves the recommended route as it is: " + gtx->recommended_route);
    const auto two = rewrite("devices 1 /", "devices 2 /");
    const auto* two_card = CardWithRoute(two, DeviceType::CUDA, 0);
    Check(two_card && two_card->recommendation_reason.find("deprecated") == std::string::npos,
          "no sentence when the provider read one of two CUDA devices");
    const auto* uhd = CardWithRoute(cards, DeviceType::OPENCL, 1);
    Check(uhd && uhd->recommendation_reason.find("deprecated") == std::string::npos, "not on another GPU's card");
}

// Before any Verify: the capability the Engine's device enumeration read
// (CudaComputeCapability) gives the same sentence; Verify's provider check,
// when there is one, is the figure used; the installer (no enumeration) and
// a 7.5 GPU say nothing.
void TestCudaDeprecationBeforeVerify() {
    using cyxwiz::DeviceType;
    const auto snapshot = RealSnapshot();
    auto inputs = EngineInputs(snapshot);
    for (auto& input : inputs) {
        input.evidence.reset();
        input.checked_at.clear();
        input.provider_use.clear();
        if (input.type == DeviceType::CUDA) input.cuda_compute_capability = 61;
    }
    const auto cards = cyxwiz::BuildComputeDeviceCards(inputs);
    const auto* gtx = CardWithRoute(cards, DeviceType::CUDA, 0);
    Check(gtx && gtx->recommendation_reason.rfind("Not verified yet.", 0) == 0,
          "not verified yet: " + (gtx ? gtx->recommendation_reason : std::string()));
    Check(gtx && gtx->recommendation_reason.find("CUDA marks this GPU as deprecated (compute capability 6.1, below "
                                                 "7.5); OpenCL is the other route.") != std::string::npos,
          "6.1 from the enumeration is named deprecated before Verify: " +
              (gtx ? gtx->recommendation_reason : std::string()));

    for (auto& input : inputs)
        if (input.type == DeviceType::CUDA) input.cuda_compute_capability = 75;
    const auto turing = cyxwiz::BuildComputeDeviceCards(inputs);
    const auto* turing_card = CardWithRoute(turing, DeviceType::CUDA, 0);
    Check(turing_card && turing_card->recommendation_reason.find("deprecated") == std::string::npos,
          "no sentence at 7.5");

    for (auto& input : inputs)
        if (input.type == DeviceType::CUDA) input.cuda_compute_capability = 0;
    const auto unknown = cyxwiz::BuildComputeDeviceCards(inputs);
    const auto* unknown_card = CardWithRoute(unknown, DeviceType::CUDA, 0);
    Check(unknown_card && unknown_card->recommendation_reason.find("deprecated") == std::string::npos,
          "no sentence when nothing read the capability (the installer)");

    // Verify's sm_61 wins over a different enumerated figure.
    auto verified = EngineInputs(snapshot);
    for (auto& input : verified)
        if (input.type == DeviceType::CUDA) input.cuda_compute_capability = 86;
    const auto both = cyxwiz::BuildComputeDeviceCards(verified);
    const auto* both_card = CardWithRoute(both, DeviceType::CUDA, 0);
    Check(both_card && both_card->recommendation_reason.find("compute capability 6.1") != std::string::npos,
          "Verify's provider check is the figure used: " +
              (both_card ? both_card->recommendation_reason : std::string()));
}

void TestFailedCheckLeavesTheRouteVerified() {
    const auto snapshot = RealSnapshot();
    auto inputs = EngineInputs(snapshot);
    auto& cuda = inputs[0];
    auto* attention = EntryOf(cuda, "fused_attention");
    attention->result = cyxwiz::ComputePathEvidenceResult::Failed;
    attention->stage = "parity";
    attention->reason = "provider_failed_verification";
    attention->largest_difference = 0.31;
    attention->detail = "output differs from ArrayFire's CPU backend by 0.31 of its largest value";
    SetUse(cuda, "fused_attention", cyxwiz::ComputePathEvidenceUse::Vetoed);
    const auto cards = cyxwiz::BuildComputeDeviceCards(inputs);
    const auto* route = FindRoute(cards, cyxwiz::DeviceType::CUDA, 0);
    Check(route->status == cyxwiz::ComputeRouteStatus::Verified, "the route itself stays verified");
    Check(std::find(route->badges.begin(), route->badges.end(), "Training ready") != route->badges.end(),
          "and training ready");
    const auto& p = *route->provider;
    Check(p.state == cyxwiz::ComputeProviderState::Failed && p.status == cyxwiz::ComputeRouteStatus::Failed,
          "the provider failed");
    CheckEq(p.badge, "Provider failed", "badge");
    CheckEq(p.state_text, "failed its check", "status word");
    CheckEq(p.text,
            "Attention gave a wrong result (largest difference 0.31, limit 0.0001). The provider is left out on "
            "this device for the failed operations only, and ArrayFire runs those; its other operations still run "
            "on it. Update the CUDA pack, then Verify again.",
            "what failed, left out, ArrayFire runs, the fix");
    CheckEq(DetailOf(p.details, "Result"), "Failed at parity: left out on this device", "result detail");
    CheckEq(p.checks[2].result, "Failed: wrong result", "the check's row");
    CheckEq(p.checks[2].largest_difference, "0.31", "its difference");
    Check(p.checks[2].detail.find("0.31 of its largest value") != std::string::npos, "the why, on hover");

    // The installer, which applies nothing, words the same evidence the same way
    cuda.provider_use.clear();
    const auto installer = cyxwiz::BuildComputeDeviceCards(inputs);
    CheckEq(FindRoute(installer, cyxwiz::DeviceType::CUDA, 0)->provider->text, p.text,
            "same words without the Engine's use facts");
}

// A provider that runs one of PPO's ops and not the others (the OpenCL one
// runs the advantages): the line names that op, not PPO as a whole
void TestProviderRunsPartOfPpo() {
    const auto snapshot = RealSnapshot();
    auto inputs = EngineInputs(snapshot);
    auto& ocl = inputs[1];
    cyxwiz::ComputePathEvidence gae = *EntryOf(ocl, "fused_attention");
    gae.family = "ppo_gae";
    gae.largest_difference = 1.2e-07;
    ocl.evidence->compute_paths.push_back(gae);
    cyxwiz::ComputePathEvidenceApplied applied = ocl.provider_use.back();
    applied.family = "ppo_gae";
    ocl.provider_use.push_back(applied);
    auto cards = cyxwiz::BuildComputeDeviceCards(inputs);
    CheckEq(FindRoute(cards, cyxwiz::DeviceType::OPENCL, 0)->provider->text,
            "Runs recurrent layers, attention and PPO advantages on this device.", "one of PPO's ops");

    // On CUDA, with PPO's loss not verified, the other two are named alone
    auto& cuda = inputs[0];
    EntryOf(cuda, "ppo_loss")->result = cyxwiz::ComputePathEvidenceResult::NotChecked;
    cards = cyxwiz::BuildComputeDeviceCards(inputs);
    CheckEq(FindRoute(cards, cyxwiz::DeviceType::CUDA, 0)->provider->text,
            "Runs recurrent layers, attention, Conv2D, RL networks, Adam, PPO sampling and PPO advantages on this "
            "device. Not checked: PPO loss.",
            "PPO's ops named one by one when one of them is not verified");
}

void TestTimedOutAndCrashedChecks() {
    const auto snapshot = RealSnapshot();
    auto inputs = EngineInputs(snapshot);
    auto& cuda = inputs[0];
    auto* recurrent = EntryOf(cuda, "recurrent");
    recurrent->result = cyxwiz::ComputePathEvidenceResult::TimedOut;
    recurrent->stage = "process";
    for (auto& entry : cuda.evidence->compute_paths) {
        if (entry.family != "device_probe" && entry.family != "recurrent") {
            entry.result = cyxwiz::ComputePathEvidenceResult::NotChecked;
            entry.detail = "Not checked: the probe ended before this check";
            entry.check_ms = 0.0;
        }
    }
    SetUse(cuda, "recurrent", cyxwiz::ComputePathEvidenceUse::Vetoed);
    auto cards = cyxwiz::BuildComputeDeviceCards(inputs);
    const auto& timed_out = *FindRoute(cards, cyxwiz::DeviceType::CUDA, 0)->provider;
    Check(timed_out.state == cyxwiz::ComputeProviderState::TimedOut, "timed out");
    CheckEq(timed_out.state_text, "timed out", "status word");
    Check(timed_out.text.rfind("Recurrent layers (RNN, LSTM, GRU) did not finish its check in time. The provider "
                               "is left out on this device",
                               0) == 0,
          "what timed out: " + timed_out.text);
    CheckEq(timed_out.badge, "Provider failed", "badge");
    CheckEq(timed_out.checks[3].result, "Not checked", "a check after it did not run");
    Check(timed_out.checks[3].largest_difference.empty() && timed_out.checks[3].check_time.empty(),
          "no difference or time for a check that did not run");
    Check(timed_out.checks_note.find("The check process ended in Recurrent layers") != std::string::npos,
          "the note says where the process ended");

    recurrent->result = cyxwiz::ComputePathEvidenceResult::Crashed;
    cards = cyxwiz::BuildComputeDeviceCards(inputs);
    const auto& crashed = *FindRoute(cards, cyxwiz::DeviceType::CUDA, 0)->provider;
    CheckEq(crashed.state_text, "crashed", "status word");
    Check(crashed.text.rfind("The check of Recurrent layers (RNN, LSTM, GRU) crashed.", 0) == 0, crashed.text);
    CheckEq(DetailOf(crashed.details, "Result"), "Crashed: left out on this device", "result detail");
}

void TestRouteVerifiedBeforeProviderChecks() {
    auto record = Record(cyxwiz::DeviceType::CUDA, 0, "NVIDIA GeForce GTX 1050 Ti", 0.5);
    const auto cards = cyxwiz::BuildComputeDeviceCards({Input(record, "CUDA pack")});
    const auto& p = *cards.front().routes.front().provider;
    Check(p.state == cyxwiz::ComputeProviderState::NotCheckedYet &&
              p.status == cyxwiz::ComputeRouteStatus::NotVerifiedYet,
          "not checked yet");
    CheckEq(p.name, "NVIDIA provider", "no module known: no version");
    CheckEq(p.state_text, "not checked yet", "status word");
    CheckEq(p.text,
            "This route was verified before provider checks existed. Verify again to check the provider; until "
            "then it is used as before.",
            "used as before");
    Check(p.badge.empty() && p.checks.empty(), "no badge, no checks");
}

void TestProviderNotInstalled() {
    auto record = Record(cyxwiz::DeviceType::CUDA, 0, "NVIDIA GeForce GTX 1050 Ti", 0.5);
    for (const char* family : {"device_probe", "recurrent"}) {
        cyxwiz::ComputePathEvidence entry;
        entry.family = family;
        entry.provider_id = "cyxwiz.nvidia-cublas-cell";
        entry.status = "shipped";
        entry.result = cyxwiz::ComputePathEvidenceResult::Absent;
        entry.reason = "provider_not_installed";
        entry.stage = "contract";
        entry.detail = "NVIDIA provider not installed. Install the CUDA GPU pack.";
        record.compute_paths.push_back(entry);
    }
    const auto cards = cyxwiz::BuildComputeDeviceCards({Input(record, "CUDA pack")});
    const auto& p = *cards.front().routes.front().provider;
    Check(p.state == cyxwiz::ComputeProviderState::NotInstalled, "not installed");
    Check(p.status == cyxwiz::ComputeRouteStatus::NotVerifiedYet && p.badge.empty(), "no warning");
    CheckEq(p.state_text, "not installed", "status word");
    CheckEq(p.text, "ArrayFire runs every layer on this device.", "ArrayFire runs it all");
    CheckEq(DetailOf(p.details, "Result"), "Not installed: NVIDIA provider not installed. Install the CUDA GPU pack.",
            "the reason under Details");
    CheckEq(p.checks[0].result, "Not installed", "per check");
}

void TestCheckedWithAnotherModule() {
    const auto snapshot = RealSnapshot();
    auto inputs = EngineInputs(snapshot);
    auto& cuda = inputs[0];
    // A failed check of an older module: not applied, the provider is used
    auto* attention = EntryOf(cuda, "fused_attention");
    attention->result = cyxwiz::ComputePathEvidenceResult::Failed;
    attention->stage = "parity";
    for (auto& applied : cuda.provider_use) {
        applied.use = cyxwiz::ComputePathEvidenceUse::OtherModule;
        applied.why = "checked 0.7.0, loaded 0.8.0";
    }
    const auto cards = cyxwiz::BuildComputeDeviceCards(inputs);
    const auto& p = *FindRoute(cards, cyxwiz::DeviceType::CUDA, 0)->provider;
    Check(p.state == cyxwiz::ComputeProviderState::OtherModule, "another module");
    CheckEq(p.state_text, "checked with another module", "status word");
    CheckEq(p.text,
            "Verify checked another module than the one loaded now (checked 0.7.0, loaded 0.8.0). Verify again to "
            "check this one; until then it is used as before.",
            "what differs and what to do");
    Check(p.badge.empty() && p.text.find("left out") == std::string::npos,
          "a check of another module leaves nothing out");
    CheckEq(DetailOf(p.details, "Module difference"), "checked 0.7.0, loaded 0.8.0", "under Details");
}

void TestStaleRouteEvidence() {
    const auto snapshot = RealSnapshot();
    auto inputs = EngineInputs(snapshot);
    for (auto& applied : inputs[1].provider_use) {
        applied.use = cyxwiz::ComputePathEvidenceUse::StaleRoute;
        applied.why = "the driver changed";
    }
    const auto cards = cyxwiz::BuildComputeDeviceCards(inputs);
    const auto& p = *FindRoute(cards, cyxwiz::DeviceType::OPENCL, 0)->provider;
    Check(p.state == cyxwiz::ComputeProviderState::NotCheckedYet, "stale evidence judges nothing");
    Check(p.text.find("(the driver changed)") != std::string::npos, "says why: " + p.text);
}

void TestVerifyingShowsTheProviderCheck() {
    const auto snapshot = RealSnapshot();
    auto inputs = EngineInputs(snapshot);
    cyxwiz::ComputeVerifyProgress progress;
    progress.backend = "cuda";
    progress.device_id = 0;
    progress.route_index = 0;
    progress.route_count = 1;
    progress.operation_index = 22;
    progress.operation_count = 23;
    progress.operation = "matmul";
    inputs[0].verifying = true;
    inputs[0].verify_progress = progress;
    auto cards = cyxwiz::BuildComputeDeviceCards(inputs);
    auto* route = FindRoute(cards, cyxwiz::DeviceType::CUDA, 0);
    Check(route->status == cyxwiz::ComputeRouteStatus::Verifying, "verifying");
    CheckEq(route->summary, "Running the verification check in an isolated process...", "operations phase");
    CheckEq(cyxwiz::ComputeVerifyProgressText(progress),
            "Verifying cuda device 0: matmul (route 1 of 1, operation 23 of 23)", "operations progress line");

    progress.provider_id = "cyxwiz.nvidia-cublas-cell";
    progress.provider_family = "fused_attention";
    progress.provider_check_index = 3;
    progress.provider_check_count = 9;
    inputs[0].verify_progress = progress;
    cards = cyxwiz::BuildComputeDeviceCards(inputs);
    route = FindRoute(cards, cyxwiz::DeviceType::CUDA, 0);
    CheckEq(route->summary, "Checking the NVIDIA provider: attention (3 of 9). The 23 operations passed.",
            "provider phase, from the service's progress");
    const auto& p = *route->provider;
    Check(p.state == cyxwiz::ComputeProviderState::Verifying && p.status == cyxwiz::ComputeRouteStatus::Verifying,
          "the provider is being checked");
    CheckEq(p.state_text, "being checked", "status word");
    CheckEq(p.name, "NVIDIA provider 0.8.0", "name from the saved module");
    CheckEq(p.text, "Each part the provider runs is compared with ArrayFire on the processor.", "how it is checked");
    CheckEq(cyxwiz::ComputeVerifyProgressText(progress),
            "Verifying cuda device 0: checking the NVIDIA provider: attention (3 of 9); the 23 operations passed "
            "(route 1 of 1)",
            "provider progress line");
    Check(!route->can_verify, "no Verify while it runs");
}

void TestInstallerShowsTheSameProviderRows() {
    const auto snapshot = RealSnapshot();
    const auto installer = cyxwiz::BuildComputeDeviceCards(cyxwiz::ComputeRouteInputsFromEvidence(snapshot));
    const auto engine = cyxwiz::BuildComputeDeviceCards(EngineInputs(snapshot));
    for (const auto type : {cyxwiz::DeviceType::CUDA, cyxwiz::DeviceType::OPENCL}) {
        const auto* a = FindRoute(installer, type, 0);
        const auto* b = FindRoute(engine, type, 0);
        Check(a && b && a->provider && b->provider, "both show the provider");
        CheckEq(a->provider->name, b->provider->name, "same name");
        CheckEq(a->provider->state_text, b->provider->state_text, "same state");
        CheckEq(a->provider->text, b->provider->text, "same line");
        Check(a->provider->details == b->provider->details, "same Details");
        Check(a->provider->checks.size() == b->provider->checks.size(), "same checks");
    }
    CheckEq(DetailOf(FindRoute(installer, cyxwiz::DeviceType::CUDA, 0)->provider->details, "Checked at"),
            "2026-12-03 23:14 UTC", "the installer has the evidence's time");
}

}  // namespace

int main() {
    TestGroupsRoutesByPhysicalDevice();
    TestOpenClPreferredOverOneApiOnIntelGpu();
    TestEnumeratedUnverifiedRouteCanBeVerified();
    TestInstallerInputsAreReadOnly();
    TestRealEvidenceVerifiedProviders();
    TestCudaDeprecationSentence();
    TestCudaDeprecationBeforeVerify();
    TestFailedCheckLeavesTheRouteVerified();
    TestProviderRunsPartOfPpo();
    TestTimedOutAndCrashedChecks();
    TestRouteVerifiedBeforeProviderChecks();
    TestProviderNotInstalled();
    TestCheckedWithAnotherModule();
    TestStaleRouteEvidence();
    TestVerifyingShowsTheProviderCheck();
    TestInstallerShowsTheSameProviderRows();
    std::cout << "Compute device presentation tests passed (" << g_checks << " checks)\n";
    return 0;
}
