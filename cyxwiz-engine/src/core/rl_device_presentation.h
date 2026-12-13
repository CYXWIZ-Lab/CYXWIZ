#pragma once

// What the RL surfaces say about the device a PPO run trains on (TOFIX206,
// mockup W1-W4): the device's route and the dashboard's note, the toolbar's word,
// the playback line, and Compile's line on how the networks will compute on a
// GPU (the actual path and its reason; the small-network advice only where
// small networks are the cause).
// Pure data in and out (no ImGui, no ArrayFire).

#include <string>
#include <vector>

namespace cyxwiz::rl_device {

// A run's device, copied from its ExecutionDeviceContext
struct RunDevice {
    bool valid = false;
    std::string requested_backend;  // "arrayfire_cuda"
    int requested_device_id = 0;
    std::string effective_backend;  // "arrayfire_cpu"
    int effective_device_id = 0;
    std::string device_name;        // "GeForce GTX 1050 Ti"
    std::string policy;             // ExecutionPolicyName: "compatibility", "strict", "strict_path"
    bool fallback = false;          // Compatibility fell back to the CPU
    std::string error;              // why it fell back
};

// The one word for a device family: "arrayfire_cuda", "cuda" or "cuda:0" ->
// "CUDA"; CPU, OpenCL, oneAPI; unknown names as given. Inline: the placement
// plan and the compute path record (headers) use it too.
inline std::string BackendWord(const std::string& backend) {
    std::string name = backend.substr(0, backend.find(':'));
    if (name.rfind("arrayfire_", 0) == 0) name = name.substr(10);
    if (name == "cpu") return "CPU";
    if (name == "cuda") return "CUDA";
    if (name == "opencl") return "OpenCL";
    if (name == "oneapi") return "oneAPI";
    return backend;
}
// The same after "on": "the CPU", "CUDA", "OpenCL", "oneAPI"
inline std::string BackendPhrase(const std::string& backend) {
    const std::string word = BackendWord(backend);
    return word == "CPU" ? "the CPU" : word;
}

// The full route and policy ("arrayfire_cpu device 0 · Intel · policy
// Compatibility"), or the fallback's reason; empty before preflight
std::string DeviceRoute(const RunDevice& device);

// The toolbar line's end: " · CPU", " · CPU (fallback)"; empty before preflight
std::string ToolbarSuffix(const RunDevice& device);

// The words of every fused kernels' size limit (FusedWorkLimit::Sentence,
// fused_work_limit.h), which the words of networks above it carry
// (rl::AboveFusedNetworkLimit): the dashboard knows such a run by them in its
// compute path
inline constexpr const char* kFusedNetworkLimitWords = "fused small-network kernels are faster up to";

// The dashboard's note under the header: the fallback explained; else, on a
// GPU whose networks run layer by layer, the cause: a missing provider with
// what to do about it, or the small-network advice when small networks are
// the cause; else empty. compute_path: how the run computes, as its updates
// report it ("" before the first update). missing_provider: "<name>. <fix>"
// when the networks are on ArrayFire because a provider is missing and can be
// supplied ("NVIDIA provider not installed. Install the CUDA GPU pack."),
// else empty. A run on the fused small-network kernels has no note, nor one
// whose networks are above their size limit (on ArrayFire by design, as the
// faster path), and before the first update nothing is known yet.
std::string DashboardNote(const RunDevice& device, const std::vector<int>& policy_units,
                          const std::vector<int>& value_units, const std::string& compute_path,
                          const std::string& missing_provider);

// Small networks: every hidden layer of both networks has at most 256 units
bool SmallNetworks(const std::vector<int>& policy_units, const std::vector<int>& value_units);
// "64-64", or "64-64 and 128-128" when the networks differ
std::string Widths(const std::vector<int>& policy_units, const std::vector<int>& value_units);
// How an RL graph's networks will compute on a route, as Compile forecasts
// it from the provider registry (ForecastRLNetworks).
struct NetworkForecast {
    bool fused = false;            // a provider runs them as fused small-network kernels
    std::string provider_id;       // fused: that provider
    // Not fused because a provider is missing and can be supplied: "<name>.
    // <fix>" ("NVIDIA provider not installed. Install the CUDA GPU pack.")
    std::string missing_provider;
    // Not fused for another cause, in words without a full stop: the serving
    // provider declines these networks, the networks are not a fusable chain,
    // or no provider is offered for them on this device family
    std::string why;
    // Not fused, for the run's placement record: the reason's name
    // (BackendFallbackReasonName) and its plain words with what to do
    std::string reason;
    std::string detail;
    // The networks are not a chain of Dense layers and fused activations:
    // outside the fused small-network family. Their Dense layers are a model's
    // (DenseMatmul), which ArrayFire runs layer by layer here
    bool not_a_chain = false;
    // A call is above the fused networks' size limit on this device
    // (rl/learner_networks.h): ArrayFire is faster for them, so it is their
    // path by design; `why` gives the sizes. Never refused by Strict + path.
    bool above_limit = false;
};
// Compile's Info line when the chosen route is a GPU (backend_word "CUDA"):
// the path the networks will take and its reason, with what to do when a
// provider is missing, and the small-network advice when the networks are
// small and the cause is not a missing provider. Empty on the CPU.
// path_required: the chosen policy is Strict + path and the networks'
// expected path on this device is a shipped provider; when they would not run
// on it, the line says the run will be refused. Networks above the size limit
// (above_limit) run on ArrayFire by design: the line gives the sizes, and
// neither the refusal nor the small-network advice.
std::string CompileAdvice(const std::string& backend_word, const std::vector<int>& policy_units,
                          const std::vector<int>& value_units, const NetworkForecast& forecast,
                          bool path_required = false);

}  // namespace cyxwiz::rl_device
