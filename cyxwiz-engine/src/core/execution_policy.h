#pragma once

// The run execution policy (Preferences > Devices, TOFIX140 F9): one setting
// with three levels. All compute runs on ArrayFire or on a CyxWiz provider on
// the same device; the policy says how far a run may stray from the selected
// device, and from the compute path the registry of record expects on it
// (cyxwiz/gpu_execution_modes.h):
//   Compatibility - an unqualified GPU may recover on ArrayFire's CPU backend,
//                   stages the placement plan does not put on the device still
//                   run, and the first batch's debug samples are dumped. A
//                   part that leaves its expected path is shown with why.
//   Strict        - the run stays on the selected device: no recovery, the
//                   placement plan must be fully on the device, no dumps. A
//                   provider that fails stops the run. A part that leaves its
//                   expected path without failing (no provider, a declined
//                   request) is shown with why and the run goes on.
//   StrictPath    - Strict, and the run is refused before it starts when a
//                   part whose expected path is a shipped provider would not
//                   run on it. The expectation is judged against the device
//                   the run was asked for. A provider that declines a request
//                   mid-run does not stop the run: the decline is counted and
//                   the run is judged by its record at the end (a gate or a
//                   test fails on it).
// The levels are ordered: each keeps what the one before it keeps.

#include <optional>
#include <string>

namespace cyxwiz {

enum class ExecutionPolicy {
    Compatibility,
    Strict,
    StrictPath,
};

// Strict or Strict + path: the run stays on the selected device and a
// provider failure stops it.
inline bool IsStrictExecutionPolicy(ExecutionPolicy policy) {
    return policy == ExecutionPolicy::Strict || policy == ExecutionPolicy::StrictPath;
}

// Strict + path: the expected compute path is required.
inline bool RequiresExpectedComputePath(ExecutionPolicy policy) { return policy == ExecutionPolicy::StrictPath; }

// The level a reader that knows only Compatibility and Strict is given for
// `policy`: the nearest one it has (Strict for Strict + path). See
// compute_runtime_config.h.
inline ExecutionPolicy OlderReaderExecutionPolicy(ExecutionPolicy policy) {
    return policy == ExecutionPolicy::StrictPath ? ExecutionPolicy::Strict : policy;
}

// Saved name ("compatibility" / "strict" / "strict_path").
inline const char* ExecutionPolicyName(ExecutionPolicy policy) {
    switch (policy) {
        case ExecutionPolicy::Strict: return "strict";
        case ExecutionPolicy::StrictPath: return "strict_path";
        case ExecutionPolicy::Compatibility: break;
    }
    return "compatibility";
}

inline const char* ExecutionPolicyDisplayName(ExecutionPolicy policy) {
    switch (policy) {
        case ExecutionPolicy::Strict: return "Strict (stays on the selected device)";
        case ExecutionPolicy::StrictPath: return "Strict + path (stays on the device and on the expected compute path)";
        case ExecutionPolicy::Compatibility: break;
    }
    return "Compatibility (may finish on ArrayFire CPU)";
}

// The level's short word, as a line that names the policy among other things
// reads it ("policy Strict + path").
inline const char* ExecutionPolicyWord(ExecutionPolicy policy) {
    switch (policy) {
        case ExecutionPolicy::Strict: return "Strict";
        case ExecutionPolicy::StrictPath: return "Strict + path";
        case ExecutionPolicy::Compatibility: break;
    }
    return "Compatibility";
}

inline std::optional<ExecutionPolicy> ParseExecutionPolicy(const std::string& name) {
    if (name == "compatibility") return ExecutionPolicy::Compatibility;
    if (name == "strict") return ExecutionPolicy::Strict;
    if (name == "strict_path") return ExecutionPolicy::StrictPath;
    return std::nullopt;
}

// The display name of a recorded policy name; "Not recorded" when empty or
// unknown.
inline const char* RecordedExecutionPolicyDisplayName(const std::string& name) {
    const auto policy = ParseExecutionPolicy(name);
    return policy ? ExecutionPolicyDisplayName(*policy) : "Not recorded";
}

// Whether a recorded policy name is Strict or Strict + path.
inline bool RecordedExecutionPolicyIsStrict(const std::string& name) {
    const auto policy = ParseExecutionPolicy(name);
    return policy && IsStrictExecutionPolicy(*policy);
}

// What each level does: the one text for it. Preferences > Devices shows the
// chosen level's under the control, and all three, each after its label, in
// the control's one hover.
inline const char* ExecutionPolicyDescription(ExecutionPolicy policy) {
    switch (policy) {
        case ExecutionPolicy::Strict:
            return "Stays on the selected device: no ArrayFire CPU recovery, and the run is refused before training "
                   "if any stage is not placed on the device. A provider that fails stops the run.";
        case ExecutionPolicy::StrictPath:
            return "Strict, and the run must take the compute path expected on the device: it is refused before "
                   "training when a part that should run on a GPU provider would run on ArrayFire instead, with "
                   "the reason and what to do. For benchmarks and tests. A request the provider declines during "
                   "the run does not stop it; the run's compute path says so at the end.";
        case ExecutionPolicy::Compatibility:
            break;
    }
    return "May finish on ArrayFire's CPU backend when the selected GPU is not verified, runs stages the placement "
           "plan does not put on the device, and dumps the first batch's debug samples.";
}

}  // namespace cyxwiz
