#pragma once

// A run's compute path record (the compute path standard): per operation
// family, what the registry of record expected on the run's requested device
// (cyxwiz/gpu_execution_modes.h), what the run's placement plan placed it on
// (execution_placement_plan.h), and what ran, with the provider dispatch's
// counts. One record shape for every kind of run: a model graph's training
// and the reinforcement learning learners.
//
// The counts are not a counter of their own: they are the run's dispatch
// tally (NeuralDispatchTally, the backend's view of the one event stream the
// trace collector also counts), joined here with the plan.
//
// Pure data in and out (no ImGui, no ArrayFire).

#include "compute_path_part.h"
#include "execution_device_context.h"
#include "execution_placement_plan.h"
#include "execution_policy.h"

#include <cyxwiz/backend_fallback_reason.h>
#include <cyxwiz/gpu_execution_modes.h>
#include <cyxwiz/neural_provider.h>
#include <cyxwiz/neural_provider_dispatch.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace cyxwiz {

struct ComputePathRecordRow {
    std::string family;    // GpuOperationFamilyName
    std::string what;      // the part: "networks", "Adam"; a graph: its layers of the family ("lstm_1, lstm_2")
    std::string expected;  // the registry of record: a provider id, "arrayfire" or "host"
    std::string status;    // of the expectation: "shipped", "experimental" or "planned"
    std::string planned;   // the placement plan: a provider id, "arrayfire", "host"; "" when the run decides
    std::string planned_reason;  // why the plan is not the expected path (BackendFallbackReasonName)
    std::string planned_detail;  // the same in words, with what to do
    std::string ran;       // a provider id, "arrayfire", "host"; "" when nothing of it has run yet
    bool mixed = false;    // the provider ran it, and some calls ran on ArrayFire
    bool counted = false;  // the provider dispatch counted it (an ArrayFire-only family is never dispatched)
    uint64_t ran_count = 0;
    uint64_t declined = 0;
    uint64_t failed = 0;
    uint64_t not_served = 0;
    std::string reason;    // why it did not (all) run on the expected path
    std::string detail;
    // The expected path is a provider and the part was not planned on it or
    // did not wholly run on it. `required`: the expectation is shipped, so a
    // Strict + path run requires it.
    bool deviation = false;
    bool required = false;
};

struct ComputePathRecord {
    std::string policy;            // ExecutionPolicyName of the run
    std::string requested_device;  // "cuda:0": the route the expectations are judged against
    std::string runtime_device;    // the device the run bound, as its runtime numbers it
    std::string physical_device;   // its physical identity; empty when unknown
    bool ended = false;            // the run is over: a part that never ran did not run
    std::vector<ComputePathRecordRow> rows;

    bool Empty() const { return rows.empty(); }
    size_t Deviations() const {
        return static_cast<size_t>(
            std::count_if(rows.begin(), rows.end(), [](const ComputePathRecordRow& r) { return r.deviation; }));
    }
    // The deviations a Strict + path run is judged by: shipped expectations
    size_t RequiredDeviations() const {
        return static_cast<size_t>(std::count_if(
            rows.begin(), rows.end(), [](const ComputePathRecordRow& r) { return r.deviation && r.required; }));
    }
    // Whether the run is worth a warning: a part whose expected path is a
    // shipped provider left it. A part off an experimental provider's path is
    // in the record and in its line, as information: no released package
    // carries that provider, so there is nothing for most users to fix.
    bool OffExpectedPath() const { return RequiredDeviations() > 0; }
    // Provider calls that were declined, failed or not served, over the rows
    // whose expected path is a provider
    uint64_t CallsOffThePath() const {
        uint64_t n = 0;
        for (const auto& r : rows)
            if (IsProviderComputePath(r.expected)) n += r.declined + r.failed + r.not_served;
        return n;
    }
};

namespace compute_path_detail {

inline std::string PathWord(const std::string& path) {
    if (path == "arrayfire") return "ArrayFire";
    if (path == "host") return "the host";
    if (path.empty()) return "not known yet";
    return path;
}

// "arrayfire_cuda" / "cuda" -> "CUDA"
inline std::string DeviceWord(const std::string& device) {
    const std::string name = device.substr(0, device.find(':'));
    if (name == "cuda" || name == "arrayfire_cuda") return "CUDA";
    if (name == "opencl" || name == "arrayfire_opencl") return "OpenCL";
    if (name == "oneapi" || name == "arrayfire_oneapi") return "oneAPI";
    if (name == "cpu" || name == "arrayfire_cpu") return "the CPU";
    return name;
}

inline bool IsProviderPath(const std::string& path) { return IsProviderComputePath(path); }

inline void AppendName(std::string& names, const std::string& name) {
    if (name.empty()) return;
    // "a, b" already holds "b"
    const std::string padded = ", " + names + ", ";
    if (padded.find(", " + name + ", ") != std::string::npos) return;
    names += (names.empty() ? "" : ", ") + name;
}

}  // namespace compute_path_detail

// What a run's dispatch tally counted on `device`, as one part per operation
// family: a model graph's layers of a family share their dispatch name
// ("LSTM"), so the family is the finest grain the counts have.
inline std::vector<ComputePathPart> ComputePathPartsFromTally(const std::vector<NeuralDispatchTally::Entry>& entries,
                                                              DeviceType device) {
    std::vector<ComputePathPart> parts;
    const std::string platform = NeuralDevicePlatformName(device);
    for (const auto& entry : entries) {
        if (entry.device != platform) continue;
        std::string family;
        for (int op = 0; op <= static_cast<int>(NeuralOp::PpoGae); ++op) {
            if (entry.op == NeuralOpName(static_cast<NeuralOp>(op))) {
                family = GpuOperationFamilyName(NeuralOpFamily(static_cast<NeuralOp>(op)));
                break;
            }
        }
        if (family.empty()) continue;
        auto part = std::find_if(parts.begin(), parts.end(),
                                 [&family](const ComputePathPart& p) { return p.family == family; });
        if (part == parts.end()) {
            parts.emplace_back();
            part = parts.end() - 1;
            part->family = family;
        }
        compute_path_detail::AppendName(part->what, entry.layer);
        part->ran += entry.ran;
        part->declined += entry.declined;
        part->failed += entry.failed;
        part->not_served += entry.not_served;
        if (entry.ran > 0 && part->provider_id.empty()) part->provider_id = entry.provider_id;
        if (entry.declined + entry.failed + entry.not_served > 0 && part->reason.empty()) {
            part->reason = entry.reason;
            part->detail = entry.detail.empty() ? entry.reason : entry.detail;
        }
    }
    for (auto& part : parts) part.mixed = part.ran > 0 && part.declined + part.failed + part.not_served > 0;
    return parts;
}

// Joins a run's placement plan with what ran. `parts`: what the run reports
// (a learner's compute parts, or ComputePathPartsFromTally). `ended`: the run
// is over, so a provider part that never ran is a deviation; before that it
// is "not known yet".
inline ComputePathRecord JoinComputePathRecord(const ExecutionPlacementPlan& plan,
                                               const std::vector<ComputePathPart>& parts,
                                               const ExecutionDeviceContext& context, bool ended) {
    using compute_path_detail::IsProviderPath;
    ComputePathRecord record;
    record.policy = context.ExecutionPolicyName();
    const NeuralDeviceTarget requested = RequestedNeuralTargetOfExecutionContext(context);
    record.requested_device =
        std::string(NeuralDevicePlatformName(requested.platform)) + ":" + std::to_string(requested.device_id);
    record.physical_device = context.physical_fingerprint;
    record.ended = ended;

    for (const auto& entry : plan.entries) {
        if (record.runtime_device.empty() || IsProviderPath(entry.planned_path)) {
            // A provider entry carries the provider's own numbering too
            if (!entry.runtime_device.empty()) record.runtime_device = entry.runtime_device;
        }
        if (entry.compute_family.empty()) continue;
        auto row = std::find_if(record.rows.begin(), record.rows.end(),
                                [&entry](const ComputePathRecordRow& r) { return r.family == entry.compute_family; });
        if (row == record.rows.end()) {
            record.rows.emplace_back();
            row = record.rows.end() - 1;
            row->family = entry.compute_family;
            row->expected = entry.expected_path;
            row->status = entry.expected_path_status;
            row->planned = entry.planned_path;
            row->required = IsProviderPath(entry.expected_path) &&
                            entry.expected_path_status == ComputePathStatusName(ComputePathStatus::Shipped);
        } else if (row->planned != entry.planned_path) {
            // Some of the family's layers on the provider, some not: the
            // family as a whole is not on the expected path
            if (IsProviderPath(row->planned) && !IsProviderPath(entry.planned_path)) row->planned = entry.planned_path;
        }
        compute_path_detail::AppendName(row->what, entry.node_name);
        if (row->planned_reason.empty() && !entry.path_reason.empty()) {
            row->planned_reason = entry.path_reason;
            row->planned_detail = entry.path_detail;
        }
    }

    for (auto& row : record.rows) {
        const auto part = std::find_if(parts.begin(), parts.end(),
                                       [&row](const ComputePathPart& p) { return p.family == row.family; });
        const bool expects_provider = IsProviderPath(row.expected);
        if (part != parts.end()) {
            if (!part->what.empty() && row.what.find(',') == std::string::npos && row.what.empty()) row.what = part->what;
            row.counted = true;
            row.ran_count = part->ran;
            row.declined = part->declined;
            row.failed = part->failed;
            row.not_served = part->not_served;
            row.mixed = part->mixed;
            row.ran = part->provider_id.empty() ? std::string("arrayfire") : part->provider_id;
            row.reason = part->reason;
            row.detail = part->detail;
        } else if (!expects_provider && !IsProviderPath(row.planned)) {
            // No provider is asked for the family: it runs where it is placed
            row.ran = row.planned;
        } else if (ended) {
            row.ran = "arrayfire";  // a provider part the run never dispatched
        }
        if (row.reason.empty() && (row.ran != row.expected || row.mixed)) {
            row.reason = row.planned_reason;
            row.detail = row.planned_detail;
        }
        const bool planned_off = !row.planned.empty() && row.planned != row.expected;
        const bool ran_off = !row.ran.empty() && (row.ran != row.expected || row.mixed);
        row.deviation = expects_provider && (planned_off || ran_off);
        if (row.deviation && row.reason.empty() && row.ran == "arrayfire" && !row.counted)
            row.detail = "the provider was never asked";
    }
    if (record.runtime_device.empty()) {
        const NeuralDeviceTarget bound = NeuralTargetOfExecutionContext(context);
        record.runtime_device =
            std::string(NeuralDevicePlatformName(bound.platform)) + ":" + std::to_string(bound.device_id);
    }
    return record;
}

// What a part of the record says after its name:
// "expected cyxwiz.nvidia-cublas-cell, planned ArrayFire, ran ArrayFire (0 provider calls, not served): provider_disabled: ..."
inline std::string ComputePathRecordRowTail(const ComputePathRecordRow& row) {
    using compute_path_detail::PathWord;
    std::string text = "expected " + PathWord(row.expected);
    if (row.status == ComputePathStatusName(ComputePathStatus::Experimental)) text += " (experimental)";
    text += ", planned " + (row.planned.empty() ? std::string("at run time") : PathWord(row.planned));
    text += ", ran " + PathWord(row.ran);
    if (row.mixed) text += ", some calls on ArrayFire";
    if (row.counted) {
        text += " (" + std::to_string(row.ran_count) + " provider calls";
        if (row.declined > 0) text += ", " + std::to_string(row.declined) + " declined";
        if (row.failed > 0) text += ", " + std::to_string(row.failed) + " failed";
        if (row.not_served > 0) text += ", not served";
        text += ")";
    }
    if (row.deviation || row.declined + row.failed > 0) {
        std::string why = row.reason;
        if (!row.detail.empty() && row.detail != row.reason) why += (why.empty() ? "" : ": ") + row.detail;
        if (!why.empty()) text += ": " + why;
    }
    return text;
}

// One part of the record in words: "<part>: <ComputePathRecordRowTail>"
inline std::string ComputePathRecordRowText(const ComputePathRecordRow& row) {
    return (row.what.empty() ? row.family : row.what) + ": " + ComputePathRecordRowTail(row);
}

// The record's outcome in one line, for the log and the dashboards:
//   "Compute path as expected on CUDA: networks, Adam on cyxwiz.nvidia-cublas-cell."
//   "Compute path off the expected path on CUDA (1 of 5 parts): networks: expected ..., ran ArrayFire (...)"
inline std::string ComputePathRecordLine(const ComputePathRecord& record) {
    using compute_path_detail::IsProviderPath;
    using compute_path_detail::PathWord;
    if (record.rows.empty()) return {};
    const std::string device = compute_path_detail::DeviceWord(record.requested_device);
    size_t provider_rows = 0;
    for (const auto& row : record.rows) provider_rows += IsProviderPath(row.expected) || IsProviderPath(row.ran);
    if (record.Deviations() == 0) {
        if (provider_rows == 0) return "Compute path as expected on " + device + ": ArrayFire runs every part.";
        // Parts by the provider that runs them
        std::vector<std::pair<std::string, std::string>> by_provider;
        size_t pending = 0;
        for (const auto& row : record.rows) {
            if (!IsProviderPath(row.expected)) continue;
            if (row.ran.empty()) {
                ++pending;
                continue;
            }
            auto known = std::find_if(by_provider.begin(), by_provider.end(),
                                      [&row](const auto& p) { return p.first == row.ran; });
            if (known == by_provider.end()) {
                by_provider.emplace_back(row.ran, std::string());
                known = by_provider.end() - 1;
            }
            compute_path_detail::AppendName(known->second, row.what.empty() ? row.family : row.what);
        }
        std::string text = "Compute path as expected on " + device + ":";
        for (size_t i = 0; i < by_provider.size(); ++i)
            text += std::string(i ? ";" : "") + " " + by_provider[i].second + " on " + by_provider[i].first;
        if (by_provider.empty()) text += " planned on its providers";
        if (pending > 0 && !by_provider.empty()) text += "; " + std::to_string(pending) + " not run yet";
        const uint64_t off = record.CallsOffThePath();
        if (off > 0) text += " (" + std::to_string(off) + " provider calls declined, failed or not served)";
        return text + ".";
    }
    // Only experimental providers are not used: said, and no more than that
    std::string text = record.OffExpectedPath()
                           ? "Compute path off the expected path on " + device + " (" +
                                 std::to_string(record.Deviations()) + " of " + std::to_string(provider_rows) +
                                 " provider parts):"
                           : "Compute path on " + device + ", without its experimental provider (" +
                                 std::to_string(record.Deviations()) + " of " + std::to_string(provider_rows) +
                                 " provider parts):";
    // Parts that left their path the same way share one entry:
    // "networks, Adam, PPO sample: expected ..., ran ArrayFire: <why>"
    std::vector<std::pair<std::string, std::string>> by_tail;  // names, tail
    for (const auto& row : record.rows) {
        if (!row.deviation) continue;
        const std::string tail = ComputePathRecordRowTail(row);
        auto known = std::find_if(by_tail.begin(), by_tail.end(), [&tail](const auto& p) { return p.second == tail; });
        if (known == by_tail.end()) {
            by_tail.emplace_back(std::string(), tail);
            known = by_tail.end() - 1;
        }
        compute_path_detail::AppendName(known->first, row.what.empty() ? row.family : row.what);
    }
    for (size_t i = 0; i < by_tail.size(); ++i)
        text += std::string(i ? "; " : " ") + by_tail[i].first + ": " + by_tail[i].second;
    return text;
}

// The record as data, for a saved model's provenance and a gate's report
inline nlohmann::json ComputePathRecordJson(const ComputePathRecord& record) {
    nlohmann::json rows = nlohmann::json::array();
    for (const auto& row : record.rows) {
        rows.push_back({{"family", row.family},
                        {"what", row.what},
                        {"expected", row.expected},
                        {"status", row.status},
                        {"planned", row.planned},
                        {"planned_reason", row.planned_reason},
                        {"ran", row.ran},
                        {"mixed", row.mixed},
                        {"provider_calls", row.ran_count},
                        {"declined", row.declined},
                        {"failed", row.failed},
                        {"not_served", row.not_served},
                        {"reason", row.reason},
                        {"detail", row.detail},
                        {"deviation", row.deviation},
                        {"required", row.required}});
    }
    return {{"policy", record.policy},
            {"requested_device", record.requested_device},
            {"runtime_device", record.runtime_device},
            {"physical_device", record.physical_device},
            {"ended", record.ended},
            {"deviations", record.Deviations()},
            {"required_deviations", record.RequiredDeviations()},
            {"summary", ComputePathRecordLine(record)},
            {"parts", rows}};
}

// A Strict + path run is judged at its end by its record: a required part
// (a shipped expectation) that was not planned on, or did not wholly run on,
// its provider. Each as ComputePathRecordRowText; empty when the run kept to
// the expected path. A gate or a test fails on any of them.
inline std::vector<std::string> ComputePathRecordViolations(const ComputePathRecord& record) {
    std::vector<std::string> violations;
    for (const auto& row : record.rows) {
        if (row.deviation && row.required) {
            violations.push_back(ComputePathRecordRowText(row));
        } else if (row.required && row.declined + row.failed + row.not_served > 0) {
            violations.push_back(ComputePathRecordRowText(row));
        }
    }
    return violations;
}

}  // namespace cyxwiz
