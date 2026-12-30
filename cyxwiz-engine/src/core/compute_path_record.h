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
// Two forms of words. What a person reads first (the dashboards' row, the
// log's outcome line) is plain: display names, no reason codes. The ids and
// the codes are in the record's data, in the row texts a gate or a log prints
// beside the line, and in the Compile report's details.
//
// Pure data in and out (no ImGui, no ArrayFire).

#include "compute_path_part.h"
#include "execution_device_context.h"
#include "execution_placement_plan.h"
#include "execution_policy.h"
#include "rl_device_presentation.h"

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
    std::string reason;    // why it did not (all) run on the expected path: the reason's code
    std::string detail;    // the same in words
    // The part did no work in this run (ComputePathPart::idle): `ran` stays
    // empty and the row is no deviation; `detail` says why it did not run.
    bool idle = false;
    // The expected path is a provider and the part was not planned on it or
    // did not wholly run on it. `required`: the expectation is shipped, so a
    // Strict + path run requires it.
    bool deviation = false;
    bool required = false;
    // The plan left the part, or some of its layers, to ArrayFire above a size
    // limit of the Engine's planners (IsSizeLimitPathReason), and nothing else
    // took it off its path: within the expected path's design, no deviation.
    // planned_reason and planned_detail say which limit.
    bool size_limited = false;
};

struct ComputePathRecord {
    std::string policy;            // ExecutionPolicyName of the run
    std::string requested_device;  // "cuda:0": the route the expectations are judged against
    std::string runtime_device;    // the device the run bound, as its runtime numbers it
    std::string physical_device;   // its physical identity; empty when unknown
    bool ended = false;            // the run is over: a part that never ran did not run
    // The run is not on the device that was picked: why, and what to do
    // (SelectionFallbackWords). Empty when it is.
    std::string device_fallback;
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

// A path in words. plain: a provider by its display name ("the NVIDIA
// provider"); else by its id, as the record's data names it.
inline std::string PathWord(const std::string& path, bool plain) {
    if (path == "arrayfire") return "ArrayFire";
    if (path == "host") return "the host";
    if (path.empty()) return "not known yet";
    return plain ? ComputeProviderDisplayName(path) : path;
}

inline void AppendName(std::string& names, const std::string& name) {
    if (name.empty()) return;
    // "a, b" already holds "b"
    const std::string padded = ", " + names + ", ";
    if (padded.find(", " + name + ", ") != std::string::npos) return;
    names += (names.empty() ? "" : ", ") + name;
}

// The registry of record's entry of a family named as the record names it
inline const DeclaredComputePath* FindDeclaredComputePathByName(const std::string& family, DeviceType device) {
    for (size_t i = 0; i < kDeclaredComputePathCount; ++i) {
        if (kDeclaredComputePaths[i].device == device && family == GpuOperationFamilyName(kDeclaredComputePaths[i].family))
            return &kDeclaredComputePaths[i];
    }
    return nullptr;
}

}  // namespace compute_path_detail

// What a run's dispatch tally counted on `device`, as one part per operation
// family: a model graph's layers of a family share their dispatch name
// ("LSTM"), so the family is the finest grain the counts have. An op with no
// family (one this build does not know) is left out.
inline std::vector<ComputePathPart> ComputePathPartsFromTally(const std::vector<NeuralDispatchTally::Entry>& entries,
                                                              DeviceType device) {
    std::vector<ComputePathPart> parts;
    for (const auto& entry : entries) {
        if (entry.platform != device) continue;
        const auto op_family = NeuralOpFamily(entry.op_code);
        if (!op_family) continue;
        const std::string family = GpuOperationFamilyName(*op_family);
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
//
// A part marked idle did no work in the run (a learner that ended before its
// first optimizer step): its row keeps `ran` empty and is no deviation.
//
// A part that ran and that the plan has no row for is a row too, with nothing
// planned: a layer the plan could not class before the run (its shapes were
// not known) still asks its provider at run time, and what it did there (a
// decline, a failure) must not be lost.
inline ComputePathRecord JoinComputePathRecord(const ExecutionPlacementPlan& plan,
                                               const std::vector<ComputePathPart>& parts,
                                               const ExecutionDeviceContext& context, bool ended) {
    ComputePathRecord record;
    record.policy = context.ExecutionPolicyName();
    const NeuralDeviceTarget requested = RequestedNeuralTargetOfExecutionContext(context);
    record.requested_device =
        std::string(NeuralDevicePlatformName(requested.platform)) + ":" + std::to_string(requested.device_id);
    record.physical_device = context.physical_fingerprint;
    record.ended = ended;
    record.device_fallback = SelectionFallbackWords(context);

    // Per row: some entry was planned off its path above a planner's size
    // limit, and some entry for another cause
    struct OffPath {
        bool size_limit = false;
        bool other = false;
    };
    std::vector<OffPath> off_path;
    for (const auto& entry : plan.entries) {
        if (record.runtime_device.empty() || IsProviderComputePath(entry.planned_path)) {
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
            row->required = IsProviderComputePath(entry.expected_path) &&
                            entry.expected_path_status == ComputePathStatusName(ComputePathStatus::Shipped);
            off_path.emplace_back();
        } else if (row->planned != entry.planned_path) {
            // Some of the family's layers on the provider, some not: the
            // family as a whole is not on the expected path
            if (IsProviderComputePath(row->planned) && !IsProviderComputePath(entry.planned_path))
                row->planned = entry.planned_path;
        }
        // A layer by its name; the Adam step by what it is, in a model graph
        // (whose plan entry is the optimizer update) as in a learner
        compute_path_detail::AppendName(
            row->what, entry.compute_family == GpuOperationFamilyName(GpuOperationFamily::JointAdam) ? std::string("Adam")
                                                                                                    : entry.node_name);
        // Why the plan left the expected path: a reason code, or words alone
        // (a part off an experimental path by design, such as a network that
        // is not a chain). A cause that takes the part off its path is said
        // before a size limit.
        const bool off = !entry.planned_path.empty() && entry.planned_path != entry.expected_path;
        const bool size_limit = off && IsSizeLimitPathReason(entry.path_reason);
        OffPath& kind = off_path[static_cast<size_t>(row - record.rows.begin())];
        kind.size_limit |= size_limit;
        kind.other |= off && !size_limit;
        const bool said = !row->planned_reason.empty() || !row->planned_detail.empty();
        if ((!entry.path_reason.empty() || !entry.path_detail.empty()) &&
            (!said || (IsSizeLimitPathReason(row->planned_reason) && off && !size_limit))) {
            row->planned_reason = entry.path_reason;
            row->planned_detail = entry.path_detail;
        }
    }
    for (size_t i = 0; i < off_path.size(); ++i)
        record.rows[i].size_limited = off_path[i].size_limit && !off_path[i].other;
    // What ran with no row in the plan: judged against the registry of record too
    for (const auto& part : parts) {
        if (part.family.empty() || part.idle) continue;
        const bool planned = std::any_of(record.rows.begin(), record.rows.end(),
                                         [&part](const ComputePathRecordRow& r) { return r.family == part.family; });
        if (planned) continue;
        const DeclaredComputePath* expected =
            compute_path_detail::FindDeclaredComputePathByName(part.family, requested.platform);
        ComputePathRecordRow row;
        row.family = part.family;
        row.what = part.what;
        row.expected = expected ? DeclaredComputePathName(*expected) : "arrayfire";
        row.status = ComputePathStatusName(expected ? expected->status : ComputePathStatus::Shipped);
        row.required = IsProviderComputePath(row.expected) &&
                       row.status == ComputePathStatusName(ComputePathStatus::Shipped);
        record.rows.push_back(std::move(row));
    }

    for (auto& row : record.rows) {
        const auto part = std::find_if(parts.begin(), parts.end(),
                                       [&row](const ComputePathPart& p) { return p.family == row.family; });
        const bool expects_provider = IsProviderComputePath(row.expected);
        if (part != parts.end() && part->idle) {
            // It did no work: neither path ran, so there is nothing to judge
            if (row.what.empty()) row.what = part->what;
            row.idle = true;
            row.detail = part->detail;
        } else if (part != parts.end()) {
            if (row.what.empty()) row.what = part->what;
            row.counted = true;
            row.ran_count = part->ran;
            row.declined = part->declined;
            row.failed = part->failed;
            row.not_served = part->not_served;
            row.mixed = part->mixed;
            row.ran = part->provider_id.empty() ? std::string("arrayfire") : part->provider_id;
            row.reason = part->reason;
            row.detail = part->detail;
        } else if (!expects_provider && !IsProviderComputePath(row.planned)) {
            // No provider is asked for the family: it runs where it is placed
            row.ran = row.planned;
        } else if (ended) {
            row.ran = "arrayfire";  // a provider part the run never dispatched
        }
        if (!row.idle && row.reason.empty() && (row.ran != row.expected || row.mixed)) {
            row.reason = row.planned_reason;
            row.detail = row.planned_detail;
        }
        // Above a planner's size limit the plan's ArrayFire is the path's own
        // design, and so is ArrayFire running it, when no provider call was
        // declined, failed or not served
        const bool planned_off = !row.planned.empty() && row.planned != row.expected && !row.size_limited;
        const bool ran_as_limited = row.size_limited && row.ran == "arrayfire" && !row.mixed &&
                                    row.declined + row.failed + row.not_served == 0;
        const bool ran_off = !row.ran.empty() && (row.ran != row.expected || row.mixed) && !ran_as_limited;
        row.deviation = expects_provider && (planned_off || ran_off);
        if (row.deviation && row.reason.empty() && row.detail.empty() && row.ran == "arrayfire" && !row.counted)
            row.detail = "the provider was never asked";
    }
    if (record.runtime_device.empty()) {
        const NeuralDeviceTarget bound = NeuralTargetOfExecutionContext(context);
        record.runtime_device =
            std::string(NeuralDevicePlatformName(bound.platform)) + ":" + std::to_string(bound.device_id);
    }
    return record;
}

// What a part of the record says after its name.
// plain (a person's first reading): "expected the NVIDIA provider, planned
//   ArrayFire, ran ArrayFire (0 provider calls, not served): Neural providers
//   turned off. Unset CYXWIZ_DISABLE_NEURAL_PROVIDERS and start again to use them."
// not plain (a log's or a gate's detail): the provider's id, and the reason's
//   code before its words.
inline std::string ComputePathRecordRowTail(const ComputePathRecordRow& row, bool plain) {
    using compute_path_detail::PathWord;
    std::string text = "expected " + PathWord(row.expected, plain);
    if (row.status == ComputePathStatusName(ComputePathStatus::Experimental)) text += " (experimental)";
    text += ", planned " + (row.planned.empty() ? std::string("at run time") : PathWord(row.planned, plain));
    if (row.idle) return text + ", did not run" + (row.detail.empty() ? std::string() : " (" + row.detail + ")");
    text += ", ran " + PathWord(row.ran, plain);
    if (row.mixed) text += ", some calls on ArrayFire";
    if (row.counted) {
        text += " (" + std::to_string(row.ran_count) + " provider calls";
        if (row.declined > 0) text += ", " + std::to_string(row.declined) + " declined";
        if (row.failed > 0) text += ", " + std::to_string(row.failed) + " failed";
        if (row.not_served > 0) text += ", not served";
        text += ")";
    }
    if (row.deviation || row.declined + row.failed > 0) {
        std::string why = plain ? std::string() : row.reason;
        if (!row.detail.empty() && row.detail != row.reason) why += (why.empty() ? "" : ": ") + row.detail;
        if (why.empty()) why = row.reason;  // no words for it: the code is better than nothing
        if (!why.empty()) text += ": " + why;
    } else if (row.size_limited) {
        // By design, and still said: which limit, and the sizes
        text += ": " + (plain ? std::string() : row.planned_reason + ": ") + row.planned_detail;
    }
    return text;
}

// One part of the record with its ids and codes, for a log or a gate:
// "networks: expected cyxwiz.nvidia-cublas-cell, planned arrayfire ...: provider_disabled: ..."
inline std::string ComputePathRecordRowText(const ComputePathRecordRow& row) {
    return (row.what.empty() ? row.family : row.what) + ": " + ComputePathRecordRowTail(row, false);
}

// The record's outcome in one line of plain words, for the dashboards and the
// log:
//   "Compute path as expected on CUDA: networks, Adam on the NVIDIA provider."
//   "Compute path off the expected path on CUDA (5 of 5 provider parts): networks, Adam, PPO sample, PPO loss,
//    PPO GAE: expected the NVIDIA provider, planned ArrayFire, ran ArrayFire (0 provider calls, not served):
//    Neural providers turned off. Unset CYXWIZ_DISABLE_NEURAL_PROVIDERS and start again to use them."
// A run that is not on the device that was picked says that and no more: every
// part is where it is because of the device, so the parts are not listed (the
// record's rows and codes keep them).
//   "The run was set for CUDA and ran on the CPU: CUDA is not verified on this PC. Verify it in
//    Preferences > Devices to train on it. 2 of its 2 provider parts are off the path expected on CUDA."
inline std::string ComputePathRecordLine(const ComputePathRecord& record) {
    using compute_path_detail::PathWord;
    if (record.rows.empty()) return {};
    const std::string device = rl_device::BackendPhrase(record.requested_device);
    size_t provider_rows = 0;
    for (const auto& row : record.rows)
        provider_rows += IsProviderComputePath(row.expected) || IsProviderComputePath(row.ran);
    if (!record.device_fallback.empty()) {
        const size_t off = record.Deviations();
        if (off == 0) return record.device_fallback;
        return record.device_fallback + " " + std::to_string(off) + " of its " +
               std::to_string(provider_rows) + (provider_rows == 1 ? " provider part is" : " provider parts are") +
               " off the path expected on " + device + ".";
    }
    if (record.Deviations() == 0) {
        if (provider_rows == 0) return "Compute path as expected on " + device + ": ArrayFire runs every part.";
        // Parts by the provider that runs them
        std::vector<std::pair<std::string, std::string>> by_provider;
        size_t pending = 0;
        std::string idle;  // "Adam did not run (no optimizer step was made)"
        for (const auto& row : record.rows) {
            if (!IsProviderComputePath(row.expected)) continue;
            if (row.idle) {
                idle += (idle.empty() ? "" : "; ") + (row.what.empty() ? row.family : row.what) + " did not run" +
                        (row.detail.empty() ? std::string() : " (" + row.detail + ")");
                continue;
            }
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
            text += std::string(i ? ";" : "") + " " + by_provider[i].second + " on " + PathWord(by_provider[i].first, true);
        if (by_provider.empty() && (pending > 0 || idle.empty())) text += " planned on its providers";
        if (pending > 0 && !by_provider.empty()) text += "; " + std::to_string(pending) + " not run yet";
        if (!idle.empty()) text += (by_provider.empty() && pending == 0 ? " " : "; ") + idle;
        const uint64_t off = record.CallsOffThePath();
        if (off > 0) text += " (" + std::to_string(off) + " provider calls declined, failed or not served)";
        // Parts left to ArrayFire above a size limit, by design: which, and why
        for (const auto& row : record.rows)
            if (row.size_limited && !row.planned_detail.empty())
                text += ". ArrayFire by design for " + (row.what.empty() ? row.family : row.what) + ": " +
                        row.planned_detail;
        return text + ".";
    }
    // A family can combine layers planned on ArrayFire and layers that
    // actually used a provider. A plan difference alone cannot prove absence.
    std::string text;
    if (record.OffExpectedPath()) {
        text = "Compute path off the expected path on " + device;
    } else {
        const bool used = std::any_of(record.rows.begin(), record.rows.end(), [](const auto& row) {
            return IsProviderComputePath(row.ran) || row.ran_count > 0;
        });
        text = "Compute path on " + device +
               (used ? ", experimental provider details" : ", without its experimental provider");
    }
    text += " (" + std::to_string(record.Deviations()) + " of " + std::to_string(provider_rows) + " provider parts):";
    // Parts that left their path the same way share one entry:
    // "networks, Adam, PPO sample: expected ..., ran ArrayFire: <why>"
    std::vector<std::pair<std::string, std::string>> by_tail;  // names, tail
    for (const auto& row : record.rows) {
        if (!row.deviation) continue;
        const std::string tail = ComputePathRecordRowTail(row, true);
        auto known = std::find_if(by_tail.begin(), by_tail.end(), [&tail](const auto& p) { return p.second == tail; });
        if (known == by_tail.end()) {
            by_tail.emplace_back(std::string(), tail);
            known = by_tail.end() - 1;
        }
        compute_path_detail::AppendName(known->first, row.what.empty() ? row.family : row.what);
    }
    // An entry that ends a sentence is followed by a space, not by "; "
    for (size_t i = 0; i < by_tail.size(); ++i)
        text += std::string(i == 0 || text.back() == '.' ? " " : "; ") + by_tail[i].first + ": " + by_tail[i].second;
    return text;
}

// The deviating parts with their ids and codes, in one line, for the log
// beside the plain line: "networks: expected cyxwiz.nvidia-cublas-cell, ...: provider_disabled: ...; Adam: ..."
inline std::string ComputePathRecordDeviationCodes(const ComputePathRecord& record) {
    std::string text;
    for (const auto& row : record.rows)
        if (row.deviation) text += (text.empty() ? "" : "; ") + ComputePathRecordRowText(row);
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
                        {"required", row.required},
                        {"size_limited", row.size_limited},
                        {"idle", row.idle}});
    }
    return {{"policy", record.policy},
            {"requested_device", record.requested_device},
            {"device_fallback", record.device_fallback},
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
// its provider, or that had a provider call declined, failed or not served.
// Each as ComputePathRecordRowText; empty when the run kept to the expected
// path. A gate or a test fails on any of them.
inline std::vector<std::string> ComputePathRecordViolations(const ComputePathRecord& record) {
    std::vector<std::string> violations;
    for (const auto& row : record.rows) {
        if (!row.required) continue;
        if (row.deviation || row.declined + row.failed + row.not_served > 0)
            violations.push_back(ComputePathRecordRowText(row));
    }
    return violations;
}

}  // namespace cyxwiz
