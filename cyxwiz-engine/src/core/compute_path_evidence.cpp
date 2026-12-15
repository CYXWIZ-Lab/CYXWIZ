#include "core/compute_path_evidence.h"
#include "core/compute_path_veto.h"

#include "core/fused_work_limit.h"
#include "algorithms/providers/neural_provider_modules.h"

#include <cyxwiz/gpu_execution_modes.h>
#include <cyxwiz/neural_provider.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <utility>

namespace cyxwiz {

namespace {

// The last ApplyComputePathEvidence's entries (LastAppliedComputePathEvidence)
std::mutex g_last_applied_mutex;
std::vector<ComputePathEvidenceApplied> g_last_applied;

bool IsGpuRoute(DeviceType type) {
    return type == DeviceType::CUDA || type == DeviceType::OPENCL || type == DeviceType::ONEAPI;
}

bool Vetoes(ComputePathEvidenceResult result) {
    return result == ComputePathEvidenceResult::Failed || result == ComputePathEvidenceResult::TimedOut ||
           result == ComputePathEvidenceResult::Crashed;
}

// What differs between the module an entry was checked against and the one
// loaded now; empty when they are the same module
std::string ModuleDifference(const ComputePathEvidence& entry, const std::optional<LoadedProviderModule>& loaded) {
    if (!loaded) return "no provider module is loaded for the device family now";
    if (loaded->provider_id != entry.provider_id)
        return "the loaded module carries " + loaded->provider_id + ", not " + entry.provider_id;
    if (loaded->sha256.empty() || entry.module_sha256.empty())
        return "the module's SHA-256 is not known, so the evidence cannot be tied to the loaded module";
    if (entry.module_file != loaded->file) return "checked " + entry.module_file + ", loaded " + loaded->file;
    if (entry.module_abi != loaded->abi)
        return "checked ABI " + std::to_string(entry.module_abi) + ", loaded ABI " + std::to_string(loaded->abi);
    if (entry.module_version != loaded->version)
        return "checked " + entry.module_version + ", loaded " + loaded->version;
    if (entry.module_sha256 != loaded->sha256) return "the module's SHA-256 differs from the one checked";
    return {};
}

std::string ProviderOnDevice(const std::string& provider_id, const NeuralDeviceTarget& target) {
    return provider_id + " on " + NeuralDevicePlatformName(target.platform) + " device " +
           std::to_string(target.device_id);
}

// "recurrent failed at parity: <detail>"
std::string CheckWords(const ComputePathEvidence& entry) {
    std::string words = entry.family + " " + (entry.result == ComputePathEvidenceResult::TimedOut ? "timed out"
                                              : entry.result == ComputePathEvidenceResult::Crashed ? "crashed"
                                                                                                    : "failed");
    if (!entry.stage.empty()) words += " at " + entry.stage;
    if (!entry.detail.empty()) words += ": " + entry.detail;
    return words;
}

// "2026-12-11" of "2026-12-11T01:22:03Z"; empty when it is not a date
std::string DayOf(const std::string& captured_at) {
    if (captured_at.size() < 10 || captured_at[4] != '-' || captured_at[7] != '-') return {};
    return captured_at.substr(0, 10);
}

}  // namespace

std::optional<LoadedProviderModule> LoadedProviderModuleNow(DeviceType platform) {
    const auto identity = provider_modules::DescribeNeuralProviderModule(platform);
    if (!identity || identity->provider_id.empty() || identity->version.empty()) return std::nullopt;
    LoadedProviderModule module;
    module.provider_id = identity->provider_id;
    module.file = identity->file_name;
    module.version = identity->version;
    module.abi = identity->abi;
    module.sha256 = identity->sha256;
    return module;
}

const char* ComputePathEvidenceUseName(ComputePathEvidenceUse use) {
    switch (use) {
        case ComputePathEvidenceUse::Vetoed: return "vetoed";
        case ComputePathEvidenceUse::Verified: return "verified";
        case ComputePathEvidenceUse::OtherModule: return "other_module";
        case ComputePathEvidenceUse::StaleRoute: return "stale_route";
        case ComputePathEvidenceUse::NotJudged: return "not_judged";
    }
    return "not_judged";
}

size_t ComputePathEvidenceSummary::Count(ComputePathEvidenceUse use) const {
    return static_cast<size_t>(std::count_if(entries.begin(), entries.end(),
                                             [use](const ComputePathEvidenceApplied& e) { return e.use == use; }));
}

std::string ComputePathEvidenceSummary::OutcomeLine() const {
    const auto join = [](const std::vector<std::string>& items) {
        std::string text;
        for (const auto& item : items) text += (text.empty() ? "" : ", ") + item;
        return text;
    };
    std::string line = "Provider checks applied: " + std::to_string(entries.size()) + " entries, " +
                       std::to_string(Count(ComputePathEvidenceUse::Verified)) + " verified";
    line += left_out.empty() ? ", no provider left out" : "; left out: " + join(left_out);
    if (!lifted.empty()) line += "; used again: " + join(lifted);
    if (const size_t other = Count(ComputePathEvidenceUse::OtherModule))
        line += "; " + std::to_string(other) + " not verified for the module loaded now";
    if (const size_t stale = Count(ComputePathEvidenceUse::StaleRoute))
        line += "; " + std::to_string(stale) + " on a route whose evidence is not current";
    if (const size_t none = Count(ComputePathEvidenceUse::NotJudged))
        line += "; " + std::to_string(none) + " absent or not checked";
    return line;
}

ComputePathEvidenceSummary ApplyComputePathEvidence(const RouteQualificationSnapshot& snapshot,
                                                    const std::vector<DeviceInfo>& devices,
                                                    const LoadedProviderModuleLookup& loaded) {
    ComputePathEvidenceSummary summary;
    // Per provider and device: the checks that leave it out, and whether one
    // passed for the module loaded now
    struct Verdict {
        std::string provider_id;
        NeuralDeviceTarget target;
        std::vector<std::string> failed;
        std::vector<ComputePathEvidence> failed_entries;  // what NarrowedVetoFamilies reads
        bool verified = false;
    };
    std::vector<Verdict> verdicts;
    const auto verdict_of = [&verdicts](const std::string& provider_id, const NeuralDeviceTarget& target) -> Verdict& {
        for (auto& verdict : verdicts)
            if (verdict.provider_id == provider_id && SameNeuralDeviceTarget(verdict.target, target)) return verdict;
        verdicts.push_back({provider_id, target, {}, {}, false});
        return verdicts.back();
    };
    // The loaded module, asked once per device family and only when needed
    std::map<DeviceType, std::optional<LoadedProviderModule>> modules;
    const auto module_of = [&](DeviceType platform) -> const std::optional<LoadedProviderModule>& {
        auto found = modules.find(platform);
        if (found == modules.end()) found = modules.emplace(platform, loaded ? loaded(platform) : std::nullopt).first;
        return found->second;
    };

    std::vector<MeasuredFusedSpeed> measured;
    for (const auto& record : snapshot.routes) {
        if (!IsGpuRoute(record.type) || record.compute_paths.empty()) continue;
        const NeuralDeviceTarget target{record.type, record.device_id};
        // The snapshot's own rules decide whether the route's evidence is
        // current: the discovered route of that ordinal, its physical
        // identity, the runtime pack, the driver, the operation contract
        std::string stale;
        const auto route = std::find_if(devices.begin(), devices.end(), [&](const DeviceInfo& device) {
            return device.type == record.type && device.device_id == record.device_id;
        });
        if (route == devices.end()) {
            stale = "the device is not among the routes discovered now";
        } else {
            const RouteQualificationDecision decision = EvaluateRouteQualification(*route, snapshot);
            if (!decision.qualified) stale = decision.message;
        }
        for (const auto& entry : record.compute_paths) {
            ComputePathEvidenceApplied applied;
            applied.type = record.type;
            applied.device_id = record.device_id;
            applied.family = entry.family;
            applied.provider_id = entry.provider_id;
            applied.result = entry.result;
            const bool judges = Vetoes(entry.result) || entry.result == ComputePathEvidenceResult::Verified;
            if (!stale.empty()) {
                applied.use = ComputePathEvidenceUse::StaleRoute;
                applied.why = stale;
            } else if (!judges) {
                applied.use = ComputePathEvidenceUse::NotJudged;
            } else if (std::string difference = ModuleDifference(entry, module_of(record.type));
                       !difference.empty()) {
                applied.use = ComputePathEvidenceUse::OtherModule;
                applied.why = std::move(difference);
            } else if (Vetoes(entry.result)) {
                applied.use = ComputePathEvidenceUse::Vetoed;
                auto& verdict = verdict_of(entry.provider_id, target);
                verdict.failed.push_back(CheckWords(entry));
                verdict.failed_entries.push_back(entry);
            } else {
                applied.use = ComputePathEvidenceUse::Verified;
                verdict_of(entry.provider_id, target).verified = true;
                // The fused kernels' speed here, for the planners' size limits
                if (entry.family == GpuOperationFamilyName(GpuOperationFamily::FusedMlp) &&
                    entry.fused_speed.Measured())
                    measured.push_back({target, entry.fused_speed.faster_up_to, record.display_name,
                                        DayOf(snapshot.captured_at)});
            }
            summary.entries.push_back(std::move(applied));
        }
    }

    SetMeasuredFusedSpeeds(std::move(measured));

    auto& registry = NeuralProviderRegistry::Instance();
    for (const auto& verdict : verdicts) {
        if (!verdict.failed.empty()) {
            // Wrong numbers in some families leave the provider out for those
            // families only; a timeout, a crash or a failed device probe
            // leaves it out for every operation (NarrowedVetoFamilies)
            std::vector<std::string> families = NarrowedVetoFamilies(verdict.failed_entries);
            std::string detail = "Verify found its ";
            for (size_t i = 0; i < verdict.failed.size(); ++i)
                detail += (i == 0 ? "" : "; ") + verdict.failed[i];
            if (families.empty()) {
                detail += ". It is left out on this device for every operation until a Verify passes with this module";
            } else {
                detail += ". It is left out on this device for ";
                for (size_t i = 0; i < families.size(); ++i) detail += (i == 0 ? "" : ", ") + families[i];
                detail += " until a Verify passes with this module; its other operations still run on it";
            }
            registry.MarkFailedVerification(verdict.provider_id, verdict.target, detail, std::move(families));
            summary.left_out.push_back(ProviderOnDevice(verdict.provider_id, verdict.target));
        } else if (verdict.verified && registry.FailedVerification(verdict.provider_id, verdict.target)) {
            registry.ClearFailedVerification(verdict.provider_id, verdict.target);
            summary.lifted.push_back(ProviderOnDevice(verdict.provider_id, verdict.target));
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_last_applied_mutex);
        g_last_applied = summary.entries;
    }
    return summary;
}

std::vector<ComputePathEvidenceApplied> LastAppliedComputePathEvidence() {
    std::lock_guard<std::mutex> lock(g_last_applied_mutex);
    return g_last_applied;
}

}  // namespace cyxwiz
