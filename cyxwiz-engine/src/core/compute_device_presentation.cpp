#include "compute_device_presentation.h"
#include "core/compute_path_veto.h"

#include <cyxwiz/device.h>
#include <cyxwiz/gpu_execution_modes.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace cyxwiz {
namespace {

const char* RouteLabel(DeviceType type) {
    switch (type) {
        case DeviceType::CPU: return "CPU";
        case DeviceType::CUDA: return "CUDA";
        case DeviceType::OPENCL: return "OpenCL";
        case DeviceType::ONEAPI: return "oneAPI";
        case DeviceType::METAL: return "Metal";
        case DeviceType::VULKAN: return "Vulkan";
    }
    return "Unknown";
}

const char* KindLabel(DeviceKind kind) {
    switch (kind) {
        case DeviceKind::CPU: return "CPU";
        case DeviceKind::GPU: return "GPU";
        case DeviceKind::Accelerator: return "Accelerator";
        case DeviceKind::Unknown: break;
    }
    return "Unknown";
}

const char* ConfidenceLabel(DeviceIdentityConfidence confidence) {
    switch (confidence) {
        case DeviceIdentityConfidence::StableHardware: return "Stable hardware";
        case DeviceIdentityConfidence::ProviderReported: return "Provider reported";
        case DeviceIdentityConfidence::BackendLocal: return "Backend local";
        case DeviceIdentityConfidence::Unknown: break;
    }
    return "Unknown";
}

const char* MetadataLabel(DeviceMetadataStatus status) {
    switch (status) {
        case DeviceMetadataStatus::Available: return "Available";
        case DeviceMetadataStatus::Unsupported: return "Not reported by this runtime";
        case DeviceMetadataStatus::Failed: return "Query failed";
        case DeviceMetadataStatus::NotQueried: break;
    }
    return "Not queried";
}

std::string Lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](char c) {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    });
    return value;
}

std::string FormatMs(double ms) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), ms < 1.0 ? "%.2f ms" : "%.1f ms", ms);
    return buffer;
}

std::string FormatGb(size_t bytes) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.1f GB",
                  static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
    return buffer;
}

std::string RouteName(const ComputeRouteInput& input) {
    if (input.device && input.device->name_known &&
        !input.device->name_is_fallback) {
        return DeviceDisplayName(input.device->name);
    }
    if (input.evidence && !input.evidence->display_name.empty()) {
        return DeviceDisplayName(input.evidence->display_name);
    }
    return {};
}

std::string RouteFingerprint(const ComputeRouteInput& input) {
    if (input.device && input.device->physical_fingerprint_known) {
        return Lower(input.device->physical_fingerprint);
    }
    if (input.evidence) return Lower(input.evidence->physical_fingerprint);
    return {};
}

DeviceKind RouteKind(const ComputeRouteInput& input) {
    if (input.type == DeviceType::CPU) return DeviceKind::CPU;
    if (input.device && input.device->kind != DeviceKind::Unknown) {
        return input.device->kind;
    }
    if (input.evidence && input.evidence->device_kind_known) {
        return input.evidence->device_kind;
    }
    return DeviceKind::Unknown;
}

int RouteOrder(DeviceType type, bool cpu_card) {
    if (cpu_card) {
        switch (type) {
            case DeviceType::CPU: return 0;
            case DeviceType::OPENCL: return 1;
            case DeviceType::ONEAPI: return 2;
            default: return 3;
        }
    }
    switch (type) {
        case DeviceType::CUDA: return 0;
        case DeviceType::OPENCL: return 1;
        case DeviceType::ONEAPI: return 2;
        case DeviceType::CPU: return 3;
        default: return 4;
    }
}

int PreferenceRank(DeviceType type) {
    switch (type) {
        case DeviceType::CUDA: return 0;
        case DeviceType::OPENCL: return 1;
        case DeviceType::CPU: return 2;
        case DeviceType::ONEAPI: return 3;
        default: return 4;
    }
}

void AddDetail(std::vector<ComputeDetail>& details, const char* key,
               const std::string& value) {
    if (!value.empty()) details.emplace_back(key, value);
}

std::string OperationsSummary(const RouteQualificationRecord& e) {
    std::ostringstream out;
    out << e.pass_count << " passed";
    if (e.failure_count > 0) out << ", " << e.failure_count << " failed";
    if (e.timeout_count > 0) out << ", " << e.timeout_count << " timed out";
    if (e.crash_count > 0) out << ", " << e.crash_count << " crashed";
    if (e.unavailable_count > 0) out << ", " << e.unavailable_count << " unavailable";
    if (e.not_run_count > 0) out << ", " << e.not_run_count << " not run";
    out << " of " << e.operation_count;
    return out.str();
}

// ---- The GPU provider of a route ---------------------------------------------

// A provider as a person names it; one this Engine does not ship (a
// plugin's) by its id. Local: the installer links no backend or compiler.
std::string ProviderName(const std::string& provider_id) {
    if (provider_id == compute_path_provider::Nvidia) return "NVIDIA provider";
    if (provider_id == compute_path_provider::Opencl) return "OpenCL provider";
    if (provider_id == compute_path_provider::Oneapi) return "oneAPI provider";
    return "provider " + provider_id;
}

// What a check covers, in three forms: the check's row under Details, a
// part of "Runs ... on this device", and the progress text
struct FamilyWords {
    const char* family;
    const char* check;     // "Recurrent layers (RNN, LSTM, GRU)"
    const char* runs;      // "recurrent layers"; null: not a part a model runs
    const char* progress;  // "recurrent layers"
};

constexpr FamilyWords kFamilyWords[] = {
    {"device_probe", "Device access", nullptr, "device access"},
    {"recurrent", "Recurrent layers (RNN, LSTM, GRU)", "recurrent layers", "recurrent layers"},
    {"fused_attention", "Attention", "attention", "attention"},
    {"convolution_2d", "Conv2D", "Conv2D", "Conv2D"},
    {"fused_mlp", "RL networks (fused MLP)", "RL networks", "RL networks"},
    {"joint_adam", "Adam (joint step)", "Adam", "Adam"},
    {"ppo_sample", "PPO sampling", "PPO", "PPO sampling"},
    {"ppo_loss", "PPO loss", "PPO", "PPO loss"},
    {"ppo_gae", "PPO advantages (GAE)", "PPO", "PPO advantages"},
};

const FamilyWords* WordsOf(const std::string& family) {
    for (const auto& words : kFamilyWords)
        if (family == words.family) return &words;
    return nullptr;
}

std::string CheckLabel(const std::string& family) {
    const FamilyWords* words = WordsOf(family);
    return words ? words->check : family;
}

std::string ProgressPhrase(const std::string& family) {
    const FamilyWords* words = WordsOf(family);
    return words ? words->progress : family;
}

// "a", "a and b", "a, b and c"
std::string JoinWords(const std::vector<std::string>& items) {
    std::string text;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0) text += i + 1 == items.size() ? " and " : ", ";
        text += items[i];
    }
    return text;
}

// The largest relative difference a check accepts, as words: "0.0001"
std::string LimitWords() {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%g", kComputePathCheckTolerance);
    return buffer;
}

std::string FormatDifference(double value) {
    if (value == 0.0) return "0";
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), value < 0.01 ? "%.1e" : "%.2g", value);
    return buffer;
}

std::string FormatCheckTime(double ms) {
    char buffer[32];
    if (ms >= 1000.0) std::snprintf(buffer, sizeof(buffer), "%.2f s", ms / 1000.0);
    else std::snprintf(buffer, sizeof(buffer), "%.0f ms", ms);
    return buffer;
}

std::string FormatTotalTime(double ms) {
    char buffer[32];
    if (ms >= 1000.0) std::snprintf(buffer, sizeof(buffer), "%.1f s", ms / 1000.0);
    else std::snprintf(buffer, sizeof(buffer), "%.0f ms", ms);
    return buffer;
}

// "2026-12-03T23:14:14Z" -> "2026-12-03 23:14 UTC"; another form as it is
std::string FormatCheckedAt(const std::string& stamp) {
    if (stamp.size() >= 16 && stamp[10] == 'T' && stamp.back() == 'Z') {
        return stamp.substr(0, 10) + " " + stamp.substr(11, 5) + " UTC";
    }
    return stamp;
}

std::string ShortSha(const std::string& sha) {
    return sha.size() > 24 ? sha.substr(0, 12) + "..." + sha.substr(sha.size() - 8) : sha;
}

// A module's Version() string, split: "cyxwiz.nvidia-cublas-cell
// 0.8.0-conv2d / CUDA runtime 12060 / cuBLAS 120600 / devices 1 / sm_61"
struct ModuleVersion {
    std::string full;      // "0.8.0-conv2d"
    std::string short_;    // "0.8.0"
    std::string built_for; // "CUDA runtime 12.6 · cuBLAS 12.6 · 1 device · sm_61"
};

// The toolkits' version numbers as people write them: CUDA's runtime
// 12060 = 12.6, cuBLAS 120600 = 12.6.0 (12.6)
std::string ReadableSegment(const std::string& segment) {
    const auto number_after = [&segment](const std::string& prefix, int& value) {
        if (segment.rfind(prefix, 0) != 0) return false;
        const std::string digits = segment.substr(prefix.size());
        if (digits.empty() || !std::all_of(digits.begin(), digits.end(),
                                           [](char c) { return std::isdigit(static_cast<unsigned char>(c)); })) {
            return false;
        }
        value = std::atoi(digits.c_str());
        return true;
    };
    int value = 0;
    if (number_after("CUDA runtime ", value) && value >= 1000) {
        return "CUDA runtime " + std::to_string(value / 1000) + "." + std::to_string((value % 1000) / 10);
    }
    if (number_after("cuBLAS ", value) && value >= 10000) {
        return "cuBLAS " + std::to_string(value / 10000) + "." + std::to_string((value % 10000) / 100);
    }
    if (number_after("devices ", value)) return std::to_string(value) + (value == 1 ? " device" : " devices");
    if (number_after("OpenCL GPU devices ", value)) {
        return std::to_string(value) + (value == 1 ? " OpenCL GPU device" : " OpenCL GPU devices");
    }
    return segment;
}

ModuleVersion SplitModuleVersion(const std::string& provider_id, const std::string& version) {
    ModuleVersion out;
    std::vector<std::string> segments;
    size_t start = 0;
    while (start <= version.size()) {
        size_t end = version.find(" / ", start);
        if (end == std::string::npos) end = version.size();
        if (end > start) segments.push_back(version.substr(start, end - start));
        start = end + 3;
    }
    if (segments.empty()) return out;
    std::string head = segments.front();
    if (!provider_id.empty() && head.rfind(provider_id + " ", 0) == 0) head.erase(0, provider_id.size() + 1);
    out.full = head;
    out.short_ = head.substr(0, head.find('-'));
    for (size_t i = 1; i < segments.size(); ++i) {
        out.built_for += (i > 1 ? " \xC2\xB7 " : "") + ReadableSegment(segments[i]);
    }
    return out;
}

bool Vetoes(ComputePathEvidenceResult result) {
    return result == ComputePathEvidenceResult::Failed || result == ComputePathEvidenceResult::TimedOut ||
           result == ComputePathEvidenceResult::Crashed;
}

std::string CheckResultWords(const ComputePathEvidence& entry) {
    switch (entry.result) {
        case ComputePathEvidenceResult::Verified: return "Verified";
        case ComputePathEvidenceResult::TimedOut: return "Timed out";
        case ComputePathEvidenceResult::Crashed: return "Crashed";
        case ComputePathEvidenceResult::Absent: return "Not installed";
        case ComputePathEvidenceResult::NotChecked: return "Not checked";
        case ComputePathEvidenceResult::Failed: break;
    }
    if (entry.stage == "parity") return "Failed: wrong result";
    if (entry.stage == "path") return "Failed: did not run on the provider";
    if (entry.stage == "sample") return "Failed: error";
    if (entry.stage == "contract") return "Failed: declined";
    return "Failed";
}

ComputeRouteStatus CheckStatus(ComputePathEvidenceResult result) {
    if (result == ComputePathEvidenceResult::Verified) return ComputeRouteStatus::Verified;
    if (Vetoes(result)) return ComputeRouteStatus::Failed;
    return ComputeRouteStatus::NotVerifiedYet;
}

// The first sentence of a failed provider line: what failed, in plain words
std::string FailureSentence(const ComputePathEvidence& entry) {
    const std::string what = CheckLabel(entry.family);
    switch (entry.result) {
        case ComputePathEvidenceResult::TimedOut: return what + " did not finish its check in time.";
        case ComputePathEvidenceResult::Crashed: return "The check of " + what + " crashed.";
        default: break;
    }
    if (entry.stage == "parity") {
        return entry.largest_difference > 0.0
                   ? what + " gave a wrong result (largest difference " + FormatDifference(entry.largest_difference) +
                         ", limit " + LimitWords() + ")."
                   : what + " gave a wrong result.";
    }
    if (entry.stage == "path") return what + " did not run on the provider.";
    if (entry.stage == "contract") return "The provider declined " + what + ".";
    return what + " stopped with an error.";
}

const char* StateWords(ComputeProviderState state) {
    switch (state) {
        case ComputeProviderState::Verified: return "verified";
        case ComputeProviderState::Failed: return "failed its check";
        case ComputeProviderState::TimedOut: return "timed out";
        case ComputeProviderState::Crashed: return "crashed";
        case ComputeProviderState::Verifying: return "being checked";
        case ComputeProviderState::NotCheckedYet: return "not checked yet";
        case ComputeProviderState::NotInstalled: return "not installed";
        case ComputeProviderState::OtherModule: return "checked with another module";
    }
    return "not checked yet";
}

ComputeRouteStatus StateStatus(ComputeProviderState state) {
    switch (state) {
        case ComputeProviderState::Verified: return ComputeRouteStatus::Verified;
        case ComputeProviderState::Failed:
        case ComputeProviderState::TimedOut:
        case ComputeProviderState::Crashed: return ComputeRouteStatus::Failed;
        case ComputeProviderState::Verifying: return ComputeRouteStatus::Verifying;
        default: break;
    }
    return ComputeRouteStatus::NotVerifiedYet;
}

// The provider the registry of record expects on a device family, with
// whether every entry of it there is experimental; empty for a family no
// provider serves (the CPU, Metal, Vulkan)
std::pair<std::string, bool> ExpectedProvider(DeviceType type) {
    std::string provider_id;
    bool experimental = true;
    for (const auto& entry : kDeclaredComputePaths) {
        if (entry.device != type || !ComputePathRunsOnProvider(entry)) continue;
        if (provider_id.empty()) provider_id = entry.provider_id;
        if (entry.status != ComputePathStatus::Experimental) experimental = false;
    }
    return {provider_id, !provider_id.empty() && experimental};
}

// A module entry for the provider: the route's own evidence first, else
// another route's that checked the same provider (the OpenCL module serves
// both GPUs of a machine)
const ComputePathEvidence* ModuleEntry(const ComputeRouteInput& input, const std::vector<ComputeRouteInput>& all,
                                       const std::string& provider_id) {
    const auto with_module = [&provider_id](const ComputeRouteInput& route) -> const ComputePathEvidence* {
        if (!route.evidence) return nullptr;
        for (const auto& entry : route.evidence->compute_paths)
            if (entry.provider_id == provider_id && !entry.module_version.empty()) return &entry;
        return nullptr;
    };
    if (const auto* own = with_module(input)) return own;
    for (const auto& other : all)
        if (other.type == input.type)
            if (const auto* entry = with_module(other)) return entry;
    return nullptr;
}

std::optional<ComputeProviderView> BuildProvider(const ComputeRouteInput& input,
                                                 const std::vector<ComputeRouteInput>& all,
                                                 const std::string& route_label) {
    // A processor route (also OpenCL on a CPU device) has no GPU provider
    if (RouteKind(input) == DeviceKind::CPU) return std::nullopt;
    static const std::vector<ComputePathEvidence> kNone;
    const auto& entries = input.evidence ? input.evidence->compute_paths : kNone;

    const auto expected = ExpectedProvider(input.type);
    std::string provider_id = expected.first;
    bool experimental = expected.second;
    if (!entries.empty()) {
        provider_id = entries.front().provider_id;
        experimental = std::all_of(entries.begin(), entries.end(),
                                   [](const ComputePathEvidence& e) { return e.status == "experimental"; });
    }
    if (provider_id.empty()) return std::nullopt;

    ComputeProviderView view;
    const ComputePathEvidence* module = ModuleEntry(input, all, provider_id);
    const ModuleVersion version = module ? SplitModuleVersion(provider_id, module->module_version) : ModuleVersion{};
    const std::string bare_name = ProviderName(provider_id);
    const std::string suffix = experimental ? " (experimental)" : "";
    const std::string pack = route_label + " pack";
    const std::string used_as_before = " Verify again to check the provider; until then it is used as before.";

    // What the Engine did with the checks: per entry, by family
    const auto use_of = [&input](const ComputePathEvidence& entry) -> const ComputePathEvidenceApplied* {
        for (const auto& applied : input.provider_use)
            if (applied.type == input.type && applied.device_id == input.device_id &&
                applied.family == entry.family && applied.provider_id == entry.provider_id) {
                return &applied;
            }
        return nullptr;
    };
    const ComputePathEvidenceApplied* stale = nullptr;
    const ComputePathEvidenceApplied* other_module = nullptr;
    bool vetoed = false;
    for (const auto& entry : entries) {
        const auto* applied = use_of(entry);
        if (!applied) continue;
        if (applied->use == ComputePathEvidenceUse::StaleRoute && !stale) stale = applied;
        if (applied->use == ComputePathEvidenceUse::OtherModule && !other_module) other_module = applied;
        if (applied->use == ComputePathEvidenceUse::Vetoed) vetoed = true;
    }
    const auto first_failed = std::find_if(entries.begin(), entries.end(),
                                           [](const ComputePathEvidence& e) { return Vetoes(e.result); });
    const bool all_absent = !entries.empty() &&
        std::all_of(entries.begin(), entries.end(), [](const ComputePathEvidence& e) {
            return e.result == ComputePathEvidenceResult::Absent;
        });
    const size_t verified = static_cast<size_t>(std::count_if(
        entries.begin(), entries.end(),
        [](const ComputePathEvidence& e) { return e.result == ComputePathEvidenceResult::Verified; }));

    std::string result_detail;
    if (input.verifying) {
        view.state = ComputeProviderState::Verifying;
        view.text = "Each part the provider runs is compared with ArrayFire on the processor.";
        result_detail = "Being checked";
    } else if (entries.empty()) {
        view.state = ComputeProviderState::NotCheckedYet;
        if (!input.evidence) {
            view.state_text = "checked when you verify the route";
        } else if (input.evidence->certified) {
            view.text = "This route was verified before provider checks existed." + used_as_before;
        } else {
            view.state_text = "checked once the route passes Verify";
        }
        result_detail = "Not checked yet";
    } else if (stale) {
        view.state = ComputeProviderState::NotCheckedYet;
        view.text = "Its saved check does not apply to this device now (" + stale->why + ")." + used_as_before;
        result_detail = "Not current: " + stale->why;
    } else if (first_failed != entries.end() && (vetoed || !other_module)) {
        view.state = first_failed->result == ComputePathEvidenceResult::TimedOut ? ComputeProviderState::TimedOut
                     : first_failed->result == ComputePathEvidenceResult::Crashed ? ComputeProviderState::Crashed
                                                                                   : ComputeProviderState::Failed;
        std::vector<std::string> also;
        for (auto it = std::next(first_failed); it != entries.end(); ++it)
            if (Vetoes(it->result)) also.push_back(CheckLabel(it->family));
        view.text = FailureSentence(*first_failed);
        if (!also.empty()) view.text += " Also failed: " + JoinWords(also) + ".";
        if (NarrowedVetoFamilies(entries).empty()) {
            view.text += " The provider is left out on this device for every operation, and ArrayFire runs them "
                         "instead, which is slower. Update the " + pack + ", then Verify again.";
        } else {
            view.text += " The provider is left out on this device for the failed operations only, and ArrayFire "
                         "runs those; its other operations still run on it. Update the " + pack +
                         ", then Verify again.";
        }
        view.badge = "Provider failed";
        result_detail = CheckResultWords(*first_failed);
        if (first_failed->result == ComputePathEvidenceResult::Failed && !first_failed->stage.empty())
            result_detail = "Failed at " + first_failed->stage;
        result_detail += ": left out on this device";
    } else if (other_module) {
        view.state = ComputeProviderState::OtherModule;
        view.text = "Verify checked another module than the one loaded now (" + other_module->why +
                    "). Verify again to check this one; until then it is used as before.";
        result_detail = "Checked another module: " + other_module->why;
    } else if (all_absent) {
        view.state = ComputeProviderState::NotInstalled;
        view.text = "ArrayFire runs every layer on this device.";
        result_detail = "Not installed";
        if (!entries.front().detail.empty()) result_detail += ": " + entries.front().detail;
    } else if (verified > 0) {
        view.state = ComputeProviderState::Verified;
        std::vector<std::string> runs, not_checked;
        const auto verified_here = [&entries](const char* family) {
            return std::any_of(entries.begin(), entries.end(), [family](const ComputePathEvidence& entry) {
                return entry.family == family && entry.result == ComputePathEvidenceResult::Verified;
            });
        };
        for (const auto& entry : entries) {
            const FamilyWords* words = WordsOf(entry.family);
            std::string part = words ? (words->runs ? words->runs : "") : entry.family;
            // A word several checks share ("PPO": sampling, the loss and the
            // advantages) only when all of them are verified here; else the
            // check's own ("PPO advantages"), so a part is never overstated
            if (words && words->runs &&
                std::any_of(std::begin(kFamilyWords), std::end(kFamilyWords), [&](const FamilyWords& other) {
                    return other.runs && std::string(other.runs) == words->runs && !verified_here(other.family);
                })) {
                part = words->progress;
            }
            if (part.empty()) continue;
            auto& list = entry.result == ComputePathEvidenceResult::Verified ? runs : not_checked;
            if (std::find(list.begin(), list.end(), part) == list.end()) list.push_back(part);
        }
        view.text = runs.empty() ? "Its device access is verified on this device."
                                 : "Runs " + JoinWords(runs) + " on this device.";
        if (!not_checked.empty()) view.text += " Not checked: " + JoinWords(not_checked) + ".";
        result_detail = "Verified: " + std::to_string(verified) + " of " + std::to_string(entries.size()) + " checks";
    } else {
        view.state = ComputeProviderState::NotCheckedYet;
        view.text = "Verify could not check it." + used_as_before;
        result_detail = "Not checked";
    }
    if (view.state_text.empty()) view.state_text = StateWords(view.state);
    view.status = StateStatus(view.state);
    // A provider that is not there has no version to show
    view.name = bare_name + (version.short_.empty() || view.state == ComputeProviderState::NotInstalled
                                 ? std::string()
                                 : " " + version.short_) +
                suffix;

    auto& d = view.details;
    AddDetail(d, "Provider", bare_name + " (" + provider_id + "), " + (experimental ? "experimental" : "shipped"));
    AddDetail(d, "Result", result_detail);
    if (module) {
        AddDetail(d, "Module file", module->module_file);
        AddDetail(d, "Version", version.full + (module->module_abi > 0
                                                     ? " \xC2\xB7 ABI " + std::to_string(module->module_abi)
                                                     : std::string()));
        AddDetail(d, "SHA-256", ShortSha(module->module_sha256));
        AddDetail(d, "Built for", version.built_for);
    }
    if (!entries.empty()) {
        AddDetail(d, "Checked at", FormatCheckedAt(input.checked_at));
        double total_ms = 0.0;
        for (const auto& entry : entries) total_ms += entry.check_ms;
        if (total_ms > 0.0) AddDetail(d, "Check time", FormatTotalTime(total_ms));
    }
    if (stale) AddDetail(d, "Why not applied", stale->why);
    else if (other_module) AddDetail(d, "Module difference", other_module->why);

    bool process_ended = false;
    std::string ended_in;
    for (const auto& entry : entries) {
        ComputeProviderCheckRow row;
        row.what = CheckLabel(entry.family);
        row.result = CheckResultWords(entry);
        row.status = CheckStatus(entry.result);
        const bool compared = entry.result == ComputePathEvidenceResult::Verified ||
            (entry.result == ComputePathEvidenceResult::Failed && entry.stage == "parity");
        if (compared) row.largest_difference = FormatDifference(entry.largest_difference);
        if (entry.check_ms > 0.0) row.check_time = FormatCheckTime(entry.check_ms);
        if (entry.result != ComputePathEvidenceResult::Verified) {
            row.detail = entry.stage.empty() ? entry.detail
                                             : entry.detail.empty() ? "At " + entry.stage
                                                                    : "At " + entry.stage + ": " + entry.detail;
        }
        if ((entry.result == ComputePathEvidenceResult::TimedOut ||
             entry.result == ComputePathEvidenceResult::Crashed) && !process_ended) {
            process_ended = true;
            ended_in = row.what;
        }
        view.checks.push_back(std::move(row));
    }
    if (!view.checks.empty()) {
        view.checks_note = "Limit: " + LimitWords() +
                           " of the largest value. Device access must match exactly.";
        if (process_ended) {
            view.checks_note += " The check process ended in " + ended_in + "; the checks after it did not run.";
        }
    }
    return view;
}

void Classify(const ComputeRouteInput& input, ComputeRouteView& view) {
    if (input.verifying) {
        view.status = ComputeRouteStatus::Verifying;
        const auto& p = input.verify_progress;
        if (p && p->provider_check_count > 0) {
            view.summary = "Checking the " + ProviderName(p->provider_id) + ": " +
                           ProgressPhrase(p->provider_family) + " (" + std::to_string(p->provider_check_index) +
                           " of " + std::to_string(p->provider_check_count) + "). The " +
                           std::to_string(p->operation_count) + " operations passed.";
        } else {
            view.summary = "Running the verification check in an isolated process...";
        }
        return;
    }
    if (!input.evidence) {
        view.status = ComputeRouteStatus::NotVerifiedYet;
        view.summary = input.device
            ? "Detected on this machine. Verify this route before training on it."
            : "No saved verification result for this route.";
        return;
    }
    const auto& e = *input.evidence;
    const std::string op = e.failure.operation.empty()
        ? std::string("an operation") : e.failure.operation;
    const std::string passed = std::to_string(e.pass_count) + " of " +
        std::to_string(e.operation_count) + " operations passed";
    if (e.certified) {
        view.status = ComputeRouteStatus::Verified;
        view.summary = "All " + std::to_string(e.operation_count) +
            " operations passed";
        if (e.benchmark_median_iteration_ms > 0.0) {
            view.summary += " · median " + FormatMs(e.benchmark_median_iteration_ms);
        }
        view.summary += ".";
        return;
    }
    if (e.crash_count > 0) {
        view.status = ComputeRouteStatus::NotSupported;
        view.summary = "Crashed during verification in " + op + "; " + passed +
            ". The Engine kept running and this route is disabled.";
        return;
    }
    if (e.failure.category == RouteFailureCategory::ProviderMissing ||
        e.failure.category == RouteFailureCategory::DependencyMissing) {
        view.status = ComputeRouteStatus::NeedsDriverUpdate;
        view.summary = (e.failure.observed_fact.empty()
                            ? std::string("The device driver or runtime is missing")
                            : e.failure.observed_fact) +
            ". Install or update the device driver, then verify again.";
        return;
    }
    view.status = ComputeRouteStatus::Failed;
    if (e.timeout_count > 0) {
        const int seconds = e.failure.timeout_ms / 1000;
        view.summary = "Timed out in " + op +
            (seconds > 0 ? " after " + std::to_string(seconds) + " s" : "") +
            "; " + passed + ".";
    } else {
        view.summary = "Failed in " + op + "; " + passed + ".";
    }
}

void FillDetails(const ComputeRouteInput& input, ComputeRouteView& view) {
    auto& d = view.details;
    AddDetail(d, "Backend", RouteLabel(input.type));
    AddDetail(d, "Backend device ID", std::to_string(input.device_id));
    AddDetail(d, "Pack", view.pack_label);
    if (input.evidence) AddDetail(d, "Pack ID", input.evidence->pack_id);
    if (input.device) {
        const auto& dev = *input.device;
        AddDetail(d, "Name", dev.name);
        std::string source = input.evidence && !input.evidence->identity_source.empty()
            ? input.evidence->identity_source
            : dev.name_is_fallback ? "Fallback label" : "Provider metadata";
        AddDetail(d, "Name source", source);
        AddDetail(d, "Device kind", KindLabel(dev.kind));
        AddDetail(d, "Identity", ConfidenceLabel(dev.identity_confidence));
        AddDetail(d, "Provider", dev.provider_known ? dev.provider : "Unknown");
        AddDetail(d, "Driver", dev.driver_version_known ? dev.driver_version : "Unknown");
        if (dev.pci_location_known) {
            char pci[32];
            std::snprintf(pci, sizeof(pci), "%04x:%02x:%02x.%x", dev.pci_domain,
                          dev.pci_bus, dev.pci_device, dev.pci_function);
            AddDetail(d, "PCI", pci);
        } else {
            AddDetail(d, "PCI", "Unknown");
        }
        AddDetail(d, "Physical identity", dev.physical_fingerprint_known
                                              ? dev.physical_fingerprint : "Unknown");
        AddDetail(d, "Metadata", MetadataLabel(dev.metadata_status));
        AddDetail(d, "Selectable", dev.device_selectable ? "Yes" : "No");
        if (dev.memory_total_known) {
            AddDetail(d, "Memory", dev.memory_available_known
                ? FormatGb(dev.memory_total) + " total, " +
                      FormatGb(dev.memory_available) + " available"
                : FormatGb(dev.memory_total) + " total, available unknown");
        } else {
            AddDetail(d, "Memory", "Unknown");
        }
    } else if (input.evidence) {
        AddDetail(d, "Name", input.evidence->display_name);
        AddDetail(d, "Physical identity", input.evidence->physical_fingerprint);
        AddDetail(d, "Provider", input.evidence->provider);
        AddDetail(d, "Driver", input.evidence->driver_version);
    }
    if (input.selection) {
        AddDetail(d, "Training authorization", input.selection->training_authorization);
        AddDetail(d, "Qualification evidence", input.selection->qualification_message);
        AddDetail(d, "Authorization policy", input.selection->authorization_message);
    }
    if (!input.evidence) return;
    const auto& e = *input.evidence;
    AddDetail(d, "Operations", OperationsSummary(e));
    AddDetail(d, "Runtime version", e.runtime_version);
    if (e.failure.category != RouteFailureCategory::None) {
        AddDetail(d, "Failure category", RouteFailureCategoryName(e.failure.category));
        AddDetail(d, "Failure stage", RouteFailureStageName(e.failure.stage));
    }
    AddDetail(d, "Failed operation", e.failure.operation);
    AddDetail(d, "Probe stage", e.failure.probe_stage);
    if (e.failure.error_code != 0) {
        char code[48];
        std::snprintf(code, sizeof(code), "%d (0x%08X)", e.failure.error_code,
                      static_cast<unsigned>(e.failure.error_code));
        AddDetail(d, "Error code", code);
    }
    if (e.failure.timeout_ms > 0) {
        AddDetail(d, "Timeout", std::to_string(e.failure.timeout_ms) + " ms");
    }
    AddDetail(d, "Observed", e.failure.observed_fact);
    AddDetail(d, "Interpretation", e.failure.bounded_interpretation);
    AddDetail(d, "Recommended action", e.failure.recommended_action);
    AddDetail(d, "Evidence", e.failure.evidence_id);
    if (!e.benchmark_id.empty()) {
        AddDetail(d, "Benchmark",
                  e.benchmark_id + " · median " +
                      FormatMs(e.benchmark_median_iteration_ms) + " · " +
                      std::to_string(e.benchmark_sample_count) + " samples × " +
                      std::to_string(e.benchmark_iterations_per_sample) +
                      " iterations");
    }
    AddDetail(d, "Benchmark note", e.benchmark_message);
}

void FillBadges(const ComputeRouteInput& input, ComputeRouteView& view) {
    if (input.selection) {
        const auto& s = *input.selection;
        if (s.active_run) view.badges.emplace_back("Active run");
        else if (s.last_run) view.badges.emplace_back("Last run");
        else if (s.active) view.badges.emplace_back("Active");
        if (s.next_run) view.badges.emplace_back("Next run");
        if (s.saved) view.badges.emplace_back("Saved");
        if (s.selected) view.badges.emplace_back("Selected");
        if (view.status == ComputeRouteStatus::Verified) {
            view.badges.emplace_back(s.training_authorized ? "Training ready"
                                                           : "Diagnostic only");
        }
    }
    if (!input.pack_active) view.badges.emplace_back("Pack not active");
    if (input.device) {
        if (input.device->name_is_fallback) view.badges.emplace_back("Fallback name");
        if (input.device->metadata_status == DeviceMetadataStatus::Unsupported ||
            input.device->metadata_status == DeviceMetadataStatus::Failed) {
            view.badges.emplace_back("Metadata limited");
        }
    }
}

struct CardBuild {
    ComputeDeviceCard card;
    std::vector<std::string> fingerprints;
    std::vector<std::string> names;
    bool cpu = false;
    DeviceKind kind = DeviceKind::Unknown;
    std::vector<ComputeRouteInput> inputs;
};

bool Contains(const std::vector<std::string>& values, const std::string& value) {
    return !value.empty() &&
        std::find(values.begin(), values.end(), value) != values.end();
}

// This card's CUDA compute capability as major * 10 + minor (61 = 6.1): the
// one Verify's NVIDIA provider check read (its Version() ends "... / devices N
// / sm_61"; only when that provider saw one CUDA device, since it reads device
// 0), else the one the Engine's device enumeration read, so it is known
// before any Verify.
std::optional<int> CudaComputeCapabilityOf(const CardBuild& build) {
    std::optional<int> enumerated;
    for (size_t i = 0; i < build.card.routes.size() && i < build.inputs.size(); ++i) {
        if (build.card.routes[i].type != DeviceType::CUDA) continue;
        if (build.inputs[i].cuda_compute_capability > 0 && !enumerated) {
            enumerated = build.inputs[i].cuda_compute_capability;
        }
        if (!build.inputs[i].evidence) continue;
        for (const auto& entry : build.inputs[i].evidence->compute_paths) {
            const std::string& version = entry.module_version;
            const size_t sm = version.rfind(" / sm_");
            if (sm == std::string::npos || version.find(" / devices 1 / ") == std::string::npos) continue;
            const std::string digits = version.substr(sm + 6);
            if (digits.size() < 2 || !std::all_of(digits.begin(), digits.end(), [](char c) {
                    return std::isdigit(static_cast<unsigned char>(c)) != 0;
                })) {
                continue;
            }
            return std::atoi(digits.c_str());
        }
    }
    return enumerated;
}

// The CUDA runtime in the pack deprecates GPUs below compute capability 7.5
// (docs/install/supported-gpus.md). Said; the recommended route stays the
// verified one.
std::string CudaDeprecationSentence(const CardBuild& build) {
    const auto capability = CudaComputeCapabilityOf(build);
    if (!capability || *capability >= 75) return {};
    std::string sentence = " CUDA marks this GPU as deprecated (compute capability " +
                           std::to_string(*capability / 10) + "." + std::to_string(*capability % 10) +
                           ", below 7.5)";
    const bool opencl = std::any_of(build.card.routes.begin(), build.card.routes.end(),
                                    [](const ComputeRouteView& r) { return r.type == DeviceType::OPENCL; });
    return sentence + (opencl ? "; OpenCL is the other route." : ".");
}

void Recommend(CardBuild& build, const std::optional<ComputeFastestRoute>& fastest) {
    auto& card = build.card;
    const bool opencl_verified = std::any_of(
        card.routes.begin(), card.routes.end(), [](const ComputeRouteView& r) {
            return r.type == DeviceType::OPENCL &&
                r.status == ComputeRouteStatus::Verified;
        });
    const bool has_oneapi = std::any_of(
        card.routes.begin(), card.routes.end(),
        [](const ComputeRouteView& r) { return r.type == DeviceType::ONEAPI; });
    ComputeRouteView* best = nullptr;
    double best_ms = 0.0;
    for (size_t i = 0; i < card.routes.size(); ++i) {
        auto& route = card.routes[i];
        if (route.status != ComputeRouteStatus::Verified) continue;
        // On Intel GPUs OpenCL is preferred until ArrayFire exposes its SYCL
        // queue and the oneAPI provider can share buffers.
        if (route.type == DeviceType::ONEAPI && opencl_verified) continue;
        const auto& evidence = build.inputs[i].evidence;
        const double ms = evidence ? evidence->benchmark_median_iteration_ms : 0.0;
        if (!best) {
            best = &route;
            best_ms = ms;
            continue;
        }
        const bool both_measured = ms > 0.0 && best_ms > 0.0;
        if ((both_measured && ms < best_ms) ||
            (!both_measured && ms > 0.0 && best_ms <= 0.0) ||
            (!both_measured && (ms > 0.0) == (best_ms > 0.0) &&
             PreferenceRank(route.type) < PreferenceRank(best->type))) {
            best = &route;
            best_ms = ms;
        }
    }
    if (!best) {
        const bool any_unverified = std::any_of(
            card.routes.begin(), card.routes.end(), [](const ComputeRouteView& r) {
                return r.status == ComputeRouteStatus::NotVerifiedYet;
            });
        card.recommendation_reason = any_unverified
            ? "Not verified yet. Verify the routes on this device before training on it."
            : "No route on this device passed verification; training uses a verified route on another device.";
        card.recommendation_reason += CudaDeprecationSentence(build);
        return;
    }
    best->recommended = true;
    card.recommended_route = best->route_label;
    std::string reason = best->route_label + " is the verified route for training on this device";
    if (best_ms > 0.0) reason += " (median " + FormatMs(best_ms) + ")";
    reason += ".";
    if (best->type == DeviceType::OPENCL && has_oneapi && !build.cpu) {
        reason += " OpenCL is preferred over oneAPI here until ArrayFire exposes its SYCL queue.";
    }
    std::vector<std::string> others;
    for (const auto& route : card.routes) {
        if (&route != best && route.status == ComputeRouteStatus::Verified) {
            others.push_back(route.route_label);
        }
    }
    if (!others.empty()) {
        reason += " Also verified: ";
        for (size_t i = 0; i < others.size(); ++i) {
            reason += (i ? ", " : "") + others[i];
        }
        reason += ".";
    }
    if (fastest && fastest->type == best->type &&
        fastest->device_id == best->device_id) {
        reason += " This is the fastest verified route on this machine.";
    }
    card.recommendation_reason = reason + CudaDeprecationSentence(build);
}

int KindRank(DeviceKind kind, bool cpu) {
    if (cpu) return 3;
    switch (kind) {
        case DeviceKind::GPU: return 0;
        case DeviceKind::Accelerator: return 1;
        default: return 2;
    }
}

}  // namespace

const char* ComputeRouteStatusName(ComputeRouteStatus status) {
    switch (status) {
        case ComputeRouteStatus::Verified: return "Verified";
        case ComputeRouteStatus::NotVerifiedYet: return "Not verified yet";
        case ComputeRouteStatus::Failed: return "Failed";
        case ComputeRouteStatus::NotSupported: return "Not supported on this device";
        case ComputeRouteStatus::NeedsDriverUpdate: return "Needs driver update";
        case ComputeRouteStatus::Verifying: return "Verifying...";
    }
    return "Not verified yet";
}

std::string ComputeVerifyProgressText(const ComputeVerifyProgress& progress) {
    const std::string device = "Verifying " + progress.backend + " device " + std::to_string(progress.device_id) + ": ";
    const std::string route = "route " + std::to_string(progress.route_index + 1) + " of " +
                              std::to_string(progress.route_count);
    if (progress.provider_check_count > 0) {
        return device + "checking the " + ProviderName(progress.provider_id) + ": " +
               ProgressPhrase(progress.provider_family) + " (" + std::to_string(progress.provider_check_index) +
               " of " + std::to_string(progress.provider_check_count) + "); the " +
               std::to_string(progress.operation_count) + " operations passed (" + route + ")";
    }
    return device + progress.operation + " (" + route + ", operation " +
           std::to_string(progress.operation_index + 1) + " of " + std::to_string(progress.operation_count) + ")";
}

std::vector<ComputeDeviceCard> BuildComputeDeviceCards(
    const std::vector<ComputeRouteInput>& routes,
    const std::optional<ComputeFastestRoute>& fastest) {
    std::vector<CardBuild> builds;
    for (const auto& input : routes) {
        const std::string fingerprint = RouteFingerprint(input);
        const std::string name = RouteName(input);
        const std::string name_key = Lower(name);
        const DeviceKind kind = RouteKind(input);
        const bool cpu = kind == DeviceKind::CPU;
        CardBuild* target = nullptr;
        for (auto& build : builds) {
            if ((cpu && build.cpu) || Contains(build.fingerprints, fingerprint) ||
                (!cpu && !build.cpu && Contains(build.names, name_key))) {
                target = &build;
                break;
            }
        }
        if (!target) {
            builds.emplace_back();
            target = &builds.back();
            target->cpu = cpu;
            target->kind = kind;
        }
        if (!fingerprint.empty()) target->fingerprints.push_back(fingerprint);
        if (!name_key.empty()) target->names.push_back(name_key);
        if (target->kind == DeviceKind::Unknown) target->kind = kind;

        ComputeRouteView view;
        view.type = input.type;
        view.device_id = input.device_id;
        view.route_label = RouteLabel(input.type);
        view.pack_label = input.pack_label;
        Classify(input, view);
        FillBadges(input, view);
        FillDetails(input, view);
        view.provider = BuildProvider(input, routes, view.route_label);
        view.can_verify = input.device.has_value() && input.verification_allowed &&
            !input.verifying;
        view.verify_label = view.status == ComputeRouteStatus::NotVerifiedYet
            ? "Verify" : "Verify again";
        view.verify_hover = view.provider
            ? "Verify only this route, then check its GPU provider; other results are kept"
            : "Verify only this route; other results are kept";
        view.selectable = input.device && input.device->device_selectable;
        target->card.routes.push_back(std::move(view));
        target->inputs.push_back(input);

        if (name.size() > target->card.title.size()) target->card.title = name;
    }

    std::vector<ComputeDeviceCard> cards;
    for (auto& build : builds) {
        auto& card = build.card;
        // Keep routes and their inputs aligned while ordering.
        std::vector<size_t> order(card.routes.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const auto& ra = card.routes[a];
            const auto& rb = card.routes[b];
            const int oa = RouteOrder(ra.type, build.cpu);
            const int ob = RouteOrder(rb.type, build.cpu);
            return oa != ob ? oa < ob : ra.device_id < rb.device_id;
        });
        std::vector<ComputeRouteView> routes_sorted;
        std::vector<ComputeRouteInput> inputs_sorted;
        for (size_t index : order) {
            routes_sorted.push_back(std::move(card.routes[index]));
            inputs_sorted.push_back(std::move(build.inputs[index]));
        }
        card.routes = std::move(routes_sorted);
        build.inputs = std::move(inputs_sorted);

        const auto& first = build.inputs.front();
        if (card.title.empty()) {
            card.title = build.cpu ? "Host CPU"
                : std::string(RouteLabel(first.type)) + " device " +
                      std::to_string(first.device_id);
        }
        card.key = build.cpu ? "cpu"
            : !build.fingerprints.empty() ? build.fingerprints.front()
            : "route:" + std::string(RouteLabel(first.type)) + ":" +
                  std::to_string(first.device_id);

        std::vector<std::string> parts;
        parts.emplace_back(build.cpu ? "Host processor" : KindLabel(build.kind));
        for (const auto& input : build.inputs) {
            if (input.device && input.device->provider_known &&
                !input.device->provider.empty()) {
                parts.push_back(input.device->provider);
                break;
            }
        }
        for (const auto& input : build.inputs) {
            if (input.device && input.device->memory_total_known &&
                input.device->memory_total > 0 && !build.cpu) {
                parts.push_back(FormatGb(input.device->memory_total));
                break;
            }
        }
        if (build.names.empty() && !build.cpu) {
            parts.emplace_back("details not reported by this runtime");
        }
        for (size_t i = 0; i < parts.size(); ++i) {
            card.subtitle += (i ? " · " : "") + parts[i];
        }
        Recommend(build, fastest);
    }
    std::stable_sort(builds.begin(), builds.end(),
                     [](const CardBuild& a, const CardBuild& b) {
                         const int ka = KindRank(a.kind, a.cpu);
                         const int kb = KindRank(b.kind, b.cpu);
                         return ka != kb ? ka < kb : a.card.title < b.card.title;
                     });
    for (auto& build : builds) cards.push_back(std::move(build.card));
    return cards;
}

std::vector<ComputeRouteInput> ComputeRouteInputsFromEvidence(
    const RouteQualificationSnapshot& snapshot) {
    std::vector<ComputeRouteInput> inputs;
    for (const auto& record : snapshot.routes) {
        ComputeRouteInput input;
        input.type = record.type;
        input.device_id = record.device_id;
        input.evidence = record;
        input.checked_at = snapshot.captured_at;
        input.pack_label = record.type == DeviceType::CPU
            ? "Engine base" : std::string(RouteLabel(record.type)) + " pack";
        input.verification_allowed = false;
        inputs.push_back(std::move(input));
    }
    return inputs;
}

}  // namespace cyxwiz
