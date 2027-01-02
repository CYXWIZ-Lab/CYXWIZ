#include "core/node_devices.h"

#include "core/device_label.h"
#include "core/processor.h"

#include <algorithm>
#include <optional>

namespace cyxwiz::servernode::core {

namespace {

// Of several cards with one name, the first of the choice is the first found
const ChosenDevice* ChoiceFor(const std::vector<ChosenDevice>& found, size_t at, const std::vector<ChosenDevice>& chosen) {
    const auto same = [&](const ChosenDevice& device) {
        return device.gpu == found[at].gpu && (!device.gpu || NameKey(device.name) == NameKey(found[at].name));
    };
    auto earlier = std::count_if(found.begin(), found.begin() + static_cast<std::ptrdiff_t>(at), same);
    for (const auto& device : chosen) {
        if (same(device) && earlier-- == 0) return &device;
    }
    return nullptr;
}

}  // namespace

std::string LentCard(const LentPath& path, const std::vector<ChosenDevice>& chosen, const std::vector<GPUMetrics>& cards) {
    if (!path.gpu || path.device >= chosen.size()) return {};
    std::vector<ChosenDevice> found;
    for (const auto& card : cards) found.push_back({true, card.device_id, card.name});
    for (std::size_t i = 0; i < found.size(); ++i) {
        if (ChoiceFor(found, i, chosen) == &chosen[path.device]) return cards[i].counted_as;
    }
    return {};
}

std::vector<ChosenDevice> CardsOf(const std::vector<NodeDeviceMemory>& known) {
    std::vector<ChosenDevice> cards;
    for (size_t i = 0; i < known.size(); ++i) {
        const auto& device = known[i];
        if (!device.gpu) continue;
        const auto key = NameKey(device.name);
        const auto in_this_library = std::count_if(
            known.begin(), known.begin() + static_cast<std::ptrdiff_t>(i) + 1,
            [&](const auto& other) { return other.gpu && other.type == device.type && NameKey(other.name) == key; });
        const auto listed = std::count_if(cards.begin(), cards.end(), [&](const auto& card) { return NameKey(card.name) == key; });
        if (in_this_library <= listed) continue;
        cards.push_back({true, static_cast<int>(cards.size()), device.name, false, device.bytes / (1024 * 1024)});
    }
    return cards;
}

std::vector<NodeDevice> DescribeDevices(const std::vector<ChosenDevice>& found, int processor_threads,
                                        const std::vector<ChosenDevice>& chosen,
                                        const cyxwiz::MachineCapability& machine, const PathTrials* trials) {
    std::vector<NodeDevice> devices;
    std::vector<OfferedDevice> all;
    const auto in_use = GetLentPaths().value_or(std::vector<LentPath>{});
    for (size_t i = 0; i < found.size(); ++i) {
        NodeDevice device;
        device.choice = found[i];
        if (!device.choice.gpu) device.threads_total = processor_threads;
        if (const auto* choice = ChoiceFor(found, i, chosen)) {
            device.choice.lent = choice->lent;
            device.choice.memory_lent_mb = choice->memory_lent_mb;
            device.choice.cores_lent = choice->cores_lent;
            device.choice.priority = choice->priority;
            device.choice.not_closed_in = choice->not_closed_in;
            device.memory_for_jobs_mb = choice->memory_lent_mb;
            const auto path = std::find_if(in_use.begin(), in_use.end(), [&](const LentPath& one) {
                return one.gpu && one.device == static_cast<std::size_t>(choice - chosen.data());
            });
            if (const auto bytes = path == in_use.end() ? 0 : NodeDeviceBytes(path->type, path->device_id); bytes > 0) {
                device.memory_for_jobs_mb = std::min(device.memory_for_jobs_mb, bytes / (1024 * 1024));
            }
        } else if (device.choice.gpu) {
            const auto total = device.choice.memory_total_mb;
            device.choice.memory_lent_mb = total - std::min<std::uint64_t>(2048, total / 4);
        } else {
            device.choice.cores_lent = processor_threads - (CanLimitThreads() ? std::min(2, processor_threads / 4) : 0);
        }
        all.push_back({device.choice.gpu, device.choice.name, false, 0, 0});
        devices.push_back(std::move(device));
    }

    const auto routes = PathsForJobs(machine);
    const auto behind = DevicesBehind(all, routes);
    std::vector<std::optional<LentPath>> best;  // what jobs would use of each device
    for (size_t i = 0; i < all.size(); ++i) {
        all[i].lent = true;
        const auto path = [&](bool not_closed_in) {
            all[i].not_closed_in = not_closed_in;
            return ResolveLentDevices(all, routes, trials ? *trials : PathTrials{}).best[i];
        };
        const auto closed = path(false), open = path(true);
        all[i].lent = false;
        auto& device = devices[i];
        if (trials && closed) {
            device.closed_in_path = cyxwiz::DeviceTypeLabel(closed->type);
            device.closed_in_tried = TrialOf(*trials, closed->type, closed->device_id) != nullptr;
        }
        if (open && open->open) {
            device.open_path = cyxwiz::DeviceTypeLabel(open->type);
            device.open_because = TrialOf(*trials, open->type, open->device_id)->why;
            if (!closed && !device.choice.not_closed_in) device.choice.lent = false;
        } else {
            device.choice.not_closed_in = false;  // it works closed in now
        }
        best.push_back(device.choice.not_closed_in ? open : closed);
    }
    for (size_t r = 0; r < routes.size(); ++r) {
        if (behind[r] < 0) continue;
        auto& device = devices[static_cast<size_t>(behind[r])];
        const auto& path = machine.routes[r];
        if (routes[r].certified) {
            device.check = NodeDevice::Check::Passed;
            device.problem.clear();
            const auto& jobs = best[static_cast<size_t>(behind[r])];
            if (jobs && jobs->type == routes[r].type && jobs->device_id == routes[r].device_id) {
                device.path = cyxwiz::DeviceTypeLabel(jobs->type);
                if (path.benchmark && path.benchmark_current && path.benchmark->ok) {
                    device.tokens_per_second = path.benchmark->tokens_per_second;
                }
            }
        } else if (device.check != NodeDevice::Check::Passed) {
            device.check = NodeDevice::Check::Failed;
            const auto& words = path.route.certified && path.benchmark ? path.benchmark->error : path.route.failure.observed_fact;
            if (device.problem.empty()) device.problem = words;
        }
    }
    return devices;
}

}  // namespace cyxwiz::servernode::core
