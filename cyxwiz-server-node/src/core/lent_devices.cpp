// lent_devices.cpp - what this node's owner lends, as the paths jobs train on.
#include "core/lent_devices.h"

#include "core/execution_device_preferences.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <mutex>
#include <set>

namespace cyxwiz::servernode::core {

namespace {

using Record = cyxwiz::RouteQualificationRecord;

bool OnProcessor(const Record& route, const std::vector<OfferedDevice>& offered) {
    if (route.type == cyxwiz::DeviceType::CPU) return true;
    if (route.device_kind_known) return route.device_kind == cyxwiz::DeviceKind::CPU;
    return std::any_of(offered.begin(), offered.end(), [&](const OfferedDevice& device) {
        return !device.gpu && NameKey(device.name) == NameKey(route.display_name);
    });
}

// The offered card behind each of one backend's paths to a card; -1: not known.
// `named`: cards some backend calls by their name.
std::vector<int> CardsOf(const std::vector<const Record*>& paths, const std::vector<OfferedDevice>& offered,
                         const std::set<std::string>& named) {
    std::vector<int> cards(paths.size(), -1);
    std::vector<bool> taken(offered.size(), false);
    for (size_t p = 0; p < paths.size(); ++p) {
        for (size_t d = 0; d < offered.size(); ++d) {
            if (!offered[d].gpu || taken[d] || NameKey(offered[d].name) != NameKey(paths[p]->display_name)) continue;
            cards[p] = static_cast<int>(d);
            taken[d] = true;
            break;
        }
    }
    // Some OpenCL drivers name a card by its chip ("gfx1032"): one path and one
    // card left over belong together. Not a card that another backend names: then
    // the path is another card's, which an older window left out of its list.
    int path = -1, card = -1, paths_left = 0, cards_left = 0;
    for (size_t p = 0; p < paths.size(); ++p) {
        if (cards[p] < 0) path = static_cast<int>(p), ++paths_left;
    }
    for (size_t d = 0; d < offered.size(); ++d) {
        if (offered[d].gpu && !taken[d]) card = static_cast<int>(d), ++cards_left;
    }
    if (paths_left == 1 && cards_left == 1 && paths[path]->type == cyxwiz::DeviceType::OPENCL &&
        !named.count(NameKey(offered[card].name))) {
        cards[path] = card;
    }
    return cards;
}

std::string PathName(cyxwiz::DeviceType type, int device_id) {
    return cyxwiz::ExecutionDeviceSelectionBackendName(type) + ":" + std::to_string(device_id);
}

// With another driver or another build of the node it can go another way
std::string TriedOn(const cyxwiz::MachineCapability& machine, const Record& route) {
    return machine.environment.cyxwiz_build + ", " + route.physical_fingerprint + ", driver " + route.driver_version;
}

std::mutex g_mutex;
std::optional<std::vector<LentPath>> g_paths;
std::string g_problem;
std::filesystem::path g_job_program;
std::string g_job_program_not_closed_in;
std::vector<NodeDeviceMemory> g_memory;

}  // namespace

std::string NameKey(const std::string& name) {
    std::string key;
    for (const unsigned char c : name) {
        const bool space = c == '_' || std::isspace(c);
        if (space && (key.empty() || key.back() == ' ')) continue;
        key += space ? ' ' : static_cast<char>(std::tolower(c));
    }
    if (!key.empty() && key.back() == ' ') key.pop_back();
    return key;
}

int AllocationTypeOf(cyxwiz::DeviceType type) {
    switch (type) {
        case cyxwiz::DeviceType::CPU: return kAllocCpu;
        case cyxwiz::DeviceType::CUDA: return kAllocCuda;
        case cyxwiz::DeviceType::OPENCL: return kAllocOpenCl;
        case cyxwiz::DeviceType::ONEAPI: return kAllocOpenCl;
        case cyxwiz::DeviceType::METAL: return kAllocMetal;
        case cyxwiz::DeviceType::VULKAN: return kAllocNone;
    }
    return kAllocNone;
}

std::vector<Record> PathsForJobs(const cyxwiz::MachineCapability& machine) {
    std::vector<Record> routes;
    for (const auto& path : machine.routes) {
        routes.push_back(path.route);
        if (path.benchmark && path.benchmark_current && !path.benchmark->ok) routes.back().certified = false;
    }
    return routes;
}

const PathTrial* TrialOf(const PathTrials& trials, cyxwiz::DeviceType type, int device_id) {
    const auto name = PathName(type, device_id);
    const auto trial = std::find_if(trials.begin(), trials.end(), [&](const PathTrial& one) { return one.path == name; });
    return trial == trials.end() ? nullptr : &*trial;
}

PathTrials TrialsOf(const cyxwiz::MachineCapability& machine, const PathTrials& remembered) {
    PathTrials now;
    for (const auto& path : machine.routes) {
        const auto* trial = TrialOf(remembered, path.route.type, path.route.device_id);
        if (trial && trial->tried_on == TriedOn(machine, path.route)) now.push_back(*trial);
    }
    return now;
}

void Remember(PathTrials& trials, const cyxwiz::MachineCapability& machine, const Record& route, const std::string& why) {
    Forget(trials, route.type, route.device_id);
    trials.push_back({PathName(route.type, route.device_id), TriedOn(machine, route), why});
}

void Forget(PathTrials& trials, cyxwiz::DeviceType type, int device_id) {
    std::erase_if(trials, [name = PathName(type, device_id)](const PathTrial& trial) { return trial.path == name; });
}

std::vector<int> DevicesBehind(const std::vector<OfferedDevice>& offered, const std::vector<Record>& routes) {
    std::vector<int> behind(routes.size(), -1);
    std::map<cyxwiz::DeviceType, std::vector<const Record*>> card_paths;
    std::set<std::string> named;
    for (size_t r = 0; r < routes.size(); ++r) {
        if (!OnProcessor(routes[r], offered)) {
            card_paths[routes[r].type].push_back(&routes[r]);
            named.insert(NameKey(routes[r].display_name));
            continue;
        }
        const auto processor = std::find_if(offered.begin(), offered.end(), [](const auto& device) { return !device.gpu; });
        if (processor != offered.end()) behind[r] = static_cast<int>(processor - offered.begin());
    }
    for (auto& [type, paths] : card_paths) {
        std::sort(paths.begin(), paths.end(),
                  [](const Record* a, const Record* b) { return a->device_id < b->device_id; });
        const auto cards = CardsOf(paths, offered, named);
        for (size_t p = 0; p < paths.size(); ++p) behind[static_cast<size_t>(paths[p] - routes.data())] = cards[p];
    }
    return behind;
}

LentChoice ResolveLentDevices(const std::vector<OfferedDevice>& offered, const std::vector<Record>& routes,
                              const PathTrials& trials) {
    LentChoice choice;
    choice.best.resize(offered.size());
    choice.only_open.resize(offered.size());
    const auto refuse = [&](std::string reason, std::string next_step) {
        choice.paths.clear();
        choice.best.assign(offered.size(), std::nullopt);
        choice.refusal = std::move(reason);
        choice.next_step = std::move(next_step);
        return choice;
    };
    if (std::none_of(offered.begin(), offered.end(), [](const OfferedDevice& d) { return d.lent; })) {
        return refuse("No device is chosen.", "Choose at least one, or disconnect the node to stop lending.");
    }

    const auto device_of = DevicesBehind(offered, routes);

    // The checked paths of the lent devices: cards first, then as the Engine
    // recommends them; oneAPI last, for an owner who prefers it.
    std::vector<std::pair<const Record*, int>> usable;
    std::vector<bool> closes(offered.size());  // a path of it works closed in, as far as anybody knows
    const auto fails = [&](const Record& route) {
        const auto* trial = TrialOf(trials, route.type, route.device_id);
        return trial && !trial->why.empty();
    };
    for (size_t r = 0; r < routes.size(); ++r) {
        if (device_of[r] < 0 || !routes[r].certified) continue;
        const auto device = static_cast<size_t>(device_of[r]);
        const bool closed = !fails(routes[r]);
        closes[device] = closes[device] || closed;
        choice.only_open[device] = !closes[device];
        if (offered[device].lent && (closed || offered[device].not_closed_in)) usable.emplace_back(&routes[r], device_of[r]);
    }
    std::stable_sort(usable.begin(), usable.end(), [&](const auto& a, const auto& b) {
        const bool a_suggested = cyxwiz::SuggestedForTraining(a.first->type);
        if (a_suggested != cyxwiz::SuggestedForTraining(b.first->type)) return a_suggested;
        if (offered[a.second].gpu != offered[b.second].gpu) return offered[a.second].gpu;
        return cyxwiz::BetterForTraining(a.first->type, a.first->benchmark_median_iteration_ms, b.first->type,
                                         b.first->benchmark_median_iteration_ms);
    });
    for (const auto& [route, device] : usable) {
        const auto& lent = offered[device];
        // Its best path decides: while that one works closed in, its owner's word changes nothing
        const bool open = fails(*route);
        if (open && choice.best[device] && !choice.best[device]->open) continue;
        LentPath path{route->type, route->device_id, lent.gpu, 0, static_cast<std::size_t>(device), open};
        if (lent.gpu && lent.memory_total_mb > 0) {
            if (lent.memory_lent_mb == 0) {
                return refuse("None of the memory of " + lent.name + " is lent.", "Lend some of it, or switch it off.");
            }
            path.memory_mb = lent.memory_lent_mb;
        }
        if (!choice.best[device]) choice.best[device] = path;
        choice.paths.push_back(path);
    }
    for (size_t d = 0; d < offered.size(); ++d) {
        if (offered[d].lent && !choice.best[d] && choice.only_open[d]) {
            return refuse(offered[d].name + " passed its check, but does not work closed in.",
                          "Do not lend it. Only when you trust everybody who can reserve this machine, lend it without closing "
                          "jobs in.");
        }
        if (offered[d].lent && !choice.best[d]) {
            return refuse(offered[d].name + " has not passed this machine's checks, so no job can train on it.",
                          "Check the devices, or do not lend it.");
        }
    }
    return choice;
}

void SetLentPaths(std::vector<LentPath> paths) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_problem.clear();
    if (paths.empty()) {
        g_paths.reset();
    } else {
        g_paths = std::move(paths);
    }
}

std::optional<std::vector<LentPath>> GetLentPaths() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_paths;
}

bool LentOpen(cyxwiz::DeviceType type, int device_id) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_paths && std::any_of(g_paths->begin(), g_paths->end(), [&](const LentPath& path) {
        return path.open && path.type == type && path.device_id == device_id;
    });
}

void EndLentOpen() {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_paths) return;
    for (auto& path : *g_paths) path.open = false;
}

void SetLentProblem(std::string problem) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_problem = std::move(problem);
}

std::string LentProblem() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_problem;
}

void SetJobProgram(std::filesystem::path program, std::string not_closed_in) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_job_program = std::move(program);
    g_job_program_not_closed_in = std::move(not_closed_in);
}

JobProgramTrouble JobProgramProblem() {
    std::filesystem::path program;
    std::string not_closed_in;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        program = g_job_program;
        not_closed_in = g_job_program_not_closed_in;
    }
    std::error_code ec;
    if (!program.empty() && !std::filesystem::is_regular_file(program, ec)) {
        return {"the program that trains jobs, cyxwiz-node-job, is missing",
                "Install the node again. If it goes missing once more, a virus scanner may have taken it away."};
    }
    if (not_closed_in.empty()) return {};
    return {"jobs cannot be closed in on this computer: " + not_closed_in,
            "The node tries it again every 10 minutes. "
#ifdef _WIN32
            "Its own files have to belong to the account that it runs under, and the data of jobs has to be on an NTFS disk "
            "of this computer. "
#else
            "It needs Linux 6.2 or newer with Landlock switched on. "
#endif
            "Else jobs train only with jobs.closed_in: false in the settings file, and their program then has all of your rights."};
}

void SetNodeDeviceMemory(std::vector<NodeDeviceMemory> devices) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_memory = std::move(devices);
}

std::vector<NodeDeviceMemory> GetNodeDeviceMemory() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_memory;
}

std::uint64_t NodeDeviceBytes(cyxwiz::DeviceType type, int device_id) {
    std::lock_guard<std::mutex> lock(g_mutex);
    for (const auto& device : g_memory) {
        if (device.type == type && device.device_id == device_id) return device.bytes;
    }
    return 0;
}

std::string NodeDeviceName(cyxwiz::DeviceType type, int device_id) {
    std::lock_guard<std::mutex> lock(g_mutex);
    for (const auto& device : g_memory) {
        if (device.type == type && device.device_id == device_id) return device.name;
    }
    return {};
}

std::uint64_t LentDeviceBytes(cyxwiz::DeviceType type, int device_id) {
    const auto bytes = NodeDeviceBytes(type, device_id);
    if (const auto paths = GetLentPaths()) {
        for (const auto& path : *paths) {
            if (path.type == type && path.device_id == device_id && path.memory_mb > 0) {
                return std::min(bytes, path.memory_mb * 1024 * 1024);
            }
        }
    }
    return bytes;
}

}  // namespace cyxwiz::servernode::core
