// lent_memory.cpp - what is free of the memory that this node's owner lends.
#include "core/lent_memory.h"

#include "core/lent_devices.h"
#include "core/node_status.h"
#include "core/node_words.h"
#include "node_job_route.h"

#include <algorithm>
#include <mutex>
#include <vector>

namespace cyxwiz::servernode::core {

namespace {

// With the jobs held, this one is taken after them
std::mutex g_mutex;
std::vector<ModelClaim> g_claims;
std::uint64_t g_most_mb = 0;

std::mutex g_hold_mutex;
HoldJobs g_hold;

HoldJobs Hold() {
    std::lock_guard<std::mutex> lock(g_hold_mutex);
    return g_hold;
}

// Two paths of one device: CUDA and OpenCL reach the same card, or the processor
bool SameDevice(cyxwiz::DeviceType type, int id, cyxwiz::DeviceType other_type, int other_id) {
    if (type == other_type) return id == other_id;
    if (const auto paths = GetLentPaths()) {
        const auto find = [&](cyxwiz::DeviceType a, int b) {
            return std::find_if(paths->begin(), paths->end(), [&](const LentPath& p) { return p.type == a && p.device_id == b; });
        };
        const auto one = find(type, id), other = find(other_type, other_id);
        if (one != paths->end() && other != paths->end()) return one->device == other->device;
    }
    const auto devices = GetNodeDeviceMemory();
    const auto known = [&](cyxwiz::DeviceType a, int b) {
        return std::find_if(devices.begin(), devices.end(), [&](const auto& d) { return d.type == a && d.device_id == b; });
    };
    const auto one = known(type, id), other = known(other_type, other_id);
    if (one == devices.end() || other == devices.end() || one->gpu != other->gpu) return false;
    // Of several cards with one name the first is the first of each backend
    const auto place = [&](const NodeDeviceMemory& card) {
        return std::count_if(devices.begin(), devices.end(), [&](const auto& d) {
            return d.type == card.type && d.gpu && d.device_id < card.device_id && NameKey(d.name) == NameKey(card.name);
        });
    };
    return !one->gpu || (NameKey(one->name) == NameKey(other->name) && place(*one) == place(*other));
}

cyxwiz::ProcessDeviceSelection JobsDevice() {
    return NodeJobRoute().value_or(cyxwiz::ProcessDeviceSelection{cyxwiz::DeviceType::CPU, 0});
}

std::string Megabytes(std::uint64_t bytes) { return Grouped((bytes + kMegabyte / 2) / kMegabyte) + " MB"; }

using Claims = std::vector<ModelClaim>;

Claims::iterator ClaimOf(const std::string& id) {
    return std::find_if(g_claims.begin(), g_claims.end(), [&](const auto& known) { return known.id == id; });
}

std::uint64_t BytesOn(cyxwiz::DeviceType type, int device_id, const Claims& claims) {
    std::uint64_t bytes = 0;
    for (const auto& claim : claims) {
        if (SameDevice(claim.type, claim.device_id, type, device_id)) bytes += claim.bytes;
    }
    return bytes;
}

// In the order they came, also for one that takes more or less than before
void Put(const ModelClaim& claim) {
    if (const auto had = ClaimOf(claim.id); had != g_claims.end()) *had = claim;
    else g_claims.push_back(claim);
}

// `others`: the models whose memory counts against it. `reserved_until`: somebody has the computer until then.
std::string WhyNot(const ModelClaim& claim, const Claims& others, const JobsNow& jobs, std::int64_t reserved_until, std::int64_t now) {
    const std::string needs = "It needs about " + Megabytes(claim.bytes);

    std::uint64_t together = 0;
    for (const auto& known : others) together += known.bytes;
    const auto most = g_most_mb > 0 ? g_most_mb * kMegabyte : UsualMemoryForModels() * kMegabyte;
    if (most > 0 && together + claim.bytes > most) {
        return needs + ", and models may take " + Megabytes(most) + " together" +
               (together > 0 ? ", of which " + Megabytes(together) + " are taken" : "") +
               ". You can change that in Settings, under Models.";
    }

    const bool with_jobs = JobsTrainOn(claim.type, claim.device_id);
    if (with_jobs && reserved_until > now) {
        return "This computer is reserved until " + ClockTime(reserved_until, now) +
               ", with the memory that is free now. Load the model after that.";
    }
    DeviceRoom room{LentDeviceBytes(claim.type, claim.device_id), BytesOn(claim.type, claim.device_id, others),
                    with_jobs ? jobs.bytes : 0};
    if (room.lent == 0 || claim.bytes <= room.Free()) return {};
    std::string why = needs + ", and " + Megabytes(room.Free()) + " of the " + Megabytes(room.lent) + " that you lend are free";
    const std::string training = jobs.count > 1 ? ", beside the jobs that train" : ", beside the job that trains";
    if (room.jobs > 0) why += training + (room.models > 0 ? " and your other models" : "");
    else if (room.models > 0) why += ", beside your other models";
    return why + ".";
}

// Calls `take` with the jobs of this moment, which stay as they are until it returns
void WithJobs(const std::function<void(const JobsNow&)>& take) {
    const auto hold = Hold();
    if (hold) hold(true, take);
    else take({});
}

}  // namespace

void SetHoldJobs(HoldJobs hold) {
    std::lock_guard<std::mutex> lock(g_hold_mutex);
    g_hold = std::move(hold);
}

JobsNow JobsOfThisMoment() {
    JobsNow now;
    if (const auto hold = Hold()) hold(false, [&](const JobsNow& jobs) { now = jobs; });
    return now;
}

bool JobsTrainOn(cyxwiz::DeviceType type, int device_id) {
    const auto jobs = JobsDevice();
    return SameDevice(type, device_id, jobs.type, jobs.device_id);
}

std::uint64_t ModelBytesOn(cyxwiz::DeviceType type, int device_id) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return BytesOn(type, device_id, g_claims);
}

DeviceRoom RoomOn(cyxwiz::DeviceType type, int device_id, std::uint64_t jobs) {
    return {LentDeviceBytes(type, device_id), ModelBytesOn(type, device_id), JobsTrainOn(type, device_id) ? jobs : 0};
}

std::string TakeForModel(const ModelClaim& claim, std::int64_t now) {
    std::string problem;
    WithJobs([&](const JobsNow& jobs) {
        std::lock_guard<std::mutex> lock(g_mutex);
        const auto had = ClaimOf(claim.id);
        const bool enough = had != g_claims.end() && had->type == claim.type && had->device_id == claim.device_id && had->bytes >= claim.bytes;
        auto others = g_claims;
        std::erase_if(others, [&](const auto& known) { return known.id == claim.id; });
        if (!enough) problem = WhyNot(claim, others, jobs, jobs.reserved_until, now);
        if (problem.empty()) Put(claim);
    });
    return problem;
}

std::string KeepForModel(const ModelClaim& claim) {
    std::string problem;
    WithJobs([&](const JobsNow& jobs) {
        std::lock_guard<std::mutex> lock(g_mutex);
        problem = WhyNot(claim, {g_claims.begin(), ClaimOf(claim.id)}, jobs, 0, 0);
        if (problem.empty()) Put(claim);
    });
    return problem;
}

void TakeForModelAgain(const ModelClaim& claim) {
    std::lock_guard<std::mutex> lock(g_mutex);
    Put(claim);
}

void GiveBackOfModel(const std::string& id) {
    std::lock_guard<std::mutex> lock(g_mutex);
    std::erase_if(g_claims, [&](const auto& known) { return known.id == id; });
}

void SetMemoryForModels(std::uint64_t megabytes) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_most_mb = megabytes;
}

std::uint64_t UsualMemoryForModels() {
    const auto device = JobsDevice();
    const auto quarter = LentDeviceBytes(device.type, device.device_id) / kMegabyte / 4;
    return quarter < 100 ? quarter : quarter / 100 * 100;
}

std::uint64_t MemoryForModels() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return (g_most_mb > 0 ? g_most_mb : UsualMemoryForModels()) * kMegabyte;
}

}  // namespace cyxwiz::servernode::core
