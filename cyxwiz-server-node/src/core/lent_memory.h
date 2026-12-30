// lent_memory.h - what is free of the memory that this node's owner lends.
//
// Models that the node serves and jobs that train on it take theirs from the
// same place, and this is the one that counts it: what does not fit is refused,
// for a model and for a job.
#pragma once

#include <cyxwiz/device_type.h>

#include <cstdint>
#include <functional>
#include <string>

namespace cyxwiz::servernode::core {

constexpr std::uint64_t kMegabyte = 1024 * 1024;

// What a served model takes, on the path it runs on
struct ModelClaim {
    std::string id;
    cyxwiz::DeviceType type = cyxwiz::DeviceType::CPU;
    int device_id = 0;
    std::uint64_t bytes = 0;
};

// The jobs of this node, all on the device that jobs train on
struct JobsNow {
    std::uint64_t bytes = 0;          // what those that run or wait take
    int count = 0;                    // so many of them
    std::int64_t reserved_until = 0;  // Unix time; 0: nobody has the device
};

// Calls `look` with the jobs of this moment. With `wait` no job comes or goes until `look`
// returns; without, it never waits, and they can be those of a moment ago.
using HoldJobs = std::function<void(bool wait, const std::function<void(const JobsNow&)>& look)>;
void SetHoldJobs(HoldJobs hold);  // none: this node has no jobs
JobsNow JobsOfThisMoment();

struct DeviceRoom {
    std::uint64_t lent = 0;  // of a device that is not lent, all it has; 0: not known
    std::uint64_t models = 0;
    std::uint64_t jobs = 0;
    std::uint64_t Free() const { return lent > models + jobs ? lent - models - jobs : 0; }
};
// `jobs`: what they take on the device that jobs train on
DeviceRoom RoomOn(cyxwiz::DeviceType type, int device_id, std::uint64_t jobs);

// What models take of this path's device, whichever path of it they run on
std::uint64_t ModelBytesOn(cyxwiz::DeviceType type, int device_id);
// Whether jobs train on this path's device
bool JobsTrainOn(cyxwiz::DeviceType type, int device_id);

// Takes memory for a model, or more or less of it for one that has some. Returns why
// not, for the node's owner; empty: the model has it.
std::string TakeForModel(const ModelClaim& claim, std::int64_t now);
// The same for a model that had it before the node started anew, and so before every job. It is
// not asked whether the owner still lends as much: KeepForModel says that when the model loads.
void TakeForModelAgain(const ModelClaim& claim);
// For such a model: whether what it has, or a little more, is still lent. What came after it does
// not count against it: neither a reservation nor the models behind it. Returns why not; empty: it keeps it.
std::string KeepForModel(const ModelClaim& claim);
void GiveBackOfModel(const std::string& id);

// The most that all models together may take. 0: a quarter of what is lent of the
// device that jobs train on
void SetMemoryForModels(std::uint64_t megabytes);
std::uint64_t MemoryForModels();         // in bytes; 0: no limit, for nobody knows what the device has
std::uint64_t UsualMemoryForModels();    // that quarter, in MB

}  // namespace cyxwiz::servernode::core
