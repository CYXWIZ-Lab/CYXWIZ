// The C interface. Nothing of C++ passes it: every exception ends here, as a
// status and words.
//
// The two functions a caller may use before it knows that this processor can
// run the file, and the refusal of all the others on one that cannot, are
// plain code: see processor.h.

#include "cyxwiz_text_runtime.h"

#include "hardware.h"
#include "level.h"
#include "log.h"
#include "memory.h"
#include "plan.h"
#include "processor.h"
#include "runtime.h"
#include "words.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <utility>

#if !defined(CYXWIZ_TEXT_RUNTIME_LIBRARY)
#error "CYXWIZ_TEXT_RUNTIME_LIBRARY: the library inside and its version, from the build"
#endif

struct cyxwiz_text_runtime {
    explicit cyxwiz_text_runtime(std::unique_ptr<cyxwiz::text_runtime::Blueprint> blueprint) : runtime(std::move(blueprint)) {}
    cyxwiz::text_runtime::Runtime runtime;
};

namespace {

namespace module = cyxwiz::text_runtime;

uint64_t Length(const char* text) {
    uint64_t length = 0;
    while (text[length] != '\0') ++length;
    return length;
}

void Say(const char* text, char* words, uint64_t words_bytes) { module::WriteWords(text, Length(text), words, words_bytes); }

// Writes `field` when all of it lies inside the caller's structure.
template <typename Structure, typename Field>
void Put(Structure* structure, Field Structure::*field, const Field& value) {
    const auto* start = reinterpret_cast<const unsigned char*>(structure);
    const auto* place = reinterpret_cast<const unsigned char*>(&(structure->*field));
    if (static_cast<uint64_t>(place - start) + sizeof(Field) <= structure->struct_bytes) structure->*field = value;
}

// Every number of an array, when all of it lies inside.
template <typename Structure, size_t kBytes>
void PutBytes(Structure* structure, unsigned char (Structure::*field)[kBytes], const unsigned char (&value)[kBytes]) {
    const auto* start = reinterpret_cast<const unsigned char*>(structure);
    const auto* place = reinterpret_cast<const unsigned char*>(&(structure->*field));
    if (static_cast<uint64_t>(place - start) + kBytes <= structure->struct_bytes) std::memcpy(structure->*field, value, kBytes);
}

template <typename Structure, size_t kBytes>
void PutText(Structure* structure, char (Structure::*field)[kBytes], const char* text) {
    const auto* start = reinterpret_cast<const unsigned char*>(structure);
    const auto* place = reinterpret_cast<const unsigned char*>(&(structure->*field));
    if (static_cast<uint64_t>(place - start) + kBytes <= structure->struct_bytes) Say(text, structure->*field, kBytes);
}

// The caller's value of a field, or 0 when its structure ends before the field.
template <typename Structure, typename Field>
Field Get(const Structure* structure, Field Structure::*field) {
    const auto* start = reinterpret_cast<const unsigned char*>(structure);
    const auto* place = reinterpret_cast<const unsigned char*>(&(structure->*field));
    return static_cast<uint64_t>(place - start) + sizeof(Field) <= structure->struct_bytes ? structure->*field : Field{};
}

// Reading the size alone is safe for any structure the caller made
template <typename Structure>
bool HasSize(const Structure* structure) {
    return structure != nullptr && structure->struct_bytes >= sizeof(uint64_t);
}

int RefuseHere(char* words, uint64_t words_bytes) {
    char text[256];
    uint64_t used = 0;
    const char* const parts[] = {"This text runtime file is not for this computer: ", module::WhyNotUsable(), "."};
    for (const char* part : parts)
        for (; *part != '\0' && used + 1 < sizeof(text); ++part) text[used++] = *part;
    module::WriteWords(text, used, words, words_bytes);
    return CYXWIZ_TEXT_RUNTIME_REFUSED;
}

int Refuse(const char* text, char* words, uint64_t words_bytes) {
    Say(text, words, words_bytes);
    return CYXWIZ_TEXT_RUNTIME_REFUSED;
}

// Runs `work`, which gives a status, and turns what it throws into a status and words.
template <typename Work>
int Guarded(char* words, uint64_t words_bytes, const Work& work) {
    try {
        const int status = work();
        Say(status == CYXWIZ_TEXT_RUNTIME_CANCELLED ? "Stopped as asked; nothing is held." : "", words, words_bytes);
        return status;
    } catch (const module::Refused& refused) {
        Say(refused.what(), words, words_bytes);
        return CYXWIZ_TEXT_RUNTIME_REFUSED;
    } catch (const std::bad_alloc&) {
        Say("This computer has no memory left for the text runtime.", words, words_bytes);
        return CYXWIZ_TEXT_RUNTIME_FAILED;
    } catch (const std::exception& failed) {
        Say(failed.what(), words, words_bytes);
        return CYXWIZ_TEXT_RUNTIME_FAILED;
    } catch (...) {
        Say("The text runtime failed without a reason.", words, words_bytes);
        return CYXWIZ_TEXT_RUNTIME_FAILED;
    }
}

std::unique_ptr<module::Blueprint> ReadBlueprint(const char* plan, uint64_t plan_bytes, const cyxwiz_text_runtime_options* options) {
    using Options = cyxwiz_text_runtime_options;
    if (plan == nullptr) throw module::Refused("No plan was given.");
    if (!HasSize(options)) throw module::Refused("No options were given, or their struct_bytes is not set.");
    module::TakeLibraryMessages();
    if (plan_bytes > static_cast<uint64_t>(PTRDIFF_MAX)) throw module::Refused("The plan's length is not one a text can have.");
    module::Plan read;
    try {
        read = module::ReadPlan({plan, static_cast<size_t>(plan_bytes)});
    } catch (const module::Refused& refused) {
        throw module::Refused("The model's plan cannot be run: " + std::string(refused.what()) + ".");
    }
    const module::Settings settings = module::ReadSettings(read, Get(options, &Options::device), Get(options, &Options::threads),
                                                           Get(options, &Options::positions), Get(options, &Options::longest_part));
    try {
        return std::make_unique<module::Blueprint>(std::move(read), settings);
    } catch (const module::Refused& refused) {
        throw module::Refused("The model's plan cannot be run: " + std::string(refused.what()) + ".");
    }
}

// Runs `work`, which makes lists of what a plan holds. Those do not tell how
// large they are when there is no memory for them; they grow with the plan's text.
template <typename Work>
auto WithListsOf(uint64_t plan_bytes, const Work& work) {
    try {
        return work();
    } catch (const std::bad_alloc&) {
        throw module::Failed("This computer has not enough memory left for the lists of the model's operations and weights, made of a plan of " +
                             module::BytesText(plan_bytes) + ".");
    }
}

}  // namespace

extern "C" {

uint32_t cyxwiz_text_runtime_abi(void) { return CYXWIZ_TEXT_RUNTIME_ABI; }

int cyxwiz_text_runtime_info_get(cyxwiz_text_runtime_info* info) {
    using Info = cyxwiz_text_runtime_info;
    if (!HasSize(info)) return CYXWIZ_TEXT_RUNTIME_REFUSED;
    PutText(info, &Info::part, module::kPartName);
    PutText(info, &Info::level, module::kLevelName);
    Put(info, &Info::rank, module::kLevelRank);
    Put(info, &Info::usable, module::Usable() ? 1u : 0u);
    PutText(info, &Info::why_not, module::WhyNotUsable());
    Put(info, &Info::plan_version, module::kPlanVersion);
    Put(info, &Info::reserved, 0u);
    PutText(info, &Info::library, CYXWIZ_TEXT_RUNTIME_LIBRARY);
    return CYXWIZ_TEXT_RUNTIME_OK;
}

uint32_t cyxwiz_text_runtime_device_count(void) {
    uint32_t count = 0;
    if (!module::Usable()) return count;
    Guarded(nullptr, 0, [&] {
        count = module::CountDevices();
        return CYXWIZ_TEXT_RUNTIME_OK;
    });
    return count;
}

int cyxwiz_text_runtime_device_get(uint32_t index, cyxwiz_text_runtime_device* device, char* words, uint64_t words_bytes) {
    using Device = cyxwiz_text_runtime_device;
    if (!module::Usable()) return RefuseHere(words, words_bytes);
    return Guarded(words, words_bytes, [&] {
        const module::DeviceFacts facts = module::DescribeDevice(index);
        if (!HasSize(device)) throw module::Refused("There is no place for the device, or its struct_bytes is not set.");
        const module::DeviceIdentity& identity = facts.identity;
        PutText(device, &Device::name, facts.name.c_str());
        Put(device, &Device::memory_bytes, facts.memory.bytes);
        // 0 says that it cannot be told
        Put(device, &Device::free_bytes, facts.memory.tells_free ? (std::max)(facts.memory.free_bytes, uint64_t{1}) : 0);
        Put(device, &Device::known, identity.known);
        Put(device, &Device::kind, identity.kind);
        Put(device, &Device::vendor_id, identity.vendor_id);
        Put(device, &Device::device_id, identity.device_id);
        PutBytes(device, &Device::uuid, identity.uuid);
        PutBytes(device, &Device::luid, identity.luid);
        Put(device, &Device::pci_domain, identity.pci_domain);
        Put(device, &Device::pci_bus, identity.pci_bus);
        Put(device, &Device::pci_device, identity.pci_device);
        Put(device, &Device::pci_function, identity.pci_function);
        return CYXWIZ_TEXT_RUNTIME_OK;
    });
}

void cyxwiz_text_runtime_set_log(cyxwiz_text_runtime_log log, void* user) {
    if (!module::Usable()) return;
    Guarded(nullptr, 0, [&] {
        module::SetLog(log, user);
        module::TakeLibraryMessages();
        return CYXWIZ_TEXT_RUNTIME_OK;
    });
}

int cyxwiz_text_runtime_sizes_get(const char* plan, uint64_t plan_bytes, const cyxwiz_text_runtime_options* options,
                                  cyxwiz_text_runtime_sizes* sizes, char* words, uint64_t words_bytes) {
    using Sizes = cyxwiz_text_runtime_sizes;
    if (!module::Usable()) return RefuseHere(words, words_bytes);
    if (!HasSize(sizes)) return Refuse("There is no place for the sizes, or their struct_bytes is not set.", words, words_bytes);
    return Guarded(words, words_bytes, [&] {
        const auto blueprint = WithListsOf(plan_bytes, [&] { return ReadBlueprint(plan, plan_bytes, options); });
        Put(sizes, &Sizes::weights_bytes, blueprint->sizes.weights);
        Put(sizes, &Sizes::cache_bytes, blueprint->sizes.cache);
        Put(sizes, &Sizes::working_bytes, blueprint->sizes.working);
        Put(sizes, &Sizes::computer_bytes, blueprint->sizes.computer);
        return CYXWIZ_TEXT_RUNTIME_OK;
    });
}

int cyxwiz_text_runtime_create(const char* plan, uint64_t plan_bytes, const cyxwiz_text_runtime_options* options,
                               cyxwiz_text_runtime** runtime, char* words, uint64_t words_bytes) {
    if (runtime != nullptr) *runtime = nullptr;
    if (!module::Usable()) return RefuseHere(words, words_bytes);
    if (runtime == nullptr) return Refuse("There is no place for the runtime.", words, words_bytes);
    return Guarded(words, words_bytes, [&] {
        *runtime = WithListsOf(plan_bytes, [&] {
                       return std::make_unique<cyxwiz_text_runtime>(ReadBlueprint(plan, plan_bytes, options));
                   }).release();
        return CYXWIZ_TEXT_RUNTIME_OK;
    });
}

int cyxwiz_text_runtime_weight(cyxwiz_text_runtime* runtime, const char* name, const uint64_t* shape, uint32_t dimensions, uint32_t type,
                               const void* numbers, uint64_t bytes, char* words, uint64_t words_bytes) {
    if (!module::Usable()) return RefuseHere(words, words_bytes);
    if (runtime == nullptr) return Refuse("No runtime was given.", words, words_bytes);
    if (name == nullptr) return Refuse("The weight has no name.", words, words_bytes);
    return Guarded(words, words_bytes, [&] {
        runtime->runtime.Give({name, static_cast<size_t>(Length(name))}, shape, dimensions, type, numbers, bytes);
        return CYXWIZ_TEXT_RUNTIME_OK;
    });
}

int cyxwiz_text_runtime_ready(cyxwiz_text_runtime* runtime, char* words, uint64_t words_bytes) {
    if (!module::Usable()) return RefuseHere(words, words_bytes);
    if (runtime == nullptr) return Refuse("No runtime was given.", words, words_bytes);
    return Guarded(words, words_bytes, [&] {
        runtime->runtime.Ready();
        return CYXWIZ_TEXT_RUNTIME_OK;
    });
}

int cyxwiz_text_runtime_next(cyxwiz_text_runtime* runtime, const int64_t* tokens, uint64_t count, uint64_t at, float* scores,
                             uint64_t scores_count, cyxwiz_text_runtime_cancel cancel, void* cancel_user, char* words, uint64_t words_bytes) {
    if (!module::Usable()) return RefuseHere(words, words_bytes);
    if (runtime == nullptr) return Refuse("No runtime was given.", words, words_bytes);
    return Guarded(words, words_bytes, [&] {
        return runtime->runtime.Next(tokens, count, at, scores, scores_count, cancel, cancel_user) ? CYXWIZ_TEXT_RUNTIME_OK
                                                                                                  : CYXWIZ_TEXT_RUNTIME_CANCELLED;
    });
}

uint64_t cyxwiz_text_runtime_held(const cyxwiz_text_runtime* runtime) { return runtime == nullptr ? 0 : runtime->runtime.Held(); }

void cyxwiz_text_runtime_clear(cyxwiz_text_runtime* runtime) {
    if (runtime == nullptr) return;
    char words[512] = "";
    const int status = Guarded(words, sizeof(words), [&] {
        runtime->runtime.Clear();
        return CYXWIZ_TEXT_RUNTIME_OK;
    });
    if (status != CYXWIZ_TEXT_RUNTIME_OK) module::Log(module::LogLevel::Error, words);
}

int cyxwiz_text_runtime_facts_get(const cyxwiz_text_runtime* runtime, cyxwiz_text_runtime_facts* facts) {
    using Facts = cyxwiz_text_runtime_facts;
    if (!module::Usable() || runtime == nullptr || !HasSize(facts)) return CYXWIZ_TEXT_RUNTIME_REFUSED;
    const Facts now = runtime->runtime.Facts();
    Put(facts, &Facts::weights_bytes, now.weights_bytes);
    Put(facts, &Facts::cache_bytes, now.cache_bytes);
    Put(facts, &Facts::working_bytes, now.working_bytes);
    Put(facts, &Facts::jobs, now.jobs);
    Put(facts, &Facts::allocations, now.allocations);
    Put(facts, &Facts::positions, now.positions);
    Put(facts, &Facts::held, now.held);
    Put(facts, &Facts::vocabulary, now.vocabulary);
    Put(facts, &Facts::score_width, now.score_width);
    Put(facts, &Facts::longest_part, now.longest_part);
    Put(facts, &Facts::threads, now.threads);
    Put(facts, &Facts::device, now.device);
    Put(facts, &Facts::computer_bytes, now.computer_bytes);
    return CYXWIZ_TEXT_RUNTIME_OK;
}

void cyxwiz_text_runtime_destroy(cyxwiz_text_runtime* runtime) { delete runtime; }

}  // extern "C"
