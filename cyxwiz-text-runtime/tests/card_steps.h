#pragma once

// The steps the tests of graphics cards share.

#include "card_memory.h"
#include "checks.h"
#include "model.h"
#include "module_file.h"
#include "sample_plans.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

// The scores' limit, as in every other test of them.
inline constexpr double kClose = 1e-4;

inline bool Has(const std::string& text, const std::string& words) { return text.find(words) != std::string::npos; }

inline cyxwiz_text_runtime_device Device(const ModuleFile& file, uint32_t number) {
    cyxwiz_text_runtime_device device = {};
    device.struct_bytes = sizeof(device);
    char words[kWords] = {};
    CHECK_SAYING(file.device_get(number, &device, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_OK, words);
    return device;
}

// Bytes of the tested card's memory this process has, by its driver.
inline uint64_t Used(const ModuleFile& file, bool& told) {
    const cyxwiz_text_runtime_device device = Device(file, g_target.device);
    return CardBytes({std::begin(device.uuid), std::end(device.uuid)}, told);
}

// The same after the card did a little work: some drivers take back what was freed only then, or when it is much.
inline uint64_t Settled(const ModuleFile& file, bool& told) {
    {
        Model small(file);
        CHECK(small.Start(kSmallPlan, FillWeights(cyxwiz::text_runtime::ReadPlan(kSmallPlan), 1, {}), Options(8)));
    }
    return Used(file, told);
}

inline uint64_t All(const cyxwiz_text_runtime_sizes& sizes) { return sizes.weights_bytes + sizes.cache_bytes + sizes.working_bytes; }

inline Said Sizes(const ModuleFile& file, const std::string& plan, const cyxwiz_text_runtime_options& options, cyxwiz_text_runtime_sizes& sizes) {
    sizes = {};
    sizes.struct_bytes = sizeof(sizes);
    char words[kWords] = {};
    const int status = file.sizes_get(plan.data(), plan.size(), &options, &sizes, words, sizeof(words));
    return {status, words};
}

inline double Megabytes(uint64_t bytes) { return static_cast<double>(bytes) / 1048576.0; }

inline double Farthest(const std::vector<float>& scores, const std::vector<double>& wanted) {
    double distance = scores.size() == wanted.size() ? 0.0 : HUGE_VAL;
    for (size_t i = 0; i < scores.size() && i < wanted.size(); ++i)
        distance = (std::max)(distance, std::abs(static_cast<double>(scores[i]) - wanted[i]));
    return distance;
}

inline void SetVariable(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

// What a log was told, with the level in front of each line.
struct Heard {
    std::string text;
    int warnings = 0;
    int errors = 0;
};

inline void Hear(int level, const char* text, void* user) {
    auto* const heard = static_cast<Heard*>(user);
    heard->text += std::to_string(level) + " " + text + "\n";
    heard->warnings += level == 2 ? 1 : 0;
    heard->errors += level == 3 ? 1 : 0;
}
