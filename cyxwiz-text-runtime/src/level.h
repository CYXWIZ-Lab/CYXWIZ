#pragma once

// What tells one module file from another. Each file is linked from the same
// code and one small object with these values (level.cpp).

#include <cstdint>

namespace cyxwiz::text_runtime {

// The instructions a file's build of the library underneath may use.
enum class Level : uint32_t {
    Base = 0,      // what the compiler takes for granted for this kind of processor
    Haswell = 1,   // SSE4.2, AVX, F16C, FMA, AVX2, BMI1, BMI2
    SkylakeX = 2,  // and AVX-512 F, CD, BW, DQ, VL
};

extern const Level kLevel;
extern const char* const kLevelName;
extern const uint32_t kLevelRank;

}  // namespace cyxwiz::text_runtime
