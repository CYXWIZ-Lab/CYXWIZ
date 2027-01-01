#pragma once

// Can this processor run this file? Everything here runs before that is
// known, so it is plain code: compiled without the level's processor flags,
// and calling no inline function of the standard library. A linker may keep
// the copy of such a function that the library underneath was compiled with,
// and that copy uses instructions the processor may not have.

#include <cstdint>

namespace cyxwiz::text_runtime {

// True when this processor, and the operating system on it, can run this file.
bool Usable();

// When it cannot: "this processor has no AVX512F, ...". Empty otherwise.
const char* WhyNotUsable();

// The processor's own name for itself, or null when it has none to tell.
const char* ProcessorName();

}  // namespace cyxwiz::text_runtime
