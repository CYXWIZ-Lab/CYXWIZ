// A file with the name of a text runtime module that this program cannot use,
// for test_module_runtime. The build says what is wrong with it:
//   FAKE_ABI           its interface number
//   FAKE_USABLE        whether this processor can run it
//   FAKE_PLAN_VERSION  the version of a plan's text it reads
// It has every function of the interface a program uses but the last one,
// cyxwiz_text_runtime_destroy. None but the first two may be called, and of a
// file with another interface number only the first: a wrong call ends the
// program. Built with CYXWIZ_TEXT_RUNTIME_BUILD, which exports them.

#include <cyxwiz_text_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace {

int Wrong(const char* call) {
    std::fprintf(stderr, "FAILED: a file that cannot be used was asked for %s\n", call);
    std::abort();
}

}  // namespace

extern "C" {

uint32_t cyxwiz_text_runtime_abi(void) { return FAKE_ABI; }

int cyxwiz_text_runtime_info_get(cyxwiz_text_runtime_info* info) {
    if (FAKE_ABI != CYXWIZ_TEXT_RUNTIME_ABI) return Wrong("what it is");
    std::snprintf(info->part, sizeof info->part, "cpu");
    std::snprintf(info->level, sizeof info->level, "fake");
    info->rank = 1000;
    info->usable = FAKE_USABLE;
    std::snprintf(info->why_not, sizeof info->why_not, "this processor is not the one of the fake");
    info->plan_version = FAKE_PLAN_VERSION;
    return CYXWIZ_TEXT_RUNTIME_OK;
}

void cyxwiz_text_runtime_set_log(cyxwiz_text_runtime_log, void*) { Wrong("its messages"); }
int cyxwiz_text_runtime_device_get(uint32_t, cyxwiz_text_runtime_device*, char*, uint64_t) { return Wrong("a device"); }
int cyxwiz_text_runtime_sizes_get(const char*, uint64_t, const cyxwiz_text_runtime_options*, cyxwiz_text_runtime_sizes*, char*, uint64_t) { return Wrong("its sizes"); }
int cyxwiz_text_runtime_create(const char*, uint64_t, const cyxwiz_text_runtime_options*, cyxwiz_text_runtime**, char*, uint64_t) { return Wrong("a runtime"); }
int cyxwiz_text_runtime_weight(cyxwiz_text_runtime*, const char*, const uint64_t*, uint32_t, uint32_t, const void*, uint64_t, char*, uint64_t) { return Wrong("a weight"); }
int cyxwiz_text_runtime_ready(cyxwiz_text_runtime*, char*, uint64_t) { return Wrong("being ready"); }
int cyxwiz_text_runtime_next(cyxwiz_text_runtime*, const int64_t*, uint64_t, uint64_t, float*, uint64_t, cyxwiz_text_runtime_cancel, void*, char*, uint64_t) { return Wrong("scores"); }
void cyxwiz_text_runtime_clear(cyxwiz_text_runtime*) { Wrong("clearing"); }
int cyxwiz_text_runtime_facts_get(const cyxwiz_text_runtime*, cyxwiz_text_runtime_facts*) { return Wrong("its facts"); }

}  // extern "C"
