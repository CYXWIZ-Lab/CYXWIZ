#pragma once

// The OpenCL provider's small-network ceiling set for one scope, then put
// back: the parity tests and the benchmarks run networks above it
// (5,000,000 rows x weights), where the provider would otherwise decline, and
// the trainer tests set it low to see a run plan around a declined call.
// 0: no ceiling. Only in a build with the OpenCL provider; no effect while
// its module is not loaded.

#ifdef CYXWIZ_HAS_OPENCL_DNN_PROVIDER
#include <cyxwiz/neural_provider.h>

#include <cstddef>

class OpenclMlpCeilingOverride {
public:
    explicit OpenclMlpCeilingOverride(size_t ceiling_work) {
        cyxwiz::SetOpenclProviderMlpCeilingForTesting(ceiling_work);
    }
    ~OpenclMlpCeilingOverride() { cyxwiz::SetOpenclProviderMlpCeilingForTesting(previous_); }
    OpenclMlpCeilingOverride(const OpenclMlpCeilingOverride&) = delete;
    OpenclMlpCeilingOverride& operator=(const OpenclMlpCeilingOverride&) = delete;

private:
    size_t previous_ = cyxwiz::OpenclProviderMlpCeilingWork();
};
#endif
