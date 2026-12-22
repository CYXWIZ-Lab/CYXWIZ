#pragma once

#include "probe_diagnostics.h"

namespace cyxwiz {

// Replay, like a job probe, runs a private training loop on its calling thread.
using StudioReplayScope = ScopedProbeDiagnostics;

}  // namespace cyxwiz
