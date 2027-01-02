#pragma once
namespace cyxwiz::language_graph {
// Emitted by the worker, independent of localized progress messages.
enum class Phase { Preparing, Collect, Verify, UpdatePolicy, Fit, Publish };
}
