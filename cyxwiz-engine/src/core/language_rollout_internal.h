#pragma once
#include "language_rollout.h"
namespace cyxwiz::feedback::frozen {
struct Encoder;
}
namespace cyxwiz::rollout {
void CheckSources(const Batch&, const Request&, const std::string& output);
using Collector =
    std::function<Result(feedback::frozen::Encoder&, const std::string&, uint32_t, const Hooks&)>;
// Worker-local. Frozen reference and reward decoders are shared across successive collections.
Collector MakeCollector(Request, const Batch&);
Collector MakeCollector(Request, std::vector<Prompt>);
} // namespace cyxwiz::rollout