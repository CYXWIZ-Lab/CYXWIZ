#pragma once

#include <future>
#include <string>

namespace cyxwiz::runtime {

struct ActiveRuntime;
// Use only the snapshot returned under the retained engine ownership lock.
// A caller retaining the future until shutdown need not block on the success log.
bool ConfigureActiveRuntimeDllSearch(const ActiveRuntime& runtime, std::string& error,
                                     std::future<void>* success_log = nullptr);
bool ConfigureActiveRuntimeDllSearchFromEnvironment(std::string& error);

}  // namespace cyxwiz::runtime
