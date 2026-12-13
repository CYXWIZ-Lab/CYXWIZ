#pragma once

// Where the prepared-data caches that are kept by kind live: image sets
// ("images"), measured image quality ("quality"), audio manifests ("audio").

#include <filesystem>
#include <string>

namespace cyxwiz {

// The open project's folder (set when a project opens, "" when it closes).
void SetProjectCacheRoot(const std::string& root);

// <project>/cache/<kind> with a project open, the system temp folder's
// cyxwiz/<kind> without one.
std::filesystem::path ProjectCacheDir(const std::string& kind);

}  // namespace cyxwiz
