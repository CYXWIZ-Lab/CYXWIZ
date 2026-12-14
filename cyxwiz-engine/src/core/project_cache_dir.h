#pragma once

// Where the prepared-data caches that are kept by kind live: image sets
// ("images"), measured image quality ("quality"), audio manifests and
// prepared audio sets ("audio").

#include <filesystem>
#include <string>

namespace cyxwiz {

// The open project's folder (set when a project opens, "" when it closes); a
// path, so a folder named outside the Windows code page is kept as it is.
void SetProjectCacheRoot(const std::filesystem::path& root);

// <project>/cache/<kind> with a project open, the system temp folder's
// cyxwiz/<kind> without one.
std::filesystem::path ProjectCacheDir(const std::string& kind);

}  // namespace cyxwiz
