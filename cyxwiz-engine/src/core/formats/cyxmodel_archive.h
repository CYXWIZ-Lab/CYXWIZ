#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace cyxwiz::formats {

using CyxModelAssets = std::map<std::string, std::vector<uint8_t>>;

// An entry to write: its bytes are made when its turn comes and let go after it, so a package can be larger
// than the memory at hand.
struct CyxModelEntry {
    uint64_t size = 0;
    std::function<std::vector<uint8_t>()> bytes;
};
using CyxModelEntries = std::map<std::string, CyxModelEntry>;

struct CyxModelArchiveLimits {
    // No limit of its own: an entry is never larger than the file that holds it, which is checked first
    uint64_t payload_bytes = (std::numeric_limits<uint64_t>::max)();
    uint32_t entries = 100000;
    uint32_t path_bytes = 4096;
};

// Storage for the existing package inventory, not a second model serializer.
// Throws on invalid input; Read publishes no partial assets. Binary output uses
// staged atomic replacement; directory output requires a new destination.
class CyxModelArchive {
public:
    static bool IsV3(const std::filesystem::path& path);
    // With `wanted`, only the entries it says yes to: the others are passed
    // over (their names, sizes and place in the file are checked, their bytes
    // are not read), so a small entry comes at once from a package of any size.
    // Every entry returned was checked against its SHA-256.
    static CyxModelAssets Read(const std::filesystem::path& path,
                              const CyxModelArchiveLimits& limits = {},
                              const std::function<bool(const std::string&)>& wanted = {});
    // The same, each entry handed over as it is read, in the package's order: only one is held at a time.
    // An entry that is damaged throws, after those before it were handed over.
    static void ForEach(const std::filesystem::path& path,
                        const std::function<void(const std::string& name, std::vector<uint8_t>&& data)>& take,
                        const CyxModelArchiveLimits& limits = {},
                        const std::function<bool(const std::string&)>& wanted = {});
    static void WriteBinary(const std::filesystem::path& path,
                            const CyxModelAssets& assets,
                            const CyxModelArchiveLimits& limits = {});
    static void WriteEntries(const std::filesystem::path& path,
                             const CyxModelEntries& entries,
                             const CyxModelArchiveLimits& limits = {});
    static void WriteDirectory(const std::filesystem::path& path,
                               const CyxModelAssets& assets,
                               const CyxModelArchiveLimits& limits = {});
};

} // namespace cyxwiz::formats
