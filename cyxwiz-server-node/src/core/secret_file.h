// secret_file.h - secrets in files that only their owner can read
#pragma once

#include <filesystem>
#include <string>

namespace cyxwiz::servernode::core {

struct SecretFileResult {
    std::string secret;  // empty when error is set
    std::string error;   // why the file was refused
};

// Reads the secret in `path`, without surrounding whitespace or line ends.
// A secret on the command line is readable by every user of the machine
// (the process list); a file can be kept to its owner. Refuses a file that is
// missing or empty and, outside Windows, one that its group or other users
// can read (chmod 600), as ssh does for private keys.
SecretFileResult ReadSecretFile(const std::filesystem::path& path);

// Writes `text` to `path` for its owner only: mode 600 outside Windows; there
// the rights of the folder count, and the profile's are the owner's. It goes to
// a second file first, which then takes the place of the old one, so a crash
// leaves a whole file. `to_disk` waits until the disk has it, so a power cut does
// too; a busy disk can take a minute over that, so not on a thread others wait for.
// Returns why it failed; empty: it is written.
std::string WriteSecretFile(const std::filesystem::path& path, const std::string& text, bool to_disk = false);
inline std::string WriteSecretFileToDisk(const std::filesystem::path& path, const std::string& text) {
    return WriteSecretFile(path, text, true);
}

// The same for a file that is no secret: whoever could read and change it still
// can, and when `path` is a link, the file it leads to is written.
std::string RewriteFile(std::filesystem::path path, const std::string& text);

}  // namespace cyxwiz::servernode::core
