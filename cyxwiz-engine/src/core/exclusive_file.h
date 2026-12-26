#pragma once

// A file one holder has at a time: no other can take it until this one lets go
// or its process ends, also on a crash (the system frees it). On Windows an
// open file no other open may share, elsewhere an exclusive flock. A second
// holder in the same process is refused like one in another. The file stays in
// place when it is let go. GUI-free.

#include <filesystem>
#include <string>

namespace cyxwiz::core {

class ExclusiveFile {
public:
    enum class Taken { Held, Busy, Failed };

    ExclusiveFile() = default;
    ~ExclusiveFile();
    ExclusiveFile(const ExclusiveFile&) = delete;
    ExclusiveFile& operator=(const ExclusiveFile&) = delete;

    // Lets go of what it holds, then takes `path` (made when it is not
    // there). Busy: another holder has it. Failed, with the system's error
    // code in `code`: the file cannot be opened or locked.
    Taken Take(const std::filesystem::path& path, int& code);
    bool Held() const;
    void Release();

    // Whether a holder has `path` now. A file that is not there is held by no
    // one, and none is made.
    static bool HeldNow(const std::filesystem::path& path);

private:
#ifdef _WIN32
    void* handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

}  // namespace cyxwiz::core
