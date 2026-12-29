// Each running Engine gets its own log; only the first writes the layout
// (core/engine_instance): the lowest free number per log folder, held by a
// lock the system frees when the Engine ends; a lock file left by an Engine
// that ended is taken again; the log and rotation names per number. The lock
// itself (core/exclusive_file): one holder at a time, seen as held without
// being taken, free and in place once let go.

#include "../src/core/engine_instance.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
    if (!ok) ++failures;
}

namespace fs = std::filesystem;
using cyxwiz::core::EngineInstanceLock;

}  // namespace

int main() {
    const fs::path folder = fs::temp_directory_path() / "cyxwiz_test_engine_instance";
    std::error_code ec;
    fs::remove_all(folder, ec);
    fs::create_directories(folder, ec);

    std::printf("names\n");
    Check(cyxwiz::core::EngineInstanceLogName(1) == "engine_log.txt", "the first Engine keeps engine_log.txt");
    Check(cyxwiz::core::EngineInstanceLogName(2) == "engine_log-2.txt", "a second writes engine_log-2.txt");
    Check(cyxwiz::core::EngineInstanceOlderLogName(1, 3) == "engine_log.3.txt", "the first rotates as before");
    Check(cyxwiz::core::EngineInstanceOlderLogName(2, 1) == "engine_log-2.1.txt", "a second rotates its own");
    Check(cyxwiz::core::EngineInstanceLockName(1) == "engine_instance.lock" &&
              cyxwiz::core::EngineInstanceLockName(3) == "engine_instance-3.lock",
          "the lock files");
    Check(cyxwiz::core::EngineInstanceWritesLayout(1) && !cyxwiz::core::EngineInstanceWritesLayout(2) &&
              cyxwiz::core::EngineInstanceWritesLayout(0),
          "only the first (or one without a lock) writes the layout");

    std::printf("locks\n");
    // A lock file an Engine left when it ended is not held: it is taken again
    std::ofstream(folder / "engine_instance.lock") << "";
    std::string error;
    EngineInstanceLock first;
    Check(first.Acquire(folder, error) == 1 && error.empty(), "the first Engine is number 1 " + error);
    {
        EngineInstanceLock second, third;
        Check(second.Acquire(folder, error) == 2, "a second running Engine is number 2 " + error);
        Check(third.Acquire(folder, error) == 3, "a third is number 3 " + error);
        second.Release();
        EngineInstanceLock again;
        Check(again.Acquire(folder, error) == 2, "a freed number is taken by the next Engine " + error);
    }
    first.Release();
    EngineInstanceLock after;
    Check(after.Acquire(folder, error) == 1, "once the first ends, the next Engine is the first again " + error);
    after.Release();

    const fs::path missing = folder / "no" / "such" / "folder";
    EngineInstanceLock none;
    Check(none.Acquire(missing, error) == 0 && !error.empty(), "a folder that cannot hold a lock gives 0 and why: " + error);

    std::printf("the file one holder has\n");
    using cyxwiz::core::ExclusiveFile;
    using Taken = ExclusiveFile::Taken;
    const fs::path held = folder / "held.lock";
    int code = 0;
    Check(!ExclusiveFile::HeldNow(held) && !fs::exists(held), "a file that is not there is held by no one, and none is made");
    ExclusiveFile one, two;
    Check(one.Take(held, code) == Taken::Held && one.Held() && code == 0 && fs::exists(held), "the first holder takes it");
    Check(two.Take(held, code) == Taken::Busy && !two.Held(), "a second holder is told it is busy");
    Check(ExclusiveFile::HeldNow(held) && one.Held(), "it is seen as held, and stays with its holder");
    one.Release();
    Check(!one.Held() && !ExclusiveFile::HeldNow(held) && fs::exists(held), "let go, it is free and stays in place");
    Check(two.Take(held, code) == Taken::Held && two.Held(), "the next holder takes it");
    Check(two.Take(folder / "other.lock", code) == Taken::Held && !ExclusiveFile::HeldNow(held),
          "taking another file lets go of the first");
    Check(one.Take(missing / "held.lock", code) == Taken::Failed && code != 0 && !one.Held(),
          "a file that cannot be made fails with the system's code");
    two.Release();

    std::printf("the process number\n");
    Check(cyxwiz::core::EngineInstanceNumber() == 1, "1 until set");
    cyxwiz::core::SetEngineInstanceNumber(2);
    Check(cyxwiz::core::EngineInstanceNumber() == 2, "the number set at start");

    fs::remove_all(folder, ec);
    if (failures == 0) std::printf("test_engine_instance: all checks passed\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
