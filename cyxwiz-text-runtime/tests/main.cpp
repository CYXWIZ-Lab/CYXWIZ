// The module's own tests, for one module file: `cyxwiz-text-runtime-tests <level>
// [--one-by-one] [folder of fixed cases]`; without a folder, the one of the source
// tree. They know the file by its C interface only.
//
// The library inside computes a norm and the gain after it as one operation,
// unless a variable of the environment tells it not to. Which of the two a user
// gets is not known here, so the scores are compared both ways: with
// --one-by-one the variable is set, and only the scores are tested.

#include "checks.h"
#include "module_file.h"
#include "tests.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

#if !defined(CYXWIZ_TEXT_RUNTIME_CASES)
#error "CYXWIZ_TEXT_RUNTIME_CASES: the folder of the fixed cases, from the build"
#endif

namespace {

template <typename Test>
void Run(const char* name, const Test& test) {
    const uint64_t done = checks::g_done;
    const uint64_t failed = checks::g_failed;
    try {
        test();
    } catch (const std::exception& error) {
        CHECK_SAYING(false, std::string("the test ended early: ") + error.what());
    }
    std::printf("%-28s %8llu checks, %llu failed\n", name, static_cast<unsigned long long>(checks::g_done - done),
                static_cast<unsigned long long>(checks::g_failed - failed));
    std::fflush(stdout);
}

// Read by the library once, when the first runtime is made.
void ComputeOneByOne() {
#if defined(_WIN32)
    _putenv_s("GGML_CPU_DISABLE_FUSION", "1");
#else
    setenv("GGML_CPU_DISABLE_FUSION", "1", 1);
#endif
}

int Told(const std::string& level) {
    std::string not_tested;
    for (const std::string& what : checks::g_not_tested) not_tested += (not_tested.empty() ? "; NOT TESTED HERE: " : ", ") + what;
    std::printf("level %s: %llu checks, %llu failed%s\n", level.c_str(), static_cast<unsigned long long>(checks::g_done),
                static_cast<unsigned long long>(checks::g_failed), not_tested.c_str());
    return checks::g_failed == 0 ? 0 : 1;
}

}  // namespace

int main(int count, char** arguments) {
    std::vector<std::string> rest(arguments + (std::min)(count, 2), arguments + count);
    const std::string mode = !rest.empty() && rest[0].substr(0, 2) == "--" ? rest[0] : "";
    if (!mode.empty()) rest.erase(rest.begin());
    const bool one_by_one = mode == "--one-by-one";
    const bool ends = mode == "--library-ends" || mode == "--library-ends-with-log";
    if (count < 2 || rest.size() > 1 || (!mode.empty() && !one_by_one && !ends)) {
        std::printf("usage: %s <level> [--one-by-one] [folder of fixed cases]\n", count > 0 ? arguments[0] : "cyxwiz-text-runtime-tests");
        return 2;
    }
    const std::string level = arguments[1];
    const std::string cases = rest.empty() ? CYXWIZ_TEXT_RUNTIME_CASES : rest[0];
    if (one_by_one) ComputeOneByOne();
    std::string why;
    const auto file = ModuleFile::Load(level, why);
    if (!CHECK_SAYING(file != nullptr, why)) return 1;
    if (ends) return EndInLibrary(*file, mode == "--library-ends-with-log");

    Run("abi and info", [&] { TestAbiAndInfo(*file, level); });
    Run("ranks", [] { TestRanks(); });
    cyxwiz_text_runtime_info info = {};
    info.struct_bytes = sizeof(info);
    file->info_get(&info);
    if (info.usable == 0) {
        std::printf("This computer cannot run level %s: %s. Only its refusals are tested.\n", level.c_str(), info.why_not);
        Run("not usable", [&] { TestNotUsable(*file); });
    } else if (one_by_one) {
        Run("fixed cases", [&] { TestCases(*file, cases); });
        Run("random plans", [&] { TestRandomPlans(*file); });
        Run("long text", [&] { TestLongText(*file); });
    } else {
        Run("interface", [&] { TestInterface(*file); });
        Run("words", [&] { TestWords(*file); });
        Run("damaged plans", [&] { TestDamagedPlans(*file); });
        Run("numbers in plans", [&] { TestNumbersInPlans(*file); });
        Run("small numbers in plans", [&] { TestSmallNumbersInPlans(*file); });
        Run("sizes together", [&] { TestSizesTogether(*file); });
        Run("options", [&] { TestOptions(*file); });
        Run("weights", [&] { TestWeights(*file); });
        Run("next", [&] { TestNext(*file); });
        Run("cancel", [&] { TestCancel(*file); });
        Run("not finite", [&] { TestNotFinite(*file); });
        Run("fixed cases", [&] { TestCases(*file, cases); });
        Run("activations", [&] { TestActivations(*file); });
        Run("random plans", [&] { TestRandomPlans(*file); });
        Run("long text", [&] { TestLongText(*file); });
        Run("two at once", [&] { TestTwoAtOnce(*file, cases); });
        Run("counters and sizes", [&] { TestCountersAndSizes(*file, cases); });
        Run("nothing taken in next", [&] { TestNothingTakenInNext(*file); });
        Run("no memory", [&] { TestNoMemory(*file); });
        Run("the library ends", [&] { TestLibraryEnds(level); });
        Run("create and destroy", [&] { TestCreateAndDestroy(*file); });
    }
    return Told(level);
}
