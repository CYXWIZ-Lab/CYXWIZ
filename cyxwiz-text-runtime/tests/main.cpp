// The module's own tests, for one module file: `cyxwiz-text-runtime-tests <level>
// [--one-by-one] [folder of fixed cases]`; without a folder, the one of the source
// tree. The level `vulkan` is the file for graphics cards, tested on every card
// the computer has, or on the one that --device names. They know the file by its
// C interface only.
//
// The library inside computes a norm and the gain after it as one operation,
// and others like it, unless a variable of the environment tells it not to.
// Which of the two a user gets is not known here, so the scores are compared
// both ways: with --one-by-one the variable is set, and only the scores are tested.

#include "card_memory.h"
#include "checks.h"
#include "driver.h"
#include "model.h"
#include "module_file.h"
#include "tests.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(CYXWIZ_TEXT_RUNTIME_CASES)
#error "CYXWIZ_TEXT_RUNTIME_CASES: the folder of the fixed cases, from the build"
#endif

namespace {

// The one test that is wanted; empty: all.
std::string g_only_test;
bool g_found_it = false;

template <typename Test>
void Run(const char* name, const Test& test) {
    if (!g_only_test.empty() && g_only_test != name) return;
    g_found_it = true;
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
    _putenv_s("GGML_VK_DISABLE_FUSION", "1");
#else
    setenv("GGML_CPU_DISABLE_FUSION", "1", 1);
    setenv("GGML_VK_DISABLE_FUSION", "1", 1);
#endif
}

// What a file for the processor and one for graphics cards have in common. `one_by_one`: the scores alone.
void TestOnTarget(const ModuleFile& file, const std::string& cases, bool one_by_one) {
    if (one_by_one) {
        Run("fixed cases", [&] { TestCases(file, cases); });
        Run("random plans", [&] { TestRandomPlans(file); });
        Run("long text", [&] { TestLongText(file); });
        return;
    }
    Run("interface", [&] { TestInterface(file); });
    Run("words", [&] { TestWords(file); });
    Run("damaged plans", [&] { TestDamagedPlans(file); });
    Run("numbers in plans", [&] { TestNumbersInPlans(file); });
    Run("small numbers in plans", [&] { TestSmallNumbersInPlans(file); });
    Run("sizes together", [&] { TestSizesTogether(file); });
    Run("options", [&] { TestOptions(file); });
    Run("weights", [&] { TestWeights(file); });
    Run("next", [&] { TestNext(file); });
    Run("cancel", [&] { TestCancel(file); });
    Run("not finite", [&] { TestNotFinite(file); });
    Run("fixed cases", [&] { TestCases(file, cases); });
    Run("activations", [&] { TestActivations(file); });
    Run("large means", [&] { TestLargeMeans(file); });
    Run("random plans", [&] { TestRandomPlans(file); });
    Run("long text", [&] { TestLongText(file); });
    Run("two at once", [&] { TestTwoAtOnce(file, cases); });
    Run("counters and sizes", [&] { TestCountersAndSizes(file, cases); });
}

int Told(const std::string& level) {
    CHECK_SAYING(g_only_test.empty() || g_found_it, "no test that runs here has the name '" + g_only_test + "'");
    std::string not_tested;
    for (const std::string& what : checks::g_not_tested) not_tested += (not_tested.empty() ? "; NOT TESTED HERE: " : ", ") + what;
    std::printf("level %s: %llu checks, %llu failed%s\n", level.c_str(), static_cast<unsigned long long>(checks::g_done),
                static_cast<unsigned long long>(checks::g_failed), not_tested.c_str());
    return checks::g_failed == 0 ? 0 : 1;
}

// What a test program ends with that had nothing to test; the build tells ctest.
constexpr int kSkipped = 77;

// As part of the whole project this program follows its test device switch like every other test that computes on a card:
// not set, no card is used. The switch names ArrayFire's ways to a card; to any of them, every card is tested here.
bool CardsAreWanted() {
#if defined(CYXWIZ_TEXT_RUNTIME_DEVICE_SWITCH)
    const char* const set = std::getenv("CYXWIZ_TEST_ARRAYFIRE_BACKEND");
    const std::string wanted = set != nullptr ? set : "";
    if (wanted.empty() || wanted == "cpu") return false;
    for (const char* const card : {"cuda", "opencl", "oneapi", "default"})
        if (wanted == card) return true;
    throw std::runtime_error("CYXWIZ_TEST_ARRAYFIRE_BACKEND is '" + wanted + "'; it is cpu, cuda, opencl, oneapi or default");
#else
    return true;
#endif
}

// Cards that the computer's Vulkan shows and the file does not list, by name.
std::string NotListed(const ModuleFile& file) {
    // What a user hides of the library's is not there for the file either
    if (std::getenv("GGML_VK_VISIBLE_DEVICES") != nullptr) {
        checks::NotTested("whether every graphics card is listed: GGML_VK_VISIBLE_DEVICES says which ones are");
        return {};
    }
    std::string missing;
    for (const SeenCard& card : SeeCards()) {
        bool listed = !card.usable;
        for (uint32_t number = 0; number < file.device_count() && !listed; ++number) {
            cyxwiz_text_runtime_device device = {};
            device.struct_bytes = sizeof(device);
            file.device_get(number, &device, nullptr, 0);
            // A card with two drivers is there twice and listed once; the two may agree on the second number alone
            listed = device.known == 0 ? card.name == device.name
                                       : std::equal(card.uuid.begin(), card.uuid.end(), std::begin(device.uuid), std::end(device.uuid)) ||
                                             std::equal(card.luid.begin(), card.luid.end(), std::begin(device.luid), std::end(device.luid));
        }
        if (!listed) missing += (missing.empty() ? "" : ", ") + card.name;
    }
    return missing;
}

// The file for graphics cards, on all of them or on `only`. A computer without one, and a build without the file, have
// nothing to test.
int TestCards(const std::string& cases, const std::string& mode, int only) {
    if (!CardsAreWanted()) {
        std::printf("SKIPPED: the tests' device switch names no graphics card (CYXWIZ_TEST_ARRAYFIRE_BACKEND)\n");
        return kSkipped;
    }
    std::string why;
    auto file = ModuleFile::Load("vulkan", why);
    if (file == nullptr) {
#if defined(CYXWIZ_TEXT_RUNTIME_WITH_VULKAN)
        // Without the system's Vulkan loader the file cannot be loaded, which is how a program sees that there is no card
        if (!CHECK_SAYING(SeeCards().empty(), why)) return 1;
        std::printf("SKIPPED: the file for graphics cards cannot be loaded here (%s)\n", why.c_str());
#else
        std::printf("SKIPPED: this build has no file for graphics cards\n");
#endif
        return kSkipped;
    }
    g_target.card = true;
    driver::StandBetween(*file);
    if (mode == "--driver-error") return FailInDriver(*file);
    if (mode == "--32-bits") return ComputeIn32Bits(*file);
    if (mode == "--small-pieces") return TakeSmallPieces(*file);
    if (mode == "--small-card") return TakeOfSmallCard(*file);
    if (mode == "--no-card-memory") return GiveNoCardMemory(*file);
    if (mode == "--small-groups") return ShareLittle(*file);
    g_target.device = static_cast<uint32_t>((std::max)(only, 0));
    if (mode == "--lost-card") return LoseCard(*file);
    if (mode == "--refused-job") return RefuseJob(*file);
    if (mode == "--failed-build") return FailToBuild(*file);
    if (mode == "--through-memory") return SendThroughMemory(*file);

    Run("abi and info", [&] { TestAbiAndInfo(*file, "vulkan", ""); });
    const uint32_t count = file->device_count();
    Run("every card", [&] {
        const std::string missing = NotListed(*file);
        CHECK_SAYING(missing.empty(), "not in the file's list: " + missing);
    });
    if (count == 0) {
        cyxwiz_text_runtime_device device = {};
        device.struct_bytes = sizeof(device);
        char words[512] = {};
        CHECK_SAYING(file->device_get(0, &device, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_REFUSED, words);
        const int told = Told("vulkan");
        std::printf("SKIPPED: %s\n", words);
        return told == 0 ? kSkipped : told;
    }
    if (only >= 0 && !CHECK_SAYING(static_cast<uint32_t>(only) < count, "this computer has " + std::to_string(count) + " cards")) return 1;
    for (uint32_t number = 0; number < count; ++number) {
        if (only >= 0 && number != static_cast<uint32_t>(only)) continue;
        g_target.device = number;
        cyxwiz_text_runtime_device device = {};
        device.struct_bytes = sizeof(device);
        file->device_get(number, &device, nullptr, 0);
        std::printf("---- graphics card %u: %s\n", number, device.name);
        TestOnTarget(*file, cases, mode == "--one-by-one");
        if (!mode.empty()) continue;
        Run("which card", [&] { TestWhichCard(*file); });
        Run("card memory", [&] { TestCardMemory(*file); });
        Run("held beside the card", [&] { TestHeldBesideCard(*file); });
        Run("card too small", [&] { TestCardTooSmall(*file); });
        Run("full card", [&] { TestFullCard(*file); });
        Run("all taken when ready", [&] { TestAllTakenWhenReady(*file); });
        Run("nothing taken in next", [&] { TestNothingTakenInNext(*file); });
        Run("no memory", [&] { TestNoMemory(*file); });
        Run("wide heads", [&] { TestWideHeads(*file); });
        Run("clear", [&] { TestClearIsShort(*file); });
        Run("long parts", [&] { TestLongParts(*file); });
    }
    if (mode.empty()) {
        Run("cards in turn", [&] { TestCardsInTurn(*file); });
        Run("programs of their own", [&] { TestOnesOwnPrograms(count); });
        // The driver's threads may still run in it
        const size_t loaded = LoadedFiles();
        file.reset();
        Run("stays loaded", [&] { CHECK(LoadedFiles() == loaded); });
    }
    return Told("vulkan");
}

int Usage(const char* program) {
    std::printf("usage: %s <level> [--one-by-one] [--only <test>] [folder of fixed cases]\n"
                "       %s vulkan [--one-by-one] [--only <test>] [--device <number>] [folder of fixed cases]\n"
                "       a test is named as in the lines this program prints, such as 'long text'\n",
                program, program);
    return 2;
}

}  // namespace

int main(int count, char** arguments) {
    const char* const program = count > 0 ? arguments[0] : "cyxwiz-text-runtime-tests";
    std::vector<std::string> rest(arguments + (std::min)(count, 2), arguments + count);
    if (count < 2) return Usage(program);
    const std::string level = arguments[1];
    const bool cards = level == "vulkan";
    std::string mode;
    int only = -1;
    while (!rest.empty() && rest[0].substr(0, 2) == "--") {
        if (rest[0] == "--device" && cards && rest.size() > 1 && !rest[1].empty() && rest[1].size() < 4 &&
            rest[1].find_first_not_of("0123456789") == std::string::npos) {
            only = std::stoi(rest[1]);
            rest.erase(rest.begin());
        } else if (rest[0] == "--only" && rest.size() > 1 && g_only_test.empty()) {
            g_only_test = rest[1];
            rest.erase(rest.begin());
        } else if (mode.empty()) {
            mode = rest[0];
        } else {
            return Usage(program);
        }
        rest.erase(rest.begin());
    }
    const bool ends = mode == "--library-ends" || mode == "--library-ends-with-log";
    bool own_program = false;
    for (const char* const one :
         {"--driver-error", "--32-bits", "--small-pieces", "--small-card", "--no-card-memory", "--small-groups", "--lost-card", "--refused-job",
          "--failed-build", "--through-memory"})
        own_program = own_program || mode == one;
    if (rest.size() > 1 || (!mode.empty() && mode != "--one-by-one" && !(cards ? own_program : ends))) return Usage(program);
    const std::string cases = rest.empty() ? CYXWIZ_TEXT_RUNTIME_CASES : rest[0];
    if (mode == "--one-by-one") ComputeOneByOne();
    if (cards) {
        try {
            return TestCards(cases, mode, only);
        } catch (const std::exception& error) {
            std::printf("FAILED: %s\n", error.what());
            return 1;
        }
    }

    std::string why;
    const auto file = ModuleFile::Load(level, why);
    if (!CHECK_SAYING(file != nullptr, why)) return 1;
    if (ends) return EndInLibrary(*file, mode == "--library-ends-with-log");

    Run("abi and info", [&] { TestAbiAndInfo(*file, "cpu", level); });
    Run("ranks", [] { TestRanks(); });
    Run("library rules", [] { TestLibraryRules(); });
    cyxwiz_text_runtime_info info = {};
    info.struct_bytes = sizeof(info);
    file->info_get(&info);
    if (info.usable == 0) {
        std::printf("This computer cannot run level %s: %s. Only its refusals are tested.\n", level.c_str(), info.why_not);
        Run("not usable", [&] { TestNotUsable(*file); });
        return Told(level);
    }
    TestOnTarget(*file, cases, mode == "--one-by-one");
    if (mode.empty()) {
        Run("nothing taken in next", [&] { TestNothingTakenInNext(*file); });
        Run("no memory", [&] { TestNoMemory(*file); });
        Run("the library ends", [&] { TestLibraryEnds(level); });
        Run("create and destroy", [&] { TestCreateAndDestroy(*file); });
    }
    return Told(level);
}
