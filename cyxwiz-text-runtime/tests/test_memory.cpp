// What the module says of its memory and work, against what this process and
// the system's own memory functions say.

#include "checks.h"
#include "large_plan.h"
#include "model.h"
#include "sample_plans.h"
#include "tests.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <malloc.h>
#include <psapi.h>
#else
#include <fstream>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#endif

// Where this program can stand in front of the memory functions, to count what
// is taken and to give nothing. Elsewhere the tests that need it say that they did not run.
#if defined(CYXWIZ_TEXT_RUNTIME_ADDRESS_CHECKED)
#define COUNTED_BY_THE_CHECKER
#elif defined(_WIN32)
#define COUNTED_BY_IMPORTS
#elif defined(__GLIBC__)
#define COUNTED_BY_NAME
#endif

#if defined(CYXWIZ_TEXT_RUNTIME_ADDRESS_CHECKED)
extern "C" int __sanitizer_install_malloc_and_free_hooks(void (*taken)(const volatile void*, size_t),
                                                         void (*given_back)(const volatile void*));
#endif

namespace {

namespace module = cyxwiz::text_runtime;

#if defined(CYXWIZ_TEXT_RUNTIME_ADDRESS_CHECKED)
// The address checker keeps what is given back for a while, and shadows all of it
constexpr bool kProcessMemoryTells = false;
#else
constexpr bool kProcessMemoryTells = true;
#endif

// Bytes this process has taken for itself; 0 where it cannot be told.
uint64_t ProcessBytes() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX counters = {};
    counters.cb = sizeof(counters);
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters)) == 0) return 0;
    return counters.PrivateUsage;
#else
    std::ifstream file("/proc/self/statm");
    uint64_t all = 0;
    uint64_t resident = 0;
    file >> all >> resident;
    return resident * static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
#endif
}

bool Within(uint64_t bytes, uint64_t told, double part) {
    return std::abs(static_cast<double>(bytes) - static_cast<double>(told)) <= part * static_cast<double>(told);
}

cyxwiz_text_runtime_sizes SizesOf(const ModuleFile& file, const std::string& plan, const cyxwiz_text_runtime_options& options) {
    cyxwiz_text_runtime_sizes sizes = {};
    sizes.struct_bytes = sizeof(sizes);
    char words[kWords] = {};
    CHECK_SAYING(file.sizes_get(plan.data(), plan.size(), &options, &sizes, words, sizeof(words)) == CYXWIZ_TEXT_RUNTIME_OK, words);
    return sizes;
}

// What is taken from the system, counted for every thread.
std::atomic<uint64_t> g_calls{0};
std::atomic<uint64_t> g_bytes{0};

[[maybe_unused]] void Count(size_t bytes) {
    g_calls.fetch_add(1);
    g_bytes.fetch_add(bytes);
}

// A system without memory: pieces of at least `g_refused_from` bytes are not
// given, after the first `g_given_before` of them. Nothing is refused while it is 0.
std::atomic<uint64_t> g_refused_from{0};
std::atomic<int64_t> g_given_before{0};
std::atomic<uint64_t> g_refused{0};

[[maybe_unused]] bool Given(size_t bytes) {
    Count(bytes);
    const uint64_t from = g_refused_from;
    if (from == 0 || bytes < from || g_given_before.fetch_sub(1) > 0) return true;
    g_refused.fetch_add(1);
    return false;
}

#if defined(COUNTED_BY_THE_CHECKER)

// The address checker stands in front of the memory functions itself, and tells
class CountedMemory {
public:
    static constexpr bool kRefuses = false;
    explicit CountedMemory(void*) {
        static const bool told = __sanitizer_install_malloc_and_free_hooks([](const volatile void*, size_t bytes) { Count(bytes); },
                                                                           [](const volatile void*) {}) != 0;
        counts_ = told;
    }
    bool Counts() const { return counts_; }

private:
    bool counts_ = false;
};

#elif defined(COUNTED_BY_IMPORTS)

// Counters in front of the memory functions the module file calls: its table
// of imported functions is pointed at these.

decltype(&malloc) g_malloc = nullptr;
decltype(&calloc) g_calloc = nullptr;
decltype(&realloc) g_realloc = nullptr;
decltype(&_aligned_malloc) g_aligned_malloc = nullptr;
decltype(&VirtualAlloc) g_virtual_alloc = nullptr;
decltype(&HeapAlloc) g_heap_alloc = nullptr;

void* __cdecl CountedMalloc(size_t bytes) { return Given(bytes) ? g_malloc(bytes) : nullptr; }
void* __cdecl CountedCalloc(size_t count, size_t bytes) { return Given(count * bytes) ? g_calloc(count, bytes) : nullptr; }
void* __cdecl CountedRealloc(void* memory, size_t bytes) { return Given(bytes) ? g_realloc(memory, bytes) : nullptr; }
void* __cdecl CountedAlignedMalloc(size_t bytes, size_t alignment) { return Given(bytes) ? g_aligned_malloc(bytes, alignment) : nullptr; }
void* WINAPI CountedVirtualAlloc(void* place, SIZE_T bytes, DWORD type, DWORD access) {
    Count(bytes);
    return g_virtual_alloc(place, bytes, type, access);
}
void* WINAPI CountedHeapAlloc(HANDLE heap, DWORD flags, SIZE_T bytes) {
    Count(bytes);
    return g_heap_alloc(heap, flags, bytes);
}

class CountedMemory {
public:
    static constexpr bool kRefuses = true;
    explicit CountedMemory(void* handle) {
        auto* const base = static_cast<unsigned char*>(handle);
        const auto* const dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        const auto* const headers = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
        const IMAGE_DATA_DIRECTORY& directory = headers->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
        if (directory.VirtualAddress == 0) return;
        for (auto* library = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(base + directory.VirtualAddress); library->Name != 0;
             ++library) {
            const auto* names = reinterpret_cast<const IMAGE_THUNK_DATA*>(base + library->OriginalFirstThunk);
            auto* places = reinterpret_cast<IMAGE_THUNK_DATA*>(base + library->FirstThunk);
            for (; names->u1.AddressOfData != 0; ++names, ++places) {
                if (IMAGE_SNAP_BY_ORDINAL(names->u1.Ordinal)) continue;
                const auto* const name =
                    reinterpret_cast<const char*>(reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(base + names->u1.AddressOfData)->Name);
                void** const place = reinterpret_cast<void**>(&places->u1.Function);
                Point(name, "malloc", place, g_malloc, &CountedMalloc);
                Point(name, "calloc", place, g_calloc, &CountedCalloc);
                Point(name, "realloc", place, g_realloc, &CountedRealloc);
                Point(name, "_aligned_malloc", place, g_aligned_malloc, &CountedAlignedMalloc);
                Point(name, "VirtualAlloc", place, g_virtual_alloc, &CountedVirtualAlloc);
                Point(name, "HeapAlloc", place, g_heap_alloc, &CountedHeapAlloc);
            }
        }
    }
    ~CountedMemory() {
        for (const Changed& changed : changed_) Write(changed.place, changed.before);
    }
    bool Counts() const { return changed_.size() >= 3; }

private:
    struct Changed {
        void** place;
        void* before;
    };

    template <typename Function>
    void Point(const char* name, const char* wanted, void** place, Function& before, Function to) {
        if (std::strcmp(name, wanted) != 0) return;
        before = reinterpret_cast<Function>(*place);
        changed_.push_back({place, *place});
        Write(place, reinterpret_cast<void*>(to));
    }

    static void Write(void** place, void* function) {
        DWORD access = 0;
        VirtualProtect(place, sizeof(void*), PAGE_READWRITE, &access);
        *place = function;
        VirtualProtect(place, sizeof(void*), access, &access);
    }

    std::vector<Changed> changed_;
};

#else

class CountedMemory {
public:
#if defined(COUNTED_BY_NAME)
    static constexpr bool kRefuses = true;
#else
    static constexpr bool kRefuses = false;
#endif
    explicit CountedMemory(void*) {}
    bool Counts() const { return kRefuses; }
};

#endif

}  // namespace

#if defined(COUNTED_BY_NAME)
// A program's own functions of these names stand before the C library's for
// every file it loads. The C library keeps its own under these other names, and
// takes back with free() what they gave.
extern "C" {
void* __libc_malloc(size_t bytes);
void* __libc_calloc(size_t count, size_t bytes);
void* __libc_realloc(void* memory, size_t bytes);
void* __libc_memalign(size_t alignment, size_t bytes);

void* malloc(size_t bytes) { return Given(bytes) ? __libc_malloc(bytes) : nullptr; }
void* calloc(size_t count, size_t bytes) { return Given(count * bytes) ? __libc_calloc(count, bytes) : nullptr; }
void* realloc(void* memory, size_t bytes) { return Given(bytes) ? __libc_realloc(memory, bytes) : nullptr; }
void* aligned_alloc(size_t alignment, size_t bytes) { return Given(bytes) ? __libc_memalign(alignment, bytes) : nullptr; }
int posix_memalign(void** memory, size_t alignment, size_t bytes) {
    void* const taken = Given(bytes) ? __libc_memalign(alignment, bytes) : nullptr;
    if (taken == nullptr) return ENOMEM;
    *memory = taken;
    return 0;
}
}
#endif

void TestCountersAndSizes(const ModuleFile& file, const std::string& folder) {
    struct Sample {
        std::string plan;
        uint64_t positions;
        uint64_t longest_part;
    };
    std::vector<Sample> samples = {{kFullPlan, 16, 0},
                                   {kFullPlan, 16, 1},
                                   {kFullPlan, 9, 4},
                                   {kSmallPlan, 32, 5},
                                   {LargePlan(3, 64, 50), 300, 0},
                                   {LargePlan(2, 128, 90), 1000, 100}};
    for (const std::string& path : CaseFiles(folder)) samples.push_back({ReadCase(path).plan, 12, 5});
    for (const Sample& sample : samples) {
        const module::Plan plan = module::ReadPlan(sample.plan);
        const auto options = Options(sample.positions, sample.longest_part);
        const cyxwiz_text_runtime_sizes told = SizesOf(file, sample.plan, options);
        Model model(file);
        if (!model.Start(sample.plan, FillWeights(plan, 4, {}, {0.0, 0.3}), options)) continue;
        cyxwiz_text_runtime_facts facts = model.Facts();
        CHECK(Within(facts.weights_bytes, told.weights_bytes, 0.1));
        CHECK(Within(facts.cache_bytes, told.cache_bytes, 0.1));
        CHECK(Within(facts.working_bytes, told.working_bytes, 0.1));
        CHECK(facts.jobs == 0 && facts.allocations == 0);
        // The weights are held once, and the cache is what the header says: keys and values of every position
        uint64_t numbers = 0;
        for (const module::Weight& weight : plan.weights) {
            uint64_t count = 1;
            for (const uint64_t dimension : weight.shape) count *= dimension;
            numbers += count;
        }
        CHECK(facts.weights_bytes >= numbers * 4 && facts.weights_bytes <= numbers * 4 + plan.weights.size() * 64);

        const auto longest = facts.longest_part;
        uint64_t jobs = 0;
        std::vector<float> scores;
        std::vector<int64_t> text(static_cast<size_t>(sample.positions));
        for (size_t i = 0; i < text.size(); ++i) text[i] = static_cast<int64_t>(i % plan.vocabulary);
        for (const uint64_t count : {sample.positions, uint64_t{1}, sample.positions / 2, sample.positions - 1}) {
            if (count == 0) continue;
            const Said said = model.Next({text.begin(), text.begin() + static_cast<std::ptrdiff_t>(count)}, 0, scores);
            CHECK_SAYING(said.status == CYXWIZ_TEXT_RUNTIME_OK, said.words);
            jobs += (count + longest - 1) / longest;
            CHECK(model.Facts().jobs == jobs);
        }
        for (uint64_t at = 1; at < sample.positions; ++at) {
            CHECK(model.Next({text[static_cast<size_t>(at)]}, at, scores).status == CYXWIZ_TEXT_RUNTIME_OK);
            ++jobs;
        }
        const cyxwiz_text_runtime_facts after = model.Facts();
        CHECK(after.jobs == jobs);
        CHECK(after.allocations == 0);
        CHECK(after.weights_bytes == facts.weights_bytes && after.cache_bytes == facts.cache_bytes &&
              after.working_bytes == facts.working_bytes);
        CHECK(after.held == sample.positions);
    }

    // What is told is what the process takes
    const std::string plan = LargePlan(6, 512, 4000);
    const auto options = Options(2000, 256);
    const cyxwiz_text_runtime_sizes told = SizesOf(file, plan, options);
    const uint64_t all = told.weights_bytes + told.cache_bytes + told.working_bytes;
    const Weights weights = FillWeights(module::ReadPlan(plan), 4, {}, {0.0, 0.05});
    const uint64_t before = ProcessBytes();
    Model model(file);
    CHECK(model.Start(plan, weights, options));
    const uint64_t taken = ProcessBytes() - before;
    std::printf("told %llu bytes (weights %llu, cache %llu, working space %llu), the process took %llu\n",
                static_cast<unsigned long long>(all), static_cast<unsigned long long>(told.weights_bytes),
                static_cast<unsigned long long>(told.cache_bytes), static_cast<unsigned long long>(told.working_bytes),
                static_cast<unsigned long long>(taken));
    if (kProcessMemoryTells) CHECK(Within(taken, all, 0.1));
    std::vector<float> scores;
    const uint64_t ready = ProcessBytes();
    CHECK(model.Next(std::vector<int64_t>(600, 1), 0, scores).status == CYXWIZ_TEXT_RUNTIME_OK);
    for (uint64_t at = 600; at < 640; ++at) CHECK(model.Next({2}, at, scores).status == CYXWIZ_TEXT_RUNTIME_OK);
    const uint64_t read = ProcessBytes();
    std::printf("reading took %lld bytes more\n", static_cast<long long>(read) - static_cast<long long>(ready));
    if (kProcessMemoryTells) CHECK(read < ready + (uint64_t{1} << 20));
}

void TestNothingTakenInNext(const ModuleFile& file) {
    const CountedMemory counted(file.handle);
#if !defined(COUNTED_BY_THE_CHECKER) && !defined(COUNTED_BY_IMPORTS) && !defined(COUNTED_BY_NAME)
    checks::NotTested("what next() takes from the system (on this system it is counted with the address checker only)");
    return;
#endif
    if (!CHECK(counted.Counts())) return;
    const std::string plan = LargePlan(4, 64, 50);
    Model model(file);
    if (!model.Start(plan, FillWeights(module::ReadPlan(plan), 4, {}, {0.0, 0.3}), Options(256, 32, 3))) return;
    // The counters count what the module takes: a plan is read into many small pieces
    const auto options = Options(256, 32, 3);
    cyxwiz_text_runtime_sizes sizes = {};
    sizes.struct_bytes = sizeof(sizes);
    g_calls = 0;
    file.sizes_get(plan.data(), plan.size(), &options, &sizes, nullptr, 0);
    const uint64_t to_read = g_calls;
    CHECK(to_read > 10);
    std::vector<float> scores(50);
    const std::vector<int64_t> text(256, 3);
    char words[kWords] = {};
    const auto measure = [&](uint64_t count, uint64_t at) {
        g_calls = 0;
        g_bytes = 0;
        const uint64_t jobs = model.Facts().jobs;
        const int status =
            file.next(model.Raw(), text.data(), count, at, scores.data(), scores.size(), nullptr, nullptr, words, sizeof(words));
        const uint64_t calls = g_calls;
        const uint64_t bytes = g_bytes;
        CHECK(status == CYXWIZ_TEXT_RUNTIME_OK);
        const uint64_t ran = model.Facts().jobs - jobs;
        // Nothing but the library's own two pieces for each job, given back at once: ggml_graph_compute() calls
        // ggml_cpu_init() (both in ggml-cpu.c), which makes and frees an empty context to start ggml's clock. That is
        // its ggml_context of 40 bytes and one of 16 (GGML_MEM_ALIGN) in ggml_init() (ggml.c). A moved pin that takes
        // more is to be seen here
        CHECK_SAYING(calls <= 2 * ran && bytes <= 56 * ran, std::to_string(count) + " tokens: " + std::to_string(calls) + " calls, " +
                                                                std::to_string(bytes) + " bytes, " + std::to_string(ran) + " jobs");
        return bytes;
    };
    measure(200, 0);
    uint64_t each = 0;
    for (uint64_t at = 200; at < 256; ++at) each = measure(1, at);
    std::printf("the module file took %llu bytes for one token, all of it the library's own for a job\n",
                static_cast<unsigned long long>(each));
}

void TestNoMemory(const ModuleFile& file) {
    const CountedMemory counted(file.handle);
    if (!CountedMemory::kRefuses) {
        checks::NotTested("what happens when the system gives no memory (tested on Windows and Linux with glibc, without the address checker)");
        return;
    }
    if (!CHECK(counted.Counts())) return;
    // Of many small tables, so that the lists made of them are larger than the smallest pieces too
    const std::string plan = LargePlan(40, 16, 50);
    const auto options = Options(256, 32, 1);
    // Every piece but the smallest is not given once: the library inside, which ends the program then, takes only
    // small ones, for a job and for one thread
    constexpr uint64_t kFrom = 2048;
    const auto refuse_each = [&](const char* what, const auto& call) {
        std::string told;
        int64_t before = 0;
        for (;; ++before) {
            char words[kWords] = {};
            g_refused = 0;
            g_given_before = before;
            g_refused_from = kFrom;
            const int status = call(words);
            g_refused_from = 0;
            if (g_refused == 0) {
                CHECK_SAYING(status == CYXWIZ_TEXT_RUNTIME_OK, words);
                break;
            }
            CHECK_SAYING(status == CYXWIZ_TEXT_RUNTIME_FAILED, std::string(what) + ", piece " + std::to_string(before));
            CHECK_SAYING(std::strstr(words, "memory") != nullptr && std::strstr(words, " bytes)") != nullptr, words);
            told += std::string(words) + "\n";
            if (before > 100000) break;
        }
        std::printf("%s: %lld pieces of memory, each not given once\n", what, static_cast<long long>(before));
        return told;
    };
    const auto names = [](const std::string& told, const std::vector<std::string>& pieces) {
        for (const std::string& piece : pieces) {
            const size_t at = told.find(" bytes) of memory for " + piece + ".");
            CHECK_SAYING(at != std::string::npos && told.rfind("This computer could not give ", at) != std::string::npos, piece + " in\n" + told);
        }
    };

    cyxwiz_text_runtime_sizes sizes = {};
    names(refuse_each("sizes_get",
                      [&](char* words) {
                          sizes = {};
                          sizes.struct_bytes = sizeof(sizes);
                          return file.sizes_get(plan.data(), plan.size(), &options, &sizes, words, kWords);
                      }),
          {"the list of weights", "the description of the model's operations"});
    CHECK(sizes.weights_bytes > 0);
    names(refuse_each("create",
                      [&](char* words) {
                          cyxwiz_text_runtime* runtime = nullptr;
                          const int status = file.create(plan.data(), plan.size(), &options, &runtime, words, kWords);
                          CHECK((runtime != nullptr) == (status == CYXWIZ_TEXT_RUNTIME_OK));
                          file.destroy(runtime);
                          return status;
                      }),
          {"the list of weights", "the description of the model's operations", "the weights", "the keys and values of the text",
           "the numbers of one part"});
}

int EndInLibrary(const ModuleFile& file, bool with_log) {
    // Without the system's window or report about a program that ended: this one is meant to
    std::signal(SIGABRT, [](int) { std::_Exit(3); });
    const CountedMemory counted(file.handle);
    if (with_log) file.set_log([](int level, const char* text, void*) { std::printf("log %d: %s\n", level, text); std::fflush(stdout); }, nullptr);
    Model model(file);
    std::vector<float> scores;
    if (!model.Start(kSmallPlan, FillWeights(module::ReadPlan(kSmallPlan), 4, {}), Options(4, 4, 1))) return 1;
    if (model.Next({1}, 0, scores).status != CYXWIZ_TEXT_RUNTIME_OK) return 1;
    // Not even the few bytes the library inside asks for at each job
    char words[kWords] = {};
    const int64_t token = 1;
    g_refused_from = 1;
    file.next(model.Raw(), &token, 1, 1, scores.data(), scores.size(), nullptr, nullptr, words, sizeof(words));
    g_refused_from = 0;
    std::printf("it went on: %s\n", words);
    return 1;
}

void TestLibraryEnds(const std::string& level) {
#if defined(COUNTED_BY_IMPORTS) || defined(COUNTED_BY_NAME)
    const auto run = [&](const std::string& mode, std::string& said) {
        const std::string command = "\"" + ProgramFolder() + "cyxwiz-text-runtime-tests\" " + level + " " + mode + " 2>&1";
#if defined(_WIN32)
        // The command interpreter takes off the outer quotes
        FILE* const pipe = _popen(("\"" + command + "\"").c_str(), "r");
#else
        FILE* const pipe = popen(command.c_str(), "r");
#endif
        if (!CHECK(pipe != nullptr)) return -1;
        char line[1024];
        while (std::fgets(line, sizeof(line), pipe) != nullptr) said += line;
#if defined(_WIN32)
        return _pclose(pipe);
#else
        const int ended = pclose(pipe);
        return WIFEXITED(ended) ? WEXITSTATUS(ended) : -1;
#endif
    };
    // The program ends, and not without a word: the reason and the place go to the standard error output
    std::string said;
    CHECK(run("--library-ends", said) == 3);
    CHECK_SAYING(said.find("cannot go on and ends this program") != std::string::npos && said.find("failed to allocate") != std::string::npos &&
                     said.find("fatal error") != std::string::npos && said.find("log ") == std::string::npos,
                 said);
    std::printf("without a log: %s", said.c_str());
    // Or to the log, and only there
    said.clear();
    CHECK(run("--library-ends-with-log", said) == 3);
    CHECK_SAYING(said.find("cannot go on and ends this program") == std::string::npos && said.find("log 3: ") != std::string::npos &&
                     said.find("failed to allocate") != std::string::npos && said.find("fatal error") != std::string::npos,
                 said);
#else
    (void)level;
    checks::NotTested("what is said when the library inside ends the program (tested on Windows and Linux with glibc, without the address checker)");
#endif
}

void TestCreateAndDestroy(const ModuleFile& file) {
    const std::string plan = LargePlan(4, 256, 4000);
    const Weights weights = FillWeights(module::ReadPlan(plan), 4, {}, {0.0, 0.1});
    std::vector<uint64_t> after;
    uint64_t held = 0;
    for (int time = 0; time < 21; ++time) {
        {
            Model model(file);
            if (!model.Start(plan, weights, Options(1000, 128))) return;
            std::vector<float> scores;
            CHECK(model.Next(std::vector<int64_t>(200, 1), 0, scores).status == CYXWIZ_TEXT_RUNTIME_OK);
            const cyxwiz_text_runtime_facts facts = model.Facts();
            held = facts.weights_bytes + facts.cache_bytes + facts.working_bytes;
        }
#if defined(__GLIBC__)
        // This C library keeps large pieces it was given back, for the next ones, until it is asked
        malloc_trim(0);
#endif
        after.push_back(ProcessBytes());
    }
    const uint64_t most = *std::max_element(after.begin() + 1, after.end());
    std::printf("a model of %llu bytes, 20 times more: the process at %llu bytes after the first and at most %llu later\n",
                static_cast<unsigned long long>(held), static_cast<unsigned long long>(after.front()),
                static_cast<unsigned long long>(most));
    // The system's own heap keeps some of what small pieces it was given back: far less than one model
    if (kProcessMemoryTells) CHECK(most <= after.front() + held / 20);
}
