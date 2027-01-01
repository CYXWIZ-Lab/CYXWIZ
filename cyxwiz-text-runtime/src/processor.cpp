#include "processor.h"

#include "level.h"

#if defined(__x86_64__) || defined(_M_X64)
#define CYXWIZ_TEXT_RUNTIME_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace cyxwiz::text_runtime {

namespace {

constexpr uint32_t kWhyNotBytes = 160;  // the size of `why_not` in the interface
constexpr uint32_t kNameBytes = 49;

#if defined(CYXWIZ_TEXT_RUNTIME_X86)

struct Registers {
    uint32_t a, b, c, d;
};

Registers AskProcessor(uint32_t leaf, uint32_t part) {
    Registers registers = {0, 0, 0, 0};
#if defined(_MSC_VER)
    int raw[4] = {0, 0, 0, 0};
    __cpuidex(raw, static_cast<int>(leaf), static_cast<int>(part));
    registers.a = static_cast<uint32_t>(raw[0]);
    registers.b = static_cast<uint32_t>(raw[1]);
    registers.c = static_cast<uint32_t>(raw[2]);
    registers.d = static_cast<uint32_t>(raw[3]);
#else
    __cpuid_count(leaf, part, registers.a, registers.b, registers.c, registers.d);
#endif
    return registers;
}

// The register sets the operating system saves when it changes threads.
// Only asked when the processor says OSXSAVE.
uint64_t SavedRegisterSets() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    uint32_t low = 0;
    uint32_t high = 0;
    __asm__ volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    return (static_cast<uint64_t>(high) << 32) | low;
#endif
}

struct Need {
    const char* name;
    bool there;
};

#endif

struct Answer {
    char why_not[kWhyNotBytes];
    char name[kNameBytes];
    bool usable;
};

void Append(char* text, uint32_t bytes, uint32_t& used, const char* more) {
    for (; *more != '\0' && used + 1 < bytes; ++more) text[used++] = *more;
    text[used] = '\0';
}

Answer Ask() {
    Answer answer;
    answer.why_not[0] = '\0';
    answer.name[0] = '\0';
    answer.usable = true;
#if defined(CYXWIZ_TEXT_RUNTIME_X86)
    const uint32_t last_leaf = AskProcessor(0, 0).a;
    const Registers one = AskProcessor(1, 0);
    const Registers seven = last_leaf >= 7 ? AskProcessor(7, 0) : Registers{0, 0, 0, 0};
    const uint32_t last_extended = AskProcessor(0x80000000u, 0).a;
    const Registers extended = last_extended >= 0x80000001u ? AskProcessor(0x80000001u, 0) : Registers{0, 0, 0, 0};
    const auto bit = [](uint32_t value, int at) { return ((value >> at) & 1u) != 0; };

    const uint64_t saved = bit(one.c, 27) ? SavedRegisterSets() : 0;
    const bool saves_256 = (saved & 0x06u) == 0x06u;
    const bool saves_512 = (saved & 0xE6u) == 0xE6u;
    // Beyond what the library underneath asks for: a compiler told to use AVX2
    // also uses the other instructions that came with it
    const Need haswell[] = {
        {"SSE4.2", bit(one.c, 20)},
        {"POPCNT", bit(one.c, 23)},
        {"MOVBE", bit(one.c, 22)},
        {"AVX", bit(one.c, 28) && saves_256},
        {"F16C", bit(one.c, 29) && saves_256},
        {"FMA", bit(one.c, 12) && saves_256},
        {"AVX2", bit(seven.b, 5) && saves_256},
        {"BMI1", bit(seven.b, 3)},
        {"BMI2", bit(seven.b, 8)},
        {"LZCNT", bit(extended.c, 5)},
    };
    const Need skylakex[] = {
        {"AVX512F", bit(seven.b, 16) && saves_512},
        {"AVX512CD", bit(seven.b, 28) && saves_512},
        {"AVX512BW", bit(seven.b, 30) && saves_512},
        {"AVX512DQ", bit(seven.b, 17) && saves_512},
        {"AVX512VL", bit(seven.b, 31) && saves_512},
    };
    uint32_t used = 0;
    const auto look = [&](const Need* needs, int count) {
        for (int i = 0; i < count; ++i) {
            if (needs[i].there) continue;
            Append(answer.why_not, kWhyNotBytes, used, answer.usable ? "this processor has no " : ", ");
            Append(answer.why_not, kWhyNotBytes, used, needs[i].name);
            answer.usable = false;
        }
    };
    if (kLevel == Level::Haswell || kLevel == Level::SkylakeX) look(haswell, 10);
    if (kLevel == Level::SkylakeX) look(skylakex, 5);

    if (last_extended >= 0x80000004u) {
        uint32_t at = 0;
        for (uint32_t leaf = 0x80000002u; leaf <= 0x80000004u; ++leaf) {
            const Registers part = AskProcessor(leaf, 0);
            const uint32_t words[4] = {part.a, part.b, part.c, part.d};
            for (int word = 0; word < 4; ++word)
                for (int shift = 0; shift < 32; shift += 8) {
                    const char c = static_cast<char>((words[word] >> shift) & 0xFFu);
                    // Some processors put spaces in front
                    if (c != '\0' && (c != ' ' || at > 0)) answer.name[at++] = c;
                }
        }
        while (at > 0 && answer.name[at - 1] == ' ') --at;
        answer.name[at] = '\0';
    }
#elif defined(__APPLE__)
    size_t bytes = kNameBytes;
    if (sysctlbyname("machdep.cpu.brand_string", answer.name, &bytes, nullptr, 0) != 0) answer.name[0] = '\0';
    answer.name[kNameBytes - 1] = '\0';
#endif
    return answer;
}

const Answer& Asked() {
    static const Answer answer = Ask();
    return answer;
}

}  // namespace

bool Usable() { return Asked().usable; }

const char* WhyNotUsable() { return Asked().why_not; }

const char* ProcessorName() { return Asked().name[0] != '\0' ? Asked().name : nullptr; }

}  // namespace cyxwiz::text_runtime
