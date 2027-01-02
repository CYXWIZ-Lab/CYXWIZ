#include "core/card_use.h"
#include "core/own_programs.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <string_view>
#include <unordered_map>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <tlhelp32.h>
#pragma comment(lib, "pdh.lib")
#pragma comment(lib, "version.lib")
#endif

namespace cyxwiz::servernode::core {

namespace {

// Not the engines that a training does not wait for. NVIDIA's driver leaves the type of its
// computing engines empty, so what is not listed here counts.
bool ForGraphicsOrComputing(std::string_view type) {
    constexpr std::string_view kOther[] = {"video", "nvenc", "nvdec", "copy", "security", "legacyoverlay"};
    return std::none_of(std::begin(kOther), std::end(kOther), [&](std::string_view other) {
        return type.size() >= other.size() && std::equal(other.begin(), other.end(), type.begin(), [](char a, char b) {
                   return a == std::tolower(static_cast<unsigned char>(b));
               });
    });
}

}  // namespace

CardUse UseOf(const std::vector<EngineUse>& lines, const std::string& card, const std::vector<std::uint32_t>& node) {
    struct Engine {
        double all = 0.0, node = 0.0, others = 0.0;
        bool counts = false;
    };
    std::unordered_map<std::string_view, Engine> engines;
    std::unordered_map<std::uint32_t, double> programs;
    for (const auto& line : lines) {
        // Windows gives 18053983454039 % now and then, for a program that has just started. Somewhat
        // more than all is a long computation that is counted at its end.
        if (!(line.percent > 0.0 && line.percent <= 1000.0)) continue;
        const double percent = std::min(line.percent, 100.0);
        const std::string_view name = line.name;
        const auto luid = name.find("luid_"), type = name.find("engtype_");
        if (!name.starts_with("pid_") || luid == name.npos || type == name.npos || !name.substr(luid).starts_with(card)) continue;
        std::uint32_t process = 0;
        std::from_chars(name.data() + 4, name.data() + luid, process);
        auto& engine = engines[name.substr(luid)];
        engine.counts = ForGraphicsOrComputing(name.substr(type + 8));
        engine.all += percent;
        const bool ours = std::find(node.begin(), node.end(), process) != node.end();
        (ours ? engine.node : engine.others) += percent;
        if (engine.counts && !ours) programs[process] += percent;
    }
    CardUse use;
    const auto more = [](float& most, double percent) { most = std::max(most, static_cast<float>(std::min(percent / 100.0, 1.0))); };
    for (const auto& [name, engine] : engines) {
        more(use.all, engine.all);
        if (!engine.counts) continue;
        more(use.node, engine.node);
        more(use.others, engine.others);
    }
    const auto busiest = std::max_element(programs.begin(), programs.end(),
                                          [](const auto& a, const auto& b) { return a.second < b.second; });
    if (busiest != programs.end()) use.busiest = busiest->first;
    return use;
}

#ifdef _WIN32

struct CardCounters::State {
    PDH_HQUERY query = nullptr;
    PDH_HCOUNTER counter = nullptr;
    int reads = 0;
    bool opened = false;
    std::vector<EngineUse> lines;
};

CardCounters::CardCounters() : state_(std::make_unique<State>()) {}

CardCounters::~CardCounters() {
    if (state_->query) PdhCloseQuery(state_->query);
}

bool CardCounters::Known() { return true; }
bool CardCounters::Work() const { return !state_->opened || state_->counter; }

void CardCounters::Read() {
    auto& [query, counter, reads, opened, lines] = *state_;
    lines.clear();
    if (!std::exchange(opened, true) && PdhOpenQueryA(nullptr, 0, &query) == ERROR_SUCCESS &&
        PdhAddEnglishCounterA(query, "\\GPU Engine(*)\\Utilization Percentage", 0, &counter) != ERROR_SUCCESS) {
        counter = nullptr;
    }
    if (!counter || PdhCollectQueryData(query) != ERROR_SUCCESS) {
        reads = 0;
        return;
    }
    if (reads++ == 0) return;  // from here on it counts
    DWORD bytes = 0, count = 0;
    if (PdhGetFormattedCounterArrayA(counter, PDH_FMT_DOUBLE, &bytes, &count, nullptr) != static_cast<PDH_STATUS>(PDH_MORE_DATA)) {
        reads = 1;
        return;
    }
    std::vector<char> buffer(bytes);
    auto* const items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_A*>(buffer.data());
    if (PdhGetFormattedCounterArrayA(counter, PDH_FMT_DOUBLE, &bytes, &count, items) != ERROR_SUCCESS) {
        reads = 1;
        return;
    }
    for (DWORD i = 0; i < count; ++i) {
        // The most are at rest
        if (items[i].FmtValue.CStatus > PDH_CSTATUS_NEW_DATA || items[i].FmtValue.doubleValue <= 0.0) continue;
        lines.push_back({items[i].szName, items[i].FmtValue.doubleValue});
    }
}

std::optional<CardUse> CardCounters::Of(const std::string& card) const {
    if (state_->reads < 2 || card.empty()) return std::nullopt;
    auto node = OwnPrograms();
    node.push_back(GetCurrentProcessId());
    return UseOf(state_->lines, card, node);
}

namespace {

std::string Utf8Of(const wchar_t* text, int length) {
    std::string narrow(static_cast<std::size_t>(WideCharToMultiByte(CP_UTF8, 0, text, length, nullptr, 0, nullptr, nullptr)), '\0');
    WideCharToMultiByte(CP_UTF8, 0, text, length, narrow.data(), static_cast<int>(narrow.size()), nullptr, nullptr);
    return narrow;
}

// What the file says of itself, in its first language
std::string DescriptionOf(const wchar_t* file) {
    DWORD none = 0;
    const DWORD bytes = GetFileVersionInfoSizeW(file, &none);
    std::vector<char> info(bytes);
    struct Language {
        WORD language, page;
    }* languages = nullptr;
    UINT size = 0;
    if (bytes == 0 || !GetFileVersionInfoW(file, 0, bytes, info.data()) ||
        !VerQueryValueW(info.data(), L"\\VarFileInfo\\Translation", reinterpret_cast<void**>(&languages), &size) ||
        size < sizeof(Language)) {
        return {};
    }
    wchar_t path[64];
    swprintf_s(path, L"\\StringFileInfo\\%04x%04x\\FileDescription", languages->language, languages->page);
    wchar_t* text = nullptr;
    if (!VerQueryValueW(info.data(), path, reinterpret_cast<void**>(&text), &size) || size < 2) return {};
    return Utf8Of(text, static_cast<int>(wcsnlen(text, size)));
}

// "blender" of "D:\Blender\blender.exe"
std::string NameOfFile(const wchar_t* file) {
    const auto name = Utf8Of(file, static_cast<int>(wcslen(file)));
    const auto from = name.find_last_of("\\/") + 1;
    return name.substr(from, name.rfind('.') - from);
}

// Its file in the system's list, also for a program that nobody may open: one with the
// rights of an administrator, or a game that guards itself
std::string ListedName(std::uint32_t process) {
    const HANDLE list = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (list == INVALID_HANDLE_VALUE) return {};
    std::string name;
    PROCESSENTRY32W entry{};
    entry.dwSize = sizeof(entry);
    for (BOOL more = Process32FirstW(list, &entry); more; more = Process32NextW(list, &entry)) {
        if (entry.th32ProcessID != process) continue;
        name = NameOfFile(entry.szExeFile);
        break;
    }
    CloseHandle(list);
    return name;
}

}  // namespace

std::string ProgramName(std::uint32_t process) {
    if (process == 0) return {};
    const HANDLE program = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, process);
    if (!program) return ListedName(process);
    wchar_t file[1024];
    DWORD length = static_cast<DWORD>(std::size(file));
    const bool known = QueryFullProcessImageNameW(program, 0, file, &length);
    CloseHandle(program);
    if (!known) return ListedName(process);
    auto name = DescriptionOf(file);
    const auto first = name.find_first_not_of(" \t");
    name = first == name.npos ? "" : name.substr(first, name.find_last_not_of(" \t") - first + 1);
    // One that says a whole sentence is called by its file
    return !name.empty() && name.size() <= 40 ? name : NameOfFile(file);
}

#else

struct CardCounters::State {};
CardCounters::CardCounters() = default;
CardCounters::~CardCounters() = default;
bool CardCounters::Known() { return false; }
bool CardCounters::Work() const { return false; }
void CardCounters::Read() {}
std::optional<CardUse> CardCounters::Of(const std::string&) const { return std::nullopt; }
std::string ProgramName(std::uint32_t) { return {}; }

#endif

}  // namespace cyxwiz::servernode::core
