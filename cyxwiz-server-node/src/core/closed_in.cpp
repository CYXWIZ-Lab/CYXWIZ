#include "core/closed_in.h"

#include "core/path_text.h"
#include "core/utf8_text.h"

#include <spdlog/fmt/fmt.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdlib>
#include <cwchar>
#include <fstream>
#include <memory>
#include <random>
#include <set>
#include <stdexcept>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <aclapi.h>
#include <objbase.h>
#include <psapi.h>
#include <sddl.h>
#include <userenv.h>
#pragma comment(lib, "advapi32.lib")
#pragma comment(lib, "mincore.lib")  // DeriveCapabilitySidsFromName
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "user32.lib")
#pragma comment(lib, "userenv.lib")
#endif

namespace cyxwiz::servernode::core {

namespace fs = std::filesystem;

#ifdef _WIN32

namespace {

constexpr const char* kNameBegins = "cyxwiz.job.";
constexpr const wchar_t* kTheirRegistry =
    L"Software\\Classes\\Local Settings\\Software\\Microsoft\\Windows\\CurrentVersion\\AppContainer\\Storage\\";

std::string Words(DWORD error) {
    return fmt::format("{} ({:#x})", Utf8(std::system_category().message(static_cast<int>(error))), error);
}

struct Free {
    void operator()(void* memory) const { LocalFree(memory); }
};
using OwnedSid = std::unique_ptr<void, Free>;

OwnedSid SidOf(const std::string& text) {
    PSID sid = nullptr;
    ConvertStringSidToSidA(text.c_str(), &sid);
    return OwnedSid(sid);
}

std::string TextOf(PSID sid) {
    char* text = nullptr;
    if (!ConvertSidToStringSidA(sid, &text)) throw std::runtime_error(Words(GetLastError()));
    const std::unique_ptr<char, Free> owned(text);
    return text;
}

// What the folders of the programs are opened to. Only this node gives it to a program, and a
// container without it does not get in.
const std::string& JobCapability() {
    static const std::string sid = [] {
        PSID *groups = nullptr, *capabilities = nullptr;
        DWORD group_count = 0, count = 0;
        if (!DeriveCapabilitySidsFromName(L"cyxwizJobProgram", &groups, &group_count, &capabilities, &count)) {
            throw std::runtime_error(Words(GetLastError()));
        }
        const std::string text = TextOf(capabilities[0]);
        for (DWORD i = 0; i < group_count; ++i) LocalFree(groups[i]);
        for (DWORD i = 0; i < count; ++i) LocalFree(capabilities[i]);
        LocalFree(groups);
        LocalFree(capabilities);
        return text;
    }();
    return sid;
}

// The rights on a file or folder, or on a desktop: `acl` belongs to `memory`
struct Rights {
    explicit Rights(const fs::path& path) {
        PSECURITY_DESCRIPTOR descriptor = nullptr;
        error = GetNamedSecurityInfoW(path.c_str(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, &acl,
                                      nullptr, &descriptor);
        memory.reset(descriptor);
    }
    explicit Rights(HANDLE desktop) {
        PSECURITY_DESCRIPTOR descriptor = nullptr;
        error = GetSecurityInfo(desktop, SE_WINDOW_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr, &acl, nullptr,
                                &descriptor);
        memory.reset(descriptor);
    }
    // Whether one of them gives all of `wanted` to one of these
    bool Allow(DWORD wanted, std::initializer_list<PSID> to) const {
        for (DWORD i = 0; !error && acl && i < acl->AceCount; ++i) {
            void* entry = nullptr;
            if (!GetAce(acl, i, &entry)) return false;
            const auto& allowed = *static_cast<ACCESS_ALLOWED_ACE*>(entry);
            if (allowed.Header.AceType != ACCESS_ALLOWED_ACE_TYPE || (allowed.Header.AceFlags & INHERIT_ONLY_ACE) != 0 ||
                (allowed.Mask & wanted) != wanted) {
                continue;
            }
            for (const PSID sid : to) {
                if (EqualSid(sid, const_cast<DWORD*>(&allowed.SidStart))) return true;
            }
        }
        return false;
    }
    DWORD error = 0;
    PACL acl = nullptr;
    std::unique_ptr<void, Free> memory;
};

constexpr DWORD kReads = FILE_GENERIC_READ | FILE_GENERIC_EXECUTE;
// All in the folder, and the folder itself stays where it is
constexpr DWORD kWrites = kReads | FILE_GENERIC_WRITE | FILE_DELETE_CHILD;

// A container of its own, and not "all containers"
bool IsContainer(PSID sid) {
    constexpr SID_IDENTIFIER_AUTHORITY kApps = SECURITY_APP_PACKAGE_AUTHORITY;
    return std::equal(std::begin(kApps.Value), std::end(kApps.Value), GetSidIdentifierAuthority(sid)->Value) &&
           *GetSidSubAuthorityCount(sid) == SECURITY_APP_PACKAGE_RID_COUNT &&
           *GetSidSubAuthority(sid, 0) == SECURITY_APP_PACKAGE_BASE_RID;
}

// What is on `acl` and one right more, which belongs to `owned`. Returns Windows's error.
DWORD OneMore(PACL acl, PSID to, DWORD rights, DWORD inheritance, std::unique_ptr<void, Free>& owned) {
    EXPLICIT_ACCESSW entry{};
    entry.grfAccessPermissions = rights;
    entry.grfAccessMode = GRANT_ACCESS;
    entry.grfInheritance = inheritance;
    entry.Trustee.TrusteeForm = TRUSTEE_IS_SID;
    entry.Trustee.ptstrName = static_cast<wchar_t*>(to);
    PACL with = nullptr;
    const DWORD error = SetEntriesInAclW(1, &entry, acl, &with);
    owned.reset(with);
    return error;
}

// Gives a right on a file or folder, and on what is in it by `inheritance`. Returns Windows's error.
DWORD Give(const fs::path& path, PSID to, DWORD rights, DWORD inheritance) {
    const Rights before(path);
    if (before.error) return before.error;
    // Nothing on it means that all may use it, or nobody: one right more would change that for its owner
    if (!before.acl || before.acl->AceCount == 0) return ERROR_INVALID_ACL;
    // Of containers only this one: those of earlier jobs are gone, and there is no room for thousands
    for (DWORD i = IsContainer(to) ? before.acl->AceCount : 0; i-- > 0;) {
        void* entry = nullptr;
        if (GetAce(before.acl, i, &entry) && static_cast<ACE_HEADER*>(entry)->AceType == ACCESS_ALLOWED_ACE_TYPE &&
            IsContainer(&static_cast<ACCESS_ALLOWED_ACE*>(entry)->SidStart)) {
            DeleteAce(before.acl, i);
        }
    }
    std::unique_ptr<void, Free> with;
    if (const DWORD error = OneMore(before.acl, to, rights, inheritance, with)) return error;
    return SetNamedSecurityInfoW(const_cast<wchar_t*>(path.c_str()), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION, nullptr,
                                 nullptr, static_cast<PACL>(with.get()), nullptr);
}

// Each program with user32 in it, as the compute libraries have, asks for the desktop it starts
// on, and ends when it may not. Windows opens that of a person's screen to every container, and
// not the one without a screen that a node has when it was started over SSH or by a task.
void OpenDesktopTo(PSID jobs, PSID every_container) {
    const auto open = [&](HANDLE desktop, DWORD asks) {
        const Rights before(desktop);
        if (!before.error && !before.acl) return;  // all may use it
        if (before.Allow(asks, {jobs, every_container})) return;
        std::unique_ptr<void, Free> with;
        DWORD error = before.error;
        if (!error) error = OneMore(before.acl, jobs, asks, NO_INHERITANCE, with);
        if (!error) {
            error = SetSecurityInfo(desktop, SE_WINDOW_OBJECT, DACL_SECURITY_INFORMATION, nullptr, nullptr,
                                    static_cast<PACL>(with.get()), nullptr);
        }
        if (error) spdlog::warn("The programs of jobs may not start on the desktop of this node: {}", Words(error));
    };
    open(GetProcessWindowStation(), WINSTA_READATTRIBUTES);
    open(GetThreadDesktop(GetCurrentThreadId()), DESKTOP_READOBJECTS);
}

std::vector<fs::path> LoadedLibraries() {
    std::vector<HMODULE> modules(1024);
    DWORD bytes = 0;
    if (!EnumProcessModules(GetCurrentProcess(), modules.data(), static_cast<DWORD>(modules.size() * sizeof(HMODULE)), &bytes)) {
        return {};
    }
    modules.resize(std::min<std::size_t>(modules.size(), bytes / sizeof(HMODULE)));
    std::vector<fs::path> files;
    for (const HMODULE module : modules) {
        wchar_t file[4096];
        const DWORD length = GetModuleFileNameW(module, file, static_cast<DWORD>(std::size(file)));
        if (length > 0 && length < std::size(file)) files.emplace_back(file);
    }
    return files;
}

}  // namespace

JobContainer::JobContainer(const fs::path& data_root) {
    std::random_device random;
    name_ = fmt::format("{}{:08x}{:08x}", kNameBegins, random(), random());
    noted_ = data_root / "containers" / name_;
    std::error_code ec;
    fs::create_directories(noted_.parent_path(), ec);
    if (!std::ofstream(noted_)) throw std::runtime_error(PathText(noted_) + " cannot be written");

    const auto name = fs::path(name_).wstring();
    PSID sid = nullptr;
    const HRESULT made = CreateAppContainerProfile(name.c_str(), L"CyxWiz job", L"The program that trains a job for others",
                                                   nullptr, 0, &sid);
    if (FAILED(made)) {
        fs::remove(noted_, ec);
        throw std::runtime_error("Windows made no container for it: " + Words(static_cast<DWORD>(made)));
    }
    const std::unique_ptr<void, decltype(&FreeSid)> owned(sid, &FreeSid);
    sid_ = TextOf(sid);

    // Windows gives it a folder and a part of the registry too, where nobody would see what a job writes
    RegDeleteTreeW(HKEY_CURRENT_USER, (kTheirRegistry + name).c_str());
    wchar_t* theirs = nullptr;
    if (SUCCEEDED(GetAppContainerFolderPath(fs::path(sid_).c_str(), &theirs))) {
        const auto folder = fs::path(theirs).parent_path();
        CoTaskMemFree(theirs);
        if (folder.filename() == name) fs::remove_all(folder, ec);
    }
}

JobContainer::~JobContainer() {
    std::error_code ec;
    if (SUCCEEDED(DeleteAppContainerProfile(fs::path(name_).c_str()))) fs::remove(noted_, ec);
}

void JobContainer::Open(const fs::path& folder) const {
    fs::create_directories(folder);
    const auto sid = SidOf(sid_);
    const DWORD error = Give(folder, sid.get(), kWrites, SUB_CONTAINERS_AND_OBJECTS_INHERIT);
    if (error || !Rights(folder).Allow(kWrites, {sid.get()})) {
        throw std::runtime_error(PathText(folder) + " cannot be opened to it, which takes a disk of this computer with rights "
                                 "on its files (NTFS)" + (error ? ": " + Words(error) : std::string()));
    }
}

std::vector<std::pair<std::string, std::string>> JobContainer::KeepsItsFilesIn(const fs::path& folder) const {
    // In there Windows gives it a TEMP of its own, and does not make the folder
    fs::create_directories(folder / "Packages" / name_ / "AC" / "Temp");
    std::vector<std::pair<std::string, std::string>> variables;
    for (const char* name : {"LOCALAPPDATA", "APPDATA", "USERPROFILE", "HOME"}) {
        variables.emplace_back(name, PathText(fs::absolute(folder)));
    }
    return variables;
}

cyxwiz::core::ClosedIn JobContainer::With(std::uint64_t memory) const { return {sid_, JobCapability(), memory}; }

std::vector<fs::path> OpenProgramToJobs(const fs::path& program) {
    const auto jobs = SidOf(JobCapability());
    const auto every_container = SidOf("S-1-15-2-1");  // as Windows opens its own folder, and Program Files
    const auto opened = [&](const fs::path& path) { return Rights(path).Allow(kReads, {jobs.get(), every_container.get()}); };
    std::vector<fs::path> done;
    const auto open = [&](const fs::path& path, DWORD inheritance = NO_INHERITANCE) -> DWORD {
        if (opened(path)) return ERROR_SUCCESS;
        const DWORD error = Give(path, jobs.get(), kReads, inheritance);
        if (error) spdlog::warn("The programs of jobs may not read {}: {}", PathText(path), Words(error));
        else done.push_back(path);
        return error;
    };

    OpenDesktopTo(jobs.get(), every_container.get());
    // Put there by an administrator, a file is not the node's to open, and no job could begin. Renters
    // read this too: which file it is stands in the log
    if (open(program) == ERROR_ACCESS_DENIED) {
        throw std::runtime_error("jobs may not read the node's own files, which have to belong to the account that it runs under");
    }
    std::set<fs::path> folders{program.parent_path()};
    for (const auto& library : LoadedLibraries()) {
        if (!opened(library)) folders.insert(library.parent_path());
    }
    for (const auto& folder : folders) {  // libraries load others when they need them
        std::error_code ec;
        for (fs::directory_iterator file(folder, ec), end; !ec && file != end; file.increment(ec)) {
            if (_wcsicmp(file->path().extension().c_str(), L".dll") == 0) open(file->path());
        }
    }
    // The runtime of an installed Engine
    const wchar_t* runtime = _wgetenv(L"CYXWIZ_ACTIVE_RUNTIME_ROOT");
    if (runtime && *runtime) open(runtime, SUB_CONTAINERS_AND_OBJECTS_INHERIT);
    if (!done.empty()) spdlog::info("The programs of jobs may read {} files of this node now", done.size());
    return done;
}

void DeleteLeftContainers(const fs::path& data_root) {
    std::error_code ec;
    std::vector<fs::path> left;
    for (fs::directory_iterator noted(data_root / "containers", ec), end; !ec && noted != end; noted.increment(ec)) {
        if (PathText(noted->path().filename()).starts_with(kNameBegins)) left.push_back(noted->path());
    }
    for (const auto& noted : left) {
        if (SUCCEEDED(DeleteAppContainerProfile(noted.filename().c_str()))) fs::remove(noted, ec);
    }
}

#else

JobContainer::JobContainer(const fs::path&) { throw std::runtime_error("jobs can be closed in on Windows only"); }
JobContainer::~JobContainer() = default;
void JobContainer::Open(const fs::path&) const {}
std::vector<std::pair<std::string, std::string>> JobContainer::KeepsItsFilesIn(const fs::path&) const { return {}; }
cyxwiz::core::ClosedIn JobContainer::With(std::uint64_t) const { return {}; }
std::vector<fs::path> OpenProgramToJobs(const fs::path&) { return {}; }
void DeleteLeftContainers(const fs::path&) {}

#endif

}  // namespace cyxwiz::servernode::core
