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
#elif defined(__linux__)
#include <link.h>
#include <unistd.h>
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

void JobContainer::Open(const fs::path& folder) {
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

cyxwiz::core::ClosedIn JobContainer::With(std::uint64_t memory, std::vector<fs::path>, bool) const { return {sid_, JobCapability(), memory}; }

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

#ifdef __linux__

namespace {

// Whether a library: name.so, or name.so.3
bool IsLibrary(const fs::path& file) {
    const auto name = file.filename().string();
    const auto at = name.rfind(".so");
    return at != std::string::npos && name.find_first_not_of(".0123456789", at + 3) == std::string::npos;
}

// The libraries that the system has for every program, and what it says of the computer. Not its programs,
// and of /opt and /usr/local only what drives cards: a node can be installed there, with its settings.
constexpr const char* kSystem[] = {"/usr/lib", "/usr/lib64", "/usr/libx32", "/usr/lib32", "/usr/share", "/usr/local/lib", "/usr/local/lib64",
                                   "/usr/local/cuda", "/lib", "/lib64", "/opt/intel", "/opt/rocm", "/opt/amdgpu", "/opt/cuda", "/nix/store",
                                   "/etc/ld.so.cache", "/etc/alternatives", "/etc/OpenCL", "/etc/localtime", "/sys", "/proc/cpuinfo",
                                   "/proc/meminfo", "/proc/stat", "/proc/version", "/proc/devices", "/proc/modules", "/proc/driver",
                                   "/dev/dri/by-path"};

}  // namespace

JobContainer::JobContainer(const fs::path&) {}

void JobContainer::Open(const fs::path& folder) {
    fs::create_directories(folder);
    writes_.push_back(fs::absolute(folder));
}

std::vector<std::pair<std::string, std::string>> JobContainer::KeepsItsFilesIn(const fs::path& folder) const {
    const auto there = fs::absolute(folder);
    fs::create_directories(there / "tmp");
    fs::create_directories(there / "cache");
    return {{"HOME", PathText(there)}, {"TMPDIR", PathText(there / "tmp")}, {"XDG_CACHE_HOME", PathText(there / "cache")}};
}

cyxwiz::core::ClosedIn JobContainer::With(std::uint64_t memory, std::vector<fs::path> program, bool cards) const {
    cyxwiz::core::ClosedIn closed_in;
    closed_in.memory = memory;
    closed_in.writes = writes_;
    closed_in.reads = std::move(program);
    closed_in.reads.insert(closed_in.reads.end(), std::begin(kSystem), std::end(kSystem));
    closed_in.devices = {"/dev/null", "/dev/random", "/dev/urandom"};  // not /dev/zero: its memory counts for nobody
    if (!cards) return closed_in;
    // How they compute, not what they show (/dev/dri/card0)
    closed_in.devices.emplace_back("/dev/kfd");
    const auto each = [&](const char* folder, std::string_view begins) {
        std::error_code ec;
        for (fs::directory_iterator device(folder, ec), end; !ec && device != end; device.increment(ec)) {
            if (device->path().filename().string().starts_with(begins)) closed_in.devices.push_back(device->path());
        }
    };
    each("/dev/dri", "renderD");
    each("/dev", "nvidia");
    return closed_in;
}

std::vector<fs::path> OpenProgramToJobs(const fs::path& program) {
    if (access(program.c_str(), R_OK | X_OK) != 0 && fs::exists(program)) {
        throw std::runtime_error("the account of this node may not start the node's own program of jobs");
    }
    std::vector<fs::path> opened{fs::absolute(program)};
    std::set<fs::path> folders{opened[0].parent_path()};
    dl_iterate_phdr([](dl_phdr_info* library, std::size_t, void* data) {
        if (library->dlpi_name && library->dlpi_name[0] == '/') {
            std::error_code ec;
            static_cast<std::set<fs::path>*>(data)->insert(fs::weakly_canonical(library->dlpi_name, ec).parent_path());
        }
        return 0;
    }, &folders);
    for (const auto& folder : folders) {  // libraries load others when they need them
        const auto open = [&](const char* there) { return folder.string().starts_with(std::string(there) + "/"); };
        if (std::any_of(std::begin(kSystem), std::end(kSystem), open)) continue;  // too many files to name each
        std::error_code ec;
        for (fs::directory_iterator file(folder, ec), end; !ec && file != end; file.increment(ec)) {
            if (IsLibrary(file->path())) opened.push_back(file->path());
        }
    }
    const char* runtime = std::getenv("CYXWIZ_ACTIVE_RUNTIME_ROOT");  // of an installed Engine
    if (runtime && *runtime) opened.emplace_back(runtime);
    return opened;
}

#else

JobContainer::JobContainer(const fs::path&) { throw std::runtime_error("jobs cannot be closed in on macOS yet"); }
void JobContainer::Open(const fs::path&) {}
std::vector<std::pair<std::string, std::string>> JobContainer::KeepsItsFilesIn(const fs::path&) const { return {}; }
cyxwiz::core::ClosedIn JobContainer::With(std::uint64_t, std::vector<fs::path>, bool) const { return {}; }
std::vector<fs::path> OpenProgramToJobs(const fs::path&) { return {}; }

#endif

JobContainer::~JobContainer() = default;
void DeleteLeftContainers(const fs::path&) {}

#endif

}  // namespace cyxwiz::servernode::core
