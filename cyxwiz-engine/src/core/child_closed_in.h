#pragma once

// What closes a program in on Linux (ClosedIn in child_process.h). For child_process.cpp only.
// Landlock keeps it to the files that it was given, and a filter of system calls from the network,
// from starting programs, from other programs of its user, and from what Landlock lets through.
// No rights of an administrator are needed, and the program cannot take it off again.

#include "child_process.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <linux/audit.h>
#include <linux/capability.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace cyxwiz::core {

// Of linux/landlock.h, which older systems ship without the newer rights
namespace landlock {

inline constexpr long kCreate = 444, kAddRule = 445, kRestrict = 446;  // the same on every processor
inline constexpr std::uint32_t kAskVersion = 1;
inline constexpr int kPathBeneath = 1;
inline constexpr std::uint64_t kExecute = 1 << 0, kWriteFile = 1 << 1, kReadFile = 1 << 2, kReadFolder = 1 << 3;
inline constexpr std::uint64_t kRemoveFolder = 1 << 4, kRemoveFile = 1 << 5, kMakeFolder = 1 << 7, kMakeFile = 1 << 8;
inline constexpr std::uint64_t kMove = 1 << 13, kCut = 1 << 14;
inline constexpr std::uint64_t kAll = (kCut << 1) - 1;  // with the links, pipes and devices that nobody may make
inline constexpr std::uint64_t kOfFiles = kExecute | kWriteFile | kReadFile | kCut;
inline constexpr std::uint64_t kReads = kExecute | kReadFile | kReadFolder;
inline constexpr std::uint64_t kWrites = kWriteFile | kReadFile | kReadFolder | kRemoveFolder | kRemoveFile | kMakeFolder | kMakeFile | kMove | kCut;

#pragma pack(push, 1)
struct Beneath {
    std::uint64_t allowed;
    std::int32_t folder;
};
#pragma pack(pop)

// 3 (Linux 6.2) is the first that knows of cutting a file short. 0 or less: there is none.
inline long Version() { return syscall(kCreate, nullptr, 0, kAskVersion); }

// Only calls that are safe between fork and exec
inline bool Allow(int rules, const char* path, std::uint64_t what) {
    Beneath rule{what, open(path, O_PATH | O_CLOEXEC)};
    if (rule.folder < 0) return false;
    struct stat info{};
    if (fstat(rule.folder, &info) == 0 && !S_ISDIR(info.st_mode)) rule.allowed &= kOfFiles;
    const bool added = syscall(kAddRule, rules, kPathBeneath, &rule, 0) == 0;
    const int error = errno;
    close(rule.folder);
    errno = error;
    return added;
}

}  // namespace landlock

// The filter: each call that is not named is allowed
class CallFilter {
public:
    CallFilter() {
#if defined(__x86_64__)
        constexpr std::uint32_t kProcessor = AUDIT_ARCH_X86_64;
#elif defined(__aarch64__)
        constexpr std::uint32_t kProcessor = AUDIT_ARCH_AARCH64;
#else
        constexpr std::uint32_t kProcessor = 0;  // none: no program is closed in here
#endif
        Load(offsetof(seccomp_data, arch));
        Add(BPF_JMP | BPF_JEQ | BPF_K, kProcessor, 1, 0);
        Add(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS);
        Load(offsetof(seccomp_data, nr));
#ifdef __x86_64__
        Add(BPF_JMP | BPF_JGE | BPF_K, 0x40000000, 0, 1);  // the same calls under other numbers (x32)
        Add(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS);
#endif
        // Programs: none of its own, threads only. The library asks clone3 first, whose flags nobody can
        // see here, and takes clone where that is not there.
        Refuse({435 /*clone3*/}, ENOSYS);
        OnlyWith(SYS_clone, 0, CLONE_THREAD);
#ifdef SYS_fork
        Refuse({SYS_fork, SYS_vfork});
#endif
        Refuse({SYS_setsid, SYS_setpgid, SYS_unshare, SYS_setns, SYS_ptrace, SYS_personality});
        RefuseWhen(SYS_prctl, 0, {PR_SET_PDEATHSIG});  // it ends with its parent

        // The network, and sockets of this computer: its pair to the parent is there already. One of a pair that
        // sends single messages could send them to any other socket.
        Refuse({SYS_socket}, EACCES);
        OnlyWhen(SYS_socketpair, 1, 0xF, SOCK_STREAM);

        // Other programs of its user: no signal to them, no limits, no look into them
        for (const long call : {SYS_kill, SYS_tgkill, SYS_rt_sigqueueinfo, SYS_rt_tgsigqueueinfo}) OnlyItself(call, false);
        for (const long call : {SYS_prlimit64, SYS_sched_setscheduler, SYS_sched_setparam, SYS_sched_setattr}) OnlyItself(call, true);
        // A library that binds its threads to processors names each thread, and gives up when one cannot be
        // made. It hears that this went well, and the thread goes where the others go.
        OnlyItself(SYS_sched_setaffinity, true, 0);
        Refuse({SYS_tkill, SYS_setpriority, SYS_ioprio_set, SYS_process_vm_readv, SYS_process_vm_writev, SYS_kcmp, SYS_move_pages,
                SYS_migrate_pages, 424 /*pidfd_send_signal*/, 434 /*pidfd_open*/, 438 /*pidfd_getfd*/, 440 /*process_madvise*/,
                448 /*process_mrelease*/});
        // A file can send its owner a signal, and any program can be named as that
        RefuseWhen(SYS_fcntl, 1, {F_SETOWN, 15 /*F_SETOWN_EX*/, 10 /*F_SETSIG*/});
        RefuseWhen(SYS_ioctl, 1, {0x8901 /*FIOSETOWN*/, 0x8902 /*SIOCSPGRP*/, 0x5412 /*TIOCSTI*/, 0x541C /*TIOCLINUX*/});

        // Files: what Landlock lets through for every file of its user. Where a library sets the mode of
        // a file that it has just made, it hears that this went well, and the mode stays as it is.
        Refuse({SYS_fchmod}, 0);
        Refuse({SYS_fchmodat, 452 /*fchmodat2*/, SYS_fchown, SYS_fchownat, SYS_utimensat, SYS_setxattr, SYS_lsetxattr, SYS_fsetxattr,
                SYS_removexattr, SYS_lremovexattr, SYS_fremovexattr, 463 /*setxattrat*/, 466 /*removexattrat*/, 469 /*file_setattr*/,
                SYS_inotify_init1, SYS_fanotify_init});
        Refuse({SYS_getxattr, SYS_lgetxattr, SYS_fgetxattr, SYS_listxattr, SYS_llistxattr, SYS_flistxattr, 464 /*getxattrat*/,
                465 /*listxattrat*/}, EOPNOTSUPP);
#ifdef SYS_chmod
        Refuse({SYS_chmod, SYS_chown, SYS_lchown, SYS_utime, SYS_utimes, SYS_futimesat, SYS_inotify_init});
#endif

        // Memory that would not count as its own, and rooms that programs share
        Refuse({SYS_memfd_create, 447 /*memfd_secret*/}, ENOSYS);
        RefuseWhenAll(SYS_mmap, 3, {MAP_SHARED | MAP_ANONYMOUS, MAP_GROWSDOWN});
        Refuse({SYS_shmget, SYS_shmat, SYS_shmctl, SYS_msgget, SYS_msgctl, SYS_msgsnd, SYS_msgrcv, SYS_semget, SYS_semctl, SYS_semop,
                SYS_semtimedop, SYS_mq_open, SYS_mq_unlink});

        // Parts of the system that a training has no use for, and that had holes before
        Refuse({SYS_bpf, SYS_perf_event_open, SYS_userfaultfd, SYS_add_key, SYS_request_key, SYS_keyctl, SYS_mount, SYS_umount2,
                425 /*io_uring_setup*/, 426, 427, SYS_syslog});
#ifdef SYS_modify_ldt
        Refuse({SYS_modify_ldt});
#endif
        Add(BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
    }

    // In the child: only calls that are safe there
    bool TakeOn() {
        const auto me = static_cast<std::uint32_t>(getpid());
        for (const std::size_t at : me_) lines_[at].k = me;
        const sock_fprog filter{static_cast<unsigned short>(lines_.size()), lines_.data()};
        return prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &filter) == 0;
    }

private:
    void Add(int code, std::uint32_t value, std::uint8_t yes = 0, std::uint8_t no = 0) {
        lines_.push_back({static_cast<std::uint16_t>(code), yes, no, value});
    }
    void Load(std::size_t at) { Add(BPF_LD | BPF_W | BPF_ABS, static_cast<std::uint32_t>(at)); }
    void Argument(int which) { Load(offsetof(seccomp_data, args) + 8 * which); }  // its lower half: no call here uses the other
    void Return(int error) { Add(BPF_RET | BPF_K, error < 0 ? SECCOMP_RET_ALLOW : SECCOMP_RET_ERRNO | static_cast<std::uint32_t>(error)); }

    // `body` for this call only. It ends in a return, so that the number is still there after it.
    template <class Body>
    void For(long call, Body body) {
        const auto at = lines_.size();
        Add(BPF_JMP | BPF_JEQ | BPF_K, static_cast<std::uint32_t>(call));
        body();
        lines_[at].jf = static_cast<std::uint8_t>(lines_.size() - at - 1);
    }
    void Refuse(std::initializer_list<long> calls, int error = EPERM) {
        for (const long call : calls) For(call, [&] { Return(error); });
    }
    void RefuseWhen(long call, int argument, std::initializer_list<std::uint32_t> values) {
        For(call, [&] {
            Argument(argument);
            for (const auto value : values) {
                Add(BPF_JMP | BPF_JEQ | BPF_K, value, 0, 1);
                Return(EPERM);
            }
            Return(-1);
        });
    }
    // When all bits of one of these are set
    void RefuseWhenAll(long call, int argument, std::initializer_list<std::uint32_t> each) {
        For(call, [&] {
            for (const auto bits : each) {
                Argument(argument);
                Add(BPF_ALU | BPF_AND | BPF_K, bits);
                Add(BPF_JMP | BPF_JEQ | BPF_K, bits, 0, 1);
                Return(EPERM);
            }
            Return(-1);
        });
    }
    void OnlyWhen(long call, int argument, std::uint32_t mask, std::uint32_t value) {
        For(call, [&] {
            Argument(argument);
            Add(BPF_ALU | BPF_AND | BPF_K, mask);
            Add(BPF_JMP | BPF_JEQ | BPF_K, value, 1, 0);
            Return(EPERM);
            Return(-1);
        });
    }
    void OnlyWith(long call, int argument, std::uint32_t bit) {
        For(call, [&] {
            Argument(argument);
            Add(BPF_JMP | BPF_JSET | BPF_K, bit, 1, 0);
            Return(EPERM);
            Return(-1);
        });
    }
    // Its first argument names a program: this one, whose number is known in the child, or 0 where that means itself
    void OnlyItself(long call, bool or_0, int error = EPERM) {
        For(call, [&] {
            Argument(0);
            if (or_0) {
                Add(BPF_JMP | BPF_JEQ | BPF_K, 0, 0, 1);
                Return(-1);
            }
            me_.push_back(lines_.size());
            Add(BPF_JMP | BPF_JEQ | BPF_K, 0, 1, 0);
            Return(error);
            Return(-1);
        });
    }

    std::vector<sock_filter> lines_;
    std::vector<std::size_t> me_;
};

class ClosingIn {
public:
    // Before fork. `error` says why it cannot be done here.
    ClosingIn(const ClosedIn& closed_in, std::string& error) : memory_(closed_in.memory) {
#if !defined(__x86_64__) && !defined(__aarch64__)
        error = "a program cannot be closed in on this processor";
        return;
#endif
        if (const long version = landlock::Version(); version < 3) {
            error = version < 1 ? "this Linux has no Landlock, or it is switched off" : "Landlock of this Linux is too old (Linux 6.2 has what is needed)";
            return;
        }
        const std::uint64_t handled = landlock::kAll;
        rules_ = static_cast<int>(syscall(landlock::kCreate, &handled, sizeof(handled), 0));
        if (rules_ < 0) {
            error = std::string("Landlock: ") + std::strerror(errno);
            return;
        }
        const auto allow = [&](const std::vector<std::filesystem::path>& paths, std::uint64_t what, bool needed) {
            for (const auto& path : paths) {
                if (!error.empty() || landlock::Allow(rules_, path.c_str(), what)) continue;
                // What is not there, or not for us either, is no loss
                if (!needed && (errno == ENOENT || errno == ENOTDIR || errno == EACCES || errno == ELOOP)) continue;
                error = "Landlock: " + path.string() + ": " + std::strerror(errno);
            }
        };
        allow(closed_in.reads, landlock::kReads, false);
        allow(closed_in.devices, landlock::kReadFile | landlock::kWriteFile, false);
        allow(closed_in.writes, landlock::kWrites, true);
    }
    ~ClosingIn() {
        if (rules_ >= 0) close(rules_);
    }
    ClosingIn(const ClosingIn&) = delete;
    ClosingIn& operator=(const ClosingIn&) = delete;

    // In the child, before it becomes the program: only calls that are safe there. False: errno says why.
    bool TakeOn() {
        // What it may know of itself: the child's own, for of the parent it would be the parent's. Not the whole
        // folder, which has the connections of this computer in it.
        for (const char* file : {"/proc/self/maps", "/proc/self/smaps", "/proc/self/status", "/proc/self/stat", "/proc/self/statm",
                                 "/proc/self/cmdline", "/proc/self/auxv", "/proc/self/limits", "/proc/self/cgroup", "/proc/self/mounts",
                                 "/proc/self/mountinfo", "/proc/self/fd"}) {
            landlock::Allow(rules_, file, landlock::kReads);
        }
        // No picture of its memory when it breaks off: 1 is what also keeps a program that collects them from it,
        // where 0 is for files only. Its stack counts for no other limit, and each thread gets one as large as its first.
        if (!Limit(RLIMIT_CORE, 1) || !Limit(RLIMIT_STACK, 8 << 20) || (memory_ != 0 && !Limit(RLIMIT_DATA, memory_))) return false;
        // No right of an administrator, for a node that somebody runs as one: nor does it come back with the program
        for (int right = 0; right < 64; ++right) prctl(PR_CAPBSET_DROP, right, 0, 0, 0);
        __user_cap_header_struct version{_LINUX_CAPABILITY_VERSION_3, 0};
        const __user_cap_data_struct none[_LINUX_CAPABILITY_U32S_3] = {};
        return syscall(SYS_capset, &version, none) == 0 && prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0 &&
               syscall(landlock::kRestrict, rules_, 0) == 0 && filter_.TakeOn();
    }

private:
    // At most this, or less where this process has less itself
    static bool Limit(decltype(RLIMIT_CORE) what, rlim_t most) {
        rlimit limit{};
        if (getrlimit(what, &limit) != 0) return false;
        limit.rlim_cur = limit.rlim_max = std::min(limit.rlim_max, most);
        return setrlimit(what, &limit) == 0;
    }

    std::uint64_t memory_;
    int rules_ = -1;
    CallFilter filter_;
};

}  // namespace cyxwiz::core
