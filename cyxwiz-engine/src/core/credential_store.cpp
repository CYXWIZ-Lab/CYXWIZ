#include "credential_store.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
// After windows.h, which it needs
#include <wincred.h>
#elif defined(__APPLE__)
#include <CoreFoundation/CoreFoundation.h>
#include <Security/Security.h>
#endif

#include <algorithm>
#include <functional>
#include <map>
#include <mutex>
#include <utility>

namespace cyxwiz::core {

namespace {

// The checks every store makes alike. Names are the Engine's own words, kept
// to plain ASCII so each system stores them as they are.
std::string NameProblem(std::string_view name) {
    const bool plain = std::all_of(name.begin(), name.end(), [](char c) { return c >= ' ' && c <= '~'; });
    return name.empty() || !plain ? "A token needs a name in plain letters to be kept under" : "";
}

std::string SaveProblem(std::string_view name, std::string_view secret) {
    if (std::string problem = NameProblem(name); !problem.empty()) return problem;
    if (secret.empty()) return "There is no token to save";
    if (secret.size() > kMaxSecretBytes)
        return "The token is too long: at most " + std::to_string(kMaxSecretBytes) + " characters can be saved";
    return {};
}

CredentialRead Found(std::string_view secret) {
    CredentialRead read;
    if (secret.empty()) return read;  // nothing worth reading: not saved
    read.state = CredentialRead::State::Found;
    read.secret = Secret(secret);
    return read;
}

CredentialRead ReadFailed(std::string error) {
    CredentialRead read;
    read.state = CredentialRead::State::Failed;
    read.error = std::move(error);
    return read;
}

class InMemoryCredentialStore final : public CredentialStore {
public:
    std::string Save(std::string_view name, std::string_view secret) override {
        if (std::string problem = SaveProblem(name, secret); !problem.empty()) return problem;
        std::lock_guard<std::mutex> lock(mutex_);
        secrets_[std::string(name)] = Secret(secret);
        return {};
    }

    CredentialRead Read(std::string_view name) override {
        if (std::string problem = NameProblem(name); !problem.empty()) return ReadFailed(std::move(problem));
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = secrets_.find(name);
        return it == secrets_.end() ? CredentialRead{} : Found(it->second.View());
    }

    std::string Remove(std::string_view name) override {
        if (std::string problem = NameProblem(name); !problem.empty()) return problem;
        std::lock_guard<std::mutex> lock(mutex_);
        if (const auto it = secrets_.find(name); it != secrets_.end()) secrets_.erase(it);
        return {};
    }

    std::string KeptIn() const override { return "the Engine's memory"; }
    bool OutlivesSession() const override { return false; }

private:
    std::mutex mutex_;
    std::map<std::string, Secret, std::less<>> secrets_;
};

#if defined(_WIN32) || defined(__APPLE__)
// "The token could not be saved in Windows Credential Manager (error 1312)"
std::string SystemProblem(const char* action, const std::string& store, long error) {
    return std::string("The token could not be ") + action + " " + store + " (error " + std::to_string(error) + ")";
}
#endif

#ifdef _WIN32

static_assert(kMaxSecretBytes <= CRED_MAX_CREDENTIAL_BLOB_SIZE);

// One generic credential per name, of this Windows user on this computer
// (it does not roam to the user's other computers).
class WindowsCredentialStore final : public CredentialStore {
public:
    std::string Save(std::string_view name, std::string_view secret) override {
        if (std::string problem = SaveProblem(name, secret); !problem.empty()) return problem;
        std::wstring target = Target(name);
        CREDENTIALW credential = {};
        credential.Type = CRED_TYPE_GENERIC;
        credential.TargetName = target.data();
        credential.CredentialBlobSize = static_cast<DWORD>(secret.size());
        // CredWriteW only reads it; its struct has no const
        credential.CredentialBlob = reinterpret_cast<LPBYTE>(const_cast<char*>(secret.data()));
        credential.Persist = CRED_PERSIST_LOCAL_MACHINE;
        if (!::CredWriteW(&credential, 0)) return Problem("saved in", ::GetLastError());
        return {};
    }

    CredentialRead Read(std::string_view name) override {
        if (std::string problem = NameProblem(name); !problem.empty()) return ReadFailed(std::move(problem));
        const std::wstring target = Target(name);
        PCREDENTIALW saved = nullptr;
        if (!::CredReadW(target.c_str(), CRED_TYPE_GENERIC, 0, &saved)) {
            const DWORD error = ::GetLastError();
            return error == ERROR_NOT_FOUND ? CredentialRead{} : ReadFailed(Problem("read from", error));
        }
        CredentialRead read = Found({reinterpret_cast<const char*>(saved->CredentialBlob), saved->CredentialBlobSize});
        WipeMemory(saved->CredentialBlob, saved->CredentialBlobSize);
        ::CredFree(saved);
        return read;
    }

    std::string Remove(std::string_view name) override {
        if (std::string problem = NameProblem(name); !problem.empty()) return problem;
        const std::wstring target = Target(name);
        if (::CredDeleteW(target.c_str(), CRED_TYPE_GENERIC, 0)) return {};
        const DWORD error = ::GetLastError();
        return error == ERROR_NOT_FOUND ? std::string() : Problem("removed from", error);
    }

    std::string KeptIn() const override { return "Windows Credential Manager"; }
    bool OutlivesSession() const override { return true; }

private:
    // Plain ASCII (NameProblem), so each letter is one wide letter
    static std::wstring Target(std::string_view name) { return std::wstring(name.begin(), name.end()); }

    std::string Problem(const char* action, DWORD error) const {
        return SystemProblem(action, KeptIn(), static_cast<long>(error));
    }
};

#elif defined(__APPLE__)

// A Core Foundation object this code owns
template <typename Ref>
class Owned {
public:
    explicit Owned(Ref ref) : ref_(ref) {}
    ~Owned() {
        if (ref_) CFRelease(ref_);
    }
    Owned(const Owned&) = delete;
    Owned& operator=(const Owned&) = delete;
    Ref get() const { return ref_; }

private:
    Ref ref_;
};

CFMutableDictionaryRef NewDictionary() {
    return CFDictionaryCreateMutable(kCFAllocatorDefault, 0, &kCFTypeDictionaryKeyCallBacks,
                                     &kCFTypeDictionaryValueCallBacks);
}

// One generic password per name in the user's default keychain: the name is
// its service, which Keychain Access also shows as the item's name.
class KeychainCredentialStore final : public CredentialStore {
public:
    std::string Save(std::string_view name, std::string_view secret) override {
        if (std::string problem = SaveProblem(name, secret); !problem.empty()) return problem;
        const Owned<CFMutableDictionaryRef> item(Item(name));
        // Borrows the caller's bytes, so no copy of the secret is left behind here
        const Owned<CFDataRef> data(CFDataCreateWithBytesNoCopy(
            kCFAllocatorDefault, reinterpret_cast<const UInt8*>(secret.data()), static_cast<CFIndex>(secret.size()),
            kCFAllocatorNull));
        const Owned<CFMutableDictionaryRef> change(NewDictionary());
        CFDictionarySetValue(change.get(), kSecValueData, data.get());
        OSStatus status = SecItemUpdate(item.get(), change.get());
        if (status == errSecItemNotFound) {
            CFDictionarySetValue(item.get(), kSecValueData, data.get());
            status = SecItemAdd(item.get(), nullptr);
        }
        return status == errSecSuccess ? std::string() : Problem("saved in", status);
    }

    CredentialRead Read(std::string_view name) override {
        if (std::string problem = NameProblem(name); !problem.empty()) return ReadFailed(std::move(problem));
        const Owned<CFMutableDictionaryRef> query(Item(name));
        CFDictionarySetValue(query.get(), kSecReturnData, kCFBooleanTrue);
        CFDictionarySetValue(query.get(), kSecMatchLimit, kSecMatchLimitOne);
        CFTypeRef saved = nullptr;
        const OSStatus status = SecItemCopyMatching(query.get(), &saved);
        if (status == errSecItemNotFound) return {};
        if (status != errSecSuccess) return ReadFailed(Problem("read from", status));
        // This copy is the system's: a CFData cannot be changed and gives its
        // bytes out for reading alone, so nothing here can overwrite them
        const Owned<CFDataRef> data(static_cast<CFDataRef>(saved));
        if (!data.get()) return {};
        return Found({reinterpret_cast<const char*>(CFDataGetBytePtr(data.get())),
                      static_cast<size_t>(CFDataGetLength(data.get()))});
    }

    std::string Remove(std::string_view name) override {
        if (std::string problem = NameProblem(name); !problem.empty()) return problem;
        const Owned<CFMutableDictionaryRef> query(Item(name));
        const OSStatus status = SecItemDelete(query.get());
        return status == errSecSuccess || status == errSecItemNotFound ? std::string()
                                                                           : Problem("removed from", status);
    }

    std::string KeptIn() const override { return "the macOS Keychain"; }
    bool OutlivesSession() const override { return true; }

private:
    // What names the item in every call; the caller owns it
    static CFMutableDictionaryRef Item(std::string_view name) {
        CFMutableDictionaryRef item = NewDictionary();
        const Owned<CFStringRef> service(CFStringCreateWithBytes(
            kCFAllocatorDefault, reinterpret_cast<const UInt8*>(name.data()), static_cast<CFIndex>(name.size()),
            kCFStringEncodingUTF8, false));
        CFDictionarySetValue(item, kSecClass, kSecClassGenericPassword);
        CFDictionarySetValue(item, kSecAttrService, service.get());
        CFDictionarySetValue(item, kSecAttrAccount, CFSTR("CyxWiz Engine"));
        return item;
    }

    std::string Problem(const char* action, OSStatus status) const {
        return SystemProblem(action, KeptIn(), static_cast<long>(status));
    }
};

#endif

}  // namespace

void WipeMemory(void* data, size_t size) {
    volatile char* bytes = static_cast<volatile char*>(data);
    for (size_t i = 0; i < size; ++i) bytes[i] = 0;
}

CredentialStore& SystemCredentialStore() {
#ifdef _WIN32
    static WindowsCredentialStore store;
#elif defined(__APPLE__)
    static KeychainCredentialStore store;
#else
    static InMemoryCredentialStore store;
#endif
    return store;
}

std::unique_ptr<CredentialStore> MakeInMemoryCredentialStore() { return std::make_unique<InMemoryCredentialStore>(); }

}  // namespace cyxwiz::core
