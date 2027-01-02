// The user's own tokens (TOFIX268) are saved, read, replaced and removed: in
// memory, and in the system's store under a name of this test's own.
#include "core/credential_store.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

using cyxwiz::core::CredentialRead;
using cyxwiz::core::CredentialStore;
using cyxwiz::core::Secret;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

bool Contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

int ProcessId() {
#ifdef _WIN32
    return _getpid();
#else
    return static_cast<int>(getpid());
#endif
}

void CheckSecret() {
    char typed[] = "hf_0123456789";
    cyxwiz::core::WipeMemory(typed, sizeof(typed));
    for (const char c : typed) Check(c == '\0', "a wiped buffer is all zeros");
    cyxwiz::core::WipeMemory(nullptr, 0);

    Secret first("first");
    Secret second(std::move(first));
    Check(second.View() == "first", "a moved secret keeps its text");
    second = Secret("a longer second secret");
    Check(second.View() == "a longer second secret", "a secret takes another's place");
    Check(Secret().View().empty(), "a new secret is empty");
}

// What every store does alike; `name` is free when it starts and when it ends.
void CheckStore(CredentialStore& store, const std::string& name) {
    const std::string where = " (" + store.KeptIn() + ")";
    Check(!store.KeptIn().empty(), "the store says where it keeps secrets");
    Check(store.Read(name).state == CredentialRead::State::NotSaved, "nothing is saved at first" + where);
    Check(store.Remove(name).empty(), "removing what is not saved is no error" + where);

    Check(store.Save(name, "KGAT_0123456789abcdef") == "", "a token is saved" + where);
    {
        const CredentialRead read = store.Read(name);
        Check(read.state == CredentialRead::State::Found && read.secret.View() == "KGAT_0123456789abcdef" &&
                  read.error.empty(),
              "the saved token is read back" + where);
    }
    Check(store.Save(name, "hf_new").empty(), "another token is saved in its place" + where);
    Check(store.Read(name).secret.View() == "hf_new", "the new, shorter token is read back" + where);

    // What cannot be saved is refused, and the saved token stays
    Check(!store.Save(name, "").empty(), "an empty token is refused" + where);
    const std::string longest(cyxwiz::core::kMaxSecretBytes, 'x');
    const std::string too_long = store.Save(name, longest + "x");
    Check(Contains(too_long, "too long") && !Contains(too_long, "xxxx"),
          "a token over the limit is refused, and the words do not repeat it" + where);
    Check(store.Read(name).secret.View() == "hf_new", "a refused token leaves the saved one" + where);
    Check(store.Save(name, longest).empty() && store.Read(name).secret.View() == longest,
          "a token of the longest length is saved" + where);

    // A name is required, in plain letters
    for (const char* wrong : {"", "caf\xC3\xA9"}) {
        const std::string problem = store.Save(wrong, "KGAT_hidden");
        Check(!problem.empty() && !Contains(problem, "KGAT_hidden"), "a wrong name is refused" + where);
        const CredentialRead read = store.Read(wrong);
        Check(read.state == CredentialRead::State::Failed && !read.error.empty() && read.secret.View().empty(),
              "a wrong name cannot be read" + where);
        Check(!store.Remove(wrong).empty(), "a wrong name cannot be removed" + where);
    }

    Check(store.Remove(name).empty(), "the token is removed" + where);
    const CredentialRead gone = store.Read(name);
    Check(gone.state == CredentialRead::State::NotSaved && gone.secret.View().empty(),
          "a removed token is not there any more" + where);
}

void CheckInMemory() {
    const auto store = cyxwiz::core::MakeInMemoryCredentialStore();
    Check(!store->OutlivesSession(), "a store in memory ends with the session");
    CheckStore(*store, "Test token");

    // Two names, two tokens; another store shares nothing
    Check(store->Save(cyxwiz::core::kKaggleTokenName, "one").empty() &&
              store->Save(cyxwiz::core::kHuggingFaceTokenName, "two").empty(),
          "both providers' tokens are saved");
    Check(store->Read(cyxwiz::core::kKaggleTokenName).secret.View() == "one" &&
              store->Read(cyxwiz::core::kHuggingFaceTokenName).secret.View() == "two",
          "each provider has its own token");
    const auto other = cyxwiz::core::MakeInMemoryCredentialStore();
    Check(other->Read(cyxwiz::core::kKaggleTokenName).state == CredentialRead::State::NotSaved,
          "stores in memory are apart");
}

// Takes the test's own token away however the test ends (Check exits).
struct RemoveAtExit {
    CredentialStore& store;
    std::string name;
    ~RemoveAtExit() { store.Remove(name); }
};

// This session has no store that can be written: a Windows sign-in without a
// password (ssh with a key: ERROR_NO_SUCH_LOGON_SESSION), or a Mac whose
// keychain is locked and nobody is there to unlock it
// (errSecInteractionNotAllowed).
bool SessionHasNoStore(const std::string& problem) {
#ifdef _WIN32
    return Contains(problem, "(error 1312)");
#else
    return Contains(problem, "(error -25308)");
#endif
}

void CheckSystem() {
    CredentialStore& store = cyxwiz::core::SystemCredentialStore();
    Check(&store == &cyxwiz::core::SystemCredentialStore(), "the whole Engine shares one system store");
    if (!store.OutlivesSession()) {
        std::cout << "skipped: this system's store is the one in memory\n";
        return;
    }
    // Never a real token's name: the test runs on developers' own computers
    static const RemoveAtExit test_token{store, "CyxWiz Engine: test token " + std::to_string(ProcessId())};
    if (const std::string problem = store.Save(test_token.name, "KGAT_first"); SessionHasNoStore(problem)) {
        std::cout << "skipped: " << problem << "\n";
        return;
    } else {
        Check(problem.empty(), "the system's store saves: " + problem);
    }
    Check(store.Remove(test_token.name).empty(), "the system's store removes");
    CheckStore(store, test_token.name);
}

}  // namespace

int main() {
    CheckSecret();
    CheckInMemory();
    CheckSystem();
    std::cout << "Credential store passed\n";
    return 0;
}
