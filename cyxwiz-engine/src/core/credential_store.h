#pragma once
// Where the Engine keeps the user's own tokens (TOFIX268 slice 268.1): the
// system's own store on Windows (Credential Manager) and macOS (Keychain),
// memory for this session elsewhere. A secret never goes into a file, a log
// line or an error text: errors carry plain words and the system's number.

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz::core {

// The names the tokens are saved under. Preferences > Data sources saves
// under them and whatever downloads from a provider reads the same ones.
inline constexpr char kKaggleTokenName[] = "CyxWiz Engine: Kaggle token";
inline constexpr char kHuggingFaceTokenName[] = "CyxWiz Engine: Hugging Face token";

// The longest secret a store takes, in bytes: Windows' own limit, kept on
// every system so a token is accepted or refused the same way.
inline constexpr size_t kMaxSecretBytes = 2560;

// Overwrites memory that held a secret; the compiler may not leave it out.
void WipeMemory(void* data, size_t size);

// A secret in memory, overwritten when it goes away. It can be moved, not
// copied.
class Secret {
public:
    Secret() = default;
    explicit Secret(std::string_view text) : bytes_(text.begin(), text.end()) {}
    ~Secret() { WipeMemory(bytes_.data(), bytes_.size()); }
    Secret(Secret&& other) noexcept = default;
    Secret& operator=(Secret&& other) noexcept {
        bytes_.swap(other.bytes_);  // the old one is overwritten when `other` goes away
        return *this;
    }
    Secret(const Secret&) = delete;
    Secret& operator=(const Secret&) = delete;

    std::string_view View() const { return {bytes_.data(), bytes_.size()}; }

private:
    std::vector<char> bytes_;  // not a std::string: its short form stays behind after a move
};

struct CredentialRead {
    enum class State { Found, NotSaved, Failed };
    State state = State::NotSaved;
    Secret secret;      // Found
    std::string error;  // Failed: why, in plain words
};

// Every call may come from any thread. Save and Remove return "" when they
// worked, else why not, in plain words.
class CredentialStore {
public:
    virtual ~CredentialStore() = default;

    // Saves the secret under the name, in place of the one saved before.
    // An empty secret is refused: Remove takes one away.
    virtual std::string Save(std::string_view name, std::string_view secret) = 0;
    virtual CredentialRead Read(std::string_view name) = 0;
    // Nothing saved under the name is not an error.
    virtual std::string Remove(std::string_view name) = 0;

    // Where the secrets are, in the user's words, as in "kept in <this>".
    virtual std::string KeptIn() const = 0;
    // False: they are gone when the Engine closes.
    virtual bool OutlivesSession() const = 0;
};

// The store of this system, one for the whole Engine: where it is memory
// only, a download must find the token that Preferences saved.
CredentialStore& SystemCredentialStore();

// A store of its own in memory (tests).
std::unique_ptr<CredentialStore> MakeInMemoryCredentialStore();

}  // namespace cyxwiz::core
