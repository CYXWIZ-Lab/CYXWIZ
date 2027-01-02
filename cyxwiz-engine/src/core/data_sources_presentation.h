#pragma once
// Preferences > Data sources (TOFIX268 slice 268.1, approved mockup): the
// user's own tokens for downloading datasets, and when a large download asks
// first. Pure data in, words out; the page draws it
// (gui/panels/toolbar_preferences_data_sources.cpp). A token itself never
// comes in here to stay: DescribeToken keeps its last letters only.

#include "hub_datasets.h"

#include <cstddef>
#include <span>
#include <string>
#include <string_view>

namespace cyxwiz::data_sources_view {

// Somewhere datasets are downloaded from with a token of the user's own.
struct Provider {
    hub::Provider source;
    const char* id;
    const char* name;
    const char* credential;  // the token's name in the credential store
    // The help line: words, the link to the provider's token page, words
    const char* help;
    const char* link_text;
    const char* url;
    const char* help_after;
};
std::span<const Provider> Providers();

// A saved token shows its last four letters only when it is at least this
// long: four letters of a short one would give too much of it away.
inline constexpr size_t kMinLengthToShowEnding = 12;

struct Token {
    enum class State { None, Saved, Unreadable };
    State state = State::None;
    std::string ending;  // Saved: its last four letters, "" when it is too short to show any
};
// What the page may keep of a token it saved or read.
Token DescribeToken(std::string_view token);
// What was typed or pasted, without the spaces and line ends around it. It
// points into `typed`: no copy of the token is made.
std::string_view TypedToken(std::string_view typed);

struct Input {
    Token token;
    bool typed = false;           // the field holds something (TypedToken)
    std::string kept_in;          // CredentialStore::KeptIn
    bool outlives_session = true;  // CredentialStore::OutlivesSession
    bool testing = false;          // the provider is being asked about the saved token
    hub::TokenCheck tested = {};   // what it answered, until a token is saved or removed
};

enum class TestState { None, Running, Works, Failed };

// One provider's block.
struct View {
    std::string status;  // beside the provider's name
    std::string placeholder;
    std::string field_tip;
    bool can_save = false;
    std::string save_tip;  // what Save does, or why it is off
    bool can_test = false;
    std::string test_tip;  // what Test does, or why it is off
    bool can_remove = false;
    std::string remove_tip;  // what Remove does, or why it is off
    TestState test = TestState::None;
    std::string test_line;  // under the field: that a test runs, or what the last one found
};
View Build(const Provider& provider, const Input& in);

inline constexpr char kIntro[] =
    "Your own tokens for downloading datasets into a project from the Data Input dialog.";
inline constexpr char kTokenLabel[] = "API token";

inline constexpr char kDownloadsTitle[] = "Downloads";
inline constexpr char kLimitBefore[] = "Ask before downloading more than";
inline constexpr char kLimitUnit[] = "GB";
inline constexpr char kLimitTip[] = "The size from which a download asks first, in GB";
inline constexpr char kLimitNote[] =
    "A download larger than this asks first. One larger than the free space on the disk is refused. Files go into the "
    "project's datasets folder.";

inline constexpr char kKeptTitle[] = "Where a token is kept";
// The store, in the user's words, and that a session's store forgets
std::string KeptLine(const std::string& kept_in, bool outlives_session);
inline constexpr char kKeptNote[] =
    "It is never written to a project, a graph or a log file, and it is sent only to the provider's own address. A "
    "saved token is never shown again: to change it, save a new one.";

}  // namespace cyxwiz::data_sources_view
