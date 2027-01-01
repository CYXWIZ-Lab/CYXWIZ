#pragma once
// The Cloud Browser's screen, "Cloud datasets": who can see each dataset, what
// can be done with it, and every sentence it says. Plain data in, words out;
// gui/panels/cloud_browser_view.cpp draws it.
//
// `now` is Unix time on this computer. It only words the time left to undo:
// whether there is an undo, and what a deletion does, is read from the
// gateway's own answer, because this computer's clock may be wrong.

#include "network/cloud_dataset_types.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cyxwiz::cloud_datasets_view {

enum class Tone { Normal, Dim, Good, Info, Accent, Warning, Bad };

struct Fact {
    std::string key;
    std::string value;
};

struct Cell {
    std::string text;
    std::string help;  // on hover
    Tone tone = Tone::Normal;
};

// "412 MB", "1.1 GB", "5 GB".
std::string SizeText(int64_t bytes);
// "24 Dec 2026", or "" when it is not known.
std::string DayText(int64_t unix_time);
// "1.8 GB of 5 GB used"; empty when the gateway does not say.
Cell StorageCell(const network::CloudStorage& storage);
Cell TrustCell(network::TrustLevel level);
// The dataset's trust for the signed-in account. The gateway stores every
// upload as "Self", its owner's; to anybody else that is an unknown source.
network::TrustLevel TrustOf(const network::CloudDatasetInfo& dataset);

// ---- My Datasets

enum class Access {
    NotSaid,        // an older gateway, or a newer one with a word of its own
    OnlyYou,
    YouAndOthers,
    SharedWithYou,
    PublicUndo,     // for everyone, and CyxCloud still takes it back
    Public
};
Access AccessOf(const network::CloudDatasetInfo& dataset);
Cell WhoCell(const network::CloudDatasetInfo& dataset, int64_t now);

struct Row {
    std::string id;
    std::string name;
    std::string about;  // the description, on hover
    Cell who;
    Cell trust;
    std::string size;
    std::string files;
    std::string created;
    // Beside Use for training, View details and Verify integrity, which every row has
    bool can_change_who = false;    // Who can see it...
    bool can_make_private = false;  // Make private again
    bool can_remove = false;
    std::string remove_label;
};
Row MakeRow(const network::CloudDatasetInfo& dataset, int64_t now);

enum class Column { Name, Who, Trust, Size, Files, Created };
struct Filter {
    std::string text;                          // in the name or the description
    std::optional<network::TrustLevel> trust;  // this level only
    bool shared = true;                        // also what other people share with this account
    std::optional<Column> sort;                // none: the gateway's order
    bool ascending = true;
};
// The rows to draw, as positions in `datasets`.
std::vector<size_t> Pick(std::span<const network::CloudDatasetInfo> datasets, const Filter& filter);
// The account has more datasets than the screen lists; empty: it lists them all.
std::string LeftOutText(size_t listed, size_t left_out);
// The same for a list with a search.
std::string CutListText(size_t listed, size_t left_out);
// The gateway ends the public list at 500 rows and does not say whether there
// are more; empty: these are all that match `search`.
std::string CutPublicText(size_t listed, const std::string& search);

// View details
std::vector<Fact> DetailFacts(const network::CloudDatasetInfo& dataset, int64_t now);

// The largest file a server node can train from (Arrow IPC or Parquet), as a
// position in `files`; none: the dataset has no such file.
std::optional<size_t> TrainingFile(std::span<const network::CloudFileInfo> files);

// Verify integrity
struct Verified {
    bool passed = false;
    std::string headline;
    std::vector<Fact> facts;
};
Verified MakeVerified(const network::CloudDatasetInfo& dataset, const network::DatasetVerificationResult& result);

// ---- Public Datasets

struct Link {
    std::string label;
    std::string url;
};
struct PublicRow {
    std::string id;
    std::string name;
    std::string about;
    std::string version;
    std::string license;
    Cell by;
    Cell size;
    bool usable = false;       // the button is on
    std::string use_label;     // Use for training, or Download
    std::string use_help;
    bool can_report = false;   // not the caller's own
    // Under Details; both empty: the row has no Details
    std::vector<Fact> facts;
    std::vector<Link> links;
};
// `own_username` is the signed-in account's; `owned`: it is in their own list.
PublicRow MakePublicRow(const network::PublicDatasetInfo& dataset, const std::string& own_username, bool owned);
// The rows with `text` in the name, the description or the publisher. Only for
// the time until the gateway, which looks at every public dataset, answers.
std::vector<size_t> PickPublic(std::span<const network::PublicDatasetInfo> datasets, const std::string& text);
// http or https and nothing a shell could read as more than an address: the
// address comes from other people.
bool IsWebAddress(const std::string& url);

// ---- When there are no rows

struct ListState {
    bool is_public = false;  // the Public Datasets tab
    bool signed_in = false;
    bool connected = false;
    bool loaded = false;     // the list arrived at least once
    network::CloudResult last{};
    size_t total = 0;
    size_t shown = 0;        // after the search and the filters
    // Public Datasets, where the gateway searches
    bool searched = false;   // there is a search
    bool answered = true;    // the rows are the gateway's answer to it
};
struct Message {
    std::string title;
    std::string hint;
    bool offer_sign_in = false;
    bool offer_retry = false;
};
// What to say instead of the table; none: draw the table.
std::optional<Message> InsteadOfRows(const ListState& state);

// ---- Who can see <name>?

// The licences the gateway accepts.
std::span<const char* const> Licenses();
inline constexpr size_t kMaxDescription = 500;  // characters

enum class Who { OnlyMe, OnePerson, Everyone };
struct AccessForm {
    Who who = Who::OnlyMe;
    std::string email;
    bool download = true;  // "read"
    bool train = true;     // "stream"
    std::string about;
    std::string license;
    bool rights = false;
};
// How the dialog opens for a dataset.
AccessForm FirstForm(const network::CloudDatasetInfo& dataset);

enum class SaveStep { OnlyMe, Share, Publish };
struct AccessView {
    std::string title;
    std::string only_me_hint;
    std::string one_person_hint;
    std::string everyone_hint;
    bool can_save = false;
    std::string blocked_reason;  // why Save is off
    std::string save_label;      // Save, or Make public
    SaveStep step = SaveStep::OnlyMe;
};
// `shares`: how many people the dataset is shared with now.
AccessView MakeAccess(const network::CloudDatasetInfo& dataset, const AccessForm& form, size_t shares,
                      const std::string& own_email);
std::vector<std::string> Permissions(const AccessForm& form);
// The form's text as it is sent: without blanks around it.
std::string Trimmed(const std::string& text);
// What the description is counted and sent as: on one line, like the gateway
// keeps it.
std::string Description(const AccessForm& form);

struct ShareRow {
    std::string id;
    std::string who;   // the email the owner typed
    std::string what;  // "Download and train, since 24 Dec 2026"
};
ShareRow MakeShareRow(const network::DatasetShare& share);

// ---- Delete

struct Removal {
    std::string title;
    std::string text;
    std::string button;
};
// `dataset` as the gateway has it now, `limit_bytes` the account's storage.
Removal MakeRemoval(const network::CloudDatasetInfo& dataset, int64_t limit_bytes);

// ---- What the screen says after an action

std::string SavedNotice(const std::string& name, SaveStep step, const std::string& email);
// Why "Only me" is not true, for a dataset made public from elsewhere, or one that a newer gateway
// shows in a way of its own; empty: it is private, or an older gateway does not say.
std::string NotPrivateNotice(const network::CloudDatasetInfo& dataset);
std::string PublishedNotice(const network::CloudDatasetInfo& dataset, int64_t now);
std::string PrivateAgainNotice(const network::CloudDatasetInfo& dataset);
std::string RemovedNotice(const network::CloudDatasetInfo& dataset, bool still_public);
std::string ReportedNotice(const std::string& name);
std::string ReadyNotice(const std::string& name);
std::string StoppedSharingNotice(const std::string& name, const std::string& with);
std::string NothingToTrainFrom(const std::string& name);

// One plain sentence for a call that did not work. The gateway's own words
// where they say why, never a method name or a code.
std::string Sentence(const network::CloudResult& result);
// The same for the account lookup: the HTTP status (0: no answer) and what the
// server said.
std::string LookupSentence(int status, const std::string& server_words);

}  // namespace cyxwiz::cloud_datasets_view
