#pragma once
// The Data Input dialog's Kaggle and Hugging Face sources (TOFIX268 slice
// 268.3, approved mockup): asking for an address, the file list with its ticks,
// the question before a large download, the download, the From line of a file
// that came from there, and every refusal. Plain data in, words and what may be
// done out; gui/data_input_dialog_hub_source.cpp draws it.

#include "data_sources_presentation.h"
#include "hub_download.h"
#include "hub_origin.h"
#include "hub_sent_files.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz::hub_source_view {

enum class Tone { Normal, Dim, Success, Warning, Error };

// Words, and the one thing the user can do about them
enum class Action { None, OpenProject, OpenPreferences, OpenPage };
struct Notice {
    std::string text;
    Tone tone = Tone::Dim;
    Action action = Action::None;
    std::string action_label;
    std::string url;  // OpenPage

    bool Any() const { return !text.empty(); }
};
// Why there is no list, or no file, as hub::ExplainFailure says it
Notice Refusal(const hub::Failure& failure);
// When the background work ended without a result
inline constexpr char kNoResult[] = "This stopped because of an unexpected fault. Try again.";

inline constexpr char kPreferencesPage[] = "Data sources";  // of Preferences
inline constexpr char kPreferencesLink[] = "Preferences > Data sources";

// "version 3", "revision a1b2c3d", "files of 2026-12-30"; "" without one
std::string VersionText(hub::Provider provider, const std::string& version);

// The source switch, in its order
inline constexpr const char* kSourceNames[] = {"This computer", "CyxCloud", "Kaggle", "Hugging Face"};
inline constexpr char kSourceTip[] =
    "This computer: a file or a folder. CyxCloud: a file of your account. Kaggle and Hugging Face: a dataset's files are "
    "downloaded into this project, and this Data Input reads them there.";

// ---- The address

struct AskInput {
    hub::Provider provider = hub::Provider::Kaggle;
    bool project_open = false;
    std::string typed;
    data_sources_view::Token token;
    bool listing = false;  // the list is being read
    hub::JobProgress progress;
    hub::Failure failure;  // of the last list
};
struct AskView {
    // No project, or the last list was refused. Without a project nothing else
    // is shown.
    Notice refusal;
    bool can_ask = false;  // a project is open

    std::string placeholder;
    std::optional<hub::Source> source;  // what the text names; its provider may be the other one
    std::string read_as;                // "Dataset", or why the text names nothing
    Tone read_as_tone = Tone::Normal;
    std::string read_as_hint;
    bool can_show = false;
    std::string show_reason;  // why not
    Notice token;
    std::string status;  // while the list is read
};
AskView BuildAsk(const AskInput& in);

inline constexpr char kAddressLabel[] = "Web address or name";
inline constexpr char kReadAsLabel[] = "Read as";
inline constexpr char kTokenLabel[] = "Token";
inline constexpr char kShowFiles[] = "Show files";
inline constexpr char kStopListing[] = "Stop";
inline constexpr char kAddressTip[] =
    "Only the name in it is used. It is sent to Kaggle or Hugging Face to ask for the file list.";
inline constexpr char kAskNote[] =
    "Paste the page's address from your browser, or the short name such as owner/name. The files go into this project's "
    "datasets folder, and this Data Input then reads them as files on this computer.";
// Why Apply is off while one of these sources is chosen
inline constexpr char kApplyBlocked[] = "Download the files first, or choose This computer";
// On Apply, with another source, when a stopped or a finished download waits
inline constexpr char kApplyTip[] =
    "This decides the source. What a stopped download from Kaggle or Hugging Face left of a file is deleted, unless another "
    "Data Input keeps it to go on from. Finished files stay in the project.";

// ---- The file list

// The name a plugin's format has when one reads this file, else ""
using PluginFormat = std::function<std::string(const std::string& path)>;

// About: a README or a licence, a text beside the data. Unknown: its name does
// not say what it is, so it is downloaded and no Data Input is made for it;
// ticked alone, the dialog that asked for it looks into it.
enum class Reading { None, Table, Text, Image, Audio, Zip, About, Unknown };
// What the heading's box ticks: the name says that it is data a Data Input reads
inline bool IsData(Reading reading) {
    return reading != Reading::None && reading != Reading::About && reading != Reading::Unknown;
}
// Of the file at the same place in the list, which has the name and the size:
// a list can be long
struct FileRow {
    Reading as = Reading::None;  // None cannot be ticked: the Data Input cannot read it
    std::string words;
};
std::vector<FileRow> BuildRows(const hub::Listing& listing, const PluginFormat& plugin_format);
std::string SizeText(const hub::File& file);  // "Not given" when the provider does not say

struct Choice {
    std::vector<size_t> places;  // the ticked files, in the list's order
    uint64_t bytes = 0;          // of those whose size is known
    size_t unknown = 0;          // how many are not
    std::string largest;
    uint64_t largest_bytes = 0;
};
Choice Choose(const hub::Listing& listing, const std::vector<FileRow>& rows, const std::vector<bool>& ticked);

struct FilesInput {
    const hub::FileList* list = nullptr;  // both are needed
    const Choice* choice = nullptr;
    std::string folder;                  // where the files go, below the project's folder
    std::optional<uint64_t> free_bytes;  // on that disk
    // That folder is there: some of the files, or parts of them, may need no
    // room. The download knows which, and stops in words before it asks for one.
    bool some_here = false;
    int ask_above_gb = 2;
    bool asking = false;     // Download was pressed, and it is over the limit
    std::string over_limit;  // a file of unknown size that passed the limit, which stopped it
    hub::Failure failure;    // of the last download
};
struct FilesView {
    std::string facts;  // "version 3 · licence CC BY 4.0"
    std::string rules_label;
    std::string rules_url;
    std::vector<std::string> notes;  // about the list itself
    std::string chosen;              // "2 files ticked · 49.3 MB"
    std::string target;              // "Goes to datasets/... · 111.0 GB free on this disk"
    bool can_download = false;
    std::string download_reason;  // why not
    std::string over_limit;       // that Download asks first
    std::string question;         // asked now, in place of the button: Download or Not now
    Notice refusal;               // the last download's
};
FilesView BuildFiles(const FilesInput& in);
// Whether this choice has to be asked about first
bool IsOverLimit(const Choice& choice, int ask_above_gb);
uint64_t LimitBytes(int ask_above_gb);

inline constexpr char kChangeAddress[] = "Change address";
inline constexpr char kFileColumn[] = "File";
inline constexpr char kSizeColumn[] = "Size";
inline constexpr char kReadingColumn[] = "The Data Input reads it as";
inline constexpr char kTickAllTip[] =
    "Tick every file whose name says that it is data a Data Input can read. A README or a licence is left out; tick it by hand.";
inline constexpr char kDownload[] = "Download";
inline constexpr char kNotNow[] = "Not now";

// ---- The download

struct DownloadInput {
    hub::Source source;
    hub::JobProgress progress;
    double bytes_per_second = 0.0;  // 0: not known yet
    bool cancelling = false;
};
struct DownloadView {
    std::string title;     // "Downloading example-owner/store-sales from Kaggle"
    float fraction = 0.0f;  // 0 when the size is not known
    std::string line;      // "24.1 MB of 49.3 MB · 6.1 MB a second · file sales.csv"
    std::string wait;      // the provider asked to wait
    bool can_cancel = true;
};
DownloadView BuildDownload(const DownloadInput& in);

inline constexpr char kCancelDownload[] = "Cancel download";
inline constexpr char kDownloadNote[] =
    "Closing this dialog does not stop the download, which also has a row in Background Tasks. The files are taken when this "
    "dialog is open: the first by this Data Input, each other one by a new one. While a file arrives, its name in the folder "
    "ends in .cyxpart. A file that was sent packed as a ZIP is unpacked after that.";
inline constexpr char kDoneNote[] = "The files are here. This Data Input takes them when its load has finished.";

// Their rows in Background Tasks, and what the second says when it is done,
// also of ZIPs that were not unpacked
std::string ListTaskName(const hub::Source& source);
std::string DownloadTaskName(const hub::Source& source);
std::string DownloadTaskEnd(const hub::DownloadResult& result);

// ---- After it

// What one Data Input reads of the downloaded files
struct HandedInput {
    std::filesystem::path place;  // a file or a folder
    std::string file;             // the provider's path for it, as in hub::Downloaded
    std::string name;             // to show: "sales.csv", "photos"
    bool folder = false;
    Reading holds = Reading::Unknown;  // what it reads there: of a folder its images, recordings or texts
    bool flat = false;                 // which lie in that folder, not in others below it
    size_t left = 0;  // files of the same ZIP that a Data Input could read and this one does not
};
// A ZIP that was not unpacked holds no files to open, so none of these has it:
// BuildDone and DownloadTaskEnd say that it was kept, and why
struct HandedFiles {
    // The first is for the Data Input that asked, each other one for a new
    // node: one for each table or text; one for all images, or recordings, on
    // the folder they share; for a ZIP the folder of its images, recordings or
    // texts, or its first table. A file whose name does not say what it is, or
    // a ZIP of such files, is here only when it came alone.
    std::vector<HandedInput> inputs;
    std::vector<std::string> unknown;   // else its name is here
    std::vector<std::string> too_long;  // ZIPs with a file whose path is too long to open (hub::CanBeRead)
};
HandedFiles HandOver(const hub::DownloadResult& result, const PluginFormat& plugin_format);
// So many new nodes at most, after the first: a table can be cut into hundreds
// of files
inline constexpr size_t kMostNewInputs = 20;
struct DoneView {
    // What was done, below the source: the other files' Data Inputs, those that
    // got none, what a ZIP still holds, and that nothing had to be downloaded
    std::vector<std::string> lines;
    // About ZIPs: each that was not unpacked (hub::SavedFile::not_unpacked), and HandedFiles::too_long
    std::vector<std::string> warnings;
};
DoneView BuildDone(const hub::DownloadResult& result, const HandedFiles& handed);

// A download that ended while the Data Input has another source: it takes the
// files only when the user says so
std::string BuildOffer(const hub::Source& source, size_t files);
inline constexpr char kUseDownloaded[] = "Use the downloaded files";
inline constexpr char kUseDownloadedTip[] =
    "This Data Input reads them instead of the source that is chosen now. Each other file gets a Data Input of its own.";
inline constexpr char kUseDownloadedBlocked[] = "Wait for the load to finish";

// The settings that remember on a node what it reads (data_input_origin)
std::vector<std::pair<std::string, std::string>> OriginSettings(const hub::Downloaded& downloaded);

struct OriginInput {
    std::string provider;  // the node's settings
    std::string id;
    std::string version;
    int64_t downloaded_at = 0;  // hub::Downloaded::at; 0: not known here
    bool there = true;          // the file or folder is on this computer
    bool busy = false;          // the Data Input loads or downloads now
};
struct OriginView {
    std::string from;     // "Kaggle: example-owner/store-sales, version 3, downloaded 30 Dec 2026"
    std::string missing;  // that it is not on this computer
    bool can_download_again = false;
    std::string again_tip;  // what it does, or why it is off
};
OriginView BuildOrigin(const OriginInput& in);

inline constexpr char kFromLabel[] = "From";
inline constexpr char kDownloadAgain[] = "Download again";
inline constexpr char kNotAllThere[] =
    "The dataset no longer holds every file this Data Input was made from. Tick the files to use.";

// ---- Before a downloaded file leaves this computer

SendQuestion BuildSendQuestion(const std::vector<SentFile>& files, const std::string& node_name);

inline constexpr char kSendWarning[] =
    "Many datasets, and most competition data, do not allow a copy elsewhere. Check the licence first.";

}  // namespace cyxwiz::hub_source_view
