#pragma once
// The Data Input dialog's CyxCloud source panel (TOFIX164 slice 4b, mockup
// approved 2026-10-22): what the account can pick, what was picked, how the
// connection stands and what Apply may do. Pure data in, words out; the
// dialog draws it.

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace cyxwiz::cloud_source_view {

enum class Tone { Muted, Accent, Success, Warning, Error };

// A dataset the gateway lists for the account (the cloud browser's rows).
struct DatasetIn {
    std::string id;
    std::string name;
    int trust = 4;  // network::TrustLevel: 0 Self, 1 Signed, 2 Verified, 3 Attested, 4 Untrusted
    int64_t size_bytes = 0;
    int file_count = 0;
};
// The same in words: made once, when the list arrives. A list can be long.
struct DatasetRow {
    std::string id;
    std::string name;
    std::string trust;  // "Self", "Unknown source", ...
    std::string meta;   // "3 files · 158.9 MB"
};
DatasetRow MakeDatasetRow(const DatasetIn& dataset);

// A file of the chosen dataset.
struct FileIn {
    std::string id;
    std::string name;  // its name in the dataset; the extension says the format
    int64_t size_bytes = 0;
};

// What the graph remembers: the Data Input's cloud_* parameters.
struct Remembered {
    std::string dataset_name;
    std::string dataset_id;
    std::string file_name;
    std::string file_id;
    uint64_t size_bytes = 0;
    bool Any() const { return !file_id.empty(); }
};

struct Input {
    bool signed_in = false;
    bool browser_opened = false;  // the Cloud Browser created the Engine's gateway client
    bool connected = false;
    std::string gateway;        // the gateway the Engine uses (from the server address)
    std::string account;        // the signed-in e-mail
    std::string connect_error;  // the last connect failure's words, "" when none
    bool loading_datasets = false;
    std::string datasets_error;
    std::string missing;  // why the node's own dataset is not among `datasets`
    std::string left_out;  // that the list does not hold all datasets, "" when it does
    // Borrow the dialog's lists only until Build returns.
    std::span<const DatasetRow> datasets;
    std::string selected_dataset_id;
    bool loading_files = false;
    std::string files_error;
    std::span<const FileIn> files;  // of the selected dataset
    std::string selected_file_id;
    Remembered remembered;
};

struct FileRow {
    std::string id;
    std::string name;
    std::string meta;  // "Parquet · 149.6 MB" or "Text · 4.1 MB · not for remote training"
    bool trainable = false;
    bool selected = false;
};

struct Pair {
    std::string key;
    std::string value;
};

struct View {
    // The connection line beside the source control.
    std::string connection;
    Tone connection_tone = Tone::Muted;
    bool offer_sign_in = false;
    bool offer_try_again = false;
    bool offer_open_browser = false;

    // The dataset picker and the file list.
    std::string datasets_hint;  // under the picker: what the list holds, or why it is empty
    std::string dataset_name;   // the chosen one, "" when none is
    std::string files_hint;
    std::vector<FileRow> files;

    // The Detected line for the chosen (or remembered) file.
    std::string detected;
    std::string detected_note;

    // Without a connection: what the graph remembers, and why it matters.
    std::vector<Pair> remembered;
    std::string remembered_note;

    bool can_apply = false;
    std::string apply_blocked_reason;
};

View Build(const Input& in);

// "Self", "Signed", "Verified", "Attested", "Unknown source".
std::string TrustWord(int trust);
// "Parquet · 149.6 MB", with " · not for remote training" for other formats.
std::string FileMeta(const FileIn& file);
// The status line Apply shows for a cloud source (slice 4b.1: the choice is
// saved; the sample read that feeds preview comes with 4b.2).
std::string ApplyMessage(const Remembered& chosen);
// The first 8 characters of an id, for prose.
std::string ShortId(const std::string& id);

}  // namespace cyxwiz::cloud_source_view
