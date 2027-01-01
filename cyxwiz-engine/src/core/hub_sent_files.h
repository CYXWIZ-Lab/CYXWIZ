#pragma once
// The files of a training job that came from Kaggle or Hugging Face and would
// be sent to another computer (TOFIX268 slice 268.3, decision D10): the user is
// asked before that. hub_source_view::BuildSendQuestion has the words.

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {

struct SentFile {
    std::string name;  // "sales.csv"
    std::string provider;
    std::string id;
    // Where it is in the dataset, "train/sales.csv": two files of one name are
    // two. "" for all of the dataset, and when it is not known.
    std::string path;
    std::string license;  // "" when it is not known

    bool operator==(const SentFile&) const = default;
};
struct SendQuestion {
    std::string title;
    std::vector<std::string> lines;  // one for each file, and where it goes
    std::string rules_label;
    std::string rules_url;  // of the first file's dataset
    std::string confirm;
};

// The file or folder a loaded dataset was read from; nothing when it is not
// known. The Engine's is GraphDatasetSourcePath.
using RegisteredSource = std::function<std::optional<std::string>(const std::string& dataset_name)>;
// Of the Data Inputs that PlanGraphJobDatasets ships: those whose file the
// Engine downloaded, as the note in its folder says (hub::OriginOf). What is
// sent is the dataset loaded under the node's name, so `source_of` is asked
// first; then the node's own path, and without a note for either the node's
// settings, when they name a source (hub::SavedSource). A supplied Test input
// stays here and is left out, and so is a file that is in CyxCloud already.
// Nothing for a graph that cannot be sent at all.
std::vector<SentFile> DownloadedJobFiles(const std::string& graph_json, const std::string& project_root,
                                         const RegisteredSource& source_of);

// Those of `files` that the user has not said yes to yet
std::vector<SentFile> FilesNotAllowed(const std::vector<SentFile>& files, const std::vector<SentFile>& allowed);

}  // namespace cyxwiz
