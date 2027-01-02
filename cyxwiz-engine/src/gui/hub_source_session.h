#pragma once
// One Data Input's Kaggle or Hugging Face source while a graph is open
// (TOFIX268 slice 268.3): the address, the file list with its ticks, and the
// download that runs in Background Tasks. The node editor keeps it
// (NodeEditor::HubSourceOf), so a download goes on when the dialog closes and
// the next one opens where it stands. Every call is for the GUI thread.

#include "../core/hub_source_presentation.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace gui {

class HubSourceSession {
public:
    enum class Phase { Ask, Listing, Files, Downloading, Done };

    HubSourceSession();
    ~HubSourceSession();
    HubSourceSession(const HubSourceSession&) = delete;
    HubSourceSession& operator=(const HubSourceSession&) = delete;

    // Each frame of the dialog: takes what the background work has finished.
    // Files of a project that is no longer open are forgotten.
    void Poll();
    bool Busy() const { return phase_ == Phase::Listing || phase_ == Phase::Downloading; }
    // It runs, or it ended with files, a refusal or a question
    bool NeedsTheUser() const;

    // The provider that is looked at, and what was typed as its address.
    // Looking at the other one deletes nothing: the list, its ticks and what a
    // stopped download left stay, and are back with their provider. While a
    // list or a download runs, its provider stays the one shown.
    cyxwiz::hub::Provider Provider() const { return provider_; }
    void LookAt(cyxwiz::hub::Provider provider);
    std::string& Typed() { return TypedOf(provider_); }
    // Where that provider stands
    Phase Now() const { return provider_ == held_of_ ? phase_ : Phase::Ask; }
    cyxwiz::hub::Failure Failure() const { return provider_ == held_of_ ? failure_ : cyxwiz::hub::Failure{}; }

    // Whether this is the source the Data Input has chosen. The files of a
    // download that ends while it has another one are only offered.
    // `node_source` is what the node read by then: when that is another one
    // later, the choice was not the last word.
    void Choose(bool chosen, std::string node_source);
    bool Chosen() const { return chosen_; }
    const std::string& ChosenOver() const { return chosen_over_; }
    bool Offered() const { return phase_ == Phase::Done && offered_; }

    // Another list than the one that is here: what a stopped download left of
    // that one's files is deleted
    void ShowFiles(const cyxwiz::hub::Source& source);
    // Lists the source and ticks what a Data Input was made from: a file, or
    // with "/" at its end (or "") the images and recordings of a folder. `note`
    // is the folder of its source.json, "" without one: it says what was
    // downloaded of that folder, and spares the list of one file whose version
    // is fixed. The download then starts by itself, unless only the folder's
    // name is known or the dataset no longer holds every file. It goes on from
    // what a stopped download left of a file it wants; the rest is deleted.
    void DownloadAgain(const cyxwiz::hub::Source& source, std::string file, std::filesystem::path note);
    // Leaves this list; what a stopped download left of a file is deleted, also
    // when that was before the Engine was started anew. Here and above, what
    // another Data Input keeps to go on from stays, until that one gives it up.
    void ChangeAddress();
    bool HasParts() const { return !parts_.empty() || earlier_; }

    void Tick(size_t place, bool on);
    // Every file whose name says that it is data a Data Input reads
    void TickAll(bool on);
    // Asks first when the ticked files are over the limit of Preferences,
    // unless `said_yes`
    void Download(bool said_yes);
    void NotNow();
    void Cancel();  // the list or the download that runs
    // The files are in the dialog and on the canvas: begin again
    void Taken();

    const cyxwiz::hub::JobProgress& Progress() const { return progress_; }
    double BytesPerSecond() const { return bytes_per_second_; }
    bool Cancelling() const { return cancelling_; }
    // From Files on
    const std::shared_ptr<const cyxwiz::hub::FileList>& List() const { return list_; }
    const std::vector<cyxwiz::hub_source_view::FileRow>& Rows() const { return rows_; }
    bool IsTicked(size_t place) const { return ticked_[place]; }
    bool AllTicked() const { return all_ticked_; }
    // For BuildFiles, to be used before anything here changes; asks the disk
    // now and then
    cyxwiz::hub_source_view::FilesInput FilesInput();
    // Done
    const cyxwiz::hub::DownloadResult& Result() const { return finished_.result; }
    const cyxwiz::hub_source_view::HandedFiles& Handed() const { return finished_.handed; }
    // The files are the ones that DownloadAgain ticked: the Data Input's own
    bool Again() const { return again_; }

    // Where a new Data Input's dialog starts: a provider's id, or "" for the
    // files of this computer. Saved in the Engine's settings.
    static void StartNextOn(const std::string& provider_id);

private:
    // What a worker leaves for the GUI thread
    template <typename Outcome>
    struct Work {
        std::mutex mutex;
        bool done = false;
        cyxwiz::hub::JobProgress progress;
        Outcome outcome;
    };
    struct Listed {
        std::shared_ptr<const cyxwiz::hub::FileList> list;
        std::vector<cyxwiz::hub_source_view::FileRow> rows;
        std::set<std::string> had;  // what was downloaded of the folder that DownloadAgain wants
        std::set<size_t> parts;
    };
    struct Finished {
        cyxwiz::hub::DownloadResult result;  // without SavedFile::members, which `handed` was made of
        cyxwiz::hub_source_view::HandedFiles handed;
    };
    struct Wanted {  // DownloadAgain's
        std::string file;
        std::filesystem::path note;

        bool IsFolder() const { return file.empty() || file.back() == '/'; }
    };
    template <typename Outcome>
    bool HasEnded(Work<Outcome>& work, std::optional<Outcome>& outcome);
    std::string& TypedOf(cyxwiz::hub::Provider provider) { return typed_[static_cast<size_t>(provider)]; }
    void StartList(const cyxwiz::hub::Source& source, std::optional<Wanted> wanted);
    void PollList();
    void TickWanted(const Wanted& wanted, const std::set<std::string>& had);
    void TicksChanged();
    cyxwiz::hub::DownloadOrder Order(std::vector<size_t> chosen) const;
    // Deletes what is here of files that the next download leaves out
    void GiveUpAllBut(const std::vector<size_t>& chosen);
    // The same for earlier_, of what is in another folder or not in parts_ now
    void GiveUpEarlier();
    // Deletes the parts of these files, but for LeaveToOthers
    void GiveUp(cyxwiz::hub::DownloadOrder order) const;
    // Takes out of `order` what another Data Input downloads or keeps a part of
    void LeaveToOthers(cyxwiz::hub::DownloadOrder& order) const;
    void PollDownload();
    void MeasureSpeed();
    void Forget();

    // Every session there is, for LeaveToOthers. Without a lock: sessions are
    // made, asked and deleted on the GUI thread, and the tasks hold none.
    static std::vector<const HubSourceSession*> live_;

    cyxwiz::hub::Provider provider_ = cyxwiz::hub::Provider::Kaggle;
    std::array<std::string, 2> typed_;  // by Provider
    bool chosen_ = false;
    std::string chosen_over_;

    // All below is of this provider
    cyxwiz::hub::Provider held_of_ = cyxwiz::hub::Provider::Kaggle;
    Phase phase_ = Phase::Ask;
    std::weak_ptr<const void> project_;  // the one the files are for
    uint64_t task_ = 0;
    bool cancelling_ = false;
    cyxwiz::hub::JobProgress progress_;
    cyxwiz::hub::Failure failure_;

    std::shared_ptr<Work<Listed>> listing_;
    std::shared_ptr<const cyxwiz::hub::FileList> list_;
    std::vector<cyxwiz::hub_source_view::FileRow> rows_;
    std::vector<bool> ticked_;
    bool all_ticked_ = false;  // every file that TickAll ticks
    cyxwiz::hub_source_view::Choice choice_;
    std::string folder_;  // where the files go, to show
    std::optional<Wanted> wanted_;
    bool again_ = false;
    bool asking_ = false;
    std::string over_limit_;
    std::optional<uint64_t> free_bytes_;
    bool some_here_ = false;
    std::chrono::steady_clock::time_point disk_time_{};  // of these two

    // Places in list_ of files that a download stopped at, now or on an earlier
    // day; without those that only another session keeps
    std::set<size_t> parts_;
    // These of the list before, while DownloadAgain asks for the new one
    std::optional<cyxwiz::hub::DownloadOrder> earlier_;

    std::shared_ptr<Work<Finished>> download_;
    Finished finished_;
    bool offered_ = false;
    double bytes_per_second_ = 0.0;
    uint64_t measured_bytes_ = 0;
    std::chrono::steady_clock::time_point measured_time_{};
};

}  // namespace gui
