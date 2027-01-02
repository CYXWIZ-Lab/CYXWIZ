#include "hub_source_session.h"

#include "../core/async_task_manager.h"
#include "../core/credential_store.h"
#include "../core/data_input_external_formats.h"
#include "../core/engine_config.h"
#include "../core/path_text.h"
#include "../core/portable_name.h"
#include "../core/project_manager.h"

#include <algorithm>
#include <set>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace gui {

namespace fs = std::filesystem;
namespace hub = cyxwiz::hub;
namespace view = cyxwiz::hub_source_view;
using cyxwiz::AsyncTaskManager;
using cyxwiz::ProjectManager;
using Clock = std::chrono::steady_clock;

namespace {

constexpr auto kReportEvery = std::chrono::milliseconds(200);
constexpr auto kAskDiskEvery = std::chrono::seconds(2);
constexpr auto kMeasureEvery = std::chrono::seconds(1);

// The name of the plugin format that reads a file, by the extensions it has.
// DetectExternalFormat would ask the plugin itself, which may open the file: it
// is not here yet.
view::PluginFormat PluginFormats() {
    return [formats = cyxwiz::data_input::ExternalFormats()](const std::string& path) {
        const auto name = cyxwiz::AsciiLower(path);
        for (const auto& format : formats)
            for (const auto& extension : format.extensions)
                if (name.ends_with("." + extension)) return format.label;
        return std::string();
    };
}

fs::path DatasetsFolder() { return cyxwiz::PathFromText(ProjectManager::Instance().GetDatasetsPath()); }

// Takes out of `order` the files that `kept` has too. The lists can be two, so
// what counts is where a file goes.
void LeaveOut(hub::DownloadOrder& order, const hub::DownloadOrder& kept) {
    if (order.chosen.empty() || kept.chosen.empty()) return;
    if (hub::VersionFolder(*order.list, order.datasets_folder) != hub::VersionFolder(*kept.list, kept.datasets_folder)) return;
    std::set<std::string> names;
    for (const size_t place : kept.chosen) names.insert(kept.list->listing.files[place].Local());
    std::erase_if(order.chosen,
                  [&](size_t place) { return names.contains(order.list->listing.files[place].Local()); });
}

}  // namespace

std::vector<const HubSourceSession*> HubSourceSession::live_;

HubSourceSession::HubSourceSession() { live_.push_back(this); }
HubSourceSession::~HubSourceSession() { std::erase(live_, this); }

template <typename Outcome>
bool HubSourceSession::HasEnded(Work<Outcome>& work, std::optional<Outcome>& outcome) {
    // The task first: it ends after `done` is set. One that was cancelled while
    // it waited for its turn never sets it, and neither does one that a fault
    // ended: that one is told to the user.
    const auto task = AsyncTaskManager::Instance().GetTask(task_);
    const auto state = task ? task->GetState() : cyxwiz::TaskState::Failed;
    const std::lock_guard<std::mutex> lock(work.mutex);
    progress_ = work.progress;
    if (work.done) {
        outcome = std::move(work.outcome);
        return true;
    }
    if (state == cyxwiz::TaskState::Pending || state == cyxwiz::TaskState::Running) return false;
    if (state != cyxwiz::TaskState::Cancelled && !cancelling_) failure_ = {hub::Problem::Other, view::kNoResult, {}};
    return true;
}

void HubSourceSession::Forget() {
    phase_ = Phase::Ask;
    cancelling_ = false;
    progress_ = {};
    failure_ = {};
    listing_.reset();
    list_.reset();
    // clear() would keep the room of a long list
    std::vector<view::FileRow>().swap(rows_);
    std::vector<bool>().swap(ticked_);
    all_ticked_ = false;
    choice_ = view::Choice();
    wanted_.reset();
    again_ = false;
    asking_ = false;
    over_limit_.clear();
    parts_.clear();
    earlier_.reset();
    download_.reset();
    finished_ = Finished();
    offered_ = false;
}

void HubSourceSession::StartNextOn(const std::string& provider_id) {
    auto& config = cyxwiz::core::EngineConfig::Instance();
    if (config.LastDownloadProvider() == provider_id) return;
    config.SetLastDownloadProvider(provider_id);
    config.Save();
}

bool HubSourceSession::NeedsTheUser() const {
    return Busy() || phase_ == Phase::Done || failure_.Failed() || asking_ || !over_limit_.empty();
}

void HubSourceSession::Poll() {
    // Closing a project cancels its downloads (the tasks are bound to it)
    if ((phase_ != Phase::Ask || HasParts()) && project_.expired()) Forget();
    if (phase_ == Phase::Listing) PollList();
    else if (phase_ == Phase::Downloading) PollDownload();
}

void HubSourceSession::LookAt(hub::Provider provider) {
    if (!Busy()) provider_ = provider;
}

void HubSourceSession::Choose(bool chosen, std::string node_source) {
    chosen_ = chosen;
    chosen_over_ = std::move(node_source);
    if (!chosen && phase_ == Phase::Done) offered_ = true;
}

void HubSourceSession::ShowFiles(const hub::Source& source) { StartList(source, std::nullopt); }

void HubSourceSession::DownloadAgain(const hub::Source& source, std::string file, fs::path note) {
    StartList(source, Wanted{std::move(file), std::move(note)});
}

void HubSourceSession::StartList(const hub::Source& source, std::optional<Wanted> wanted) {
    if (Busy() || !ProjectManager::Instance().HasActiveProject()) return;
    // Download again may go on from a part that is here: the new list shows it
    std::optional<hub::DownloadOrder> earlier;
    if (!wanted) GiveUpAllBut({});
    else if (parts_.empty()) earlier = std::move(earlier_);
    else if (!project_.expired()) earlier = Order({parts_.begin(), parts_.end()});
    Forget();
    earlier_ = std::move(earlier);
    const auto provider = source.From();
    if (wanted) TypedOf(provider) = hub::TypedName(source);
    // One provider's address typed for the other one goes on there
    else if (provider != provider_) TypedOf(provider) = std::exchange(TypedOf(provider_), std::string());
    provider_ = held_of_ = provider;
    project_ = ProjectManager::Instance().GetSessionToken();
    StartNextOn(hub::ProviderId(provider));

    wanted_ = std::move(wanted);
    auto work = std::make_shared<Work<Listed>>();
    listing_ = work;
    phase_ = Phase::Listing;
    task_ = AsyncTaskManager::Instance().RunAsync(
        view::ListTaskName(source),
        [work, source, again = wanted_, datasets = DatasetsFolder()](cyxwiz::LambdaTask& task) {
            Listed listed;
            std::optional<hub::FileList> noted;
            const auto note = again && !again->note.empty() ? hub::ReadOrigin(again->note) : std::nullopt;
            if (note && again->IsFolder()) {
                for (const auto& entry : note->files)
                    if (entry.first.starts_with(again->file)) listed.had.insert(entry.first);
            } else if (note) {
                noted = hub::NotedFile(source, *note, again->file);
            }
            auto list = noted ? std::move(*noted)
                              : hub::ListFiles(source, cyxwiz::core::SystemCredentialStore(), hub::NetworkSender(),
                                               [&](const hub::JobProgress& now) {
                                                   const std::lock_guard<std::mutex> lock(work->mutex);
                                                   work->progress = now;
                                                   return !task.ShouldStop();
                                               });
            const auto failure = list.failure.message;
            listed.rows = view::BuildRows(list.listing, PluginFormats());
            if (list.Ok()) listed.parts = hub::PartsOf(list, datasets);
            listed.list = std::make_shared<const hub::FileList>(std::move(list));
            {
                const std::lock_guard<std::mutex> lock(work->mutex);
                work->outcome = std::move(listed);
                work->done = true;
            }
            if (!failure.empty()) task.MarkFailed(failure);
        },
        nullptr, nullptr, project_);
}

void HubSourceSession::PollList() {
    const auto work = listing_;  // it stays alive until its lock is released
    std::optional<Listed> listed;
    if (!HasEnded(*work, listed)) return;
    listing_.reset();
    cancelling_ = false;
    if (!listed || !listed->list->Ok()) {
        if (listed) failure_ = listed->list->failure;
        wanted_.reset();
        phase_ = Phase::Ask;
        return;
    }
    list_ = std::move(listed->list);
    rows_ = std::move(listed->rows);
    auto found = Order({listed->parts.begin(), listed->parts.end()});
    LeaveToOthers(found);
    parts_ = std::set<size_t>(found.chosen.begin(), found.chosen.end());
    GiveUpEarlier();
    ticked_.assign(rows_.size(), false);
    folder_ = cyxwiz::PathText(
        (DatasetsFolder().filename() / hub::DownloadFolder(list_->source, list_->listing)).make_preferred());
    disk_time_ = {};
    phase_ = Phase::Files;

    if (wanted_) {
        const Wanted wanted = std::move(*wanted_);
        wanted_.reset();
        TickWanted(wanted, listed->had);
    } else if (rows_.size() == 1) {
        Tick(0, true);
    }
}

void HubSourceSession::TickWanted(const Wanted& wanted, const std::set<std::string>& had) {
    const bool folder = wanted.IsFolder();
    size_t found = 0;
    for (size_t i = 0; i < rows_.size(); ++i) {
        const auto as = rows_[i].as;
        const auto& path = list_->listing.files[i].path;
        const bool media = as == view::Reading::Image || as == view::Reading::Audio;
        const bool same = !folder       ? path == wanted.file
                          : had.empty() ? media && path.starts_with(wanted.file)
                                        : had.contains(path);
        if (!same || as == view::Reading::None) continue;
        ticked_[i] = true;
        ++found;
    }
    TicksChanged();
    again_ = found > 0;
    const size_t all = folder ? had.size() : 1;
    if (found > 0 && found == all) {
        Download(false);
    } else if (found < all || found == 0) {
        failure_ = {hub::Problem::NotFound, view::kNotAllThere, {}};
    }
}

void HubSourceSession::ChangeAddress() {
    if (Busy()) return;
    GiveUpAllBut({});
    Forget();
}

hub::DownloadOrder HubSourceSession::Order(std::vector<size_t> chosen) const {
    hub::DownloadOrder order;
    order.list = list_;
    order.chosen = std::move(chosen);
    order.datasets_folder = DatasetsFolder();
    return order;
}

void HubSourceSession::GiveUpEarlier() {
    if (!earlier_) return;
    auto order = std::move(*earlier_);
    earlier_.reset();
    LeaveOut(order, Order({parts_.begin(), parts_.end()}));
    GiveUp(std::move(order));
}

void HubSourceSession::GiveUp(hub::DownloadOrder order) const {
    LeaveToOthers(order);
    hub::GiveUp(order);
}

void HubSourceSession::LeaveToOthers(hub::DownloadOrder& order) const {
    for (const auto* other : live_) {
        if (other == this || other->project_.expired()) continue;
        LeaveOut(order, other->Order({other->parts_.begin(), other->parts_.end()}));
        // It may have stopped by now, while no dialog was open to see it
        if (other->phase_ == Phase::Downloading) LeaveOut(order, other->Order(other->choice_.places));
        if (other->earlier_) LeaveOut(order, *other->earlier_);
    }
}

void HubSourceSession::GiveUpAllBut(const std::vector<size_t>& chosen) {
    if (project_.expired()) return;  // another project's folder is the one open now
    if (earlier_) GiveUp(*std::exchange(earlier_, std::nullopt));
    std::vector<size_t> given_up;
    for (const size_t place : parts_)
        if (!std::binary_search(chosen.begin(), chosen.end(), place)) given_up.push_back(place);
    if (given_up.empty()) return;
    for (const size_t place : given_up) parts_.erase(place);
    GiveUp(Order(std::move(given_up)));
}

void HubSourceSession::Tick(size_t place, bool on) {
    if (phase_ != Phase::Files || place >= rows_.size() || rows_[place].as == view::Reading::None) return;
    ticked_[place] = on;
    TicksChanged();
}

void HubSourceSession::TickAll(bool on) {
    if (phase_ != Phase::Files) return;
    for (size_t i = 0; i < rows_.size(); ++i) ticked_[i] = on && view::IsData(rows_[i].as);
    TicksChanged();
}

void HubSourceSession::TicksChanged() {
    choice_ = view::Choose(list_->listing, rows_, ticked_);
    bool any = false;
    all_ticked_ = true;
    for (size_t i = 0; i < rows_.size(); ++i) {
        if (!view::IsData(rows_[i].as)) continue;
        any = true;
        all_ticked_ = all_ticked_ && ticked_[i];
    }
    all_ticked_ = all_ticked_ && any;
    again_ = false;
    // What was said about another choice
    NotNow();
    failure_ = {};
}

void HubSourceSession::NotNow() {
    asking_ = false;
    over_limit_.clear();
}

view::FilesInput HubSourceSession::FilesInput() {
    // Two questions to the disk of the open project, on this thread: they read
    // no file, and are asked once in kAskDiskEvery while the list is shown
    if (Clock::now() - disk_time_ >= kAskDiskEvery) {
        disk_time_ = Clock::now();
        std::error_code error;
        const auto disk = fs::space(cyxwiz::PathFromText(ProjectManager::Instance().GetProjectRoot()), error);
        free_bytes_.reset();
        if (!error) free_bytes_ = disk.available;
        some_here_ = fs::is_directory(hub::VersionFolder(*list_, DatasetsFolder()), error);
    }
    view::FilesInput in;
    in.list = list_.get();
    in.choice = &choice_;
    in.folder = folder_;
    in.free_bytes = free_bytes_;
    in.some_here = some_here_;
    in.ask_above_gb = cyxwiz::core::EngineConfig::Instance().DownloadAskAboveGb();
    in.asking = asking_;
    in.over_limit = over_limit_;
    in.failure = failure_;
    return in;
}

void HubSourceSession::Download(bool said_yes) {
    // Nothing is ticked, or the disk has no room: the view says so
    if (phase_ != Phase::Files || !view::BuildFiles(FilesInput()).can_download) return;
    const int limit_gb = cyxwiz::core::EngineConfig::Instance().DownloadAskAboveGb();
    if (!said_yes && view::IsOverLimit(choice_, limit_gb)) {
        asking_ = true;
        return;
    }
    NotNow();
    failure_ = {};
    progress_ = {};
    bytes_per_second_ = 0.0;
    measured_bytes_ = 0;
    measured_time_ = Clock::now();

    GiveUpAllBut(choice_.places);
    auto order = Order(choice_.places);
    order.ask_above_bytes = said_yes ? 0 : view::LimitBytes(limit_gb);
    auto work = std::make_shared<Work<Finished>>();
    download_ = work;
    phase_ = Phase::Downloading;
    task_ = AsyncTaskManager::Instance().RunAsync(
        view::DownloadTaskName(list_->source),
        [work, order](cyxwiz::LambdaTask& task) {
            Clock::time_point reported{};
            Finished finished;
            auto& result = finished.result;
            result = hub::DownloadFiles(
                order, cyxwiz::core::SystemCredentialStore(), hub::NetworkSender(), [&](const hub::JobProgress& now) {
                    {
                        const std::lock_guard<std::mutex> lock(work->mutex);
                        work->progress = now;
                    }
                    if (Clock::now() - reported >= kReportEvery) {
                        reported = Clock::now();
                        view::DownloadInput in;
                        in.source = order.list->source;
                        in.progress = now;
                        const auto shown = view::BuildDownload(in);
                        task.ReportProgress(shown.fraction, shown.wait.empty() ? shown.line : shown.wait);
                    }
                    return !task.ShouldStop();
                });
            // Here, not on the GUI thread: a ZIP can hold a great many files,
            // and after this nobody needs their names
            if (result.Ok()) finished.handed = view::HandOver(result, PluginFormats());
            for (auto& file : result.files) std::vector<std::string>().swap(file.members);
            // The dialog asks this as soon as it has the files: the note, which
            // can be long, is read here and stays in memory
            if (!result.files.empty()) (void)hub::OriginOf(result.files.front().place);
            const auto failure = result.failure.message;
            const bool cancelled = result.cancelled;
            const auto end = view::DownloadTaskEnd(result);
            {
                const std::lock_guard<std::mutex> lock(work->mutex);
                work->outcome = std::move(finished);
                work->done = true;
            }
            if (!failure.empty()) task.MarkFailed(failure);
            else if (!cancelled) task.MarkCompleted(end);
        },
        nullptr, nullptr, project_);
}

void HubSourceSession::PollDownload() {
    const auto work = download_;
    std::optional<Finished> finished;
    if (!HasEnded(*work, finished)) {
        MeasureSpeed();
        return;
    }
    download_.reset();
    cancelling_ = false;
    phase_ = Phase::Files;
    disk_time_ = {};
    if (!finished) return;
    const auto& result = finished->result;
    // What was a part and has arrived is none any more
    for (const auto& file : result.files)
        if (!file.was_here)
            std::erase_if(parts_, [&](size_t place) { return list_->listing.files[place].path == file.path; });
    if (result.stopped_at) parts_.insert(*result.stopped_at);
    if (result.cancelled) return;
    if (!result.Ok()) {
        failure_ = result.failure;
        over_limit_ = result.over_limit;
        return;
    }
    finished_ = std::move(*finished);
    offered_ = !chosen_;
    phase_ = Phase::Done;
}

void HubSourceSession::MeasureSpeed() {
    const auto now = Clock::now();
    const bool receiving = progress_.step == hub::Step::Download && progress_.wait_seconds == 0;
    if (receiving && now - measured_time_ < kMeasureEvery) return;
    if (receiving && progress_.bytes_done >= measured_bytes_) {
        const double seconds = std::chrono::duration<double>(now - measured_time_).count();
        const double measured = static_cast<double>(progress_.bytes_done - measured_bytes_) / seconds;
        // A steady number: a new measure moves it by a third
        bytes_per_second_ = bytes_per_second_ > 0.0 ? bytes_per_second_ + (measured - bytes_per_second_) / 3.0 : measured;
    } else {
        bytes_per_second_ = 0.0;
    }
    measured_time_ = now;
    measured_bytes_ = progress_.bytes_done;
}

void HubSourceSession::Cancel() {
    if (!Busy() || cancelling_) return;
    cancelling_ = true;
    AsyncTaskManager::Instance().Cancel(task_);
}

void HubSourceSession::Taken() {
    if (phase_ != Phase::Done) return;
    Forget();
    chosen_ = false;
}

}  // namespace gui
