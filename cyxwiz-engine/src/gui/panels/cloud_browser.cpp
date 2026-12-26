#include "cloud_browser.h"

#include "../../auth/auth_client.h"
#include "../../core/async_task_manager.h"
#include "../../core/cloud_connection.h"
#include "../../core/engine_config.h"
#include "../../network/datastream_client.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <ctime>
#include <utility>

namespace gui {

namespace view = cyxwiz::cloud_datasets_view;

namespace {


constexpr size_t kMaxRows = 5000;
constexpr auto kTypingPause = std::chrono::milliseconds(300);

}  // namespace

CloudBrowserPanel::CloudBrowserPanel()
    : Panel("Cloud Browser", true),
      reads_(std::make_shared<network::CallCanceller>()),
      changes_(std::make_shared<network::CallCanceller>()),
      listings_(std::make_shared<std::atomic<uint64_t>>(0)),
      session_(std::make_shared<const char>()) {
    account_source_ = [] {
        auto& auth = cyxwiz::auth::AuthClient::Instance();
        Account account;
        account.signed_in = auth.IsAuthenticated();
        if (!account.signed_in) return account;
        const cyxwiz::auth::UserInfo user = auth.GetUserInfo();
        account.id = user.id;
        account.username = user.username;
        account.email = user.email;
        account.token = auth.GetJwtToken();
        return account;
    };
    gateway_source_ = [] { return cyxwiz::core::EngineConfig::Instance().GetCloudGatewayAddress(); };
    find_user_ = [](const std::string& email) { return cyxwiz::auth::AuthClient::Instance().FindUserByEmail(email); };
}

CloudBrowserPanel::~CloudBrowserPanel() {
    cyxwiz::cloud::ClearClient(client_.get());
    // The running calls end now and their answers are dropped; a task keeps
    // the client for as long as it needs it.
    EndReads();
    changes_->Cancel();
    cyxwiz::AsyncTaskManager::Instance().CancelOwnedBy(session_);
}

void CloudBrowserPanel::EndReads() {
    reads_->Cancel();
    if (dialog_.verify_calls) dialog_.verify_calls->Cancel();
}

// ---- Sign-in and connection

void CloudBrowserPanel::Update() {
    Account account = account_source_();
    const bool other_account = account.signed_in != account_.signed_in || account.id != account_.id;
    // Preferences > Servers changed the server: the main window disconnected the client.
    const bool server_gone = connected_ && !client_->IsConnected();
    const bool new_token = account.token != account_.token;
    if (other_account || server_gone) Forget();
    account_ = std::move(account);
    // The sign-in renews its token in the background; a signed-out Engine
    // must not keep sending the last one.
    if (client_ && (new_token || other_account)) client_->SetAuthToken(account_.token);
    if (visible_ && account_.signed_in && !connected_ && !connect_failed_) {
        Connect();
    } else if (connected_ && new_token) {
        // The last token had run out: ask again with the renewed one.
        if (mine_result_.problem == network::CloudProblem::SignIn) RefreshMine();
        if (public_result_.problem == network::CloudProblem::SignIn) RefreshPublic();
    }
    AskPublic();
}

void CloudBrowserPanel::Connect() {
    if (!client_) client_ = std::make_shared<network::DataStreamClient>();
    // The gateway the server address leads to, or with no server address
    // servers.cloud_gateway / central's host on port 50060.
    const std::string address = gateway_source_();
    if (!client_->Connect(address)) {
        connect_failed_ = true;
        spdlog::warn("Cloud Browser: no connection to the CyxCloud gateway {}: {}", address, client_->GetLastError());
        cyxwiz::cloud::SetLastConnectError(client_->GetLastError());
        return;
    }
    client_->SetAuthToken(account_.token);
    connected_ = true;
    cyxwiz::cloud::SetClient(client_);
    spdlog::info("Cloud Browser: using the CyxCloud gateway {}", address);
    if (on_connected_) on_connected_(client_.get());
    RefreshMine();
    RefreshPublic();
}

void CloudBrowserPanel::Forget() {
    reads_->Cancel();
    changes_->Cancel();
    reads_ = std::make_shared<network::CallCanceller>();
    changes_ = std::make_shared<network::CallCanceller>();
    cyxwiz::AsyncTaskManager::Instance().CancelOwnedBy(session_);
    session_ = std::make_shared<const char>();
    running_ = 0;
    connected_ = connect_failed_ = false;
    mine_.clear();
    public_.clear();
    own_ids_.clear();
    mine_left_out_ = 0;
    storage_ = {};
    mine_result_ = public_result_ = {};
    mine_loaded_ = public_loaded_ = false;
    mine_number_ = listings_->load();
    public_asked_.clear();
    public_answered_.clear();
    public_due_ = public_running_ = false;
    rows_changed_ = true;
    selected_id_.clear();
    reported_.clear();
    Say({});
    CloseDialog();
}

// ---- Calls

void CloudBrowserPanel::Start(Job job) {
    ++running_;
    Cloud cloud{client_, reads_, changes_, listings_, find_user_};
    // Not cancellable from Background Tasks: a deletion or a publication that
    // was sent is answered, and the screen has to say how it ended.
    auto task = std::make_shared<cyxwiz::LambdaTask>(
        "Cloud datasets",
        [this, job = std::move(job), cloud = std::move(cloud),
         session = std::weak_ptr<const void>(session_)](cyxwiz::LambdaTask& running) {
            Apply apply;
            try {
                apply = job(cloud);
            } catch (const std::exception& e) {
                spdlog::error("Cloud Browser: {}", e.what());
                apply = [this] {
                    dialog_.busy = false;
                    Say(view::Sentence({network::CloudProblem::Other, {}}), true);
                };
            }
            running.MarkCompleted();
            // `this` is used only while the session it belongs to is alive.
            cyxwiz::AsyncTaskManager::Instance().PostToMainThread(session, [this, apply = std::move(apply)] {
                --running_;
                if (apply) apply();
            });
        },
        false);
    task->BindOwner(session_);
    cyxwiz::AsyncTaskManager::Instance().Submit(std::move(task));
}

CloudBrowserPanel::MineAnswer CloudBrowserPanel::FetchMine(const Cloud& cloud) {
    MineAnswer answer;
    answer.number = ++*cloud.listings;
    std::unordered_set<std::string> seen;  // a list that changes between two pages repeats a dataset
    int total = 0;
    // One call; an older gateway answers page by page.
    for (int offset = 0; offset == 0 || (offset < total && answer.datasets.size() < kMaxRows);) {
        std::vector<network::CloudDatasetInfo> page;
        answer.result = cloud.client->ListDatasets(page, 0, offset, true, &answer.storage, &total, cloud.reads.get());
        if (!answer.result) return answer;
        if (page.empty()) break;
        offset += static_cast<int>(page.size());
        for (auto& dataset : page)
            if (seen.insert(dataset.id).second) answer.datasets.push_back(std::move(dataset));
    }
    if (answer.datasets.size() > kMaxRows) {
        view::OwnFirst(answer.datasets);  // what others share is cut first
        answer.datasets.resize(kMaxRows);
    }
    const size_t listed = answer.datasets.size();
    if (listed >= kMaxRows && static_cast<size_t>(total) > listed) answer.left_out = static_cast<size_t>(total) - listed;
    return answer;
}

void CloudBrowserPanel::RefreshMine() {
    Start([this](const Cloud& cloud) -> Apply {
        return [this, answer = FetchMine(cloud)]() mutable { Take(std::move(answer)); };
    });
}

void CloudBrowserPanel::AskPublic() {
    const auto now = std::chrono::steady_clock::now();
    if (std::string text = view::Trimmed(search_); text != typed_) {
        typed_ = std::move(text);
        typed_at_ = now;
    }
    const bool search = visible_ && public_tab_ && typed_ != public_asked_ && now - typed_at_ >= kTypingPause;
    if (!connected_ || public_running_ || !(public_due_ || search)) return;
    public_due_ = false;
    public_running_ = true;
    public_asked_ = typed_;
    Start([this, text = typed_](const Cloud& cloud) -> Apply {
        PublicAnswer answer;
        answer.search = text;
        try {
            answer.result = cloud.client->ListPublicDatasets(answer.datasets, text, cloud.reads.get());
        } catch (const std::exception& e) {
            // Answered in every case: the next call waits for it.
            spdlog::error("Cloud Browser: {}", e.what());
            answer.result = {network::CloudProblem::Other, {}};
        }
        return [this, answer = std::move(answer)]() mutable { Take(std::move(answer)); };
    });
}

void CloudBrowserPanel::Take(MineAnswer answer) {
    if (answer.number <= mine_number_) return;
    mine_number_ = answer.number;
    mine_result_ = std::move(answer.result);
    if (!mine_result_) {
        // The rows that are there stay, with a word that they may be old.
        if (!mine_.empty()) Say("Your datasets could not be refreshed. " + view::Sentence(mine_result_), true, List::Mine);
        return;
    }
    mine_ = std::move(answer.datasets);
    mine_left_out_ = answer.left_out;
    storage_ = answer.storage;
    mine_loaded_ = true;
    own_ids_.clear();
    for (const auto& dataset : mine_)
        if (dataset.owned) own_ids_.insert(dataset.id);
    rows_changed_ = true;
    if (notice_old_ == List::Mine) Say({});
}

void CloudBrowserPanel::Take(PublicAnswer answer) {
    public_running_ = false;
    if (public_loaded_ && public_answered_ == typed_ && answer.search != typed_) {
        // The search was taken back meanwhile. The rows for what is typed now
        // are still here, but this call may have been their refresh.
        public_due_ = true;
        return;
    }
    public_result_ = std::move(answer.result);
    if (!public_result_) {
        // What was said about a change stays; a search is what the user does now.
        if (!public_.empty() && (notice_.empty() || answer.search != public_answered_))
            Say("The public datasets could not be refreshed. " + view::Sentence(public_result_), true, List::Public);
        return;
    }
    public_ = std::move(answer.datasets);
    public_answered_ = std::move(answer.search);
    public_loaded_ = true;
    rows_changed_ = true;
    if (notice_old_ == List::Public) Say({});
}

// ---- Actions

void CloudBrowserPanel::Say(std::string text, bool bad, List old) {
    notice_ = std::move(text);
    notice_bad_ = bad;
    notice_old_ = old;
}

void CloudBrowserPanel::OpenDialog(DialogKind kind, const network::CloudDatasetInfo& dataset) {
    const uint64_t serial = dialog_.serial + 1;
    dialog_ = {};
    dialog_.kind = kind;
    dialog_.serial = serial;
    dialog_.ask = true;
    dialog_.dataset = dataset;
}

void CloudBrowserPanel::CloseDialog() {
    if (dialog_.verify_calls) dialog_.verify_calls->Cancel();
    dialog_.close = dialog_.kind != DialogKind::None;
    dialog_.form = {};  // what was typed belongs to the closed dialog
}

void CloudBrowserPanel::DialogClosed() {
    if (dialog_.verify_calls) dialog_.verify_calls->Cancel();
    const uint64_t serial = dialog_.serial;
    dialog_ = {};
    dialog_.serial = serial;
}

void CloudBrowserPanel::Finish(uint64_t dialog, Outcome outcome) {
    if (outcome.mine) Take(std::move(*outcome.mine));
    if (outcome.public_too) RefreshPublic();
    const bool open = IsOpen(dialog);
    if (open) dialog_.busy = false;
    if (open && outcome.shares) dialog_.shares = std::move(*outcome.shares);
    if (!outcome.error.empty()) {
        // Beside what was typed, or on the screen when the dialog is closed.
        if (open) dialog_.error = std::move(outcome.error);
        else Say(std::move(outcome.error), true);
        return;
    }
    if (open) CloseDialog();
    Say(std::move(outcome.notice));
}

void CloudBrowserPanel::UseForTraining(const std::string& id, const std::string& name) {
    Say({});
    Start([this, id, name](const Cloud& cloud) -> Apply {
        network::CloudDatasetInfo info;
        std::vector<network::CloudFileInfo> files;
        const auto result = cloud.client->GetDatasetInfo(id, info, files, cloud.reads.get());
        return [this, result, id, name, files = std::move(files)] {
            if (!result) return Say(view::Sentence(result), true);
            const auto best = view::TrainingFile(files);
            if (!best) return Say(view::NothingToTrainFrom(name), true);
            network::CloudDatasetInfo dataset;
            dataset.id = id;
            dataset.name = name;
            if (on_dataset_selected_) on_dataset_selected_(dataset, files[*best]);
            Say(view::ReadyNotice(name));
        };
    });
}

void CloudBrowserPanel::ShowDetails(const network::CloudDatasetInfo& dataset) {
    Say({});
    OpenDialog(DialogKind::Details, dataset);
    dialog_.busy = true;
    Start([this, id = dataset.id, serial = dialog_.serial](const Cloud& cloud) -> Apply {
        network::CloudDatasetInfo now;
        std::vector<network::CloudFileInfo> files;
        const auto result = cloud.client->GetDatasetInfo(id, now, files, cloud.reads.get());
        return [this, serial, result, now = std::move(now), files = std::move(files)]() mutable {
            if (!IsOpen(serial)) return;
            dialog_.busy = false;
            if (!result) {
                dialog_.error = view::Sentence(result);
                return;
            }
            dialog_.dataset = std::move(now);
            dialog_.files = std::move(files);
        };
    });
}

void CloudBrowserPanel::Verify(const network::CloudDatasetInfo& dataset) {
    Say({});
    OpenDialog(DialogKind::Verify, dataset);
    dialog_.busy = true;
    // Its own canceller: closing the dialog ends the check, which looks at every file.
    dialog_.verify_calls = std::make_shared<network::CallCanceller>();
    Start([this, id = dataset.id, serial = dialog_.serial, calls = dialog_.verify_calls](const Cloud& cloud) -> Apply {
        network::DatasetVerificationResult checked;
        // Fully: without it the gateway says that the files are valid without looking.
        const auto result = cloud.client->VerifyDataset(id, checked, true, true, calls.get());
        return [this, serial, result, checked = std::move(checked)] {
            if (!IsOpen(serial)) return;
            dialog_.busy = false;
            if (result) dialog_.verified = view::MakeVerified(dialog_.dataset, checked);
            else dialog_.error = view::Sentence(result);
        };
    });
}

void CloudBrowserPanel::AskWhoCanSee(const network::CloudDatasetInfo& dataset) {
    if (dataset.visibility.empty()) return Say(view::Sentence({network::CloudProblem::Unsupported, {}}), true);
    Say({});
    // The list may be old: the dataset may have been published or shared from elsewhere.
    Start([this, id = dataset.id](const Cloud& cloud) -> Apply {
        network::CloudDatasetInfo now;
        std::vector<network::CloudFileInfo> files;
        std::vector<network::DatasetShare> shares;
        auto result = cloud.client->GetDatasetInfo(id, now, files, cloud.reads.get());
        if (result) result = cloud.client->ListDatasetShares(id, shares, cloud.reads.get());
        if (!result) return [this, result] { Say(view::Sentence(result), true); };
        if (std::string changed = view::StillPublicNotice(now); !changed.empty()) {
            Outcome outcome{std::move(changed), {}, FetchMine(cloud), true, {}};
            return [this, outcome = std::move(outcome)]() mutable { Finish(0, std::move(outcome)); };
        }
        return [this, now = std::move(now), shares = std::move(shares)]() mutable {
            if (AnyOpen()) return;  // another one was opened meanwhile
            OpenDialog(DialogKind::Access, now);
            dialog_.form = view::FirstForm(now);
            dialog_.shares = std::move(shares);
        };
    });
}

void CloudBrowserPanel::SaveWhoCanSee() {
    const view::AccessView access =
        view::MakeAccess(dialog_.dataset, dialog_.form, dialog_.shares.size(), account_.email);
    if (!access.can_save || dialog_.busy) return;
    dialog_.error.clear();
    dialog_.busy = true;
    Start([this, dataset = dialog_.dataset, form = dialog_.form, step = access.step,
           serial = dialog_.serial](const Cloud& cloud) -> Apply {
        network::CallCanceller* reads = cloud.reads.get();
        network::CallCanceller* changes = cloud.changes.get();
        const std::string& id = dataset.id;
        const std::string email = view::Trimmed(form.email);
        Outcome outcome;
        outcome.notice = view::SavedNotice(dataset.name, step, email);
        switch (step) {
            case view::SaveStep::OnlyMe: {
                std::vector<network::DatasetShare> people;
                // The list is a part of the change: without it nobody is removed.
                auto result = cloud.client->ListDatasetShares(id, people, changes);
                for (size_t i = 0; result && i < people.size(); ++i)
                    result = cloud.client->RemoveDatasetShare(id, people[i].id, changes);
                // It may have been published from elsewhere since the dialog opened.
                network::CloudDatasetInfo now;
                std::vector<network::CloudFileInfo> files;
                if (result) result = cloud.client->GetDatasetInfo(id, now, files, reads);
                outcome.error = result ? view::StillPublicNotice(now) : view::Sentence(result);
                break;
            }
            case view::SaveStep::Share: {
                // Cannot be cancelled, but gives up by itself; the share after it can.
                const cyxwiz::auth::UserLookup person = cloud.find_user(email);
                outcome.error = view::LookupSentence(person.status, person.error);
                if (outcome.error.empty())
                    outcome.error =
                        view::Sentence(cloud.client->ShareDataset(id, person.id, view::Permissions(form), email, changes));
                break;
            }
            case view::SaveStep::Publish: {
                network::CloudDatasetInfo now;
                const auto result = cloud.client->PublishDataset(id, view::Description(form), form.license,
                                                                 form.rights, now, changes);
                outcome.error = view::Sentence(result);
                if (result) outcome.notice = view::PublishedNotice(now, std::time(nullptr));
                break;
            }
        }
        // After a failure too: it may have been done, or a part of it. The
        // dialog is still open then, and shows the people.
        std::vector<network::DatasetShare> left;
        if (!outcome.error.empty() && cloud.client->ListDatasetShares(id, left, reads)) outcome.shares = std::move(left);
        outcome.mine = FetchMine(cloud);
        outcome.public_too = step != view::SaveStep::Share;
        return [this, serial, outcome = std::move(outcome)]() mutable { Finish(serial, std::move(outcome)); };
    });
}

void CloudBrowserPanel::StopSharing(const network::DatasetShare& share) {
    if (dialog_.busy) return;
    dialog_.busy = true;
    dialog_.error.clear();
    Start([this, share, id = dialog_.dataset.id, name = dialog_.dataset.name,
           serial = dialog_.serial](const Cloud& cloud) -> Apply {
        const auto result = cloud.client->RemoveDatasetShare(id, share.id, cloud.changes.get());
        std::vector<network::DatasetShare> left;
        const auto listed = cloud.client->ListDatasetShares(id, left, cloud.reads.get());
        return [this, serial, result, listed, name, share, left = std::move(left),
                mine = FetchMine(cloud)]() mutable {
            Take(std::move(mine));
            if (IsOpen(serial)) {
                dialog_.busy = false;
                dialog_.error = view::Sentence(result);
                if (listed) dialog_.shares = std::move(left);
                else if (result) std::erase_if(dialog_.shares, [&share](const auto& s) { return s.id == share.id; });
            }
            if (result) Say(view::StoppedSharingNotice(name, view::MakeShareRow(share).who));
            else if (!IsOpen(serial)) Say(view::Sentence(result), true);
        };
    });
}

void CloudBrowserPanel::MakePrivateAgain(const network::CloudDatasetInfo& dataset) {
    Say({});
    Start([this, id = dataset.id](const Cloud& cloud) -> Apply {
        network::CloudDatasetInfo now;
        const auto result = cloud.client->UnpublishDataset(id, now, cloud.changes.get());
        Outcome outcome;
        outcome.error = view::Sentence(result);
        if (result) outcome.notice = view::PrivateAgainNotice(now);
        outcome.mine = FetchMine(cloud);
        outcome.public_too = true;
        return [this, outcome = std::move(outcome)]() mutable { Finish(0, std::move(outcome)); };
    });
}

void CloudBrowserPanel::AskRemove(const network::CloudDatasetInfo& dataset) {
    Say({});
    // What a deletion does depends on the gateway's clock, and the list may be old.
    Start([this, id = dataset.id](const Cloud& cloud) -> Apply {
        network::CloudDatasetInfo now;
        std::vector<network::CloudFileInfo> files;
        const auto result = cloud.client->GetDatasetInfo(id, now, files, cloud.reads.get());
        return [this, result, now = std::move(now)] {
            if (!result) return Say(view::Sentence(result), true);
            if (AnyOpen()) return;  // another one was opened meanwhile
            OpenDialog(DialogKind::Removal, now);
            dialog_.removal = view::MakeRemoval(now, storage_.limit_bytes);
        };
    });
}

void CloudBrowserPanel::Remove() {
    const network::CloudDatasetInfo dataset = dialog_.dataset;
    CloseDialog();
    Start([this, dataset](const Cloud& cloud) -> Apply {
        bool still_public = false;
        const auto result = cloud.client->DeleteDataset(dataset.id, still_public, cloud.changes.get());
        Outcome outcome;
        outcome.error = view::Sentence(result);
        outcome.notice = view::RemovedNotice(dataset, still_public);
        outcome.mine = FetchMine(cloud);
        outcome.public_too = true;
        return [this, outcome = std::move(outcome)]() mutable { Finish(0, std::move(outcome)); };
    });
}

void CloudBrowserPanel::Report(const std::string& id, const std::string& name) {
    Say({});
    reported_.insert(id);  // one click, one report
    Start([this, id, name](const Cloud& cloud) -> Apply {
        const auto result = cloud.client->ReportDataset(id, {}, cloud.changes.get());
        return [this, result, id, name] {
            if (result) return Say(view::ReportedNotice(name));
            reported_.erase(id);
            Say(view::Sentence(result), true);
        };
    });
}

view::ListState CloudBrowserPanel::StateOf(bool is_public) const {
    view::ListState state;
    state.is_public = is_public;
    state.signed_in = account_.signed_in;
    state.connected = connected_;
    state.loaded = is_public ? public_loaded_ : mine_loaded_;
    state.last = is_public ? public_result_ : mine_result_;
    state.total = is_public ? public_.size() : mine_.size();
    state.shown = is_public ? public_rows_.size() : mine_rows_.size();
    state.searched = !typed_.empty();
    state.answered = !is_public || public_answered_ == typed_;
    return state;
}

} // namespace gui
