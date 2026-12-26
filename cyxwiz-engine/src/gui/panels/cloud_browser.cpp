#include "cloud_browser.h"

#include "../../auth/auth_client.h"
#include "../../core/async_task_manager.h"
#include "../../core/cloud_connection.h"
#include "../../core/engine_config.h"
#include "../../network/datastream_client.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <ctime>
#include <utility>

namespace gui {

namespace view = cyxwiz::cloud_datasets_view;

namespace {

constexpr int kPage = 100;       // the gateway's own page size
constexpr size_t kMaxRows = 5000;

}  // namespace

CloudBrowserPanel::CloudBrowserPanel()
    : Panel("Cloud Browser", true),
      calls_(std::make_shared<network::CallCanceller>()),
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
    calls_->Cancel();
    if (dialog_.verify_calls) dialog_.verify_calls->Cancel();
    cyxwiz::AsyncTaskManager::Instance().CancelOwnedBy(session_);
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
    calls_->Cancel();
    calls_ = std::make_shared<network::CallCanceller>();
    cyxwiz::AsyncTaskManager::Instance().CancelOwnedBy(session_);
    session_ = std::make_shared<const char>();
    running_ = 0;
    connected_ = connect_failed_ = false;
    mine_.clear();
    public_.clear();
    own_ids_.clear();
    storage_ = {};
    mine_result_ = public_result_ = {};
    mine_loaded_ = public_loaded_ = false;
    mine_number_ = public_number_ = listings_->load();
    rows_changed_ = true;
    selected_id_.clear();
    reported_.clear();
    Say({});
    CloseDialog();
}

// ---- Calls

void CloudBrowserPanel::Start(Job job) {
    ++running_;
    Cloud cloud{client_, calls_, listings_, find_user_};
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
    for (int offset = 0; offset == 0 || (offset < total && answer.datasets.size() < kMaxRows); offset += kPage) {
        std::vector<network::CloudDatasetInfo> page;
        answer.result = cloud.client->ListDatasets(page, kPage, offset, true, &answer.storage, &total, cloud.calls.get());
        if (!answer.result) return answer;
        if (page.empty()) break;
        for (auto& dataset : page)
            if (seen.insert(dataset.id).second) answer.datasets.push_back(std::move(dataset));
    }
    if (static_cast<size_t>(std::max(total, 0)) > answer.datasets.size())
        spdlog::warn("Cloud Browser: showing {} of {} datasets", answer.datasets.size(), total);
    return answer;
}

CloudBrowserPanel::PublicAnswer CloudBrowserPanel::FetchPublic(const Cloud& cloud) {
    PublicAnswer answer;
    answer.number = ++*cloud.listings;
    answer.result = cloud.client->ListPublicDatasets(answer.datasets, {}, cloud.calls.get());
    return answer;
}

void CloudBrowserPanel::RefreshMine() {
    Start([this](const Cloud& cloud) -> Apply {
        return [this, answer = FetchMine(cloud)]() mutable { Take(std::move(answer)); };
    });
}

void CloudBrowserPanel::RefreshPublic() {
    Start([this](const Cloud& cloud) -> Apply {
        return [this, answer = FetchPublic(cloud)]() mutable { Take(std::move(answer)); };
    });
}

void CloudBrowserPanel::Take(MineAnswer answer) {
    if (answer.number <= mine_number_) return;
    mine_number_ = answer.number;
    mine_result_ = std::move(answer.result);
    if (!mine_result_) {
        // The rows that are there stay, with a word that they may be old.
        if (!mine_.empty()) Say("Your datasets could not be refreshed. " + view::Sentence(mine_result_), true);
        return;
    }
    mine_ = std::move(answer.datasets);
    storage_ = answer.storage;
    mine_loaded_ = true;
    own_ids_.clear();
    for (const auto& dataset : mine_)
        if (dataset.owned) own_ids_.insert(dataset.id);
    rows_changed_ = true;
}

void CloudBrowserPanel::Take(PublicAnswer answer) {
    if (answer.number <= public_number_) return;
    public_number_ = answer.number;
    public_result_ = std::move(answer.result);
    if (!public_result_) {
        if (!public_.empty())
            Say("The public datasets could not be refreshed. " + view::Sentence(public_result_), true);
        return;
    }
    public_ = std::move(answer.datasets);
    public_loaded_ = true;
    rows_changed_ = true;
}

// ---- Actions

void CloudBrowserPanel::Say(std::string text, bool bad) {
    notice_ = std::move(text);
    notice_bad_ = bad;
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

size_t CloudBrowserPanel::SharesNow() const {
    // The list arrives after the dialog opened; until then the row's count.
    return std::max(dialog_.shares.size(), static_cast<size_t>(std::max(dialog_.dataset.share_count, 0)));
}

void CloudBrowserPanel::Finish(uint64_t dialog, Outcome outcome) {
    if (outcome.mine) Take(std::move(*outcome.mine));
    if (outcome.publics) Take(std::move(*outcome.publics));
    const bool open = IsOpen(dialog);
    if (open) dialog_.busy = false;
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
        const auto result = cloud.client->GetDatasetInfo(id, info, files, cloud.calls.get());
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
        network::CloudDatasetInfo info;
        std::vector<network::CloudFileInfo> files;
        const auto result = cloud.client->GetDatasetInfo(id, info, files, cloud.calls.get());
        return [this, serial, result, info = std::move(info), files = std::move(files)]() mutable {
            if (!IsOpen(serial)) return;
            dialog_.busy = false;
            if (!result) {
                dialog_.error = view::Sentence(result);
                return;
            }
            dialog_.dataset = std::move(info);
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
    Start([this, id = dataset.id, name = dataset.name, serial = dialog_.serial,
           calls = dialog_.verify_calls](const Cloud& cloud) -> Apply {
        network::DatasetVerificationResult checked;
        // Fully: without it the gateway says that the files are valid without looking.
        const auto result = cloud.client->VerifyDataset(id, checked, true, true, calls.get());
        return [this, serial, result, name, checked = std::move(checked)] {
            if (!IsOpen(serial)) return;
            dialog_.busy = false;
            if (result) dialog_.verified = view::MakeVerified(name, checked);
            else dialog_.error = view::Sentence(result);
        };
    });
}

void CloudBrowserPanel::AskWhoCanSee(const network::CloudDatasetInfo& dataset) {
    if (dataset.visibility.empty()) return Say(view::Sentence({network::CloudProblem::Unsupported, {}}), true);
    Say({});
    OpenDialog(DialogKind::Access, dataset);
    dialog_.form = view::FirstForm(dataset);
    if (dataset.share_count == 0) return;
    Start([this, id = dataset.id, serial = dialog_.serial](const Cloud& cloud) -> Apply {
        std::vector<network::DatasetShare> shares;
        const auto result = cloud.client->ListDatasetShares(id, shares, cloud.calls.get());
        return [this, serial, result, shares = std::move(shares)]() mutable {
            if (!IsOpen(serial)) return;
            if (result) dialog_.shares = std::move(shares);
            else dialog_.error = view::Sentence(result);
        };
    });
}

void CloudBrowserPanel::SaveWhoCanSee() {
    const view::AccessView access = view::MakeAccess(dialog_.dataset, dialog_.form, SharesNow(), account_.email);
    if (!access.can_save || dialog_.busy) return;
    dialog_.error.clear();
    const std::string id = dialog_.dataset.id;
    const std::string name = dialog_.dataset.name;
    const std::string email = view::Trimmed(dialog_.form.email);
    if (access.step == view::SaveStep::Nothing) {
        CloseDialog();
        return Say(view::SavedNotice(name, access.step, email));
    }
    dialog_.busy = true;
    Start([this, id, name, email, form = dialog_.form, step = access.step,
           serial = dialog_.serial](const Cloud& cloud) -> Apply {
        network::CallCanceller* calls = cloud.calls.get();
        Outcome outcome;
        outcome.notice = view::SavedNotice(name, step, email);
        switch (step) {
            case view::SaveStep::Nothing: break;
            case view::SaveStep::StopSharing: {
                std::vector<network::DatasetShare> people;
                auto result = cloud.client->ListDatasetShares(id, people, calls);
                for (size_t i = 0; result && i < people.size(); ++i)
                    result = cloud.client->RemoveDatasetShare(id, people[i].id, calls);
                outcome.error = view::Sentence(result);
                break;
            }
            case view::SaveStep::Share: {
                const cyxwiz::auth::UserLookup person = cloud.find_user(email);
                outcome.error = view::LookupSentence(person.status, person.error);
                if (outcome.error.empty())
                    outcome.error =
                        view::Sentence(cloud.client->ShareDataset(id, person.id, view::Permissions(form), email, calls));
                break;
            }
            case view::SaveStep::Publish: {
                network::CloudDatasetInfo now;
                const auto result = cloud.client->PublishDataset(id, view::Trimmed(form.about), form.license,
                                                                 form.rights, now, calls);
                outcome.error = view::Sentence(result);
                if (result) {
                    outcome.notice = view::PublishedNotice(now, std::time(nullptr));
                    outcome.publics = FetchPublic(cloud);
                }
                break;
            }
        }
        // Also after a failure: some of the people may be gone already.
        outcome.mine = FetchMine(cloud);
        return [this, serial, outcome = std::move(outcome)]() mutable { Finish(serial, std::move(outcome)); };
    });
}

void CloudBrowserPanel::StopSharing(const network::DatasetShare& share) {
    if (dialog_.busy) return;
    dialog_.busy = true;
    dialog_.error.clear();
    Start([this, share, id = dialog_.dataset.id, name = dialog_.dataset.name,
           serial = dialog_.serial](const Cloud& cloud) -> Apply {
        const auto result = cloud.client->RemoveDatasetShare(id, share.id, cloud.calls.get());
        std::vector<network::DatasetShare> left;
        const auto listed = cloud.client->ListDatasetShares(id, left, cloud.calls.get());
        return [this, serial, result, listed, name, share, left = std::move(left),
                mine = FetchMine(cloud)]() mutable {
            Take(std::move(mine));
            if (IsOpen(serial)) {
                dialog_.busy = false;
                dialog_.error = view::Sentence(result);
                if (listed) {
                    dialog_.dataset.share_count = static_cast<int32_t>(left.size());
                    dialog_.shares = std::move(left);
                }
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
        const auto result = cloud.client->UnpublishDataset(id, now, cloud.calls.get());
        Outcome outcome;
        outcome.error = view::Sentence(result);
        if (result) outcome.notice = view::PrivateAgainNotice(now);
        outcome.mine = FetchMine(cloud);
        outcome.publics = FetchPublic(cloud);
        return [this, outcome = std::move(outcome)]() mutable { Finish(0, std::move(outcome)); };
    });
}

void CloudBrowserPanel::AskRemove(const network::CloudDatasetInfo& dataset) {
    Say({});
    // What a deletion does depends on the gateway's clock, and the list may be old.
    Start([this, id = dataset.id](const Cloud& cloud) -> Apply {
        network::CloudDatasetInfo now;
        std::vector<network::CloudFileInfo> files;
        const auto result = cloud.client->GetDatasetInfo(id, now, files, cloud.calls.get());
        return [this, result, now = std::move(now)] {
            if (!result) return Say(view::Sentence(result), true);
            if (dialog_.kind != DialogKind::None && !dialog_.close) return;  // another one was opened meanwhile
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
        const auto result = cloud.client->DeleteDataset(dataset.id, still_public, cloud.calls.get());
        Outcome outcome;
        outcome.error = view::Sentence(result);
        outcome.notice = view::RemovedNotice(dataset, still_public);
        outcome.mine = FetchMine(cloud);
        outcome.publics = FetchPublic(cloud);
        return [this, outcome = std::move(outcome)]() mutable { Finish(0, std::move(outcome)); };
    });
}

void CloudBrowserPanel::Report(const std::string& id, const std::string& name) {
    Say({});
    reported_.insert(id);  // one click, one report
    Start([this, id, name](const Cloud& cloud) -> Apply {
        const auto result = cloud.client->ReportDataset(id, {}, cloud.calls.get());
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
    return state;
}

} // namespace gui
