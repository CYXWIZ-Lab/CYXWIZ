#pragma once

#include "../panel.h"
#include "../../core/cloud_datasets_presentation.h"
#include "../../network/cloud_dataset_types.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace network {
class CallCanceller;
class DataStreamClient;
}
namespace cyxwiz::auth {
struct UserLookup;
}

namespace gui {

/**
 * The Cloud Browser: "Cloud datasets".
 *
 * The account's datasets in CyxCloud, who can see each one, and the datasets
 * other people made public. What it says and what each row offers is decided in
 * core/cloud_datasets_presentation.h; cloud_browser_view.cpp draws it.
 *
 * Every call to CyxCloud and to the account server runs as an AsyncTaskManager
 * task that knows only what it was given; its answer is applied on the GUI
 * thread. The lists therefore belong to the GUI thread, and no lock is held
 * while drawing. What a dialog or a menu acts on is a copy or an id, never a
 * pointer into a list that the next answer replaces.
 */
class CloudBrowserPanel : public cyxwiz::Panel {
public:
    CloudBrowserPanel();
    ~CloudBrowserPanel() override;

    void Render() override;

    // The Engine is closing: ends the calls that change nothing, and every
    // later one. Changes go on until they are done or the panel is gone.
    void EndReads();

    // Use for training: the dataset and its largest trainable file.
    using DatasetSelectedCallback =
        std::function<void(const network::CloudDatasetInfo& dataset, const network::CloudFileInfo& file)>;
    void SetDatasetSelectedCallback(DatasetSelectedCallback callback) { on_dataset_selected_ = std::move(callback); }
    // Called once the panel's own gateway connection is up, so the rest of
    // the Engine (remote jobs with CyxCloud datasets) can use it.
    using ConnectedCallback = std::function<void(network::DataStreamClient*)>;
    void SetConnectedCallback(ConnectedCallback callback) { on_connected_ = std::move(callback); }
    // Opens the Engine's sign-in.
    using SignInCallback = std::function<void()>;
    void SetSignInCallback(SignInCallback callback) { on_sign_in_ = std::move(callback); }

private:
    friend struct CloudBrowserTestAccess;

    // The signed-in account, as the Engine's own sign-in has it.
    struct Account {
        bool signed_in = false;
        std::string id;
        std::string username;
        std::string email;
        std::string token;
    };
    // What a call may use off the GUI thread.
    struct Cloud {
        std::shared_ptr<network::DataStreamClient> client;
        // Each call takes one of the two: whoever cancels the reads leaves
        // alone what the user has asked CyxCloud to do.
        std::shared_ptr<network::CallCanceller> reads;
        std::shared_ptr<network::CallCanceller> changes;
        // Numbers the listings in the order they were asked, so that a slow
        // one never replaces a newer one.
        std::shared_ptr<std::atomic<uint64_t>> listings;
        std::function<cyxwiz::auth::UserLookup(const std::string& email)> find_user;
    };
    using Apply = std::function<void()>;  // runs on the GUI thread
    using Job = std::function<Apply(const Cloud& cloud)>;

    struct MineAnswer {
        uint64_t number = 0;
        network::CloudResult result;
        network::AccountDatasets all;
    };
    struct PublicAnswer {
        std::string search;
        network::CloudResult result;
        std::vector<network::PublicDatasetInfo> datasets;
    };
    // How a change ended, with the account's list as it is after it.
    struct Outcome {
        std::string error;   // empty: it worked
        std::string notice;
        std::optional<MineAnswer> mine;
        bool public_too = false;  // the public list may have changed
        std::optional<std::vector<network::DatasetShare>> shares;  // for the dialog, when it stays open
    };
    static MineAnswer FetchMine(const Cloud& cloud);

    enum class DialogKind { None, Details, Verify, Access, Removal };
    struct Dialog {
        DialogKind kind = DialogKind::None;
        uint64_t serial = 0;   // an answer for an earlier dialog is dropped
        bool ask = false;      // ImGui::OpenPopup is still to be called
        bool close = false;    // closes itself the next time it is drawn
        bool busy = false;
        std::string error;
        network::CloudDatasetInfo dataset;
        // View details
        std::vector<network::CloudFileInfo> files;
        // Verify integrity
        std::optional<cyxwiz::cloud_datasets_view::Verified> verified;
        std::shared_ptr<network::CallCanceller> verify_calls;
        // Who can see it...
        cyxwiz::cloud_datasets_view::AccessForm form;
        std::vector<network::DatasetShare> shares;
        // Delete
        cyxwiz::cloud_datasets_view::Removal removal;
    };

    // Follows the sign-in and the connection; every frame, also when hidden.
    void Update();
    void Connect();
    void Forget();  // another account or server: nothing of the last one stays
    void Start(Job job);

    void RefreshMine();
    void RefreshPublic() { public_due_ = true; }
    // Every frame: sends the public list's next call, a refresh at once and a
    // search after a pause in the typing. One at a time, so an answer is never
    // older than the one before it.
    void AskPublic();
    bool Take(MineAnswer answer);  // false: the rows stay as they were, and notice_ says so
    void Take(PublicAnswer answer);

    // The actions. Each starts from a copy.
    void UseForTraining(const std::string& id, const std::string& name);
    void ShowDetails(const network::CloudDatasetInfo& dataset);
    void Verify(const network::CloudDatasetInfo& dataset);
    void AskWhoCanSee(const network::CloudDatasetInfo& dataset);
    void SaveWhoCanSee();
    void StopSharing(const network::DatasetShare& share);
    void MakePrivateAgain(const network::CloudDatasetInfo& dataset);
    void AskRemove(const network::CloudDatasetInfo& dataset);
    void Remove();
    void Report(const std::string& id, const std::string& name);

    void OpenDialog(DialogKind kind, const network::CloudDatasetInfo& dataset);
    void CloseDialog();   // at the next draw, from outside the dialog
    void DialogClosed();  // ImGui has closed it
    bool AnyOpen() const { return dialog_.kind != DialogKind::None && !dialog_.close; }
    bool IsOpen(uint64_t serial) const { return dialog_.serial == serial && AnyOpen(); }
    // Whether the answer to this question may still open its dialog: the panel was not closed,
    // and nothing else was opened or asked meanwhile.
    bool StillWanted(uint64_t ask) const { return visible_ && ask == asked_ && !AnyOpen(); }
    void Finish(uint64_t dialog, Outcome outcome);
    enum class List { None, Mine, Public };
    // `old`: the text says that this list could not be refreshed, and goes
    // when it is.
    void Say(std::string text, bool bad = false, List old = List::None);

    // cloud_browser_view.cpp
    void DrawToolbar(bool is_public);
    void DrawMine();
    void DrawPublic();
    void DrawInstead(const cyxwiz::cloud_datasets_view::Message& message);
    void DrawRowMenu(const network::CloudDatasetInfo& dataset, const cyxwiz::cloud_datasets_view::Row& row);
    void DrawDialog();
    void DrawRemoval();
    void DrawDetails();
    void DrawVerify();
    void DrawAccess();
    void DrawAccessPerson();
    void DrawAccessEveryone();
    cyxwiz::cloud_datasets_view::ListState StateOf(bool is_public) const;

    // Where the sign-in, the server and the account lookup come from; the
    // Engine's own by default, a fixture's in a test.
    std::function<Account()> account_source_;
    std::function<std::string()> gateway_source_;
    std::function<cyxwiz::auth::UserLookup(const std::string&)> find_user_;

    DatasetSelectedCallback on_dataset_selected_;
    ConnectedCallback on_connected_;
    SignInCallback on_sign_in_;

    Account account_;
    // Created once and reused, because other parts of the Engine keep its address.
    std::shared_ptr<network::DataStreamClient> client_;
    bool connected_ = false;
    bool connect_failed_ = false;
    std::shared_ptr<network::CallCanceller> reads_, changes_;
    std::shared_ptr<std::atomic<uint64_t>> listings_;
    // The tasks of this account on this server belong to it; replacing it
    // drops their answers.
    std::shared_ptr<const char> session_;
    int running_ = 0;

    std::vector<network::CloudDatasetInfo> mine_;
    std::vector<network::PublicDatasetInfo> public_;
    std::unordered_set<std::string> own_ids_;
    size_t mine_left_out_ = 0;
    network::CloudStorage storage_;
    network::CloudResult mine_result_, public_result_;
    bool mine_loaded_ = false, public_loaded_ = false;
    uint64_t mine_number_ = 0;
    uint64_t asked_ = 0;  // the last action that opens a dialog with its answer

    // The search is the same text for both tabs; the gateway does it for
    // public_, which may be a part of all public datasets.
    std::string typed_;  // the search field's text, without blanks around it
    std::chrono::steady_clock::time_point typed_at_;
    std::string public_asked_;     // the search of the last call
    std::string public_answered_;  // the search that public_ is the answer to
    bool public_due_ = false;
    bool public_running_ = false;

    // The rows to draw, as positions in the lists; worked out when a list,
    // the search or a filter changes.
    std::vector<size_t> mine_rows_, public_rows_;
    bool public_details_ = false;  // one of the public rows has a Details button
    bool rows_changed_ = true;

    std::string selected_id_;
    char search_[256] = "";
    cyxwiz::cloud_datasets_view::Filter filter_;
    std::unordered_set<std::string> reported_;
    std::string notice_;
    bool notice_bad_ = false;
    List notice_old_ = List::None;
    bool public_tab_ = false;
    Dialog dialog_;
};

} // namespace gui
