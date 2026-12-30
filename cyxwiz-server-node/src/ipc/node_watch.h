// node_watch.h - what the window knows of its node, and how it asks for more. No
// call waits: each question goes on beside the frames, and a later frame takes its
// answer in. So neither a slow node nor a slow server ever holds the window up.
#pragma once

#include "core/node_window_presentation.h"
#include "daemon.grpc.pb.h"

#include <grpcpp/grpcpp.h>

#include <chrono>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace cyxwiz::servernode::ipc {

// Used by one thread, the one that draws.
class NodeWatch {
public:
    using Methods = cyxwiz::daemon::DaemonService::StubInterface::async_interface;

    struct Start {
        std::string address = "localhost:50054";
        // Called from other threads when an answer is there, so that a window that sleeps wakes up
        std::function<void()> wake;
        // Starts the node of this machine; throws std::runtime_error with a sentence. Null: the
        // node at that address is not this machine's to start.
        std::function<void()> start_node;
        // Whether that one starts by itself; can take a moment
        std::function<core::StartEntry::When()> starts;
        // How long a start and a stop may take. A slow disk and a first look for the devices take
        // their time, and a node that stops answers until its jobs have their checkpoints and its
        // file is written.
        std::chrono::milliseconds start_limit = std::chrono::seconds(120), stop_limit = std::chrono::seconds(300);
    };
    explicit NodeWatch(Start start);
    ~NodeWatch();  // lets go of every question at once
    NodeWatch(const NodeWatch&) = delete;
    NodeWatch& operator=(const NodeWatch&) = delete;

    // What the page on the screen shows; the rest is not asked for
    enum class Jobs { None, Last, All };
    struct Needs {
        bool visible = true;  // false: the window is minimised, and nothing is asked
        bool focused = true;  // false: its owner works in another one, and everything is asked more rarely
        bool devices = false;
        Jobs jobs = Jobs::None;
        bool models = false;
    };
    // Once a frame: takes in what came, and asks for what is due
    void Update(const Needs& needs);

    const core::NodeAnswers& Answers() const { return answers_; }
    bool Runs() const { return answers_.node == core::NodeAnswers::Node::Answers; }
    // How often the node came to answer: another number is a node that may be another one
    int Meetings() const { return meetings_; }
    // Looks again whether the node starts by itself; Answers() has it soon
    void LookHowItStarts();
    // Something changed: what is shown is asked for again
    void AskAll() { status_.next = devices_.next = jobs_.next = models_.next = {}; }

    // What a button of the window asks the node for. Its end is in Answers().
    void Do(core::NodeAction action);

    // ---- The sign-in. The node does it; the window shows what the node says.
    const core::SignInNow& SignIn() const { return sign_in_; }
    void SignInWithCode();
    void SignInWithPassword(const std::string& email, const std::string& password);
    void ShowPasswordFields(bool shown);
    void CancelSignIn();
    void SignOut(std::function<void()> then = {});
    // The page to open, once for each code; empty: none
    std::string TakePageToOpen() { return std::exchange(page_to_open_, {}); }
    // True once after a sign-in that went well
    bool TakeSignedIn() { return std::exchange(signed_in_, false); }

    // ---- Its settings. `change` gets them as they are now.
    struct Saved {
        std::string refusal;   // why they were not saved, or why nobody knows; empty: they are
        std::string problem{};  // they are, and this does not work with them yet
        bool restart = false;  // some count from the node's next start
    };
    void ChangeSettings(std::function<void(cyxwiz::daemon::SetConfigRequest&)> change, std::function<void(const Saved&)> then);
    void Restart();

    // ---- Any other question of a page. `then` runs in a later Update.
    template <typename Request, typename Response>
    void Ask(void (Methods::*method)(grpc::ClientContext*, const Request*, Response*, std::function<void(grpc::Status)>),
             Request request, std::chrono::seconds limit,
             std::type_identity_t<std::function<void(const grpc::Status&, const Response&)>> then) {
        struct Unary final : Question {
            Request request;
            Response response;
        };
        auto question = std::make_shared<Unary>();
        question->request = std::move(request);
        question->context.set_deadline(std::chrono::system_clock::now() + limit);
        Open(question);
        (stub_->async()->*method)(
            &question->context, &question->request, &question->response,
            [this, question, then = std::move(then)](grpc::Status status) {
                Close(question.get(), [question, then, status = std::move(status)] { then(status, question->response); });
            });
    }
    // Why a question has no answer, for the owner; empty: it has one
    static std::string WhyNot(const grpc::Status& status);

private:
    using Clock = std::chrono::steady_clock;
    struct Question {
        virtual ~Question() = default;
        grpc::ClientContext context;
    };
    struct CodeQuestion;
    struct Due {
        bool asked = false;
        Clock::time_point next{};
    };

    void Open(std::shared_ptr<Question> question);
    void Close(const Question* question, std::function<void()> then);
    void Later(std::function<void()> then);
    void AskStatus();
    void AskDevices();
    void AskJobs(Jobs which);
    void AskModels();
    void Begin(core::NodeAction action);
    void End(std::string refusal);
    void EndWhatTookTooLong();
    void StartNode();
    void StopNode();
    void ReadCode(int number, const cyxwiz::daemon::SignInWithCodeUpdate& update);

    Start start_;
    std::shared_ptr<grpc::Channel> channel_;
    std::unique_ptr<cyxwiz::daemon::DaemonService::Stub> stub_;

    std::mutex mutex_;  // of the next three
    std::condition_variable closed_;
    std::vector<std::shared_ptr<Question>> open_;
    std::vector<std::function<void()>> answered_;

    core::NodeAnswers answers_;
    int meetings_ = 0;
    Due status_, devices_, jobs_, models_;
    int done_at_ = 0;       // the status question whose answer ends `doing`; 0: not yet
    int status_asked_ = 0;  // how many
    Jobs jobs_asked_ = Jobs::None;  // the last time
    Clock::time_point status_asked_at_{};  // the status that the node last gave
    Clock::time_point start_until_{};    // of a start; none: there is none, or it still goes on
    Clock::time_point restart_until_{};  // while it is `restarting`
    Clock::time_point stop_until_{};     // while it is `stopping`
    std::thread starting_, looking_;
    bool looks_ = false;  // `looking_` is not done yet

    core::SignInNow sign_in_;
    std::shared_ptr<CodeQuestion> code_;
    int code_number_ = 0;  // of the newest sign-in; what an older one still says does not count
    std::string page_to_open_;
    bool signed_in_ = false;
};

}  // namespace cyxwiz::servernode::ipc
