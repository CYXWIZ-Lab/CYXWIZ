#include "ipc/node_watch.h"

#include "core/grpc_listen.h"
#include "ipc/job_messages.h"
#include "ipc/node_channel.h"

#include <algorithm>
#include <ctime>
#include <stdexcept>
#include <utility>

namespace cyxwiz::servernode::ipc {

namespace pb = cyxwiz::daemon;
using core::NodeAction;
using core::NodeAnswers;
using namespace std::chrono_literals;

namespace {

constexpr auto kStatusLimit = 3s;
constexpr auto kListLimit = 5s;
// A list that did not come is not asked for again at once
constexpr auto kAfterFailure = 5s;
// Between two questions, besides their usual time, while the owner works in another window
constexpr auto kMoreRarely = 4s;
// The newest that the overview can show: whatever runs, and the last ones that ended
constexpr int kJobs = 20;

template <typename Response>
std::string Refusal(const grpc::Status& status, const Response& response) {
    if (!status.ok()) return NodeWatch::WhyNot(status);
    if (response.success()) return {};
    return response.error_message().empty() ? "The node did not do it, and did not say why." : response.error_message();
}

// Why a list did not come. That none runs any more is what the next status says.
std::string NotGiven(const grpc::Status& status) {
    return status.error_code() == grpc::StatusCode::UNAVAILABLE ? "" : NodeWatch::WhyNot(status);
}

}  // namespace

// Reads the steps of a sign-in with a code
struct NodeWatch::CodeQuestion final : Question, grpc::ClientReadReactor<pb::SignInWithCodeUpdate> {
    CodeQuestion(NodeWatch& watch, int number) : watch(watch), number(number) {}

    void OnReadDone(bool ok) override {
        if (!ok) return;
        watch.Later([&watch = watch, number = number, update = update] { watch.ReadCode(number, update); });
        StartRead(&update);
    }
    void OnDone(const grpc::Status& status) override {
        watch.Close(this, [&watch = watch, number = number, status] {
            if (number != watch.code_number_) return;
            watch.code_.reset();
            if (!watch.sign_in_.asked && watch.sign_in_.code.empty()) return;  // it said its end
            watch.sign_in_.asked = false;
            watch.sign_in_.code.clear();
            watch.sign_in_.problem = status.ok() ? "Not signed in." : WhyNot(status);
        });
    }

    NodeWatch& watch;
    const int number;
    pb::SignInWithCodeRequest request;
    pb::SignInWithCodeUpdate update;
};

NodeWatch::NodeWatch(Start start)
    : start_(std::move(start)),
      channel_(ChannelToNode(start_.address)),
      stub_(pb::DaemonService::NewStub(channel_)) {
    answers_.startable = start_.start_node != nullptr;
    // The way to the node is not encrypted, so that a password only goes to this machine's
    sign_in_.password_allowed = core::OnlyThisMachine(start_.address);
}

NodeWatch::~NodeWatch() {
    if (starting_.joinable()) starting_.join();
    if (looking_.joinable()) looking_.join();
    std::unique_lock<std::mutex> lock(mutex_);
    for (const auto& question : open_) question->context.TryCancel();
    closed_.wait(lock, [this] { return open_.empty(); });
}

void NodeWatch::Open(std::shared_ptr<Question> question) {
    std::lock_guard<std::mutex> lock(mutex_);
    open_.push_back(std::move(question));
}

// Nothing of this class is touched after the lock: the destructor waits for it
void NodeWatch::Close(const Question* question, std::function<void()> then) {
    std::lock_guard<std::mutex> lock(mutex_);
    answered_.push_back(std::move(then));
    std::erase_if(open_, [&](const auto& one) { return one.get() == question; });
    if (start_.wake) start_.wake();
    closed_.notify_all();
}

void NodeWatch::Later(std::function<void()> then) {
    std::lock_guard<std::mutex> lock(mutex_);
    answered_.push_back(std::move(then));
    if (start_.wake) start_.wake();
}

std::string NodeWatch::WhyNot(const grpc::Status& status) {
    switch (status.error_code()) {
        case grpc::StatusCode::OK: return {};
        case grpc::StatusCode::UNAVAILABLE: return "The node is not running.";
        case grpc::StatusCode::DEADLINE_EXCEEDED: return "The node did not answer in time.";
        case grpc::StatusCode::UNIMPLEMENTED:
            return "The node that runs here is older than this window. Restart it after the update.";
        default: return status.error_message().empty() ? "The node could not answer." : status.error_message();
    }
}

void NodeWatch::Update(const Needs& needs) {
    std::vector<std::function<void()>> answered;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        answered.swap(answered_);
    }
    for (const auto& take_in : answered) take_in();

    if (!needs.visible) return;
    const auto now = needs.focused ? Clock::now() : Clock::now() - kMoreRarely;
    const auto due = [&](const Due& question) { return !question.asked && now >= question.next; };
    if (due(status_)) AskStatus();
    if (!Runs()) return;
    if (needs.devices && due(devices_)) AskDevices();
    if (needs.jobs == Jobs::All && jobs_asked_ == Jobs::Last) jobs_.next = {};
    if (needs.jobs != Jobs::None && due(jobs_)) AskJobs(needs.jobs);
    if (needs.models && due(models_)) AskModels();
}

void NodeWatch::AskStatus() {
    status_.asked = true;
    const int number = ++status_asked_;
    Ask(&Methods::GetStatus, pb::GetStatusRequest(), kStatusLimit,
        [this, number, asked = Clock::now()](const grpc::Status& status, const pb::GetStatusResponse& response) {
            status_ = {false, Clock::now() + 1s};
            const auto before = answers_.node;
            const auto state = answers_.status.node().state();
            const int jobs = answers_.status.active_jobs();
            if (status.ok()) {
                // One that started again can be back before anybody missed it, and in a window that
                // was minimised it can have run for longer by now than the one before had
                const auto had_run = std::chrono::seconds(answers_.status.uptime_seconds());
                const auto has_run = std::chrono::seconds(response.uptime_seconds());
                const bool again = has_run < had_run || has_run + kStatusLimit + 2s < had_run + (asked - status_asked_at_);
                status_asked_at_ = asked;
                answers_.node = NodeAnswers::Node::Answers;
                answers_.answered_at = std::time(nullptr);
                answers_.status = response;
                if (again || (before != NodeAnswers::Node::Answers && before != NodeAnswers::Node::Late)) {
                    answers_.restarting = answers_.stopping = false;
                    ++meetings_;
                    answers_.refusal.clear();
                    if (response.node().state() != pb::NODE_STATE_SIGNED_OUT) answers_.sign_out_problem.clear();
                    devices_.next = jobs_.next = models_.next = {};
                }
                // A new state is shown with what belongs to it: the check's step, the job
                if (response.node().state() != state || response.active_jobs() != jobs) devices_.next = jobs_.next = models_.next = {};
                if (answers_.doing == NodeAction::StartNode) answers_.doing.reset();
            } else if (status.error_code() == grpc::StatusCode::DEADLINE_EXCEEDED &&
                       channel_->GetState(false) == GRPC_CHANNEL_READY) {
                answers_.node = NodeAnswers::Node::Late;
            } else {
                // With the node goes what it did not do. Why it could not be started stays: none ran then.
                if (before != NodeAnswers::Node::None) {
                    answers_.refusal.clear();
                    // It has stopped: what is left of a restart is the start
                    restart_until_ = std::min(restart_until_, Clock::now() + start_.start_limit);
                }
                answers_.node = NodeAnswers::Node::None;
                answers_.stopping = false;
                answers_.answered_at = 0;
                answers_.devices.reset();
                answers_.jobs.reset();
                answers_.models.reset();
                answers_.devices_problem.clear();
                answers_.jobs_problem.clear();
                answers_.models_problem.clear();
                jobs_asked_ = Jobs::None;
            }
            if (done_at_ > 0 && number >= done_at_) {
                done_at_ = 0;
                answers_.doing.reset();
            }
            EndWhatTookTooLong();
        });
}

// Judged by what the node has just said: a window that was minimised for an hour knows
// nothing of it before that
void NodeWatch::EndWhatTookTooLong() {
    const auto now = Clock::now();
    if (answers_.doing == NodeAction::StartNode && start_until_ != Clock::time_point{} && now > start_until_) {
        End("The node was started and does not answer. Its log says why.");
    }
    if (answers_.restarting && now > restart_until_) {
        answers_.restarting = false;
        End("The node was to start again and did not. Its log says why.");
    }
    if (answers_.stopping && now > stop_until_) {
        answers_.stopping = false;
        End("The node was told to stop and still answers. Its log says why.");
    }
}

void NodeWatch::AskDevices() {
    devices_.asked = true;
    Ask(&Methods::GetDevices, pb::GetDevicesRequest(), kListLimit,
        [this](const grpc::Status& status, const pb::GetDevicesResponse& response) {
            devices_ = {false, Clock::now() + (response.checking() ? 1s : 5s)};
            answers_.devices_problem = NotGiven(status);
            if (status.ok()) answers_.devices = response;
        });
}

void NodeWatch::AskJobs(Jobs which) {
    jobs_.asked = true;
    jobs_asked_ = which;
    pb::ListJobsRequest request;
    request.set_include_completed(true);
    request.set_limit(which == Jobs::All ? 0 : kJobs);
    Ask(&Methods::ListJobs, request, kListLimit,
        [this](const grpc::Status& status, const pb::ListJobsResponse& response) {
            jobs_ = {false, Clock::now() + (!status.ok() ? kAfterFailure : answers_.status.active_jobs() > 0 ? 1s : 3s)};
            answers_.jobs_problem = NotGiven(status);
            if (!status.ok()) return;
            std::vector<core::NodeJob> jobs;
            for (const auto& job : response.jobs()) jobs.push_back(ReadJobInfo(job));
            answers_.jobs = std::move(jobs);
        });
}

void NodeWatch::AskModels() {
    models_.asked = true;
    Ask(&Methods::ListModels, pb::ListModelsRequest(), kListLimit,
        [this](const grpc::Status& status, const pb::ListModelsResponse& response) {
            models_ = {false, Clock::now() + (status.ok() ? 1s : kAfterFailure)};
            answers_.models_problem = NotGiven(status);
            if (status.ok()) answers_.models = response;
        });
}

void NodeWatch::Begin(NodeAction action) {
    answers_.doing = action;
    answers_.refusal.clear();
    start_until_ = {};
    done_at_ = 0;
}

// The button stays as it is until the node's next status, which shows what changed
void NodeWatch::End(std::string refusal) {
    start_until_ = {};
    done_at_ = status_asked_ + 1;
    if (!refusal.empty()) {  // else what a stop was refused with meanwhile stays
        answers_.refusal = std::move(refusal);
        answers_.doing.reset();
    }
    AskAll();
}

void NodeWatch::Do(NodeAction action) {
    // One thing at a time. Only a stop does not wait: the other one can take half a minute.
    if (answers_.doing && action != NodeAction::StopNode) return;
    const auto done = [this](const grpc::Status& status, const auto& response) {
        // That none runs any more is what the next status says
        End(status.error_code() == grpc::StatusCode::UNAVAILABLE ? "" : Refusal(status, response));
    };
    switch (action) {
        case NodeAction::GoOffline:
        case NodeAction::GoOnline: {
            pb::SetOfflineRequest request;
            request.set_offline(action == NodeAction::GoOffline);
            Begin(action);
            Ask(&Methods::SetOffline, request, 10s, done);
            return;
        }
        case NodeAction::CheckDevices:
        case NodeAction::StopCheck: {
            pb::CheckDevicesRequest request;
            request.set_stop(action == NodeAction::StopCheck);
            Begin(action);
            Ask(&Methods::CheckDevices, request, 30s, done);
            return;
        }
        case NodeAction::TryNow:
            Begin(action);
            Ask(&Methods::AskServer, pb::AskServerRequest(), 30s, done);
            return;
        case NodeAction::StartNode:
            if (start_.start_node) StartNode();
            return;
        case NodeAction::StopNode:
            if (!answers_.stopping) StopNode();
            return;
        case NodeAction::SignIn:
        case NodeAction::ChooseDevices:
        case NodeAction::OpenSettings:
            return;  // the window goes to that page
    }
}

void NodeWatch::StartNode() {
    Begin(NodeAction::StartNode);
    if (starting_.joinable()) starting_.join();
    starting_ = std::thread([this, start = start_.start_node] {
        std::string refusal;
        try {
            start();
        } catch (const std::exception& e) {
            refusal = e.what();
        }
        Later([this, refusal] {
            if (!refusal.empty()) return End(refusal);
            if (answers_.doing == NodeAction::StartNode) start_until_ = Clock::now() + start_.start_limit;
            AskAll();
        });
    });
}

void NodeWatch::StopNode() {
    answers_.refusal.clear();
    answers_.stopping = true;
    stop_until_ = Clock::now() + start_.stop_limit;
    Ask(&Methods::Shutdown, pb::ShutdownRequest(), 10s, [this](const grpc::Status& status, const pb::ShutdownResponse& response) {
        // One that is gone already is what was asked for
        if (status.error_code() != grpc::StatusCode::UNAVAILABLE) answers_.refusal = Refusal(status, response);
        if (!answers_.refusal.empty()) answers_.stopping = false;
        AskAll();
    });
}

void NodeWatch::LookHowItStarts() {
    if (!start_.starts || looks_) return;
    if (looking_.joinable()) looking_.join();
    looks_ = true;
    looking_ = std::thread([this, look = start_.starts] {
        const auto starts = look();
        Later([this, starts] {
            answers_.starts = starts;
            looks_ = false;
        });
    });
}

// ---- The sign-in

void NodeWatch::SignInWithCode() {
    CancelSignIn();
    sign_in_.asked = true;
    sign_in_.with_password = false;
    sign_in_.problem.clear();
    answers_.sign_out_problem.clear();
    code_ = std::make_shared<CodeQuestion>(*this, code_number_);
    Open(code_);
    stub_->async()->SignInWithCode(&code_->context, &code_->request, code_.get());
    code_->StartRead(&code_->update);
    code_->StartCall();
}

void NodeWatch::ReadCode(int number, const pb::SignInWithCodeUpdate& update) {
    if (number != code_number_) return;
    sign_in_.asked = false;
    if (update.has_code()) {
        sign_in_.address = update.code().address();
        page_to_open_ = core::OpensInBrowser(sign_in_.address) ? sign_in_.address : "";
        sign_in_.code = update.code().code();
        sign_in_.code_ends = std::time(nullptr) + update.code().seconds();
        return;
    }
    const auto& end = update.end();
    sign_in_.address.clear();
    sign_in_.code.clear();
    if (end.success()) {
        signed_in_ = true;
        AskAll();
        return;
    }
    sign_in_.problem = end.error_message();
    if (!end.no_codes()) return;
    sign_in_.with_password = sign_in_.password_allowed;
    sign_in_.problem += sign_in_.password_allowed ? " Use your email and password."
                                                  : " It takes an email and a password, on the node's own machine.";
}

void NodeWatch::SignInWithPassword(const std::string& email, const std::string& password) {
    if (!sign_in_.password_allowed || sign_in_.asked) return;
    CancelSignIn();
    sign_in_.with_password = sign_in_.asked = true;
    sign_in_.problem.clear();
    answers_.sign_out_problem.clear();
    pb::SignInRequest request;
    request.set_email(email);
    request.set_password(password);
    Ask(&Methods::SignIn, request, 60s,
        [this, number = code_number_](const grpc::Status& status, const pb::SignInResponse& response) {
            if (number != code_number_) return;
            sign_in_.asked = false;
            sign_in_.problem = Refusal(status, response);
            signed_in_ = sign_in_.problem.empty();
            AskAll();
        });
}

void NodeWatch::ShowPasswordFields(bool shown) {
    CancelSignIn();
    sign_in_.with_password = shown && sign_in_.password_allowed;
    sign_in_.problem.clear();
}

// Leaving the stream ends the node's waiting: the code signs nobody in after that
void NodeWatch::CancelSignIn() {
    ++code_number_;
    if (code_) code_->context.TryCancel();
    code_.reset();
    page_to_open_.clear();
    sign_in_.asked = false;
    sign_in_.address.clear();
    sign_in_.code.clear();
}

void NodeWatch::SignOut(std::function<void()> then) {
    answers_.refusal.clear();
    answers_.sign_out_problem.clear();
    Ask(&Methods::SignOut, pb::SignOutRequest(), 30s,
        [this, then = std::move(then)](const grpc::Status& status, const pb::SignOutResponse& response) {
            if (status.ok()) answers_.sign_out_problem = response.problem();
            else answers_.refusal = WhyNot(status);
            AskAll();
            if (then) then();
        });
}

// ---- Its settings

void NodeWatch::ChangeSettings(std::function<void(pb::SetConfigRequest&)> change,
                               std::function<void(const Saved&)> then) {
    Ask(&Methods::GetConfig, pb::GetConfigRequest(), 10s,
        [this, change = std::move(change), then = std::move(then)](const grpc::Status& status,
                                                                   const pb::GetConfigResponse& config) {
            if (!status.ok()) return then({WhyNot(status)});
            pb::SetConfigRequest request;
            request.set_node_name(config.node_name());
            request.set_central_server_address(config.central_server_address());
            request.set_max_concurrent_jobs(config.max_concurrent_jobs());
            request.set_log_level(config.log_level());
            change(request);
            // Switching serving off waits for the models that answer
            Ask(&Methods::SetConfig, request, 60s, [then](const grpc::Status& answer, const pb::SetConfigResponse& saved) {
                then({Refusal(answer, saved), saved.problem(), saved.restart_required()});
            });
        });
}

void NodeWatch::Restart() {
    answers_.refusal.clear();
    answers_.restarting = true;  // at once: nobody asks for a second one
    restart_until_ = Clock::now() + start_.stop_limit + start_.start_limit;  // it does first all that a stop does
    Ask(&Methods::Restart, pb::RestartRequest(), 10s, [this](const grpc::Status& status, const pb::RestartResponse& response) {
        if (!status.ok() || !response.success()) {
            answers_.restarting = false;
            answers_.refusal = status.ok() ? "This node cannot start itself again. Restart it by hand." : WhyNot(status);
        }
        AskAll();
    });
}

}  // namespace cyxwiz::servernode::ipc
