// fake_node.h - a node that answers what the test says, as slowly as it says
#pragma once

#include "daemon.grpc.pb.h"

#include <catch2/catch_test_macros.hpp>
#include <grpcpp/grpcpp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

using namespace std::chrono_literals;
namespace wire = cyxwiz::daemon;

struct FakeNode : wire::DaemonService::Service {
    explicit FakeNode(int at = 0) {
        grpc::ServerBuilder builder;
        builder.AddListeningPort("127.0.0.1:" + std::to_string(at), grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(this);
        server = builder.BuildAndStart();
        REQUIRE(server);
    }
    ~FakeNode() override {
        ends = true;
        server->Shutdown(std::chrono::system_clock::now() + 200ms);
    }
    std::string Address() const { return "127.0.0.1:" + std::to_string(port); }

    void Wait(grpc::ServerContext* context, std::chrono::milliseconds time) const {
        using Clock = std::chrono::steady_clock;
        for (const auto until = Clock::now() + time; Clock::now() < until && !ends && !context->IsCancelled();) {
            std::this_thread::sleep_for(5ms);
        }
    }

    grpc::Status GetStatus(grpc::ServerContext* context, const wire::GetStatusRequest*, wire::GetStatusResponse* response) override {
        ++statuses;
        Wait(context, slow.load());
        response->mutable_node()->set_state(signed_out ? wire::NODE_STATE_SIGNED_OUT
                                            : offline  ? wire::NODE_STATE_OFFLINE
                                                       : wire::NODE_STATE_ONLINE);
        response->mutable_node()->set_title(offline ? "Offline, by your choice" : "Online, free");
        response->set_uptime_seconds(uptime);
        response->set_active_deployments(served);
        response->set_has_icon(has_icon);
        response->mutable_metrics()->set_cpu_usage(processor);
        return grpc::Status::OK;
    }
    grpc::Status GetDevices(grpc::ServerContext*, const wire::GetDevicesRequest*, wire::GetDevicesResponse* response) override {
        ++devices;
        if (!lists_work) return Older();
        std::lock_guard<std::mutex> lock(card_mutex);
        *response->add_devices() = card;
        return grpc::Status::OK;
    }
    grpc::Status SetAllocations(grpc::ServerContext*, const wire::SetAllocationsRequest* request,
                                wire::SetAllocationsResponse* response) override {
        std::lock_guard<std::mutex> lock(card_mutex);
        *card.mutable_choice() = request->allocations(0);
        ++applied;
        response->set_success(true);
        response->set_connected_to_central(true);
        return grpc::Status::OK;
    }
    grpc::Status DisconnectFromCentral(grpc::ServerContext*, const wire::DisconnectFromCentralRequest*,
                                       wire::DisconnectFromCentralResponse* response) override {
        ++taken_out;
        response->set_success(true);
        return grpc::Status::OK;
    }
    wire::NodeDevice Card() {
        std::lock_guard<std::mutex> lock(card_mutex);
        return card;
    }
    grpc::Status ListJobs(grpc::ServerContext*, const wire::ListJobsRequest* request, wire::ListJobsResponse* response) override {
        ++jobs;
        jobs_limit = request->limit();
        if (!lists_work) return Older();
        for (int i = 0; request->include_completed() && i < ended_jobs; ++i) {
            auto& job = *response->add_jobs();
            job.set_id("job-" + std::to_string(i));
            job.set_model_name("Flowers, image classifier");
            job.set_status(wire::JOB_STATUS_COMPLETED);
        }
        return grpc::Status::OK;
    }
    grpc::Status ListModels(grpc::ServerContext*, const wire::ListModelsRequest*, wire::ListModelsResponse* response) override {
        ++models;
        if (!lists_work) return Older();
        response->set_serving(true);
        response->set_address("http://localhost:8080/v1");
        for (int i = 0; i < served; ++i) {
            auto& model = *response->add_models();
            model.set_id("model-" + std::to_string(i));
            model.set_name("Flowers, small");
            model.set_state(wire::MODEL_STATE_ANSWERS);
        }
        return grpc::Status::OK;
    }
    grpc::Status SetOffline(grpc::ServerContext* context, const wire::SetOfflineRequest* request, wire::SetOfflineResponse* response) override {
        Wait(context, slow_offline.load());
        if (!refusal.empty()) {
            response->set_error_message(refusal);
            return grpc::Status::OK;
        }
        offline = request->offline();
        response->set_success(true);
        return grpc::Status::OK;
    }
    grpc::Status GetConfig(grpc::ServerContext*, const wire::GetConfigRequest*, wire::GetConfigResponse* response) override {
        std::lock_guard<std::mutex> lock(mutex);
        *response = file;
        return grpc::Status::OK;
    }
    grpc::Status SetConfig(grpc::ServerContext*, const wire::SetConfigRequest* request, wire::SetConfigResponse* response) override {
        std::lock_guard<std::mutex> lock(mutex);
        ++saves;
        settings = *request;
        response->set_success(refusal.empty());
        response->set_error_message(refusal);
        response->set_restart_required(request->has_cyxwiz_server());
        if (!refusal.empty()) return grpc::Status::OK;
        file.set_node_name(request->node_name());
        if (request->has_serve_models()) file.set_serve_models(request->serve_models());
        if (request->has_offered_while_in_use()) file.set_offered_while_in_use(request->offered_while_in_use());
        if (request->has_cyxwiz_server()) file.set_cyxwiz_server(request->cyxwiz_server());
        file.set_restart_required(response->restart_required());
        response->set_problem(problem);
        return save_answers ? grpc::Status::OK : grpc::Status(grpc::StatusCode::DEADLINE_EXCEEDED, "");
    }
    // Has as many lines as `log_lines` says, numbered as the node does it
    grpc::Status GetLogs(grpc::ServerContext*, const wire::GetLogsRequest* request, wire::GetLogsResponse* response) override {
        logs_after = static_cast<int>(request->after());
        for (int number = std::max(static_cast<int>(request->after()), log_lines - request->limit()) + 1; number <= log_lines; ++number) {
            auto& line = *response->add_entries();
            line.set_number(static_cast<std::uint64_t>(number));
            line.set_level("info");
            line.set_message("line " + std::to_string(number));
        }
        return grpc::Status::OK;
    }
    grpc::Status Restart(grpc::ServerContext*, const wire::RestartRequest*, wire::RestartResponse* response) override {
        ++restarts;
        response->set_success(refusal.empty());
        return grpc::Status::OK;
    }
    grpc::Status Shutdown(grpc::ServerContext*, const wire::ShutdownRequest*, wire::ShutdownResponse* response) override {
        ++stops;
        const auto& why = stop_refusal.empty() ? refusal : stop_refusal;
        response->set_success(why.empty());
        response->set_error_message(why);
        return grpc::Status::OK;
    }
    grpc::Status SignOut(grpc::ServerContext*, const wire::SignOutRequest*, wire::SignOutResponse* response) override {
        signed_out = true;
        response->set_problem(sign_out_problem);
        return grpc::Status::OK;
    }
    grpc::Status SignIn(grpc::ServerContext*, const wire::SignInRequest* request, wire::SignInResponse* response) override {
        ++passwords;
        response->set_success(request->password() == "right");
        if (!response->success()) response->set_error_message("The email or the password is wrong.");
        return grpc::Status::OK;
    }
    grpc::Status SignInWithCode(grpc::ServerContext* context, const wire::SignInWithCodeRequest*,
                                grpc::ServerWriter<wire::SignInWithCodeUpdate>* writer) override {
        wire::SignInWithCodeUpdate update;
        if (no_codes) {
            update.mutable_end()->set_no_codes(true);
            update.mutable_end()->set_error_message("This CyxWiz service has no codes to sign in with.");
            writer->Write(update);
            return grpc::Status::OK;
        }
        update.mutable_code()->set_address(code_page);
        update.mutable_code()->set_code("BCDF-GHJK");
        update.mutable_code()->set_seconds(600);
        writer->Write(update);
        while (!allowed && !ends && !context->IsCancelled()) std::this_thread::sleep_for(5ms);
        if (context->IsCancelled()) {
            ++left;
            return grpc::Status::OK;
        }
        if (!allowed) return grpc::Status::OK;
        update.mutable_end()->set_success(true);
        writer->Write(update);
        return grpc::Status::OK;
    }

    wire::GetConfigResponse File() {
        std::lock_guard<std::mutex> lock(mutex);
        return file;
    }
    static grpc::Status Older() { return {grpc::StatusCode::UNIMPLEMENTED, ""}; }
    static wire::GetConfigResponse FirstSettings() {
        wire::GetConfigResponse settings;
        settings.set_node_name("Laptop");
        settings.set_max_concurrent_jobs(2);
        settings.set_log_level("debug");
        settings.set_central_server_address("localhost:50051");
        settings.set_serve_models(true);
        return settings;
    }

    int port = 0;
    std::unique_ptr<grpc::Server> server;
    std::mutex card_mutex;
    wire::NodeDevice card = [] {
        wire::NodeDevice device;
        device.mutable_choice()->set_device_name("Fast Card");
        return device;
    }();
    std::atomic<int> applied{0}, taken_out{0};
    std::atomic<int> statuses{0}, devices{0}, jobs{0}, models{0}, jobs_limit{-1}, passwords{0}, left{0}, restarts{0}, stops{0};
    std::atomic<int> ended_jobs{1}, served{0}, saves{0}, log_lines{0}, logs_after{-1};
    std::atomic<float> processor{0.0f};
    std::atomic<std::int64_t> uptime{100};
    std::atomic<bool> offline{false}, signed_out{false}, allowed{false}, no_codes{false}, ends{false}, lists_work{true}, save_answers{true}, has_icon{false};
    std::atomic<std::chrono::milliseconds> slow{0ms}, slow_offline{0ms};
    std::string refusal;  // set before it is asked, as the next ones
    std::string stop_refusal;
    std::string sign_out_problem;
    std::string code_page = "https://cloud.example.com/device";
    std::string problem;  // what does not work with the settings that were saved
    std::mutex mutex;     // of the next two
    wire::GetConfigResponse file = FirstSettings();
    wire::SetConfigRequest settings;  // of the last Save
};
