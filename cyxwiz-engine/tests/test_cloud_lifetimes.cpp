// TOFIX254 B14/B15/R3: real GUI ownership paths against an isolated loopback
// service. No credentials, external cloud service or real dataset is used.
#include "../src/core/cloud_connection.h"
#include "../src/gui/node_config_dialog.h"
#include "../src/gui/panels/cloud_browser.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace gui {
struct CloudLifetimeTestAccess {
    static void Bind(CloudBrowserPanel& panel,
                     const std::shared_ptr<network::DataStreamClient>& client) {
        panel.owned_client_ = client;
        panel.SetDataStreamClient(client.get());
        cyxwiz::cloud::SetClient(client);
    }
    static void Delete(CloudBrowserPanel& panel) {
        network::CloudDatasetInfo selected;
        selected.id = "fixture-delete";
        panel.filtered_datasets_ = {selected};
        panel.selected_dataset_ = &panel.filtered_datasets_.front();
        panel.DeleteSelectedDataset();
    }
    static void Join(CloudBrowserPanel& panel) {
        if (panel.async_thread_.joinable()) panel.async_thread_.join();
    }
    static bool Refreshed(const CloudBrowserPanel& panel) {
        return !panel.is_loading_.load() && panel.my_datasets_.size() == 1 &&
               panel.my_datasets_.front().id == "remaining" && !panel.selected_dataset_;
    }
    static bool Failed(const CloudBrowserPanel& panel) {
        return !panel.is_loading_.load() && panel.last_error_ == "fixture rejection";
    }
    static void List(DataInputDialog& dialog, bool files) {
        if (files) {
            dialog.cloud_selected_dataset_ = "remaining";
            dialog.RefreshCloudFiles("remaining");
        } else {
            dialog.RefreshCloudDatasets();
        }
    }
    static bool WorkerReleased(const DataInputDialog& dialog, bool files) {
        return files ? dialog.cloud_files_task_.use_count() == 1
                     : dialog.cloud_datasets_task_.use_count() == 1;
    }
    static void Poll(DataInputDialog& dialog) { dialog.PollCloudLists(); }
    static bool Drained(const DataInputDialog& dialog, bool files) {
        return files ? !dialog.cloud_files_task_ && dialog.cloud_files_.size() == 1 &&
                           dialog.cloud_files_.front().id == "fixture-file"
                     : !dialog.cloud_datasets_task_ && dialog.cloud_datasets_.size() == 1 &&
                           dialog.cloud_datasets_.front().id == "remaining";
    }
};
}  // namespace gui

namespace {
using Access = gui::CloudLifetimeTestAccess;
using namespace std::chrono_literals;

void Check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
    std::cout << "PASS: " << message << '\n';
}

template <typename Predicate>
bool WaitFor(Predicate predicate) {
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!predicate()) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(1ms);
    }
    return true;
}

class FixtureService final : public cyxcloud::datastream::DataStreamService::Service {
public:
    std::atomic<int> deletes{0};
    std::atomic<int> listings{0};
    bool reject_delete = false;  // changed only while no request is running

    void HoldListing() {
        std::lock_guard<std::mutex> lock(mutex_);
        held_ = true;
        entered_ = false;
    }
    bool WaitUntilEntered() {
        std::unique_lock<std::mutex> lock(mutex_);
        return changed_.wait_for(lock, 5s, [this] { return entered_; });
    }
    void Release() {
        std::lock_guard<std::mutex> lock(mutex_);
        held_ = false;
        changed_.notify_all();
    }

    grpc::Status DeleteDataset(grpc::ServerContext*,
                               const cyxcloud::datastream::DeleteDatasetRequest* request,
                               cyxcloud::datastream::DeleteDatasetResponse* response) override {
        if (request->dataset_id() != "fixture-delete")
            return {grpc::StatusCode::INVALID_ARGUMENT, "fixture IDs only"};
        ++deletes;
        response->set_success(!reject_delete);
        if (reject_delete) response->set_error("fixture rejection");
        return grpc::Status::OK;
    }
    grpc::Status ListDatasets(grpc::ServerContext*,
                              const cyxcloud::datastream::ListDatasetsRequest*,
                              cyxcloud::datastream::ListDatasetsResponse* response) override {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            entered_ = true;
            changed_.notify_all();
            if (!changed_.wait_for(lock, 5s, [this] { return !held_; }))
                return {grpc::StatusCode::DEADLINE_EXCEEDED, "fixture release timeout"};
        }
        ++listings;
        auto* dataset = response->add_datasets();
        dataset->set_id("remaining");
        dataset->set_name("Fixture dataset");
        return grpc::Status::OK;
    }
    grpc::Status GetDatasetInfo(grpc::ServerContext*,
                                const cyxcloud::datastream::GetDatasetInfoRequest*,
                                cyxcloud::datastream::DatasetInfoResponse* response) override {
        response->mutable_dataset()->set_id("remaining");
        auto* file = response->add_files();
        file->set_id("fixture-file");
        file->set_path_in_dataset("fixture.arrow");
        file->set_size_bytes(8);
        return grpc::Status::OK;
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    bool held_ = false;
    bool entered_ = false;
};
}  // namespace

int main() {
    FixtureService service;
    grpc::ServerBuilder builder;
    int port = 0;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&service);
    auto server = builder.BuildAndStart();
    Check(server && port != 0, "isolated loopback service starts");
    const std::string address = "http://127.0.0.1:" + std::to_string(port);
    auto client = std::make_shared<network::DataStreamClient>();
    Check(client->Connect(address), "fixture client connects");

    {
        gui::CloudBrowserPanel panel;
        Access::Bind(panel, client);
        Access::Delete(panel);
        Access::Join(panel);
        Check(service.deletes == 1 && service.listings == 1 && Access::Refreshed(panel),
              "successful delete refreshes on the same worker without self-join");
        service.reject_delete = true;
        Access::Delete(panel);
        Access::Join(panel);
        Check(service.deletes == 2 && service.listings == 1 && Access::Failed(panel),
              "failed delete reports its error and clears loading without refreshing");

        gui::DataInputDialog dialog(nullptr);
        for (bool files : {false, true}) {
            Access::List(dialog, files);
            Check(WaitFor([&] { return Access::WorkerReleased(dialog, files); }),
                  "listing worker releases its task before polling");
            Access::Poll(dialog);
            Check(Access::Drained(dialog, files),
                  "last-owner task drains its result and is released after unlocking");
            Access::Poll(dialog);
            Check(Access::Drained(dialog, files), "polling a drained task is stable");
        }
    }
    Check(!cyxwiz::cloud::Client(), "closing browser removes its registry entry");

    // A delayed listing owns the client independently of either GUI object.
    {
        auto panel = std::make_unique<gui::CloudBrowserPanel>();
        auto dialog = std::make_unique<gui::DataInputDialog>(nullptr);
        Access::Bind(*panel, client);
        std::weak_ptr<network::DataStreamClient> weak_client = client;
        service.HoldListing();
        Access::List(*dialog, false);
        Check(service.WaitUntilEntered(), "delayed listing is in flight");
        Access::Poll(*dialog);
        Check(!Access::WorkerReleased(*dialog, false), "poll preserves an unfinished task");
        panel.reset();
        client.reset();
        Check(!cyxwiz::cloud::Client() && !weak_client.expired(),
              "browser closure stops discovery while in-flight request retains client");
        dialog.reset();
        Check(!weak_client.expired(), "closing dialog does not destroy its request client");
        service.Release();
        Check(WaitFor([&] { return weak_client.expired(); }),
              "completed detached request releases the last client lease");
    }

    // An old owner's teardown must not clear a replacement registration.
    auto first = std::make_shared<network::DataStreamClient>();
    auto second = std::make_shared<network::DataStreamClient>();
    cyxwiz::cloud::SetClient(first);
    cyxwiz::cloud::SetClient(second);
    cyxwiz::cloud::ClearClient(first.get());
    Check(cyxwiz::cloud::Client() == second, "old owner cannot clear a newer registration");
    second.reset();
    Check(!cyxwiz::cloud::Client(), "registry alone does not retain a client");
    server->Shutdown();
    server->Wait();
    return 0;
}
