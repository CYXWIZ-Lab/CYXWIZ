// The node's list of jobs: where each one is, why it ended, and its file.
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <fstream>
#include <string>
#include <thread>
#include <tuple>

#include "core/node_jobs.h"
#include "ipc/job_messages.h"

using namespace cyxwiz::servernode::core;

namespace {

NodeJob Job(const std::string& id) {
    NodeJob job;
    job.id = id;
    job.name = "graph of " + id;
    job.reservation = "r1";
    return job;
}

JobEpoch Epoch(int epoch, double loss, double accuracy = 0.5) {
    JobEpoch result;
    result.epoch = epoch;
    result.loss = loss;
    result.accuracy = accuracy;
    return result;
}

void Finished(NodeJobs& jobs, const std::string& id) {
    jobs.Add(Job(id));
    jobs.RunStarted(id, "", 1);
    jobs.RunEnded(id, JobPhase::Finished);
}

struct HistoryFile {
    std::filesystem::path path = std::filesystem::temp_directory_path() / "cyxwiz_test_node_jobs" / "jobs.jsonl";
    HistoryFile() { std::filesystem::remove_all(path.parent_path()); }
    ~HistoryFile() {
        std::error_code ec;
        std::filesystem::remove_all(path.parent_path(), ec);
    }
    std::size_t Lines() const {
        std::ifstream in(path);
        std::string line;
        std::size_t lines = 0;
        while (std::getline(in, line)) ++lines;
        return lines;
    }
};

}  // namespace

TEST_CASE("A job's way through the node", "[node_jobs]") {
    NodeJobs jobs;
    jobs.Add(Job("a"));
    REQUIRE(jobs.Find("a"));
    CHECK(jobs.Find("a")->phase == JobPhase::Waiting);
    CHECK(jobs.Find("a")->received_at > 0);
    CHECK(std::isnan(jobs.Find("a")->last.loss));  // not known, and not 0
    jobs.LoadsData("a");
    CHECK(jobs.Find("a")->phase == JobPhase::LoadingData);
    jobs.DataLoaded("a", 2.5);
    CHECK(jobs.Find("a")->started_at == 0);
    jobs.RunStarted("a", "another name", 3);
    CHECK(jobs.Find("a")->phase == JobPhase::Training);
    CHECK(jobs.Find("a")->name == "graph of a");
    CHECK(jobs.Find("a")->started_at > 0);
    CHECK(jobs.Find("a")->epochs == 3);
    CHECK(jobs.Find("a")->data_seconds == 2.5);
    jobs.EpochDone("a", Epoch(1, 2.0));
    jobs.RunChange("a", [](NodeJob& job) { job.progress = 0.5; });
    CHECK(jobs.Find("a")->progress == 0.5);
    jobs.EpochDone("a", Epoch(1, 9.0));  // the same epoch again
    jobs.EpochDone("a", Epoch(2, 1.0));
    CHECK(jobs.Find("a")->losses == std::vector<float>{2.0f, 1.0f});
    CHECK(jobs.Find("a")->last.loss == 1.0);
    CHECK(jobs.List(false).size() == 1);

    jobs.EndedBeforeRun("a", JobPhase::Stopped, "CANCELLED", "cleaned up");  // it runs: not for this one
    CHECK(jobs.Find("a")->phase == JobPhase::Training);
    jobs.RunEnded("a", JobPhase::Failed, "DATA_ERROR", "the file has no column 'label'");
    jobs.RunEnded("a", JobPhase::Stopped, "CANCELLED", "cleaned up");  // the first reason stays
    jobs.EpochDone("a", Epoch(99, 0.0));
    jobs.LoadsData("a");
    const auto ended = jobs.Find("a");
    CHECK(ended->phase == JobPhase::Failed);
    CHECK(ended->reason == "the file has no column 'label'");
    CHECK(ended->last.epoch == 2);
    CHECK(ended->ended_at >= ended->started_at);
    CHECK(jobs.List(false).empty());
    CHECK(jobs.List(true).size() == 1);
    jobs.RunChange("nobody", [](NodeJob& job) { job.epochs = 1; });
    CHECK_FALSE(jobs.Find("nobody"));

    // From the central server: nothing came before its run
    jobs.RunStarted("assigned", "digits", 5);
    CHECK(jobs.Find("assigned")->phase == JobPhase::Training);
    CHECK(jobs.Find("assigned")->name == "digits");
    CHECK(jobs.Find("assigned")->received_at > 0);
    CHECK(jobs.Find("assigned")->reservation.empty());
}

TEST_CASE("The newest job comes first, and a job sent again is one job", "[node_jobs]") {
    NodeJobs jobs;
    jobs.Add(Job("a"));
    jobs.RunStarted("a", "", 3);
    jobs.Add(Job("b"));
    CHECK(jobs.List(true).front().id == "b");
    jobs.Add(Job("a"));  // its Engine lost the connection
    CHECK(jobs.List(true).size() == 2);
    CHECK(jobs.List(true).front().id == "a");
    CHECK(jobs.Find("a")->phase == JobPhase::Waiting);

    // Its earlier run ends now: that is not the new one's end
    jobs.EpochDone("a", Epoch(1, 1.0));
    jobs.RunEnded("a", JobPhase::Stopped, "CANCELLED", "sent again");
    CHECK(jobs.Find("a")->phase == JobPhase::Waiting);
    CHECK(jobs.Find("a")->last.epoch == 0);

    // It ended and came again: both are kept, and the newest one answers
    jobs.RunStarted("a", "", 3);
    jobs.RunEnded("a", JobPhase::Finished);
    CHECK(jobs.Find("a")->progress == 1.0);
    jobs.Add(Job("a"));
    CHECK(jobs.List(true).size() == 3);
    CHECK(jobs.Find("a")->phase == JobPhase::Waiting);
    CHECK(jobs.List(false).size() == 2);
}

TEST_CASE("A job that did not get in is in the list once", "[node_jobs]") {
    NodeJobs jobs;
    for (int i = 0; i < 3; ++i) jobs.AddRefused(Job("big"), "OUT_OF_MEMORY", "it needs 9.2 GB, 5.9 GB are lent");
    REQUIRE(jobs.List(true).size() == 1);
    CHECK(jobs.Find("big")->phase == JobPhase::Failed);
    CHECK(jobs.Find("big")->reason_code == "OUT_OF_MEMORY");
    CHECK(jobs.Find("big")->started_at == 0);
    jobs.AddRefused(Job("big"), "REFUSED", "this node takes no jobs");  // another reason is news
    CHECK(jobs.List(true).size() == 2);
    jobs.Add(Job("runs"));
    jobs.RunStarted("runs", "", 1);
    jobs.AddRefused(Job("runs"), "REFUSED", "this job already runs");
    CHECK(jobs.Find("runs")->phase == JobPhase::Training);
    CHECK(jobs.List(true).size() == 3);
}

TEST_CASE("A long curve is thinned out evenly, not cut", "[node_jobs]") {
    for (const int first : {1, 41}) {  // 41: the job goes on from a checkpoint
        for (const int last : {200, 201, 1000, 5000}) {
            CAPTURE(first, last);
            NodeJobs jobs;
            jobs.RunStarted("a", "", last);
            for (int epoch = first; epoch <= last; ++epoch) jobs.EpochDone("a", Epoch(epoch, epoch));
            const auto job = *jobs.Find("a");
            CHECK(job.losses.size() <= 200);
            CHECK(job.losses.size() >= 100);
            CHECK(job.losses_from == first);
            for (std::size_t i = 0; i < job.losses.size(); ++i) {
                REQUIRE(job.losses[i] == static_cast<float>(first + static_cast<int>(i) * job.losses_step));
            }
            CHECK(job.losses_from + static_cast<int>(job.losses.size()) * job.losses_step > last);  // up to the end
            CHECK(job.last.loss == last);
        }
    }
}

TEST_CASE("A long job stays in the list when it ends", "[node_jobs]") {
    HistoryFile file;
    {
        NodeJobs jobs;
        jobs.KeepHistoryIn(file.path);
        jobs.Add(Job("three days"));
        jobs.RunStarted("three days", "", 1);
        for (int i = 0; i < 1000; ++i) Finished(jobs, "short" + std::to_string(i));
        jobs.RunEnded("three days", JobPhase::Finished);
        REQUIRE(jobs.Find("three days"));
        CHECK(jobs.Find("three days")->phase == JobPhase::Finished);
        CHECK(jobs.List(true).size() == 200);
        CHECK_FALSE(jobs.Find("short800"));  // the one that ended first
        CHECK(jobs.Find("short801"));
    }
    NodeJobs jobs;
    jobs.KeepHistoryIn(file.path);
    CHECK(jobs.Find("three days"));
    CHECK(jobs.List(true).size() == 200);
}

TEST_CASE("Long texts are cut", "[node_jobs]") {
    NodeJobs jobs;
    const std::string megabyte(1024 * 1024, 'x');
    auto job = Job("long");
    job.name = job.sender = job.reservation = megabyte;
    jobs.Add(job);
    jobs.RunStarted("long", "", 1);
    jobs.RunEnded("long", JobPhase::Failed, "DATA_ERROR", "no file " + megabyte);
    job.id = megabyte;
    for (int i = 0; i < 2; ++i) jobs.AddRefused(job, "REFUSED", "the id is too long: " + megabyte);
    jobs.RunStarted("assigned", megabyte, 1);
    REQUIRE(jobs.List(true).size() == 3);
    for (const auto& listed : jobs.List(true)) {
        CHECK(listed.id.size() + listed.name.size() + listed.sender.size() + listed.reservation.size() <= 800);
        CHECK(listed.reason.size() <= 1000);
    }
}

TEST_CASE("A job that its node cut off says so", "[node_jobs]") {
    HistoryFile file;
    {
        NodeJobs jobs;
        jobs.KeepHistoryIn(file.path);
        Finished(jobs, "done");
        jobs.Add(Job("trained"));
        jobs.RunStarted("trained", "", 9);
        jobs.RunsOn("trained", "a graphics card", "arrayfire_opencl device 0");
        jobs.EpochDone("trained", Epoch(1, 0.75));
        jobs.RunStarted("first_epoch", "", 9);
        jobs.RunsOn("first_epoch", "a graphics card", "arrayfire_opencl device 0");
        jobs.Add(Job("sent again"));
        jobs.RunStarted("sent again", "", 9);
        jobs.Add(Job("sent again"));
        // The power goes
    }
    {
        NodeJobs jobs;
        jobs.KeepHistoryIn(file.path);
        REQUIRE(jobs.List(true).size() == 4);
        CHECK(jobs.List(false).empty());
        CHECK(jobs.Find("done")->phase == JobPhase::Finished);
        for (const char* id : {"trained", "sent again"}) {
            CHECK(jobs.Find(id)->phase == JobPhase::Stopped);
            CHECK(jobs.Find(id)->reason_code == "CANCELLED");
            CHECK(jobs.Find(id)->reason.find("The node ended without stopping this job") == 0);
            CHECK(jobs.Find(id)->ended_at == 0);  // nobody knows
        }
        CHECK(jobs.Find("trained")->started_at > 0);
        CHECK(jobs.Find("trained")->device == "a graphics card");
        CHECK(jobs.Find("trained")->last.loss == 0.75);
        CHECK(jobs.Find("first_epoch")->device == "a graphics card");  // known before its first epoch ended

        jobs.Add(Job("waits"));
        jobs.Add(Job("trains"));
        jobs.RunStarted("trains", "", 9);
        jobs.NodeStops();
    }
    NodeJobs jobs;
    jobs.KeepHistoryIn(file.path);
    CHECK(jobs.List(true).size() == 6);
    for (const char* id : {"waits", "trains"}) CHECK(jobs.Find(id)->reason == "The node was stopped.");
    CHECK(jobs.Find("trained")->reason.find("The node ended without stopping this job") == 0);
}

TEST_CASE("Ended jobs survive a restart of the node", "[node_jobs]") {
    HistoryFile file;
    {
        NodeJobs jobs;
        jobs.KeepHistoryIn(file.path);
        for (int i = 0; i < 230; ++i) {
            const auto id = "job" + std::to_string(i);
            jobs.Add(Job(id));
            jobs.RunStarted(id, "", 2);
            jobs.EpochDone(id, Epoch(1, 0.25));
            if (i % 2) jobs.RunEnded(id, JobPhase::Finished);
            else jobs.RunEnded(id, JobPhase::Failed, "OUT_OF_MEMORY", "4 GB needed, \"2 GB\" lent\nsecond line \xff");
        }
        jobs.Add(Job("still running"));
        CHECK(jobs.List(true).size() == 201);  // 200 ended ones and this one
        CHECK_FALSE(jobs.Find("job29"));
        CHECK(jobs.Find("job30"));
    }
    std::ofstream(file.path, std::ios::app) << "{\"id\": \"cut off by a power fai";
    {
        NodeJobs jobs;
        jobs.KeepHistoryIn(file.path);
        CHECK(jobs.List(true).size() == 200);
        CHECK(jobs.List(true).front().id == "still running");
        CHECK(jobs.Find("still running")->phase == JobPhase::Stopped);
        CHECK(jobs.List(true)[1].id == "job229");
        const auto failed = jobs.Find("job228");
        REQUIRE(failed);
        CHECK(failed->phase == JobPhase::Failed);
        CHECK(failed->name == "graph of job228");
        CHECK(failed->reason_code == "OUT_OF_MEMORY");
        CHECK(failed->reason.find("\"2 GB\" lent\nsecond line") != std::string::npos);
        CHECK(failed->losses == std::vector<float>{0.25f});
        CHECK(failed->last.epoch == 1);
        CHECK(failed->epochs == 2);
        CHECK(std::isnan(failed->last.validation_loss));
        CHECK(failed->received_at > 0);
        Finished(jobs, "after the power failure");
    }
    NodeJobs jobs;
    jobs.KeepHistoryIn(file.path);
    CHECK(jobs.Find("after the power failure"));  // not joined to the line that was cut off
}

TEST_CASE("A long job that its node cut off is still in the list", "[node_jobs]") {
    HistoryFile file;
    {
        NodeJobs jobs;
        jobs.KeepHistoryIn(file.path);
        jobs.Add(Job("three days"));
        jobs.RunStarted("three days", "", 1000);
        for (int i = 0; i < 250; ++i) Finished(jobs, "short" + std::to_string(i));
        // The power goes
    }
    NodeJobs jobs;
    jobs.KeepHistoryIn(file.path);
    CHECK(jobs.List(true).size() == 200);
    REQUIRE(jobs.Find("three days"));
    CHECK(jobs.Find("three days")->phase == JobPhase::Stopped);
    Finished(jobs, "next");  // the short ones go first
    CHECK(jobs.Find("three days"));
}

TEST_CASE("Epochs that end quickly do not fill the history file", "[node_jobs]") {
    HistoryFile file;
    NodeJobs jobs;
    jobs.KeepHistoryIn(file.path);
    jobs.RunStarted("fast", "", 500);
    for (int epoch = 1; epoch <= 500; ++epoch) jobs.EpochDone("fast", Epoch(epoch, 1.0));
    jobs.RunEnded("fast", JobPhase::Finished);
    CHECK(file.Lines() <= 5);
}

TEST_CASE("The history file does not grow without end", "[node_jobs]") {
    HistoryFile file;
    NodeJobs jobs;
    jobs.KeepHistoryIn(file.path);
    for (int i = 0; i < 1000; ++i) {
        Finished(jobs, "j" + std::to_string(i));
        if (i % 50 == 0) REQUIRE(file.Lines() <= 801);
    }
    CHECK(file.Lines() >= 200);
    NodeJobs again;
    again.KeepHistoryIn(file.path);
    CHECK(file.Lines() == 200);
    CHECK(again.List(true).front().id == "j999");
    CHECK(again.List(true).back().id == "j800");
}

TEST_CASE("A loss that is not a number is kept as one that is not known", "[node_jobs]") {
    HistoryFile file;
    {
        NodeJobs jobs;
        jobs.KeepHistoryIn(file.path);
        jobs.RunStarted("nan", "", 2);
        jobs.EpochDone("nan", Epoch(1, std::nan("")));
        jobs.RunEnded("nan", JobPhase::Failed, "INTERNAL", "the loss is not a number");
    }
    NodeJobs jobs;
    jobs.KeepHistoryIn(file.path);
    REQUIRE(jobs.Find("nan"));
    CHECK(std::isnan(jobs.Find("nan")->last.loss));
    CHECK(jobs.Find("nan")->last.accuracy == 0.5);
    REQUIRE(jobs.Find("nan")->losses.size() == 1);
    CHECK(std::isnan(jobs.Find("nan")->losses[0]));
}

TEST_CASE("Whoever watches hears each change", "[node_jobs]") {
    NodeJobs jobs;
    jobs.RunStarted("a", "", 1);
    std::uint64_t seen = 0;
    CHECK(jobs.ChangedSince(seen, std::chrono::milliseconds(0)).size() == 1);
    CHECK(jobs.ChangedSince(seen, std::chrono::milliseconds(20)).empty());
    jobs.Add(Job("b"));
    CHECK(jobs.ChangedSince(seen, std::chrono::seconds(10)).front().id == "b");
    std::thread later([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        jobs.EpochDone("a", Epoch(1, 1.0));
    });
    const auto changed = jobs.ChangedSince(seen, std::chrono::seconds(10));
    later.join();
    REQUIRE(changed.size() == 1);
    CHECK(changed[0].id == "a");
    CHECK(changed[0].last.epoch == 1);
}

TEST_CASE("A job is the same on both sides of the daemon's messages", "[node_jobs]") {
    NodeJob job = Job("m");
    job.sender = "ipv4:192.0.2.7:50123";
    job.device = "Test device";
    job.path = "arrayfire_cpu device 0";
    job.reason_code = "DATA_ERROR";
    job.reason = "no file caf\xe9.csv \xe2\x82\xac";  // the first is not UTF-8, the second is
    job.last = Epoch(4, 0.5);
    job.epochs = 9;
    job.progress = 0.25;
    job.losses = {2.0f, 0.5f};
    job.received_at = 11;
    job.started_at = 12;
    job.ended_at = 13;
    job.data_seconds = 1.5;
    for (const auto phase : {JobPhase::Waiting, JobPhase::LoadingData, JobPhase::Training, JobPhase::Paused,
                             JobPhase::Finished, JobPhase::Stopped, JobPhase::Failed}) {
        job.phase = phase;
        cyxwiz::daemon::JobInfo sent, received;
        cyxwiz::servernode::ipc::FillJobInfo(job, true, sent);
        REQUIRE(received.ParseFromString(sent.SerializeAsString()));
        const auto read = cyxwiz::servernode::ipc::ReadJobInfo(received);
        CHECK(read.phase == phase);
        CHECK(read.reason == "no file caf?.csv \xe2\x82\xac");
        CHECK(std::isnan(read.last.validation_accuracy));
        CHECK(std::tie(read.id, read.name, read.reservation, read.sender, read.device, read.path, read.reason_code) ==
              std::tie(job.id, job.name, job.reservation, job.sender, job.device, job.path, job.reason_code));
        CHECK(std::tie(read.last.epoch, read.last.loss, read.last.accuracy, read.epochs, read.progress, read.losses) ==
              std::tie(job.last.epoch, job.last.loss, job.last.accuracy, job.epochs, job.progress, job.losses));
        CHECK(std::tie(read.received_at, read.started_at, read.ended_at, read.data_seconds) ==
              std::tie(job.received_at, job.started_at, job.ended_at, job.data_seconds));
    }
    cyxwiz::daemon::JobInfo listed;
    cyxwiz::servernode::ipc::FillJobInfo(job, false, listed);
    CHECK(listed.loss_history_size() == 0);
}
