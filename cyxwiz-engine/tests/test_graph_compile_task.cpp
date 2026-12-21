#include "core/graph_compile_task.h"
#include "core/debug_run_paths.h"
#include <atomic>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {
using namespace std::chrono_literals;
void Require(bool value, const char* reason) {
    if (value) return;
    std::cerr<<"FAILED: "<<reason<<"\n";
    throw std::runtime_error(reason);
}
template<class Condition> void Await(Condition condition, bool pump = true) {
    const auto limit = std::chrono::steady_clock::now()+5s;
    while (!condition()) {
        Require(std::chrono::steady_clock::now()<limit,"task timed out");
        if (pump) cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();
        std::this_thread::sleep_for(1ms);
    }
}
}
void RunGraphCompileTaskTests() {
    using namespace cyxwiz;
    const ScopedDebugRunRootOverrideForTesting debug(std::filesystem::current_path()/"compile_task_trace");
    auto& tasks=AsyncTaskManager::Instance(); tasks.Initialize(1);
    const auto ui=std::this_thread::get_id();
    // The compile holds until the heartbeats are counted: a fixed sleep raced
    // Windows' 15 ms timer tick, which stretches each 5 ms heartbeat sleep.
    std::atomic<bool> entered=false, release=false; bool complete=false; int heartbeats=0;
    gui::MLNode node; node.id=7;
    std::vector<gui::MLNode> nodes{node};
    const auto start=std::chrono::steady_clock::now();
    auto graph = std::make_shared<const GraphCompileSnapshot>(GraphCompileSnapshot{nodes, {}});
    std::weak_ptr<const GraphCompileSnapshot> retained = graph;
    const gui::MLNode* compiled = nullptr;
    auto request=SubmitGraphCompileSnapshot(graph,
        [&, graph](bool ok,const std::string&,TrainingConfiguration config) {
            Require(compiled == graph->nodes.data(), "UI handoff must share the worker snapshot");
            Require(std::this_thread::get_id()==ui,"completion must run on UI thread");
            Require(ok&&config.input_size==7,"snapshot result"); complete=true;
        },[&](const auto& snapshot,const auto&) {
            Require(std::this_thread::get_id()!=ui,"compile must run on worker");
            compiled = snapshot.data();
            entered=true;
            const auto limit=std::chrono::steady_clock::now()+5s;
            while(!release&&std::chrono::steady_clock::now()<limit) std::this_thread::sleep_for(1ms);
            TrainingConfiguration config;config.is_valid=true;config.input_size=snapshot.at(0).id;
            return config;
        });
    const auto submit_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    Require(submit_ms<200,"submission must not wait for compile");
    graph.reset();
    nodes[0].id=99;
    Await([&]{return entered.load();});
    for(int i=0;i<10;++i) {
        tasks.PostToMainThread([&]{++heartbeats;});tasks.ProcessCompletedCallbacks();
        std::this_thread::sleep_for(5ms);
    }
    Require(heartbeats==10&&!complete,"main callback pumping must remain responsive during compile");
    release=true;
    Await([&]{return complete;});
    Require(retained.expired(), "finished task history must release the graph after UI handoff");
    // Block the single worker so cancellation is guaranteed to precede
    // dispatch. The queued body will never enter LambdaTask::Execute.
    std::atomic<bool> blocked = false, unblock = false;
    tasks.RunAsync("hold compile worker", [&](auto&) {
        blocked = true;
        const auto limit = std::chrono::steady_clock::now() + 5s;
        while (!unblock && std::chrono::steady_clock::now() < limit) std::this_thread::sleep_for(1ms);
    });
    Await([&] { return blocked.load(); });
    auto queued_graph = std::make_shared<const GraphCompileSnapshot>(GraphCompileSnapshot{nodes, {}});
    std::weak_ptr<const GraphCompileSnapshot> queued_data = queued_graph;
    bool cancelled = false;
    std::atomic<bool> compiled_cancelled = false;
    auto queued_task = SubmitGraphCompileSnapshot(std::move(queued_graph),
        [&](bool ok, const std::string&, TrainingConfiguration) { cancelled = !ok; },
        [&](const auto&, const auto&) {
            compiled_cancelled = true;
            return TrainingConfiguration{};
        });
    queued_task->RequestCancel();
    unblock = true;
    Await([&] { return cancelled; });
    Require(!compiled_cancelled && queued_data.expired(), "queued cancellation must release the unused graph");
    for(int mode=0;mode<3;++mode) {
        bool delivered=false;
        auto task=SubmitGraphCompileTask({}, {},
            [&](bool ok,const std::string& error,TrainingConfiguration) {
                Require(std::this_thread::get_id()==ui&&!ok&&!error.empty(),"cancel/error delivered on UI");
                delivered=true;
            },[mode](const auto&,const auto&) -> TrainingConfiguration {
                std::this_thread::sleep_for(20ms);
                if(mode==2) throw std::runtime_error("fixture compile failure");
                TrainingConfiguration config;config.is_valid=true;return config;
            });
        if(mode==0) task->RequestCancel();
        if(mode==1) {
            Await([&]{return task->GetState()==TaskState::Completed;},false);
            task->RequestCancel(); // Terminal work, UI handoff still queued.
        }
        Await([&]{return delivered;});
    }
    // Expired UI ownership can discard a queued completion without dereference.
    auto life=std::make_shared<int>(0);std::weak_ptr<int> weak=life; bool touched=false;
    auto dead=SubmitGraphCompileTask({}, {},
        [weak,&touched](bool,const std::string&,TrainingConfiguration) { if(!weak.expired())touched=true; },
        [](const auto&,const auto&) {TrainingConfiguration c;c.is_valid=true;return c;});
    life.reset();Await([&]{return dead->GetState()==TaskState::Completed;},false);
    tasks.Shutdown();tasks.ProcessCompletedCallbacks();
    Require(!touched,"destroyed UI must not receive results");
    std::cout<<"PASS: background compilation, owned graph snapshot, UI heartbeat, cancellation, failure, lifetime; submit_ms="<<submit_ms<<"\n";
}
