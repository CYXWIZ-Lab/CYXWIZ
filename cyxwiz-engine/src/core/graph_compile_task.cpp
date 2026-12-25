#include "graph_compile_task.h"
#include <chrono>
#include <stdexcept>
#include <spdlog/spdlog.h>

namespace cyxwiz {
std::shared_ptr<AsyncTask> SubmitGraphCompileTask(
    std::vector<gui::MLNode> nodes, std::vector<gui::NodeLink> links,
    GraphCompileCompletion completion, GraphCompileFunction compile) {
    return SubmitGraphCompileSnapshot(
        std::make_shared<const GraphCompileSnapshot>(GraphCompileSnapshot{std::move(nodes), std::move(links)}),
        std::move(completion), std::move(compile));
}

std::shared_ptr<AsyncTask> SubmitGraphCompileSnapshot(
    std::shared_ptr<const GraphCompileSnapshot> graph,
    GraphCompileCompletion completion, GraphCompileFunction compile) {
    if (!graph) throw std::invalid_argument("Run Test requires a graph snapshot");
    // Pending cancellations skip LambdaTask::Execute, leaving the unused
    // function in history. Only the one-shot UI completion owns the request.
    struct Request {
        std::shared_ptr<const GraphCompileSnapshot> graph;
        GraphCompileFunction compile;
        TrainingConfiguration result;
    };
    auto request = std::make_shared<Request>();
    request->graph = std::move(graph);
    request->compile = std::move(compile);
    auto task = std::make_shared<LambdaTask>("Preparing Run Test",
        [pending = std::weak_ptr<Request>(request)](LambdaTask& task) {
            if (task.ShouldStop()) return;
            const auto work = pending.lock();
            if (!work) throw std::runtime_error("Run Test request expired");
            const auto& input = *work->graph;
            auto& config = work->result;
            task.ReportProgress(0.05f, "Compiling graph on worker...");
            const auto start = std::chrono::steady_clock::now();
            config = work->compile ? work->compile(input.nodes, input.links)
                                   : GraphCompiler{}.Compile(input.nodes, input.links);
            spdlog::info("Run Test preparation: compile_ms={:.3f} worker_thread={}",
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count(),
                std::hash<std::thread::id>{}(std::this_thread::get_id()));
            if (task.ShouldStop()) return;
            if (!config.is_valid)
                throw std::runtime_error(config.error_message.empty()
                    ? "Run Test graph compilation failed" : config.error_message);
            task.ReportProgress(1.0f, "Graph prepared; waiting for UI handoff");
            task.MarkCompleted();
        });
    std::weak_ptr<AsyncTask> weak_task = task;
    task->SetCompletionCallback([request = std::move(request), weak_task, completion = std::move(completion)](
                                   bool success, const std::string& error) {
        const auto task = weak_task.lock();
        const bool cancelled = !task || task->IsCancelRequested();
        if (completion) completion(success && !cancelled,
            cancelled ? "Run Test preparation cancelled" : error, std::move(request->result));
    });
    AsyncTaskManager::Instance().Submit(task);
    return task;
}
} // namespace cyxwiz
