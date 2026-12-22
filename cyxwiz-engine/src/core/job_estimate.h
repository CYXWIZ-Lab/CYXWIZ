#pragma once

#include "remote_job_presentation.h"

#include <chrono>
#include <exception>
#include <future>
#include <string>
#include <utility>

namespace cyxwiz {

// Owned by the dialog thread. Only one worker can measure at a time. A
// selection change clears the verdict immediately, even if the worker still
// owns the previous graph. Never destroy a running async future on refresh.
class JobEstimate {
public:
    bool Select(std::string graph, const std::string& root, int type, int device) {
        if (graph == graph_ && root == root_ && type == type_ && device == device_) return false;
        graph_ = std::move(graph);
        root_ = root;
        type_ = type;
        device_ = device;
        result_ = {};
        return true;
    }

    const std::string& Graph() const { return graph_; }
    bool HasGraph() const { return !graph_.empty() && graph_ != "{}"; }
    const JobFitInputs& Result() const { return result_; }

    template <class Launch>
    void Poll(bool busy, Launch launch) {
        try {
            if (worker_.valid()) {
                if (worker_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
                if (result_.estimate == JobEstimateState::Running) {
                    result_ = worker_.get();
                } else {
                    worker_ = {};  // discard obsolete results and exceptions
                }
            }
            if (!HasGraph() || (result_.estimate != JobEstimateState::NotStarted &&
                                result_.estimate != JobEstimateState::Waiting)) return;
            if (busy) {
                result_.estimate = JobEstimateState::Waiting;
                return;
            }
            worker_ = launch(graph_, root_);
            result_.estimate = JobEstimateState::Running;
        } catch (const std::exception& error) {
            result_ = {};
            result_.estimate = JobEstimateState::Failed;
            result_.estimate_error = error.what();
        }
    }

private:
    std::string graph_;
    std::string root_;
    int type_ = -1;
    int device_ = -1;
    JobFitInputs result_;
    std::future<JobFitInputs> worker_;
};

}  // namespace cyxwiz
