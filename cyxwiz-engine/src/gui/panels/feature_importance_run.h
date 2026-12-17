#pragma once

#include <cyxwiz/feature_importance.h>
#include "../../core/model_decision.h"
#include <chrono>
#include <future>
#include <memory>
#include <optional>
#include <utility>

namespace cyxwiz {

class IExecutableModel;

// Only the UI thread owns the selection and the displayed result. A worker
// returns a value. An intervening edit invalidates even a still-running job.
// A result is for one model and its decision (threshold and calibration,
// Results > Test): a new decision scores rows to other classes, so it drops
// the result, as another model does.
class FeatureImportanceRun {
public:
    bool Busy() const { return pending_.valid(); }
    const auto& Result() const { return result_; }
    bool CanExport() const { return result_ && result_->success; }

    void Invalidate() {
        model_.reset();
        decision_ = {};
        result_.reset();
    }

    void Start(const std::shared_ptr<IExecutableModel>& model, const ModelDecision& decision,
               std::future<FeatureImportanceResult> pending) {
        result_.reset();
        model_ = model;
        decision_ = decision;
        pending_ = std::move(pending);
    }

    void Fail(const std::shared_ptr<IExecutableModel>& model, const ModelDecision& decision, std::string message) {
        model_ = model;
        decision_ = decision;
        result_.emplace().error_message = std::move(message);
    }

    void Refresh(const std::shared_ptr<IExecutableModel>& active, const ModelDecision& decision) {
        if (!active || model_.lock() != active || decision_ != decision) Invalidate();
        if (!Busy() || pending_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
        try {
            auto completed = pending_.get();
            if (!model_.expired()) result_ = std::move(completed);
        } catch (const std::exception& e) {
            if (!model_.expired()) Fail(active, decision, e.what());
        } catch (...) {
            if (!model_.expired()) Fail(active, decision, "Feature importance failed.");
        }
    }

private:
    std::weak_ptr<IExecutableModel> model_;
    ModelDecision decision_;
    std::optional<FeatureImportanceResult> result_;
    std::future<FeatureImportanceResult> pending_;
};

}  // namespace cyxwiz
