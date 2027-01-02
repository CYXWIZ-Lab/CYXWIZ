#pragma once

#include "../../core/test_predictions_metrics.h"

#include <memory>
#include <optional>
#include <string>

namespace cyxwiz {

// UI-thread selection for Results > Test > A table. Keep the answer only
// while both the registered table and the chosen mapping still match.
class TestTableSelection {
public:
    enum class Action { Keep, Clear, Read };

    PredictionColumns& Select(const std::string& name, const std::shared_ptr<arrow::Table>& table) {
        const auto previous = owner_.lock();
        if (table && previous == table && columns_.dataset == name) return columns_;
        if (table || !columns_.dataset.empty()) {
            owner_ = table;
            columns_ = table ? GuessPredictionColumns(*table) : PredictionColumns{};
            if (table) columns_.dataset = name;
            replaced_ = true;
        }
        return columns_;
    }

    // Leaving the table releases its rows. Keep the column choices, but
    // ensure that returning to the same mapping asks for a fresh answer.
    bool ForgetRead() {
        if (!requested_) return false;
        requested_.reset();
        return true;
    }

    // Compare fields directly. Column names may contain any delimiter.
    Action Update() {
        if (!replaced_ && requested_ && requested_->truth == columns_.truth &&
            requested_->predicted == columns_.predicted && requested_->scores == columns_.scores &&
            requested_->positive == columns_.positive && requested_->numbers == columns_.numbers)
            return Action::Keep;
        replaced_ = false;
        if (columns_.truth.empty() || columns_.predicted.empty()) {
            if (!requested_) return Action::Keep;
            requested_.reset();
            return Action::Clear;
        }
        requested_ = columns_;
        return Action::Read;
    }

private:
    std::weak_ptr<arrow::Table> owner_;
    PredictionColumns columns_;
    std::optional<PredictionColumns> requested_;
    bool replaced_ = false;
};

}  // namespace cyxwiz
