#include "sparse_feature_dataset_batcher.h"
#include "class_balance.h"
#include "cyxwiz/portable_random.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <map>
#include <utility>
#include <vector>

namespace cyxwiz {

void SparseFeatureDatasetBatcher::RebuildBalancedIndices() {
    if (!balance_classes_ || balance_mode_ == "none" ||
        split_phase_ != BatcherPhase::Train || !is_training_ ||
        !dataset_->GetLabels() || base_indices_.empty()) {
        return;
    }

    std::map<int64_t, std::vector<int64_t>> by_label;
    for (int64_t row : base_indices_) {
        by_label[ReadLabel(row, true).class_index].push_back(row);
    }
    if (by_label.size() < 2) {
        spdlog::warn(
            "SparseFeatureDatasetBatcher: class balancing requested but "
            "the train split has fewer than two labels");
        return;
    }

    std::vector<size_t> class_counts;
    class_counts.reserve(by_label.size());
    for (const auto& entry : by_label) {
        class_counts.push_back(entry.second.size());
    }
    const size_t target_count = BalanceTargetCount(std::move(class_counts), balance_target_);

    // balance_rng_: the epoch's (BeginEpoch) or the constructor's draw
    // continued, never a count of rebuilds (TAB-20)
    // Keep base_indices_ intact. The per-class buckets are local to this
    // rebuild, and the current index allocation can hold the next order.
    if (balance_mode_ == "undersample") {
        indices_.clear();
        for (auto& entry : by_label) {
            auto& rows = entry.second;
            cyxwiz::portable::Shuffle(rows.begin(), rows.end(), balance_rng_);
            const size_t keep = std::min(target_count, rows.size());
            indices_.insert(indices_.end(), rows.begin(), rows.begin() + keep);
        }
    } else if (balance_mode_ == "weighted_sampler") {
        // Keep the map's sorted class order and the two draws per row.
        std::vector<const std::vector<int64_t>*> choices;
        choices.reserve(by_label.size());
        for (const auto& entry : by_label) {
            choices.push_back(&entry.second);
        }
        indices_.clear();
        for (size_t sample = 0; sample < base_indices_.size(); ++sample) {
            const auto& rows = *choices[cyxwiz::portable::Below(balance_rng_, choices.size())];
            indices_.push_back(rows[cyxwiz::portable::Below(balance_rng_, rows.size())]);
        }
    } else {
        if (balance_mode_ != "oversample") {
            spdlog::warn(
                "SparseFeatureDatasetBatcher: unsupported balance_mode='{}'; "
                "using oversample",
                balance_mode_);
        }
        indices_.reserve(OversampledRowCount(by_label.size(), target_count, indices_.max_size()));
        indices_.clear();
        for (auto& entry : by_label) {
            auto& rows = entry.second;
            cyxwiz::portable::Shuffle(rows.begin(), rows.end(), balance_rng_);
            for (size_t sample = 0; sample < target_count; ++sample) {
                indices_.push_back(rows[sample % rows.size()]);
            }
        }
    }
}

} // namespace cyxwiz
