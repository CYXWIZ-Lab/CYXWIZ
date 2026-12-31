#include "split_row_order.h"

#include "graph_compiler.h"

#include <spdlog/spdlog.h>

#include <utility>

namespace cyxwiz {

RowOrderSettings LoaderRowOrder(const TrainingConfiguration& config, int batch_size) {
    RowOrderSettings settings;
    settings.loader = config.loader;
    settings.batch_size = batch_size;
    settings.shuffle = config.shuffle;
    settings.drop_last = config.drop_last;
    settings.seed = static_cast<uint32_t>(config.dataloader_seed);
    if (config.balance_classes && !UsesContinuousTargetMetrics(config)) {
        settings.balance_mode = config.balance_mode;
        settings.balance_target = config.balance_target;
        settings.balance_seed = static_cast<uint32_t>(config.balance_seed);
    }
    return settings;
}

namespace {

// Validation and Test: every row once, in file order. A length a Train batch
// may not pass holds for them too, unless they have a batch size of their own.
RowOrderSettings HeldOutOrder(const RowOrderSettings& train) {
    RowOrderSettings settings;
    settings.batch_size = train.loader.ValidationBatchSize(train.batch_size);
    settings.shuffle = false;
    if (train.loader.validation_batch_size == 0) {
        settings.loader.batch_by = train.loader.batch_by;
        settings.loader.batch_length = train.loader.batch_length;
    }
    return settings;
}

RowOrderSettings PlainOrder(int batch_size, bool shuffle, uint32_t seed) {
    RowOrderSettings settings;
    settings.batch_size = batch_size;
    settings.shuffle = shuffle;
    settings.seed = seed;
    return settings;
}

}  // namespace

SplitRowOrder::SplitRowOrder(const char* name, int batch_size, bool shuffle, uint32_t shuffle_seed)
    : name_(name), train_(PlainOrder(batch_size, shuffle, shuffle_seed)), held_out_(HeldOutOrder(train_.Settings())) {}

void SplitRowOrder::SetParts(SampleSplitParts parts) {
    parts_ = std::move(parts);
    SetTrainRows();
}

void SplitRowOrder::SetTrainRows() {
    train_.SetRows(parts_.train, facts_);
    if (train_.Note() != warned_ && !train_.Note().empty()) spdlog::warn("{}: {}", name_, train_.Note());
    warned_ = train_.Note();
}

void SplitRowOrder::SetLoader(const RowOrderSettings& settings, const RowFacts& facts) {
    held_out_ = RowOrder(HeldOutOrder(settings));
    train_ = RowOrder(settings);
    facts_ = facts;
    SetTrainRows();
    Reset();
}

std::optional<uint64_t> SplitRowOrder::Reset() {
    next_ = 0;
    reads_train_ = phase_ == BatcherPhase::Train;
    if (!reads_train_) {
        held_out_.SetRows(Part(phase_), facts_);
        held_out_.BeginEpoch();
        return std::nullopt;
    }
    const std::optional<uint64_t> seed = std::exchange(epoch_seed_, std::nullopt);
    if (seed) train_.BeginEpoch(*seed);
    else train_.BeginEpoch();
    return seed;
}

}  // namespace cyxwiz
