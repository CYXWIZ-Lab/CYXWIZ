#pragma once

// Which rows make which batch: the Data Loader's rules in one place, for every
// type of data (TOFIX222). It knows rows by number only, so a table, a set of
// pictures and a set of sounds are ordered by the same code.
//
// An epoch is made in this order, each step off unless its setting is on:
//   the rows used (a share, or one batch), the same every epoch
//   how often each comes: class balancing, or the weight column
//   the shuffle
//   rows of about one length together, then the batches shuffled
//   or, in place of those four: so many rows of each class in every batch
//   the batches: so many rows each, or as many as fit a length
//   so many batches an epoch, going round the rows again when they run out
//   each row's views, one beside the other
//
// An epoch is a function of its seed alone, so a run resumed inside one finds
// batch b as the straight run read it.

#include "loader_settings.h"

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace cyxwiz {

struct RowOrderSettings {
    LoaderSettings loader;
    int batch_size = 32;
    bool shuffle = true;
    bool drop_last = false;
    uint32_t seed = 42;  // the rows used, and the epochs begun without a seed
    // Class balancing: "none" (off), "oversample", "undersample" or
    // "weighted_sampler", and the rows a class gets (BalanceTargetCount).
    std::string balance_mode = "none";
    std::string balance_target = "max";
    uint32_t balance_seed = 42;

    bool Balances() const { return balance_mode != "none" && loader.rows != LoaderSettings::Rows::OneBatch; }
    // What an owner of the rows has to work out for these settings.
    bool ReadsClasses() const {
        return Balances() || loader.rows != LoaderSettings::Rows::All || loader.rows_per_class > 0;
    }
    bool ReadsLengths() const { return loader.similar_lengths || loader.batch_by == LoaderSettings::CountBy::Length; }
    bool operator==(const RowOrderSettings&) const = default;
};

// What is known of the rows, each by the row's number in its set; empty: not
// known. SetRows alone reads the classes and the weights; the owner keeps the
// lengths, which every epoch reads, for as long as the order.
struct RowFacts {
    std::span<const int> classes;    // below 0: none
    std::span<const float> lengths;  // 0 or more, in the unit batch_length is counted in
    std::span<const float> weights;  // how often a row is drawn, against the others
};

// Throw, in words for the user, for a weight no row can be drawn by, and when
// every Train row's is 0.
void CheckWeight(float weight, const std::string& column, uint64_t row);
[[noreturn]] void ThrowNoWeight(const std::string& column);

class RowOrder {
public:
    explicit RowOrder(RowOrderSettings settings = {});

    // The rows of the part, in file order; the owner keeps them too. Works out
    // once what every epoch needs. Throws, in words for the user, when a
    // setting cannot hold for these rows. The next epoch reads them.
    void SetRows(std::span<const size_t> rows, const RowFacts& facts = {});
    // What was asked for and changes nothing for these rows, in a sentence; or "".
    const std::string& Note() const { return note_; }

    // The epoch `seed` gives; without one the draws go on from the last epoch's.
    void BeginEpoch(uint64_t seed);
    void BeginEpoch();
    void SetDropLast(bool drop_last);

    // Known when the epoch begins, and fixed until the next one.
    size_t Batches() const { return batches_; }
    // The rows of one round, each as often as it comes, its views not counted;
    // and the rows kept by Rows to use, in file order (empty: all of them).
    size_t Rows() const { return order_.size(); }
    std::span<const uint32_t> UsedRows() const { return used_; }
    // The rows of batch `b`, a view that holds until the next call; none past
    // the end. Batches are asked for in rising order (some may be passed over).
    std::span<const uint32_t> Batch(size_t b);

    // Of the last Batch: the rows of this epoch before it, and a number for
    // its row `i` to draw that row's random changes from: the row's own, or,
    // where a row can come twice in an epoch, one no other place has.
    size_t Place() const { return before_; }
    int64_t DrawKey(size_t i) const;

    const RowOrderSettings& Settings() const { return settings_; }

private:
    size_t Count() const { return chosen_ ? used_.size() : rows_.size(); }
    uint32_t RowAt(size_t i) const { return chosen_ ? used_[i] : static_cast<uint32_t>(rows_[i]); }
    size_t Classes() const { return class_start_.empty() ? 0 : class_start_.size() - 1; }
    bool CountsLength() const { return settings_.loader.batch_by == LoaderSettings::CountBy::Length; }

    void ChooseRows();
    void GroupByClass();
    void WeighRows();

    void CountEpoch();
    size_t RoundBatches() const;
    void GoToRoundOf(size_t b);
    std::span<const uint32_t> RowsOf(size_t at) const;  // the round's batch read `at`th
    void DrawRound(std::mt19937& rng, std::mt19937& balance_rng);
    void DrawBalanced(std::mt19937& rng);
    void DrawWeighed(std::mt19937& rng);
    void SortBySimilarLength();
    void CutByLength();
    void DealClasses(std::mt19937& rng);
    void DealRowsOf(uint32_t c, std::mt19937& rng);

    RowOrderSettings settings_;
    std::span<const size_t> rows_;
    RowFacts facts_;
    std::string note_;

    // Worked out by SetRows.
    std::vector<uint32_t> used_;  // the rows used, in file order, when not all (chosen_)
    bool chosen_ = false;
    std::vector<uint32_t> class_rows_, class_start_;  // the rows by class, and where each class's start
    size_t class_target_ = 0;                         // rows a balanced class gets
    bool balanced_ = false;
    bool lengths_vary_ = false;
    // Walker's alias table: row i comes when the draw is below `keep` (of
    // 2^32), row `other` when it is not.
    struct Chance {
        uint32_t keep, other;
    };
    std::vector<Chance> chances_;

    // The epoch, one round of the rows at a time: the first is drawn from the
    // epoch's generators, each later one from later_rounds_ and its number, so
    // rounds can be passed over.
    std::mt19937 rng_, balance_rng_;
    uint64_t later_rounds_ = 0;
    size_t batches_ = 0;
    size_t round_ = 0, round_first_ = 0;  // the round held, and the number in the epoch of its first batch
    std::vector<uint32_t> order_;
    size_t width_ = 0;                   // rows a batch, when batch_start_ is empty
    std::vector<uint32_t> batch_start_;  // by length: where each batch starts, and the end
    size_t round_total_ = 0;             // the round's batches, a short last one too
    bool short_last_ = false;
    std::vector<uint32_t> batch_order_;  // which full batch is read when; empty: as they lie
    std::vector<uint32_t> views_;
    std::span<const uint32_t> batch_;
    size_t at_ = 0;                         // the last Batch's number in the round
    size_t round_before_ = 0, before_ = 0;  // the epoch's rows before the round, and before that batch
    size_t place_ = 0;                      // where its first row lies, over all rounds: no other batch has it
    bool comes_again_ = false;  // a row can come twice in the epoch

    // Working space, kept so that no epoch after the first allocates.
    std::vector<uint64_t> sort_keys_;
    std::vector<uint32_t> sort_rows_;
    std::vector<uint32_t> deck_, dealt_, class_queue_, in_batch_;
};

}  // namespace cyxwiz
