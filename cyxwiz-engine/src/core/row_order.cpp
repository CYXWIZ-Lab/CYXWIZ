#include "row_order.h"

#include "batch_cursor.h"
#include "class_balance.h"
#include "cyxwiz/portable_random.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace cyxwiz {

namespace {

using Rows = LoaderSettings::Rows;

constexpr size_t kMostRows = std::numeric_limits<uint32_t>::max();
// Rows are sorted by length inside pools of this many batches, and a set of few
// batches in two pools, so that which rows meet changes from epoch to epoch.
// Two and not more: 400 clips of 0.2 to 1.3 s in batches of 32 are 49% filler
// unsorted, 32% in four pools, 21% in two.
constexpr size_t kPoolBatches = 50, kLeastPools = 2;

template <typename Vector>
void ShuffleAll(Vector& values, std::mt19937& rng) {
    portable::Shuffle(values.begin(), values.end(), rng);
}

}  // namespace

void CheckWeight(float weight, const std::string& column, uint64_t row) {
    if (weight >= 0.0f && std::isfinite(weight)) return;
    throw std::invalid_argument("the Weight column '" + column + "' holds " +
                                (std::isnan(weight) ? "no number" : std::to_string(weight)) + " in row " +
                                std::to_string(row) + ": a weight is a number, 0 or more.");
}

void ThrowNoWeight(const std::string& column) {
    throw std::invalid_argument("the Weight column '" + column + "' is 0 for every Train row: no row would be drawn.");
}

RowOrder::RowOrder(RowOrderSettings settings)
    : settings_(std::move(settings)), rng_(settings_.seed), balance_rng_(settings_.balance_seed) {}

void RowOrder::SetRows(std::span<const size_t> rows, const RowFacts& facts) {
    const LoaderSettings& loader = settings_.loader;
    rows_ = rows;
    facts_ = facts;
    note_.clear();
    used_.clear();
    chosen_ = balanced_ = lengths_vary_ = false;
    class_rows_.clear();
    class_start_.clear();
    chances_.clear();
    if (rows.empty()) return;  // a set wired as Validation or Test trains nothing: nothing to refuse
    if (rows.size() > kMostRows || *std::max_element(rows.begin(), rows.end()) > kMostRows)
        throw std::overflow_error("a Data Loader reads at most 4,294,967,295 rows");

    if (loader.rows_per_class > 0 && facts.classes.empty())
        throw std::invalid_argument("Rows per class needs the class of every row, and this data has none: set Rows per class to 0.");
    if (loader.batch_by == LoaderSettings::CountBy::Length && facts.lengths.empty())
        throw std::invalid_argument("Count by is Length, and the rows of this data have no length of their own: set Count by to Rows.");
    if (!loader.weight_column.empty() && facts.weights.empty())
        throw std::invalid_argument("the Weight column '" + loader.weight_column +
                                    "' cannot be read: this data has no column of numbers. Clear the Weight column.");

    if (loader.rows != Rows::All) ChooseRows();

    if (settings_.Balances() || loader.rows_per_class > 0) GroupByClass();
    if (loader.rows_per_class > 0 && Classes() < 2)
        throw std::invalid_argument("Rows per class puts at least two classes in a batch, and the Train rows have " +
                                    std::string(Classes() ? "one" : "none") + ": set Rows per class to 0.");
    if (settings_.Balances()) {
        balanced_ = Classes() > 1;
        if (balanced_) {
            std::vector<size_t> counts(Classes());
            for (size_t c = 0; c < counts.size(); ++c) counts[c] = class_start_[c + 1] - class_start_[c];
            class_target_ = BalanceTargetCount(std::move(counts), settings_.balance_target);
            // Any other word oversamples (DrawBalanced).
            if (settings_.balance_mode != "undersample" && settings_.balance_mode != "weighted_sampler") {
                (void)OversampledRowCount(Classes(), class_target_, kMostRows);
                if (settings_.balance_mode != "oversample")
                    note_ = "'" + settings_.balance_mode + "' is no way to balance the classes: they are oversampled.";
            }
        } else {
            class_rows_.clear();
            note_ = "Balance training classes changes nothing: the Train rows have fewer than two classes.";
        }
    }
    if (!loader.weight_column.empty() && loader.rows != Rows::OneBatch) WeighRows();

    if (settings_.ReadsLengths() && !facts.lengths.empty()) {
        float least = std::numeric_limits<float>::max(), most = 0.0f;
        for (size_t i = 0; i < Count(); ++i) {
            const float length = facts.lengths[RowAt(i)];
            if (!(length >= 0.0f) || !std::isfinite(length))
                throw std::invalid_argument("row " + std::to_string(RowAt(i)) + " has no length");
            least = std::min(least, length);
            most = std::max(most, length);
        }
        lengths_vary_ = least < most;
    }
    facts_.classes = {};
    facts_.weights = {};
}

// By class where the classes are known, each class's rows drawn evenly in one
// walk through the part, so those kept stay in file order.
void RowOrder::ChooseRows() {
    const LoaderSettings& loader = settings_.loader;
    const auto class_of = [&](size_t i) {  // 0: none
        return facts_.classes.empty() ? size_t{0} : static_cast<size_t>(std::max(facts_.classes[rows_[i]], -1) + 1);
    };
    // The one batch is not drawn by weight, but a row of weight 0 never comes.
    const auto comes = [&](size_t i) {
        return loader.rows != Rows::OneBatch || loader.weight_column.empty() || facts_.weights[rows_[i]] > 0.0f;
    };
    std::vector<uint32_t> left;
    for (size_t i = 0; i < rows_.size(); ++i) {
        if (!comes(i)) continue;
        const size_t c = class_of(i);
        if (c >= left.size()) left.resize(c + 1, 0);
        ++left[c];
    }
    if (left.empty()) ThrowNoWeight(loader.weight_column);

    std::seed_seq seed{settings_.seed, uint32_t{1}};
    std::mt19937 rng(seed);
    std::vector<uint32_t> take(left.size(), 0);
    const auto batch = static_cast<size_t>(std::max(0, settings_.batch_size));
    if (loader.rows == Rows::Share) {
        for (size_t c = 0; c < left.size(); ++c)
            if (left[c]) take[c] = static_cast<uint32_t>(std::max<long long>(1, std::llround(loader.rows_share * left[c])));
    } else if (loader.rows_per_class > 0) {
        std::vector<uint32_t> classes;
        for (uint32_t c = 1; c < left.size(); ++c)
            if (left[c]) classes.push_back(c);
        ShuffleAll(classes, rng);
        classes.resize(std::min(classes.size(), batch / static_cast<size_t>(loader.rows_per_class)));
        for (const uint32_t c : classes) take[c] = std::min(left[c], static_cast<uint32_t>(loader.rows_per_class));
    } else {
        // The classes' shares of one batch, the rows over to the largest remainders.
        const uint64_t n = std::accumulate(left.begin(), left.end(), uint64_t{0}), wanted = std::min<uint64_t>(batch, n);
        std::vector<uint32_t> by_remainder(left.size());
        std::iota(by_remainder.begin(), by_remainder.end(), 0u);
        uint64_t over = wanted;
        for (size_t c = 0; c < left.size(); ++c) {
            take[c] = static_cast<uint32_t>(wanted * left[c] / n);
            over -= take[c];
        }
        std::stable_sort(by_remainder.begin(), by_remainder.end(),
                         [&](uint32_t a, uint32_t b) { return wanted * left[a] % n > wanted * left[b] % n; });
        for (size_t i = 0; i < over; ++i) ++take[by_remainder[i]];
    }

    used_.reserve(std::accumulate(take.begin(), take.end(), size_t{0}));
    for (size_t i = 0; i < rows_.size(); ++i) {
        if (!comes(i)) continue;
        const size_t c = class_of(i);
        if (portable::Below(rng, left[c]--) >= take[c]) continue;
        --take[c];
        used_.push_back(static_cast<uint32_t>(rows_[i]));
    }
    chosen_ = true;

    if (loader.rows == Rows::OneBatch && CountsLength()) {
        // As many of them as fit the length, whichever the file has first.
        ShuffleAll(used_, rng);
        order_.swap(used_);
        CutByLength();
        order_.resize(batch_start_[1]);
        order_.swap(used_);
        std::sort(used_.begin(), used_.end());
    }
}

void RowOrder::GroupByClass() {
    const auto class_of = [&](size_t i) { return facts_.classes.empty() ? -1 : facts_.classes[RowAt(i)]; };
    std::vector<uint32_t> at;  // by class: how many, then where the next of its rows goes
    for (size_t i = 0; i < Count(); ++i) {
        const int c = class_of(i);
        if (c < 0) continue;
        if (static_cast<size_t>(c) >= at.size()) at.resize(static_cast<size_t>(c) + 1, 0);
        ++at[static_cast<size_t>(c)];
    }
    // The classes that have rows, one after another in the order of their numbers.
    class_start_.assign(1, 0);
    for (uint32_t& count : at) {
        const uint32_t first = class_start_.back();
        if (count) class_start_.push_back(first + count);
        count = first;
    }
    class_rows_.resize(class_start_.back());
    for (size_t i = 0; i < Count(); ++i)
        if (const int c = class_of(i); c >= 0) class_rows_[at[static_cast<size_t>(c)]++] = RowAt(i);
}

void RowOrder::WeighRows() {
    const std::string& column = settings_.loader.weight_column;
    const size_t n = Count();
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float weight = facts_.weights[RowAt(i)];
        CheckWeight(weight, column, RowAt(i));
        sum += weight;
    }
    if (!(sum > 0.0)) ThrowNoWeight(column);

    // Vose's table: each row below the mean is filled up by one above it.
    std::vector<double> share(n);
    std::vector<uint32_t> work(n);  // from the front the rows below the mean, from the back the others
    size_t below = 0, above = n;
    chances_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const auto row = static_cast<uint32_t>(i);
        share[i] = facts_.weights[RowAt(i)] * static_cast<double>(n) / sum;
        chances_[i] = {std::numeric_limits<uint32_t>::max(), row};
        (share[i] < 1.0 ? work[below++] : work[--above]) = row;
    }
    while (below > 0 && above < n) {
        const uint32_t small = work[--below], large = work[above];
        chances_[small] = {static_cast<uint32_t>(share[small] * 4294967296.0), large};
        share[large] -= 1.0 - share[small];
        if (share[large] >= 1.0) continue;
        ++above;
        work[below++] = large;
    }
}

void RowOrder::BeginEpoch(uint64_t seed) {
    rng_.seed(static_cast<uint32_t>(seed));
    balance_rng_.seed(static_cast<uint32_t>(seed ^ 0x9E3779B97F4A7C15ull));
    BeginEpoch();
}

void RowOrder::BeginEpoch() {
    round_ = round_first_ = round_before_ = at_ = before_ = place_ = 0;
    batch_ = {};
    DrawRound(rng_, balance_rng_);
    if (settings_.loader.batches_per_epoch > 0) later_rounds_ = portable::Bits64(rng_);
    CountEpoch();
}

void RowOrder::SetDropLast(bool drop_last) {
    settings_.drop_last = drop_last;
    CountEpoch();
}

void RowOrder::CountEpoch() {
    const LoaderSettings& loader = settings_.loader;
    const size_t round = RoundBatches();
    batches_ = round && loader.batches_per_epoch > 0 ? static_cast<size_t>(loader.batches_per_epoch) : round;
    comes_again_ = balanced_ || !chances_.empty() || loader.rows_per_class > 0 || loader.views_per_row > 1 || batches_ > round;
}

// Drop last leaves the short batch out, but not the only batch of a round that
// the epoch goes on to, nor the one batch a run was asked to learn.
size_t RowOrder::RoundBatches() const {
    const bool drop = settings_.drop_last && short_last_ && settings_.loader.rows != Rows::OneBatch &&
                      (round_total_ > 1 || round_ == 0);
    return round_total_ - (drop ? 1 : 0);
}

std::span<const uint32_t> RowOrder::Batch(size_t b) {
    if (b >= batches_) return batch_ = {};
    if (b < round_first_) throw std::logic_error("RowOrder: a batch was asked for after a later round's");
    GoToRoundOf(b);
    if (b - round_first_ < at_) {
        at_ = 0;
        before_ = round_before_;
    }
    for (; at_ < b - round_first_; ++at_) before_ += RowsOf(at_).size();
    batch_ = RowsOf(at_);
    place_ = round_ * order_.size() + static_cast<size_t>(batch_.data() - order_.data());
    const int views = settings_.loader.views_per_row;
    if (views <= 1) return batch_;
    views_.clear();
    for (const uint32_t row : batch_) views_.insert(views_.end(), static_cast<size_t>(views), row);
    return batch_ = views_;
}

std::span<const uint32_t> RowOrder::RowsOf(size_t at) const {
    if (at < batch_order_.size()) at = batch_order_[at];
    const size_t first = batch_start_.empty() ? at * width_ : batch_start_[at];
    const size_t end = batch_start_.empty() ? std::min(first + width_, order_.size()) : batch_start_[at + 1];
    return std::span<const uint32_t>(order_).subspan(first, end - first);
}

int64_t RowOrder::DrawKey(size_t i) const {
    if (!comes_again_) return batch_[i];
    const uint64_t place = static_cast<uint64_t>(place_) * static_cast<uint64_t>(settings_.loader.views_per_row) + i;
    return static_cast<int64_t>((place + 1) << 32 | batch_[i]);
}

void RowOrder::GoToRoundOf(size_t b) {
    while (b - round_first_ >= RoundBatches()) {
        // Cut by length, rounds can differ in their number of batches.
        const size_t rounds = batch_start_.empty() ? (b - round_first_) / RoundBatches() : 1;
        round_before_ += rounds * (batch_start_.empty() ? std::min(RoundBatches() * width_, order_.size()) : batch_start_[RoundBatches()]);
        before_ = round_before_;
        at_ = 0;
        round_first_ += rounds * RoundBatches();
        round_ += rounds;
        std::seed_seq seed{static_cast<uint32_t>(later_rounds_ >> 32), static_cast<uint32_t>(later_rounds_),
                           static_cast<uint32_t>(round_)};
        std::mt19937 rng(seed);
        std::mt19937 balance_rng(static_cast<uint32_t>(rng()));
        DrawRound(rng, balance_rng);
    }
}

void RowOrder::DrawRound(std::mt19937& rng, std::mt19937& balance_rng) {
    const LoaderSettings& loader = settings_.loader;
    order_.clear();
    batch_start_.clear();
    batch_order_.clear();
    width_ = static_cast<size_t>(std::max(0, settings_.batch_size));
    round_total_ = 0;
    short_last_ = false;
    if (Count() == 0 || width_ == 0) return;

    if (loader.rows_per_class > 0) {
        DealClasses(rng);
        round_total_ = order_.size() / width_;
        return;
    }
    if (!chances_.empty()) {
        DrawWeighed(balance_rng);
    } else {
        if (balanced_) {
            DrawBalanced(balance_rng);
        } else if (chosen_) {
            order_ = used_;
        } else {
            order_.resize(rows_.size());
            std::transform(rows_.begin(), rows_.end(), order_.begin(), [](size_t row) { return static_cast<uint32_t>(row); });
        }
        if (settings_.shuffle) ShuffleAll(order_, rng);
    }

    const bool similar = loader.similar_lengths && lengths_vary_;
    if (similar) SortBySimilarLength();
    if (CountsLength()) {
        // Begun anywhere in the sorted rows, or the short batch at the end
        // would hold the longest of them, or the shortest, in every epoch.
        if (similar && settings_.shuffle)
            std::rotate(order_.begin(), order_.begin() + portable::Below(rng, order_.size()), order_.end());
        CutByLength();
        round_total_ = batch_start_.size() - 1;
    } else {
        round_total_ = CountBatches(order_.size(), width_, false);
        short_last_ = order_.size() % width_ != 0;
    }
    if (similar && settings_.shuffle) {
        batch_order_.resize(round_total_ - (short_last_ ? 1 : 0));
        std::iota(batch_order_.begin(), batch_order_.end(), 0u);
        ShuffleAll(batch_order_, rng);
    }
}

// The draws of ArrowDatasetBatcher::RebuildBalancedIndices, one for one: the
// classes in the order of their numbers, each one's rows shuffled in place.
void RowOrder::DrawBalanced(std::mt19937& rng) {
    if (settings_.balance_mode == "weighted_sampler") {
        order_.resize(Count());
        for (uint32_t& row : order_) {
            const size_t c = portable::Below(rng, Classes());
            row = class_rows_[class_start_[c] + portable::Below(rng, class_start_[c + 1] - class_start_[c])];
        }
        return;
    }
    const bool fewer = settings_.balance_mode == "undersample";
    size_t served = 0, room = 0;
    for (size_t c = 0; c < Classes(); ++c) {
        const size_t own = class_start_[c + 1] - class_start_[c];
        room = std::max(room, served + own);
        served += fewer ? std::min(class_target_, own) : class_target_;
    }
    order_.resize(std::max(room, served));
    size_t at = 0;
    for (size_t c = 0; c < Classes(); ++c) {
        const size_t own = class_start_[c + 1] - class_start_[c];
        const auto first = order_.begin() + static_cast<std::ptrdiff_t>(at);
        std::copy_n(class_rows_.begin() + class_start_[c], own, first);
        portable::Shuffle(first, first + static_cast<std::ptrdiff_t>(own), rng);
        const size_t wanted = fewer ? std::min(class_target_, own) : class_target_;
        for (size_t i = own; i < wanted; ++i) order_[at + i] = order_[at + i - own];  // round again in the same order
        at += wanted;
    }
    order_.resize(at);
}

void RowOrder::DrawWeighed(std::mt19937& rng) {
    order_.resize(Count());
    for (uint32_t& row : order_) {
        const size_t i = portable::Below(rng, chances_.size());
        row = RowAt(static_cast<uint32_t>(rng()) < chances_[i].keep ? i : chances_[i].other);
    }
}

void RowOrder::SortBySimilarLength() {
    // By rows, the rows of a short last batch stay out, or Drop last would
    // always leave out the longest.
    const size_t end = CountsLength() ? order_.size() : order_.size() - order_.size() % width_;
    const size_t pool = width_ * std::clamp<size_t>(order_.size() / (width_ * kLeastPools), 1, kPoolBatches);
    bool falling = false;  // every other pool, so that a batch across two pools holds one length too
    for (size_t first = 0; first < end; first += pool, falling = !falling) {
        const auto at = order_.begin() + static_cast<std::ptrdiff_t>(first);
        sort_rows_.assign(at, at + static_cast<std::ptrdiff_t>(std::min(pool, end - first)));
        sort_keys_.resize(sort_rows_.size());
        for (size_t i = 0; i < sort_rows_.size(); ++i) {
            // A length of 0 or more sorts as its bits do; ties stay as shuffled.
            const uint32_t length = std::bit_cast<uint32_t>(facts_.lengths[sort_rows_[i]] + 0.0f);
            sort_keys_[i] = static_cast<uint64_t>(falling ? ~length : length) << 32 | i;
        }
        std::sort(sort_keys_.begin(), sort_keys_.end());
        for (size_t i = 0; i < sort_rows_.size(); ++i) order_[first + i] = sort_rows_[static_cast<uint32_t>(sort_keys_[i])];
    }
}

void RowOrder::CutByLength() {
    const double limit = settings_.loader.batch_length * (1.0 + 1e-6);  // the lengths are rounded to float
    const auto most = static_cast<size_t>(std::max(1, settings_.batch_size));
    const auto fits = [&](size_t rows, double longest) { return rows <= most && static_cast<double>(rows) * longest <= limit; };
    batch_start_.assign(1, 0);
    double longest = 0.0;
    for (size_t i = 0; i < order_.size(); ++i) {
        const double length = facts_.lengths[order_[i]];
        const size_t rows = i - batch_start_.back();
        if (rows > 0 && !fits(rows + 1, std::max(longest, length))) {
            batch_start_.push_back(static_cast<uint32_t>(i));
            longest = 0.0;
        }
        longest = std::max(longest, length);
    }
    short_last_ = fits(order_.size() - batch_start_.back() + 1, longest);
    batch_start_.push_back(static_cast<uint32_t>(order_.size()));
}

// Every batch full: batch_size / rows_per_class classes (all of them when there
// are fewer), taken from a shuffled queue that is shuffled again when it runs out.
void RowOrder::DealClasses(std::mt19937& rng) {
    const auto rows = static_cast<size_t>(settings_.loader.rows_per_class);
    const size_t classes = Classes(), classes_a_batch = std::min(std::max<size_t>(1, width_ / rows), classes);
    width_ = classes_a_batch * rows;
    const size_t batches = CountBatches(class_rows_.size(), width_, false);

    deck_ = class_rows_;
    dealt_.resize(classes);
    for (size_t c = 0; c < classes; ++c) dealt_[c] = class_start_[c + 1] - class_start_[c];  // shuffled when first dealt
    class_queue_.resize(classes);
    std::iota(class_queue_.begin(), class_queue_.end(), 0u);
    in_batch_.assign(classes, 0);
    order_.reserve(batches * width_);
    size_t next = classes;
    for (uint32_t batch = 1; batch <= batches; ++batch) {
        for (size_t i = 0; i < classes_a_batch; ++i) {
            if (next == classes) {
                ShuffleAll(class_queue_, rng);
                next = 0;
            }
            // A class this batch has from before the shuffle waits its turn.
            size_t at = next;
            while (in_batch_[class_queue_[at]] == batch) ++at;
            std::swap(class_queue_[next], class_queue_[at]);
            const uint32_t c = class_queue_[next++];
            in_batch_[c] = batch;
            DealRowsOf(c, rng);
        }
    }
}

// The next rows of class `c`; its rows are shuffled again when all were dealt,
// those this batch has once more than the others behind them. A class of fewer
// rows gives each as often as another, or once more.
void RowOrder::DealRowsOf(uint32_t c, std::mt19937& rng) {
    const auto wanted = static_cast<size_t>(settings_.loader.rows_per_class);
    const auto deck = deck_.begin() + class_start_[c];
    const size_t own = class_start_[c + 1] - class_start_[c];
    for (size_t taken = 0; taken < wanted; ++taken) {
        if (dealt_[c] == own) {
            const size_t others = own - taken % own;
            portable::Shuffle(deck, deck + static_cast<std::ptrdiff_t>(others), rng);
            if (others < own)
                portable::Shuffle(deck + static_cast<std::ptrdiff_t>(std::min(wanted - taken, others)),
                                  deck + static_cast<std::ptrdiff_t>(own), rng);
            dealt_[c] = 0;
        }
        order_.push_back(deck[dealt_[c]++]);
    }
}

}  // namespace cyxwiz
