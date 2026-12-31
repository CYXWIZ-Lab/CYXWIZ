#include "largest_batch.h"

#include "model_memory_estimate.h"

#include <algorithm>
#include <chrono>
#include <exception>

namespace cyxwiz {
namespace {

constexpr int kMostRows = 1 << 24;

// A round number strictly between the two: a multiple of the largest power of
// two that fits in half the gap.
int Between(int fits, int too_large) {
    const int gap = too_large - fits;
    int round = 1;
    while (round * 2 <= gap / 2) round *= 2;
    const int middle = (fits + gap / 2) / round * round;
    return middle > fits ? middle : middle + round;
}

}  // namespace

LargestBatchOutcome SearchLargestBatch(const LargestBatchSearch& search) {
    using End = LargestBatchOutcome::End;
    const auto began = std::chrono::steady_clock::now();
    const auto cancelled = [&] { return search.cancelled && search.cancelled(); };
    const auto out_of_time = [&] {
        const double seconds =
            search.elapsed ? search.elapsed()
                           : std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        return seconds >= search.seconds;
    };
    const std::function<bool()> stop = [&] { return cancelled() || out_of_time(); };

    LargestBatchOutcome out;
    const auto ended = [&](End end) {
        out.end = end;
        return out;
    };
    int next = std::clamp(search.first, 1, kMostRows);
    while (true) {
        if (stop()) return ended(cancelled() ? End::Cancelled : End::TimeLimit);
        if (search.on_try) search.on_try(next, out.batch_size);
        ++out.tries;
        BatchTry tried;
        try {
            tried = search.step(next, stop);
        } catch (const std::exception& e) {
            tried.error = e.what();
        }
        switch (tried.result) {
            case BatchTry::Result::Stopped:
                return ended(cancelled() ? End::Cancelled : End::TimeLimit);
            case BatchTry::Result::Failed:
                while (!tried.error.empty() && tried.error.back() == '.') tried.error.pop_back();
                out.error = "batch size " + std::to_string(next) + ": " + tried.error;
                return ended(End::Failed);
            case BatchTry::Result::TooLarge:
                out.too_large = next;
                break;
            case BatchTry::Result::Fits:
                out.longest_read = out.longest_read && tried.longest_read;
                out.batch_size = tried.every_row > 0 ? std::min(next, tried.every_row) : next;
                if (tried.every_row > 0) return ended(End::EveryRow);
                break;
        }
        if (out.too_large == 0) {
            if (next == kMostRows) return ended(End::Found);
            next = std::min(next * 2, kMostRows);
        } else if (out.batch_size == 0) {
            if (out.too_large == 1) return ended(End::NothingFits);
            next = out.too_large / 2;
        } else {
            if (out.too_large - out.batch_size <= std::max(1, out.batch_size / 8)) return ended(End::Found);
            next = Between(out.batch_size, out.too_large);
        }
    }
}

int FirstBatchGuess(const ModelMemoryEstimate& estimate, uint64_t free_bytes, int otherwise) {
    otherwise = std::max(1, otherwise);
    if (!estimate.available || estimate.batch_size <= 0 || free_bytes == 0) return otherwise;
    const double rows = estimate.batch_size;
    const double room = 0.9 * static_cast<double>(free_bytes) -
                        static_cast<double>(estimate.parameter_bytes + estimate.gradient_bytes +
                                            estimate.optimizer_bytes + estimate.state_bytes);
    const double kept_a_row = static_cast<double>(estimate.activation_bytes) / rows;
    const double backward_a_row = static_cast<double>(estimate.backward_bytes) / rows;
    if (kept_a_row + backward_a_row <= 0.0) return otherwise;
    double most = room / (kept_a_row + backward_a_row);
    if (kept_a_row > 0.0) most = std::min(most, (room - static_cast<double>(estimate.optimizer_step_bytes)) / kept_a_row);
    if (most < 1.0) return 1;
    // Rounded down to a power of two or one and a half of it
    const int guess = static_cast<int>(std::min<double>(most, kMostRows));
    int power = 1;
    while (power * 2 <= guess) power *= 2;
    return power + (power >= 2 && guess >= power + power / 2 ? power / 2 : 0);
}

std::string LargestBatchWords(const LargestBatchOutcome& outcome) {
    using End = LargestBatchOutcome::End;
    const std::string size = std::to_string(outcome.batch_size);
    const bool any = outcome.batch_size > 0;
    const std::string larger =
        outcome.too_large > 0 ? "; " + std::to_string(outcome.too_large) + " is too large" : "; larger ones were not tried";
    std::string words;
    switch (outcome.end) {
        case End::Found:
            words = "Batch size " + size + " fits" + (outcome.too_large > 0 ? larger : "") + ".";
            break;
        case End::EveryRow:
            words = "One batch can hold all " + size + " training rows.";
            break;
        case End::NothingFits:
            return "Not even one row fits on this device. Make the model or its input smaller, or train on a device with "
                   "more memory.";
        case End::TimeLimit:
            words = any ? "Batch size " + size + " fits" + larger + ". The time was up before the search ended."
                        : "The time was up before any batch size fitted. Search again with more time.";
            break;
        case End::Cancelled:
            words = any ? "Stopped. Batch size " + size + " fits" + larger + "." : "Stopped before any batch size fitted.";
            break;
        case End::Failed:
            words = "The model did not train with " + outcome.error + ".";
            if (any) words += " Batch size " + size + " fits.";
            break;
    }
    if (any && !outcome.longest_read) words += " The longest rows were not all read, so choose a little less.";
    return words;
}

}  // namespace cyxwiz
