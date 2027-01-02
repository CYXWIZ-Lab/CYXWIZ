#pragma once

// The largest batch size a device trains: tries batch sizes, each with real
// training steps, growing until one does not fit and then closing the gap. The
// search knows no device: the step is given to it. FindLargestBatch
// (batch_size_try.h) runs it for a graph and its data.

#include <cstdint>
#include <functional>
#include <string>

namespace cyxwiz {

struct ModelMemoryEstimate;

// What one try found.
struct BatchTry {
    enum class Result {
        Fits,
        TooLarge,  // the device or the computer ran out of memory
        Stopped,   // `stop` said so
        Failed,    // anything else: a smaller batch would not help
    };
    Result result = Result::Failed;
    std::string error;       // why it failed
    int every_row = 0;       // the training rows, when this one batch held them all
    bool longest_read = true;  // it trained on the data's longest row
};

struct LargestBatchSearch {
    int first = 1;           // the first size tried (FirstBatchGuess)
    double seconds = 120.0;  // no longer than this; a try still running is stopped
    // Tries a batch size. It leaves the device as it found it, and returns soon
    // after `stop` is true.
    std::function<BatchTry(int batch_size, const std::function<bool()>& stop)> step;
    std::function<bool()> cancelled;                      // the user's Stop; may be unset
    std::function<void(int batch_size, int fits)> on_try;  // before each try, with the largest that fitted (0: none)
    std::function<double()> elapsed;                      // seconds since the search began; unset: the clock
};

struct LargestBatchOutcome {
    enum class End {
        Found,        // the gap to one that does not fit is small enough
        EveryRow,     // one batch holds every training row
        NothingFits,  // not one row
        TimeLimit,
        Cancelled,
        Failed,
    };
    End end = End::Failed;
    int batch_size = 0;  // the largest that fitted; 0: none
    int too_large = 0;   // the smallest that did not; 0: none
    int tries = 0;
    bool longest_read = true;
    std::string error;
};

LargestBatchOutcome SearchLargestBatch(const LargestBatchSearch& search);

// The first size to try: what the estimate says fits in nine tenths of
// `free_bytes`. `otherwise` (the graph's own batch size) when either is not known.
int FirstBatchGuess(const ModelMemoryEstimate& estimate, uint64_t free_bytes, int otherwise);

// What the search found, in a sentence or two for its user.
std::string LargestBatchWords(const LargestBatchOutcome& outcome);

}  // namespace cyxwiz
