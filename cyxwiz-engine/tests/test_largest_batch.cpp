// The search for the largest batch size that fits (core/largest_batch.h) with
// steps that only pretend to train: it finds the size a device can hold from
// any first guess, in few tries; stops when told, when its time is up and on an
// error a smaller batch would not mend; and says what it found.

#include "core/largest_batch.h"
#include "core/model_memory_estimate.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using cyxwiz::BatchTry;
using cyxwiz::LargestBatchOutcome;
using cyxwiz::LargestBatchSearch;
using End = LargestBatchOutcome::End;

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "[PASS]" : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

BatchTry Is(BatchTry::Result result) {
    BatchTry tried;
    tried.result = result;
    return tried;
}

// A device that holds batches of up to `holds` rows, for a set of `rows`.
struct Device {
    int holds = 0;
    int rows = 1 << 24;
    std::vector<int> tried;
    LargestBatchSearch Search(int first) {
        LargestBatchSearch search;
        search.first = first;
        search.elapsed = [] { return 0.0; };
        search.step = [this](int batch_size, const std::function<bool()>&) {
            tried.push_back(batch_size);
            BatchTry result = Is(std::min(batch_size, rows) <= holds ? BatchTry::Result::Fits : BatchTry::Result::TooLarge);
            if (batch_size >= rows) result.every_row = rows;
            return result;
        };
        return search;
    }
};

void TestFinds() {
    size_t most_tries = 0;
    bool right = true, once = true;
    for (const int holds : {1, 2, 3, 7, 8, 31, 100, 129, 1000, 4097}) {
        for (const int first : {1, 8, 48, 96, 512}) {
            Device device;
            device.holds = holds;
            const LargestBatchOutcome found = SearchLargestBatch(device.Search(first));
            right = right && found.end == End::Found && found.batch_size <= holds && found.too_large > holds &&
                    found.too_large - found.batch_size <= std::max(1, found.batch_size / 8);
            std::vector<int> sizes = device.tried;
            std::sort(sizes.begin(), sizes.end());
            once = once && std::adjacent_find(sizes.begin(), sizes.end()) == sizes.end();
            if (first >= holds / 4 && first <= holds * 4) most_tries = std::max(most_tries, sizes.size());
        }
    }
    Check(right, "the size found fits, and one an eighth larger does not");
    Check(once, "no size is tried twice");
    Check(most_tries <= 7, "a first guess near the answer needs few tries (" + std::to_string(most_tries) + ")");

    Device device;
    device.holds = 100;
    const LargestBatchOutcome found = SearchLargestBatch(device.Search(64));
    Check(device.tried == std::vector<int>({64, 128, 96, 112, 104}) && found.batch_size == 96 && found.too_large == 104,
          "it doubles, then closes the gap with round sizes: " + LargestBatchWords(found));
    Check(LargestBatchWords(found) == "Batch size 96 fits; 104 is too large.", "and says both sizes");
}

void TestEveryRowAndNone() {
    Device device;
    device.holds = 5000;
    device.rows = 300;
    LargestBatchOutcome found = SearchLargestBatch(device.Search(64));
    Check(found.end == End::EveryRow && found.batch_size == 300 && device.tried.back() == 512,
          "a batch that holds every row ends the search: " + LargestBatchWords(found));
    Device one;
    one.holds = 5;
    one.rows = 1;
    found = SearchLargestBatch(one.Search(32));
    Check(found.end == End::EveryRow && found.batch_size == 1, "a set of one row has a batch of one");
    Device none;
    found = SearchLargestBatch(none.Search(8));
    Check(found.end == End::NothingFits && found.batch_size == 0 && none.tried == std::vector<int>({8, 4, 2, 1}),
          "it halves down to one row before it gives up: " + LargestBatchWords(found));
}

void TestStops() {
    Device device;
    device.holds = 100;
    LargestBatchSearch search = device.Search(16);
    search.cancelled = [&] { return device.tried.size() >= 2; };
    LargestBatchOutcome found = SearchLargestBatch(search);
    Check(found.end == End::Cancelled && found.batch_size == 32 && found.tries == 2,
          "Stop ends it with what it knows: " + LargestBatchWords(found));

    Device before;
    search = before.Search(16);
    search.cancelled = [] { return true; };
    found = SearchLargestBatch(search);
    Check(found.end == End::Cancelled && before.tried.empty() && found.batch_size == 0,
          "a Stop before it starts tries nothing: " + LargestBatchWords(found));

    // The step sees the time run out while it trains
    double seconds = 0.0;
    Device slow;
    slow.holds = 1000;
    search = slow.Search(16);
    search.seconds = 100.0;
    search.elapsed = [&] { return seconds; };
    const auto holds = search.step;
    search.step = [&](int batch_size, const std::function<bool()>& stop) {
        const BatchTry tried = holds(batch_size, stop);
        for (int second = 0; second < 40; ++second) {
            seconds += 1.0;
            if (stop()) return Is(BatchTry::Result::Stopped);
        }
        return tried;
    };
    found = SearchLargestBatch(search);
    Check(found.end == End::TimeLimit && found.batch_size == 32 && seconds == 100.0,
          "its time limit stops a try that is running: " + LargestBatchWords(found));
}

void TestFailures() {
    Device device;
    device.holds = 100;
    LargestBatchSearch search = device.Search(16);
    search.step = [](int batch_size, const std::function<bool()>&) {
        if (batch_size < 64) return Is(BatchTry::Result::Fits);
        throw std::runtime_error("the target column is empty.");
    };
    const LargestBatchOutcome found = SearchLargestBatch(search);
    Check(found.end == End::Failed && found.batch_size == 32 && found.too_large == 0,
          "an error that is not about memory ends it, and no size is called too large");
    Check(LargestBatchWords(found) ==
              "The model did not train with batch size 64: the target column is empty. Batch size 32 fits.",
          LargestBatchWords(found));

    Device rows;
    rows.holds = 100;
    search = rows.Search(64);
    const auto step = search.step;
    search.step = [&](int batch_size, const std::function<bool()>& stop) {
        BatchTry tried = step(batch_size, stop);
        tried.longest_read = batch_size != 96;
        return tried;
    };
    Check(Has(LargestBatchWords(SearchLargestBatch(search)), "choose a little less"),
          "a size tried without the longest rows says so");
}

void TestTold() {
    Device device;
    device.holds = 100;
    LargestBatchSearch search = device.Search(64);
    std::vector<int> sizes, fitted;
    search.on_try = [&](int batch_size, int fits) {
        sizes.push_back(batch_size);
        fitted.push_back(fits);
    };
    SearchLargestBatch(search);
    Check(sizes == device.tried && fitted == std::vector<int>({0, 64, 64, 96, 96}),
          "each try is told before it starts, with the largest size that fitted");
}

void TestFirstGuess() {
    cyxwiz::ModelMemoryEstimate estimate;
    estimate.available = true;
    estimate.batch_size = 10;
    estimate.parameter_bytes = estimate.gradient_bytes = 100;
    estimate.optimizer_bytes = 200;
    estimate.activation_bytes = 500;  // 50 a row
    estimate.backward_bytes = 500;    // 50 a row
    Check(cyxwiz::FirstBatchGuess(estimate, 10000, 7) == 64, "86 rows by the estimate: a first try of 64");
    Check(cyxwiz::FirstBatchGuess(estimate, 12000, 7) == 96, "104 rows: 96");
    estimate.optimizer_step_bytes = 6000;
    Check(cyxwiz::FirstBatchGuess(estimate, 10000, 7) == 48, "an optimizer step that needs more than the backward pass");
    Check(cyxwiz::FirstBatchGuess(estimate, 300, 7) == 1, "a model larger than the device is tried with one row");
    Check(cyxwiz::FirstBatchGuess(estimate, 0, 7) == 7, "without the device's free memory: the graph's batch size");
    estimate.available = false;
    Check(cyxwiz::FirstBatchGuess(estimate, 10000, 7) == 7, "without an estimate too");
}

}  // namespace

int main() {
    TestFinds();
    TestEveryRowAndNone();
    TestStops();
    TestFailures();
    TestTold();
    TestFirstGuess();
    std::printf(failures ? "%d check(s) failed\n" : "Largest batch passed\n", failures);
    return failures ? 1 : 0;
}
