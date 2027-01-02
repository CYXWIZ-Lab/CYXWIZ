// Which rows make which batch (core/row_order.h): class balancing draws the
// rows a table's batcher draws, bit for bit; with every setting off an epoch is
// the part's rows, each once; every other setting does what it says; and any
// epoch, begun again from its seed, gives batch b as the straight run read it.
// Pure: no device, no files.

#include "core/class_balance.h"
#include "core/row_order.h"
#include "cyxwiz/portable_random.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <new>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using cyxwiz::LoaderSettings;
using cyxwiz::RowFacts;
using cyxwiz::RowOrder;
using cyxwiz::RowOrderSettings;

namespace {
size_t allocations = 0;
}

void* operator new(std::size_t bytes) {
    ++allocations;
    if (void* memory = std::malloc(bytes ? bytes : 1)) return memory;
    throw std::bad_alloc();
}
void operator delete(void* memory) noexcept {
    // Seen as std::free, GCC 11 pairs it with the caller's new (-Wmismatched-new-delete), whatever is ignored here.
    void (*volatile release)(void*) = std::free;
    release(memory);
}
void operator delete(void* memory, std::size_t) noexcept { operator delete(memory); }

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "[PASS]" : "[FAIL]", what.c_str());
    if (!ok) ++failures;
}

using Batches = std::vector<std::vector<uint32_t>>;

std::vector<size_t> FirstRows(size_t count) {
    std::vector<size_t> rows(count);
    std::iota(rows.begin(), rows.end(), size_t{0});
    return rows;
}

// The epoch's batches from number `from` on.
Batches Read(RowOrder& order, size_t from = 0) {
    Batches batches;
    for (size_t b = from; b < order.Batches(); ++b) {
        const auto rows = order.Batch(b);
        batches.emplace_back(rows.begin(), rows.end());
    }
    return batches;
}

Batches Epoch(const RowOrderSettings& settings, const std::vector<size_t>& rows, const RowFacts& facts, uint64_t seed) {
    RowOrder order(settings);
    order.SetRows(rows, facts);
    order.BeginEpoch(seed);
    return Read(order);
}

std::string Text(const Batches& batches) {
    std::string text;
    for (size_t b = 0; b < batches.size(); ++b) {
        if (b) text += '|';
        for (size_t i = 0; i < batches[b].size(); ++i) text += (i ? " " : "") + std::to_string(batches[b][i]);
    }
    return text;
}

std::vector<uint32_t> Flat(const Batches& batches) {
    std::vector<uint32_t> rows;
    for (const auto& batch : batches) rows.insert(rows.end(), batch.begin(), batch.end());
    return rows;
}

std::vector<uint32_t> Sorted(std::vector<uint32_t> rows) {
    std::sort(rows.begin(), rows.end());
    return rows;
}

bool EachOnce(const Batches& batches, size_t rows) {
    const auto read = Sorted(Flat(batches));
    if (read.size() != rows) return false;
    for (size_t i = 0; i < rows; ++i)
        if (read[i] != i) return false;
    return true;
}

std::string Refusal(const RowOrderSettings& settings, const std::vector<size_t>& rows, const RowFacts& facts) {
    try {
        RowOrder(settings).SetRows(rows, facts);
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

RowOrderSettings Settings(int batch_size) {
    RowOrderSettings settings;
    settings.batch_size = batch_size;
    settings.seed = 17;
    return settings;
}

// Recorded from ArrowDatasetBatcher (commit 849a236ba): a table of 20 rows whose
// label is 9 in row 0, 7, 14, else 7 in every third row, else 5; batches of 6,
// seed 17, balance seed 99. The orders: as made, after a Reset, of the epochs
// seeded 1234 and 9876543210123, and after a Reset that follows them.
struct Recorded {
    const char* mode;
    const char* target;
    bool shuffle;
    const char* orders[5];
};
const Recorded kTable[] = {
    {"oversample", "max", true,
     {"15 7 4 14 9 14|10 3 11 6 0 8|3 7 0 14 2 9|13 1 18 5 15 14|18 6 17 7 0 0|12 16 19",
      "6 1 7 15 14 7|14 18 15 12 6 9|19 16 10 2 14 8|7 7 0 0 3 12|0 4 11 17 18 5|0 13 3",
      "17 7 16 12 14 10|4 15 0 0 7 2|8 1 3 11 9 6|0 7 19 5 7 0|14 6 18 12 15 14|3 18 13",
      "9 19 3 2 7 8|5 14 10 0 16 14|18 14 7 9 0 15|12 15 0 7 14 4|13 0 6 17 11 1|18 6 12",
      "3 0 13 4 9 14|7 12 19 2 1 6|16 9 15 0 8 0|15 0 14 6 14 5|18 10 7 7 17 3|11 18 14"}},
    {"oversample", "max", false,
     {"2 17 5 4 1 16|10 11 8 19 13 9|3 18 6 15 12 9|3 18 6 15 0 14|7 0 14 7 0 14|7 0 14",
      "4 19 10 13 16 8|2 11 5 1 17 12|3 6 18 15 9 12|3 6 18 15 7 0|14 7 0 14 7 0|14 7 0",
      "2 1 11 5 8 19|13 17 10 4 16 12|15 3 6 18 9 12|15 3 6 18 0 7|14 0 7 14 0 7|14 0 7",
      "8 13 16 1 2 11|10 4 17 5 19 15|9 12 6 18 3 15|9 12 6 18 0 14|7 0 14 7 0 14|7 0 14",
      "8 1 11 10 13 17|5 4 19 16 2 6|3 18 9 15 12 6|3 18 9 15 0 14|7 0 14 7 0 14|7 0 14"}},
    {"oversample", "median", true,
     {"6 9 1 14 17 15|7 7 14 3 0 2|12 5 0 18 4 16",
      "8 9 16 6 13 10|0 19 3 7 18 0|14 15 14 4 12 7",
      "8 19 18 14 2 7|1 11 9 14 7 0|15 12 0 6 3 5",
      "3 11 0 14 18 7|0 2 14 8 15 6|1 16 13 12 7 9",
      "12 14 6 17 9 1|11 8 0 7 3 0|10 18 15 13 7 14"}},
    {"oversample", "min", true,
     {"7 14 3 0 2 18|9 17 5",
      "7 10 19 6 14 4|3 12 0",
      "2 14 7 3 11 0|15 12 1",
      "9 0 16 13 12 8|14 7 15",
      "7 0 3 18 1 14|6 11 8"}},
    {"oversample", "5", true,
     {"18 14 17 15 4 14|9 7 2 6 0 0|3 5 1",
      "19 6 10 3 16 0|15 12 7 14 13 7|4 0 18",
      "0 7 5 2 1 14|12 7 3 0 8 18|6 15 11",
      "12 18 6 15 0 14|8 2 7 1 16 13|0 14 9",
      "13 8 0 18 10 14|1 6 3 11 7 9|14 0 15"}},
    {"undersample", "max", true,
     {"9 3 5 8 11 15|17 7 12 10 1 0|13 2 18 14 6 19|4 16",
      "15 5 2 9 11 17|13 18 8 16 0 10|12 14 3 1 19 6|7 4",
      "18 13 2 14 19 8|10 15 1 11 0 6|9 16 7 17 3 12|4 5",
      "15 13 9 0 10 14|6 3 12 11 18 8|4 19 2 1 16 5|7 17",
      "14 19 12 16 8 4|5 18 0 11 10 1|15 9 2 7 13 6|3 17"}},
    {"undersample", "median", true,
     {"3 7 17 6 4 12|16 0 2 18 14 15|9 5 1",
      "19 3 10 12 16 9|18 8 0 7 13 15|4 14 6",
      "18 14 5 2 1 0|19 9 15 7 8 6|3 12 11",
      "9 6 12 11 18 3|8 2 0 1 16 13|14 7 15",
      "13 8 15 3 10 7|1 17 6 11 0 18|12 14 9"}},
    {"undersample", "median", false,
     {"2 17 5 4 1 16|9 3 18 6 15 12|0 14 7",
      "4 19 10 13 16 8|12 3 6 18 15 9|7 0 14",
      "2 1 11 5 8 19|12 15 3 6 18 9|0 7 14",
      "8 13 16 1 2 11|15 9 12 6 18 3|0 14 7",
      "8 1 11 10 13 17|6 3 18 9 15 12|0 14 7"}},
    {"undersample", "min", true,
     {"7 14 3 0 2 18|9 17 5",
      "7 10 19 6 14 4|3 12 0",
      "2 14 7 3 11 0|15 12 1",
      "9 0 16 13 12 8|14 7 15",
      "7 0 3 18 1 14|6 11 8"}},
    {"undersample", "5", true,
     {"14 3 0 15 7 1|2 18 17 6 9 5|4",
      "13 19 12 6 16 14|0 15 4 7 3 10|18",
      "1 14 2 0 18 3|7 8 5 6 15 12|11",
      "12 2 9 6 8 1|0 16 18 13 14 7|15",
      "0 13 8 11 7 1|9 6 14 15 3 18|10"}},
    {"weighted_sampler", "max", true,
     {"7 9 14 14 10 9|15 0 0 11 0 12|0 14 9 13 7 8|13 18",
      "2 12 12 0 1 1|0 5 8 14 13 13|10 7 3 5 15 16|3 8",
      "5 6 0 2 12 0|0 15 6 17 11 0|9 4 9 18 14 16|18 14",
      "10 9 9 0 12 0|7 15 11 2 7 7|12 12 1 2 14 0|7 0",
      "4 3 4 7 14 6|7 13 16 16 7 7|7 0 15 14 6 9|12 0"}},
    {"weighted_sampler", "max", false,
     {"14 15 14 13 0 18|11 10 14 8 0 7|9 9 7 9 0 12|13 0",
      "8 15 13 0 14 8|12 1 12 5 1 10|3 16 5 2 0 3|13 7",
      "0 6 17 14 0 12|6 18 0 18 4 16|15 14 0 5 9 11|9 2",
      "7 9 14 2 1 2|12 12 0 0 12 10|9 11 7 7 15 0|0 7",
      "14 7 16 7 6 0|7 6 3 7 15 9|12 13 0 7 4 16|4 14"}},
    {"none", "max", true,
     {"11 12 2 8 7 15|1 19 16 6 4 17|10 0 13 18 14 9|3 5",
      "15 8 6 16 7 10|3 14 5 4 18 2|11 19 12 9 1 13|17 0",
      "15 6 0 19 5 4|8 12 1 2 17 14|16 10 18 7 13 11|9 3",
      "11 1 12 17 6 18|14 16 13 5 15 0|7 10 4 3 2 9|19 8",
      "18 8 16 9 0 7|6 13 17 2 3 1|15 14 10 19 4 11|12 5"}},
};

void TestBalancingAsTables() {
    const auto rows = FirstRows(20);
    std::vector<int> classes;
    for (int r = 0; r < 20; ++r) classes.push_back(r % 7 == 0 ? 2 : r % 3 == 0 ? 1 : 0);
    for (const Recorded& recorded : kTable) {
        RowOrderSettings settings = Settings(6);
        settings.shuffle = recorded.shuffle;
        settings.balance_mode = recorded.mode;
        settings.balance_target = recorded.target;
        settings.balance_seed = 99;
        RowOrder order(settings);
        order.SetRows(rows, {classes, {}, {}});
        std::string differs;
        const auto expect = [&](size_t epoch) {
            if (Text(Read(order)) != recorded.orders[epoch]) differs += " " + std::to_string(epoch);
        };
        order.BeginEpoch();
        expect(0);
        order.BeginEpoch();
        expect(1);
        order.BeginEpoch(1234);
        expect(2);
        order.BeginEpoch(9876543210123ull);
        expect(3);
        order.BeginEpoch();
        expect(4);
        Check(differs.empty(), std::string(recorded.mode) + " to " + recorded.target + (recorded.shuffle ? ", shuffled" : "") +
                                   ": the rows a table's batcher draws, epoch for epoch" + differs);
    }

    // The classes' numbers may have gaps, and a row no class.
    std::vector<int> gaps = classes;
    for (int& c : gaps) c = c * 40 + 3;
    gaps[1] = -1;
    RowOrderSettings settings = Settings(6);
    settings.balance_mode = "oversample";
    const auto balanced = Flat(Epoch(settings, rows, {gaps, {}, {}}, 5));
    std::map<int, int> served;
    for (const uint32_t row : balanced) ++served[gaps[row]];
    Check(served == std::map<int, int>{{3, 10}, {43, 6 + 4}, {83, 10}}, "a class no row has takes no place, nor a row without one");

    RowOrder one_class(settings);
    const std::vector<int> same(20, 4);
    one_class.SetRows(rows, {same, {}, {}});
    one_class.BeginEpoch(5);
    Check(EachOnce(Read(one_class), 20) && one_class.Note().find("fewer than two classes") != std::string::npos,
          "one class cannot be balanced: every row once, and it says so");
    one_class.SetRows(rows);
    Check(!one_class.Note().empty(), "nor rows without classes");

    // A word that is no way to balance, as a graph changed by hand may hold.
    settings.balance_target = "9";
    const auto oversampled = Epoch(settings, rows, {classes, {}, {}}, 5);
    settings.balance_mode = "more";
    RowOrder other(settings);
    other.SetRows(rows, {classes, {}, {}});
    other.BeginEpoch(5);
    Check(Read(other) == oversampled && other.Note().find("'more'") != std::string::npos, "an unknown way to balance oversamples, and says so");
    settings.balance_target = "2000000000";
    bool refused = false;
    try {
        RowOrder(settings).SetRows(rows, {classes, {}, {}});
    } catch (const std::overflow_error&) {
        refused = true;
    }
    Check(refused, "and refuses an epoch of more rows than it can number, before it is drawn");
}

void TestEverythingOff() {
    const auto rows = FirstRows(11);
    RowOrderSettings settings = Settings(4);
    Check(EachOnce(Epoch(settings, rows, {}, 1), 11), "every row once");
    Check(Epoch(settings, rows, {}, 1) == Epoch(settings, rows, {}, 1) && Epoch(settings, rows, {}, 1) != Epoch(settings, rows, {}, 2),
          "in an order that is the seed's");
    settings.shuffle = false;
    Check(Text(Epoch(settings, rows, {}, 1)) == "0 1 2 3|4 5 6 7|8 9 10", "in file order without shuffle, the last batch short");
    settings.drop_last = true;
    Check(Text(Epoch(settings, rows, {}, 1)) == "0 1 2 3|4 5 6 7", "Drop last leaves it out");
    RowOrder order(settings);
    order.SetRows(rows);
    order.BeginEpoch();
    order.SetDropLast(false);
    Check(order.Batches() == 3, "turned off, the batch counts at once");
    settings.drop_last = false;
    settings.batch_size = 64;
    Check(Text(Epoch(settings, rows, {}, 1)) == "0 1 2 3 4 5 6 7 8 9 10", "more rows a batch than there are: one batch of all");
    Check(Epoch(settings, {}, {}, 1).empty(), "no rows, no batches");
    settings.batch_size = 4;
    Check(Text(Epoch(settings, {7}, {}, 1)) == "7", "one row, one batch");
    Check(Text(Epoch(settings, {3, 9, 12}, {}, 1)) == "3 9 12", "the rows are the part's, by their own numbers");
}

// Sets of one class, of one row a class, of fewer rows than a batch: nothing
// but no rows gives no batches, whatever is on.
struct Named {
    std::string name;
    RowOrderSettings settings;
};
std::vector<Named> EverySetting() {
    std::vector<Named> all;
    const auto add = [&](const std::string& name, const std::function<void(RowOrderSettings&)>& set) {
        all.push_back({name, Settings(8)});
        set(all.back().settings);
    };
    add("off", [](auto&) {});
    add("a share", [](auto& s) { s.loader.rows = LoaderSettings::Rows::Share; s.loader.rows_share = 0.3; });
    add("one batch", [](auto& s) { s.loader.rows = LoaderSettings::Rows::OneBatch; });
    for (const char* mode : {"oversample", "undersample", "weighted_sampler"})
        add(mode, [&](auto& s) { s.balance_mode = mode; });
    add("the weight column", [](auto& s) { s.loader.weight_column = "w"; });
    add("similar lengths", [](auto& s) { s.loader.similar_lengths = true; });
    add("rows per class", [](auto& s) { s.loader.rows_per_class = 3; });
    add("by length", [](auto& s) { s.loader.batch_by = LoaderSettings::CountBy::Length; s.loader.batch_length = 30; });
    add("similar lengths, by length", [](auto& s) {
        s.loader.similar_lengths = true;
        s.loader.batch_by = LoaderSettings::CountBy::Length;
        s.loader.batch_length = 30;
    });
    add("fewer batches", [](auto& s) { s.loader.batches_per_epoch = 5; });
    add("more batches than there are", [](auto& s) { s.loader.batches_per_epoch = 70; });
    add("more batches by length", [](auto& s) {
        s.loader.similar_lengths = true;
        s.loader.batch_by = LoaderSettings::CountBy::Length;
        s.loader.batch_length = 30;
        s.loader.batches_per_epoch = 200;
    });
    add("views", [](auto& s) { s.loader.views_per_row = 2; });
    add("views of similar lengths, balanced, Drop last", [](auto& s) {
        s.loader.views_per_row = 3;
        s.loader.similar_lengths = true;
        s.balance_mode = "oversample";
        s.drop_last = true;
    });
    return all;
}

struct Facts {
    std::vector<int> classes;
    std::vector<float> lengths, weights;
    explicit Facts(size_t rows) {
        for (size_t i = 0; i < rows; ++i) {
            classes.push_back(i % 11 == 0 ? 3 : i % 3 == 0 ? 1 : 0);  // no row of class 2
            lengths.push_back(1.0f + static_cast<float>(i * 7919 % 97) / 10.0f);
            weights.push_back(static_cast<float>(i % 4));
        }
    }
    operator RowFacts() const { return {classes, lengths, weights}; }
};

void TestResume() {
    const auto rows = FirstRows(150);
    const Facts facts(150);
    for (const auto& [name, settings] : EverySetting()) {
        RowOrder straight(settings);
        straight.SetRows(rows, facts);
        straight.BeginEpoch(7);
        (void)Read(straight);
        straight.BeginEpoch(99);
        const Batches whole = Read(straight);
        bool same = !whole.empty();
        for (const size_t from : {size_t{1}, whole.size() / 2, whole.size() - 1}) {
            RowOrder resumed(settings);
            resumed.SetRows(rows, facts);
            resumed.BeginEpoch(99);
            same = same && resumed.Batches() == whole.size() &&
                   Read(resumed, from) == Batches(whole.begin() + static_cast<std::ptrdiff_t>(from), whole.end());
        }
        straight.BeginEpoch(100);
        Check(same, name + ": a run resumed inside an epoch reads the rest as the straight run did");
        const bool in_shuffled_order = settings.loader.rows != LoaderSettings::Rows::OneBatch;
        Check(!in_shuffled_order || Read(straight) != whole, name + ": another epoch has another order");
        Check(Epoch(settings, {}, facts, 1).empty(), name + ": no rows, no batches");
    }
}

void TestNoAllocations() {
    const auto rows = FirstRows(4000);
    const Facts facts(4000);
    for (const auto& [name, settings] : EverySetting()) {
        if (settings.loader.batches_per_epoch > 5) continue;  // a later round's seed is worked out on the heap
        RowOrder order(settings);
        order.SetRows(rows, facts);
        for (uint64_t epoch = 1; epoch <= 3; ++epoch) {
            order.BeginEpoch(epoch);
            for (size_t b = 0; b < order.Batches(); ++b) (void)order.Batch(b);
        }
        const size_t before = allocations;
        size_t read = 0;
        for (uint64_t epoch = 1; epoch <= 3; ++epoch) {  // the same epochs again: buffers of the same size
            order.BeginEpoch(epoch);
            for (size_t b = 0; b < order.Batches(); ++b) read += order.Batch(b).size();
        }
        const bool none = read > 0 && allocations == before;
        Check(none, name + ": neither a batch nor an epoch allocates");
    }
}

void TestRowsUsed() {
    const auto rows = FirstRows(103);
    std::vector<int> classes(103, 0);
    for (int r = 60; r < 100; ++r) classes[r] = 1;
    classes[100] = 4;                     // one row of its own
    classes[101] = classes[102] = -1;     // two without a class
    const RowFacts facts{classes, {}, {}};
    RowOrderSettings settings = Settings(10);
    settings.loader.rows = LoaderSettings::Rows::Share;
    settings.loader.rows_share = 0.1;
    RowOrder order(settings);
    order.SetRows(rows, facts);
    order.BeginEpoch(1);
    const auto first = Sorted(Flat(Read(order)));
    order.BeginEpoch(2);
    const auto second = Sorted(Flat(Read(order)));
    order.BeginEpoch();
    std::map<int, int> of_class;
    for (const uint32_t row : first) ++of_class[classes[row]];
    Check(first == second && first == Sorted(Flat(Read(order))), "a share of the rows is the same rows every epoch");
    Check(of_class == std::map<int, int>{{-1, 1}, {0, 6}, {1, 4}, {4, 1}}, "a tenth of each class, and at least one row of it");
    Check(std::set<uint32_t>(first.begin(), first.end()).size() == first.size(), "no row twice");
    settings.seed = 18;
    Check(Sorted(Flat(Epoch(settings, rows, facts, 1))) != first, "another loader seed takes other rows");
    settings.loader.rows_share = 1.0;
    Check(EachOnce(Epoch(settings, rows, facts, 1), 103), "a share of 1 is every row");
    settings.loader.rows_share = 0.1;
    Check(Flat(Epoch(settings, rows, {}, 1)).size() == 10, "rows without classes: a tenth of them all");

    RowOrderSettings one = Settings(10);
    one.loader.rows = LoaderSettings::Rows::OneBatch;
    one.drop_last = true;
    one.balance_mode = "oversample";
    RowOrder again(one);
    again.SetRows(rows, facts);
    again.BeginEpoch(1);
    const Batches batch = Read(again);
    again.BeginEpoch(2);
    of_class.clear();
    for (const uint32_t row : Flat(batch)) ++of_class[classes[row]];
    Check(batch.size() == 1 && Sorted(Flat(Read(again))) == Sorted(Flat(batch)), "one batch: the same rows in every epoch");
    Check(of_class[0] == 6 && of_class[1] == 4, "its classes as the part has them, balancing or not");
    const auto few = FirstRows(4);
    again.SetRows(few, facts);
    again.BeginEpoch(1);
    Check(Text({Sorted(Flat(Read(again)))}) == "0 1 2 3", "of fewer rows than a batch, all of them, whatever Drop last says");
    one.loader.batches_per_epoch = 6;
    const Batches six = Epoch(one, rows, facts, 1);
    Check(six.size() == 6 && Sorted(six[5]) == Sorted(six[0]), "and as often an epoch as asked");

    // By length, as many of them as fit: from the whole file, not its start.
    std::vector<float> seconds(103, 4.0f);
    one = Settings(10);
    one.loader.rows = LoaderSettings::Rows::OneBatch;
    one.loader.batch_by = LoaderSettings::CountBy::Length;
    one.loader.batch_length = 13.0;
    const Batches three = Epoch(one, rows, {classes, seconds, {}}, 1);
    Check(three.size() == 1 && three[0].size() == 3, "one batch by length: what fits the length");
    one = Settings(8);
    one.loader.rows = LoaderSettings::Rows::OneBatch;
    one.loader.rows_per_class = 4;
    const Batches pairs = Epoch(one, rows, facts, 1);
    of_class.clear();
    for (const uint32_t row : Flat(pairs)) ++of_class[classes[row]];
    Check(pairs.size() == 1 && of_class.size() == 2 && of_class.begin()->second == 4 && Epoch(one, rows, facts, 2).size() == 1 &&
              Sorted(Flat(Epoch(one, rows, facts, 2))) == Sorted(Flat(pairs)),
          "one batch of so many rows a class: the same two classes, the same rows");
}

void TestWeights() {
    const auto rows = FirstRows(4000);
    std::vector<float> weights(4000, 1.0f);
    for (size_t i = 0; i < 1000; ++i) weights[i] = 0.0f;
    for (size_t i = 1000; i < 2000; ++i) weights[i] = 6.0f;
    RowOrderSettings settings = Settings(32);
    settings.loader.weight_column = "importance";
    std::vector<size_t> drawn(3, 0);
    size_t total = 0;
    for (uint64_t epoch = 0; epoch < 10; ++epoch)
        for (const uint32_t row : Flat(Epoch(settings, rows, {{}, {}, weights}, epoch))) {
            ++drawn[row < 1000 ? 0 : row < 2000 ? 1 : 2];
            ++total;
        }
    Check(total == 40000, "a weight column keeps the epoch's length");
    Check(drawn[0] == 0, "a row of weight 0 is never drawn");
    // 6000 of 8000 of the weight: 30000 of 40000 draws, a standard deviation of 87.
    Check(std::abs(static_cast<double>(drawn[1]) - 30000.0) < 5 * 87.0,
          "a row is drawn as often as its weight says (" + std::to_string(drawn[1]) + " of 40000 for 3 in 4 of the weight)");
    weights[17] = -1.0f;
    Check(Refusal(settings, rows, {{}, {}, weights}).find("'importance' holds -1") != std::string::npos, "a weight below 0 is refused");
    weights[17] = std::nanf("");
    Check(Refusal(settings, rows, {{}, {}, weights}).find("holds no number in row 17") != std::string::npos, "so is a missing one, by its row");
    const std::vector<float> none(4000, 0.0f);
    Check(Refusal(settings, rows, {{}, {}, none}).find("no row would be drawn") != std::string::npos, "and a column of zeros");
    Check(Refusal(settings, rows, {}).find("cannot be read") != std::string::npos, "and data without the column");
    const std::vector<float> single = {0.0f, 3.0f, 0.0f};
    Check(Text(Epoch(settings, FirstRows(3), {{}, {}, single}, 1)) == "1 1 1", "one row with all the weight is every draw");
    settings.loader.rows = LoaderSettings::Rows::OneBatch;
    Check(Text(Epoch(settings, FirstRows(3), {{}, {}, single}, 1)) == "1", "nor is a row of weight 0 in the one batch");
    Check(Refusal(settings, rows, {{}, {}, none}).find("no row would be drawn") != std::string::npos, "which a column of zeros leaves empty: refused");
}

double Filler(const Batches& batches, const std::vector<float>& lengths) {
    double held = 0.0, own = 0.0;
    for (const auto& batch : batches) {
        float longest = 0.0f;
        for (const uint32_t row : batch) {
            own += lengths[row];
            longest = std::max(longest, lengths[row]);
        }
        held += static_cast<double>(longest) * static_cast<double>(batch.size());
    }
    return 1.0 - own / held;
}

void TestSimilarLengths() {
    const auto rows = FirstRows(4001);
    const Facts facts(4001);
    RowOrderSettings settings = Settings(16);
    const Batches mixed = Epoch(settings, rows, facts, 3);
    settings.loader.similar_lengths = true;
    const Batches sorted = Epoch(settings, rows, facts, 3);
    Check(EachOnce(sorted, 4001) && sorted.back().size() == 1, "similar lengths: every row once, the short batch last");
    Check(Filler(mixed, facts.lengths) > 0.35 && Filler(sorted, facts.lengths) < 0.03,
          "the filler falls from " + std::to_string(Filler(mixed, facts.lengths)) + " to " + std::to_string(Filler(sorted, facts.lengths)));
    size_t rises = 0;
    for (size_t b = 1; b + 1 < sorted.size(); ++b)
        rises += facts.lengths[sorted[b][0]] > facts.lengths[sorted[b - 1][0]] ? 1 : 0;
    Check(rises > 90 && rises < 160, "long and short batches come mixed, not from short to long (" + std::to_string(rises) + " rises of 248)");
    std::set<std::vector<uint32_t>> met;
    for (const auto& batch : sorted) met.insert(Sorted(batch));
    size_t again = 0;
    for (const auto& batch : Epoch(settings, rows, facts, 4)) again += met.count(Sorted(batch));
    Check(again == 0, "the next epoch puts other rows together");
    settings.drop_last = true;
    float left_out = 0.0f;
    for (uint64_t epoch = 0; epoch < 40; ++epoch) {
        std::vector<bool> read(4001, false);
        for (const uint32_t row : Flat(Epoch(settings, rows, facts, epoch))) read[row] = true;
        left_out += facts.lengths[std::find(read.begin(), read.end(), false) - read.begin()] / 40.0f;
    }
    Check(left_out > 4.0f && left_out < 7.5f, "Drop last leaves out a row of any length, not always the longest (mean " +
                                                  std::to_string(left_out) + " of 1 to 10.6)");
    settings.drop_last = false;
    const std::vector<float> same(4001, 2.5f);
    RowOrderSettings off = settings;
    off.loader.similar_lengths = false;
    Check(Epoch(settings, rows, {{}, same, {}}, 3) == Epoch(off, rows, {}, 3) && Epoch(settings, rows, {}, 3) == Epoch(off, rows, {}, 3),
          "rows of one length, or of none known, keep the order they have without it");
    settings.shuffle = false;
    Check(Epoch(settings, rows, facts, 3) == Epoch(settings, rows, facts, 4), "without shuffle every epoch is the same");
}

void TestRowsPerClass() {
    // 40, 25 and 2 rows, and 5 without a class; class 2 has none.
    std::vector<int> classes(72, 0);
    for (int r = 40; r < 65; ++r) classes[r] = 1;
    classes[65] = classes[66] = 3;
    for (int r = 67; r < 72; ++r) classes[r] = -1;
    const auto rows = FirstRows(72);
    const RowFacts facts{classes, {}, {}};
    RowOrderSettings settings = Settings(8);
    settings.loader.rows_per_class = 4;
    const Batches batches = Epoch(settings, rows, facts, 1);
    bool two_of_four = batches.size() == 9, apart = true;
    std::map<int, size_t> in;
    std::map<uint32_t, int> times;
    for (const auto& batch : batches) {
        std::map<int, std::set<uint32_t>> of_class;
        for (const uint32_t row : batch) {
            of_class[classes[row]].insert(row);
            ++times[row];
        }
        two_of_four = two_of_four && batch.size() == 8 && of_class.size() == 2;
        for (const auto& [c, seen] : of_class) {
            ++in[c];
            apart = apart && c >= 0 && seen.size() == (c == 3 ? 2 : 4);
        }
    }
    Check(two_of_four, "every batch is full: two classes of four rows");
    Check(apart, "four different rows of a class that has them, and a class of two gives each twice");
    Check(in == std::map<int, size_t>{{0, 6}, {1, 6}, {3, 6}}, "the classes come equally often, whatever their size");
    int least = 100, most = 0;
    for (uint32_t row = 40; row < 65; ++row) {
        least = std::min(least, times[row]);
        most = std::max(most, times[row]);
    }
    Check(most - least <= 1, "a class's rows are dealt out before one comes again");
    settings.batch_size = 64;
    const Batches all = Epoch(settings, rows, facts, 1);
    Check(all.size() == 6 && all[0].size() == 12, "room for more classes than there are: every class in every batch");
    // Three rows of a class for five places: 2 2 1, however the last batch left them.
    settings.loader.rows_per_class = 5;
    std::vector<int> small(1000, 1);
    small[0] = small[1] = small[2] = 0;
    bool even = true;
    for (const auto& batch : Epoch(settings, FirstRows(1000), {small, {}, {}}, 1)) {
        const auto of = [&](uint32_t row) { return std::count(batch.begin(), batch.end(), row); };
        even = even && std::max({of(0), of(1), of(2)}) == 2 && std::min({of(0), of(1), of(2)}) == 1;
    }
    Check(even, "a class of fewer rows than its places gives none a third time before the others a second");
    const std::vector<int> one(72, 5);
    Check(Refusal(settings, rows, {one, {}, {}}).find("have one") != std::string::npos, "one class is refused");
    Check(Refusal(settings, rows, {}).find("this data has none") != std::string::npos, "and data without classes");
    Check(Refusal(settings, {}, {}).empty(), "a set with no Train rows is not");
}

void TestByLength() {
    const auto rows = FirstRows(500);
    Facts facts(500);
    facts.lengths[123] = 50.0f;
    for (const bool similar : {false, true}) {
        RowOrderSettings settings = Settings(12);
        settings.loader.batch_by = LoaderSettings::CountBy::Length;
        settings.loader.batch_length = 40.0;
        settings.loader.similar_lengths = similar;
        const std::string with = similar ? " (similar lengths)" : "";
        const Batches batches = Epoch(settings, rows, facts, 1);
        bool fits = true, alone = false;
        size_t most = 0, limited = 0;
        double fill = 0.0;
        for (const auto& batch : batches) {
            float longest = 0.0f;
            for (const uint32_t row : batch) longest = std::max(longest, facts.lengths[row]);
            const double held = static_cast<double>(longest) * static_cast<double>(batch.size());
            if (longest == 50.0f) alone = batch.size() == 1;
            else fits = fits && held <= 40.001;
            most = std::max(most, batch.size());
            if (longest == 50.0f || batch.size() == 12) continue;
            ++limited;
            fill += held / 40.0;
        }
        Check(EachOnce(batches, 500) && fits, "by length: every row once, no batch over the length" + with);
        Check(alone, "a row longer than the length is a batch of its own" + with);
        Check(most <= 12, "never more than batch_size rows (" + std::to_string(most) + ")" + with);
        Check(!similar || fill / static_cast<double>(limited) > 0.85,
              "the batches the length ends are filled to " + std::to_string(fill / static_cast<double>(limited)) + with);
        Check(!similar || batches.size() < Epoch([&] { auto s = settings; s.loader.similar_lengths = false; return s; }(), rows, facts, 1).size(),
              "similar lengths fill it with fewer batches" + with);
    }
    RowOrderSettings settings = Settings(12);
    settings.loader.batch_by = LoaderSettings::CountBy::Length;
    settings.loader.batch_length = 0.3;
    settings.shuffle = false;
    const std::vector<float> tenths(7, 0.1f);
    Check(Text(Epoch(settings, FirstRows(7), {{}, tenths, {}}, 1)) == "0 1 2|3 4 5|6", "three tenths of a second fit 0.3 s");
    settings.drop_last = true;
    Check(Text(Epoch(settings, FirstRows(7), {{}, tenths, {}}, 1)) == "0 1 2|3 4 5", "Drop last leaves the batch with room out");
    Check(Text(Epoch(settings, FirstRows(6), {{}, tenths, {}}, 1)) == "0 1 2|3 4 5", "and keeps a last batch that is full");
    Check(Refusal(settings, FirstRows(7), {}).find("set Count by to Rows") != std::string::npos, "rows of no length are refused");

    // 50 rows of 1 to 50 seconds, all in one pool: sorted, the short batch at
    // the end would be the same rows in every epoch.
    std::vector<float> lengths(50);
    std::iota(lengths.begin(), lengths.end(), 1.0f);
    const auto fifty = FirstRows(50);
    settings = Settings(50);
    settings.loader.batch_by = LoaderSettings::CountBy::Length;
    settings.loader.batch_length = 160.0;
    settings.loader.similar_lengths = settings.drop_last = true;
    RowOrder order(settings);
    order.SetRows(fifty, {{}, lengths, {}});
    std::vector<int> read(50, 0);
    for (uint64_t epoch = 0; epoch < 400; ++epoch) {
        order.BeginEpoch(epoch);
        for (const uint32_t row : Flat(Read(order))) ++read[row];
    }
    const auto [least, most] = std::minmax_element(read.begin(), read.end());
    Check(*least >= 280, "Drop last with similar lengths leaves out other rows each epoch: every row is in " +
                             std::to_string(*least) + " to " + std::to_string(*most) + " of 400");
}

void TestBatchesPerEpoch() {
    const auto rows = FirstRows(30);
    RowOrderSettings settings = Settings(4);
    const Batches whole = Epoch(settings, rows, {}, 9);
    settings.loader.batches_per_epoch = 3;
    Check(Epoch(settings, rows, {}, 9) == Batches(whole.begin(), whole.begin() + 3), "fewer batches: the first of the epoch's order");
    settings.loader.batches_per_epoch = 20;
    const Batches more = Epoch(settings, rows, {}, 9);
    Check(more.size() == 20 && Batches(more.begin(), more.begin() + 8) == whole, "more than there are: the whole order first");
    const Batches second(more.begin() + 8, more.begin() + 16);
    Check(EachOnce(second, 30) && second != whole, "then every row again, in another order");
    settings.drop_last = true;
    const Batches full = Epoch(settings, rows, {}, 9);
    Check(full.size() == 20 && std::all_of(full.begin(), full.end(), [](const auto& batch) { return batch.size() == 4; }),
          "with Drop last every one of them is full");
    settings.batch_size = 64;
    Check(Epoch(settings, rows, {}, 9).empty(), "no full batch at all stays none");
}

void TestViews() {
    const auto rows = FirstRows(10);
    RowOrderSettings settings = Settings(4);
    RowOrder order(settings);
    order.SetRows(rows);
    order.BeginEpoch(1);
    bool own = true;
    for (size_t b = 0; b < order.Batches(); ++b) {
        const auto batch = order.Batch(b);
        for (size_t i = 0; i < batch.size(); ++i) own = own && order.DrawKey(i) == static_cast<int64_t>(batch[i]);
        own = own && order.Place() == 4 * b;
    }
    Check(own, "a row that comes once draws its changes from its own number");
    const Batches plain = Read(order);
    settings.loader.views_per_row = 3;
    RowOrder views(settings);
    views.SetRows(rows);
    views.BeginEpoch(1);
    bool beside = views.Batches() == plain.size();
    std::set<int64_t> keys;
    for (size_t b = 0; b < views.Batches() && beside; ++b) {
        const auto batch = views.Batch(b);
        beside = batch.size() == 3 * plain[b].size();
        for (size_t i = 0; i < batch.size() && beside; ++i) {
            beside = batch[i] == plain[b][i / 3];
            keys.insert(views.DrawKey(i));
        }
    }
    Check(beside, "views: the same rows, each three times side by side, and as many batches");
    Check(keys.size() == 30, "and no two draw the same changes");
    settings = Settings(4);
    settings.loader.batches_per_epoch = 30;
    RowOrder rounds(settings);
    rounds.SetRows(rows);
    rounds.BeginEpoch(1);
    keys.clear();
    size_t read = 0;
    for (size_t b = 0; b < rounds.Batches(); ++b)
        for (size_t i = 0, n = rounds.Batch(b).size(); i < n; ++i, ++read) keys.insert(rounds.DrawKey(i));
    Check(read == 100 && keys.size() == read, "nor does a row the epoch comes round to again");
}

// A Train part and a Data Loader made at random.
struct Case {
    RowOrderSettings settings;
    std::vector<size_t> rows;
    std::vector<int> classes;
    std::vector<float> lengths, weights;
    uint64_t seed = 0;

    explicit Case(std::mt19937& random) {
        const auto below = [&](uint32_t n) { return static_cast<int>(cyxwiz::portable::Below(random, n)); };
        const auto one_in = [&](uint32_t n) { return below(n) == 0; };
        const int kinds = 1 + below(6), gap = 1 + below(3), lengths_are = below(4);
        const int set = 1 + (one_in(3) ? below(6) : one_in(4) ? below(400) : below(70));
        for (int i = 0; i < set; ++i) {
            classes.push_back(one_in(12) ? -1 : below(kinds) * below(2) * gap);
            lengths.push_back(lengths_are == 0   ? 2.5f
                              : lengths_are == 1 ? 0.25f * static_cast<float>(below(20))
                              : i == set / 2     ? 500.0f
                                                 : 0.01f * static_cast<float>(1 + below(900)));
            weights.push_back(one_in(3) ? 0.0f : static_cast<float>(1 + below(100)) / 7.0f);
            if (!one_in(5) || (i + 1 == set && rows.empty())) rows.push_back(static_cast<size_t>(i));
        }
        settings.batch_size = 1 + (one_in(3) ? below(500) : below(20));
        settings.shuffle = !one_in(4);
        settings.drop_last = one_in(2);
        settings.seed = random();
        settings.balance_seed = random();
        const char* const modes[] = {"oversample", "undersample", "weighted_sampler"};
        const char* const targets[] = {"max", "min", "median", "1", "7", "33"};
        if (one_in(2)) settings.balance_mode = modes[below(3)];
        settings.balance_target = targets[below(6)];
        LoaderSettings& loader = settings.loader;
        if (one_in(3)) loader.rows = one_in(2) ? LoaderSettings::Rows::Share : LoaderSettings::Rows::OneBatch;
        loader.rows_share = 0.01 * (1 + below(100));
        loader.similar_lengths = one_in(2);
        if (settings.balance_mode == "none" && one_in(3)) loader.weight_column = "importance";
        else if (settings.balance_mode == "none" && one_in(3)) loader.rows_per_class = 1 + below(5);
        if (one_in(4)) loader.views_per_row = 2 + below(2);
        if (loader.rows_per_class == 0 && one_in(3)) {
            loader.batch_by = LoaderSettings::CountBy::Length;
            loader.batch_length = one_in(8) ? 0.01 : 0.25 * (1 + below(400));
        }
        if (one_in(3)) loader.batches_per_epoch = 1 + below(60);
        seed = random();
    }
    RowFacts Facts() const { return {classes, lengths, weights}; }
    bool Runs() const {
        return cyxwiz::LoaderSettingsConflict(settings.loader, settings.balance_mode != "none", settings.batch_size).empty() &&
               Refusal(settings, rows, Facts()).empty();
    }
};

// How often each row may come in one round of the rows, by plain counting: at
// least and at most, and a class's rows together where the settings fix them.
struct Round {
    std::map<uint32_t, std::pair<size_t, size_t>> times;
    std::map<int, size_t> of_class;
    size_t rows = 0;

    explicit Round(const Case& c) {
        const RowOrderSettings& s = c.settings;
        std::map<int, size_t> all, used;
        for (const size_t row : c.rows) ++all[c.classes[row]];
        const bool share = s.loader.rows == LoaderSettings::Rows::Share;
        for (const auto& [k, n] : all) {
            used[k] = share ? std::max<size_t>(1, static_cast<size_t>(std::llround(s.loader.rows_share * static_cast<double>(n)))) : n;
            rows += used[k];
        }
        std::map<int, size_t> known = used;
        known.erase(-1);
        const bool weighed = !s.loader.weight_column.empty(), balanced = s.balance_mode != "none" && known.size() > 1;
        const bool sampler = balanced && s.balance_mode == "weighted_sampler";
        if (balanced && !sampler) {
            std::vector<size_t> sizes;
            for (const auto& [k, n] : known) sizes.push_back(n);
            const size_t target = cyxwiz::BalanceTargetCount(sizes, s.balance_target);
            rows = 0;
            for (const auto& [k, n] : known) rows += of_class[k] = s.balance_mode == "undersample" ? std::min(target, n) : target;
        } else if (!weighed && !sampler) {
            of_class = used;
        }
        for (const size_t row : c.rows) {
            const int k = c.classes[row];
            auto& [least, most] = times[static_cast<uint32_t>(row)];
            if (weighed) most = c.weights[row] > 0.0f ? rows : 0;
            else if (sampler) most = k < 0 ? 0 : rows;
            else if (const auto n = of_class.find(k); n != of_class.end()) {
                least = share ? 0 : n->second / used[k];
                most = (n->second + used[k] - 1) / used[k];
            }
        }
    }
};

// What is wrong with the epoch of `c`, or "".
std::string Wrong(const Case& c) {
    const RowOrderSettings& s = c.settings;
    const auto views = static_cast<size_t>(s.loader.views_per_row);
    RowOrder order(s);
    order.SetRows(c.rows, c.Facts());
    order.BeginEpoch(c.seed);
    Batches read;  // a row's views as one
    std::vector<std::vector<int64_t>> keys;
    std::vector<size_t> places;
    std::set<int64_t> different;
    size_t before = 0, keyed = 0;
    for (size_t b = 0; b < order.Batches(); ++b) {
        const auto rows = order.Batch(b);
        if (rows.empty() || rows.size() % views) return "a batch of no rows, or of half a row's views";
        read.emplace_back();
        keys.emplace_back();
        for (size_t i = 0; i < rows.size(); ++i) {
            if (rows[i] != rows[i - i % views]) return "a row's views lie apart";
            if (i % views == 0) read.back().push_back(rows[i]);
            keys.back().push_back(order.DrawKey(i));
            different.insert(keys.back().back());
        }
        keyed += rows.size();
        places.push_back(order.Place());
        if (places.back() != before) return "a batch's place is not the rows before it";
        before += read.back().size();
    }
    if (!order.Batch(order.Batches()).empty()) return "a batch comes after the last";
    if (different.size() != keyed) return "two rows draw the same changes";

    // Another epoch, and this one again with some of its batches passed over.
    order.BeginEpoch(c.seed + 1);
    for (size_t b = 0; b < order.Batches(); b += 3) (void)order.Batch(b);
    order.BeginEpoch(c.seed);
    if (order.Batches() != read.size()) return "begun again it has another number of batches";
    for (size_t b = c.seed % 4; b < read.size(); b += 1 + (b * 7 + c.seed) % 5) {
        const auto rows = order.Batch(b);
        if (rows.size() != keys[b].size() || order.Place() != places[b]) return "begun again it is at another place";
        for (size_t i = 0; i < rows.size(); ++i)
            if (rows[i] != read[b][i / views] || order.DrawKey(i) != keys[b][i]) return "begun again it reads other rows";
    }

    const auto most_rows = static_cast<size_t>(s.batch_size), asked = static_cast<size_t>(s.loader.batches_per_epoch);
    if (s.loader.rows == LoaderSettings::Rows::OneBatch) {
        if (read.size() != std::max<size_t>(1, asked)) return "one batch is not one";
        for (const auto& batch : read) {
            if (s.loader.rows_per_class == 0 && Sorted(batch) != Sorted(read[0])) return "one batch is another later";
            for (const uint32_t row : batch)
                if (!s.loader.weight_column.empty() && c.weights[row] == 0.0f) return "one batch holds a row of weight 0";
        }
        return {};
    }
    if (s.loader.rows_per_class > 0) {
        const auto of_each = static_cast<size_t>(s.loader.rows_per_class);
        for (const auto& batch : read) {
            if (batch.size() != read[0].size()) return "a batch by class is not full";
            std::map<int, std::map<uint32_t, size_t>> of_class;
            for (const uint32_t row : batch) ++of_class[c.classes[row]][row];
            for (const auto& [k, times] : of_class) {
                size_t rows = 0, least = of_each, most = 0;
                for (const auto& [row, n] : times) {
                    rows += n;
                    least = std::min(least, n);
                    most = std::max(most, n);
                }
                if (k < 0 || rows != of_each) return "a class has another number of rows in a batch";
                if (most > least + 1) return "a row comes a third time before another a second";
            }
        }
        return {};
    }

    const Round round(c);
    const auto kept = [&](const std::map<uint32_t, size_t>& times, bool whole) {
        for (const auto& [row, may] : round.times) {
            const auto n = times.find(row);
            const size_t came = n == times.end() ? 0 : n->second;
            if (came > may.second || (whole && came < may.first)) return false;
        }
        return true;
    };
    std::map<uint32_t, size_t> times;
    if (s.loader.batch_by == LoaderSettings::CountBy::Rows) {
        const size_t left_out = s.drop_last ? round.rows % most_rows : 0;
        const size_t a_round = (round.rows - left_out + most_rows - 1) / most_rows;
        if (read.size() != (a_round && asked ? asked : a_round)) return "another number of batches than the rows make";
        for (size_t b = 0; b < read.size(); ++b) {
            if (read[b].size() != std::min(most_rows, round.rows - b % a_round * most_rows)) return "a batch of another size";
            for (const uint32_t row : read[b]) ++times[row];
            const bool round_ends = (b + 1) % a_round == 0;
            if (!round_ends && b + 1 < read.size()) continue;
            const bool whole = round_ends && left_out == 0;
            if (!kept(times, whole)) return "a row comes too often, or not often enough";
            std::map<int, size_t> of_class;
            for (const auto& [row, n] : times) of_class[c.classes[row]] += n;
            if (whole && !round.of_class.empty() && of_class != round.of_class) return "a class has another number of rows";
            times.clear();
        }
        return {};
    }
    if (asked && !read.empty() && read.size() != asked) return "another number of batches than was asked for";
    for (const auto& batch : read) {
        float longest = 0.0f;
        for (const uint32_t row : batch) {
            longest = std::max(longest, c.lengths[row]);
            ++times[row];
        }
        if (batch.size() > most_rows || (batch.size() > 1 && longest * static_cast<double>(batch.size()) > 1.0001 * s.loader.batch_length))
            return "a batch is over its length";
    }
    if (asked) return {};
    if (!s.drop_last && before != round.rows) return "by length another number of rows comes";
    return kept(times, !s.drop_last) ? "" : "by length a row comes too often, or not often enough";
}

// Settings together as nobody would list them: whatever is on, the rules hold.
void TestAnyTogether() {
    std::mt19937 random(20261231);
    std::map<std::string, int> wrong;
    int ran = 0;
    for (int i = 0; i < 4000; ++i) {
        const Case c(random);
        if (!c.Runs()) continue;
        ++ran;
        if (const std::string what = Wrong(c); !what.empty()) ++wrong[what];
    }
    for (const auto& [what, n] : wrong) std::printf("       %d times: %s\n", n, what.c_str());
    Check(ran > 3000 && wrong.empty(), std::to_string(ran) + " loaders with settings at random keep every rule");
}

}  // namespace

int main() {
    TestBalancingAsTables();
    TestEverythingOff();
    TestResume();
    TestNoAllocations();
    TestRowsUsed();
    TestWeights();
    TestSimilarLengths();
    TestRowsPerClass();
    TestByLength();
    TestBatchesPerEpoch();
    TestViews();
    TestAnyTogether();
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
