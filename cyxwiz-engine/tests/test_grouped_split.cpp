// The split with rows kept together (split_partitioning.h,
// AssignGroupedSplitPartitions; SplitSamples with groups): every row of a group
// (a speaker, a recording, a group column) lands in one part.
//
// Against Python (fixtures/grouped_split_reference.json,
// reference/generate_grouped_split_fixtures.py, the rule ported line by line):
// each row's part in nine cases (four speakers of the spoken digits' layout,
// shuffled and not; drawn groups of uneven sizes, shuffled and not; rows alone;
// one large group; fewer groups than parts; a part not asked for; ratios that
// do not add up to 1).
//
// Engine against itself: a group is never in two parts; a shuffled split moves
// no row when the rows come in another order; no part asked for is empty while
// groups allow it; with fewer groups than parts the counts say so; rows alone
// are groups of one; SplitSamples skips the samples not usable and reads each
// sample's group by its number; without groups SplitSamples is what it was.
// Whole classes apart (TOFIX251 251.21e): recordings or images, a table in
// memory and one on disk put the same rows in the same parts, no class in two;
// fewer classes than parts, and rows without a class, are refused by words; the
// Train classes are numbered from 0 and the others on from them.
// The partition fingerprint and policy: a split without a group column keeps
// the fingerprint it had; SetSplitGroupColumn makes the split not by class.
#include "oracle/oracle_header.h"

#include "../src/core/dataset_partitions.h"
#include "../src/core/graph_compiler.h"
#include "../src/core/label_policy.h"
#include "../src/core/parquet_arrow_batcher.h"
#include "../src/core/parquet_backed_dataset.h"
#include "../src/core/sample_split.h"
#include "../src/core/split_partitioning.h"
#include "../src/core/training_batcher_setup.h"

#include <arrow/api.h>
#include <arrow/io/file.h>
#include <nlohmann/json.hpp>
#include <parquet/arrow/writer.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;
using cyxwiz::AssignGroupedSplitPartitions;
using cyxwiz::GroupedSplit;

int failures = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

GroupedSplit Split(const json& c) {
    const auto shares = c.at("shares").get<std::vector<float>>();
    return AssignGroupedSplitPartitions(c.at("groups").get<std::vector<int64_t>>(), shares[0], shares[1], shares[2],
                                        c.at("shuffle").get<bool>(), c.at("seed").get<uint32_t>());
}

// Every row of a numbered group in the same part.
bool GroupsWhole(const std::vector<int64_t>& groups, const std::vector<int8_t>& partitions) {
    std::map<int64_t, int8_t> part_of;
    for (size_t row = 0; row < groups.size(); ++row) {
        if (groups[row] < 0) continue;
        const auto [it, fresh] = part_of.emplace(groups[row], partitions[row]);
        if (!fresh && it->second != partitions[row]) return false;
    }
    return true;
}

void CheckAgainstPython(const json& fixture) {
    for (const auto& [name, c] : fixture.at("cases").items()) {
        const GroupedSplit split = Split(c);
        const auto expected = c.at("partition").get<std::vector<int>>();
        size_t differ = 0, first = expected.size();
        for (size_t row = 0; row < expected.size(); ++row)
            if (row >= split.partitions.size() || split.partitions[row] != expected[row]) {
                ++differ;
                first = std::min(first, row);
            }
        Check(split.partitions.size() == expected.size() && differ == 0,
              name + ": " + std::to_string(differ) + " rows in another part than Python's (first row " +
                  std::to_string(first) + ")");
        const auto groups = c.at("groups").get<std::vector<int64_t>>();
        Check(GroupsWhole(groups, split.partitions), name + ": a group is in two parts");
        uint64_t total = 0;
        for (int p = 0; p < 3; ++p) {
            const auto counted = static_cast<uint64_t>(std::count(expected.begin(), expected.end(), p));
            Check(split.rows[p] == counted, name + ": the rows counted in part " + std::to_string(p));
            total += split.rows[p];
        }
        Check(total == groups.size(), name + ": every row in a part");
    }
}

// Four speakers of 100 rows at 0.8 / 0.1 / 0.1: no part asked for is empty.
void CheckNoAskedPartEmpty(const json& fixture) {
    const GroupedSplit split = Split(fixture.at("cases").at("four_speakers"));
    Check(split.group_count == 4, "four speakers are four groups");
    Check(split.rows == std::array<uint64_t, 3>{200, 100, 100} && split.groups == std::array<uint64_t, 3>{2, 1, 1},
          "four speakers: 2 / 1 / 1 speakers, 200 / 100 / 100 rows");
    const GroupedSplit two = Split(fixture.at("cases").at("two_groups_three_parts"));
    Check(two.group_count == 2 && two.asked == std::array<bool, 3>{true, true, true} && two.groups[2] == 0,
          "two groups for three parts: one part asked for stays empty, and the counts say so");
    const GroupedSplit no_val = Split(fixture.at("cases").at("no_validation"));
    Check(!no_val.asked[1] && no_val.rows[1] == 0 && no_val.groups[1] == 0, "a part not asked for gets no group");
}

// A shuffled split numbers the groups, not the rows: the same rows in another
// order keep their parts.
void CheckRowOrderDoesNotMatter(const json& fixture) {
    for (const char* name : {"drawn_40_groups", "four_speakers"}) {
        const json& c = fixture.at("cases").at(name);
        const auto groups = c.at("groups").get<std::vector<int64_t>>();
        const GroupedSplit before = Split(c);
        std::vector<size_t> order(groups.size());
        std::iota(order.begin(), order.end(), size_t{0});
        std::reverse(order.begin(), order.end());
        std::rotate(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(order.size() / 3), order.end());
        std::vector<int64_t> moved;
        for (const size_t row : order) moved.push_back(groups[row]);
        json other = c;
        other["groups"] = moved;
        const GroupedSplit after = Split(other);
        bool same = true;
        for (size_t k = 0; k < order.size(); ++k) same = same && after.partitions[k] == before.partitions[order[k]];
        Check(same, std::string(name) + ": the rows in another order changed parts");
    }
}

void CheckRowsAlone() {
    const std::vector<int64_t> groups = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    const GroupedSplit split = AssignGroupedSplitPartitions(groups, 0.8f, 0.1f, 0.1f, true, 42);
    Check(split.group_count == 10 && split.rows == std::array<uint64_t, 3>{8, 1, 1},
          "ten rows alone split as ten groups of one: 8 / 1 / 1");
}

// SplitSamples reads each usable sample's group by its number and leaves the
// others out; the parts hold sample numbers in set order.
void CheckSplitSamples() {
    const std::vector<size_t> usable = {0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11};  // sample 3 cannot be used
    const std::vector<int> labels(12, 0);
    const std::vector<int64_t> groups = {0, 0, 1, 9, 1, 2, 2, 3, 3, 4, 4, 5};
    cyxwiz::SampleSplitSettings settings;
    settings.train = 0.6f;
    settings.val = 0.2f;
    settings.test = 0.2f;
    const auto parts = cyxwiz::SplitSamples(usable, labels, settings, groups);
    std::vector<size_t> all;
    for (const auto* part : {&parts.train, &parts.val, &parts.test}) {
        Check(std::is_sorted(part->begin(), part->end()), "a part's samples in set order");
        all.insert(all.end(), part->begin(), part->end());
    }
    std::sort(all.begin(), all.end());
    Check(all == usable, "every usable sample in one part, sample 3 in none");
    std::map<int64_t, int> part_of;
    for (int p = 0; p < 3; ++p)
        for (const size_t s : p == 0 ? parts.train : p == 1 ? parts.val : parts.test) {
            const auto [it, fresh] = part_of.emplace(groups[s], p);
            Check(fresh || it->second == p, "group " + std::to_string(groups[s]) + " in two parts");
        }
    Check(!parts.val.empty() && !parts.test.empty(), "six groups fill three parts");

    // Without groups: the stratified split of before, whatever the groups say.
    const auto plain = cyxwiz::SplitSamples(usable, labels, settings);
    const auto again = cyxwiz::SplitSamples(usable, labels, settings, {});
    Check(plain.train == again.train && plain.val == again.val && plain.test == again.test,
          "no groups: the split without them");
}

template <typename Builder, typename Value>
std::shared_ptr<arrow::Array> ArrayOf(const std::vector<Value>& values, bool last_is_null = false) {
    Builder builder;
    for (size_t i = 0; i < values.size(); ++i)
        if (last_is_null && i + 1 == values.size()) (void)builder.AppendNull();
        else (void)builder.Append(values[i]);
    std::shared_ptr<arrow::Array> array;
    if (!builder.Finish(&array).ok()) throw std::runtime_error("cannot build a column");
    return array;
}

// 40 rows of 8 classes of uneven sizes, a row number, and their class as text
// and as a number that does not start at 0.
struct Labelled {
    std::vector<std::string> names;
    std::vector<int64_t> numbers;
    std::vector<int> labels;
    std::shared_ptr<arrow::Table> table;
};

Labelled Classes(bool last_without_class = false) {
    Labelled out;
    std::vector<double> x;
    for (int row = 0; row < 40; ++row) {
        const int c = (row * row + row / 7) % 8;
        out.labels.push_back(c);
        out.names.push_back("class " + std::string(1, static_cast<char>('h' - c)));
        out.numbers.push_back(100 + 10 * c);
        x.push_back(row);
    }
    out.table = arrow::Table::Make(
        arrow::schema({arrow::field("x", arrow::float64()), arrow::field("name", arrow::utf8()),
                       arrow::field("number", arrow::int64())}),
        {ArrayOf<arrow::DoubleBuilder>(x), ArrayOf<arrow::StringBuilder>(out.names, last_without_class),
         ArrayOf<arrow::Int64Builder>(out.numbers)});
    return out;
}

std::vector<int> PartsOf(const std::shared_ptr<arrow::Table>& marked) {
    const auto combined = marked->CombineChunks().ValueOrDie();
    const auto parts = std::static_pointer_cast<arrow::Int8Array>(
        combined->GetColumnByName(cyxwiz::kSplitPartitionColumn)->chunk(0));
    std::vector<int> out;
    for (int64_t row = 0; row < parts->length(); ++row) out.push_back(parts->Value(row));
    return out;
}

void CheckWholeClasses() {
    const Labelled rows = Classes();
    std::vector<size_t> usable(rows.labels.size());
    std::iota(usable.begin(), usable.end(), size_t{0});
    for (const bool shuffle : {true, false}) {
        const std::string how = shuffle ? "shuffled: " : "in file order: ";
        cyxwiz::SampleSplitSettings settings;
        settings.train = 0.6f;
        settings.val = 0.2f;
        settings.test = 0.2f;
        settings.seed = 11;
        settings.shuffle = shuffle;
        settings.stratified = true;  // has no say
        settings.whole_classes = true;
        const auto samples = cyxwiz::SplitSamples(usable, rows.labels, settings);
        std::vector<int> part(rows.labels.size(), -1);
        for (const size_t s : samples.train) part[s] = 0;
        for (const size_t s : samples.val) part[s] = 1;
        for (const size_t s : samples.test) part[s] = 2;
        std::map<int, std::set<int>> parts_of;
        std::set<int> filled;
        for (size_t s = 0; s < part.size(); ++s) {
            parts_of[rows.labels[s]].insert(part[s]);
            filled.insert(part[s]);
        }
        Check(parts_of.size() == 8 && filled == std::set<int>({0, 1, 2}) &&
                  std::all_of(parts_of.begin(), parts_of.end(), [](const auto& c) { return c.second.size() == 1; }),
              how + "every class of the samples is in one part, and no part is empty");

        // A table reads the same classes, numbered as they first appear, so
        // its parts are those of samples labelled so.
        std::map<int, int> as_met;
        std::vector<int> met;
        for (const int label : rows.labels) met.push_back(as_met.emplace(label, static_cast<int>(as_met.size())).first->second);
        const auto expected = cyxwiz::SplitSamples(usable, met, settings);
        std::vector<int> table_part(met.size(), 0);
        for (const size_t s : expected.val) table_part[s] = 1;
        for (const size_t s : expected.test) table_part[s] = 2;

        const auto path = std::filesystem::temp_directory_path() / (shuffle ? "cyxwiz_whole_classes_a.parquet"
                                                                            : "cyxwiz_whole_classes_b.parquet");
        {
            auto sink = arrow::io::FileOutputStream::Open(path.string()).ValueOrDie();
            Check(parquet::arrow::WriteTable(*rows.table, arrow::default_memory_pool(), sink, 7).ok() && sink->Close().ok(),
                  "the table is written in row groups of 7");
        }
        auto on_disk = cyxwiz::ParquetBackedDataset::Open(path.string(), "whole_classes");
        Check(on_disk != nullptr, "the Parquet file opens");
        for (const char* label : {"name", "number"}) {
            cyxwiz::SplitPartitionOptions options;
            options.label_column = label;
            options.train_split = 0.6f;
            options.val_split = 0.2f;
            options.test_split = 0.2f;
            options.seed = 11;
            options.shuffle = shuffle;
            options.stratified = true;
            options.whole_classes = true;
            const auto marked = cyxwiz::AddSplitPartitionColumn(rows.table, options);
            Check(marked.ok() && PartsOf(*marked) == table_part,
                  how + "a table in memory, by its column '" + label + "': the parts of its classes " +
                      marked.status().ToString());
            if (!on_disk) continue;
            std::string error;
            const auto split = cyxwiz::BuildParquetRowSplit(*on_disk, label, {0.6, 0.2, 0.2}, shuffle, 11, error, false, true);
            Check(split && std::vector<int>(split->bucket.begin(), split->bucket.end()) == table_part &&
                      split->classes[0] + split->classes[1] + split->classes[2] == 8 && split->classes[1] > 0 &&
                      split->classes[2] > 0,
                  how + "the same table on disk, by '" + label + "': the same parts, and their classes counted " + error);
        }
        on_disk.reset();
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
    }
}

void CheckWholeClassesRefused() {
    // Two classes for three parts.
    const auto two = arrow::Table::Make(arrow::schema({arrow::field("name", arrow::utf8())}),
                                        {ArrayOf<arrow::StringBuilder>(std::vector<std::string>{"a", "b", "a", "b"})});
    cyxwiz::SplitPartitionOptions options;
    options.label_column = "name";
    options.whole_classes = true;
    const std::string words = "whole classes apart: 3 parts need 3 classes, and the label column 'name' has 2. Set a "
                              "part's ratio to 0, or set the Data Split's Parts are made of to Rows";
    const auto refused = cyxwiz::AddSplitPartitionColumn(two, options);
    Check(!refused.ok() && refused.status().message() == words,
          "fewer classes than parts: " + refused.status().message());
    options.val_split = 0.0f;
    Check(cyxwiz::AddSplitPartitionColumn(two, options).ok(), "two classes fill two parts");

    // On disk: the same, and a row without a class.
    const auto read = [](const std::shared_ptr<arrow::Table>& table, std::string& error) {
        const auto path = std::filesystem::temp_directory_path() / "cyxwiz_whole_classes_refused.parquet";
        {
            auto sink = arrow::io::FileOutputStream::Open(path.string()).ValueOrDie();
            (void)parquet::arrow::WriteTable(*table, arrow::default_memory_pool(), sink, 7);
            (void)sink->Close();
        }
        bool made = false;
        {
            const auto dataset = cyxwiz::ParquetBackedDataset::Open(path.string(), "whole_classes_refused");
            made = dataset && cyxwiz::BuildParquetRowSplit(*dataset, "name", {0.8, 0.1, 0.1}, true, 42, error, false, true);
        }
        std::error_code ignored;
        std::filesystem::remove(path, ignored);
        return made;
    };
    std::string error;
    Check(!read(two, error) && error == words, "on disk, fewer classes than parts: " + error);
    Check(!read(Classes(true).table, error) &&
              error == "whole classes apart needs a class in every row; 'name' has empty cells",
          "on disk, a row without a class: " + error);
    const auto empty_cell = cyxwiz::AddSplitPartitionColumn(Classes(true).table, options);
    Check(!empty_cell.ok() && empty_cell.status().message() == error,
          "in memory, the same words: " + empty_cell.status().message());
}

// The classes' numbers: Train's from 0 in the usual order (names sorted,
// numbers in number order), never kept as they are; then the others.
void CheckWholeClassNumbers() {
    const auto names = ArrayOf<arrow::StringBuilder>(std::vector<std::string>{"d", "b", "d", "a", "c", "e"});
    const std::vector<int8_t> parts = {0, 0, 0, 1, 2, 1};
    cyxwiz::LabelPass pass(cyxwiz::LabelMode::ClassIndex, "who", 2, true);
    pass.Add(*names, parts.data());
    const auto policy = pass.Finish();
    Check(policy->classes == std::vector<std::string>({"b", "d"}) &&
              policy->other_classes == std::vector<std::string>({"a", "c", "e"}) &&
              policy->train_counts == std::vector<uint64_t>({1, 2}) && policy->ClassOf("b") == 0 &&
              policy->ClassOf("d") == 1 && policy->ClassOf("a") == 2 && policy->ClassOf("c") == 3 && policy->ClassOf("e") == 4,
          "names: the Train classes are 0 and 1, the others 2, 3 and 4");

    // 0, 1 and 2 are kept as they are elsewhere; here Train holds 0 and 2.
    const auto numbers = ArrayOf<arrow::Int64Builder>(std::vector<int64_t>{2, 0, 1, 5});
    const std::vector<int8_t> number_parts = {0, 0, 1, 2};
    cyxwiz::LabelPass number_pass(cyxwiz::LabelMode::ClassIndex, "who", 2, true);
    number_pass.Add(*numbers, number_parts.data());
    const auto numbered = number_pass.Finish();
    Check(numbered->ClassOf(0.0) == 0 && numbered->ClassOf(2.0) == 1 && numbered->ClassOf(1.0) == 2 &&
              numbered->ClassOf(5.0) == 3 && numbered->AllClassNames() == std::vector<std::string>({"0", "2", "1", "5"}),
          "numbers: Train's 0 and 2 are the classes 0 and 1");

    // A set of folders: the run's class of each of the set's own.
    cyxwiz::TrainingConfiguration config;
    config.loss_type = gui::NodeType::AngularMarginLoss;
    config.output_size = 2;
    config.target.required_by_objective = true;
    config.target.origin = cyxwiz::TargetOrigin::DatasetStructure;
    config.target.value_kind = cyxwiz::TargetValueKind::Categorical;
    config.dataset_roles.policy.whole_classes = true;
    const std::vector<std::string> folders = {"a", "b", "c", "d"};
    const auto items = cyxwiz::ItemLabelPolicy(config, {3, 1, 3}, folders);
    Check(items && items->classes == std::vector<std::string>({"b", "d"}) &&
              items->item_classes == std::vector<int32_t>({2, 0, 3, 1}) && items->RunClassOf(3) == 1 &&
              items->ClassOf("c") == 3 && items->train_counts == std::vector<uint64_t>({1, 2}),
          "folders: the Train ones are 0 and 1, the others 2 and 3");
    config.output_size = 4;
    std::string refused;
    try {
        (void)cyxwiz::ItemLabelPolicy(config, {3, 1, 3}, folders);
    } catch (const std::exception& e) {
        refused = e.what();
    }
    Check(refused == "the Train part holds 2 classes, and the model has 4 class outputs: compile the graph again, or set "
                     "the last layer to 2 classes",
          "a model of other outputs than the Train classes: " + refused);
}

// The fingerprint of the default partition manifest, worked out by hand
// (FNV-1a 64 of its text): a split without a group column keeps the one it
// had, so earlier runs still compare as the same split.
void CheckPartitionFingerprint() {
    cyxwiz::ResolvedDatasetPartitions partitions;
    Check(cyxwiz::BuildPartitionManifestFingerprint(partitions.manifest) == "e324e774225b3b05",
          "the partition fingerprint without a group column is the one it always was");
    partitions.manifest.whole_classes = true;
    Check(cyxwiz::BuildPartitionManifestFingerprint(partitions.manifest) != "e324e774225b3b05",
          "whole classes apart is another split");
    partitions.manifest.whole_classes = false;
    partitions.policy.stratified = true;
    partitions.policy.method = cyxwiz::PartitionSplitMethod::Stratified;
    partitions.manifest.stratified = true;
    partitions.manifest.split_method = cyxwiz::PartitionSplitMethod::Stratified;
    cyxwiz::SetSplitGroupColumn(partitions, "");
    Check(partitions.policy.group_column.empty() && partitions.policy.stratified,
          "no group column changes nothing");
    cyxwiz::SetSplitGroupColumn(partitions, "speaker");
    Check(partitions.policy.group_column == "speaker" && !partitions.policy.stratified &&
              partitions.policy.method == cyxwiz::PartitionSplitMethod::Random &&
              partitions.manifest.group_column == "speaker" && !partitions.manifest.stratified,
          "a group column: the split keeps it whole and is not by class");
    Check(cyxwiz::BuildPartitionManifestFingerprint(partitions.manifest) == "379d4e5d00a0caef",
          "the group column is part of the partition fingerprint");
    cyxwiz::ResolvedDatasetPartitions supplied;
    supplied.policy.method = cyxwiz::PartitionSplitMethod::None;
    cyxwiz::SetSplitGroupColumn(supplied, "speaker");
    Check(supplied.policy.group_column.empty(), "every role supplied: nothing is split, no group column");
}

}  // namespace

int main() {
    cyxwiz::test::BeginHostOracleTest("test_grouped_split");
    const std::filesystem::path path = std::filesystem::path(CYXWIZ_SOURCE_ROOT) / "cyxwiz-engine" / "tests" /
                                       "computation_truth" / "fixtures" / "grouped_split_reference.json";
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "FAIL: cannot open " << path.string() << '\n';
        return 1;
    }
    const json fixture = json::parse(in);
    CheckAgainstPython(fixture);
    CheckNoAskedPartEmpty(fixture);
    CheckRowOrderDoesNotMatter(fixture);
    CheckRowsAlone();
    CheckSplitSamples();
    CheckWholeClasses();
    CheckWholeClassesRefused();
    CheckWholeClassNumbers();
    CheckPartitionFingerprint();
    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS: grouped split, " << fixture.at("cases").size() << " cases against Python\n";
    return 0;
}
