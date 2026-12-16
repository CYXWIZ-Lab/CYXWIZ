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
// The partition fingerprint and policy: a split without a group column keeps
// the fingerprint it had; SetSplitGroupColumn makes the split not by class.
#include "oracle/oracle_header.h"

#include "../src/core/dataset_partitions.h"
#include "../src/core/sample_split.h"
#include "../src/core/split_partitioning.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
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

// The fingerprint of the default partition manifest, worked out by hand
// (FNV-1a 64 of its text): a split without a group column keeps the one it
// had, so earlier runs still compare as the same split.
void CheckPartitionFingerprint() {
    cyxwiz::ResolvedDatasetPartitions partitions;
    Check(cyxwiz::BuildPartitionManifestFingerprint(partitions.manifest) == "e324e774225b3b05",
          "the partition fingerprint without a group column is the one it always was");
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
    Check(cyxwiz::BuildPartitionManifestFingerprint(partitions.manifest) == "daada6dc697bb07b",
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
    CheckPartitionFingerprint();
    if (failures) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS: grouped split, " << fixture.at("cases").size() << " cases against Python\n";
    return 0;
}
