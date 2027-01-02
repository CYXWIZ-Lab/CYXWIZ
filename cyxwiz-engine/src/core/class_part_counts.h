#pragma once

// How many classes each part of the Data Split holds (TOFIX251 251.21e), by
// the split training makes (SplitSamples for audio and images, the table
// split for tables): how many classes a Cosine Dense has when it counts them,
// the Data Split's counts of whole classes in Properties, and the compile's
// refusals. Counted when the graph compiles, from the data as it is loaded.

#include <array>
#include <cstddef>
#include <string>

namespace cyxwiz {

struct TrainingConfiguration;

struct ClassPartCounts {
    bool known = false;
    std::string reason;  // why not, when not known: "'x' is not loaded: ..."
    bool recordings = false;  // an audio set: its rows are recordings
    bool whole_classes = false;
    size_t classes = 0;                    // in the whole set
    std::array<size_t, 3> classes_in{};    // with a row in Train, Validation, Test (whole classes only for tables)
    std::array<size_t, 3> rows{};          // whole classes only for tables

    // The classes a model over the Train classes gives: whole classes apart,
    // the Train part's; otherwise every class (each is in Train).
    size_t ModelClasses() const { return whole_classes ? classes_in[0] : classes; }
};

// The counts for a compiled graph's training data and Data Split. `steps_first`:
// a data step reads the source before the Data Split, so a table's rows are not
// known here. A table's label column is read once per loaded table and split.
ClassPartCounts CountClassParts(const TrainingConfiguration& config, bool steps_first);

// How the split that keeps the rows of one value of a column together
// (SplitPolicy::group_column) divides the table a run reads, in memory or on
// disk: the run's own split, made once per loaded table, column and split.
struct GroupPartCounts {
    bool known = false;  // false without a problem: no table to count, or its rows are marked already
    std::string problem;  // why the split cannot be made
    size_t groups = 0;
    std::array<size_t, 3> rows{};  // in Train, Validation, Test; none when the parts are whole classes
};
GroupPartCounts CountGroupParts(const TrainingConfiguration& config);

// What the classes are called on screen: people in recordings (the reason to
// keep whole classes apart there is that a voice is never in two parts),
// classes elsewhere.
struct ClassWords {
    const char* one;    // "person" / "class"
    const char* many;   // "people" / "classes"
    const char* none;   // "No one" / "No class"
    const char* met;    // what the model never did with them: "heard" / "saw"
    const char* items;  // "recordings" / "rows"
};
ClassWords ClassWordsFor(bool recordings);
// The graph reads recordings (its class parts counted, or its data steps).
bool OverRecordings(const TrainingConfiguration& config);

// "28 people: 22 in Train, 3 in Validation, 3 in Test. No one is in two parts,
// so the scores are about people the model never heard."
std::string WholeClassPartsText(const ClassPartCounts& counts);

}  // namespace cyxwiz
