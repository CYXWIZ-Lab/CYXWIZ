#pragma once

// Explore > Samples: the samples of a set by page, filtered by its category
// columns, its checks and a search, sorted, with the picked one's facts; as a
// grid, a list or one sample in the viewer. What a type of data has to say
// about its samples is behind Source: image_gallery_presentation.h for images,
// sound_gallery_presentation.h for recordings. Pure data in and out;
// gui/data_studio/samples_view draws it.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cyxwiz::samples {

// A column that puts each sample in one group: its class, its speaker, its
// part of the split.
struct Category {
    std::string name;                 // "class", "speaker", "part"
    std::vector<std::string> values;  // as shown
    std::vector<int32_t> of_row;      // an index in values; -1: none
};

// Something a sample can be flagged for, one bit of Source::Flags.
struct Check {
    std::string key;    // "quiet"
    std::string label;  // "Quiet"
    std::string tip;    // what is flagged, in numbers
    bool always = false;  // its chip shows a count of 0 too
    bool named = true;    // named on a tile; false: it sums up others ("Fails a check")
};

// A column of the list, after the file and the categories.
struct Column {
    std::string key, label;
    float weight = 1.0f;          // its share of the width
    bool sortable = true;
    bool largest_first = false;   // the first click on its header
    bool verdict = false;         // drawn in the colour of a flag when the sample has one
};

// An entry of the Sort list.
struct Order {
    std::string label;
    std::string sort;  // Input::sort
    bool descending = false;
};

using Facts = std::vector<std::pair<std::string, std::string>>;

// The samples of one set. Every call is made for the rows a page shows, or
// once per row when the filter, the search or the sort changes.
class Source {
public:
    virtual ~Source() = default;
    virtual const char* One() const = 0;   // "image"
    virtual const char* Many() const = 0;  // "images"
    // " of the column 'audio'": the one of a table that names them; empty: a set.
    virtual std::string Where() const { return {}; }
    virtual size_t Count() const = 0;
    virtual std::string_view File(size_t row) const = 0;  // its name
    virtual std::string Path(size_t row) const = 0;  // the whole path, UTF-8
    // The first is what a tile is labelled with.
    virtual const std::vector<Category>& Categories() const = 0;
    virtual const std::vector<Check>& Checks() const = 0;
    virtual uint32_t Flags(size_t row) const = 0;  // bit i: Checks()[i]
    virtual const std::vector<Column>& Columns() const = 0;
    virtual std::string Cell(size_t row, size_t column) const = 0;
    // The number a column sorts by; NaN sorts last in both directions.
    virtual double Rank(size_t row, size_t column) const = 0;
    virtual const std::vector<Order>& Orders() const = 0;  // the first: the set's own
    // Short, for a tile's corner: "500 x 370", "0.48 s".
    virtual std::string Size(size_t row) const = 0;
    virtual Facts Detail(size_t row) const = 0;
    // Its text, when it has one (a transcript), for the search; "" else.
    virtual std::string_view Text(size_t) const { return {}; }
};

// Text on both sides of a search: the ASCII letters of either case are the
// same, other letters as they are written.
bool Contains(std::string_view text, std::string_view wanted);

// A category's rows of one value.
struct Pick {
    std::string category, value;
};

struct Input {
    const Source* source = nullptr;
    std::vector<Pick> picks{};  // at most one per category; one that names nothing is dropped
    std::string check{};      // a Check's key; "": all
    std::string search{};     // in the file's name, its categories and its text
    // "": the set's order; "file"; "category:<name>"; a Column's key;
    // "random": a shuffle by `seed`, the same for the same seed and filter on
    // every platform.
    std::string sort{};
    bool descending = false;
    uint32_t seed = 0;
    size_t page = 0;
    size_t per_page = 60;
    long long selected = -1;  // a row index, -1 none
    size_t strip_radius = 5;  // the viewer's filmstrip: samples each side of the selected
};

struct Chip {
    std::string key, label, tip;
    size_t count = 0;
    std::string count_text;  // "25,000"
    bool on = false;
};

// A category's drop-down.
struct Choice {
    struct Option {
        std::string value, count_text;
    };
    std::string category;
    std::string shown;             // "All 10", "theo"
    int chosen = -1;               // an index in options; -1: all
    std::vector<Option> options;
};

struct View {
    std::vector<Choice> choices;
    std::vector<Chip> chips;               // all, then the checks
    int order = -1;                        // Source::Orders() in use; -1: another
    std::vector<uint32_t> shown;           // row indices on this page, in order
    // Per shown sample.
    std::vector<std::string> files, tags, flags, sizes;  // "blurry +1"; "" when nothing was found
    std::vector<std::vector<std::string>> groups;        // its value in each category
    std::vector<std::vector<std::string>> cells;         // Source::Columns()
    size_t matching = 0;                   // rows the filter keeps
    std::string matching_text;             // "100 of 400 recordings of the column 'audio'"
    size_t page = 0, pages = 0;
    bool has_previous = false, has_next = false;
    std::string showing;                   // "1 to 60 of 25,000"
    long long selected = -1;               // kept only while the filter keeps it
    std::string detail_title;              // the selected file's name
    Facts detail;
    // The viewer: where the selected sample is among the matching ones
    // ("1 of 25,000"), its neighbours, and the filmstrip around it.
    std::string position;
    long long previous = -1, next = -1;
    std::vector<uint32_t> strip;           // row indices, the selected among them
    // Each matching sample in order, for moving the pick by keys; row indices.
    std::vector<uint32_t> matches;
};

View Build(const Input& in);
// `view`, built of the same samples, filter, search and order as `in` asks for,
// with another page or pick: the rows are not filtered and sorted again.
void Turn(const Input& in, View& view);

// "93.3 KB", "3.1 MB".
std::string DiskText(int64_t bytes);

}  // namespace cyxwiz::samples
