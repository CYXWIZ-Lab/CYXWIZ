#include "sample_gallery_presentation.h"

#include "count_text.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>

namespace cyxwiz::samples {

namespace {

char Lower(char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; }

// What the filter asks, worked out once for all rows.
struct Filter {
    struct Wanted {
        const Category* category;
        int32_t value;
    };
    std::vector<Wanted> picks;
    uint32_t check = 0;                          // the bit asked for; 0: any row
    std::string_view search;
    std::vector<std::vector<bool>> value_found;  // per category, the values the search is in

    bool Keeps(const Source& source, size_t row) const {
        for (const Wanted& wanted : picks)
            if (row >= wanted.category->of_row.size() || wanted.category->of_row[row] != wanted.value) return false;
        if (check != 0 && !(source.Flags(row) & check)) return false;
        if (search.empty()) return true;
        const auto& categories = source.Categories();
        for (size_t c = 0; c < categories.size(); ++c) {
            const int32_t value = row < categories[c].of_row.size() ? categories[c].of_row[row] : -1;
            if (value >= 0 && static_cast<size_t>(value) < value_found[c].size() && value_found[c][static_cast<size_t>(value)])
                return true;
        }
        return Contains(source.Text(row), search) || Contains(source.File(row), search);
    }
};

std::string ValueOf(const Category& category, size_t row) {
    const int32_t value = row < category.of_row.size() ? category.of_row[row] : -1;
    return value >= 0 && static_cast<size_t>(value) < category.values.size() ? category.values[static_cast<size_t>(value)]
                                                                            : std::string();
}

std::vector<size_t> CountValues(const Category& category) {
    std::vector<size_t> counts(category.values.size(), 0);
    for (const int32_t value : category.of_row)
        if (value >= 0 && static_cast<size_t>(value) < counts.size()) ++counts[static_cast<size_t>(value)];
    return counts;
}

// The rows of `order` by a number each; NaN last, equal ones in the set's order.
void SortByNumber(std::vector<uint32_t>& order, const std::vector<double>& rank, bool descending) {
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const double x = rank[a], y = rank[b];
        if (std::isnan(x) || std::isnan(y)) return !std::isnan(x) && std::isnan(y);
        return descending ? x > y : x < y;
    });
}

void Sort(const Input& in, std::vector<uint32_t>& order) {
    const Source& source = *in.source;
    if (in.sort.empty()) return;
    if (in.sort == "random") {
        // Fisher-Yates on the engine's raw draws (std::shuffle's use of
        // them differs between standard libraries).
        std::mt19937 rng(in.seed);
        for (size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[rng() % i]);
        return;
    }
    if (in.sort == "file") {
        std::vector<std::string_view> names(source.Count());
        for (const uint32_t row : order) names[row] = source.File(row);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return in.descending ? names[a] > names[b] : names[a] < names[b];
        });
        return;
    }
    std::vector<double> rank(source.Count(), std::numeric_limits<double>::quiet_NaN());
    if (in.sort.rfind("category:", 0) == 0) {
        const auto& categories = source.Categories();
        const auto it = std::find_if(categories.begin(), categories.end(),
                                     [&](const Category& c) { return in.sort.compare(9, std::string::npos, c.name) == 0; });
        if (it == categories.end()) return;
        for (const uint32_t row : order)
            if (row < it->of_row.size() && it->of_row[row] >= 0) rank[row] = it->of_row[row];
    } else {
        const auto& columns = source.Columns();
        const auto it = std::find_if(columns.begin(), columns.end(), [&](const Column& c) { return c.key == in.sort; });
        if (it == columns.end()) return;
        const auto column = static_cast<size_t>(it - columns.begin());
        for (const uint32_t row : order) rank[row] = source.Rank(row, column);
    }
    SortByNumber(order, rank, in.descending);
}

}  // namespace

bool Contains(std::string_view text, std::string_view wanted) {
    return std::search(text.begin(), text.end(), wanted.begin(), wanted.end(),
                       [](char a, char b) { return Lower(a) == Lower(b); }) != text.end() ||
           wanted.empty();
}

std::string DiskText(int64_t bytes) {
    char out[32];
    if (bytes >= 1000 * 1000) std::snprintf(out, sizeof(out), "%.1f MB", static_cast<double>(bytes) / 1e6);
    else std::snprintf(out, sizeof(out), "%.1f KB", static_cast<double>(bytes) / 1e3);
    return out;
}

View Build(const Input& in) {
    View v;
    if (!in.source) return v;
    const Source& source = *in.source;
    const size_t count = source.Count();
    const auto& categories = source.Categories();
    const auto& checks = source.Checks();

    Filter filter;
    filter.search = in.search;
    for (const Category& category : categories) {
        const std::vector<size_t> counts = CountValues(category);
        Choice choice;
        choice.category = category.name;
        choice.options.reserve(category.values.size());
        std::vector<bool> found(category.values.size(), false);
        const auto pick = std::find_if(in.picks.begin(), in.picks.end(),
                                       [&](const Pick& p) { return p.category == category.name; });
        for (size_t i = 0; i < category.values.size(); ++i) {
            choice.options.push_back({category.values[i], CountText(counts[i])});
            if (pick != in.picks.end() && choice.chosen < 0 && pick->value == category.values[i]) choice.chosen = static_cast<int>(i);
            found[i] = !in.search.empty() && Contains(category.values[i], in.search);
        }
        if (choice.chosen >= 0) filter.picks.push_back({&category, choice.chosen});
        choice.shown = choice.chosen >= 0 ? category.values[static_cast<size_t>(choice.chosen)]
                                          : "All " + CountText(category.values.size());
        filter.value_found.push_back(std::move(found));
        v.choices.push_back(std::move(choice));
    }

    // Chips: all, then the checks that found something (or always say so).
    std::vector<size_t> flagged(checks.size(), 0);
    for (size_t row = 0; row < count; ++row) {
        const uint32_t flags = source.Flags(row);
        if (flags == 0) continue;
        for (size_t c = 0; c < flagged.size(); ++c) flagged[c] += flags >> c & 1u;
    }
    v.chips.push_back({"", "All", "", count, CountText(count), true});
    for (size_t c = 0; c < checks.size(); ++c) {
        if (flagged[c] == 0 && !checks[c].always) continue;
        const bool on = checks[c].key == in.check;
        if (on) {
            filter.check = uint32_t{1} << c;
            v.chips.front().on = false;
        }
        v.chips.push_back({checks[c].key, checks[c].label, checks[c].tip, flagged[c], CountText(flagged[c]), on});
    }

    const auto& orders = source.Orders();
    for (size_t o = 0; o < orders.size(); ++o)
        if (orders[o].sort == in.sort && orders[o].descending == in.descending) v.order = static_cast<int>(o);

    // The matching rows, sorted.
    std::vector<uint32_t> order;
    order.reserve(count);
    for (size_t row = 0; row < count; ++row)
        if (filter.Keeps(source, row)) order.push_back(static_cast<uint32_t>(row));
    Sort(in, order);
    v.matching = order.size();
    v.matching_text = CountText(order.size()) + " of " + CountText(count) + " " + source.Many() + source.Where();
    v.matches = std::move(order);
    Turn(in, v);
    return v;
}

void Turn(const Input& in, View& v) {
    if (!in.source) return;
    const Source& source = *in.source;
    const size_t count = source.Count();
    const auto& categories = source.Categories();
    const auto& checks = source.Checks();
    const std::vector<uint32_t>& order = v.matches;
    v.shown.clear();
    for (auto* texts : {&v.files, &v.tags, &v.flags, &v.sizes}) texts->clear();
    v.groups.clear();
    v.cells.clear();
    v.selected = v.previous = v.next = -1;
    v.detail_title.clear();
    v.detail.clear();
    v.position.clear();
    v.strip.clear();

    // The page.
    const size_t per_page = std::max<size_t>(1, in.per_page);
    v.pages = (order.size() + per_page - 1) / per_page;
    v.page = v.pages == 0 ? 0 : std::min(in.page, v.pages - 1);
    const size_t begin = v.page * per_page;
    const size_t end = std::min(order.size(), begin + per_page);
    const size_t columns = source.Columns().size();
    for (size_t k = begin; k < end; ++k) {
        const uint32_t row = order[k];
        v.shown.push_back(row);
        v.files.emplace_back(source.File(row));
        std::vector<std::string> groups;
        groups.reserve(categories.size());
        for (const Category& category : categories) groups.push_back(ValueOf(category, row));
        v.tags.push_back(groups.empty() ? std::string() : groups.front());
        v.groups.push_back(std::move(groups));
        std::string flag;
        size_t more = 0;
        const uint32_t flags = source.Flags(row);
        for (size_t c = 0; c < checks.size(); ++c) {
            if (!checks[c].named || !(flags >> c & 1u)) continue;
            if (flag.empty()) flag = checks[c].label;
            else ++more;
        }
        v.flags.push_back(more > 0 ? flag + " +" + std::to_string(more) : flag);
        v.sizes.push_back(source.Size(row));
        std::vector<std::string> cells;
        cells.reserve(columns);
        for (size_t c = 0; c < columns; ++c) cells.push_back(source.Cell(row, c));
        v.cells.push_back(std::move(cells));
    }
    v.has_previous = v.page > 0;
    v.has_next = v.page + 1 < v.pages;
    v.showing = order.empty() ? std::string("No ") + source.One() + " matches."
                              : CountText(begin + 1) + " to " + CountText(end) + " of " + CountText(order.size());

    // The selected sample, while the filter keeps it.
    const auto at = in.selected < 0 || static_cast<size_t>(in.selected) >= count
                        ? order.end()
                        : std::find(order.begin(), order.end(), static_cast<uint32_t>(in.selected));
    if (at != order.end()) {
        const auto place = static_cast<size_t>(at - order.begin());
        const auto row = static_cast<size_t>(in.selected);
        v.selected = in.selected;
        v.detail_title = source.File(row);
        v.detail.push_back({"Row", CountText(row + 1) + " of " + CountText(count)});
        for (auto& fact : source.Detail(row)) v.detail.push_back(std::move(fact));
        v.position = CountText(place + 1) + " of " + CountText(order.size());
        if (place > 0) v.previous = order[place - 1];
        if (place + 1 < order.size()) v.next = order[place + 1];
        const size_t from = place > in.strip_radius ? place - in.strip_radius : 0;
        const size_t to = std::min(order.size(), place + in.strip_radius + 1);
        v.strip.assign(order.begin() + static_cast<std::ptrdiff_t>(from), order.begin() + static_cast<std::ptrdiff_t>(to));
    }
}

}  // namespace cyxwiz::samples
