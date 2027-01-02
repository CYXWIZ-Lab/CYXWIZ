// Explore > Samples, the page's own model (sample_gallery_presentation.h),
// on a type of data that is neither an image nor a sound: lists, search,
// checks, sorting, pages, the viewer's neighbours, and a set of 100,000.

#include "../src/core/sample_gallery_presentation.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace cyxwiz::samples;

namespace {

int failures = 0;

void Check(bool condition, const std::string& message) {
    std::printf("  %s %s\n", condition ? "ok  " : "FAIL", message.c_str());
    if (!condition) ++failures;
}

// Letters: a file name, a writer, a number of words, a text.
struct Letters : Source {
    std::vector<std::string> files, texts;
    std::vector<double> words;  // NaN: cannot be read
    std::vector<uint32_t> flags;
    std::vector<Category> categories;

    const char* One() const override { return "letter"; }
    const char* Many() const override { return "letters"; }
    size_t Count() const override { return files.size(); }
    std::string_view File(size_t row) const override { return files[row]; }
    std::string Path(size_t row) const override { return "letters/" + files[row]; }
    const std::vector<Category>& Categories() const override { return categories; }
    const std::vector<cyxwiz::samples::Check>& Checks() const override {
        static const std::vector<cyxwiz::samples::Check> checks = {
            {"any", "Fails", "", false, false}, {"short", "Short", "", true}, {"torn", "Torn", ""}};
        return checks;
    }
    uint32_t Flags(size_t row) const override { return flags[row]; }
    const std::vector<Column>& Columns() const override {
        static const std::vector<Column> columns = {{"words", "words"}};
        return columns;
    }
    std::string Cell(size_t row, size_t) const override {
        return std::isnan(words[row]) ? "" : std::to_string(static_cast<int>(words[row]));
    }
    double Rank(size_t row, size_t) const override { return words[row]; }
    const std::vector<Order>& Orders() const override {
        static const std::vector<Order> orders = {{"Dataset order", ""}, {"Longest", "words", true}};
        return orders;
    }
    std::string Size(size_t row) const override { return Cell(row, 0); }
    Facts Detail(size_t row) const override { return {{"Words", Cell(row, 0)}}; }
    std::string_view Text(size_t row) const override { return texts[row]; }
};

Letters Five() {
    Letters l;
    l.files = {"b.txt", "a.txt", "Gr\xC3\xBC\xC3\x9F" "e.txt", "d.txt", "c.txt"};
    l.texts = {"Dear Anna", "", "Viele Gr\xC3\xBC\xC3\x9F" "e", "dear all", "bye"};
    l.words = {30, 5, 12, std::numeric_limits<double>::quiet_NaN(), 30};
    l.flags = {0, 0b011, 0, 0b101, 0};
    l.categories = {{"writer", {"Anna", "Ben"}, {0, 1, 1, -1, 0}}, {"year", {"1999", "2001"}, {0, 0, 1, 1, 1}}};
    return l;
}

using Rows = std::vector<uint32_t>;

void TestListsAndSearch() {
    std::printf("Lists, checks and search\n");
    const Letters letters = Five();
    Input in;
    in.source = &letters;
    View v = Build(in);
    Check(v.choices.size() == 2 && v.choices[0].shown == "All 2" && v.choices[1].options[1].count_text == "3",
          "every category column has its list, with counts");
    Check(v.chips.size() == 4 && v.chips[2].label == "Short" && v.chips[2].count_text == "1", "all, then the checks");
    Check(v.flags[1] == "Short" && v.flags[3] == "Torn" && v.flags[0].empty(), "a tile names what was found, not the sum of it");
    Check(v.groups[3] == std::vector<std::string>({"", "2001"}), "a sample in no group has an empty cell");
    in.picks = {{"writer", "Ben"}, {"year", "2001"}};
    Check(Build(in).shown == Rows({2}), "two lists narrow together");
    in.picks = {{"writer", "Carl"}, {"month", "May"}};
    v = Build(in);
    Check(v.matching == 5 && v.choices[0].chosen == -1, "a value and a column the set does not have filter nothing");
    in.picks.clear();
    in.check = "torn";
    v = Build(in);
    Check(v.shown == Rows({3}) && v.chips[3].on && !v.chips[0].on && v.matching_text == "1 of 5 letters", "one check: " + v.matching_text);
    in.check.clear();
    in.search = "ANNA";
    Check(Build(in).shown == Rows({0, 4}), "the search is in the categories and the text, in either case");
    in.search = "gr\xC3\xBC";
    Check(Build(in).shown == Rows({2}), "and in names with letters outside ASCII");
    in.search = "nothing like it";
    v = Build(in);
    Check(v.shown.empty() && v.showing == "No letter matches." && v.pages == 0, "a search nothing has");
}

void TestOrderAndPick() {
    std::printf("Order, pages and the picked sample\n");
    const Letters letters = Five();
    Input in;
    in.source = &letters;
    Check(Build(in).order == 0, "the set's own order is the first of the Sort list");
    in.sort = "words";
    Check(Build(in).shown == Rows({1, 2, 0, 4, 3}) && Build(in).order == -1, "smallest first, what has no number last");
    in.descending = true;
    Check(Build(in).shown == Rows({0, 4, 2, 1, 3}) && Build(in).order == 1, "largest first, equal ones in the set's order, no number last");
    in.sort = "file";
    in.descending = false;
    Check(Build(in).shown == Rows({2, 1, 0, 4, 3}), "by file name");
    in.sort = "category:writer";
    Check(Build(in).shown == Rows({0, 4, 1, 2, 3}), "by a category, those without one last");
    in.sort = "no such column";
    Check(Build(in).shown == Rows({0, 1, 2, 3, 4}), "an order the set does not have is its own");
    in.sort = "words";
    in.per_page = 2;
    in.page = 1;
    in.selected = 0;
    in.strip_radius = 1;
    const View v = Build(in);
    Check(v.shown == Rows({0, 4}) && v.showing == "3 to 4 of 5" && v.has_previous && v.has_next, "the second page");
    Check(v.position == "3 of 5" && v.previous == 2 && v.next == 4 && v.strip == Rows({2, 0, 4}), "its place and neighbours");
    Check(v.detail.size() == 2 && v.detail[0].second == "1 of 5" && v.detail[1].second == "30", "its row in the set and its facts");
    in.check = "short";
    Check(Build(in).selected == -1, "a pick the filter hides is dropped");
    in.selected = 99;
    in.check.clear();
    Check(Build(in).selected == -1, "a pick past the end of the set is dropped");
}

// Everything a view says, to compare two.
std::string Said(const View& v) {
    std::string said = v.showing + '|' + v.position + '|' + v.detail_title + '|' + std::to_string(v.page) + '|' + std::to_string(v.selected) + '|' +
                       std::to_string(v.previous) + '|' + std::to_string(v.next) + (v.has_previous ? "p" : "") + (v.has_next ? "n" : "");
    for (const auto* rows : {&v.shown, &v.strip, &v.matches})
        for (const uint32_t row : *rows) said += ' ' + std::to_string(row);
    for (const auto* texts : {&v.files, &v.tags, &v.flags, &v.sizes})
        for (const std::string& text : *texts) said += '\n' + text;
    for (const auto* rows : {&v.groups, &v.cells})
        for (const auto& row : *rows)
            for (const std::string& text : row) said += '\n' + text;
    for (const auto& [what, value] : v.detail) said += '\n' + what + '=' + value;
    return said;
}

void TestTurn() {
    std::printf("Another page or pick of the same rows\n");
    const Letters letters = Five();
    Input in;
    in.source = &letters;
    in.sort = "words";
    in.per_page = 2;
    View v = Build(in);
    bool same = true;
    for (const long long selected : {-1LL, 0LL, 3LL, 99LL})
        for (const size_t page : {size_t{2}, size_t{0}, size_t{9}, size_t{1}})
            for (const size_t per_page : {size_t{2}, size_t{60}}) {
                in.selected = selected;
                in.page = page;
                in.per_page = per_page;
                Turn(in, v);
                same = same && Said(v) == Said(Build(in));
            }
    Check(same, "turned to, it says what a new view says");
}

void TestLarge() {
    std::printf("100,000 samples\n");
    Letters l;
    const size_t count = 100000;
    Category writer{"writer", {}, {}};
    for (int w = 0; w < 100; ++w) writer.values.push_back("writer " + std::to_string(w));
    for (size_t i = 0; i < count; ++i) {
        l.files.push_back("letter_" + std::to_string(i) + ".txt");
        l.texts.push_back("the text of a letter");
        l.words.push_back(static_cast<double>(i * 7919 % count));
        l.flags.push_back(i % 10 == 0 ? 2u : 0u);
        writer.of_row.push_back(static_cast<int32_t>(i % 100));
    }
    l.categories = {writer};
    Input in;
    in.source = &l;
    in.sort = "words";
    in.search = "letter_";
    in.check = "short";
    in.selected = 500;
    const auto started = std::chrono::steady_clock::now();
    const View v = Build(in);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    Check(v.matching == 10000 && v.shown.size() == 60 && v.files.size() == 60 && v.chips.size() == 2 &&
              v.chips.back().count_text == "10,000",
          "texts are made for the page alone");
    std::printf("  a search, a check and a sort of 100,000: %.1f ms\n", ms);
    Check(ms < 1000.0, "in well under a second");

    // Every arrow key picks another one.
    in.search.clear();
    in.check.clear();
    View all = Build(in);
    const auto turning = std::chrono::steady_clock::now();
    for (int k = 0; k < 100; ++k) {
        in.selected = k;
        Turn(in, all);
    }
    const double each = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - turning).count() / 100.0;
    std::printf("  another pick among 100,000 sorted: %.2f ms\n", each);
    Check(each < 5.0, "without sorting them again");
}

}  // namespace

int main() {
    TestListsAndSearch();
    TestOrderAndPick();
    TestTurn();
    TestLarge();
    std::printf(failures == 0 ? "[PASS] sample gallery presentation\n" : "[FAIL] %d check(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
