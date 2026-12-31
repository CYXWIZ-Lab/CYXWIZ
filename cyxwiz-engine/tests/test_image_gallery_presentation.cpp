// Explore > Samples for images (TOFIX178 1.3e): checks, class, sort, pages,
// details. Main scenario: the first six rows of a cats and dogs index, named
// cat / dog, plus a broken file.

#include "../src/core/image_gallery_presentation.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string>

using namespace cyxwiz::image_gallery;
using cyxwiz::samples::Build;
using cyxwiz::samples::Input;
using cyxwiz::samples::View;
using Rows = std::vector<uint32_t>;

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAILED: " << message << "\n";
        std::exit(1);
    }
}

const char* kDir = "D:/data/Cats_Dogs/cat_dog/";

Row Image(const std::string& file, int label, int w, int h, int64_t bytes) {
    return {kDir + file, file, label, w, h, 3, bytes, true};
}

std::vector<Row> CatsAndDogs() {
    return {Image("dog.11289.jpg", 1, 267, 399, 20800), Image("cat.10836.jpg", 0, 500, 370, 14736),
            Image("cat.7970.jpg", 0, 371, 457, 18061),  Image("cat.2212.jpg", 0, 417, 500, 18633),
            Image("dog.2653.jpg", 1, 500, 373, 31637),  Image("dog.3051.jpg", 1, 359, 359, 22695)};
}

// The page's Sort list, by its label.
void SortBy(Input& in, const std::string& label) {
    for (const auto& order : in.source->Orders()) {
        if (order.label != label) continue;
        in.sort = order.sort;
        in.descending = order.descending;
        return;
    }
    Check(false, "the Sort list has " + label);
}

std::string Fact(const View& v, const std::string& name) {
    for (const auto& [what, value] : v.detail)
        if (what == name) return value;
    return {};
}

}  // namespace

int main() {
    const Pictures numbered(CatsAndDogs(), {"0", "1"});
    Input in;
    in.source = &numbered;
    in.per_page = 4;

    View v = Build(in);
    Check(v.chips.size() == 1 && v.chips[0].label == "All" && v.chips[0].count == 6 && v.chips[0].on,
          "nothing is wrong and nothing measured: All alone");
    Check(v.choices.size() == 1 && v.choices[0].category == "class" && v.choices[0].shown == "All 2" &&
              v.choices[0].options[0].value == "0" && v.choices[0].options[0].count_text == "3",
          "the class list counts its images");
    Check(v.shown == Rows({0, 1, 2, 3}) && v.tags[0] == "1", "the first page in dataset order");
    Check(v.showing == "1 to 4 of 6" && v.pages == 2 && !v.has_previous && v.has_next, "page 1 of 2: " + v.showing);
    Check(v.selected == -1 && v.detail.empty(), "nothing selected");
    in.page = 1;
    v = Build(in);
    Check(v.shown == Rows({4, 5}) && v.showing == "5 to 6 of 6" && v.has_previous && !v.has_next, "page 2");
    in.page = 9;
    Check(Build(in).page == 1, "a page past the end shows the last");

    // Names, a class, sorting, a selection.
    const Pictures named(CatsAndDogs(), {"cat", "dog"});
    in.source = &named;
    in.page = 0;
    in.picks = {{"class", "dog"}};
    SortBy(in, "Largest");
    in.selected = 4;
    v = Build(in);
    Check(v.choices[0].shown == "dog" && v.choices[0].chosen == 1, "the chosen class is named");
    Check(v.matching == 3 && v.shown == Rows({4, 5, 0}), "dogs, largest first (500x373, 359x359, 267x399)");
    Check(v.tags == std::vector<std::string>({"dog", "dog", "dog"}), "tags are class names");
    Check(v.selected == 4 && v.detail_title == "dog.2653.jpg", "the selected dog");
    Check(v.detail.size() == 5 && v.detail[0].second == "5 of 6" && v.detail[1].second == "1 \xC2\xB7 dog" &&
              v.detail[2].second == "500 \xC3\x97 373 px, colour" && v.detail[3].second == "31.6 KB" &&
              v.detail[4].second == std::string(kDir) + "dog.2653.jpg",
          "details: " + v.detail[2].second);
    in.picks = {{"class", "cat"}};
    v = Build(in);
    Check(v.selected == -1 && v.detail.empty(), "a selection the class hides is dropped");
    SortBy(in, "Smallest");
    Check(Build(in).shown == Rows({2, 1, 3}), "cats, smallest first (371x457, 500x370, 417x500)");
    in.picks.clear();
    in.per_page = 6;
    SortBy(in, "File name");
    v = Build(in);
    Check(v.shown == Rows({1, 3, 2, 0, 4, 5}), "by name");
    Check(v.sizes[0] == "500 \xC3\x97 370" &&
              v.cells[0] == std::vector<std::string>({"500 \xC3\x97 370", "colour", "14.7 KB", "not measured"}),
          "a row's facts in the list");
    in.sort = "category:class";
    Check(Build(in).shown == Rows({1, 2, 3, 0, 4, 5}), "by class, dataset order within");
    SortBy(in, "Largest file");
    Check(Build(in).shown == Rows({4, 5, 0, 3, 2, 1}), "largest file first");

    // An unreadable file: its own chip, sorted last, its details say so.
    auto rows = CatsAndDogs();
    rows.push_back({std::string(kDir) + "broken.jpg", "broken.jpg", 0, -1, -1, -1, 12, false});
    const Pictures broken(rows, {"cat", "dog"});
    in.source = &broken;
    in.per_page = 60;
    in.selected = -1;
    for (const char* order : {"Smallest", "Largest"}) {
        SortBy(in, order);
        v = Build(in);
        Check(v.chips.size() == 2 && v.chips.back().key == "unreadable" && v.chips.back().count == 1, "an unreadable chip");
        Check(v.shown.back() == 6 && v.sizes.back() == "unreadable" && v.flags.back() == "Unreadable",
              std::string("unreadable sorts last, ") + order);
    }
    in.check = "unreadable";
    in.selected = 6;
    v = Build(in);
    Check(v.shown == Rows({6}) && Fact(v, "Original") == "cannot be read as an image", "unreadable details");
    in.check = "blurry";
    Check(Build(in).chips[0].on && Build(in).matching == 7, "a check nothing was found for falls back to All");

    // Quality measured: chips per reason that occurs, flags, Blurriest, details.
    rows.pop_back();
    const float blur[] = {812.5f, 300.0f, 950.0f, 650.0f, 1200.0f, 720.0f};
    const char* verdicts[] = {"", "blurry, low contrast, duplicate", "", "blurry", "", "dark"};
    for (size_t i = 0; i < rows.size(); ++i) {
        rows[i].measured = true;
        rows[i].blur = blur[i];
        rows[i].brightness = 120.0f;
        rows[i].contrast = 0.2f;
        rows[i].verdict = verdicts[i];
    }
    rows[1].duplicate_of = "dog.11289.jpg";
    const Pictures measured(rows, {"cat", "dog"});
    in.source = &measured;
    in.check.clear();
    in.selected = -1;
    in.sort.clear();
    in.descending = false;
    v = Build(in);
    std::vector<std::string> keys;
    for (const auto& chip : v.chips) keys.push_back(chip.key + "=" + chip.count_text);
    Check(keys == std::vector<std::string>({"=6", "fails=3", "blurry=2", "low contrast=1", "dark=1", "duplicate=1"}),
          "quality chips");
    Check(v.flags == std::vector<std::string>({"", "blurry +2", "", "blurry", "", "dark"}), "flags");
    in.check = "blurry";
    Check(Build(in).shown == Rows({1, 3}), "the blurry ones");
    in.check = "fails";
    SortBy(in, "Blurriest");
    Check(Build(in).shown == Rows({1, 3, 5}), "failing ones, blurriest first");
    in.selected = 1;
    v = Build(in);
    Check(v.detail.size() == 10 && Fact(v, "Blur") == "300" && Fact(v, "Contrast") == "0.20" &&
              Fact(v, "Verdict") == "blurry, low contrast, duplicate" && Fact(v, "Same as") == "dog.11289.jpg" &&
              v.detail[9].first == "Path",
          "quality details");
    in.check.clear();
    in.selected = 0;
    Check(Fact(Build(in), "Verdict") == "passes the checks", "a passing image");

    // The graph's split as a second list, and in the details.
    cyxwiz::samples::Category parts{"part", {"train", "validation", "test"}, {0, 0, 1, 2, 0, 1}};
    const Pictures split(rows, {"cat", "dog"}, parts);
    in.source = &split;
    in.sort.clear();
    in.picks = {{"class", "cat"}, {"part", "validation"}};
    in.selected = 2;
    v = Build(in);
    Check(v.choices.size() == 2 && v.shown == Rows({2}) && Fact(v, "Part") == "validation", "a class in one part of the split");

    // A Plot node's images (TOFIX137): a class, a seeded random order, pages.
    Input pick;
    pick.source = &named;
    pick.per_page = 2;
    pick.picks = {{"class", "cat"}};
    Check(Build(pick).shown == Rows({1, 2}), "a class in file order");
    pick.picks.clear();
    pick.sort = "random";
    pick.seed = 42;
    std::vector<uint32_t> paged;
    for (pick.page = 0; pick.page < 3; ++pick.page)
        for (const uint32_t row : Build(pick).shown) paged.push_back(row);
    Check(paged.size() == 6, "random pages follow one shuffle");
    pick.page = 0;
    pick.per_page = 6;
    Check(Build(pick).shown == paged, "the same order for the same seed, whatever the page size");
    std::sort(paged.begin(), paged.end());
    Check(paged == Rows({0, 1, 2, 3, 4, 5}), "random: every image once");

    // A label past the names given is known by its number.
    rows = CatsAndDogs();
    rows[0].label = 3;
    rows[1].label = -1;
    const Pictures unnamed(rows, {"cat", "dog"});
    in = {};
    in.source = &unnamed;
    in.selected = 1;
    v = Build(in);
    Check(v.tags[0] == "3" && v.tags[1].empty() && Fact(v, "Label") == "no label", "a class without a name, an image without one");

    const Pictures none;
    in.source = &none;
    v = Build(in);
    Check(v.shown.empty() && v.showing == "No image matches." && v.pages == 0, "no images");

    std::cout << "[PASS] image gallery presentation\n";
    return 0;
}
