// The rows of a finished test read again for Results > Test > Errors
// (core/tested_rows.h). Small models learn rows of numbers and pictures, by the Data
// pin and by pins with a name; a page of their test's rows gives the errors the
// test kept, the pictures as their files have them and the numbers in the
// table's own units. A row whose data changed, another model in use, a job that
// has the model and a page that is left are each said, and no wrong row shown.

#include "tested_rows_test_util.h"

#include <thread>

namespace {

using namespace tested_rows_test;
using cyxwiz::row_errors::Difference;

bool Near(double one, double other, double within = 1e-4) { return std::abs(one - other) <= within * (1.0 + std::abs(other)); }

// --- Numbers -----------------------------------------------------------------

const Difference& Of(const cyxwiz::RowsReadAgain::Row& row, size_t column) {
    return *std::find_if(row.furthest.begin(), row.furthest.end(), [column](const Difference& at) { return at.column == column; });
}

void TestNumbers() {
    for (const auto& [pins, pin, what] : {std::tuple{"Data: numbers(a, b, c, d, e, f); Labels: category(*label)", "Data", "a table's Data"},
                                          std::tuple{"values: numbers(a, b, c, d, e, f); said: picture(file)", "values", "a pin with a name"}}) {
        const auto t = Test(OfNumbers(pins, pin, 6), nullptr);
        const auto page = Page(*t);
        Check(t->error.empty() && t->metrics.row_errors.size() == 12 && Whole(page, 12) && page.width == 6, std::string(what) + ": the test's rows give their errors again" + Said(*t, page));
        if (!Whole(page, 12)) continue;
        const auto form = t->rows->Form();
        Check(form.known && !form.pictures && form.columns == std::vector<std::string>{"a", "b", "c", "d", "e", "f"} && form.units.usual_spread, "    with the columns' names");
        bool own = true, answers = true;
        for (size_t row = 0; own && row < 12; ++row) {
            const auto& read = page.rows[row];
            double squares = 0.0;
            for (size_t k = 0; k < 6; ++k) {
                own = own && read.furthest.size() == 6 && Near(Of(read, k).row, Cell(static_cast<int>(t->metrics.row_ids[row]), static_cast<int>(k)));
                squares += Of(read, k).off * Of(read, k).off;
            }
            answers = answers && Near(std::sqrt(squares / 6), t->metrics.row_errors[row]);
        }
        Check(own && answers, "    in the table's own units, off by what the test measured");
        // The test kept values of six: what the view shows of those is the same.
        const auto& m = t->metrics;
        const auto kept = cyxwiz::row_errors::FurthestOff(m.regression_truth.data(), m.regression_predictions.data(), 6, form.units, 6);
        bool same = m.regression_width == 6;
        for (size_t i = 0; same && i < 6; ++i) same = kept[i].column == page.rows[0].furthest[i].column && Near(kept[i].row, page.rows[0].furthest[i].row) && Near(kept[i].off, page.rows[0].furthest[i].off);
        Check(same, "    and the values the test kept say the same");
    }

    // 200 numbers a row: the test keeps none of them.
    Model wide = On("list: number_list(list) shorter=set; x: numbers(a)");
    wide.Learns(wide.After(wide.OnPin("list", T::Dense, "Narrow", Units(3)), T::Dense, "Out", Units(kLong)), wide.g.loader);
    const auto t = Test(wide, nullptr);
    const auto page = Page(*t, 2, 5);
    Check(t->error.empty() && t->metrics.regression_truth.empty() && t->metrics.row_errors.size() == 12 && Whole(page, 5) && page.width == kLong, "rows of 200 numbers, of which the test kept the errors alone" + Said(*t, page));
    if (!Whole(page, 5)) return;
    const auto& row = page.rows[0];
    bool sorted = row.furthest.size() == cyxwiz::TestingMetrics::kMaxKeptRowValues;
    for (size_t i = 0; sorted && i < row.furthest.size(); ++i)
        sorted = (i == 0 || std::abs(row.furthest[i].off) <= std::abs(row.furthest[i - 1].off)) && Near(row.furthest[i].row, Long(static_cast<int>(t->metrics.row_ids[2]), static_cast<int>(row.furthest[i].column)));
    Check(sorted && page.form.ColumnName(3, page.width) == "value 4" && page.form.units.Same(), "    give the 128 furthest off, by their place");
}

// --- Pictures ------------------------------------------------------------------

// The weights that hand a picture on: 1 on the diagonal of the kernel, `of_green` for the second channel.
void HandOn(cyxwiz::IExecutableModel& model, float of_green) {
    std::map<std::string, cyxwiz::Tensor> set;
    for (const auto& [name, tensor] : model.GetParameters()) {
        std::vector<float> values(tensor.NumElements(), 0.0f);
        const auto side = static_cast<size_t>(std::lround(std::sqrt(static_cast<double>(values.size()))));
        if (Has(name, "weight"))
            for (size_t i = 0; i < side; ++i) values[i * side + i] = i % 3 == 1 ? of_green : 1.0f;
        set[name] = cyxwiz::Tensor(tensor.Shape(), values.data());
    }
    model.SetParameters(set);
}

// Every picture of the page as its file has it.
bool AsInTheFile(const Tested& t, const cyxwiz::RowsReadAgain& page) {
    bool same = page.form.pictures && page.form.height == kHigh && page.form.width == kWide && page.form.channels == 3;
    for (size_t row = 0; same && row < page.rows.size(); ++row) {
        const auto& picture = page.rows[row].pictures;
        same = picture.height == kHigh && picture.width == kWide && picture.channels == 3;
        const int of = t.metrics.row_files.size() == t.metrics.row_errors.size() ? std::stoi(fs::path(t.metrics.row_files[row]).stem().string().substr(1)) - 10
                                                                                 : static_cast<int>(t.metrics.row_ids[row]) % kPictures;
        for (int y = 0; y < kHigh; ++y)
            for (int x = 0; x < kWide; ++x)
                for (int k = 0; k < 3; ++k) same = same && std::abs(picture.row[static_cast<size_t>((y * kWide + x) * 3 + k)] - Shade(of, y, x, k)) <= 1;
    }
    return same;
}

void TestPictures() {
    for (const bool by_pin : {false, true}) {
        const std::string what = by_pin ? "a pin of pictures" : "a set of pictures";
        const size_t rows = by_pin ? 12 : 6;
        const auto t = Test(OfPictures(by_pin, kMeasured, Maps), nullptr, 4);
        const auto page = Page(*t);
        Check(t->error.empty() && t->metrics.row_errors.size() == rows && Whole(page, rows), what + ": the test's rows give their errors again" + Said(*t, page));
        Check(Whole(page, rows) && AsInTheFile(*t, page), "    and are shown as their files have them, Normalize taken back");

        for (const auto& [layers, laid] : {std::pair{&OneLayer, "feature maps"}, std::pair{&OneRow, "a row of numbers"}}) {
            const auto same = Test(OfPictures(by_pin, kTyped, layers), [](auto& model) { HandOn(model, 1.0f); });
            const auto shown = Page(*same);
            bool alike = Whole(shown, rows) && AsInTheFile(*same, shown);
            for (const auto& row : shown.rows) alike = alike && row.pictures.model == row.pictures.row && std::all_of(row.pictures.apart.begin(), row.pictures.apart.end(), [](uint8_t v) { return v == 0; });
            Check(alike, what + " a model hands on as " + laid + " comes back the same, and differs nowhere" + Said(*same, shown));

            // Half of the green as the model saw it, (g - 0.5) / 0.25: in the file g / 2 + 0.25.
            const auto half = Test(OfPictures(by_pin, kTyped, layers), [](auto& model) { HandOn(model, 0.5f); });
            const auto greener = Page(*half);
            bool right = Whole(greener, rows);
            for (const auto& row : greener.rows)
                for (size_t pixel = 0; right && pixel < kHigh * kWide; ++pixel) {
                    const uint8_t *given = &row.pictures.row[pixel * 3], *back = &row.pictures.model[pixel * 3];
                    const double green = given[1] / 2.0 + 63.75;
                    right = back[0] == given[0] && std::abs(back[1] - green) <= 1.1 && back[2] == given[2] && std::abs(row.pictures.apart[pixel] - std::abs(green - given[1]) / 3) <= 1.1;
                }
            Check(right, "    and one that halves the green differs there, pixel by pixel" + Said(*half, greener));
        }
    }
}

// --- What changed since the test ---------------------------------------------

void TestChanges() {
    const auto t = Test(OfNumbers("Data: numbers(a, b, c, d, e, f); Labels: category(*label)", "Data", 6), nullptr);
    Check(t->rows->Waits().empty() && Whole(Page(*t, 0, 5), 5) && Whole(Page(*t, 5, 5), 5) && Whole(Page(*t, 10, 5), 2) && t->opened == 1, "one page after another reads the data once" + t->error);
    Check(cyxwiz::ActiveModelBusy(false, false).empty(), "    and lets the model go");
    bool on_worker = false;
    std::thread([&] { on_worker = Whole(Page(*t), 12); }).join();
    Check(on_worker, "    on another thread too");

    // The page is left.
    const auto left = Page(*t, 0, 5, [] { return true; });
    Check(left.error == "Cancelled." && left.rows.empty(), "a page that is left stops");

    // Another job has the model; Train takes it while the data opens.
    {
        const auto use = cyxwiz::ActiveModelUse::TryClaim("Explain", false, false, nullptr);
        const auto waits = Page(*t, 0, 5);
        Check(use && waits.ok() && waits.busy && waits.rows.empty() && Has(t->rows->Waits(), "Explain is running on the model: the rows are read when it has finished"), "another job on the model is waited for: " + t->rows->Waits());
    }
    t->training = true;
    Check(Page(*t, 0, 5).busy && Has(t->rows->Waits(), "Train is running"), "and so is Train: " + t->rows->Waits());
    t->training = false;
    Check(t->rows->Waits().empty() && Whole(Page(*t, 0, 5), 5), "    then the page is there");

    // Another model is in use.
    const auto model = t->model;
    t->serial = 8;
    const auto other = Page(*t, 0, 5);
    Check(Has(other.error, "not the one of this test") && other.rows.empty() && t->rows->Waits() == other.error, "another model in use: " + other.error);
    t->serial = 7;

    // The table changed: read at once from what is open, seen once it is opened again.
    Register(Rows(kRows, 40.0));
    Check(Whole(Page(*t, 0, 5), 5), "the data held open is the test's");
    t->rows->Close();
    const auto changed = Page(*t, 0, 5);
    Check(changed.ok() && changed.rows.size() == 5 && t->opened == 2 && std::all_of(changed.rows.begin(), changed.rows.end(), [](const auto& row) { return Has(row.problem, "its data changed") && row.furthest.empty(); }),
          "a table that changed since the test shows no row:" + Said(*t, changed));
    Register(Rows(20));
    t->rows->Close();
    const auto fewer = Page(*t);
    bool those = fewer.ok() && fewer.rows.size() == 12;
    for (size_t row = 0; those && row < 12; ++row) those = fewer.rows[row].problem.empty() == (t->metrics.row_ids[row] < 20);
    Check(those && !Whole(fewer, 12), "one that lost rows names those, and shows the ones it still has:" + Said(*t, fewer));
    cyxwiz::DataRegistry::Instance().UnregisterTabularDataset(kSet);
    t->rows->Close();
    const auto gone = Page(*t, 0, 5);
    Check(!gone.ok() && gone.rows.empty(), "nor one that is gone: " + gone.error);
    Register(Rows());
    t->rows->Close();
    Check(Whole(Page(*t), 12), "the same table again shows them all");

    // One picture of the page changed, one is gone.
    const auto pictures = Test(OfPictures(true, kMeasured, Maps), nullptr, 4);
    const auto before = Page(*pictures);
    if (!Whole(before, 12)) return Check(false, "pictures before they change" + Said(*pictures, before));
    // A graphics card holds them: another thread, which starts on another device, lets go of them and opens them again.
    cyxwiz::RowsReadAgain elsewhere;
    std::thread([&] { pictures->rows->Close(), elsewhere = Page(*pictures); }).join();
    Check(Whole(elsewhere, 12) && elsewhere.rows[3].pictures.row == before.rows[3].pictures.row, "pictures opened on another thread" + Said(*pictures, elsewhere));
    const int first = static_cast<int>(pictures->metrics.row_ids[1]) % kPictures, second = static_cast<int>(pictures->metrics.row_ids[6]) % kPictures;
    WritePicture(first, 60);
    fs::remove(root / PictureName(second));
    pictures->rows->Close();
    const auto after = Page(*pictures);
    size_t shown = 0, named = 0, changed_row = 0;
    for (size_t row = 0; row < after.rows.size(); ++row) {
        const auto& read = after.rows[row];
        const int of = static_cast<int>(pictures->metrics.row_ids[row]) % kPictures;
        if (read.problem.empty() && of != first && of != second) shown += read.pictures.row == before.rows[row].pictures.row;
        else if (!read.problem.empty() && read.pictures.row.empty()) ++named, changed_row += of == first && Has(read.problem, "its data changed");
    }
    const auto touched = static_cast<size_t>(std::count_if(pictures->metrics.row_ids.begin(), pictures->metrics.row_ids.end(), [&](int64_t id) { return id % kPictures == first || id % kPictures == second; }));
    Check(after.ok() && named == touched && shown == 12 - touched && changed_row > 0, "a picture that changed and one that is gone are named, the others shown:" + Said(*pictures, after));
    WritePicture(first), WritePicture(second);
}

// How long a page takes: 24 pictures of 256 x 192 through a small model.
void TestTime() {
    for (int picture = 0; picture < kPictures; ++picture) {
        const fs::path path = root / "large" / (std::string(picture % 2 ? "one" : "two") + "/p" + std::to_string(picture) + ".ppm");
        fs::create_directories(path.parent_path());
        std::string body = "P6\n256 192\n255\n";
        for (int i = 0; i < 256 * 192 * 3; ++i) body.push_back(static_cast<char>((i * (picture + 3)) % 251));
        std::ofstream(path, std::ios::binary) << body;
    }
    cyxwiz::DataRegistry::ImageDatasetEntry entry;
    entry.folder_path = (root / "large").string();
    entry.num_images = kPictures, entry.num_classes = 2, entry.class_names = {"one", "two"};
    cyxwiz::DataRegistry::Instance().RegisterImageDataset(kPictureSet, entry);
    Model m = OfPictures(false, kTyped, OneLayer);
    for (auto& node : m.g.nodes) {
        if (node.name == "Resize") node.parameters["width"] = "256", node.parameters["height"] = "192";
        if (node.name == "Pictures") node.parameters["folder_path"] = cyxwiz::PathText(root / "large");
        if (node.name == "Split") node.parameters["train_ratio"] = "0.2", node.parameters["val_ratio"] = "0", node.parameters["test_ratio"] = "0.8";
    }
    const auto t = Test(m, [](auto& model) { HandOn(model, 0.5f); });
    const auto timed = [&t](size_t from, bool& whole) {
        const auto start = std::chrono::steady_clock::now();
        whole = Whole(Page(*t, from, cyxwiz::row_errors::kPicturesAPage), cyxwiz::row_errors::kPicturesAPage);
        return std::to_string(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count()) + " ms";
    };
    bool one = false, two = false;
    const std::string first = timed(0, one), next = timed(cyxwiz::row_errors::kPicturesAPage, two);
    Check(one && two, "nine pictures of 256 x 192: " + first + " with the data opened, the next page " + next + t->error);
}

}  // namespace

int main() {
    if (!cyxwiz::test::BeginTrainingOracleTest("test_tested_rows")) return 1;
    try {
        const Sets sets("tested_rows");
        TestNumbers();
        TestPictures();
        TestChanges();
        TestTime();
    } catch (const std::exception& e) {
        Check(false, std::string("stopped by: ") + e.what());
    }
    std::printf(failures == 0 ? "All tests passed\n" : "%d tests failed\n", failures);
    return failures == 0 ? 0 : 1;
}
