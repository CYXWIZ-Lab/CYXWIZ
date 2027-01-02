// Results > Test > Errors of a model whose answer is a row, drawn without a
// window: the screen names the rows, the limit and the count, the arrows and the
// pager move the chosen row, a page of pictures comes from a background job and
// waits while Train has the model, another model in use is said, the rows above
// the limit become a table, a kept test shows what it has, and Show in the table
// opens Predictions at the row.

#include "tested_rows_test_util.h"

#include "../src/core/async_task_manager.h"
#include "../src/core/test_predictions_metrics.h"
#include "../src/core/test_results_presentation.h"
#include "../src/gui/data_studio/row_errors_view.h"
#include "../src/gui/data_studio/test_view.h"
#include "../src/gui/model_images.h"

#include <glad/glad.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>

#include <set>
#include <thread>

namespace {

using namespace tested_rows_test;

// The textures a view holds, made without a window or a driver.
std::set<GLuint> textures;
void APIENTRY Generate(GLsizei n, GLuint* ids) {
    static GLuint next = 1;
    for (GLsizei i = 0; i < n; ++i) textures.insert(ids[i] = next++);
}
void APIENTRY Destroy(GLsizei n, const GLuint* ids) {
    for (GLsizei i = 0; i < n; ++i)
        if (textures.erase(ids[i]) != 1) Check(false, "a texture is let go once");
}
void CountTextures() {
    glGenTextures = &Generate;
    glDeleteTextures = &Destroy;
    glBindTexture = [](GLenum, GLuint) {};
    glTexParameteri = [](GLenum, GLenum, GLint) {};
    glTexImage2D = [](GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void*) {};
}

// A window over a view, a frame at a time; what a frame wrote is in `text`.
class Screen {
public:
    explicit Screen(std::function<void()> draw, float width = 1300.0f) : draw_(std::move(draw)), width_(width) { Frame(), Frame(); }

    void Frame() {
        cyxwiz::AsyncTaskManager::Instance().ProcessCompletedCallbacks();
        ImGui::NewFrame();
        ImGui::SetNextWindowSize(ImVec2(width_, 900.0f));
        ImGui::LogToBuffer();
        ImGui::Begin("Results");
        draw_();
        ImGui::End();
        text = ImGui::GetCurrentContext()->LogBuffer.c_str();
        ImGui::LogFinish();
        ImGui::Render();
    }
    bool Until(const std::string& words) {
        for (int i = 0; i < 1000; ++i) {
            Frame();
            if (Has(text, words)) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        return false;
    }
    void Key(ImGuiKey key) {
        ImGui::GetIO().AddKeyEvent(key, true);
        Frame();
        ImGui::GetIO().AddKeyEvent(key, false);
        Frame();
    }
    // A button, in whichever card or child holds it.
    void Press(const char* label) {
        std::vector<ImGuiID> buttons;
        for (const ImGuiWindow* window : ImGui::GetCurrentContext()->Windows)
            if (window->WasActive) buttons.push_back(ImHashStr(label, 0, window->ID));
        for (const ImGuiID button : buttons) {
            ImGui::ActivateItemByID(button);
            Frame();
        }
        Frame();
    }
    void Tab(const std::string& name) {
        ImGuiContext& g = *ImGui::GetCurrentContext();
        for (int b = 0; b < g.TabBars.GetMapSize(); ++b) {
            ImGuiTabBar* bar = g.TabBars.TryGetMapData(b);
            for (int i = 0; bar && i < bar->Tabs.Size; ++i)
                if (ImGui::TabBarGetTabName(bar, &bar->Tabs[i]) == name) ImGui::TabBarQueueFocus(bar, &bar->Tabs[i]);
        }
        Frame(), Frame();
    }
    std::string text;

private:
    std::function<void()> draw_;
    float width_;
};

// With what the screen said, for a check that failed.
void Shows(bool ok, const std::string& what, const Screen& s) {
    std::string said;
    for (const char c : ok ? std::string() : s.text.substr(0, 2000)) said += c == '\n' ? '|' : c < ' ' ? ' ' : c;
    Check(ok, what + (ok ? "" : ": " + said));
}

// The view over a test, as Results > Test gives it one.
struct Drawn {
    const cyxwiz::TestingMetrics& metrics;
    std::vector<int> order;
    std::shared_ptr<cyxwiz::TestedRows> rows;
    cyxwiz::RowErrorsView view;
    int shown_in_table = -1;
    uint64_t version = 1;

    Drawn(const cyxwiz::TestingMetrics& m, std::shared_ptr<cyxwiz::TestedRows> reader)
        : metrics(m), order(cyxwiz::test_report::BuildView(m, nullptr).largest_errors), rows(std::move(reader)) {
        view.show_in_table = [this](int row) { shown_in_table = row; };
    }
    void operator()() { view.Render({metrics, order, version, rows, "This test holds no rows."}); }
    std::string Row(size_t place) const { return "Row " + std::to_string(metrics.row_ids[static_cast<size_t>(order[place])] + 1); }
};

void TestNumbers() {
    const auto t = Test(OfNumbers("values: numbers(a, b, c, d, e, f); said: picture(file)", "values", 6), nullptr);
    if (!t->error.empty()) return Check(false, "a test of numbers " + t->error);
    Drawn drawn(t->metrics, t->rows);
    Screen s([&] { drawn(); });
    Shows(Has(s.text, "How many rows have which error") && Has(s.text, "1 of 12 rows") && Has(s.text, "Save the row as a table") && Has(s.text, "1 to 12 of 12"), "the spread, the limit's count, the button and the page", s);
    Shows(Has(s.text, drawn.Row(0)) && Has(s.text, "No other row of this test is further off") && Has(s.text, "usual spread is 1") && Has(s.text, "the model "), "the row furthest off is chosen, with its columns", s);
    Check(t->opened == 0, "    from the values the test kept");
    s.Key(ImGuiKey_DownArrow);
    Shows(Has(s.text, drawn.Row(1)) && Has(s.text, "1 of the 12 rows is further off"), "an arrow goes to the next row", s);
    s.Key(ImGuiKey_PageDown), s.Key(ImGuiKey_PageDown);
    Shows(Has(s.text, drawn.Row(11)), "Page Down stops at the last one", s);
    s.Press("Show in the table");
    Check(drawn.shown_in_table == drawn.order[11], "Show in the table hands the row on");
    s.Press("###save_rows");
    const auto saved = cyxwiz::DataRegistry::Instance().GetArrowDataset("test_largest_errors");
    Shows(saved && saved->GetArrowTable()->num_rows() == 1 && Has(s.text, "session table 'test_largest_errors'"), "the row above the limit is a table", s);
    drawn.view.Leave();
    s.Frame(), s.Frame();
    Check(Has(s.text, drawn.Row(11)), "back on the screen it is as it was left");

    // The same kept as a node and opened again: no row to read.
    cyxwiz::TestingMetrics kept;
    std::string error;
    const auto table = cyxwiz::PredictionsTableFromMetrics(t->metrics);
    Check(table && cyxwiz::MetricsFromPredictionsTable(*table, kept, error) && kept.row_errors.size() == 12, "a kept test " + error);
    Drawn again(kept, nullptr);
    Screen of_kept([&] { again(); }, 620.0f);
    Shows(Has(of_kept.text, "value 1") && Has(of_kept.text, "as the loss saw them") && !Has(of_kept.text, "This test holds no rows"), "shows the values it has, in a narrow window too", of_kept);
    kept.regression_truth.clear(), kept.regression_predictions.clear(), kept.regression_width = 0;
    again.version = 2;
    of_kept.Frame(), of_kept.Frame();
    Shows(Has(of_kept.text, "This test holds no rows") && Has(of_kept.text, again.Row(0)) && Has(of_kept.text, "Show in the table"), "and without them its errors, and says why no more", of_kept);

    // No row with an error, and one row alone.
    cyxwiz::TestingMetrics odd;
    odd.regression_mode = true;
    odd.row_errors = {std::numeric_limits<float>::quiet_NaN()};
    Drawn one(odd, nullptr);
    Screen of_one([&] { one(); });
    Shows(Has(of_one.text, "Test row 1") && Has(of_one.text, "0 of 1 row") && Has(of_one.text, "1 row has no error") && Has(of_one.text, "error not a number"), "one row without an error", of_one);
}

void TestPictures() {
    const auto t = Test(OfPictures(true, kMeasured, Maps), nullptr, 4);
    if (!t->error.empty()) return Check(false, "a test of pictures " + t->error);
    Drawn drawn(t->metrics, t->rows);
    t->training = true;
    Screen s([&] { drawn(); });
    Shows(Has(s.text, "Train is running on the model: the rows are read when it has finished") && t->opened == 0 && Has(s.text, "1 to 9 of 12"), "while Train has the model no picture is read, and the screen says so", s);
    t->training = false;
    Shows(s.Until("Where they differ") && Has(s.text, "What the model gave back") && Has(s.text, "Difference, 0 to 1") && !Has(s.text, "Train is running"), "then the page comes by itself", s);
    Shows(Has(s.text, drawn.Row(0)) && Has(s.text, "Save the pictures..."), "with the largest error first", s);
    Check(textures.size() == 9 * 3 + 3, "three pictures a card and three of the row chosen");
    s.Key(ImGuiKey_RightArrow);
    Shows(Has(s.text, drawn.Row(1)) && Has(s.text, "Where they differ") && t->opened == 1, "the next picture of the page is there at once", s);
    s.Key(ImGuiKey_DownArrow), s.Key(ImGuiKey_DownArrow), s.Key(ImGuiKey_DownArrow);
    Shows(Has(s.text, "10 to 12 of 12") && s.Until("Where they differ") && Has(s.text, drawn.Row(10)) && t->opened == 1, "three rows down is the next page, from the data held open", s);

    // A picture of the page shown changes on the disk.
    Check(textures.size() == 3 * 3 + 3, "    a page's textures go with it");
    drawn.view.Leave();
    Check(textures.empty(), "    and all of them with the screen");
    const int changed = static_cast<int>(t->metrics.row_ids[static_cast<size_t>(drawn.order[10])]) % kPictures;
    WritePicture(changed, 60);
    Shows(s.Until("its data changed since. Run the test again") && !Has(s.text, "Where they differ"), "a picture that changed is named, not shown", s);
    WritePicture(changed);

    // Another model in use: what is there stays, nothing more is read.
    t->serial = 8;
    s.Key(ImGuiKey_PageUp);
    Shows(Has(s.text, "1 to 9 of 12") && Has(s.text, "not the one of this test") && !Has(s.text, "Where they differ"), "another model in use", s);

    // The next test shown takes the place of this one's pictures.
    t->serial = 7;
    Shows(s.Until("Where they differ") && !textures.empty(), "the tested model is in use again: the page comes", s);
    drawn.version = 2;
    drawn.rows = nullptr;
    s.Frame(), s.Frame();
    Shows(textures.empty() && Has(s.text, "This test holds no rows"), "a test without its rows shows no picture of the one before", s);

    // A set of pictures knows its files.
    const auto set = Test(OfPictures(false, kMeasured, Maps), nullptr, 4);
    if (!set->error.empty()) return Check(false, "a test of a set of pictures " + set->error);
    Drawn of_set(set->metrics, set->rows);
    Screen with_files([&] { of_set(); });
    Shows(Has(with_files.text, fs::path(set->metrics.row_files.at(static_cast<size_t>(of_set.order[0]))).filename().string()), "the chosen row's file is named", with_files);
}

// Save the pictures: the three in a row, in their shape, as a PNG file.
void TestSaved() {
    namespace images = cyxwiz::model_images;
    const auto one = images::Picture(2, 3, 2, [](size_t pixel) { return ImVec4(static_cast<float>(pixel) / 5.0f, 0.0f, 0.0f, 1.0f); });
    const auto other = images::Picture(1, 1, 1, [](size_t) { return ImVec4(0.0f, 0.0f, 1.0f, 1.0f); });
    const auto row = images::SideBySide(std::vector{one, other}, 2, ImVec4(0.0f, 1.0f, 0.0f, 1.0f));
    const auto at = [&row](int x, int y) { return std::vector<int>(&row.pixels[static_cast<size_t>((y * row.width + x) * 4)], &row.pixels[static_cast<size_t>((y * row.width + x) * 4)] + 3); };
    Check(row.width == 9 && row.height == 4 && at(5, 0) == std::vector<int>{102, 0, 0} && at(5, 3) == std::vector<int>{255, 0, 0} && at(6, 3) == std::vector<int>{0, 255, 0} && at(8, 0) == std::vector<int>{0, 0, 255} && at(8, 1) == std::vector<int>{0, 255, 0},
          "pictures side by side, with a gap between them");
    const fs::path file = root / fs::path(u8"saved \u00e9.png");
    const bool saved = images::SavePng(row, file);
    std::ifstream in(file, std::ios::binary);
    std::string head(8, '\0');
    in.read(head.data(), 8);
    Check(saved && head == "\x89PNG\r\n\x1a\n" && !images::SavePng(row, root / "no folder" / "a.png"), "are a PNG file, and a folder that is not there is said");
}

// The whole tab bar: Errors stands between Plots and Predictions.
void TestTabs() {
    const auto t = Test(OfNumbers("Data: numbers(a, b, c, d, e, f); Labels: category(*label)", "Data", 6), nullptr);
    if (!t->error.empty()) return Check(false, "a test of numbers " + t->error);
    cyxwiz::TestView view;
    view.SetResults(t->metrics, nullptr, t->rows);
    Screen s([&] { view.Render(); });
    std::vector<std::string> tabs;
    ImGuiContext& g = *ImGui::GetCurrentContext();
    for (int b = 0; b < g.TabBars.GetMapSize(); ++b)
        if (ImGuiTabBar* bar = g.TabBars.TryGetMapData(b))
            for (ImGuiTabItem& tab : bar->Tabs) tabs.push_back(ImGui::TabBarGetTabName(bar, &tab));
    const auto at = [&tabs](const char* name) { return std::find(tabs.begin(), tabs.end(), name) - tabs.begin(); };
    Check(at("Errors###row_errors") == at("Plots###plots") + 1 && at("Predictions###predictions") == at("Errors###row_errors") + 1, "Errors stands between Plots and Predictions");
    s.Tab("Errors###row_errors");
    // The rows are put in order off the screen's thread.
    for (int i = 0; i < 1000 && view.IsRunning(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        s.Frame();
    }
    s.Frame();
    Shows(Has(s.text, "Furthest off") && Has(s.text, "Export CSV...") && Has(s.text, "By column value"), "    the other tabs and the buttons stay", s);
    s.Press("Show in the table");
    s.Frame(), s.Frame();
    Shows(Has(s.text, "Predicted") && !Has(s.text, "Furthest off"), "Show in the table opens Predictions", s);
    s.Tab("Overview###overview");
    Shows(!Has(s.text, "Furthest off") && !Has(s.text, "Dataset row"), "    and another tab can be opened after it", s);
    view.Leave();
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // all of it, should a frame stop the program
    if (!cyxwiz::test::BeginTrainingOracleTest("test_row_errors_view")) return 1;
    CountTextures();
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = {1600.0f, 1000.0f};
    io.Fonts->AddFontDefault();
    io.Fonts->Build();
    try {
        const Sets sets("row_errors_view");
        TestNumbers();
        TestPictures();
        TestSaved();
        TestTabs();
    } catch (const std::exception& e) {
        Check(false, std::string("stopped by: ") + e.what());
    }
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    std::printf(failures == 0 ? "All tests passed\n" : "%d tests failed\n", failures);
    return failures == 0 ? 0 : 1;
}
