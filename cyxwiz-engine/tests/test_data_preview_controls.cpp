#include "../src/gui/data_preview_table_renderer.h"
#include "../src/gui/generation_label.h"
#include "../src/gui/ui_buttons.h"
#include "../src/gui/preview/preview_renderer.h"
#include "../src/gui/preview/hex_preview.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>

#include <string>

#include <cstdlib>
#include <iostream>

namespace {
void Check(bool ok, const char* message) {
    if (!ok) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}
}

int main() {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    auto& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = ImVec2(900, 700);
    io.DeltaTime = 1.0f / 60.0f;
    unsigned char* pixels = nullptr;
    int width = 0, height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    ImGui::NewFrame();
    const std::string prompt = "Caf\xc3\xa9 d\xc3\xa9j\xc3\xa0 \xe6\x9d\xb1\xe4\xba\xac "
                               "\xf0\x9f\x99\x82 ma\xc3\xb1" "ana \xc3\xa9t\xc3\xa9";
    const std::string prefix = "1  ";
    Check(gui::FitGenerationLabel(prompt + "\nsecond line", 800.0f, prefix) == prefix + prompt,
          "generation labels keep the first line");
    bool truncated = false;
    for (int w = 60; w < 300; ++w) {
        const auto label = gui::FitGenerationLabel(prompt, static_cast<float>(w), prefix);
        Check(label.rfind(prefix, 0) == 0, "prompt number survives clipping");
        Check(ImGui::CalcTextSize(label.c_str()).x <= static_cast<float>(w), "generation label fits");
        if (label == prefix + prompt) continue;
        truncated = true;
        Check(label.size() >= prefix.size() + 3 && label.substr(label.size() - 3) == "...", "clipping marker");
        const size_t kept = label.size() - prefix.size() - 3;
        Check(kept < prompt.size() && label.substr(prefix.size(), kept) == prompt.substr(0, kept) &&
                  (static_cast<unsigned char>(prompt[kept]) & 0xC0) != 0x80,
              "generation labels end at UTF-8 character boundaries");
    }
    Check(truncated, "exercise narrow prompt widths");
    ImGui::EndFrame();

    gui::DataPreviewViewState state;
    const std::vector<cyxwiz::DataPreviewColumn> columns = {{"statement"}, {"status"}};
    const gui::DataPreviewRow row = {"Quoted, multiline\nsentiment text", "positive"};
    ImVec2 next_button;
    ImVec2 previous_button;
    auto frame = [&](int64_t total, float window_width = 640.0f) {
        ImGui::NewFrame();
        ImGui::SetNextWindowSize(ImVec2(window_width, 520), ImGuiCond_Always);
        ImGui::Begin("Preview controls test");
        // The pager row as RenderDataPreviewControls lays it out: "Rows per
        // page", its 60 px combo, 16 px, First, Previous, "Page N of M", Next.
        namespace ui = cyxwiz::ui;
        const auto origin = ImGui::GetCursorScreenPos();
        const float spacing = ImGui::GetStyle().ItemSpacing.x;
        const float first_x = origin.x + ImGui::CalcTextSize("Rows per page").x + spacing + 60.0f + 16.0f;
        const float previous_x = first_x + ui::ButtonWidth("First", ui::ButtonSize::Small) + spacing;
        const float previous_width = ui::ButtonWidth("Previous", ui::ButtonSize::Small);
        const int64_t per_page = state.rows_per_page > 0 ? state.rows_per_page : 1;
        const int64_t pages = total > 0 ? (total - 1) / per_page + 1 : 1;
        const std::string page = "Page " + std::to_string(state.offset / per_page + 1) + " of " + std::to_string(pages);
        const float next_x = previous_x + previous_width + spacing + ImGui::CalcTextSize(page.c_str()).x + spacing;
        const float nav_y = origin.y + ui::ButtonHeight(ui::ButtonSize::Small) / 2;
        previous_button = ImVec2(previous_x + previous_width / 2, nav_y);
        next_button = ImVec2(next_x + ui::ButtonWidth("Next", ui::ButtonSize::Small) / 2, nav_y);
        const auto count = gui::RenderDataPreviewControls(state, total);
        const auto start = state.offset;
        int calls = 0;
        const auto result = gui::RenderDataPreviewTable("preview", columns, start, count,
            [&](int64_t index) -> const gui::DataPreviewRow* {
                Check(index >= start && index < start + count, "lookup must stay in current page");
                ++calls;
                return &row;
            }, ImVec2(0, 200), true, "statement", &state);
        Check(calls <= count, "render must not scan rows outside its bounded page");
        gui::RenderDataPreviewCellDetails(state);
        ImGui::End();
        ImGui::Render();
        return std::make_pair(count, result);
    };
    frame(24); // settle first-frame table geometry
    Check(frame(24).first == 10 && state.offset == 0, "default preview page has ten rows");
    const auto click = [&](ImVec2 position) {
        io.AddMousePosEvent(position.x, position.y);
        frame(24);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        frame(24);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        frame(24);
    };
    click(next_button);
    Check(state.offset == 10, "Next click must navigate to the second preview page");
    click(previous_button);
    Check(state.offset == 0, "Previous click must navigate back to the first page");
    click(previous_button);
    Check(state.offset == 0, "Previous must stay disabled at the first page");
    state.offset = 20;
    Check(frame(24).first == 4 && state.offset == 20, "last partial sample page must be bounded");
    state.offset = 500;
    Check(frame(24).first == 4 && state.offset == 20, "refresh to smaller data must clamp old offset");
    Check(frame(0).first == 0 && state.offset == 0, "empty preview has no rows and no stale offset");
    state.rows_per_page = 25;
    Check(frame(24, 340).first == 24, "larger page must remain bounded to available sample");
    state.rows_per_page = 0;
    frame(24);
    Check(state.rows_per_page == 1, "invalid page size must not divide by zero");

    state.selected_cell = row[0];
    state.selected_column = "statement";
    state.selected_row = 3;
    state.inspect_cell = true;
    frame(24);
    frame(24);
    io.AddKeyEvent(ImGuiKey_Escape, true);
    frame(24);
    Check(!state.inspect_cell && state.selected_cell.empty(), "Escape must close and clear the cell reader");
    io.AddKeyEvent(ImGuiKey_Escape, false);
    frame(24);
    Check(!state.inspect_cell, "closed cell reader must not reopen next frame");
    {
        namespace fs = std::filesystem;
        const auto root = fs::temp_directory_path() /
            ("preview_frames_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        Check(fs::create_directory(root), "unique preview folder");
        gui::PreviewRenderer preview;
        int frame_id = 0;
        auto render = [&](const fs::path& path) {
            const auto log = root / ("frame-" + std::to_string(++frame_id) + ".log");
            ImGui::NewFrame();
            ImGui::SetNextWindowSize(ImVec2(600, 480), ImGuiCond_Always);
            ImGui::Begin("File preview test");
            ImGui::LogToFile(10, log.string().c_str());
            preview.RenderFilePreview(path.string());
            ImGui::LogFinish();
            ImGui::End();
            ImGui::Render();
            std::ifstream in(log);
            return std::string(std::istreambuf_iterator<char>(in), {});
        };
        const auto text = root / "sample.txt";
        std::ofstream(text, std::ios::binary) << "first line\r\n\r\nlast line\n";
        auto initial = render(text);
        Check(initial.find("3 lines") != std::string::npos && initial.find("last line") != std::string::npos,
              "plain text keeps blank lines and ignores the trailing newline");
        std::ofstream(text) << "edited";
        Check(render(text).find("first line") != std::string::npos, "stable frame reuses its snapshot");
        preview.Invalidate();
        Check(render(text).find("edited") != std::string::npos, "refresh rereads the same path");
        const auto missing = root / "absent.txt";
        Check(render(missing).find("Cannot preview file") != std::string::npos, "missing preview handled");
        const auto json = root / "bad.json";
        std::ofstream(json) << "[1e1000]";
        Check(render(json).find("JSON Parse Error") != std::string::npos, "bad JSON number is reported");
        gui::HexPreviewRenderer a, b;
        a.LoadFile(text.string());
        b.LoadFile(json.string());
        a.LoadFile(json.string());
        Check(a.GetDataSize() == b.GetDataSize() && a.GetDataSize() == 8, "independent hex previews");
        fs::remove_all(root);
    }
    ImGui::DestroyContext();
    std::cout << "Data preview controls passed\n";
}
