#include "generation_preview_view.h"
#include "generation_label.h"

#include "ui_buttons.h"
#include "ui_tokens.h"
#include "ui_widgets.h"
#include "editor_fonts.h"

#include <imgui.h>

#include <algorithm>
#include <cstdio>

namespace cyxwiz {
namespace {

std::string OneDecimal(double value) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.1f", value);
    return buffer;
}

std::string FourDecimals(double value) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.4f", value);
    return buffer;
}

std::string ShortPoint(const GenerationPreviewReport& report) {
    std::string label;
    if (report.point == "baseline") label = "Before";
    else if (report.point == "step") label = "Step " + std::to_string(report.step);
    else if (report.point == "chat") label = "Chat";
    else if (report.point == "try") label = "Try";
    else label = std::to_string(report.epoch);
    if (report.pass_number > 1) label += " #" + std::to_string(report.pass_number);
    return label;
}

std::string FirstLine(const std::string& text) { return text.substr(0, text.find('\n')); }

std::string Shown(const std::string& text) {
    std::string shown;
    for (char c : text) shown += c == '\n' ? std::string("\\n") : std::string(1, c);
    return shown;
}

ImVec4 StopColour(const GenerationPreviewSample& sample) {
    const auto& t = ui::CurrentTokens();
    if (sample.stop_reason == "eos" || sample.stop_reason == "stop_text") return t.success;
    if (sample.stop_reason == "max_tokens") return t.text_dim;
    return t.warning;
}

ImVec4 ToneColour(GenerationPreviewVerdictLine::Tone tone) {
    const auto& t = ui::CurrentTokens();
    switch (tone) {
        case GenerationPreviewVerdictLine::Tone::Good: return t.success;
        case GenerationPreviewVerdictLine::Tone::Caution: return t.warning;
        case GenerationPreviewVerdictLine::Tone::Bad: return t.error;
        default: return t.text_dim;
    }
}

// A trailing newline in the prompt is shown as "\n" (the fixed-width font
// has no return mark).
std::string PromptShown(const std::string& prompt) {
    if (!prompt.empty() && prompt.back() == '\n') return prompt.substr(0, prompt.size() - 1) + "\\n";
    return prompt;
}

// A tile: label, figure with its unit, and what the figure means for this run.
void Tile(const GenerationPreviewTile& tile) {
    const auto& t = ui::CurrentTokens();
    ui::BeginCard(tile.label.c_str());
    ImGui::TextColored(t.text_dim, "%s", tile.label.c_str());
    ImGui::TextColored(t.text_bright, "%s", tile.value.c_str());
    if (!tile.unit.empty()) {
        ImGui::SameLine(0.0f, 6.0f);
        ImGui::TextColored(t.text_dim, "%s", tile.unit.c_str());
    }
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_dim, "%s", tile.note.c_str());
    ImGui::PopTextWrapPos();
    ui::EndCard();
}

// The details and Markdown action describe one pass. Resolve the active
// view's choice after input instead of reusing Latest's hidden selection.
size_t DetailIndex(int view, int shown, int right, size_t prompt,
                   const std::vector<GenerationPromptHistory>& histories, size_t count) {
    if (view == 2 && prompt < histories.size()) return histories[prompt].positions.back().first;
    const int choice = view == 0 ? shown : view == 1 ? right : -1;
    return choice < 0 ? count - 1 : static_cast<size_t>(choice);
}

ImFont* MonoFont() { return gui::GetCodeFont(); }

}  // namespace

void GenerationPreviewView::SetFolder(const std::filesystem::path& folder) {
    if (folder == folder_) return;
    folder_ = folder;
    reports_.clear();
    skipped_.clear();
    stamp_.clear();
    shown_ = left_ = right_ = -1;
    prompt_ = 0;
    histories_.clear();
    comparison_.clear();
    compared_left_ = compared_right_ = -1;
    open_timelines_.clear();
    copied_until_ = 0.0;
    export_note_.clear();
    Refresh(true);
}

void GenerationPreviewView::Refresh(bool force) {
    const double now = ImGui::GetCurrentContext() ? ImGui::GetTime() : 0.0;
    if (!force && now - polled_ < 2.0) return;
    polled_ = now;
    if (folder_.empty()) return;
    auto stamp = GenerationPreviewFolderStamp(folder_);
    if (!force && stamp == stamp_) return;
    copied_until_ = 0.0;
    export_note_.clear();
    skipped_.clear();
    // A previously skipped pass can reappear ahead of the chosen report.
    // Carry only the explicit file choices across the reload.
    const auto selected = [&](int index) {
        return index >= 0 && static_cast<size_t>(index) < reports_.size()
                   ? reports_[static_cast<size_t>(index)].file : std::filesystem::path{};
    };
    const auto shown = selected(shown_), left = selected(left_), right = selected(right_);
    ReloadGenerationPreviewReports(stamp_, stamp, reports_, &skipped_);
    compared_left_ = compared_right_ = -1;
    auto histories = GenerationPromptHistories(reports_);
    size_t selected_prompt = 0;
    if (prompt_ < histories_.size()) {
        const auto& prior = histories_[prompt_];
        for (size_t i = 0; i < histories.size(); ++i)
            if (histories[i].prompt_index == prior.prompt_index && histories[i].prompt == prior.prompt)
                selected_prompt = i;
    }
    histories_ = std::move(histories);
    prompt_ = selected_prompt;
    stamp_ = std::move(stamp);
    const auto restore = [&](const std::filesystem::path& path) {
        if (path.empty()) return -1;
        const auto it = std::find_if(reports_.begin(), reports_.end(), [&](const auto& r) { return r.file == path; });
        return it == reports_.end() ? -1 : static_cast<int>(it - reports_.begin());
    };
    shown_ = restore(shown);
    left_ = restore(left);
    right_ = restore(right);
}

void GenerationPreviewView::Render() {
    const auto& t = ui::CurrentTokens();
    Refresh(false);
    if (folder_.empty()) return;
    if (reports_.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "No generation previews yet. They appear here as the run writes them.");
        for (const auto& note : skipped_) ImGui::TextColored(t.text_faint, "Not shown: %s", note.c_str());
        ImGui::PopTextWrapPos();
        return;
    }
    shown_ = std::clamp(shown_, -1, static_cast<int>(reports_.size()) - 1);

    const bool wide = ImGui::GetContentRegionAvail().x >= 1000.0f;
    if (wide) {
        if (!ImGui::BeginTable("##gen_view", 2, ImGuiTableFlags_SizingStretchProp)) return;
        ImGui::TableSetupColumn("main", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableSetupColumn("rail", ImGuiTableColumnFlags_WidthFixed, 300.0f);
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
    }
    RenderToolbar();
    if (view_ == 0) {
        const size_t index = shown_ < 0 ? reports_.size() - 1 : static_cast<size_t>(shown_);
        RenderSummary(index);
        RenderLatest(reports_[index]);
    } else if (view_ == 1) {
        RenderCompare();
    } else {
        RenderHistory();
    }
    const auto& report = reports_[DetailIndex(view_, shown_, right_, prompt_, histories_, reports_.size())];
    if (wide) {
        ImGui::TableSetColumnIndex(1);
        RenderRail(report);
        ImGui::EndTable();
    } else {
        ImGui::Spacing();
        RenderRail(report);
    }
}

void GenerationPreviewView::RenderToolbar() {
    const auto& t = ui::CurrentTokens();
    const char* views[] = {"Latest", "Compare two points", "One prompt over time"};
    ui::SegmentedControl("##gen_views", views, 3, &view_);
    const bool copied = ImGui::GetTime() < copied_until_;
    const char* copy_label = copied ? "Copied" : "Copy as Markdown";
    // SameLineRight leaves the cursor on the next row if the toolbar is full.
    ui::SameLineRight(ui::ButtonWidth(copy_label, ui::ButtonSize::Small));
    if (ui::SecondaryButton(copy_label)) {
        const size_t index = DetailIndex(view_, shown_, right_, prompt_, histories_, reports_.size());
        ImGui::SetClipboardText(GenerationPreviewMarkdown(reports_, index).c_str());
        copied_until_ = ImGui::GetTime() + 2.5;
    }
    ui::Tooltip(view_ == 1 ? "Copy the pass on the right, including all its prompts."
                          : view_ == 2 ? "Copy the last pass with this prompt, including all its prompts."
                                       : "Copy the shown pass with its settings, prompts, samples and verdicts.");
    if (view_ != 0) return;
    // Latest: which pass to show.
    ImGui::SameLine(0.0f, 16.0f);
    float chips = 0.0f;
    for (const auto& r : reports_) chips += ui::FilterChipWidth(ShortPoint(r).c_str(), "") + 6.0f;
    if (ImGui::GetContentRegionAvail().x < chips + 60.0f) ImGui::NewLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "Show");
    const int newest = static_cast<int>(reports_.size()) - 1;
    for (int i = 0; i < static_cast<int>(reports_.size()); ++i) {
        const std::string label = ShortPoint(reports_[static_cast<size_t>(i)]);
        ImGui::SameLine(0.0f, 6.0f);
        if (ImGui::GetContentRegionAvail().x < ui::FilterChipWidth(label.c_str(), "")) ImGui::NewLine();
        ImGui::PushID(i);
        const bool chosen = (shown_ < 0 ? newest : shown_) == i;
        if (ui::FilterChip("##point", label.c_str(), "", chosen)) shown_ = i == newest ? -1 : i;
        ui::Tooltip(GenerationPreviewPointLabel(reports_[static_cast<size_t>(i)]).c_str());
        ImGui::PopID();
    }
}

void GenerationPreviewView::RenderSummary(size_t index) {
    const auto& t = ui::CurrentTokens();
    const auto& report = reports_[index];
    ImGui::Spacing();
    ui::BeginCard("##gen_how_sentence");
    ImGui::TextColored(t.text_bright, "How these were made");
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(GenerationPreviewHowSentence(report).c_str());
    ImGui::TextColored(t.text_dim, "%s", GenerationPreviewReproduceNote(report).c_str());
    ImGui::PopTextWrapPos();
    ui::EndCard();
    const auto tiles = GenerationPreviewTiles(reports_, index);
    const int columns = ImGui::GetContentRegionAvail().x >= 760.0f ? 4 : 2;
    if (ImGui::BeginTable("##gen_summary", columns, ImGuiTableFlags_SizingStretchSame)) {
        for (size_t i = 0; i < tiles.size(); ++i) {
            if (i % static_cast<size_t>(columns) == 0) ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(static_cast<int>(i % static_cast<size_t>(columns)));
            Tile(tiles[i]);
        }
        ImGui::EndTable();
    }
}

void GenerationPreviewView::RenderOutput(const GenerationPreviewSample& sample, const GenerationPreviewReport& report,
                                         float height) {
    const auto& t = ui::CurrentTokens();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, t.bg_window);
    ImGui::BeginChild("##output", ImVec2(0.0f, height), ImGuiChildFlags_AlwaysUseWindowPadding);
    if (ImFont* mono = MonoFont()) ImGui::PushFont(mono);
    ImGui::PushTextWrapPos(0.0f);
    if (!sample.text.empty()) ImGui::TextUnformatted(sample.text.c_str());
    ImGui::TextColored(StopColour(sample), "%s", GenerationPreviewEndMark(sample, report.max_new_tokens).c_str());
    ImGui::PopTextWrapPos();
    if (MonoFont()) ImGui::PopFont();
    ImGui::EndChild();
    ImGui::PopStyleColor();
}

void GenerationPreviewView::RenderPromptBox(const std::string& prompt, float height) {
    const auto& t = ui::CurrentTokens();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, t.bg_window);
    ImGui::BeginChild("##prompt", ImVec2(0.0f, height), ImGuiChildFlags_AlwaysUseWindowPadding);
    if (ImFont* mono = MonoFont()) ImGui::PushFont(mono);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_dim, "%s", PromptShown(prompt).c_str());
    ImGui::PopTextWrapPos();
    if (MonoFont()) ImGui::PopFont();
    ImGui::EndChild();
    ImGui::PopStyleColor();
}

void GenerationPreviewView::RenderVerdict(const GenerationPreviewSample& sample, const GenerationPreviewReport& report) {
    ImGui::PushTextWrapPos(0.0f);
    for (const auto& line : GenerationPreviewVerdict(sample, report))
        ImGui::TextColored(ToneColour(line.tone), "%s", line.text.c_str());
    ImGui::PopTextWrapPos();
}

// One card per prompt: the prompt verbatim, each sample verbatim with its
// verdict, and the same prompt at earlier points on request.
void GenerationPreviewView::RenderLatest(const GenerationPreviewReport& report) {
    const auto& t = ui::CurrentTokens();
    std::vector<int> prompts;
    for (const auto& s : report.samples)
        if (std::find(prompts.begin(), prompts.end(), s.prompt_index) == prompts.end()) prompts.push_back(s.prompt_index);
    const int columns = ImGui::GetContentRegionAvail().x >= 820.0f ? 2 : 1;
    const float line = ImGui::GetTextLineHeightWithSpacing();
    if (!ImGui::BeginTable("##gen_cards", columns, ImGuiTableFlags_SizingStretchSame)) return;
    for (size_t i = 0; i < prompts.size(); ++i) {
        const int prompt_index = prompts[i];
        if (i % static_cast<size_t>(columns) == 0) ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(static_cast<int>(i % static_cast<size_t>(columns)));
        ImGui::PushID(prompt_index);
        ui::BeginCard("##prompt_card");
        const GenerationPreviewSample* first = nullptr;
        for (const auto& s : report.samples)
            if (s.prompt_index == prompt_index) { first = &s; break; }
        ImGui::TextColored(t.text_bright, "Prompt %d", prompt_index + 1);
        if (first && first->rendered_prompt != first->prompt) {
            ImGui::SameLine();
            ImGui::TextColored(t.text_dim, "%s",
                               ::gui::FitGenerationLabel(first->prompt, ImGui::GetContentRegionAvail().x).c_str());
        }
        if (first) {
            const int lines = static_cast<int>(std::count(first->rendered_prompt.begin(), first->rendered_prompt.end(), '\n')) + 1;
            RenderPromptBox(first->rendered_prompt, line * static_cast<float>(std::clamp(lines, 1, 4)) + 12.0f);
        }
        for (const auto& s : report.samples) {
            if (s.prompt_index != prompt_index) continue;
            ImGui::PushID(s.sample_index);
            ImGui::Spacing();
            ImGui::TextColored(t.text_faint, "%d", s.sample_index + 1);
            ImGui::SameLine();
            ImGui::TextColored(t.text_faint, "%d prompt tokens, %d new", s.prompt_tokens, s.new_tokens);
            RenderOutput(s, report, line * 6.0f);
            RenderVerdict(s, report);
            ImGui::PopID();
        }
        if (reports_.size() > 1) {
            const bool open = open_timelines_.count(prompt_index) > 0;
            ImGui::Spacing();
            if (ui::LinkButton(open ? "Hide the same prompt over time" : "Same prompt over time")) {
                if (open) open_timelines_.erase(prompt_index);
                else open_timelines_.insert(prompt_index);
            }
            if (open) {
                // Sample 1 at the last points, newest at the right.
                const size_t count = std::min<size_t>(reports_.size(), 3);
                if (ImGui::BeginTable("##timeline", static_cast<int>(count), ImGuiTableFlags_SizingStretchSame)) {
                    ImGui::TableNextRow();
                    for (size_t c = 0; c < count; ++c) {
                        const auto& r = reports_[reports_.size() - count + c];
                        ImGui::TableSetColumnIndex(static_cast<int>(c));
                        ImGui::PushID(static_cast<int>(c));
                        ImGui::TextColored(t.text_dim, "%s", GenerationPreviewPointLabel(r).c_str());
                        const GenerationPreviewSample* at = nullptr;
                        for (const auto& s : r.samples)
                            if (s.prompt_index == prompt_index && s.sample_index == 0 && first && s.prompt == first->prompt) {
                                at = &s;
                                break;
                            }
                        if (at) RenderOutput(*at, r, line * 5.0f);
                        else ImGui::TextColored(t.text_faint, "not in this pass");
                        ImGui::PopID();
                    }
                    ImGui::EndTable();
                }
            }
        }
        ui::EndCard();
        ImGui::PopID();
    }
    ImGui::EndTable();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_faint, "[end] marks the end token, [cut at N tokens] the budget, \\n a trailing newline "
                                     "in the prompt. Samples are shown verbatim, tabs and blank lines included.");
    ImGui::PopTextWrapPos();
}

void GenerationPreviewView::RenderCompare() {
    const auto& t = ui::CurrentTokens();
    const int n = static_cast<int>(reports_.size());
    if (n < 2) {
        ImGui::Spacing();
        ImGui::TextColored(t.text_dim, "Comparing needs two passes; this run has one so far.");
        return;
    }
    int left = left_ < 0 ? n - 2 : std::min(left_, n - 1);
    int right = right_ < 0 ? n - 1 : std::min(right_, n - 1);
    const float available = ImGui::GetContentRegionAvail().x;
    const float separator = ImGui::CalcTextSize("against").x + 2.0f * ImGui::GetStyle().ItemSpacing.x;
    const float half = (available - separator) * 0.5f;
    const bool stacked = half < ImGui::GetFontSize() * 8.0f;
    const auto pick = [&](const char* id, int& index, int& stored) {
        ImGui::SetNextItemWidth(stacked ? -1.0f : std::min(220.0f, half));
        if (ImGui::BeginCombo(id, GenerationPreviewPointLabel(reports_[static_cast<size_t>(index)]).c_str())) {
            for (int i = 0; i < n; ++i) {
                const auto& pass = reports_[static_cast<size_t>(i)];
                ImGui::PushID(i);
                if (ImGui::Selectable(GenerationPreviewPointLabel(pass).c_str(), i == index))
                    stored = index = i;
                ui::Tooltip(pass.file.filename().string().c_str());
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
    };
    ImGui::Spacing();
    pick("##left", left, left_);
    if (!stacked) ImGui::SameLine();
    ImGui::TextColored(t.text_dim, "against");
    if (!stacked) ImGui::SameLine();
    pick("##right", right, right_);
    const auto& a = reports_[static_cast<size_t>(left)];
    const auto& b = reports_[static_cast<size_t>(right)];
    if (!ImGui::BeginTable("##compare", 3, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) return;
    ImGui::TableSetupColumn("Prompt", ImGuiTableColumnFlags_WidthStretch, 0.6f);
    ImGui::TableSetupColumn(GenerationPreviewPointLabel(a).c_str(), ImGuiTableColumnFlags_WidthStretch, 1.0f);
    ImGui::TableSetupColumn(GenerationPreviewPointLabel(b).c_str(), ImGuiTableColumnFlags_WidthStretch, 1.0f);
    ImGui::TableHeadersRow();
    if (left != compared_left_ || right != compared_right_) {
        comparison_ = CompareGenerationSamples(a, b);
        compared_left_ = left;
        compared_right_ = right;
    }
    for (size_t i = 0; i < comparison_.size(); ++i) {
        const auto& row = comparison_[i];
        const auto& s = row.right ? b.samples[*row.right] : a.samples[*row.left];
        ImGui::PushID(static_cast<int>(i));
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_bright, "%d  %s", s.prompt_index + 1, FirstLine(s.prompt).c_str());
        const std::string check = GenerationPreviewCheckLabel(s);
        if (!check.empty()) ImGui::TextColored(t.text_dim, "check: %s", GenerationPreviewCheckKindName(s.check.kind));
        ImGui::PopTextWrapPos();
        const float height = ImGui::GetTextLineHeightWithSpacing() * 6.0f;
        ImGui::TableSetColumnIndex(1);
        ImGui::PushID(0);
        if (row.left) RenderOutput(a.samples[*row.left], a, height);
        else ImGui::TextColored(t.text_faint, "not in this pass");
        ImGui::PopID();
        ImGui::TableSetColumnIndex(2);
        ImGui::PushID(1);
        if (row.right) RenderOutput(s, b, height);
        else ImGui::TextColored(t.text_faint, "not in this pass");
        ImGui::PopID();
        ImGui::PopID();
    }
    ImGui::EndTable();
}

void GenerationPreviewView::RenderHistory() {
    const auto& t = ui::CurrentTokens();
    if (histories_.empty()) {
        ImGui::TextColored(t.text_dim, "No prompt samples in this run yet.");
        return;
    }
    ImGui::Spacing();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "Prompt");
    ImGui::SameLine();
    const auto label = [](const GenerationPromptHistory& p, float width) {
        return ::gui::FitGenerationLabel(p.prompt, width, std::to_string(p.prompt_index + 1) + "  ");
    };
    ImGui::SetNextItemWidth(std::min(520.0f, ImGui::GetContentRegionAvail().x));
    if (ImGui::BeginCombo("##history_prompt", label(histories_[prompt_], 480.0f).c_str())) {
        for (size_t i = 0; i < histories_.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            if (ImGui::Selectable(label(histories_[i], 500.0f).c_str(), i == prompt_)) prompt_ = i;
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    if (!ImGui::BeginTable("##history", 3, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) return;
    ImGui::TableSetupColumn("When", ImGuiTableColumnFlags_WidthFixed, 150.0f);
    ImGui::TableSetupColumn("Output", ImGuiTableColumnFlags_WidthStretch, 1.0f);
    ImGui::TableSetupColumn("Result", ImGuiTableColumnFlags_WidthFixed, 280.0f);
    ImGui::TableHeadersRow();
    int id = 0;
    for (const auto& [r, i] : histories_[prompt_].positions) {
        const auto& report = reports_[r];
        const auto& s = report.samples[i];
        ImGui::PushID(id++);
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_bright, "%s", GenerationPreviewPointLabel(report).c_str());
        ImGui::PopTextWrapPos();
        if (report.validation_loss)
            ImGui::TextColored(t.text_dim, "val loss %s", FourDecimals(*report.validation_loss).c_str());
        ImGui::TableSetColumnIndex(1);
        RenderOutput(s, report, ImGui::GetTextLineHeightWithSpacing() * 4.0f);
        ImGui::TableSetColumnIndex(2);
        RenderVerdict(s, report);
        ImGui::PopID();
    }
    ImGui::EndTable();
}

void GenerationPreviewView::RenderRail(const GenerationPreviewReport& report) {
    const auto& t = ui::CurrentTokens();
    ui::BeginCard("##gen_how");
    ImGui::TextColored(t.text_bright, "%s", view_ == 1 ? "Right pass" : view_ == 2 ? "Last pass with this prompt"
                                                                                   : "How these were made");
    if (report.cancelled)
        ImGui::TextColored(t.warning, "Cancelled. Samples may be incomplete.");
    std::string stops;
    for (const auto& stop : report.stop_texts) stops += (stops.empty() ? "" : " · ") + Shown(stop);
    const std::string decoding = cyxwiz::GenerationPreviewDecodingText(report);
    std::string mode = report.mode == "chat" ? "chat / instruction" : "continuation";
    for (auto value : {GenerationPreviewTemplate::RoleLines, GenerationPreviewTemplate::ChatML,
                       GenerationPreviewTemplate::Llama3})
        if (report.mode == "chat" && report.chat_template == GenerationPreviewTemplateName(value))
            mode += std::string(" (") + GenerationPreviewTemplateLabel(value) + ")";
    ui::FactsTable("##how", {{"Mode", mode},
                             {"Decoding", decoding},
                             {"Max new tokens", std::to_string(report.max_new_tokens)},
                             {"Stop texts", stops.empty() ? std::string("end of sequence only") : "EOS · " + stops},
                             {"Weights", report.point == "try"
                                             ? "checkpoint " + report.weights + " (epoch " + std::to_string(report.epoch) + ")"
                                             : report.weights == "best" ? "best so far" : "current"},
                             {"Context", report.context > 0 ? std::to_string(report.context) + " tokens" : ""},
                             {"Time", OneDecimal(report.elapsed_ms / 1000.0) + " s"}});
    ui::EndCard();
    ui::BeginCard("##gen_details");
    ImGui::TextColored(t.text_bright, "Details");
    ui::FactsTable("##details", {{"Run", report.run_id},
                                 {"Passes", std::to_string(reports_.size())},
                                 {"File", report.file.filename().string()},
                                 {"Folder", folder_.string()}});
    for (const auto& note : skipped_) ImGui::TextColored(t.text_faint, "Not shown: %s", note.c_str());
    ui::EndCard();
    if (ui::SecondaryButton("Export samples (JSONL)")) {
        const auto path = folder_ / "samples.jsonl";
        std::string error;
        export_failed_ = !ExportGenerationPreviewSamples(reports_, path, error);
        export_note_ = export_failed_ ? "Export failed: " + error : "Saved " + path.string();
    }
    if (!export_note_.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(export_failed_ ? t.error : t.success, "%s", export_note_.c_str());
        ImGui::PopTextWrapPos();
    }
}

}  // namespace cyxwiz
