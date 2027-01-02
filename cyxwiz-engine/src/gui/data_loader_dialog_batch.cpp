// The Data Loader's dialog: See a batch. A batch comes from the batchers a run
// reads (core/batch_preview_source.h), on a worker, with the settings on the
// screen, applied or not.

#include "../core/batch_preview_source.h"
#include "../core/dataset_catalog.h"
#include "../core/graph_fingerprint.h"
#include "../core/live_graph_compile.h"
#include "../core/path_text.h"
#include "../core/project_manager.h"
#include "data_loader_dialog.h"
#include "data_loader_widgets.h"
#include "graph_training_launcher.h"
#include "icons.h"
#include "image_thumbnails.h"
#include "node_editor.h"
#include "sound_reader.h"
#include "sound_view.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include "ui_widgets.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace gui {

namespace keys = cyxwiz::loader_keys;
namespace ui = cyxwiz::ui;
namespace batch = cyxwiz::batch_view;

// The batch on the screen and what is read for it: its sounds and pictures.
struct DataLoaderDialog::BatchDrawn {
    struct Sound {
        cyxwiz::SoundReader reader;
        cyxwiz::SoundView wave;
    };
    std::shared_ptr<const batch::PreviewBatch> of;
    batch::BatchView view;
    size_t measured = 0;  // the batches in view's measure of the epoch
    bool measured_all = false;
    std::vector<std::unique_ptr<Sound>> sounds;  // rows x columns; null where there is none
    std::optional<ImageThumbnails> pictures;     // made for the first picture: it has threads
    cyxwiz::AudioPlayer* player = nullptr;

    ~BatchDrawn() { StopSound(); }
    // A row that leaves the screen takes its Stop button with it.
    void StopSound() {
        for (const batch::RowView& row : view.rows)
            for (const batch::CellView& cell : row.cells)
                if (player && !cell.file.empty() && player->Playing(cyxwiz::PathText(cell.file))) player->Stop();
    }
};

void DataLoaderDialog::OpenBatch(size_t number) {
    drawn_.reset();
    preview_.Close();
    const cyxwiz::LiveGraphCompile* live = node_editor_->GetLiveCompile();
    const cyxwiz::TrainingConfiguration* clean = live ? live->CleanConfig() : nullptr;
    if (!clean) return;
    auto& project = cyxwiz::ProjectManager::Instance();
    const std::filesystem::path root = project.GetProjectRoot();
    cyxwiz::BatchPreviewRequest request;
    request.config = *clean;
    request.nodes = node_editor_->GetNodes();
    request.links = node_editor_->GetLinks();
    request.pins = node_pins_.pins;
    request.roots = {root.string(), project.GetArtifactsPath(), project.GetExportsPath(), project.GetIngestionCachePath()};
    request.cache_config = GraphMaterializationCacheConfig(root);
    auto settings = settings_.Values();
    if (preview_similar_) settings[keys::kSimilarLengths] = *preview_similar_ ? "true" : "false";
    if (!cyxwiz::UseLoaderSettings(request.config, settings).empty()) return;
    preview_.Open([request = std::move(request)]() mutable { return cyxwiz::MakeBatchPreviewSource(std::move(request)); }, number);
}

std::string DataLoaderDialog::BatchesOf() const {
    if (!node_editor_) return {};
    const auto& nodes = node_editor_->GetNodes();
    std::string of = std::to_string(cyxwiz::EditorGraphHash(nodes, node_editor_->GetLinks(), node_editor_->GetSubgraphs()));
    for (const MLNode& node : nodes)
        if (const auto set = node.parameters.find("dataset_name"); node.type == NodeType::DataInput && set != node.parameters.end())
            if (const auto entry = cyxwiz::DatasetCatalog::Instance().Resolve(set->second)) of += "\n" + std::to_string(entry->generation);
    for (const auto& [key, value] : settings_.Values())
        if (key != keys::kSimilarLengths) of += "\n" + key + "=" + value;
    return of;
}

void DataLoaderDialog::RenderBatch() {
    const auto& t = ui::CurrentTokens();
    const auto say = [](const ImVec4& colour, const std::string& text) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(colour, "%s", text.c_str());
        ImGui::PopTextWrapPos();
    };
    const cyxwiz::LiveGraphCompile* live = node_editor_ ? node_editor_->GetLiveCompile() : nullptr;
    const bool similar_set = settings_.On(keys::kSimilarLengths);
    const bool similar = preview_similar_.value_or(similar_set);

    // Another graph, other data or other settings: other batches. The choice
    // between the two orders is not part of `of`: what was measured for each stays.
    const std::string of = BatchesOf();
    const std::string key = of + (similar ? "\nsimilar" : "\nas they come");
    // In Data Pipeline mode only a graph that can train is compiled.
    const bool no_model = node_editor_ && node_editor_->GetExecutionMode() == ExecutionMode::DuckDBPipeline && !node_editor_->IsGraphValid();
    // Preparing a batch can tell Compile something new of the same graph (a
    // step's table, how long the sounds are): its batches stay meanwhile.
    const bool compiled_again = live && !live->UpToDate() && preview_.IsOpen() && key == preview_key_;

    if (no_model || !live || (!live->CleanConfig() && !compiled_again)) {
        // Nothing to read the batches of: what is missing, in the order it is put right.
        preview_.Close();
        preview_key_.clear();
        if (!Facts().linked || !Facts().loaded) return say(t.warning, pins_view_.note);
        if (no_model) return say(t.warning, "A batch is read as training reads it, so the graph needs a model and a loss first.");
        if (!live || !live->UpToDate()) return say(t.running, "Compiling the graph...");
        std::string first;
        for (const auto& issue : live->Config()->issues)
            if (issue.level == cyxwiz::IssueLevel::Error && first.empty())
                first = (issue.node_name.empty() ? "" : issue.node_name + ": ") + issue.message;
        return say(t.warning, "A batch is read as training reads it, so the graph has to compile first. " + first);
    }

    if (key != preview_key_) {
        if (preview_key_.compare(0, of.size(), of) != 0 || preview_key_.empty()) filler_[0] = filler_[1] = -1.0;
        preview_key_ = key;
        OpenBatch(0);
    }
    if (!preview_.IsOpen()) return say(t.warning, "A setting has a value that cannot be used: it is named below. Put it right to see a batch.");

    const batch::BatchPreview::State now = preview_.Now();
    if (now.batch && (!drawn_ || drawn_->of != now.batch || drawn_->measured != now.whole.batches || drawn_->measured_all != now.whole_done)) {
        if (!drawn_) drawn_ = std::make_shared<BatchDrawn>();
        drawn_->player = hooks_.player;
        if (drawn_->of != now.batch) drawn_->StopSound();
        drawn_->view = batch::BuildBatchView(*now.batch, now.whole, now.whole_done);
        drawn_->measured = now.whole.batches;
        drawn_->measured_all = now.whole_done;
        if (now.whole.batches > 0) filler_[similar ? 1 : 0] = now.whole.Share();
        if (drawn_->of != now.batch) {
            drawn_->of = now.batch;
            drawn_->sounds.clear();
            for (const batch::RowView& row : drawn_->view.rows)
                for (size_t c = 0; c < row.cells.size(); ++c) {
                    std::unique_ptr<BatchDrawn::Sound> sound;
                    if (drawn_->view.columns[c].preview == cyxwiz::TypeOfData::Preview::Sound && !row.cells[c].file.empty()) {
                        sound = std::make_unique<BatchDrawn::Sound>();
                        sound->reader.Read(row.cells[c].file, [wave = &sound->wave] { wave->SoundChanged(); });
                    }
                    drawn_->sounds.push_back(std::move(sound));
                }
        }
    }

    ImGui::AlignTextToFramePadding();
    if (drawn_) {
        const size_t number = now.batch->number;
        ImGui::TextUnformatted(drawn_->view.title.c_str());
        ImGui::SameLine();
        if (ui::SecondaryButton("Previous", drawn_->view.previous && !now.reading, now.reading ? "A batch is being read" : "This is the first batch"))
            preview_.Go(number - 1);
        ImGui::SameLine();
        if (ui::SecondaryButton("Next", drawn_->view.next && !now.reading, now.reading ? "A batch is being read" : "This is the last batch"))
            preview_.Go(number + 1);
        ImGui::SameLine();
    }
    if (now.reading) {
        ImGui::TextColored(t.running, drawn_ ? "Reading..." : "Preparing the data and reading the first batch...");
        ImGui::SameLine();
    }
    const char* const orders[] = {"Lengths as they come", "Similar lengths together"};
    const float width = ui::SegmentedControlWidth(orders, 2);
    const cyxwiz::loader_view::Meaning meaning = cyxwiz::loader_view::MeaningOf(keys::kSimilarLengths, settings_, Facts());
    ui::SameLineRight(width);
    int order = similar ? 1 : 0;
    ImGui::BeginDisabled(!meaning.reason.empty());
    if (ui::SegmentedControl("##order", orders, 2, &order)) preview_similar_ = order == 1;
    ImGui::EndDisabled();
    ui::Tooltip(!meaning.reason.empty() ? meaning.reason.c_str() : "To compare here; the setting itself is on the Batches tab");

    if (!now.problem.empty()) {
        say(t.warning, now.problem);
        if (ui::LinkButton("Read it again")) OpenBatch(0);
    }
    if (pins_.Changed()) say(t.text_dim, "The pins are the graph's; Apply shows the changed ones here.");
    if (!drawn_) return;
    RenderBatchTable();

    if (!drawn_->view.more.empty()) ImGui::TextColored(t.text_dim, "%s", drawn_->view.more.c_str());
    if (!drawn_->view.tiles.empty() && ImGui::BeginTable("##tiles", static_cast<int>(drawn_->view.tiles.size()) + 1, ImGuiTableFlags_SizingStretchProp)) {
        for (size_t i = 0; i < drawn_->view.tiles.size(); ++i) ImGui::TableSetupColumn("", 0, 1.0f);
        ImGui::TableSetupColumn("", 0, 2.0f);
        for (const batch::Tile& tile : drawn_->view.tiles) {
            ImGui::TableNextColumn();
            ui::KpiCard(tile.label.c_str(), tile.label.c_str(), t.info, tile.value.c_str(), nullptr, tile.note.c_str(), t.text_dim, nullptr, t.text_dim);
        }
        ImGui::TableNextColumn();
        say(t.text_dim, drawn_->view.note);
        ImGui::EndTable();
    } else {
        say(t.text_dim, drawn_->view.note);
    }
}

void DataLoaderDialog::RenderBatchTable() {
    const auto& t = ui::CurrentTokens();
    const batch::BatchView& view = drawn_->view;
    if (drawn_->pictures) drawn_->pictures->Pump();
    const ImGuiTableFlags flags = ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY | ImGuiTableFlags_Resizable;
    // ImGui's most columns less the row's own.
    const size_t columns = std::min<size_t>(view.columns.size(), 60);
    const float below = ImGui::GetTextLineHeightWithSpacing() * 9.0f;
    if (!ImGui::BeginTable("##batch", static_cast<int>(columns) + 1, flags, ImVec2(0.0f, std::max(200.0f, ImGui::GetContentRegionAvail().y - below)))) return;
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("row", ImGuiTableColumnFlags_WidthFixed, 60.0f);
    for (size_t c = 0; c < columns; ++c) {
        // As wide as its heading at least, in the dialog's first size.
        const float heading = ImGui::CalcTextSize((view.columns[c].name + "  " + view.columns[c].shape).c_str()).x + 24.0f;
        ImGui::TableSetupColumn(view.columns[c].name.c_str(), ImGuiTableColumnFlags_WidthStretch,
                                view.columns[c].preview == cyxwiz::TypeOfData::Preview::Sound ? 5.0f : std::max(1.0f, heading / 130.0f));
    }
    ImGui::TableNextRow(ImGuiTableRowFlags_Headers);
    ImGui::TableNextColumn();
    ImGui::TextUnformatted("row");
    for (size_t c = 0; c < columns; ++c) {
        ImGui::TableNextColumn();
        ImGui::TextUnformatted(view.columns[c].name.c_str());
        ImGui::SameLine();
        ImGui::TextColored(t.text_dim, "%s%s", view.columns[c].shape.c_str(),
                           view.columns[c].preview == cyxwiz::TypeOfData::Preview::Sound ? "  (striped = filler)" : "");
        ui::Tooltip((view.columns[c].name + " of the batch: " + view.columns[c].shape).c_str());
    }
    for (size_t r = 0; r < view.rows.size(); ++r) {
        ImGui::PushID(static_cast<int>(r));
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        ImGui::AlignTextToFramePadding();
        if (view.rows[r].row >= 0) ImGui::TextColored(t.text_dim, "%lld", static_cast<long long>(view.rows[r].row));
        ui::Tooltip("The row of the data, from 0");
        for (size_t c = 0; c < columns; ++c) {
            ImGui::TableNextColumn();
            ImGui::PushID(static_cast<int>(c));
            RenderBatchCell(r, c);
            ImGui::PopID();
        }
        ImGui::PopID();
    }
    ImGui::EndTable();
}

void DataLoaderDialog::RenderBatchCell(size_t r, size_t c) {
    using Preview = cyxwiz::TypeOfData::Preview;
    const auto& t = ui::CurrentTokens();
    const batch::CellView& cell = drawn_->view.rows[r].cells[c];
    const Preview preview = drawn_->view.columns[c].preview;
    const std::string steps = cell.length < 0 ? std::string()
                                              : std::to_string(cell.length) + " steps of its own, " +
                                                    std::to_string(static_cast<int>(std::lround((1.0f - cell.real) * 100.0f))) + " % filler";
    if (preview == Preview::Picture && !cell.file.empty()) {
        const float side = ImGui::GetFrameHeight() * 1.8f;
        if (!drawn_->pictures) drawn_->pictures.emplace(96, 64);
        const ImageThumbnails::Thumb thumb = drawn_->pictures->Get(cyxwiz::PathText(cell.file));
        if (thumb.texture && thumb.width > 0 && thumb.height > 0) {
            const float scale = side / static_cast<float>(std::max(thumb.width, thumb.height));
            ImGui::Image(thumb.texture, ImVec2(static_cast<float>(thumb.width) * scale, static_cast<float>(thumb.height) * scale));
        } else {
            ImGui::Dummy(ImVec2(side, side));
        }
        ImGui::SameLine();
        ImGui::TextColored(thumb.failed ? t.warning : t.text_dim, "%s", thumb.failed ? "cannot be read" : cell.text.c_str());
        ui::Tooltip(cyxwiz::PathText(cell.file).c_str());
        return;
    }
    BatchDrawn::Sound* sound = preview == Preview::Sound ? drawn_->sounds[r * drawn_->view.columns.size() + c].get() : nullptr;
    if (!sound) {
        ImGui::AlignTextToFramePadding();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(cell.text.empty() ? "-" : cell.text.c_str());
        ImGui::PopTextWrapPos();
        if (!steps.empty()) ui::Tooltip(steps.c_str());
        return;
    }
    const auto& read = sound->reader.Sound();
    if (read && !read->error.empty()) {
        ImGui::TextColored(t.warning, "%s: %s", cell.text.c_str(), read->error.c_str());
        return;
    }
    const std::string id = cyxwiz::PathText(cell.file);
    const float height = ImGui::GetFrameHeight() * 1.2f;
    if (hooks_.player && read) cyxwiz::SoundView::PlayButton(*hooks_.player, id, read->samples, read->sample_rate, true);
    else ui::GhostButton(ICON_FA_PLAY, false, read ? "This window has no sound player" : "The recording is being read");
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(ui::FitInMiddle(cell.text, 110.0f).c_str());
    ui::Tooltip(id.c_str());
    ImGui::SameLine(ImGui::GetFrameHeight() + 130.0f);
    char length[32] = "";
    if (read) std::snprintf(length, sizeof(length), "%.2f s", read->Seconds());
    const float room = std::max(40.0f, ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize("000.00 s").x - ImGui::GetStyle().ItemSpacing.x);
    const float real = std::max(2.0f, room * cell.real);
    const ImVec2 at = ImGui::GetCursorScreenPos();
    // The rest of the block: stripes, the part the model works on for nothing.
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const ImVec2 from(at.x + real, at.y), to(at.x + room, at.y + height);
    if (to.x > from.x) {
        draw->PushClipRect(from, to, true);
        draw->AddRectFilled(from, to, ui::ToU32(t.bg_input), 3.0f);
        for (float x = from.x - height; x < to.x; x += 10.0f)
            draw->AddLine(ImVec2(x, to.y), ImVec2(x + height, from.y), ui::ToU32(t.plot_grid), 4.0f);
        draw->PopClipRect();
    }
    if (ImGui::BeginChild("##wave", ImVec2(real, height), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoInputs) && read)
        sound->wave.Waveform(read->peaks, read->Seconds(), hooks_.player && hooks_.player->Playing(id) ? hooks_.player->Position() : -1.0, height, false);
    ImGui::EndChild();
    ImGui::SetCursorScreenPos(ImVec2(at.x + room + ImGui::GetStyle().ItemSpacing.x, at.y));
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(read ? length : "...");
    if (!steps.empty()) ui::Tooltip(steps.c_str());
}

}  // namespace gui
