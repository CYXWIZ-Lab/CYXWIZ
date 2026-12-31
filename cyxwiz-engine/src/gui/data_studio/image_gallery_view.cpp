#include "image_gallery_view.h"

#include "../icons.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../../core/arrow_dataset.h"
#include "../../core/async_task_manager.h"
#include "../../core/data_registry.h"
#include "../../core/image_batchers.h"
#include "../../core/image_index.h"
#include "../../core/image_index_service.h"
#include "../../core/live_graph_compile.h"
#include "../../core/sample_parts.h"
#include "../../core/texture_manager.h"

#include <imgui.h>

#include <algorithm>
#include <unordered_set>

namespace cyxwiz {

namespace {

namespace ig = image_gallery;

constexpr int kThumbSize = 192;       // decoded thumbnails; larger tiles scale them
constexpr float kStripTile = 96.0f;   // the Data Input dialog's strip
constexpr float kListThumb = 44.0f;

}  // namespace

ImageGalleryView::ImageGalleryView()
    : tiles_(kThumbSize, 240), preview_(256, 24) {}

ImageGalleryView::~ImageGalleryView() {
    if (pipeline_task_) AsyncTaskManager::Instance().Cancel(pipeline_task_);
    ReleasePipeline();
}

void ImageGalleryView::ReleasePipeline() {
    for (uint32_t id : pipeline_textures_)
        if (id) TextureManager::Instance().DeleteTexture(id);
    pipeline_textures_.clear();
    for (const auto& sheet : pipeline_sheets_)
        for (const auto& tile : sheet)
            if (tile.texture) TextureManager::Instance().DeleteTexture(static_cast<uint32_t>(tile.texture));
    pipeline_sheets_.clear();
}

// The picked image through the graph's Resize and image steps (training's own
// code, on a task).
void ImageGalleryView::UpdatePipeline(const ig::Row& row) {
    const TrainingConfiguration* config = live_compile_ ? live_compile_->Config() : nullptr;
    if (!config) return;
    const PreparedImageSpec spec = PreparedImageSpecFrom(config->image_preprocessing);
    const image::ImageAugmentation steps = config->image_augmentation;
    const std::vector<CvImageStep> cv_steps = config->image_cv_steps;
    const std::string key = row.path + "|" + ImageStepsKey(spec, steps, cv_steps);
    if (key == pipeline_key_ || pipeline_task_) return;
    pipeline_key_ = key;
    auto result = std::make_shared<ImagePipelinePreview>();
    const std::string path = row.path;
    const uint32_t seed = PreviewSeedOf(path);
    std::weak_ptr<int> alive = alive_;
    pipeline_task_ = AsyncTaskManager::Instance().RunAsync(
        "What the model sees: " + row.file,
        [path, spec, steps, cv_steps, seed, result](LambdaTask&) {
            *result = PreviewImagePipeline(path, spec, steps, cv_steps, 4, seed);
        },
        nullptr,
        [this, alive, result](bool, const std::string&) {
            if (alive.expired()) return;
            pipeline_task_ = 0;
            ReleasePipeline();
            pipeline_ = std::move(*result);
            auto& textures = TextureManager::Instance();
            const auto upload = [&](const PreviewPicture& p) {
                pipeline_textures_.push_back(p.rgba.empty() ? 0u : textures.CreateTextureFromUint8Data(p.rgba.data(), p.width, p.height, 4));
                std::vector<ui::SheetTile> more;
                for (const auto& tile : p.more)
                    more.push_back({static_cast<ImTextureID>(textures.CreateTextureFromUint8Data(
                                        tile.rgba.data(), static_cast<int>(tile.width), static_cast<int>(tile.height), 4)),
                                    tile.name});
                pipeline_sheets_.push_back(std::move(more));
            };
            upload(pipeline_.decoded);
            for (const auto& p : pipeline_.fixed) upload(p);
            for (const auto& p : pipeline_.draws) upload(p);
        },
        alive_);
}

ImageViewerView::ModelPicture ImageGalleryView::ModelPicture() const {
    ImageViewerView::ModelPicture out;
    // The last fixed step is what every epoch feeds the model (before the
    // random steps and Normalize).
    if (pipeline_task_ || pipeline_textures_.empty() || !pipeline_.error.empty()) return out;
    const size_t k = pipeline_.fixed.size();  // decoded is 0, the fixed steps follow
    const PreviewPicture& p = k == 0 ? pipeline_.decoded : pipeline_.fixed.back();
    if (k >= pipeline_textures_.size() || !pipeline_textures_[k]) return out;
    out.texture = static_cast<ImTextureID>(pipeline_textures_[k]);
    out.width = p.width;
    out.height = p.height;
    out.title = p.title;
    return out;
}

// The graph's steps on the picked image, shown below the grid.
void ImageGalleryView::RenderPipeline(const ig::Row& row) {
    const ui::Tokens& t = ui::CurrentTokens();
    UpdatePipeline(row);
    ui::BeginCard("model_sees");
    if (!live_compile_ || !live_compile_->Config()) {
        ImGui::TextColored(t.text_dim, "The graph is compiling; its image steps show here once it has.");
        ui::EndCard();
        return;
    }
    if (pipeline_task_ || (pipeline_textures_.empty() && pipeline_.error.empty())) {
        ImGui::TextColored(t.running, ICON_FA_SPINNER " Running the graph's image steps on this image");
        ui::EndCard();
        return;
    }
    if (!pipeline_.error.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.caution, "%s", pipeline_.error.c_str());
        ImGui::PopTextWrapPos();
        ui::EndCard();
        return;
    }
    // A picture, 2x (at most 160 px), its title and what was done.
    const float right_edge = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    bool first = true;
    const auto picture = [&](const PreviewPicture& p, uint32_t texture, const std::vector<ui::SheetTile>& more) {
        const float scale = std::min(2.0f, 160.0f / static_cast<float>(std::max(p.width, p.height)));
        const ImVec2 size(p.width * scale, p.height * scale);
        const float w = std::max(size.x, std::max(ImGui::CalcTextSize(p.title.c_str()).x, ImGui::CalcTextSize(p.detail.c_str()).x));
        if (!first) {
            ImGui::SameLine(0.0f, 16.0f);
            if (ImGui::GetCursorScreenPos().x + std::min(w, 220.0f) > right_edge) ImGui::NewLine();
        }
        first = false;
        ImGui::BeginGroup();
        if (more.empty()) {
            if (texture) ImGui::Image(static_cast<ImTextureID>(texture), size);
        } else {
            // A sheet: the picture, then each further channel, named.
            std::vector<ui::SheetTile> tiles{{static_cast<ImTextureID>(texture), p.first_name}};
            tiles.insert(tiles.end(), more.begin(), more.end());
            ui::SheetTiles(tiles, size.x, size.y / std::max(1.0f, size.x));
        }
        ImGui::TextUnformatted(p.title.c_str());
        ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + std::max(size.x, 160.0f));
        ImGui::TextColored(t.text_dim, "%s", p.detail.c_str());
        ImGui::PopTextWrapPos();
        ImGui::EndGroup();
    };
    size_t k = 0;
    picture(pipeline_.decoded, pipeline_textures_[k], pipeline_sheets_[k]);
    ++k;
    for (const auto& p : pipeline_.fixed) {
        picture(p, pipeline_textures_[k], pipeline_sheets_[k]);
        ++k;
    }
    ImGui::Spacing();
    ImGui::TextColored(t.text_dim, "Random steps \xC2\xB7 per batch");
    if (pipeline_.draws.empty()) {
        ImGui::TextColored(t.text_dim, "None in this graph: every epoch sees the same images.");
    } else {
        std::string ops;
        for (const auto& op : pipeline_.random_ops) ops += (ops.empty() ? "" : ", ") + op;
        ImGui::SameLine();
        ImGui::TextColored(t.text_faint, "(%s)", ops.c_str());
        first = true;
        for (const auto& p : pipeline_.draws) {
            picture(p, pipeline_textures_[k], pipeline_sheets_[k]);
            ++k;
        }
    }
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_faint, "Run with the code training runs, on the ArrayFire device; Normalize is left out "
                                     "so the pictures stay viewable.");
    ImGui::PopTextWrapPos();
    ui::EndCard();
}

bool ImageGalleryView::Shows(const std::string& dataset) const { return DataRegistry::Instance().IsImageDataset(dataset); }

void ImageGalleryView::SetDataset(const std::string& dataset) {
    if (dataset == dataset_) return;
    dataset_ = dataset;
    index_seen_ = nullptr;
    parts_key_.clear();
    pictures_ = {};
    ++generation_;
}

uint64_t ImageGalleryView::Refresh() {
    tiles_.Pump();
    preview_.Pump();
    auto& registry = DataRegistry::Instance();
    const auto index = registry.GetArrowDataset(DataRegistry::ImageIndexName(dataset_));
    const auto table = index ? index->GetArrowTable() : nullptr;
    // While the graph compiles, the parts stay as they were.
    const TrainingConfiguration* config = live_compile_ ? live_compile_->Config() : nullptr;
    std::string key = config ? PartsKey(*config, dataset_) : parts_key_;
    // Which images are left out is a compile's: no key of its own.
    if (config && !key.empty() && (!config->image_excluded_files.empty() || !config->image_unreadable_files.empty()))
        key += "|left out in " + std::to_string(live_compile_->ResultSerial());
    if (table.get() == index_seen_ && key == parts_key_) return generation_;
    index_seen_ = table.get();
    parts_key_ = std::move(key);
    ++generation_;
    std::vector<ig::Row> rows = ImageGalleryRows(table);
    std::optional<samples::Category> parts;
    if (config && !parts_key_.empty()) {
        // As training splits them (CountImageSplit): the readable ones a
        // Quality node does not leave out.
        const std::vector<std::string> files = LeftOutImages(*config);
        const std::unordered_set<std::string> left_out(files.begin(), files.end());
        std::vector<size_t> usable;
        std::vector<int> labels;
        labels.reserve(rows.size());
        for (size_t r = 0; r < rows.size(); ++r) {
            const bool out = left_out.contains(rows[r].path);
            labels.push_back(out ? -1 : rows[r].label);
            if (rows[r].readable && !out) usable.push_back(r);
        }
        parts = PartsOfSamples(*config, dataset_, usable, labels);
    }
    const auto entry = registry.CopyImageDatasetEntry(dataset_);
    pictures_ = ig::Pictures(std::move(rows), entry ? entry->ShownClassNames() : std::vector<std::string>{}, std::move(parts));
    return generation_;
}

void ImageGalleryView::RenderWaiting() {
    RenderIndexWaiting("images", GetImageIndexStatus(dataset_), [this] {
        if (const auto entry = DataRegistry::Instance().CopyImageDatasetEntry(dataset_))
            BuildImageIndexInBackground(dataset_, *entry, entry->display_names);
    });
}

void ImageGalleryView::RenderTileOptions(const std::function<void(float width)>& next) {
    static const char* kFits[] = {"Fill", "Fit"};
    next(ui::SegmentedControlWidth(kFits, 2));
    int fit = fill_ ? 0 : 1;
    if (ui::SegmentedControl("##tile_fit", kFits, 2, &fit)) fill_ = fit == 0;
}

bool ImageGalleryView::Tile(size_t row, const ImVec2& size, const SampleTileText& text, bool selected, bool* opened) {
    ::gui::ThumbnailText over;
    over.tag = text.tag;
    over.name = text.name;
    over.size = text.size;
    over.flag = text.flag;
    return ::gui::ThumbnailTile(tiles_, pictures_.Rows()[row], size.x, fill_, over, selected, opened);
}

ImVec2 ImageGalleryView::ListPictureSize() const { return ImVec2(kListThumb, kListThumb); }

bool ImageGalleryView::ListPicture(size_t row, const ImVec2& size) {
    const auto thumb = tiles_.Get(pictures_.Rows()[row].path);
    const ImVec2 at = ImGui::GetCursorScreenPos();
    ImGui::Dummy(size);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(at, ImVec2(at.x + size.x, at.y + size.y), ui::ToU32(ui::CurrentTokens().bg_input), 4.0f);
    if (!thumb.texture) return false;
    ImVec2 p0, p1, uv0, uv1;
    ::gui::ThumbnailPlacement(thumb, true, at, size.x, &p0, &p1, &uv0, &uv1);
    dl->AddImageRounded(thumb.texture, p0, p1, uv0, uv1, IM_COL32_WHITE, 4.0f);
    return false;
}

void ImageGalleryView::RenderPreview(size_t row, float width) {
    const auto big = preview_.Get(pictures_.Rows()[row].path);
    if (big.texture) {
        const float scale = std::min(width / static_cast<float>(big.width), (width * 0.75f) / static_cast<float>(big.height));
        ImGui::Image(big.texture, ImVec2(big.width * scale, big.height * scale));
    } else {
        ImGui::Dummy(ImVec2(width, width * 0.6f));
    }
}

// What the model sees: folded under the grid.
void ImageGalleryView::RenderUnderGrid(size_t row) {
    const ig::Row& picture = pictures_.Rows()[row];
    const std::string fold = std::string(model_sees_open_ ? ICON_FA_CHEVRON_DOWN : ICON_FA_CHEVRON_RIGHT) +
                             " What the model sees \xC2\xB7 " + picture.file + "##model_sees_fold";
    if (ui::GhostButton(fold.c_str())) model_sees_open_ = !model_sees_open_;
    if (model_sees_open_) RenderPipeline(picture);
}

ImVec2 ImageGalleryView::StripTileSize() const { return ImVec2(56.0f, 56.0f); }

void ImageGalleryView::RenderViewer(size_t row, const samples::Facts& detail, float strip_height,
                                    const std::function<void()>& strip) {
    const ig::Row& picture = pictures_.Rows()[row];
    UpdatePipeline(picture);
    viewer_.Render(picture.path, detail, ModelPicture(), strip_height, strip);
}

void ImageGalleryView::RenderStrip(size_t count) {
    if (dataset_.empty()) return;
    Refresh();
    if (!index_seen_) {
        RenderWaiting();
        return;
    }
    const float step = kStripTile + ImGui::GetStyle().ItemSpacing.x;
    const int columns = std::max(1, static_cast<int>((ImGui::GetContentRegionAvail().x + ImGui::GetStyle().ItemSpacing.x) / step));
    samples::Input first;
    first.source = &pictures_;
    first.per_page = count;
    if (strip_generation_ != generation_ || strip_.shown.size() != std::min(count, pictures_.Count())) {
        strip_ = samples::Build(first);
        strip_generation_ = generation_;
    }
    for (size_t k = 0; k < strip_.shown.size(); ++k) {
        if (k % static_cast<size_t>(columns) != 0) ImGui::SameLine();
        ImGui::PushID(static_cast<int>(strip_.shown[k]));
        SampleTileText text;
        text.tag = &strip_.tags[k];
        text.flag = &strip_.flags[k];
        Tile(strip_.shown[k], ImVec2(kStripTile, kStripTile), text, false, nullptr);
        ImGui::PopID();
    }
}

}  // namespace cyxwiz
