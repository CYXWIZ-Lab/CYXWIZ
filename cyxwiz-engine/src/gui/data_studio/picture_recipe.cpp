#include "picture_recipe.h"

#include "../image_thumbnails.h"
#include "../node_editor.h"
#include "../ui_tokens.h"
#include "../../core/arrow_dataset.h"
#include "../../core/async_task_manager.h"
#include "../../core/data_registry.h"
#include "../../core/texture_manager.h"

#include <arrow/api.h>
#include <imgui.h>

#include <algorithm>

namespace cyxwiz {

namespace {

namespace ir = image_recipe;
using ::gui::NodeType;

constexpr float kThumb = 64.0f;
constexpr int kDraws = 4;

}  // namespace

// The sample's pictures: after each step done once, and each per-batch row's
// draws (the per-batch steps up to it).
struct PictureRecipe::Previews {
    ImagePipelinePreview full;
    std::vector<std::pair<int, ImagePipelinePreview>> per_row;
};

PictureRecipe::PictureRecipe() = default;

PictureRecipe::~PictureRecipe() {
    if (task_) AsyncTaskManager::Instance().Cancel(task_);
    ReleaseTextures();
}

void PictureRecipe::ReleaseTextures() {
    auto& textures = TextureManager::Instance();
    for (uint32_t id : textures_)
        if (id) textures.DeleteTexture(id);
    textures_.clear();
    row_texture_.clear();
    row_sheet_.clear();
    sheet_aspect_.clear();
    row_draws_.clear();
    decoded_ = 0;
}

bool PictureRecipe::Shows(const ::gui::NodeEditor& editor, const TrainingConfiguration* config) const {
    if (config && config->image_preprocessing.resize_mode != ResizeMode::None) return true;
    if (config && config->preprocessing_domain == PreprocessingDomain::Audio) return false;
    // Before the first compile: a Resize on the canvas.
    return std::any_of(editor.GetNodes().begin(), editor.GetNodes().end(),
                       [](const ::gui::MLNode& n) { return n.type == NodeType::Resize; });
}

std::shared_ptr<const recipe::Steps> PictureRecipe::Steps(const ::gui::NodeEditor& editor, const TrainingConfiguration* config) {
    ir::Input in;
    in.config = config;
    for (const auto& node : editor.GetNodes())
        if (node.type == NodeType::Resize) in.resize_node_id = node.id;
    in.name_of = [&editor](int id) {
        const ::gui::MLNode* node = editor.FindStep(id);
        return node ? node->name : std::string();
    };
    if (config && DataRegistry::Instance().GetImageDatasetEntry(config->dataset_name)) in.dataset = config->dataset_name;
    view_ = ir::Build(in);
    return ir::StepsOf(view_, in.resize_node_id);
}

std::string PictureRecipe::SamplePath(const std::string& dataset) const {
    const auto index = DataRegistry::Instance().GetArrowDataset(DataRegistry::ImageIndexName(dataset));
    const auto table = index ? index->GetArrowTable() : nullptr;
    const auto column = table ? table->GetColumnByName("path") : nullptr;
    if (!column || column->length() == 0) return {};
    int64_t row = static_cast<int64_t>(sample_ % static_cast<size_t>(column->length()));
    for (int c = 0; c < column->num_chunks(); ++c) {
        const auto chunk = std::static_pointer_cast<arrow::StringArray>(column->chunk(c));
        if (row < chunk->length()) return chunk->GetString(row);
        row -= chunk->length();
    }
    return {};
}

std::string PictureRecipe::SampleText() const {
    if (path_.empty()) return {};
    // While the pictures are drawn (the first draw of a step builds its GPU code).
    return (task_ ? "Drawing the pictures of " : "Sample ") + path_.substr(path_.find_last_of("/\\") + 1);
}

void PictureRecipe::Refresh(const TrainingConfiguration& config) {
    path_ = SamplePath(config.dataset_name);
    if (path_.empty()) {
        // The images were unloaded: no pictures of a sample that is gone.
        if (!task_ && !preview_key_.empty()) {
            ReleaseTextures();
            preview_key_.clear();
        }
        return;
    }
    const PreparedImageSpec spec = PreparedImageSpecFrom(config.image_preprocessing);
    const std::string key = path_ + "|" + ImageStepsKey(spec, config.image_augmentation, config.image_cv_steps);
    if (key == preview_key_ || task_) return;
    preview_key_ = key;
    // Each row's picture done once (its number in the full preview), and each
    // per-batch row's draws from the device steps up to it (ir::CutAt).
    std::vector<std::pair<int, size_t>> once_pictures;
    std::vector<std::pair<int, image::ImageAugmentation>> cuts;
    for (const auto& row : view_.rows) {
        if (row.node_id < 0 || (row.group != ir::Group::Once && row.group != ir::Group::PerBatch)) continue;
        ir::StepCut cut = ir::CutAt(view_, config, row.node_id);
        if (!cut.found) continue;
        if (cut.per_batch) cuts.emplace_back(row.node_id, std::move(cut.augmentation));
        else once_pictures.emplace_back(row.node_id, cut.picture_after);
    }
    auto result = std::make_shared<Previews>();
    const uint32_t seed = PreviewSeedOf(path_);
    std::weak_ptr<int> alive = alive_;
    task_ = AsyncTaskManager::Instance().RunAsync(
        "Recipe pictures",
        [path = path_, spec, steps = config.image_augmentation, cv_steps = config.image_cv_steps, cuts, seed, result](LambdaTask&) {
            result->full = PreviewImagePipeline(path, spec, steps, cv_steps, 0, seed);
            for (const auto& [node, up_to] : cuts)
                result->per_row.emplace_back(node, PreviewImagePipeline(path, spec, up_to, cv_steps, kDraws, seed));
        },
        nullptr,
        [this, alive, result, view = view_, once_pictures](bool, const std::string&) {
            if (alive.expired()) return;
            task_ = 0;
            Show(std::move(*result), view, once_pictures);
        },
        alive_);
}

void PictureRecipe::Show(Previews previews, const ir::View& view, const std::vector<std::pair<int, size_t>>& once_pictures) {
    ReleaseTextures();
    decoded_ = ::gui::UploadPreviewPicture(previews.full.decoded, textures_, false).first;
    // A sheet's tiles keep the picture's shape.
    const auto aspect_of = [](const PreviewPicture& p) {
        return p.width > 0 ? static_cast<float>(p.height) / static_cast<float>(p.width) : 1.0f;
    };
    // Pictures done once: a row takes the last of its steps (a preset's ops
    // share a row).
    for (const auto& row : view.rows)
        if (row.group == ir::Group::Resize && row.node_id >= 0) row_texture_[row.node_id] = decoded_;
    for (const auto& [node, picture] : once_pictures) {
        if (picture < 1 || picture > previews.full.fixed.size()) continue;
        const PreviewPicture& p = previews.full.fixed[picture - 1];
        auto uploaded = ::gui::UploadPreviewPicture(p, textures_);
        row_texture_[node] = uploaded.first;
        if (!uploaded.sheet.empty()) {
            sheet_aspect_[uploaded.first] = aspect_of(p);
            row_sheet_[node] = std::move(uploaded.sheet);
        }
    }
    uint32_t model_input = decoded_;
    std::vector<ui::SheetTile> model_sheet;
    for (const auto& row : view.rows)
        if (row.group == ir::Group::Once || row.group == ir::Group::Resize)
            if (const auto at = row_texture_.find(row.node_id); at != row_texture_.end()) {
                model_input = at->second;
                const auto sheet = row_sheet_.find(row.node_id);
                model_sheet = sheet == row_sheet_.end() ? std::vector<ui::SheetTile>() : sheet->second;
            }
    for (const auto& [node, preview] : previews.per_row) {
        auto& draws = row_draws_[node];
        for (size_t d = 0; d < preview.draws.size(); ++d) {
            // The first draw is what the model gets: its sheet too.
            auto uploaded = ::gui::UploadPreviewPicture(preview.draws[d], textures_, d == 0);
            draws.push_back(uploaded.first);
            if (d > 0 || !uploaded.first) continue;
            model_input = uploaded.first;
            model_sheet = std::move(uploaded.sheet);
            if (!model_sheet.empty()) {
                sheet_aspect_[uploaded.first] = aspect_of(preview.draws[d]);
                row_sheet_[node] = model_sheet;
            }
        }
    }
    // Normalize: the picture the model gets (it scales values, not pixels).
    for (const auto& row : view.rows)
        if (row.group == ir::Group::Normalize && row.node_id >= 0) {
            row_texture_[row.node_id] = model_input;
            if (!model_sheet.empty()) row_sheet_[row.node_id] = model_sheet;
        }
}

ImVec2 PictureRecipe::PictureSize() const { return ImVec2(kThumb, kThumb); }

void PictureRecipe::Picture(const recipe::Row& row) {
    const ui::Tokens& t = ui::CurrentTokens();
    const ImVec2 at = ImGui::GetCursorScreenPos(), end(at.x + kThumb, at.y + kThumb);
    ImGui::Dummy(ImVec2(kThumb, kThumb));
    // A sheet shows its first tile here, with the count; hover for all of it.
    const auto sheet = row_sheet_.find(row.node_id);
    if (sheet != row_sheet_.end()) {
        const auto aspect = sheet_aspect_.find(static_cast<uint32_t>(sheet->second.front().texture));
        ui::SheetTooltip(sheet->second, aspect == sheet_aspect_.end() ? 1.0f : aspect->second);
    }
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(at, end, ui::ToU32(t.bg_input), 4.0f);
    const auto show = [&](uint32_t texture) {
        if (texture)
            dl->AddImageRounded(static_cast<ImTextureID>(texture), at, end, ImVec2(0, 0), ImVec2(1, 1), IM_COL32_WHITE, 4.0f);
    };
    // A step that changes no picture (a filter): the sample as it is.
    const auto picture = row_texture_.find(row.node_id);
    show(picture != row_texture_.end() ? picture->second : decoded_);
    if (const auto draws = row_draws_.find(row.node_id); draws != row_draws_.end() && !draws->second.empty())
        show(draws->second.front());
    if (sheet != row_sheet_.end()) ui::SheetCountMark(dl, end, sheet->second.size() - 1);
}

// A per-batch row's other draws on the sample: beside it as far as they fit,
// else on a line of their own under the text.
void PictureRecipe::More(const recipe::Row& row, float right, float indent) {
    const auto draws = row_draws_.find(row.node_id);
    if (draws == row_draws_.end() || draws->second.size() < 2) return;
    const float gap = 6.0f;
    const size_t extra = draws->second.size() - 1;
    const float beside = right - (ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + ImGui::GetScrollX()) - gap;
    size_t fit = beside > 0.0f ? static_cast<size_t>((beside + gap) / (kThumb + gap)) : 0;
    const bool own_line = fit == 0;
    if (own_line) {
        ImGui::Indent(indent);
        fit = std::max<size_t>(1, static_cast<size_t>((ImGui::GetContentRegionAvail().x + gap) / (kThumb + gap)));
    }
    for (size_t k = 1; k <= std::min(extra, fit); ++k) {
        if (!own_line || k > 1) ImGui::SameLine(0.0f, gap);
        if (draws->second[k]) ImGui::Image(static_cast<ImTextureID>(draws->second[k]), ImVec2(kThumb, kThumb));
        else ImGui::Dummy(ImVec2(kThumb, kThumb));
    }
    if (own_line) ImGui::Unindent(indent);
}

}  // namespace cyxwiz
