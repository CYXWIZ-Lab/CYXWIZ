#include "plot_images_view.h"

#include "../icons.h"
#include "../node_editor.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../../core/arrow_dataset.h"
#include "../../core/async_task_manager.h"
#include "../../core/code_export.h"
#include "../../core/data_registry.h"
#include "../../core/engine_config.h"
#include "../../core/image_index.h"
#include "../../core/live_graph_compile.h"
#include "../../core/plot_script.h"
#include "../../core/prepared_image_set.h"
#include "../../core/texture_manager.h"

#include <arrow/api.h>
#include <imgui.h>

#include <algorithm>
#include <atomic>
#include <mutex>

namespace cyxwiz::plot {

namespace {

namespace ir = image_recipe;
namespace ig = image_gallery;

constexpr int kDraws = 4;              // a per-batch step: its draws beside the picture before it
constexpr int kOwnSizeLongest = 256;   // no Resize: an image's longest side at most
constexpr uint32_t kSampleSeed = 1;    // Random: one shuffle, so pages follow it
constexpr double kStepsSettleSeconds = 0.4;  // a graph edit: read again once the steps keep still
constexpr int kThumbSize = 256;        // the gallery's decoded thumbnails
constexpr size_t kThumbCapacity = 400;
const char* const kTimes = "\xC3\x97";
const char* const kDot = " \xC2\xB7 ";
const char* const kArrow = "\xE2\x86\x92";

// A tinted box across the header: a state (not loaded, reading, out of date).
void Banner(const char* id, const ImVec4& tint, const std::function<void()>& body) {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui::WithAlpha(tint, 0.12f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, t.rounding_card);
    ImGui::BeginChild(id, ImVec2(0, 0), ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::PushTextWrapPos(0.0f);
    body();
    ImGui::PopTextWrapPos();
    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

// A picture fitted into a `box` px square at the cursor (its aspect kept),
// on the field tone; a hover wash. True when clicked.
bool Picture(const char* id, ImTextureID texture, int width, int height, float box) {
    const ui::Tokens& t = ui::CurrentTokens();
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const bool clicked = ImGui::InvisibleButton(id, ImVec2(box, box));
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 end(at.x + box, at.y + box);
    dl->AddRectFilled(at, end, ui::ToU32(t.bg_input), 4.0f);
    if (texture && width > 0 && height > 0) {
        const float aspect = static_cast<float>(width) / static_cast<float>(height);
        const float w = aspect >= 1.0f ? box : box * aspect;
        const float h = aspect >= 1.0f ? box / aspect : box;
        const ImVec2 p0(at.x + (box - w) * 0.5f, at.y + (box - h) * 0.5f);
        dl->AddImage(texture, p0, ImVec2(p0.x + w, p0.y + h));
    }
    if (hovered) {
        dl->AddRectFilled(at, end, ui::ToU32(t.hover), 4.0f);
        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    }
    return clicked;
}

// A picture's label under it, wrapped to its width.
void Caption(const std::string& text, float width, const ImVec4& colour) {
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + width);
    ImGui::TextColored(colour, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

std::string SizeText(int width, int height) {
    if (width <= 0 || height <= 0) return "size unknown";
    return std::to_string(width) + " " + kTimes + " " + std::to_string(height);
}

// "Resize 64, Center Crop and Image Edges".
std::string NameList(const std::vector<std::string>& names) {
    std::string out;
    for (size_t i = 0; i < names.size(); ++i) {
        if (i > 0) out += i + 1 == names.size() ? " and " : ", ";
        out += names[i];
    }
    return out;
}

const PreviewPicture* PictureOf(const ImagePipelinePreview& p, size_t number) {
    if (number == 0) return &p.decoded;
    return number <= p.fixed.size() ? &p.fixed[number - 1] : nullptr;
}

}  // namespace

// The reading samples' pictures, handed from the task as each finishes.
struct PlotImagesView::Job {
    struct Done {
        size_t index = 0;  // in shown_
        std::string error;
        PreviewPicture before;
        std::vector<PreviewPicture> after;
    };
    std::mutex mutex;
    std::vector<Done> done;
    std::atomic<size_t> finished{0};
};

PlotImagesView::PlotImagesView() = default;

PlotImagesView::~PlotImagesView() {
    if (task_) AsyncTaskManager::Instance().Cancel(task_);
    ReleasePictures();
}

void PlotImagesView::SetSource(const ImageSource& source) {
    if (source == source_) return;
    const bool other_node = source.node_id != source_.node_id || source.dataset != source_.dataset;
    source_ = source;
    if (!other_node) return;
    // Another node or other images: nothing shown belongs to them.
    if (task_) AsyncTaskManager::Instance().Cancel(task_);
    task_ = 0;
    job_.reset();
    ReleasePictures();
    read_key_.clear();
    read_steps_key_.clear();
    index_seen_ = nullptr;
    picked_key_.clear();
    open_sample_ = -1;
    open_row_ = -1;
}

ImageDefaults UserImageDefaults() {
    const core::StudioConfig studio = core::EngineConfig::Instance().GetStudio();
    ImageDefaults d;
    d.samples = studio.plot_image_samples;
    d.size = studio.plot_image_size;
    d.per_page = studio.plot_gallery_per_page;
    d.tile = studio.plot_gallery_tile;
    d.random = studio.plot_image_random;
    return d;
}

int PlotImagesView::Samples(const PlotSpec& spec) const { return ResolveImageSettings(spec, UserImageDefaults()).samples; }
int PlotImagesView::PictureSize(const PlotSpec& spec) const { return ResolveImageSettings(spec, UserImageDefaults()).size; }
int PlotImagesView::PerPage(const PlotSpec& spec) const { return ResolveImageSettings(spec, UserImageDefaults()).per_page; }
int PlotImagesView::TileSize(const PlotSpec& spec) const { return ResolveImageSettings(spec, UserImageDefaults()).tile; }
bool PlotImagesView::RandomOrder(const PlotSpec& spec) const { return ResolveImageSettings(spec, UserImageDefaults()).random; }

void PlotImagesView::ReadIndex() {
    const auto index = DataRegistry::Instance().GetArrowDataset(DataRegistry::ImageIndexName(source_.dataset));
    const auto table = index ? index->GetArrowTable() : nullptr;
    if (table.get() == index_seen_) return;
    index_seen_ = table.get();
    rows_.rows = table ? ImageGalleryRows(table) : std::vector<ig::Row>();
    const auto* entry = DataRegistry::Instance().GetImageDatasetEntry(source_.dataset);
    rows_.class_names = entry ? entry->ShownClassNames() : std::vector<std::string>();
    ++rows_generation_;
    picked_key_.clear();
    index_read_at_ = LocalClockText("%H:%M");
}

const ig::View& PlotImagesView::Picked(const PlotSpec& spec) {
    const bool gallery = source_.gallery;
    const size_t per_page = static_cast<size_t>(gallery ? PerPage(spec) : Samples(spec));
    const bool random = RandomOrder(spec);
    const std::string filter = spec.image_class >= 0 ? "class:" + std::to_string(spec.image_class) : std::string("all");
    const std::string key = std::to_string(rows_generation_) + "|" + filter + "|" + (random ? "r" : "f") + "|" +
                            std::to_string(per_page) + "|" + std::to_string(spec.image_page) + "|" + std::to_string(open_row_);
    if (key == picked_key_) return picked_;
    picked_key_ = key;
    rows_.filter = filter;
    rows_.sort = random ? ig::Sort::Random : ig::Sort::DatasetOrder;
    rows_.seed = kSampleSeed;
    rows_.per_page = per_page;
    rows_.page = static_cast<size_t>(std::max(0, spec.image_page));
    rows_.selected = open_row_;
    picked_ = ig::Build(rows_);
    // Past the last page (fewer images now): from the first again.
    if (picked_.shown.empty() && rows_.page > 0) {
        rows_.page = 0;
        picked_ = ig::Build(rows_);
    }
    return picked_;
}

PlotImagesView::Steps PlotImagesView::CurrentSteps() const {
    Steps s;
    const auto* live = editor_ ? editor_->GetLiveCompile() : nullptr;
    const TrainingConfiguration* config = live ? live->Config() : nullptr;
    if (!config) {
        s.message = "The graph has not compiled yet: the pictures follow its image steps once it does.";
        return s;
    }
    ir::Input in;
    in.config = config;
    for (const auto& node : editor_->GetNodes())
        if (node.type == ::gui::NodeType::Resize) in.resize_node_id = node.id;
    const ::gui::NodeEditor* editor = editor_;
    in.name_of = [editor](int id) {
        const ::gui::MLNode* node = editor->FindStep(id);
        return node ? node->name : std::string();
    };
    in.dataset = source_.input_name;
    s.view = ir::StepsView(in);
    if (!s.view.known) {
        s.message = s.view.reason.empty() ? "The graph's image steps cannot be read yet." : s.view.reason;
        return s;
    }
    s.cut = ir::CutAt(s.view, *config, source_.node_id);
    if (!s.cut.found) {
        s.message = source_.node_name + " is not one of the steps the images go through: connect it below " +
                    source_.input_name + ", before the model.";
        return s;
    }
    s.has_resize = config->image_preprocessing.resize_mode != ResizeMode::None;
    s.resize = PreparedImageSpecFrom(config->image_preprocessing);
    s.key = std::to_string(source_.node_id) + "|" + (s.has_resize ? "r" : "own") + "|" +
            ImageStepsKey(s.resize, s.cut.augmentation, s.cut.cv_steps);
    s.ready = true;
    return s;
}

void PlotImagesView::Update(const PlotSpec& spec) {
    const int frame = ImGui::GetFrameCount();
    if (frame == updated_frame_) return;
    updated_frame_ = frame;
    Collect();
    if (source_.dataset.empty()) {
        if (!shown_.empty() || !rows_.rows.empty()) {
            if (task_) AsyncTaskManager::Instance().Cancel(task_);
            task_ = 0;
            job_.reset();
            ReleasePictures();
            rows_.rows.clear();
            index_seen_ = nullptr;
            read_key_.clear();
            picked_key_.clear();
        }
        return;
    }
    ReadIndex();
    if (source_.gallery) return;
    steps_ = CurrentSteps();
    const ig::View& picked = Picked(spec);
    std::string wanted = std::to_string(source_.node_id) + "|" + std::to_string(rows_generation_);
    for (size_t i : picked.shown) wanted += "|" + std::to_string(i);
    wanted_key_ = wanted;
    // Nothing picked from the rows now (a new index, other filters): the
    // pictures shown are of rows that may no longer be there.
    if (picked.shown.empty() && wanted_key_ != read_key_ && (!shown_.empty() || task_ || job_)) {
        if (task_) AsyncTaskManager::Instance().Cancel(task_);
        task_ = 0;
        job_.reset();
        ReleasePictures();
        open_sample_ = -1;
        read_key_.clear();
    }
    if (!steps_.ready || picked.shown.empty()) return;
    // Other samples (or a new count, class or order): read them now. A graph
    // edit reads them again by itself (tweak a threshold, see the edges),
    // once the steps have kept still a moment: a running read is cancelled
    // and started again, never stacked. Only while the window shows (a
    // closed window is read when it opens).
    const double now = ImGui::GetTime();
    if (steps_.key != pending_steps_key_) {
        pending_steps_key_ = steps_.key;
        steps_changed_at_ = now;
    }
    const bool steps_settled = now - steps_changed_at_ >= kStepsSettleSeconds;
    const bool steps_changed = !read_key_.empty() && read_steps_key_ != steps_.key && steps_settled;
    if (wanted_key_ != read_key_ || refresh_ || steps_changed) {
        refresh_ = false;
        Start(steps_);
    }
}

void PlotImagesView::Start(const Steps& steps) {
    if (task_) AsyncTaskManager::Instance().Cancel(task_);
    task_ = 0;
    ReleasePictures();
    open_sample_ = -1;
    read_key_ = wanted_key_;
    read_steps_key_ = steps.key;
    pictures_read_at_ = LocalClockText("%H:%M");
    struct Sample {
        std::string path;
        int width = -1, height = -1;
    };
    std::vector<Sample> samples;
    for (size_t i : picked_.shown) {
        Shown s;
        s.row = i;
        shown_.push_back(std::move(s));
        const ig::Row& row = rows_.rows[i];
        samples.push_back({row.path, row.width, row.height});
    }
    std::vector<std::string> names;
    for (size_t r = 0; r <= steps.cut.row && r < steps.view.rows.size(); ++r) names.push_back(steps.view.rows[r].name);
    reading_text_ = "Reading " + std::to_string(samples.size()) + (samples.size() == 1 ? " image" : " images") +
                    (names.empty() ? std::string() : " through " + NameList(names)) + "...";
    auto job = std::make_shared<Job>();
    job_ = job;
    const ir::StepCut cut = steps.cut;
    const bool has_resize = steps.has_resize;
    const PreparedImageSpec resize = steps.resize;
    std::weak_ptr<int> alive = alive_;
    task_ = AsyncTaskManager::Instance().RunAsync(
        "Plot images: " + source_.node_name,
        [job, samples, cut, has_resize, resize](LambdaTask& task) {
            for (size_t i = 0; i < samples.size(); ++i) {
                if (task.ShouldStop()) return;
                const Sample& sample = samples[i];
                PreparedImageSpec own = OwnSizePreviewSpec(sample.width, sample.height, kOwnSizeLongest);
                if (own.width <= 0) own = PreparedImageSpec{kOwnSizeLongest, kOwnSizeLongest, ResizeMode::Exact};
                const PreparedImageSpec spec = has_resize ? resize : own;
                const uint32_t seed = PreviewSeedOf(sample.path);
                Job::Done done;
                done.index = i;
                if (cut.group == ir::Group::Resize) {
                    // Resize itself: the file at its own size, then at the Resize size.
                    const ImagePipelinePreview before = PreviewImagePipeline(sample.path, own, {}, {}, 0, seed);
                    const ImagePipelinePreview after = PreviewImagePipeline(sample.path, resize, {}, {}, 0, seed);
                    done.error = !before.error.empty() ? before.error : after.error;
                    done.before = before.decoded;
                    done.after.push_back(after.decoded);
                } else {
                    const ImagePipelinePreview p =
                        PreviewImagePipeline(sample.path, spec, cut.augmentation, cut.cv_steps, cut.per_batch ? kDraws : 0, seed);
                    done.error = p.error;
                    if (const PreviewPicture* before = PictureOf(p, cut.picture_before)) done.before = *before;
                    if (cut.per_batch) done.after = p.draws;
                    else if (const PreviewPicture* after = PictureOf(p, cut.picture_after)) done.after.push_back(*after);
                }
                {
                    std::lock_guard<std::mutex> lock(job->mutex);
                    job->done.push_back(std::move(done));
                }
                const size_t finished = ++job->finished;
                task.ReportProgress(static_cast<float>(finished) / static_cast<float>(samples.size()),
                                    std::to_string(finished) + " of " + std::to_string(samples.size()));
            }
        },
        nullptr,
        [this, alive, job](bool, const std::string&) {
            if (alive.expired() || job != job_) return;
            task_ = 0;
            Collect();
        },
        alive_);
}

std::vector<ui::SheetTile> PlotImagesView::Upload(const PreviewPicture& picture) {
    std::vector<ui::SheetTile> tiles;
    if (picture.rgba.empty() || picture.width <= 0 || picture.height <= 0) return tiles;
    auto& textures = TextureManager::Instance();
    const uint32_t first = textures.CreateTextureFromUint8Data(picture.rgba.data(), picture.width, picture.height, 4);
    if (first) textures_.push_back(first);
    tiles.push_back({static_cast<ImTextureID>(first), picture.first_name});
    for (const auto& tile : picture.more) {
        const uint32_t id = textures.CreateTextureFromUint8Data(tile.rgba.data(), static_cast<int>(tile.width),
                                                                static_cast<int>(tile.height), 4);
        if (id) textures_.push_back(id);
        tiles.push_back({static_cast<ImTextureID>(id), tile.name});
    }
    return tiles;
}

void PlotImagesView::Collect() {
    if (!job_) return;
    std::vector<Job::Done> done;
    {
        std::lock_guard<std::mutex> lock(job_->mutex);
        done.swap(job_->done);
    }
    for (auto& d : done) {
        if (d.index >= shown_.size()) continue;
        Shown& s = shown_[d.index];
        s.done = true;
        s.error = std::move(d.error);
        s.before = std::move(d.before);
        s.after = std::move(d.after);
        s.before_tiles = Upload(s.before);
        s.after_tiles.clear();
        for (const auto& p : s.after) s.after_tiles.push_back(Upload(p));
        // The pixels are on the GPU now; the sizes and words stay.
        s.before.rgba.clear();
        s.before.more.clear();
        for (auto& p : s.after) {
            p.rgba.clear();
            p.more.clear();
        }
    }
    if (!task_ && job_->finished.load() >= shown_.size()) job_.reset();
}

void PlotImagesView::ReleasePictures() {
    auto& textures = TextureManager::Instance();
    for (uint32_t id : textures_)
        if (id) textures.DeleteTexture(id);
    textures_.clear();
    shown_.clear();
}

void PlotImagesView::Refresh() {
    index_seen_ = nullptr;  // the list of images too
    refresh_ = true;
    if (refresh_lane) refresh_lane();
}

void PlotImagesView::Release() {
    if (!task_ && !job_ && shown_.empty() && !thumbs_ && !viewer_ && read_key_.empty()) return;
    if (task_) AsyncTaskManager::Instance().Cancel(task_);
    task_ = 0;
    job_.reset();
    ReleasePictures();
    thumbs_.reset();
    viewer_.reset();
    read_key_.clear();
    read_steps_key_.clear();
    open_sample_ = -1;
}

bool PlotImagesView::DrawHeader(PlotSpec& spec) {
    Update(spec);
    const ui::Tokens& t = ui::CurrentTokens();
    bool changed = false;
    const bool loaded = !source_.dataset.empty();
    const bool running = task_ != 0;

    // Actions at the right: Other samples (before and after), Refresh or Cancel.
    const char* other = "Other samples";
    const char* action = running ? "Cancel" : "Refresh";
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const float actions_w = ui::ButtonWidth(action, ui::ButtonSize::Small) +
                            (source_.gallery ? 0.0f : ui::ButtonWidth(other, ui::ButtonSize::Small) + gap);
    const float text_w = std::max(160.0f, ImGui::GetContentRegionAvail().x - actions_w - gap * 2.0f);

    ImGui::BeginGroup();
    ImGui::PushStyleColor(ImGuiCol_Text, !loaded ? t.warning : running ? t.running : t.success);
    ImGui::Bullet();
    ImGui::PopStyleColor();
    ImGui::SameLine();
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + text_w);
    ImGui::TextUnformatted(("Images at " + source_.node_name).c_str());
    std::string what;
    if (loaded) {
        const std::string total = Thousands(static_cast<long long>(rows_.rows.size()));
        if (source_.gallery) {
            what = total + " images";
            if (!rows_.class_names.empty()) what += kDot + std::to_string(rows_.class_names.size()) + " classes";
        } else {
            what = std::to_string(shown_.size()) + " of " + Thousands(static_cast<long long>(picked_.matching)) +
                   " images (sample)" + kDot;
            what += !steps_.ready ? std::string("steps not known")
                    : steps_.has_resize ? SizeText(steps_.resize.width, steps_.resize.height)
                                        : "own size, at most " + std::to_string(kOwnSizeLongest) + " px: the graph has no Resize";
        }
        // The time of what is shown: the pictures' read, or the list's.
        const std::string& at = source_.gallery ? index_read_at_ : pictures_read_at_;
        if (!at.empty()) what += std::string(kDot) + "read " + at;
    }
    if (!what.empty()) ImGui::TextColored(t.text_dim, "%s", what.c_str());
    ImGui::PopTextWrapPos();
    ImGui::EndGroup();

    ImGui::SameLine();
    ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(), ImGui::GetWindowContentRegionMax().x - actions_w));
    if (!source_.gallery) {
        const bool more = loaded && picked_.pages > 1;
        if (ui::SecondaryButton("Other samples##plot_images_other", more && !running,
                                running ? "Reading the samples" : "All the images are shown")) {
            spec.image_page = static_cast<int>((picked_.page + 1) % std::max<size_t>(1, picked_.pages));
            changed = true;
        }
        ImGui::SameLine();
    }
    if (running) {
        if (ui::SecondaryButton("Cancel##plot_images_cancel")) {
            AsyncTaskManager::Instance().Cancel(task_);
            task_ = 0;
            job_.reset();
        }
    } else if (ui::SecondaryButton("Refresh##plot_images_refresh")) {
        Refresh();
    }

    if (!loaded) {
        Banner("##plot_images_not_loaded", t.warning, [&]() {
            ImGui::TextUnformatted(source_.reason.c_str());
            if (source_.input_id >= 0 && open_node) {
                const std::string label = "Open " + source_.input_name + "##plot_images_open_input";
                if (ui::SecondaryButton(label.c_str())) open_node(source_.input_id);
            }
        });
    } else if (running) {
        const size_t finished =
            static_cast<size_t>(std::count_if(shown_.begin(), shown_.end(), [](const Shown& s) { return s.done; }));
        Banner("##plot_images_reading", t.running, [&]() {
            ImGui::Text("%s %zu of %zu", reading_text_.c_str(), finished, shown_.size());
        });
    } else if (!source_.gallery && !steps_.ready) {
        Banner("##plot_images_steps", t.warning, [&]() { ImGui::TextUnformatted(steps_.message.c_str()); });
    }
    return changed;
}

void PlotImagesView::DrawStrip() {
    const ui::Tokens& t = ui::CurrentTokens();
    const float gap = 4.0f;
    // The next item on this line when it fits, else on the next one.
    const auto next = [&](float width) {
        const float right = ImGui::GetWindowPos().x + ImGui::GetWindowContentRegionMax().x;
        ImGui::SameLine(0.0f, gap);
        if (ImGui::GetCursorScreenPos().x + width > right) ImGui::NewLine();
    };
    const auto arrow_then = [&]() {
        next(ImGui::CalcTextSize(kArrow).x);
        ImGui::TextColored(t.text_faint, "%s", kArrow);
    };
    ImGui::TextColored(t.text_dim, "STEPS");
    // From the data source, through each step up to the node.
    next(ui::ChipWidth(source_.input_name.c_str()));
    ui::Chip(source_.input_name.c_str(), t.text_dim);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("The images, as read from their files");
    const auto& rows = steps_.view.rows;
    for (size_t r = 0; r <= steps_.cut.row && r < rows.size(); ++r) {
        const bool plotted = r == steps_.cut.row;
        // The plotted node carries its settings ("Image Edges, Edges (Canny 80 / 150)").
        const std::string label = plotted && !rows[r].what.empty() && rows[r].what != rows[r].name
                                      ? rows[r].name + kDot + rows[r].what
                                      : rows[r].name;
        arrow_then();
        next(ui::ChipWidth(label.c_str()));
        ui::Chip(label.c_str(), plotted ? t.accent : rows[r].group == ir::Group::PerBatch ? t.warning : t.success);
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s", rows[r].what.c_str());
    }
    // After it, the steps drawn per batch: not in these pictures.
    bool any_later = false;
    for (size_t r = steps_.cut.row + 1; r < rows.size(); ++r) {
        if (rows[r].group != ir::Group::PerBatch) continue;
        if (!any_later) {
            const char* after = "after it, per batch:";
            next(ImGui::CalcTextSize(after).x);
            ImGui::TextColored(t.text_faint, "%s", after);
            any_later = true;
        }
        next(ImGui::CalcTextSize(rows[r].name.c_str()).x);
        ImGui::TextColored(t.text_faint, "%s", rows[r].name.c_str());
        if (ImGui::IsItemHovered()) ImGui::SetTooltip("Random each batch: not part of this node's output");
    }
}

std::vector<PlotImagesView::Shot> PlotImagesView::AfterShots(const Shown& s) {
    std::vector<Shot> shots;
    for (size_t a = 0; a < s.after_tiles.size() && a < s.after.size(); ++a) {
        const auto& tiles = s.after_tiles[a];
        const PreviewPicture& p = s.after[a];
        for (const auto& tile : tiles) {
            Shot shot;
            shot.texture = tile.texture;
            // "after · Draw 2 · R, G, B": the draw (a per-batch step), then the channels.
            shot.label = "after";
            if (s.after.size() > 1 && !p.title.empty()) shot.label += kDot + p.title;
            if (tiles.size() > 1 && !tile.name.empty()) shot.label += kDot + tile.name;
            shot.width = p.width;
            shot.height = p.height;
            shots.push_back(std::move(shot));
        }
    }
    return shots;
}

void PlotImagesView::DrawPairs(const PlotSpec& spec) {
    const ui::Tokens& t = ui::CurrentTokens();
    const ImGuiStyle& style = ImGui::GetStyle();
    const float size = static_cast<float>(PictureSize(spec));
    const float pad = style.WindowPadding.x;
    const float gap = style.ItemSpacing.x;
    const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    float last_right = -1.0f;
    for (size_t k = 0; k < shown_.size(); ++k) {
        const Shown& s = shown_[k];
        if (s.row >= rows_.rows.size()) continue;  // read from rows replaced since
        const ig::Row& row = rows_.rows[s.row];
        const std::vector<Shot> after = AfterShots(s);
        const size_t pictures = 1 + std::max<size_t>(1, after.size());
        const float avail = ImGui::GetContentRegionAvail().x;
        // Before, an arrow, then what the node makes.
        const float arrow_w = ImGui::CalcTextSize(kArrow).x + gap;
        const float box = std::max(32.0f, std::min(size, (avail - pad * 2.0f - arrow_w - gap * static_cast<float>(pictures - 1)) /
                                                             static_cast<float>(pictures)));
        const float card_w = pad * 2.0f + arrow_w + box * static_cast<float>(pictures) + gap * static_cast<float>(pictures - 1);
        if (last_right >= 0.0f && last_right + gap + card_w <= right) ImGui::SameLine(0.0f, gap);

        ImGui::PushID(row.path.c_str());
        ImGui::PushStyleColor(ImGuiCol_ChildBg, t.bg_panel);
        ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, t.rounding_card);
        ImGui::BeginChild("##pair", ImVec2(card_w, 0), ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding,
                          ImGuiWindowFlags_NoScrollbar);
        bool open = false;
        ImGui::BeginGroup();
        const ImTextureID before = s.before_tiles.empty() ? ImTextureID() : s.before_tiles.front().texture;
        open |= Picture("##before", before, s.before.width, s.before.height, box);
        // More channels than a picture shows (an edge map kept beside the
        // colours): the caption says so, the hover shows each.
        std::string before_label = "before";
        if (s.before_tiles.size() > 1) {
            ui::SheetTooltip(s.before_tiles, s.before.width > 0 ? static_cast<float>(s.before.height) / s.before.width : 1.0f);
            before_label += kDot + s.before_tiles.front().name + " and " + std::to_string(s.before_tiles.size() - 1) +
                            " more (hover)";
        }
        Caption(before_label, box, t.text_dim);
        ImGui::EndGroup();
        {
            ImGui::SameLine(0.0f, gap);
            const float y = ImGui::GetCursorPosY();
            ImGui::SetCursorPosY(y + (box - ImGui::GetTextLineHeight()) * 0.5f);
            ImGui::TextColored(t.text_faint, "%s", kArrow);
            ImGui::SameLine(0.0f, 0.0f);
            ImGui::SetCursorPosY(y);
        }
        if (after.empty()) {
            ImGui::SameLine(0.0f, gap * 0.5f);
            ImGui::BeginGroup();
            Picture("##after_wait", ImTextureID(), 0, 0, box);
            Caption(s.done ? "No picture" : task_ ? "Reading..." : "Not read: Refresh", box, t.text_faint);
            ImGui::EndGroup();
        }
        for (size_t a = 0; a < after.size(); ++a) {
            ImGui::SameLine(0.0f, a == 0 ? gap * 0.5f : gap);
            ImGui::BeginGroup();
            ImGui::PushID(static_cast<int>(a));
            open |= Picture("##after", after[a].texture, after[a].width, after[a].height, box);
            ImGui::PopID();
            Caption(after[a].label, box, t.text_dim);
            ImGui::EndGroup();
        }
        // What the sample is: its class, file and size on disk.
        const std::string tag = row.label >= 0 && static_cast<size_t>(row.label) < rows_.class_names.size()
                                    ? rows_.class_names[static_cast<size_t>(row.label)] + kDot
                                    : std::string();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted((tag + row.file).c_str());
        ImGui::TextColored(t.text_dim, "%s", SizeText(row.width, row.height).c_str());
        if (!s.error.empty()) ImGui::TextColored(t.caution, "%s", s.error.c_str());
        ImGui::PopTextWrapPos();
        ImGui::EndChild();
        ImGui::PopStyleVar();
        ImGui::PopStyleColor();
        ImGui::PopID();
        last_right = ImGui::GetItemRectMax().x;
        if (open) open_sample_ = static_cast<long long>(k);
    }
}

void PlotImagesView::DrawPairDetail(const PlotSpec& spec) {
    (void)spec;
    const ui::Tokens& t = ui::CurrentTokens();
    if (open_sample_ < 0 || static_cast<size_t>(open_sample_) >= shown_.size()) {
        open_sample_ = -1;
        return;
    }
    const size_t k = static_cast<size_t>(open_sample_);
    if (ui::SecondaryButton("Close##pair_close")) {
        open_sample_ = -1;
        return;
    }
    ImGui::SameLine();
    if (ui::SecondaryButton("Previous##pair_previous", k > 0, "This is the first sample")) --open_sample_;
    ImGui::SameLine();
    if (ui::SecondaryButton("Next##pair_next", k + 1 < shown_.size(), "This is the last sample")) ++open_sample_;
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "%zu of %zu", k + 1, shown_.size());

    const Shown& s = shown_[std::min(static_cast<size_t>(open_sample_), shown_.size() - 1)];
    if (s.row >= rows_.rows.size()) {  // read from rows replaced since
        open_sample_ = -1;
        return;
    }
    const ig::Row& row = rows_.rows[s.row];
    std::vector<Shot> pictures;
    if (s.before_tiles.size() > 1) {  // each of its channels, as the after pictures show theirs
        for (const auto& tile : s.before_tiles)
            pictures.push_back({tile.texture, "before" + std::string(kDot) + tile.name, s.before.width, s.before.height});
    } else {
        pictures.push_back({s.before_tiles.empty() ? ImTextureID() : s.before_tiles.front().texture, "before",
                            s.before.width, s.before.height});
    }
    for (auto& shot : AfterShots(s)) pictures.push_back(std::move(shot));
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    // Full size, as large as the area allows, all on one line.
    const float n = static_cast<float>(pictures.size());
    const float box = std::max(48.0f, std::min({(avail.x - gap * (n - 1.0f)) / n, avail.y * 0.6f, 512.0f}));
    for (size_t p = 0; p < pictures.size(); ++p) {
        if (p > 0) ImGui::SameLine(0.0f, gap);
        ImGui::BeginGroup();
        ImGui::PushID(static_cast<int>(p));
        Picture("##big", pictures[p].texture, pictures[p].width, pictures[p].height, box);
        ImGui::PopID();
        Caption(pictures[p].label, box, t.text_dim);
        ImGui::EndGroup();
    }
    std::vector<ui::KeyValue> facts;
    facts.push_back({"File", row.file});
    if (row.label >= 0 && static_cast<size_t>(row.label) < rows_.class_names.size())
        facts.push_back({"Class", rows_.class_names[static_cast<size_t>(row.label)]});
    facts.push_back({"Original size", SizeText(row.width, row.height)});
    facts.push_back({"Before", s.before.title + (s.before.detail.empty() ? std::string() : kDot + s.before.detail)});
    for (const auto& p : s.after) facts.push_back({p.title, p.detail});
    facts.push_back({"Problem", s.error});
    facts.push_back({"Path", row.path});
    ImGui::Spacing();
    ui::FactsTable("##pair_facts", facts);
}

bool PlotImagesView::DrawGallery(PlotSpec& spec) {
    const ui::Tokens& t = ui::CurrentTokens();
    bool changed = false;
    if (!thumbs_) thumbs_ = std::make_unique<::gui::ImageThumbnails>(kThumbSize, kThumbCapacity);
    thumbs_->Pump();
    const ig::View& view = Picked(spec);
    if (open_row_ >= 0) {
        DrawGalleryDetail();
        return changed;
    }
    // The pager: "1 to 24 of 25,000" with Previous and Next.
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "%s", view.showing.c_str());
    ImGui::SameLine();
    if (ui::SecondaryButton("Previous##gallery_previous", view.has_previous, "This is the first page")) {
        spec.image_page = static_cast<int>(view.page) - 1;
        changed = true;
    }
    ImGui::SameLine();
    if (ui::SecondaryButton("Next##gallery_next", view.has_next, "This is the last page")) {
        spec.image_page = static_cast<int>(view.page) + 1;
        changed = true;
    }
    if (view.shown.empty()) {
        ui::EmptyState(ICON_FA_IMAGES, "No images", "No image matches the class chosen.");
        return changed;
    }
    const float tile = static_cast<float>(TileSize(spec));
    const float gap = ImGui::GetStyle().ItemSpacing.x;
    const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    ImGui::BeginChild("##gallery_tiles", ImVec2(0, 0));
    for (size_t k = 0; k < view.shown.size(); ++k) {
        const size_t i = view.shown[k];
        const ig::Row& row = rows_.rows[i];
        if (k > 0 && ImGui::GetItemRectMax().x + gap + tile <= right) ImGui::SameLine(0.0f, gap);
        ImGui::PushID(row.path.c_str());
        const std::string tooltip = row.file + "\n" + (k < view.sizes.size() ? view.sizes[k] : std::string());
        ::gui::ThumbnailText text;
        text.tag = k < view.tags.size() ? &view.tags[k] : nullptr;
        text.tooltip = &tooltip;
        if (::gui::ThumbnailTile(*thumbs_, row, tile, true, text, false)) open_row_ = static_cast<long long>(i);
        ImGui::PopID();
    }
    ImGui::EndChild();
    return changed;
}

void PlotImagesView::DrawGalleryDetail() {
    const ui::Tokens& t = ui::CurrentTokens();
    const ig::View& view = picked_;
    if (view.selected < 0) {
        open_row_ = -1;
        return;
    }
    if (ui::SecondaryButton("Close##gallery_close")) {
        open_row_ = -1;
        return;
    }
    ImGui::SameLine();
    if (ui::SecondaryButton("Previous##gallery_image_previous", view.previous >= 0, "This is the first image"))
        open_row_ = view.previous;
    ImGui::SameLine();
    if (ui::SecondaryButton("Next##gallery_image_next", view.next >= 0, "This is the last image")) open_row_ = view.next;
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "%s", view.position.c_str());
    const ig::Row& row = rows_.rows[static_cast<size_t>(view.selected)];
    if (!viewer_) viewer_ = std::make_unique<ImageViewerView>();
    viewer_->Render(row.path, view.detail, ImageViewerView::ModelPicture(), 0.0f, {});
}

bool PlotImagesView::DrawCentre(PlotSpec& spec) {
    Update(spec);
    if (source_.dataset.empty()) {
        ui::EmptyState(ICON_FA_IMAGES, "Images not loaded", source_.reason.c_str());
        return false;
    }
    if (source_.gallery) return DrawGallery(spec);
    if (!steps_.ready) {
        ui::EmptyState(ICON_FA_IMAGES, "No pictures yet", steps_.message.c_str());
        return false;
    }
    if (open_sample_ >= 0) {
        DrawPairDetail(spec);
        return false;
    }
    DrawStrip();
    ImGui::Spacing();
    if (shown_.empty()) {
        ui::EmptyState(ICON_FA_IMAGES, "No images", "No image matches the class chosen.");
        return false;
    }
    ImGui::BeginChild("##pairs", ImVec2(0, 0));
    DrawPairs(spec);
    ImGui::EndChild();
    return false;
}

std::string PlotImagesView::PythonScript() const {
    std::vector<std::string> paths, captions;
    for (size_t i : picked_.shown) {
        const ig::Row& row = rows_.rows[i];
        paths.push_back(row.path);
        const std::string tag = row.label >= 0 && static_cast<size_t>(row.label) < rows_.class_names.size()
                                    ? rows_.class_names[static_cast<size_t>(row.label)] + kDot
                                    : std::string();
        captions.push_back(tag + row.file);
    }
    return plotscript::ImageGridScript("Images at " + source_.node_name, paths, captions);
}

bool PlotImagesView::DrawSettings(PlotSpec& spec) {
    Update(spec);
    const ui::Tokens& t = ui::CurrentTokens();
    const float w = ImGui::GetContentRegionAvail().x;
    bool changed = false;
    const auto label = [](const char* text) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(text);
        ImGui::SameLine(110.0f);
    };
    ImGui::TextColored(t.text_dim, "IMAGES");
    if (source_.gallery) {
        int per_page = PerPage(spec);
        label("Per page");
        if (ui::NumberField("##images_per_page", &per_page, kImagePerPageMin, kImagePerPageMax, 4, 60.0f, "Images a page")) {
            spec.image_per_page = per_page;
            spec.image_page = 0;
            changed = true;
        }
        int tile = TileSize(spec);
        label("Size (px)");
        if (ui::NumberField("##images_tile", &tile, kImageTileMin, kImageTileMax, 8, 60.0f, "A picture's side")) {
            spec.image_tile = tile;
            changed = true;
        }
    } else {
        int samples = Samples(spec);
        label("Images");
        if (ui::NumberField("##images_samples", &samples, kImageSamplesMin, kImageSamplesMax, 1, 60.0f, "Samples shown")) {
            spec.image_samples = samples;
            spec.image_page = 0;
            changed = true;
        }
        int size = PictureSize(spec);
        label("Size (px)");
        if (ui::NumberField("##images_size", &size, kImageSizeMin, kImageSizeMax, 16, 60.0f, "A picture's longest side")) {
            spec.image_size = size;
            changed = true;
        }
    }

    // Which images: in file order or a seeded shuffle.
    ImGui::Spacing();
    ImGui::TextColored(t.text_dim, "Which");
    static const char* const kOrder[] = {"In file order", "Random"};
    int order = RandomOrder(spec) ? 1 : 0;
    if (ui::SegmentedControl("##images_order", kOrder, 2, &order, w)) {
        spec.image_order = order == 1 ? PlotSpec::ImageOrder::Random : PlotSpec::ImageOrder::FileOrder;
        spec.image_page = 0;
        changed = true;
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("Random is seeded: the same images each time, and Other samples moves on.");

    // Class: All, then each class with its count.
    ImGui::Spacing();
    ImGui::TextColored(t.text_dim, "Class");
    const float right = ImGui::GetCursorScreenPos().x + w;
    bool first = true;
    for (const auto& chip : picked_.chips) {
        if (chip.key != "all" && chip.key.rfind("class:", 0) != 0) continue;
        const int cls = chip.key == "all" ? -1 : std::atoi(chip.key.c_str() + 6);
        const float chip_w = ui::FilterChipWidth(chip.label.c_str(), chip.count_text.c_str());
        if (!first && ImGui::GetItemRectMax().x + ImGui::GetStyle().ItemSpacing.x + chip_w <= right) ImGui::SameLine();
        first = false;
        if (ui::FilterChip(("##class_" + chip.key).c_str(), chip.label.c_str(), chip.count_text.c_str(), spec.image_class == cls) &&
            spec.image_class != cls) {
            spec.image_class = cls;
            spec.image_page = 0;
            open_row_ = -1;
            changed = true;
        }
    }
    if (first) ImGui::TextColored(t.text_faint, "Classes show once the images are loaded.");

    // Links: the list as a table, Data Studio, Python.
    ImGui::Spacing();
    ImGui::Spacing();
    const bool loaded = !source_.dataset.empty();
    if (ui::LinkButton("File list (table)")) {
        spec.image_file_list = true;
        changed = true;
    }
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("The images' list (path, class, size) as a table, with every table plot.");
    const char* studio = source_.gallery ? "Open in Data Studio \xE2\x80\xBA Explore \xE2\x80\xBA Images"
                                         : "Open in Data Studio \xE2\x80\xBA Prepare";
    if (ui::LinkButton(studio, loaded && open_data_studio)) open_data_studio(source_.dataset, !source_.gallery);
    if (!loaded && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ImGui::SetTooltip("%s", source_.reason.c_str());
    ImGui::Spacing();
    if (ui::SecondaryButton("Plot with Python (copy script)", loaded && !picked_.shown.empty(), "No images to write",
                            ui::ButtonSize::Small, w)) {
        const std::string script = PythonScript();
        ImGui::SetClipboardText(script.c_str());
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("A matplotlib script of the images shown, as they are on disk (the graph's steps are not in it).");
    return changed;
}

}  // namespace cyxwiz::plot
