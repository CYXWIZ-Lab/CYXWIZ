#include "sound_recipe.h"

#include "../icons.h"
#include "../node_editor.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../../core/async_task_manager.h"
#include "../../core/graph_sounds.h"
#include "../../core/live_graph_compile.h"
#include "../../core/path_text.h"
#include "../../core/sound_index_service.h"

#include <cyxwiz/device.h>

#include <algorithm>

namespace cyxwiz {

namespace {

namespace sr = sound_recipe;
using ::gui::NodeType;

constexpr size_t kKeptPreviews = 8;
constexpr size_t kKeptBytes = size_t{64} << 20;

}  // namespace

SoundRecipe::~SoundRecipe() {
    Leave();
    if (task_) AsyncTaskManager::Instance().Cancel(task_);
}

void SoundRecipe::Leave() {
    if (playing_.empty()) return;
    if (player_ && player_->Playing(playing_)) player_->Stop();
    playing_.clear();
}

void SoundRecipe::Restart() {
    Leave();
    row_ = -1;
    asked_.clear();
}

bool SoundRecipe::Shows(const ::gui::NodeEditor& editor, const TrainingConfiguration* config) const {
    return sr::IsSoundGraph(editor.GetNodes(), config) || (show_table_ && config && !TableColumn(*config).empty());
}

std::string SoundRecipe::TableColumn(const TrainingConfiguration& config) const {
    return config.loader_pins.sounds.empty() ? std::string() : SoundColumnToShow(config, SoundColumnOf(config.loader_pins.set_name));
}

std::shared_ptr<const recipe::Steps> SoundRecipe::Steps(const ::gui::NodeEditor& editor, const TrainingConfiguration* config) {
    sr::Input in;
    in.config = config;
    in.nodes = &editor.GetNodes();
    in.links = &editor.GetLinks();
    step_ids_.clear();
    through_.clear();
    augmentation_ = feature_ = normalize_ = -1;
    audio_ = nullptr;
    if (!config) return sr::StepsOf(in);
    const std::string column = TableColumn(*config);
    const GraphSounds behind = column.empty() ? GraphSounds{} : SoundsOfGraph(*config, config->loader_pins.set_name, column);
    dataset_ = column.empty() ? config->dataset_name : config->loader_pins.set_name;
    audio_ = behind.features ? behind.features : &config->audio_preprocessing;
    in.dataset = column.empty() ? dataset_ : "The column '" + column + "' of " + dataset_;
    in.pin = behind.pin;
    serial_ = editor.GetLiveCompile()->ResultSerial();
    const AudioPreprocessingConfig& audio = *audio_;
    if (audio.voice_activity)
        if (const auto entry = RecordingsOf(dataset_); entry && entry->manifest)
            in.activity = KnownVoiceActivity(entry->manifest->fingerprint, entry->target_sr, *audio.voice_activity);
    const auto steps = sr::RecordingStepNodes(*in.nodes, *in.links, config->loader_pins.SoundsOf(in.pin));
    for (const ::gui::MLNode* step : steps) {
        step_ids_.push_back(step->id);
        through_.push_back(sr::ThroughStep(audio, steps, step->id));
    }
    if (audio.has_feature_node) feature_ = audio.feature_node_id;
    if (config->preprocessing.has_normalization && (in.pin.empty() || behind.scaled)) normalize_ = config->preprocessing.norm_node_id;
    if (audio.has_augmentation)
        for (const auto& node : *in.nodes)
            if (node.type == NodeType::AudioAugmentation && augmentation_ < 0) augmentation_ = node.id;
    return sr::StepsOf(in);
}

void SoundRecipe::Pick(size_t row) {
    if (row_ == static_cast<long long>(row)) return;
    Leave();
    row_ = static_cast<long long>(row);
}

void SoundRecipe::NextSample() {
    if (!index_ || index_->Count() == 0) return;
    for (size_t step = 1; step <= index_->Count(); ++step) {
        const size_t row = (static_cast<size_t>(std::max(0LL, row_)) + step) % index_->Count();
        if (index_->facts[row].error.empty() && index_->facts[row].frames > 0) return Pick(row);
    }
}

std::string SoundRecipe::SampleText() const {
    if (!index_ || row_ < 0) return {};
    const auto row = static_cast<size_t>(row_);
    return (task_ ? "Making the sounds of " : "Sample ") + std::string(index_->File(row));
}

void SoundRecipe::Refresh(const TrainingConfiguration& config) {
    auto index = GetSoundIndex(dataset_);
    if (index && index->column != TableColumn(config)) index = nullptr;  // of another column, which the graph does not read
    if (index != index_) {
        Leave();
        index_ = std::move(index);
        picks_ = index_ ? sr::PicksOf(*index_) : std::vector<sr::Pick>();
        row_ = -1;
        kept_.clear();
    }
    if (!index_ || index_->Count() == 0) {
        Shown(nullptr);
        key_.clear();
        asked_.clear();
        return;
    }
    if (row_ < 0) row_ = picks_.empty() ? 0 : static_cast<long long>(picks_.front().row);
    const std::string asked = std::to_string(serial_) + "|" + std::to_string(row_);
    if (asked == asked_) return;
    auto entry = RecordingsOf(dataset_);
    if (!entry || !audio_ || entry->manifest != index_->manifest) return;  // loaded again: the index follows
    asked_ = asked;
    ids_ = step_ids_;
    const auto row = static_cast<size_t>(row_);
    left_out_ = std::find(config.excluded_files.begin(), config.excluded_files.end(), entry->manifest->rows[row].path) !=
                config.excluded_files.end();

    SoundRecipeRequest request;
    request.entry = std::move(*entry);
    request.config = *audio_;
    request.through = through_;
    request.row = row;
    std::string key = SoundRecipeKey(request);
    if (key == key_) return;
    Leave();
    key_ = std::move(key);
    if (task_) AsyncTaskManager::Instance().Cancel(std::exchange(task_, 0));
    wanted_.reset();  // what it still brings is another sample's
    const auto kept = std::find_if(kept_.begin(), kept_.end(), [this](const auto& one) { return one.first == key_; });
    if (kept != kept_.end()) return Shown(kept->second);
    Shown(nullptr);
    auto made = std::make_shared<SoundRecipePreview>();
    made->original.sound.error = made->heard.sound.error = "It was not computed.";
    wanted_ = std::make_shared<int>();
    task_ = AsyncTaskManager::Instance().RunAsync(
        "Recipe sounds",
        [request = std::move(request), made](LambdaTask&) {
            Device::ActivateProcessDeviceOnThisThread();
            *made = PreviewSoundRecipe(request);
        },
        nullptr,
        [this, made, wanted = key_](bool, const std::string&) {
            task_ = 0;
            kept_.emplace_front(wanted, made);
            size_t bytes = 0, keep = 0;
            for (const auto& [name, preview] : kept_) {
                bytes += preview->Bytes();
                if (keep > 0 && (keep == kKeptPreviews || bytes > kKeptBytes)) break;
                ++keep;
            }
            kept_.resize(keep);
            Shown(made);
        },
        wanted_);
}

void SoundRecipe::Shown(Preview preview) {
    if (!preview && !preview_) return;
    preview_ = std::move(preview);
    features_view_.MelChanged();
    draw_views_.clear();
    why_.clear();
    if (!preview_) return;
    for (size_t d = 0; d < preview_->draws.size(); ++d) draw_views_.push_back(std::make_unique<SoundView>());
    if (index_ && row_ >= 0)
        why_ = sr::WhyText(*index_, static_cast<size_t>(row_), through_.empty() ? AudioPreprocessingConfig() : through_.back(),
                           preview_->heard.sound.Seconds());
}

const HeardClip* SoundRecipe::HeardAfter(int node_id) const {
    const auto step = std::find(ids_.begin(), ids_.end(), node_id);
    const auto at = static_cast<size_t>(step - ids_.begin());
    return preview_ && at < preview_->after.size() ? &preview_->after[at] : nullptr;
}

const clip::Sound* SoundRecipe::SoundOf(int node_id) const {
    if (!preview_ || node_id == feature_ || node_id == normalize_) return nullptr;
    if (node_id == augmentation_) return preview_->draws.empty() ? nullptr : &preview_->draws.front().sound;
    const HeardClip* heard = HeardAfter(node_id);
    return heard ? &heard->sound : &preview_->original.sound;  // a filter changes no sound
}

void SoundRecipe::Wave(const clip::Sound& sound, const ImVec2& at, const ImVec2& size, const ImVec4& colour, float peak,
                       const std::string& id) const {
    const ui::Tokens& t = ui::CurrentTokens();
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(at, ImVec2(at.x + size.x, at.y + size.y), ui::ToU32(t.plot_bg), 4.0f);
    const float middle = at.y + size.y * 0.5f;
    const WaveformPeaks columns = FitPeaks(sound.peaks, static_cast<size_t>(std::max(1.0f, size.x / 2.0f)));
    if (!columns.low.empty() && peak > 0.0f) {
        const float scale = (size.y * 0.5f - 3.0f) / peak, step = size.x / static_cast<float>(columns.low.size());
        const ImU32 ink = ui::ToU32(colour);
        for (size_t c = 0; c < columns.low.size(); ++c) {
            const float x = at.x + step * static_cast<float>(c);
            const float top = middle - columns.high[c] * scale, bottom = middle - columns.low[c] * scale;
            draw->AddRectFilled(ImVec2(x, top), ImVec2(x + std::max(1.0f, step - 0.5f), std::max(bottom, top + 1.0f)), ink);
        }
    }
    if (player_ && player_->Playing(id) && sound.Seconds() > 0.0) {
        const float x = at.x + size.x * static_cast<float>(std::min(1.0, player_->Position() / sound.Seconds()));
        draw->AddRectFilled(ImVec2(x - 1.0f, at.y), ImVec2(x + 1.0f, at.y + size.y), ui::ToU32(t.accent));
    }
}

void SoundRecipe::Play(const std::string& id, const clip::Sound& sound) {
    const bool playing = player_ && player_->Playing(id);
    ImGui::PushID(id.c_str());
    if (ui::GhostButton(playing ? ICON_FA_STOP "##play" : ICON_FA_PLAY "##play", player_ && sound.error.empty() && sound.samples,
                        "There is no sound to play")) {
        if (playing) {
            player_->Stop();
        } else {
            player_->Play(sound.samples, sound.sample_rate, id, 0.0);
            playing_ = id;
        }
    }
    ImGui::PopID();
}

void SoundRecipe::Picture(const recipe::Row& row) {
    const ui::Tokens& t = ui::CurrentTokens();
    const ImVec2 at = ImGui::GetCursorScreenPos(), size = PictureSize();
    const clip::Sound* sound = SoundOf(row.node_id);
    if (preview_ && (row.node_id == feature_ || row.node_id == normalize_) && preview_->features.width > 0) {
        // What it makes of the recording the steps leave.
        ImGui::BeginChild(row.node_id == feature_ ? "##features" : "##normalized", size, ImGuiChildFlags_None,
                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoInputs);
        features_view_.MelImage(preview_->features, size.y, preview_->original_share, 1.0f);
        ImGui::EndChild();
        return;
    }
    ImGui::Dummy(size);
    if (sound && sound->error.empty()) {
        // At its true level: a quiet recording looks quiet.
        const bool changed = HeardAfter(row.node_id) || row.node_id == augmentation_;
        Wave(*sound, at, size, changed ? t.series[1] : t.text_faint, 1.0f, Id(std::to_string(row.node_id)));
    } else {
        ImGui::GetWindowDrawList()->AddRectFilled(at, ImVec2(at.x + size.x, at.y + size.y), ui::ToU32(t.plot_bg), 4.0f);
    }
}

void SoundRecipe::More(const recipe::Row& row, float right, float indent) {
    if (!preview_) return;
    const ui::Tokens& t = ui::CurrentTokens();
    if (const clip::Sound* sound = SoundOf(row.node_id)) {
        ImGui::SameLine();
        Play(Id(std::to_string(row.node_id)), *sound);
    }
    if (const HeardClip* step = HeardAfter(row.node_id)) {
        const HeardClip& heard = *step;
        ImGui::Indent(indent);
        ImGui::PushTextWrapPos(right);
        ImGui::TextColored(heard.sound.error.empty() ? t.text_faint : t.caution, "%s",
                           heard.sound.error.empty() ? heard.what.c_str() : heard.sound.error.c_str());
        ImGui::PopTextWrapPos();
        ImGui::Unindent(indent);
    }
    if (row.node_id != augmentation_) return;
    ImGui::Indent(indent);
    if (!preview_->draws_error.empty()) {
        ImGui::PushTextWrapPos(right);
        ImGui::TextColored(t.caution, "%s", preview_->draws_error.c_str());
        ImGui::PopTextWrapPos();
    }
    // The recording as each of some batches gets it, and the features of it.
    const ImVec2 size = PictureSize();
    const float each = size.x + ImGui::GetStyle().ItemSpacing.x + ui::ButtonWidth(ICON_FA_PLAY, ui::ButtonSize::Small);
    for (size_t d = 0; d < preview_->draws.size(); ++d) {
        const SoundRecipePreview::Draw& draw = preview_->draws[d];
        if (d > 0) {
            ImGui::SameLine(0.0f, 14.0f);
            if (ImGui::GetCursorPosX() + each > right) ImGui::NewLine();
        }
        ImGui::PushID(static_cast<int>(d));
        ImGui::BeginGroup();
        const std::string id = Id("draw" + std::to_string(d));
        const ImVec2 at = ImGui::GetCursorScreenPos();
        ImGui::Dummy(ImVec2(size.x, size.y * 0.7f));
        Wave(draw.sound, at, ImVec2(size.x, size.y * 0.7f), t.series[1], 1.0f, id);
        ImGui::SameLine();
        Play(id, draw.sound);
        if (draw.features.width > 0) {
            ImGui::BeginChild("##draw_features", ImVec2(size.x, size.y), ImGuiChildFlags_None,
                              ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoInputs);
            draw_views_[d]->MelImage(draw.features, size.y);
            ImGui::EndChild();
        }
        ImGui::EndGroup();
        ImGui::PopID();
    }
    ImGui::Unindent(indent);
}

// One of the two sounds: its name, Play, its length and level, and its wave,
// as wide as it is long beside the other.
void SoundRecipe::Side(const char* title, const HeardClip& heard, const std::string& what, const ImVec4& colour, double longest,
                       float peak) {
    const ui::Tokens& t = ui::CurrentTokens();
    const clip::Sound& sound = heard.sound;
    ImGui::TextColored(t.text_bright, "%s", title);
    if (!sound.error.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.caution, "%s", sound.error.c_str());
        ImGui::PopTextWrapPos();
        return;
    }
    const std::string id = Id(what);
    Play(id, sound);
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "%s", sr::LengthAndLevel(sound.Seconds(), heard.rms).c_str());
    const float room = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const float width = longest > 0.0 ? std::max(8.0f, room * static_cast<float>(sound.Seconds() / longest)) : room;
    const ImVec2 at = ImGui::GetCursorScreenPos(), size(width, 56.0f);
    ImGui::Dummy(size);
    Wave(sound, at, size, colour, peak, id);
}

void SoundRecipe::RenderSide() {
    const ui::Tokens& t = ui::CurrentTokens();
    if (!index_ || row_ < 0) return;
    ui::BeginCard("recipe_listen");
    ui::CardTitle("Hear the difference");
    for (size_t i = 0; i < picks_.size(); ++i) {
        const sr::Pick& pick = picks_[i];
        if (i > 0) {
            ImGui::SameLine();
            if (ImGui::GetContentRegionAvail().x < ui::FilterChipWidth(pick.label.c_str(), "")) ImGui::NewLine();
        }
        if (ui::FilterChip(("##pick" + std::to_string(i)).c_str(), pick.label.c_str(), "", static_cast<long long>(pick.row) == row_))
            Pick(pick.row);
        ui::Tooltip(std::string(index_->File(pick.row)).c_str());
    }
    if (left_out_) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.caution, "The graph leaves this one out: no part has it.");
        ImGui::PopTextWrapPos();
    }
    if (!preview_) {
        ImGui::TextColored(t.text_dim, "Making the sounds...");
        ui::EndCard();
        return;
    }
    const clip::Sound &before = preview_->original.sound, &after = preview_->heard.sound;
    const double longest = std::max(before.Seconds(), after.Seconds());
    const float peak = std::max({before.peaks.peak, after.peaks.peak, 1e-6f});
    Side("As it is", preview_->original, "original", t.text_faint, longest, peak);
    ImGui::Spacing();
    Side("As the model hears it", preview_->heard, "heard", t.series[1], longest, peak);
    if (preview_->features.width > 0) {
        ImGui::Spacing();
        ImGui::TextColored(t.text_bright, "Its features, before and after");
        const float gap = 8.0f, room = std::max(20.0f, ImGui::GetContentRegionAvail().x - gap);
        const float share = std::clamp(preview_->original_share, 0.05f, 0.95f);
        for (const bool made : {false, true}) {
            if (made) ImGui::SameLine(0.0f, gap);
            ImGui::BeginChild(made ? "##made" : "##before", ImVec2(room * (made ? 1.0f - share : share), 72.0f), ImGuiChildFlags_None,
                              ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoInputs);
            features_view_.MelImage(preview_->features, 72.0f, made ? preview_->original_share : 0.0f,
                                    made ? 1.0f : preview_->original_share);
            ImGui::EndChild();
        }
    } else if (!preview_->features_error.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.caution, "%s", preview_->features_error.c_str());
        ImGui::PopTextWrapPos();
    }
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(why_.c_str());
    ImGui::PopTextWrapPos();
    ui::EndCard();
}

}  // namespace cyxwiz
