#include "sound_profile_view.h"

#include "explore_plots.h"
#include "samples_view.h"  // RenderIndexWaiting
#include "../icons.h"
#include "../ui_buttons.h"
#include "../ui_fonts.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../../core/async_task_manager.h"
#include "../../core/audio_features.h"
#include "../../core/data_registry.h"
#include "../../core/graph_sounds.h"
#include "../../core/live_graph_compile.h"
#include "../../core/media_row_filter.h"
#include "../../core/sample_parts.h"
#include "../../core/sound_feature_stats.h"
#include "../../core/sound_gallery_presentation.h"
#include "../../core/sound_index_service.h"

#include <cyxwiz/device.h>
#include <imgui.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <utility>
#include <vector>

namespace cyxwiz {

namespace {

namespace sp = sound_profile;

void Chart(const char* id, const char* title, const char* unit, const sp::Histogram& h, double mark, const char* caption) {
    ui::BeginCard(id);
    ui::CardTitle(title, unit);
    if (h.counts.empty()) ImGui::TextColored(ui::CurrentTokens().text_dim, "No recording to measure.");
    else explore_plot::Bars(h.counts, h.lo, h.hi, ImGui::GetContentRegionAvail().x, 90.0f, mark, caption);
    ui::EndCard();
}

// As many equal columns as the width holds.
void Columns(const char* id, float narrowest, std::initializer_list<std::function<void()>> cells) {
    const int columns = std::clamp(static_cast<int>(ImGui::GetContentRegionAvail().x / narrowest), 1, static_cast<int>(cells.size()));
    if (!ImGui::BeginTable(id, columns, ImGuiTableFlags_SizingStretchSame)) return;
    for (const auto& cell : cells) {
        ImGui::TableNextColumn();
        cell();
    }
    ImGui::EndTable();
}

}  // namespace

SoundProfileView::~SoundProfileView() {
    if (sets_task_) AsyncTaskManager::Instance().Cancel(sets_task_);
    if (stats_task_) AsyncTaskManager::Instance().Cancel(stats_task_);
}

void SoundProfileView::SetDataset(const std::string& dataset) {
    if (dataset == dataset_) return;
    dataset_ = dataset;
    if (sets_task_) AsyncTaskManager::Instance().Cancel(std::exchange(sets_task_, 0));
    if (stats_task_) AsyncTaskManager::Instance().Cancel(std::exchange(stats_task_, 0));
    alive_ = std::make_shared<int>(0);  // what those tasks bring is of the other set
    compile_seen_ = 0;
    graph_key_.clear();
    measured_key_.clear();
    input_ = {};
    Rebuild();
}

// What the graph makes of the recordings: its features and its split.
std::string SoundProfileView::GraphKey() const {
    const TrainingConfiguration* config = live_compile_ ? live_compile_->Config() : nullptr;
    if (!input_.features.any) return "none";
    if (!config) return graph_key_.empty() ? "none" : graph_key_;  // it does not compile now: as it was
    const auto entry = RecordingsOf(dataset_);
    const AudioPreprocessingConfig* features = SoundsOfGraph(*config, dataset_, Column()).features;
    return entry && features ? PreparedAudioKeyInUse(*entry, *features) + '\n' + SoundPartsKey(*config, dataset_, Column()) + LeftOutKey(*config)
                             : "none";
}

void SoundProfileView::Refresh() {
    bool changed = false;
    if (auto index = GetSoundIndex(dataset_); index != input_.index) {
        input_.index = std::move(index);
        input_.sample_rate = 0;
        if (const auto entry = RecordingsOf(dataset_)) input_.sample_rate = entry->target_sr;
        compile_seen_ = 0;
        graph_key_.clear();
        changed = true;
    }
    if (const TrainingConfiguration* config = live_compile_ ? live_compile_->Config() : nullptr) {
        const GraphSounds sounds = SoundsOfGraph(*config, dataset_, Column());
        sp::GraphFeatures features;
        features.any = sounds.features && sounds.features->has_feature_node;
        norm_node_id_ = -1;
        if (features.any) {
            const AudioPreprocessingConfig& audio = *sounds.features;
            features.name = AudioFeatureTitle(AudioFeatureName(audio.feature_type));
            features.bins = AudioFeatureBins(audio);
            features.mel = audio.feature_type == AudioFeatureType::MelSpectrogram && audio.deltas == AudioDeltas::None &&
                           audio.options.frame_values.Count() == 0;
            if (features.mel) {
                features.lowest_hz = audio.spec.f_min;
                features.highest_hz = audio.spec.f_max > 0.0f ? audio.spec.f_max : input_.sample_rate / 2;
            }
            features.normalize = sounds.scaled;
            if (features.normalize) {
                norm_node_id_ = config->preprocessing.norm_node_id;
                features.statistics = config->preprocessing.norm_statistics;
            }
            features.can_set = features.normalize && node_writer_ && norm_node_id_ >= 0;
            features.parts_known = Column().empty() || !config->training_data_needs_pipeline_run;
        }
        if (features != input_.features) {
            input_.features = std::move(features);
            changed = true;
        }
    } else if (input_.features.any && live_compile_ && live_compile_->CanvasEmpty()) {
        input_.features = {};
        changed = true;
    }
    using Step = sp::Input::Step;
    const Step step = !stats_task_ ? Step::Idle : measuring_->load() ? Step::Measuring : Step::Preparing;
    if (step != input_.step) {
        input_.step = step;
        changed = true;
    }
    // Once per compile: whether it changed what is measured and listed here.
    const uint64_t compile = (live_compile_ ? live_compile_->ResultSerial() : 0) + 1;
    if (input_.index && compile != compile_seen_) {
        compile_seen_ = compile;
        if (std::string key = GraphKey(); key != graph_key_) {
            graph_key_ = std::move(key);
            sets_wanted_ = true;
            if (!measured_key_.empty() && measured_key_ != graph_key_) {  // other features, or another split
                measured_key_.clear();
                input_.mean.clear();
                input_.std_dev.clear();
                input_.error.clear();
                changed = true;
            }
        }
    }
    if (changed) Rebuild();
    if (sets_wanted_ && !sets_task_) ListSets();
}

void SoundProfileView::ListSets() {
    const auto entry = RecordingsOf(dataset_);
    if (!entry) return;
    sets_wanted_ = false;
    const TrainingConfiguration* config = live_compile_ ? live_compile_->Config() : nullptr;
    std::optional<AudioPreprocessingConfig> features;
    if (config && input_.features.any)
        if (const AudioPreprocessingConfig* of_graph = SoundsOfGraph(*config, dataset_, Column()).features) features = *of_graph;
    auto sets = std::make_shared<std::vector<sp::PreparedSet>>();
    sets_task_ = AsyncTaskManager::Instance().RunAsync(
        "Prepared audio sets " + dataset_,
        [entry = *entry, features, sets](LambdaTask&) {
            Device::ActivateProcessDeviceOnThisThread();
            *sets = ListPreparedAudioSets(entry, features ? PreparedAudioKeyInUse(entry, *features) : std::string());
        },
        nullptr,
        [this, sets](bool success, const std::string&) {
            sets_task_ = 0;
            if (!success) return;
            input_.sets = std::move(*sets);
            input_.sets_listed = true;
            Rebuild();
        },
        alive_);
}

void SoundProfileView::Measure() {
    auto entry = RecordingsOf(dataset_);
    const TrainingConfiguration* config = live_compile_ ? live_compile_->Config() : nullptr;
    const AudioPreprocessingConfig* features = config ? SoundsOfGraph(*config, dataset_, Column()).features : nullptr;
    if (!entry || !features || stats_task_) return;
    *entry = WithoutExcludedFiles(std::move(*entry), dataset_, *config);
    input_.mean.clear();
    input_.std_dev.clear();
    input_.error.clear();
    stopped_ = false;
    measuring_ = std::make_shared<std::atomic<bool>>(false);
    auto stats = std::make_shared<SoundFeatureStats>();
    stats_task_ = AsyncTaskManager::Instance().RunAsync(
        "Band statistics " + dataset_,
        [entry = *entry, features = *features, config = *config, dataset = dataset_, index = input_.index, stats,
         measuring = measuring_](LambdaTask& task) {
            Device::ActivateProcessDeviceOnThisThread();
            const auto made = [&measuring] { *measuring = true; };
            const auto stopped = [&task] { return task.ShouldStop(); };
            *stats = index->column.empty()
                         ? MeasureSoundFeatures(entry, features, AudioTrainingSplit(config), made, stopped)
                         : MeasureFeaturesOn(entry, features, [&] { return TrainSoundsOfTable(config, dataset, *index); }, made, stopped);
        },
        nullptr,
        [this, stats, measured = graph_key_](bool success, const std::string& message) {
            stats_task_ = 0;
            input_.step = sp::Input::Step::Idle;
            sets_wanted_ = true;  // its set is in cache/audio now
            if (measured != graph_key_) return Rebuild();  // the graph changed since
            input_.mean = std::move(stats->mean);
            input_.std_dev = std::move(stats->std_dev);
            input_.frames = stats->frames;
            input_.measured_on = stats->measured_on;
            input_.usable = stats->usable;
            input_.error = stats->error.empty() && !success && !stopped_ ? message : stats->error;
            measured_key_ = measured;
            Rebuild();
        },
        alive_);
}

void SoundProfileView::RenderGroups() {
    const ui::Tokens& t = ui::CurrentTokens();
    ui::BeginCard("sound_groups");
    if (view_.category < 0) {
        ui::CardTitle("By category");
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "The set has no class and no column that groups its recordings.");
        ImGui::PopTextWrapPos();
        ui::EndCard();
        return;
    }
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("By");
    ImGui::SameLine();
    std::vector<const char*> names;
    for (const std::string& name : view_.categories) names.push_back(name.c_str());
    int by = view_.category;
    ImGui::SetNextItemWidth(std::min(180.0f, ImGui::GetContentRegionAvail().x));
    if (ImGui::Combo("##by", &by, names.data(), static_cast<int>(names.size()))) {
        input_.by = view_.categories[static_cast<size_t>(by)];
        Rebuild();
    }
    // A column of thousands of values scrolls.
    const float line = ImGui::GetTextLineHeightWithSpacing() + 2.0f;
    const float height = std::min(static_cast<float>(view_.groups.size()) + 1.5f, 13.0f) * line;
    if (ImGui::BeginTable("##groups", 4, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_ScrollY, ImVec2(0.0f, height))) {
        ImGui::TableSetupScrollFreeze(0, 1);
        ImGui::TableSetupColumn(view_.categories[static_cast<size_t>(view_.category)].c_str(), ImGuiTableColumnFlags_WidthStretch, 2.0f);
        ImGui::TableSetupColumn("recordings", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableSetupColumn("mean level", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableSetupColumn("mean length", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        ImGui::TableHeadersRow();
        ImGuiListClipper clipper;
        clipper.Begin(static_cast<int>(view_.groups.size()));
        while (clipper.Step())
            for (int r = clipper.DisplayStart; r < clipper.DisplayEnd; ++r) {
                const sp::GroupRow& row = view_.groups[static_cast<size_t>(r)];
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(row.name.c_str());
                for (const std::string* text : {&row.count, &row.level, &row.length}) {
                    ImGui::TableNextColumn();
                    ImGui::TextColored(t.text_dim, "%s", text->c_str());
                }
            }
        ImGui::EndTable();
    }
    if (!view_.balance.empty()) ImGui::TextColored(t.text_dim, "%s", view_.balance.c_str());
    ui::EndCard();
}

void SoundProfileView::RenderFindings() {
    const ui::Tokens& t = ui::CurrentTokens();
    ui::BeginCard("sound_findings");
    ui::CardTitle("What was found");
    for (size_t i = 0; i < view_.findings.size(); ++i) {
        const sp::Finding& finding = view_.findings[i];
        ImGui::PushID(static_cast<int>(i));
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(finding.check.empty() ? t.text_dim : t.text, "%s", finding.text.c_str());
        ImGui::PopTextWrapPos();
        if (!finding.check.empty()) {
            if (show_check_ && ui::LinkButton("Listen")) show_check_(finding.check);
            if (fix_ && finding.fix) {
                if (show_check_) ImGui::SameLine(0.0f, 12.0f);
                if (ui::LinkButton("Fix in Prepare")) fix_(finding.check, finding.count);
                ui::Tooltip("Shows the graph's recipe with a step for these recordings. Nothing is added until you add it.");
            }
        }
        ImGui::PopID();
    }
    ui::EndCard();
}

void SoundProfileView::RenderBands() {
    const ui::Tokens& t = ui::CurrentTokens();
    ui::BeginCard("sound_bands");
    ui::CardTitle(view_.bands_title.c_str());
    if (!view_.mean.empty())
        explore_plot::Band(view_.band, {}, {"mean, with its spread", view_.mean}, view_.low, view_.high,
                           ImGui::GetContentRegionAvail().x, 140.0f, NAN, {}, "", view_.band_lo, view_.band_hi);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(view_.running ? t.running : !input_.error.empty() ? t.error : t.text_dim, "%s", view_.bands_note.c_str());
    ImGui::PopTextWrapPos();
    if (view_.running) {
        if (ui::SecondaryButton("Stop", !stopped_, "Stopping...")) {
            stopped_ = true;
            AsyncTaskManager::Instance().Cancel(stats_task_);
        }
        ui::EndCard();
        return;
    }
    if (ui::SecondaryButton(view_.mean.empty() ? "Measure" : "Measure again", view_.can_measure, view_.measure_reason.c_str())) Measure();
    ui::NextInRow("Use in Normalize", ui::ButtonSize::Small);
    if (ui::SecondaryButton("Use in Normalize", view_.can_use, view_.use_reason.c_str()) &&
        node_writer_(norm_node_id_, {{"statistics", "per_bin"}}))
        spdlog::info("Data Studio: Normalize set to per bin for {}", dataset_);
    if (view_.can_use) ui::Tooltip(view_.use_reason.c_str());
    if (show_node_ && norm_node_id_ >= 0) {
        ui::NextInRow("Show Normalize on canvas", ui::ButtonSize::Small, true);
        if (ui::LinkButton("Show Normalize on canvas")) show_node_(norm_node_id_);
    }
    if (view_.uses_them) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.success, "%s", view_.use_reason.c_str());
        ImGui::PopTextWrapPos();
    }
    ui::EndCard();
}

void SoundProfileView::RenderSets() {
    const ui::Tokens& t = ui::CurrentTokens();
    ui::BeginCard("sound_sets");
    ui::CardTitle("Prepared sets", "the features kept on disk, cache/audio");
    if (!view_.sets.empty() && ImGui::BeginTable("##sets", 6, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg)) {
        const auto fixed = [](const char* name, const char* widest) {
            ImGui::TableSetupColumn(name, ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize(widest).x + 12.0f);
        };
        ImGui::TableSetupColumn("what", ImGuiTableColumnFlags_WidthStretch, 3.0f);
        fixed("clips", "windows");
        fixed("read at", "44.1 kHz");
        fixed("on disk", "000.0 GB");
        ImGui::TableSetupColumn("computed on", ImGuiTableColumnFlags_WidthStretch, 1.0f);
        fixed("##use", "used by this graph");
        ImGui::TableHeadersRow();
        for (const sp::SetRow& row : view_.sets) {
            ImGui::TableNextRow();
            for (const std::string* text : {&row.settings, &row.clip, &row.rate, &row.bytes, &row.device}) {
                ImGui::TableNextColumn();
                ImGui::PushTextWrapPos(0.0f);
                ImGui::TextUnformatted(text->c_str());
                ImGui::PopTextWrapPos();
            }
            ImGui::TableNextColumn();
            if (row.in_use) ImGui::TextColored(t.success, "used by this graph");
        }
        ImGui::EndTable();
    }
    if (!view_.sets_note.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "%s", view_.sets_note.c_str());
        ImGui::PopTextWrapPos();
    }
    ui::EndCard();
}

void SoundProfileView::Render() {
    const ui::Tokens& t = ui::CurrentTokens();
    if (dataset_.empty()) return;
    if (!HasRecordings(dataset_)) {
        ImGui::TextColored(t.text_dim, "'%s' is no longer loaded.", dataset_.c_str());
        return;
    }
    Refresh();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(dataset_.c_str());
    ImGui::SameLine();
    ImGui::TextColored(t.text_dim, "recordings%s \xC2\xB7 index %s", sound_gallery::OfColumn(SoundColumnOf(dataset_)).c_str(),
                       DataRegistry::ImageIndexName(dataset_).c_str());
    if (!input_.index) {
        RenderIndexWaiting("recordings", GetSoundIndexStatus(dataset_), [this] { BuildSoundIndexAgain(dataset_); },
                           [this] { StopSoundIndex(dataset_); });
        return;
    }

    ImGui::Spacing();
    const float right = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    for (size_t i = 0; i < view_.tiles.size(); ++i) {
        const sp::Tile& tile = view_.tiles[i];
        const float width = std::max({ImGui::CalcTextSize(tile.value.c_str()).x, ImGui::CalcTextSize(tile.label.c_str()).x,
                                      ImGui::CalcTextSize(tile.note.c_str()).x});
        if (i > 0 && ImGui::GetItemRectMax().x + 32.0f + width <= right) ImGui::SameLine(0.0f, 32.0f);
        ImGui::BeginGroup();
        ImGui::TextColored(t.text_dim, "%s", tile.label.c_str());
        {
            ui::FontScope bold(ui::Font::Bold);
            ImGui::TextUnformatted(tile.value.c_str());
        }
        ImGui::TextColored(t.text_faint, "%s", tile.note.c_str());
        ImGui::EndGroup();
    }
    ImGui::Spacing();
    Columns("##sound_charts", 330.0f,
            {[&] { Chart("sound_lengths", "Length", "recordings, by seconds", view_.lengths, NAN, ""); },
             [&] { Chart("sound_levels", "Level", "recordings, by decibels", view_.levels, kQuietDb, "quiet"); },
             [&] {
                 Chart("sound_silence", "Silence at the ends", "recordings, by per cent of their length", view_.silences,
                       100.0 * kLongSilenceShare, "long");
             }});
    Columns("##sound_groups", 380.0f, {[&] { RenderGroups(); }, [&] { RenderFindings(); }});
    RenderBands();
    RenderSets();
}

}  // namespace cyxwiz
