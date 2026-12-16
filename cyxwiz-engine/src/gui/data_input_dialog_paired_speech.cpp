// DataInputDialog: paired speech, the fifth use of a table file (TOFIX251
// 251.11, mockup M2): recordings with the text spoken in them, a speaker and
// durations when the file has them. The words, counts and states come from
// core/audio_input_presentation (tested there); this file only draws them.

#include "node_config_dialog.h"
#include "node_editor.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include "ui_widgets.h"
#include "../core/async_task_manager.h"
#include "../core/audio_dataset_batcher.h"
#include "../core/data_registry.h"
#include "../core/graph_compiler.h"
#include "../core/path_text.h"
#include "../core/project_data_path.h"
#include "../core/project_manager.h"

#include <algorithm>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace gui {

namespace {

namespace view = cyxwiz::audio_input_view;

constexpr float kLabelWidth = 150.0f;  // the Source tab's label column
constexpr size_t kFirstRows = 8;
constexpr size_t kPreviewRows = 200;

// A muted label in the left column carrying the field's docs sentence, the
// control after it.
void PairedLabel(const char* label, view::PairedField field) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(cyxwiz::ui::CurrentTokens().text_dim, "%s", label);
    cyxwiz::ui::Tooltip(view::PairedHover(field));
    ImGui::SameLine(kLabelWidth);
}

// A wrapped line under a control, in the value column.
void Under(const ImVec4& colour, const std::string& text) {
    if (text.empty()) return;
    ImGui::SetCursorPosX(kLabelWidth);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(colour, "%s", text.c_str());
    ImGui::PopTextWrapPos();
}

void Section(const char* title, view::PairedField field) {
    ImGui::Spacing();
    ImGui::TextUnformatted(title);
    cyxwiz::ui::Tooltip(view::PairedHover(field));
    ImGui::Spacing();
}

ImVec4 ToneColour(view::Tone tone) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    switch (tone) {
        case view::Tone::Ok: return t.success;
        case view::Tone::Warning: return t.warning;
        case view::Tone::Error: return t.error;
        case view::Tone::Plain: break;
    }
    return t.text_dim;
}

// The first rows as a table: no lines, the text column the widest.
void RowsTable(const char* id, const view::FirstRows& rows) {
    if (rows.columns.empty()) return;
    const ImGuiTableFlags flags = ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_PadOuterX;
    if (!ImGui::BeginTable(id, static_cast<int>(rows.columns.size()), flags)) return;
    for (const auto& column : rows.columns)
        ImGui::TableSetupColumn(column.c_str(), ImGuiTableColumnFlags_WidthStretch, column == "text" ? 3.0f : 1.0f);
    ImGui::TableHeadersRow();
    for (const auto& row : rows.rows) {
        ImGui::TableNextRow();
        for (const auto& cell : row) {
            ImGui::TableNextColumn();
            ImGui::PushTextWrapPos(0.0f);
            if (cell.rfind("left out: ", 0) == 0)
                ImGui::TextColored(cyxwiz::ui::CurrentTokens().warning, "%s", cell.c_str());
            else
                ImGui::TextUnformatted(cell.c_str());
            ImGui::PopTextWrapPos();
        }
    }
    ImGui::EndTable();
}

// A column picker of the file's own columns; true when it changed.
bool ColumnCombo(const char* id, const view::PairedColumnRow& row, std::string& picked) {
    bool changed = false;
    ImGui::SetNextItemWidth((std::min)(320.0f, (std::max)(160.0f, ImGui::GetContentRegionAvail().x)));
    if (ImGui::BeginCombo(id, row.shown.c_str())) {
        for (const auto& choice : row.choices) {
            const bool selected = choice.value == picked;
            if (ImGui::Selectable(choice.label.c_str(), selected) && !selected) {
                picked = choice.value;
                changed = true;
            }
            if (selected) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    return changed;
}

// The first Data Split after the input, through any steps.
const MLNode* SplitAfter(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links, int input_id) {
    std::set<int> seen{input_id};
    std::vector<int> frontier{input_id};
    for (size_t i = 0; i < frontier.size(); ++i) {
        for (const auto& link : links) {
            if (link.from_node != frontier[i] || !seen.insert(link.to_node).second) continue;
            const auto next = std::find_if(nodes.begin(), nodes.end(), [&](const MLNode& n) { return n.id == link.to_node; });
            if (next == nodes.end()) continue;
            if (next->type == NodeType::DataSplit) return &*next;
            frontier.push_back(next->id);
        }
    }
    return nullptr;
}

}  // namespace

// What the loaded set shows, for the key it was worked out for.
struct DataInputDialog::PairedViewCache {
    std::string key;
    view::PairedChecks checks;
    bool all_usable = false;
    std::string facts, vocabulary, characters, speakers_note, parts;
    std::vector<view::SpeakerChip> speakers;
};

const cyxwiz::PairedSpeechHead& DataInputDialog::PairedHead() {
    const std::string path = cyxwiz::ResolveProjectDataPath(file_path_, cyxwiz::ProjectManager::Instance().GetProjectRoot());
    const std::string key = path + '\n' + std::string(1, paired_.delimiter) + (paired_.has_header ? "h" : "-") +
                            std::string(1, paired_.quote);
    if (key != paired_head_for_) {
        paired_head_for_ = key;
        paired_head_ = path.empty() ? cyxwiz::PairedSpeechHead{}
                                    : cyxwiz::ReadPairedSpeechHead(cyxwiz::PathFromText(path), paired_.delimiter,
                                                                   paired_.has_header, paired_.quote, kFirstRows);
    }
    return paired_head_;
}

std::shared_ptr<const cyxwiz::AudioManifest> DataInputDialog::PairedManifest() {
    const std::string loaded = node_ && node_->parameters.count("data_loaded") && node_->parameters.at("data_loaded") == "true"
                                   ? loaded_dataset_name_
                                   : std::string();
    if (loaded != paired_manifest_for_) {
        paired_manifest_for_ = loaded;
        paired_manifest_.reset();
        if (const auto entry = loaded.empty() ? std::nullopt : cyxwiz::DataRegistry::Instance().CopyAudioDatasetEntry(loaded);
            entry && entry->paired)
            paired_manifest_ = entry->manifest;
    }
    return paired_manifest_;
}

void DataInputDialog::RenderPairedSpeech() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    const cyxwiz::PairedSpeechHead& head = PairedHead();
    const auto manifest = PairedManifest();

    // The loaded set's words: its checks, facts, vocabulary, speakers and the
    // parts a linked Data Split gives it.
    const MLNode* split = node_editor_ && node_ ? SplitAfter(node_editor_->GetNodes(), node_editor_->GetLinks(), node_->id)
                                                : nullptr;
    cyxwiz::SampleSplitSettings split_settings;
    if (split) {
        cyxwiz::TrainingConfiguration config;
        cyxwiz::ReadDataSplitParameters(*split, config);
        split_settings = cyxwiz::AudioTrainingSplit(config);
    }
    if (manifest) {
        const std::string key = std::to_string(reinterpret_cast<uintptr_t>(manifest.get())) + '|' +
                                (paired_.lowercase ? "l" : "c") + paired_.speaker_column + '|' + paired_.group_column +
                                '|' + std::to_string(static_cast<int>(paired_.durations)) + '|' +
                                std::to_string(sample_rate_) + '|' +
                                (split ? std::to_string(split_settings.train) + ',' + std::to_string(split_settings.val) +
                                             ',' + std::to_string(split_settings.test) + ',' +
                                             std::to_string(split_settings.seed) + (split_settings.shuffle ? "s" : "o")
                                       : std::string("none"));
        if (!paired_view_ || paired_view_->key != key) {
            auto cache = std::make_shared<PairedViewCache>();
            cache->key = key;
            cache->checks = view::MakePairedChecks(*manifest, paired_);
            cache->all_usable = std::all_of(manifest->rows.begin(), manifest->rows.end(),
                                            [](const cyxwiz::AudioManifestRow& r) { return r.Usable(); });
            cache->facts = view::PairedFactsText(*manifest, sample_rate_);
            cache->vocabulary = view::PairedVocabularyText(*manifest, paired_.lowercase);
            cache->characters = view::PairedCharactersText(*manifest, paired_.lowercase);
            cache->speakers = view::PairedSpeakers(*manifest);
            cache->speakers_note = view::PairedSpeakersNote(cache->speakers.size());
            if (split) cache->parts = view::PairedPartsText(*manifest, split_settings, paired_.lowercase);
            paired_view_ = std::move(cache);
        }
    }
    const PairedViewCache* shown = manifest ? paired_view_.get() : nullptr;

    // Where the rows stand: checking (with Stop), checked, or not yet.
    if (is_loading_async_) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.accent_text, "%s", apply_status_message_.c_str());
        cyxwiz::ui::NextInRow("Stop", cyxwiz::ui::ButtonSize::Small);
        if (cyxwiz::ui::SecondaryButton("Stop##paired", loading_task_id_ != 0, nullptr, cyxwiz::ui::ButtonSize::Small))
            cyxwiz::AsyncTaskManager::Instance().Cancel(loading_task_id_);
        cyxwiz::ui::Tooltip("Stops reading the rows; the set loaded before stays.");
    } else if (shown) {
        ImGui::TextColored(shown->all_usable ? t.success : t.warning, "%s", shown->checks.headline.c_str());
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "%s", shown->facts.c_str());
        ImGui::PopTextWrapPos();
    } else {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_faint, "%s", view::kPairedNotChecked);
        ImGui::PopTextWrapPos();
    }
    if (!head.error.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.error, "%s", head.error.c_str());
        ImGui::PopTextWrapPos();
    }

    // How the file is read.
    Section("Reading the file", view::PairedField::Delimiter);
    PairedLabel("Delimiter", view::PairedField::Delimiter);
    int delimiter = view::PairedDelimiterIndex(paired_.delimiter);
    if (cyxwiz::ui::SegmentedControl("##paired_delimiter", view::kPairedDelimiterLabels, 5, &delimiter)) {
        paired_.delimiter = view::PairedDelimiterAt(delimiter);
        has_changes_ = true;
    }
    if (paired_.delimiter == '\0' && head.error.empty() && !head.columns.empty()) {
        const char found = head.delimiter;
        Under(t.text_dim, std::string("The file's first line gives ") +
                              (found == '\t' ? "tabs" : found == '|' ? "pipes" : found == ';' ? "semicolons" : "commas") + ".");
    }
    PairedLabel("Header", view::PairedField::Header);
    if (ImGui::Checkbox("First row is the header##paired", &paired_.has_header)) has_changes_ = true;
    cyxwiz::ui::Tooltip(view::PairedHover(view::PairedField::Header));
    PairedLabel("Quotes", view::PairedField::Quote);
    bool quoted = paired_.quote != '\0';
    if (ImGui::Checkbox("A cell in double quotes may hold the delimiter##paired", &quoted)) {
        paired_.quote = quoted ? '"' : '\0';
        has_changes_ = true;
    }
    cyxwiz::ui::Tooltip(view::PairedHover(view::PairedField::Quote));
    if (const std::string hint = view::PairedLjSpeechHint(head, paired_); !hint.empty()) {
        Under(t.info, hint);
        ImGui::SetCursorPosX(kLabelWidth);
        if (cyxwiz::ui::SecondaryButton("Use these settings", true, nullptr, cyxwiz::ui::ButtonSize::Small)) {
            paired_ = view::WithLjSpeechSettings(paired_, view::PairedLjSpeechColumns(head, paired_));
            has_changes_ = true;
        }
    }

    // The columns: the file's own, found by name until one is picked.
    Section("Columns", view::PairedField::Audio);
    const auto rows = view::PairedColumnRows(head, paired_);
    const auto picked_of = [&](cyxwiz::PairedSpeechRole role) -> std::string& {
        switch (role) {
            case cyxwiz::PairedSpeechRole::Audio: return paired_.audio_column;
            case cyxwiz::PairedSpeechRole::Text: return paired_.text_column;
            case cyxwiz::PairedSpeechRole::Speaker: return paired_.speaker_column;
            case cyxwiz::PairedSpeechRole::Durations: return paired_.durations_column;
            case cyxwiz::PairedSpeechRole::Group: break;
        }
        return paired_.group_column;
    };
    const auto field_of = [](cyxwiz::PairedSpeechRole role) {
        switch (role) {
            case cyxwiz::PairedSpeechRole::Audio: return view::PairedField::Audio;
            case cyxwiz::PairedSpeechRole::Text: return view::PairedField::Text;
            case cyxwiz::PairedSpeechRole::Speaker: return view::PairedField::Speaker;
            case cyxwiz::PairedSpeechRole::Durations: return view::PairedField::Durations;
            case cyxwiz::PairedSpeechRole::Group: break;
        }
        return view::PairedField::Group;
    };
    const auto picker = [&](const view::PairedColumnRow& row) {
        ImGui::PushID(static_cast<int>(row.role));
        PairedLabel(row.label.c_str(), field_of(row.role));
        if (ColumnCombo("##column", row, picked_of(row.role))) has_changes_ = true;
        cyxwiz::ui::Tooltip(view::PairedHover(field_of(row.role)));
        Under(ToneColour(row.tone), row.note);
        ImGui::PopID();
    };
    for (const auto& row : rows)
        if (row.role != cyxwiz::PairedSpeechRole::Durations) picker(row);

    // Durations: aligned while training, or read from a column.
    PairedLabel("Durations", view::PairedField::Durations);
    int durations = static_cast<int>(paired_.durations);
    if (cyxwiz::ui::SegmentedControl("##paired_durations", view::kPairedDurationsLabels, 2, &durations)) {
        paired_.durations = static_cast<cyxwiz::AudioDurationsMode>(durations);
        has_changes_ = true;
    }
    if (paired_.durations == cyxwiz::AudioDurationsMode::Column)
        for (const auto& row : rows)
            if (row.role == cyxwiz::PairedSpeechRole::Durations) picker(row);
    Under(t.warning, view::PairedDurationsText(paired_));

    // Text into tokens.
    Section("Text into tokens", view::PairedField::Tokenizer);
    PairedLabel("Tokenizer", view::PairedField::Tokenizer);
    ImGui::TextUnformatted("Characters");
    ImGui::SameLine(0.0f, t.space_lg);
    if (cyxwiz::ui::ToggleChip("##paired_lower", "Lower case", "", paired_.lowercase,
                               ImGui::ColorConvertFloat4ToU32(t.accent_text))) {
        paired_.lowercase = !paired_.lowercase;
        has_changes_ = true;
    }
    cyxwiz::ui::Tooltip(view::PairedHover(view::PairedField::LowerCase));
    PairedLabel("Vocabulary", view::PairedField::Vocabulary);
    ImGui::PushTextWrapPos(0.0f);
    if (shown) {
        ImGui::TextUnformatted(shown->vocabulary.c_str());
        cyxwiz::ui::Tooltip(shown->characters.c_str());
    } else {
        ImGui::TextColored(t.text_faint, "Counted after Apply; fitted on the Train rows when training starts.");
    }
    ImGui::PopTextWrapPos();

    // The Mel targets: the node after this input that makes them.
    Section("Mel targets", view::PairedField::MelTargets);
    cyxwiz::AudioPreprocessingConfig feature;
    int feature_id = -1;
    const view::FeatureAfterInput after =
        node_editor_ && node_ ? view::FindFeatureAfterInput(node_editor_->GetNodes(), node_editor_->GetLinks(), node_->id,
                                                            feature, &feature_id)
                              : view::FeatureAfterInput::None;
    const view::MelTargets mel = view::PairedMelTargets(after, feature, manifest.get(), sample_rate_);
    PairedLabel("Made by", view::PairedField::MelTargets);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(mel.made_by.empty() ? "-" : mel.made_by.c_str());
    ImGui::PopTextWrapPos();
    if (feature_id >= 0 && node_editor_) {
        ImGui::SetCursorPosX(kLabelWidth);
        if (cyxwiz::ui::LinkButton("Show on canvas##paired_mel")) node_editor_->FocusNode(feature_id);
    }
    Under(t.text_dim, mel.frames);
    Under(t.warning, mel.warning);
    if (after == view::FeatureAfterInput::None && node_editor_ && node_) {
        ImGui::SetCursorPosX(kLabelWidth);
        if (cyxwiz::ui::LinkButton("Add a Mel Spectrogram"))
            node_editor_->AddModelInputStepAfter(node_->id, NodeType::MelSpectrogram);
    }
    PairedLabel("Sample rate", view::PairedField::MelTargets);
    if (cyxwiz::ui::NumberField("##paired_rate", &sample_rate_, 1, 384000, 1000, 70.0f, "Every recording is read at this rate"))
        has_changes_ = true;
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "Hz, mono; each recording read whole");

    // After Apply: the checks, the speakers and the parts.
    if (shown) {
        const view::PairedChecks& checks = shown->checks;
        Section("Checked", view::PairedField::Checks);
        if (ImGui::BeginTable("##paired_checks", 2, ImGuiTableFlags_SizingStretchProp)) {
            ImGui::TableSetupColumn("check", ImGuiTableColumnFlags_WidthFixed, kLabelWidth - ImGui::GetStyle().CellPadding.x * 2);
            ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch);
            for (const auto& row : checks.rows) {
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::TextColored(t.text_dim, "%s", row.label.c_str());
                ImGui::TableNextColumn();
                ImGui::PushTextWrapPos(0.0f);
                ImGui::TextColored(ToneColour(row.tone), "%s", row.value.c_str());
                ImGui::PopTextWrapPos();
                if (!row.example.empty()) cyxwiz::ui::Tooltip(("The first: " + row.example).c_str());
            }
            ImGui::EndTable();
        }
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_faint, "%s", checks.note.c_str());
        ImGui::PopTextWrapPos();

        const auto& speakers = shown->speakers;
        Section("Speakers", view::PairedField::Speakers);
        for (size_t i = 0; i < speakers.size(); ++i) {
            if (i) ImGui::SameLine();
            const std::string chip = speakers[i].name + "  " + speakers[i].count;
            cyxwiz::ui::Chip(chip.c_str(), t.accent_text);
        }
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "%s", shown->speakers_note.c_str());
        ImGui::PopTextWrapPos();

        if (split) {
            Section("Parts", view::PairedField::Parts);
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(shown->parts.c_str());
            ImGui::PopTextWrapPos();
        }
    }

    Section("First rows", view::PairedField::FirstRows);
    RowsTable("##paired_first_rows", view::PairedFirstRows(head, paired_, manifest.get(), kFirstRows));
}

void DataInputDialog::RenderPairedSpeechPreview() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    const auto manifest = PairedManifest();
    const view::FirstRows rows = view::PairedFirstRows(PairedHead(), paired_, manifest.get(), kPreviewRows);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(t.text_dim, "%s", view::PairedHover(view::PairedField::FirstRows));
    if (manifest && manifest->rows.size() > rows.rows.size())
        ImGui::TextColored(t.text_faint, "The first %zu of %zu rows.", rows.rows.size(), manifest->rows.size());
    ImGui::PopTextWrapPos();
    if (rows.columns.empty()) {
        ImGui::TextColored(t.text_faint, "Choose the file and its text column in Source; its rows show here.");
        return;
    }
    ImGui::BeginChild("##paired_preview", ImVec2(0.0f, 0.0f));
    RowsTable("##paired_preview_rows", rows);
    ImGui::EndChild();
}

}  // namespace gui
