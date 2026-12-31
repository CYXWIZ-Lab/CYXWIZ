#include "data_input_columns_page.h"

#include "data_loader_widgets.h"
#include "icons.h"
#include "node_editor.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include "ui_widgets.h"

#include "../core/arrow_dataset.h"
#include "../core/async_task_manager.h"
#include "../core/audio_clip_list.h"
#include "../core/data_loader_facts.h"
#include "../core/data_registry.h"
#include "../core/graph_node_factory.h"
#include "../core/live_graph_compile.h"
#include "../core/loader_settings.h"
#include "../core/parquet_backed_dataset.h"
#include "../core/path_text.h"
#include "../core/sha256_digest.h"
#include "../core/time_to_event_target.h"

#include <arrow/api.h>
#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <unordered_map>

namespace gui {

namespace ui = cyxwiz::ui;
namespace view = cyxwiz::data_columns_view;

namespace {

constexpr auto kFollowEvery = std::chrono::milliseconds(400);
constexpr size_t kSearchFrom = 20;  // rows
constexpr size_t kRecordingRows = 1000;
constexpr const char* kStopped = "Reading the columns was stopped. Close this window and open it again to read them.";
constexpr const char* kNodeKeys[] = {view::kLabelParameter, view::kEventParameter, view::kLoadedParameter, view::kRolesParameter,
                                     cyxwiz::kColumnTypesParameter};

DataInputColumnsPage::Parameters KeysOf(const DataInputColumnsPage::Parameters& parameters) {
    DataInputColumnsPage::Parameters keys;
    for (const char* key : kNodeKeys)
        if (const auto value = parameters.find(key); value != parameters.end()) keys.insert(*value);
    return keys;
}

void Wrapped(const ImVec4& colour, const std::string& text) {
    ImGui::PushTextWrapPos(0.0f);
    ImGui::PushStyleColor(ImGuiCol_Text, colour);
    ImGui::TextUnformatted(text.c_str(), text.c_str() + text.size());
    ImGui::PopStyleColor();
    ImGui::PopTextWrapPos();
}

std::string Sentence(std::string text) {
    if (!text.empty()) text[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(text[0])));
    if (!text.empty() && text.back() != '.') text += '.';
    return text;
}

bool HasText(std::string_view text, std::string_view part) {
    const auto same = [](char a, char b) { return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b)); };
    return std::search(text.begin(), text.end(), part.begin(), part.end(), same) != text.end();
}

// One line, its end cut when it is wider than its place, whole on hover.
void Fitted(const std::string& text, const ImVec4& colour, float width) {
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const float line = ImGui::GetTextLineHeight();
    ImGui::PushStyleColor(ImGuiCol_Text, colour);
    const float room = std::max(1.0f, width);
    ImGui::RenderTextEllipsis(ImGui::GetWindowDrawList(), at, ImVec2(at.x + room, at.y + line), at.x + room, at.x + room, text.c_str(),
                              text.c_str() + std::min(text.find_first_of("\r\n"), text.size()), nullptr);
    ImGui::PopStyleColor();
    ImGui::Dummy(ImVec2(room, line));
}

// The cells of a list of recordings, read as the list is.
std::shared_ptr<arrow::Table> RecordingsTable(const cyxwiz::TableHeadSource& file, std::string& problem) {
    const cyxwiz::PairedSpeechHead head =
        cyxwiz::ReadPairedSpeechHead(cyxwiz::PathFromText(file.path), file.delimiter, file.has_header, file.quote_char, kRecordingRows);
    problem = head.error;
    if (!head.error.empty() || head.columns.empty()) return nullptr;
    arrow::FieldVector fields;
    arrow::ArrayVector columns;
    for (size_t c = 0; c < head.columns.size(); ++c) {
        arrow::StringBuilder cells;
        std::shared_ptr<arrow::Array> column;
        for (const auto& row : head.rows)
            if (!(c < row.size() ? cells.Append(row[c]) : cells.AppendNull()).ok()) return nullptr;
        if (!cells.Finish(&column).ok()) return nullptr;
        fields.push_back(arrow::field(head.columns[c], arrow::utf8()));
        columns.push_back(std::move(column));
    }
    return arrow::Table::Make(arrow::schema(std::move(fields)), std::move(columns));
}

}  // namespace

// What the worker finds; read once `done` is true.
struct DataInputColumnsPage::Look {
    std::atomic<bool> done{false};
    bool ran = false;  // to its end
    bool whole = true;  // it saw every column of the data
    uint64_t task = 0;
    std::vector<view::ColumnLook> looks;
    std::string problem;
    std::optional<std::string> file_stamp;
};

struct DataInputColumnsPage::FileCheck {
    std::atomic<bool> done{false};
    std::string stamp;
};

DataInputColumnsPage::DataInputColumnsPage(const Parameters& parameters) { Restore(parameters); }

DataInputColumnsPage::~DataInputColumnsPage() {
    if (look_ && !look_->done) cyxwiz::AsyncTaskManager::Instance().Cancel(look_->task);
}

void DataInputColumnsPage::Restore(const Parameters& parameters) {
    read_from_ = KeysOf(parameters);
    problems_.clear();
    node_ = view::ReadSavedColumns(read_from_, problems_);
    facts_.saved = node_;
    BuildView();
}

bool DataInputColumnsPage::ChangesLoad() const {
    return facts_.saved.label != node_.label || facts_.saved.event != node_.event || facts_.saved.loaded != node_.loaded;
}

bool DataInputColumnsPage::KeepColumnsThere(const std::vector<std::string>& there, const std::vector<std::string>& needed) {
    const auto before = facts_.saved;
    const bool any = view::KeepColumnsThere(facts_.saved, there, needed);
    if (!(facts_.saved == before)) BuildView();
    return any;
}

void DataInputColumnsPage::Write(Parameters& parameters) {
    if (!Changed()) return;
    view::WriteSavedColumns(node_, facts_.saved, parameters);
    node_ = facts_.saved;
    read_from_ = KeysOf(parameters);
    problems_.clear();
}

// --- What the page is of ---------------------------------------------------

bool DataInputColumnsPage::Due() const {
    return (look_ && look_->done) || Clock::now() - followed_ >= kFollowEvery;
}

void DataInputColumnsPage::Follow(const Source& source, const MLNode& node, const NodeEditor* editor) {
    followed_ = Clock::now();
    // Data Studio or the loader wrote the node: the page shows it, and keeps
    // what was changed here.
    bool changed = !(source == source_);
    if (KeysOf(node.parameters) != read_from_) {
        changed = true;
        const view::SavedColumns before = node_, edited = facts_.saved;
        Restore(node.parameters);
        facts_.saved = view::EditsOn(before, edited, node_);
    }
    source_ = source;
    facts_.profile = source_.profile.get();
    facts_.fixed = source_.fixed;
    facts_.fixed_note = source_.fixed_note;
    facts_.label_note = source_.label_note;
    facts_.time_column = source_.time_column;
    facts_.can_leave = source_.can_leave;
    std::string graph = ReadGraph(node, editor);
    changed = changed || graph != graph_;
    graph_ = std::move(graph);

    // What the look is made of. A table is told by where it is held.
    std::string state = std::to_string(cyxwiz::TypesOfData::Instance().Generation()) + (node_.loaded.empty() ? "\nwhole\n" : "\npart\n");
    bool of_file = false;
    if (!source_.folder.empty()) {
        for (const auto& [name, holds] : source_.folder) state += name + "\n" + holds + "\n";
    } else {
        auto& registry = cyxwiz::DataRegistry::Instance();
        const auto memory = source_.dataset.empty() ? nullptr : registry.GetArrowDataset(source_.dataset);
        const auto disk = source_.dataset.empty() || memory ? nullptr : registry.GetParquetBackedDataset(source_.dataset);
        const void* held = memory ? static_cast<const void*>(memory->GetArrowTable().get()) : static_cast<const void*>(disk.get());
        state += source_.dataset + "\n" + std::to_string(reinterpret_cast<std::uintptr_t>(held)) + "\n" +
                 std::to_string(memory ? memory->GetNumRows() : disk ? disk->GetNumRows() : 0);
        const auto& file = source_.file;
        // The whole table is there: how its file is read does not matter.
        of_file = !file.path.empty() && (!held || !node_.loaded.empty());
        if (of_file)
            state += "\n" + file.path + "\n" + file.format + "\n" + file.delimiter + file.decimal_point + file.quote_char +
                     (file.has_header ? "header" : "") + (file.json_lines ? "lines" : "") + (source_.recordings ? "recordings" : "") + "\n" +
                     file.missing_value_tokens + "\n" + std::to_string(file.skip_rows) + "\n" + std::to_string(file.max_rows);
    }
    if (state != looked_at_ || (of_file && FileChanged())) {
        StartLook(state);
        changed = true;
    }
    if (TakeLook() || changed) BuildView();
}

// A file is told by its size and time, asked on a worker: a disk that is busy
// or a slow network drive keeps the answer for long.
bool DataInputColumnsPage::FileChanged() {
    if (look_ || (file_check_ && !file_check_->done)) return false;
    if (file_check_) {
        if (!file_stamp_) file_stamp_ = file_check_->stamp;  // the look was stopped
        const bool changed = file_check_->stamp != *file_stamp_;
        file_check_.reset();
        if (changed) return true;
    }
    file_check_ = std::make_shared<FileCheck>();
    std::thread([check = file_check_, path = source_.file.path] {
        check->stamp = cyxwiz::SourceStamp(path);
        check->done = true;
    }).detach();
    return false;
}

void DataInputColumnsPage::StartLook(const std::string& state) {
    if (look_ && !look_->done) cyxwiz::AsyncTaskManager::Instance().Cancel(look_->task);
    looked_at_ = state;
    look_.reset();
    file_stamp_.reset();
    file_check_.reset();
    look_problem_.clear();
    how_found_ = view::HowFoundText();
    if (!source_.folder.empty()) {
        // Its columns are known without a look at the files.
        facts_.looks.clear();
        for (const auto& [name, holds] : source_.folder) {
            view::ColumnLook column;
            column.name = name;
            column.example = holds;
            facts_.looks.push_back(std::move(column));
        }
        open_.reset();
        return;
    }
    auto& registry = cyxwiz::DataRegistry::Instance();
    const auto memory = source_.dataset.empty() ? nullptr : registry.GetArrowDataset(source_.dataset);
    const auto disk = source_.dataset.empty() || memory ? nullptr : registry.GetParquetBackedDataset(source_.dataset);
    if (!memory && !disk && source_.file.path.empty()) {
        facts_.looks.clear();
        open_.reset();
        return;
    }
    // Only some columns were loaded: the file has them all.
    const bool part = !node_.loaded.empty() && !source_.file.path.empty();
    auto look = std::make_shared<Look>();
    look->whole = node_.loaded.empty();
    look_ = look;
    // Also when the task is stopped before it began.
    const std::shared_ptr<void> ends(nullptr, [look](void*) {
        if (!look->ran) look->problem = kStopped;
        look->done = true;
    });
    look->task = cyxwiz::AsyncTaskManager::Instance().RunAsync(
        "Finding the types of the columns", [look, ends, memory, disk, part, file = source_.file, recordings = source_.recordings](cyxwiz::LambdaTask& task) {
            try {
                cyxwiz::ColumnSampleOptions options;
                options.folder = cyxwiz::PathText(cyxwiz::PathFromText(file.path).parent_path());
                // Before the file is read: one written meanwhile is looked at again.
                if (!file.path.empty()) look->file_stamp = cyxwiz::SourceStamp(file.path);
                if (memory || disk) {
                    options.rows_in_all = static_cast<size_t>(memory ? memory->GetNumRows() : disk->GetNumRows());
                    const auto table = memory ? memory->GetArrowTable() : disk->ReadSpreadRowGroups(cyxwiz::kRowsReadFromDisk);
                    if (table) look->looks = view::LookAtColumns(*table, options);
                    else look->problem = "The loaded table cannot be read again. Apply the Data Input once more.";
                }
                if (!task.ShouldStop() && !recordings && (part || !(memory || disk))) {
                    const cyxwiz::TableHead head = cyxwiz::ReadTableHead(file);
                    if (head.table) {
                        const auto rows = static_cast<size_t>(head.table->num_rows());
                        options.rows_in_all = head.Whole() ? rows : head.rows_in_all > 0 ? static_cast<size_t>(head.rows_in_all) : rows + 1;
                        auto all = view::LookAtColumns(*head.table, options);
                        // What was loaded is known from more rows.
                        std::unordered_map<std::string, view::ColumnLook*> loaded;
                        for (auto& column : look->looks) loaded.emplace(column.name, &column);
                        for (auto& column : all) {
                            const auto known = loaded.find(column.name);
                            if (known == loaded.end()) continue;
                            column = std::move(*known->second);
                            loaded.erase(known);  // of two columns of one name it is the first
                        }
                        look->looks = std::move(all);
                        look->whole = true;
                    } else if (look->looks.empty()) {
                        look->problem = head.problem;
                    }
                } else if (recordings) {
                    if (const auto table = RecordingsTable(file, look->problem)) {
                        options.rows_in_all = static_cast<size_t>(table->num_rows()) + (table->num_rows() == static_cast<int64_t>(kRecordingRows) ? 1 : 0);
                        look->looks = view::LookAtColumns(*table, options);
                    }
                }
            } catch (const std::exception& e) {
                look->problem = std::string("The columns cannot be read: ") + e.what();
            }
            look->ran = !task.ShouldStop();
        });
}

bool DataInputColumnsPage::TakeLook() {
    if (!look_ || !look_->done) return false;
    const bool same = std::equal(facts_.looks.begin(), facts_.looks.end(), look_->looks.begin(), look_->looks.end(),
                                 [](const auto& a, const auto& b) { return a.name == b.name; });
    if (!same) open_.reset();
    facts_.looks = std::move(look_->looks);
    facts_.looks_whole = look_->whole;
    look_problem_ = std::move(look_->problem);
    file_stamp_ = std::move(look_->file_stamp);
    look_.reset();
    new_names_.clear();
    for (const auto& column : facts_.looks) new_names_.push_back(column.name);
    return true;
}

std::string DataInputColumnsPage::ReadGraph(const MLNode& node, const NodeEditor* editor) {
    facts_.has_loader = facts_.steps_between = false;
    facts_.pins.clear();
    facts_.wired.clear();
    facts_.weight_column.clear();
    facts_.split_label.clear();
    facts_.label_type.clear();
    facts_.more_targets.reset();
    if (!source_.recording_columns.audio.empty()) facts_.pins = cyxwiz::RecordingPins(source_.recording_columns);
    if (!editor) return {};
    const auto& nodes = editor->GetNodes();
    const auto& links = editor->GetLinks();
    const auto loaders = DataLoadersOf(node, nodes, links);
    if (loaders.empty()) return {};
    // The first one that reads the columns as they are.
    const auto direct = std::find_if(loaders.begin(), loaders.end(), [&](const MLNode* loader) {
        const MLNode* feeder = cyxwiz::FeederOf(*loader, nodes, links);
        return feeder && feeder->id == node.id;
    });
    facts_.has_loader = true;
    facts_.steps_between = direct == loaders.end();
    const MLNode& loader = facts_.steps_between ? *loaders.front() : **direct;
    const auto parameter = [](const MLNode& of, const char* key) {
        const auto value = of.parameters.find(key);
        return value == of.parameters.end() ? std::string() : value->second;
    };
    if (!facts_.steps_between) {
        // As on the canvas: the Data Loader says what is wrong with its list.
        if (HasSavedPins(loader)) facts_.pins = cyxwiz::ReadablePins(parameter(loader, cyxwiz::kPinsParameter));
        facts_.weight_column = parameter(loader, cyxwiz::loader_keys::kWeightColumn);
        for (size_t p = 0; p < facts_.pins.size(); ++p)
            facts_.wired.push_back(p < loader.outputs.size() &&
                                   std::any_of(links.begin(), links.end(), [&](const NodeLink& link) { return link.from_pin == loader.outputs[p].id; }));
        for (const NodeLink& link : links) {
            if (loader.inputs.empty() || link.to_pin != loader.inputs.front().id) continue;
            const auto split = std::find_if(nodes.begin(), nodes.end(), [&](const MLNode& n) { return n.id == link.from_node; });
            if (split != nodes.end() && split->type == NodeType::DataSplit) facts_.split_label = parameter(*split, view::kLabelParameter);
        }
    }
    const cyxwiz::LiveGraphCompile* live = editor->GetLiveCompile();
    const auto* config = !live ? nullptr : live->CleanConfig() ? live->CleanConfig() : live->Config();
    std::string text = "loader " + std::to_string(loader.id) + (facts_.steps_between ? " after a step\n" : "\n") + cyxwiz::PinsText(facts_.pins) + "\n" +
                       facts_.weight_column + "\n" + facts_.split_label + "\n";
    for (const bool wired : facts_.wired) text += wired ? '1' : '0';
    if (source_.fixed) return text;
    if (auto loss = cyxwiz::LossColumnsOf(config, facts_.saved.label)) {
        facts_.label_type = std::move(loss->label_type);
        text += "\n" + facts_.label_type;
        // The graph was compiled with the label and the event of the node.
        if (facts_.saved.event == node_.event && facts_.saved.label == node_.label) {
            facts_.more_targets = std::move(loss->more_targets);
            for (const std::string& target : *facts_.more_targets) text += "\n" + target;
        }
    }
    return text;
}

void DataInputColumnsPage::BuildView() {
    view_ = view::BuildColumnsView(facts_);
    FilterRows();
}

void DataInputColumnsPage::Edited() {
    // What the loss reads was compiled with the node's label and event.
    if (facts_.saved.event != node_.event || facts_.saved.label != node_.label) facts_.more_targets.reset();
    BuildView();
}

void DataInputColumnsPage::FilterRows() {
    shown_.clear();
    const std::string_view find = view_.rows.size() > kSearchFrom ? search_ : "";
    for (size_t i = 0; i < view_.rows.size(); ++i)
        if (find.empty() || HasText(view_.rows[i].name, find) || HasText(view_.rows[i].type.word, find)) shown_.push_back(i);
}

// --- Drawing ---------------------------------------------------------------

namespace {

// The places of a row's parts, from its left edge.
struct Places {
    float use = 12.0f, name, type, holds, pin, end;

    explicit Places(float width) {
        const float share = std::clamp(width / 1088.0f, 0.55f, 1.6f);
        name = 72.0f * std::min(1.0f, share);
        type = name + 170.0f * share;
        holds = type + 190.0f * std::min(1.0f, share);
        pin = width - 210.0f * std::min(1.0f, share);
        end = width - 12.0f;
    }
};

}  // namespace

void DataInputColumnsPage::RenderAbove() {
    const auto& t = ui::CurrentTokens();
    Wrapped(t.text_dim, view::kHeading);
    for (const std::string& problem : problems_) ui::NoticeLine(problem, t.warning);
    if (!look_problem_.empty()) ui::NoticeLine(look_problem_, t.warning);
    if (view_.rows.empty()) return;

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(view_.summary.c_str());
    if (look_) {
        ImGui::SameLine();
        ImGui::TextColored(t.running, "Reading the columns...");
    }
    if (!facts_.saved.loaded.empty() && facts_.can_leave) {
        ImGui::SameLine();
        if (ui::LinkButton("Read every column")) {
            facts_.saved.loaded.clear();
            Edited();
        }
        ui::Tooltip("Some columns are left in the file. This reads them all again when you apply.");
    }
    if (view_.rows.size() > kSearchFrom) {
        ui::SameLineRight(240.0f);
        if (ui::SearchField("##find_column", search_, sizeof(search_), "Find a column or a type", 240.0f)) FilterRows();
    }
    Wrapped(t.text_dim, view_.label_line);
    if (view_.label_offer) {
        const view::ColumnRow row = view_.rows[*view_.label_offer];
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_dim, "'%s' looks like the label", row.name.c_str());
        ImGui::SameLine();
        if (ui::LinkButton("Use it")) {
            view::SetUse(facts_, row, view::ColumnUse::Label);
            Edited();
        }
    }
    for (const std::string& warning : view_.warnings) ui::NoticeLine(warning, t.warning);
}

void DataInputColumnsPage::RenderRow(const view::ColumnRow& row, float width, float height) {
    const auto& t = ui::CurrentTokens();
    const Places at(width);
    const ImVec2 corner = ImGui::GetCursorScreenPos();
    const auto middle = [&](float x, float item) { ImGui::SetCursorScreenPos(ImVec2(corner.x + x, corner.y + (height - item) * 0.5f)); };
    const float line = ImGui::GetTextLineHeight();
    const bool open = open_ == row.look;
    ImGui::GetWindowDrawList()->AddRectFilled(corner, ImVec2(corner.x + width, corner.y + height),
                                              ui::ToU32(ui::Mix(t.bg_panel, t.bg_raised, open ? 0.8f : 0.5f)), t.rounding_button);

    ImGui::PushID(static_cast<int>(row.look));
    middle(at.use, ImGui::GetFrameHeight());
    bool in_use = row.in_use;
    ImGui::BeginDisabled(!row.can_turn);
    const bool turned = ImGui::Checkbox("##use", &in_use);
    ImGui::EndDisabled();
    ui::Tooltip(row.use_note.empty() ? "In use: the graph reads this column." : Sentence(row.use_note).c_str());

    middle(at.name, line);
    const auto about = [&row] {
        if (!ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) return;
        std::string text = row.name;
        if (!row.type.reason.empty()) text += "\n" + (row.type.word.empty() ? "" : row.type.word + ": ") + row.type.reason;
        if (!row.distinct.empty()) text += "\nDifferent values: " + row.distinct;
        if (!row.missing.empty()) text += "\nMissing: " + row.missing;
        if (!row.use_note.empty()) text += "\n" + Sentence(row.use_note);
        ui::Tooltip(text.c_str());
    };
    const float word = row.use_word.empty() ? 0.0f : ImGui::CalcTextSize(row.use_word.c_str()).x + 10.0f;
    const float mark = row.warnings.empty() ? 0.0f : line * 1.4f;
    const float room = at.type - at.name - 12.0f - word - mark;
    const float taken = std::min(room, ImGui::CalcTextSize(row.name.c_str()).x + 1.0f);
    Fitted(row.name.empty() ? "(no name)" : row.name, row.in_use ? t.text : t.text_dim, row.name.empty() ? room : taken);
    about();
    if (word > 0.0f) {
        middle(at.name + taken + 10.0f, line);
        ImGui::TextColored(t.accent_text, "%s", row.use_word.c_str());
        about();
    }
    if (mark > 0.0f) {
        middle(at.type - 12.0f - line, line);
        ImGui::TextColored(t.warning, "%s", ICON_FA_TRIANGLE_EXCLAMATION);
        std::string warnings;
        for (const std::string& warning : row.warnings) warnings += (warnings.empty() ? "" : "\n") + Sentence(warning);
        ui::Tooltip(warnings.c_str());
    }

    middle(at.type, ImGui::GetFrameHeight());
    const std::string type = row.type.id.empty() ? "None" : row.type.word;
    const ImU32 dot = ui::ToU32(row.type.id.empty() ? t.text_faint : data_loader_ui::TypeColour(row.type.place));
    if (ui::PickerButton("##type", type.c_str(), dot, open, at.holds - at.type - 26.0f)) open_ = open ? std::nullopt : std::optional(row.look);
    ui::Tooltip(row.type.reason.empty() ? "Change its type or what it is used for" : Sentence(row.type.reason).c_str());

    middle(at.holds, line);
    Fitted(row.in_the_file, t.text_dim, at.pin - at.holds - 16.0f);
    ui::Tooltip(row.in_the_file.c_str());
    middle(at.pin, line);
    Fitted(row.pin, row.pin == view::kNotUsed ? t.text_dim : t.text, at.end - at.pin);
    ui::Tooltip(row.use_note.empty() ? row.pin.c_str() : Sentence(row.use_note).c_str());
    ImGui::PopID();

    if (turned) {
        // The row is a part of the view the edit builds again.
        const view::ColumnRow edited = row;
        view::SetUse(facts_, edited, in_use ? view::ColumnUse::Input : view::ColumnUse::Off);
        turned_ = true;
    }
}

void DataInputColumnsPage::RenderRows(float height) {
    const auto& t = ui::CurrentTokens();
    const float row = std::max(46.0f, ImGui::GetFrameHeight() + 14.0f);
    const float step = row + 5.0f;
    const float scrollbar = static_cast<float>(shown_.size()) * step > height ? ImGui::GetStyle().ScrollbarSize : 0.0f;
    const Places at(ImGui::GetContentRegionAvail().x - scrollbar);
    const float left = ImGui::GetCursorPosX();
    const std::pair<float, const char*> titles[] = {{at.use, "Use"}, {at.name, "Column"}, {at.type, "Type"}, {at.holds, "In the file"}, {at.pin, "Pin on the Data Loader"}};
    for (const auto& [x, title] : titles) {
        if (x != at.use) ImGui::SameLine();
        ImGui::SetCursorPosX(left + x);
        ImGui::TextColored(t.text_dim, "%s", title);
    }
    turned_ = false;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    if (ImGui::BeginChild("##columns", ImVec2(0.0f, height))) {
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0.0f, 0.0f));
        ImGuiListClipper clipper;
        clipper.Begin(static_cast<int>(shown_.size()), step);
        while (clipper.Step())
            for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
                const float width = ImGui::GetContentRegionAvail().x;
                const ImVec2 corner = ImGui::GetCursorScreenPos();
                ImGui::Dummy(ImVec2(width, step));
                const ImVec2 next = ImGui::GetCursorScreenPos();
                ImGui::SetCursorScreenPos(corner);
                RenderRow(view_.rows[shown_[static_cast<size_t>(i)]], width, row);
                ImGui::SetCursorScreenPos(next);
            }
        ImGui::PopStyleVar();
        if (shown_.empty()) ImGui::TextColored(t.text_dim, "No column has '%s' in its name or type.", search_);
    }
    ImGui::EndChild();
    ImGui::PopStyleVar();
    if (turned_) Edited();
}

void DataInputColumnsPage::RenderPicker() {
    const auto at = std::find_if(view_.rows.begin(), view_.rows.end(), [&](const view::ColumnRow& row) { return open_ == row.look; });
    if (at == view_.rows.end()) return;
    const auto& t = ui::CurrentTokens();
    const view::ColumnRow row = *at;
    bool edited = false;
    // The chosen one is filled; one that cannot be chosen says why.
    const auto choice = [&](const std::string& word, const std::string& id, bool chosen, const std::string& problem, const std::string& words, ui::FlowRow& line) {
        const std::string label = word + "##" + id;
        line.Next(ui::ButtonWidth(label.c_str(), ui::ButtonSize::Small));
        const bool pressed = chosen ? ui::PrimaryButton(label.c_str(), true, nullptr, ui::ButtonSize::Small)
                                    : ui::SecondaryButton(label.c_str(), problem.empty(), problem.c_str());
        if (problem.empty()) ui::Tooltip(words.c_str());
        return pressed && !chosen;
    };
    ui::BeginCard("##picker", true);
    if (facts_.fixed) {
        ImGui::TextUnformatted((row.name + (row.type.id.empty() ? "" : ": " + row.type.word)).c_str());
        Wrapped(t.text_dim, Sentence(facts_.fixed_note));
    } else {
        ui::FlowRow types;
        types.Next(0.0f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_dim, "Type of %s", row.name.c_str());
        for (const auto& type : view::TypeChoicesOf(facts_, row)) {
            const std::string problem = !row.type_note.empty() ? Sentence(row.type_note) : type.can_read ? std::string() : type.words;
            if (choice(type.word, "type_" + type.id, type.id == row.type.id, problem, Sentence(type.words), types)) {
                view::SetType(facts_, row, type.id);
                edited = true;
            }
        }
        if (!row.type.reason.empty())
            Wrapped(t.text_dim, (row.type.word.empty() ? "" : row.type.word + ": ") + Sentence(row.type.reason) + (row.type_note.empty() ? "" : " " + row.type_note));
        ui::FlowRow uses;
        uses.Next(0.0f);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(t.text_dim, "Used as");
        for (const auto& use : view::UseChoicesOf(facts_, row)) {
            // An input that is off for its type is turned on by the same choice.
            const bool chosen = use.use == row.use && (use.use != view::ColumnUse::Input || row.in_use);
            if (choice(use.word, "use_" + use.word, chosen, use.problem, use.help, uses)) {
                view::SetUse(facts_, row, use.use);
                edited = true;
            }
        }
        if (!row.use_note.empty()) Wrapped(t.text_dim, Sentence(row.use_note));
    }
    if (facts_.can_leave) {
        const std::string why = view::WhyLoaded(facts_, row);
        bool loaded = facts_.saved.Loads(row.name) || (!why.empty() && row.in_use);
        ImGui::BeginDisabled(!why.empty() && loaded);
        if (ImGui::Checkbox("Read it from the file", &loaded)) {
            view::SetLoaded(facts_, row, loaded);
            edited = true;
        }
        ImGui::EndDisabled();
        ui::Tooltip(why.empty() ? "Off: the column stays in the file and takes no memory. Nothing in the graph can read it, a step before the Data Loader neither."
                                : why.c_str());
    }
    for (const std::string& warning : row.warnings) Wrapped(t.warning, Sentence(warning));
    if (row.use == view::ColumnUse::Event || (row.use == view::ColumnUse::Label && !facts_.saved.event.empty())) RenderEvent();
    ui::EndCard();
    if (edited) Edited();
}

// The label is then a time, and the event says whether it was reached.
void DataInputColumnsPage::RenderEvent() {
    const auto& t = ui::CurrentTokens();
    const std::string& time = facts_.saved.label;
    const std::string& event = facts_.saved.event;
    const std::string of = looked_at_ + "\n" + time + "\n" + event;
    if (event_.of != of) {
        event_ = {};
        event_.of = of;
        const auto dataset = source_.dataset.empty() ? nullptr : cyxwiz::DataRegistry::Instance().GetArrowDataset(source_.dataset);
        const auto table = dataset ? dataset->GetArrowTable() : nullptr;
        if (time == event) {
            event_.problem = "the event must be another column than the label, which is the time";
        } else if (table && table->GetColumnByName(time) && table->GetColumnByName(event)) {
            cyxwiz::TimeToEventCounts counts;
            if (!cyxwiz::CheckTimeToEventTable(*table, time, event, counts, event_.problem)) {
                event_.summary.clear();
            } else {
                event_.problem = cyxwiz::TimeToEventCheck(time, event).Problem(counts, "the table");
                event_.missing = counts.missing > 0;
                event_.summary = cyxwiz::TimeToEventCheck::Summary(counts);
            }
        }
    }
    if (!event_.problem.empty()) {
        Wrapped(t.warning, Sentence(event_.problem));
        Wrapped(t.text_dim, event_.missing ? "Every row needs a time and an event: fill or drop the rows without one in Data Studio. Training refuses until then."
                                           : "An event is 1 and no event 0: make them so with a Map Values or SQL step. Training refuses until then.");
        return;
    }
    Wrapped(t.text_dim, "'" + time + "' is the time, and '" + event + "' says whether the event happened. " +
                            (event_.summary.empty() ? "Their values are checked once the table is loaded, and again when training starts." : event_.summary));
}

void DataInputColumnsPage::Render() {
    const auto& t = ui::CurrentTokens();
    ImGui::Spacing();
    RenderAbove();
    if (view_.rows.empty()) {
        if (look_) ImGui::TextColored(t.running, "Reading the columns...");
        else if (look_problem_.empty())
            ui::EmptyState(ICON_FA_TABLE_COLUMNS, facts_.looks.empty() ? "No columns to show" : "The data has no columns of its own", source_.unread.c_str());
        return;
    }
    const float row = std::max(46.0f, ImGui::GetFrameHeight() + 14.0f) + 5.0f;
    const float header = ImGui::GetTextLineHeightWithSpacing();
    const float room = ImGui::GetContentRegionAvail().y - header - below_ - ImGui::GetStyle().ItemSpacing.y;
    const float all = static_cast<float>(std::max<size_t>(1, shown_.size())) * row;
    RenderRows(std::min(all, std::max(room, 3.0f * row)));
    const float under = ImGui::GetCursorPosY();
    RenderPicker();
    ui::BeginCard("##how_found");
    ImGui::TextUnformatted("How a type is found");
    Wrapped(t.text_dim, how_found_);
    ui::EndCard();
    below_ = ImGui::GetCursorPosY() - under;
}

}  // namespace gui
