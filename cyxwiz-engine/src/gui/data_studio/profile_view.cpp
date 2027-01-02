#include "profile_view.h"

#include "image_profile_view.h"
#include "sound_profile_view.h"

#include "../../core/async_task_manager.h"
#include "../../core/column_role_store.h"
#include "../../core/data_registry.h"
#include "../../core/dataset_catalog.h"
#include "../../core/graph_compiler_dataset_hooks.h"
#include "../../core/session_query_service.h"
#include "../../core/sound_index_service.h"
#include "../icons.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"

#include <imgui.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <sstream>

namespace cyxwiz {

namespace {

std::string Thousands(size_t n) {
    std::string s = std::to_string(n);
    for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) s.insert(static_cast<size_t>(i), ",");
    return s;
}

std::string Short(double v) {
    if (!std::isfinite(v)) return "";
    char buf[32];
    if (std::fabs(v) >= 1e6) std::snprintf(buf, sizeof(buf), "%.3g", v);
    else if (std::fabs(v - std::round(v)) < 1e-9) std::snprintf(buf, sizeof(buf), "%.0f", v);
    else std::snprintf(buf, sizeof(buf), "%.4g", v);
    return buf;
}

std::string Percent(size_t part, size_t whole) {
    if (whole == 0) return "0%";
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%.1f%%", 100.0 * static_cast<double>(part) / static_cast<double>(whole));
    return buf;
}

ImVec4 RoleColour(ColumnRole role) {
    const ui::Tokens& t = ui::CurrentTokens();
    switch (role) {
        case ColumnRole::Target: return t.success;
        case ColumnRole::Numeric: return t.series[1];
        case ColumnRole::Category: return t.series[0];
        case ColumnRole::DateTime: return t.series[2];
        // Identity roles, readable (they were faint): ID a colour no other
        // role has (series 3 is the Target green, 4 the error red), Group plain text.
        case ColumnRole::Id: return t.series[5];
        case ColumnRole::Group: return t.text;
        case ColumnRole::Ignore: return t.text_dim;  // muted, still readable
        default: return t.text_dim;
    }
}

// A role as a filled pill in its colour (no outline); true when clicked.
bool RoleChip(const char* label, const ImVec4& colour) {
    const ImVec2 ts = ImGui::CalcTextSize(label);
    const ImVec2 size(ts.x + 12.0f, ts.y + 2.0f);
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const bool clicked = ImGui::InvisibleButton("##chip", size);
    const bool hot = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(at, ImVec2(at.x + size.x, at.y + size.y), ui::ToU32(ui::WithAlpha(colour, hot ? 0.30f : 0.16f)), size.y * 0.5f);
    dl->AddText(ImVec2(at.x + 6.0f, at.y + 1.0f), ui::ToU32(colour), label);
    return clicked;
}

constexpr ColumnRole kRoles[] = {ColumnRole::Id,       ColumnRole::Group, ColumnRole::Target,   ColumnRole::Numeric,
                                 ColumnRole::Category, ColumnRole::DateTime, ColumnRole::Text, ColumnRole::FilePath,
                                 ColumnRole::Weight,   ColumnRole::Ignore};

}  // namespace

ProfileView::ProfileView() = default;

ProfileView::~ProfileView() {
    if (task_id_) AsyncTaskManager::Instance().Cancel(task_id_);
}

std::string ProfileView::SourceKey() const {
    return RoleSourceKey(source_path_, shown_.empty() ? dataset_ : shown_);
}

void ProfileView::SetActiveDataset(const std::string& dataset_name) {
    if (dataset_name == dataset_ && profile_) return;
    dataset_ = dataset_name;
    shown_.clear();
    source_path_.clear();
    target_column_.clear();
    profile_.reset();
    contract_ = {};
    selected_ = -1;
    error_.clear();
    generation_ = 0;
    own_ = Own::None;
    show_sounds_ = false;
    Reprofile();
}

void ProfileView::Reprofile() {
    // A retired worker may already have queued its completion. Invalidate
    // that delivery even when this selection needs no replacement task.
    const uint64_t ticket = ++profile_ticket_;
    if (task_id_) AsyncTaskManager::Instance().Cancel(task_id_);
    task_id_ = 0;
    if (dataset_.empty()) return;
    const auto entry = DatasetCatalog::Instance().Resolve(dataset_);
    if (!entry) {
        error_ = "'" + dataset_ + "' is no longer loaded.";
        return;
    }
    const auto& registry = DataRegistry::Instance();
    own_ = registry.IsImageDataset(dataset_) ? Own::Images : registry.IsAudioDataset(dataset_) ? Own::Recordings : Own::None;
    if (own_ == Own::Images) {
        if (!image_) image_ = std::make_unique<ImageProfileView>();
        image_->SetDataset(dataset_);
    }
    if (own_ != Own::None) {
        error_.clear();
        return;
    }
    if (entry->storage != DatasetStorageKind::InMemoryArrow && entry->storage != DatasetStorageKind::DiskBackedParquet) {
        error_ = std::string("This dataset is ") + StorageText(entry->storage) + ": it has no columns to profile.";
        return;
    }
    shown_ = entry->Shown();
    source_path_ = entry->source_path;
    target_column_ = entry->target_column;
    generation_ = entry->generation;
    error_.clear();
    ProfileOptions options;
    if (const auto* s = ProjectColumnRoles().Find(SourceKey())) options.missing_text = s->missing_text;
    const std::string table = dataset_;
    std::weak_ptr<int> alive = alive_;
    auto result = std::make_shared<DatasetProfile>();
    // The table this profile is of: its numbers are kept for the column check
    // only if that table is still the one loaded when it ends.
    std::weak_ptr<const void> profiled_table = GraphTableIdentity(table);
    task_id_ = AsyncTaskManager::Instance().RunAsync(
        "Profile " + shown_,
        [table, options, result](LambdaTask& task) {
            ProfileOptions opts = options;
            opts.should_stop = [&task] { return task.ShouldStop(); };
            opts.progress = [&task](float f, const std::string& what) { task.ReportProgress(f, what); };
            *result = ProfileTable(table, [](const QueryRequest& r) { return SessionQueryService::Instance().RunNow(r); }, opts);
            if (!result->ok()) task.MarkFailed(result->error);
        },
        nullptr,
        [this, alive, result, ticket, table, profiled_table](bool /*success*/, const std::string& /*message*/) {
            if (result->ok()) KeepProfileForColumnCheck(table, profiled_table, *result);
            if (alive.expired() || ticket != profile_ticket_) return;
            task_id_ = 0;
            if (!result->ok()) {
                error_ = result->error == "Cancelled." ? std::string() : result->error;
                return;
            }
            profile_ = result;
            std::time_t now = std::time(nullptr);
            char buf[16];
            std::strftime(buf, sizeof(buf), "%H:%M", std::localtime(&now));
            profiled_at_ = buf;
            RebuildContract();
            if (!pending_select_.empty()) SelectColumn(pending_select_);
            spdlog::info("[Data Studio] Profiled '{}': {} rows, {} columns in {:.0f} ms{}", shown_, profile_->rows, profile_->columns.size(),
                         profile_->elapsed_ms, profile_->exact ? "" : " (approximate)");
        },
        alive_);
}

std::map<std::string, std::vector<std::string>> ProfileView::MissingTexts() const {
    if (const auto* s = ProjectColumnRoles().Find(SourceKey())) return s->missing_text;
    return {};
}

void ProfileView::SelectColumn(const std::string& column) {
    selected_ = -1;
    show_sounds_ = false;
    pending_select_ = column;
    if (!profile_) return;  // picked when the profile arrives
    pending_select_.clear();
    for (size_t i = 0; i < profile_->columns.size(); ++i)
        if (profile_->columns[i].facts.name == column) selected_ = static_cast<int>(i);
}

void ProfileView::RebuildContract() {
    if (!profile_) return;
    std::map<std::string, ColumnRole> contract_roles;
    if (!target_column_.empty()) contract_roles[target_column_] = ColumnRole::Target;
    contract_ = BuildContract(SourceKey(), profile_->Facts(), contract_roles, ProjectColumnRoles().RolesFor(SourceKey()));
}

void ProfileView::SyncRolesToNode() {
    if (data_input_node_ < 0 || !node_writer_ || dataset_.empty()) return;
    // The user's roles for this file, as the compiler reads them ({"column": "id"}).
    nlohmann::json roles = nlohmann::json::object();
    for (const auto& [column, role] : ProjectColumnRoles().RolesFor(SourceKey())) roles[column] = RoleId(role);
    const std::string value = roles.empty() ? std::string() : roles.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    if (value != node_roles_ && !node_writer_(data_input_node_, {{"column_roles", value}})) {
        spdlog::warn("Column roles: the Data Input node {} did not take column_roles", data_input_node_);
        return;
    }
    node_roles_ = value;
    node_known_as_ = SourceKey();
}

void ProfileView::SetDataInputNode(int node_id, const std::string& node_roles) {
    const bool known = node_id == data_input_node_ && !node_known_as_.empty() && node_known_as_ == SourceKey();
    if (known && node_roles == node_roles_) return;
    data_input_node_ = node_id;
    node_roles_ = node_roles;
    node_known_as_.clear();
    if (node_id < 0 || !profile_ || source_path_.empty()) return;
    if (!known && node_roles.empty()) {
        SyncRolesToNode();
        return;
    }
    // Undo, the Data Input's Columns page or another computer wrote them.
    auto roles = RolesFromText(node_roles);
    if (!roles) return;  // Compile says so; choosing a role here writes them again
    node_known_as_ = SourceKey();
    auto& store = ProjectColumnRoles();
    if (store.TakeRoles(node_known_as_, std::move(*roles))) {
        save_error_.clear();
        if (!store.Save(&save_error_)) spdlog::warn("Column roles: {}", save_error_);
    }
    // Whoever wrote them may have written the project's record too.
    RebuildContract();
}

void ProfileView::Render() {
    const ui::Tokens& t = ui::CurrentTokens();
    // The data changed (re-loaded) or the graph's target changed: profile again / rebuild.
    if (!dataset_.empty() && !IsRunning()) {
        if (const auto entry = DatasetCatalog::Instance().Resolve(dataset_)) {
            if (profile_ && entry->generation != generation_ && entry->generation != 0) Reprofile();
            else if (entry->target_column != target_column_) {
                target_column_ = entry->target_column;
                RebuildContract();
            }
        }
    }
    if (dataset_.empty()) {
        ImGui::TextColored(t.text_dim, "Pick a dataset in the list on the left to profile it.");
        return;
    }
    const auto own = [this](auto& view) {
        view.SetLiveCompile(live_compile_);
        view.SetNodeWriter(node_writer_);
        view.SetShowNode(show_node_);
        view.Render();
    };
    if (own_ == Own::Images) return own(*image_);
    bool sounds = own_ == Own::Recordings;
    if (const std::string column = sounds ? std::string() : SoundColumnOf(dataset_); !column.empty()) {
        const std::string recordings = "Recordings of '" + column + "'";
        const char* const of[] = {"Columns", recordings.c_str()};
        int shown = show_sounds_;
        if (ui::SegmentedControl("##profile_of", of, 2, &shown)) show_sounds_ = shown == 1;
        sounds = show_sounds_;
        ImGui::Spacing();
    }
    if (sounds) {
        if (!sound_) sound_ = std::make_unique<SoundProfileView>();
        sound_->SetDataset(dataset_);
        sound_->SetShowCheck(on_samples);
        sound_->SetFix(on_fix);
        return own(*sound_);
    }
    RenderOverview();
    if (!profile_) return;
    ImGui::Spacing();
    const float detail_w = std::min(380.0f, ImGui::GetContentRegionAvail().x * 0.34f);
    const float table_w = ImGui::GetContentRegionAvail().x - detail_w - ImGui::GetStyle().ItemSpacing.x;
    ImGui::BeginChild("##profile_columns", ImVec2(table_w, 0), ImGuiChildFlags_None);
    RenderColumns(table_w);
    ImGui::EndChild();
    ImGui::SameLine();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, t.plot_bg);
    ImGui::BeginChild("##profile_detail", ImVec2(0, 0), ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::PopStyleColor();
    RenderDetail();
    ImGui::EndChild();
}

void ProfileView::RenderOverview() {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(shown_.empty() ? dataset_.c_str() : shown_.c_str());
    if (profile_) {
        ImGui::SameLine();
        ImGui::TextColored(t.text_dim, "%s rows \xC2\xB7 %zu columns \xC2\xB7 profiled %s in %.1f s (%s)", Thousands(profile_->rows).c_str(),
                           profile_->columns.size(), profiled_at_.c_str(), profile_->elapsed_ms / 1000.0,
                           profile_->exact ? "exact" : "approximate distinct counts and quartiles");
    }
    ImGui::SameLine();
    if (ui::SecondaryButton(ICON_FA_ROTATE " Profile again", !IsRunning(), "Profiling now")) Reprofile();
    if (IsRunning()) {
        ImGui::SameLine();
        ImGui::TextColored(t.info, ICON_FA_SPINNER " Profiling (Background Tasks shows the steps)");
    }
    if (!error_.empty()) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.error, "%s", error_.c_str());
        ImGui::PopTextWrapPos();
    }
    if (!profile_) return;
    // Role counts, missing cells, duplicates, quality (kept from Analyze).
    std::map<ColumnRole, int> counts;
    for (const auto& c : contract_.columns) ++counts[c.role];
    std::string roles;
    for (ColumnRole r : kRoles)
        if (counts[r]) roles += (roles.empty() ? "" : " \xC2\xB7 ") + std::string(RoleLabel(r)) + " " + std::to_string(counts[r]);
    const size_t cells = profile_->rows * profile_->columns.size();
    const size_t missing = profile_->MissingCells();
    const double missing_pct = cells ? 100.0 * static_cast<double>(missing) / static_cast<double>(cells) : 0.0;
    // One row while it fits; in a narrow panel a part that does not fit
    // starts the next line.
    const float right_edge = ImGui::GetCursorScreenPos().x + ImGui::GetContentRegionAvail().x;
    const auto next = [right_edge](const std::string& text) {
        ImGui::SameLine();
        if (ImGui::GetCursorScreenPos().x + ImGui::CalcTextSize(text.c_str()).x > right_edge) ImGui::NewLine();
    };
    ImGui::TextColored(t.text_dim, "%s", roles.c_str());
    ImGui::SameLine();
    ImGui::TextColored(t.text_faint, "|");
    const std::string missing_text = "missing cells " + Percent(missing, cells);
    next(missing_text);
    ImGui::TextColored(missing ? t.warning : t.text_dim, "%s", missing_text.c_str());
    const std::string duplicates_text = profile_->duplicates_known
        ? "\xC2\xB7 duplicate rows " + Thousands(profile_->duplicate_rows)
        : std::string("\xC2\xB7 duplicate rows not counted (too many columns)");
    next(duplicates_text);
    ImGui::TextColored(profile_->duplicates_known && profile_->duplicate_rows ? t.warning : t.text_dim, "%s",
                       duplicates_text.c_str());
    const double quality = std::max(0.0, 100.0 - 2.0 * missing_pct);
    char quality_text[48];
    std::snprintf(quality_text, sizeof(quality_text), "\xC2\xB7 data quality %.0f%%", quality);
    next(quality_text);
    ImGui::TextColored(quality > 80 ? t.success : quality > 60 ? t.warning : t.error, "%s", quality_text);
    if (ImGui::IsItemHovered()) ImGui::SetTooltip("100 minus twice the share of missing cells (as Analyze computed it).");
    // Warnings: a role here that contradicts the graph; saved roles for columns that are gone.
    ImGui::PushTextWrapPos(0.0f);
    for (const auto& c : contract_.columns)
        if (c.user_conflict)
            ImGui::TextColored(t.warning, ICON_FA_TRIANGLE_EXCLAMATION " %s: set to %s here, but the graph says %s. Training keeps the Data Input label; change it there.",
                               c.name.c_str(), RoleLabel(*c.user_conflict), RoleLabel(c.role));
    if (!contract_.unmatched.empty()) {
        std::string names;
        for (const auto& n : contract_.unmatched) names += (names.empty() ? "" : ", ") + n;
        ImGui::TextColored(t.text_dim, "Saved roles for columns not in this table (kept for when they return): %s", names.c_str());
    }
    if (!save_error_.empty()) ImGui::TextColored(t.error, "%s", save_error_.c_str());
    ImGui::PopTextWrapPos();
}

void ProfileView::RenderColumns(float /*width*/) {
    const ui::Tokens& t = ui::CurrentTokens();
    auto& store = ProjectColumnRoles();
    const std::string key = SourceKey();
    if (!ImGui::BeginTable("##profile", 10,
                           ImGuiTableFlags_ScrollY | ImGuiTableFlags_ScrollX | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit |
                               ImGuiTableFlags_NoBordersInBody | ImGuiTableFlags_Resizable | ImGuiTableFlags_NoSavedSettings))
        return;
    ImGui::TableSetupScrollFreeze(1, 1);
    for (const char* h : {"column", "type", "role", "from", "values"}) ImGui::TableSetupColumn(h);
    ImGui::TableSetupColumn("missing", ImGuiTableColumnFlags_WidthFixed, ImGui::CalcTextSize("888,888 (88.8%)").x);
    for (const char* h : {"mean", "std", "median", "outliers"}) ImGui::TableSetupColumn(h);
    ImGui::TableHeadersRow();
    ImGuiListClipper clipper;
    clipper.Begin(static_cast<int>(profile_->columns.size()));
    while (clipper.Step())
        for (int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i) {
            const ProfiledColumn& c = profile_->columns[static_cast<size_t>(i)];
            const ColumnContract* cc = contract_.Find(c.facts.name);
            ImGui::TableNextRow();
            ImGui::PushID(i);
            ImGui::TableSetColumnIndex(0);
            ui::PushListRowColours();
            if (ImGui::Selectable(c.facts.name.c_str(), selected_ == i, ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowOverlap))
                selected_ = i;
            ui::PopListRowColours();
            ImGui::TableSetColumnIndex(1);
            ImGui::TextColored(t.text_dim, "%s", cc ? cc->type.c_str() : c.sql_type.c_str());
            ImGui::TableSetColumnIndex(2);
            if (cc) {
                // The role as a chip; click to change (contract roles cannot be changed here).
                const ImVec4 col = RoleColour(cc->role);
                const bool settable = roles_editable_ && cc->source != RoleSource::Contract;
                const std::string chip = std::string(RoleLabel(cc->role)) + (settable ? " " ICON_FA_CARET_DOWN : "");
                if (RoleChip(chip.c_str(), col) && settable) ImGui::OpenPopup("##role");
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip(cc->source == RoleSource::Contract ? "%s (the graph sets it: change the Data Input label to change it)"
                                      : settable                         ? "%s. Click to set the role."
                                                                         : "%s. Roles are set in Data Studio > Profile.",
                                      cc->reason.c_str());
                if (ImGui::BeginPopup("##role")) {
                    for (ColumnRole r : kRoles) {
                        if (r == ColumnRole::Target && !target_column_.empty()) continue;  // the graph has a target
                        if (ImGui::MenuItem(RoleLabel(r), nullptr, cc->role == r)) {
                            store.SetRole(key, c.facts.name, r);
                            store.SetSchema(key, contract_.schema_fingerprint);
                            save_error_.clear();
                            if (!store.Save(&save_error_)) spdlog::warn("Column roles: {}", save_error_);
                            RebuildContract();
                            SyncRolesToNode();
                        }
                    }
                    if (cc->source == RoleSource::User) {
                        ImGui::Separator();
                        if (ImGui::MenuItem("Back to inferred")) {
                            store.ClearRole(key, c.facts.name);
                            save_error_.clear();
                            store.Save(&save_error_);
                            RebuildContract();
                            SyncRolesToNode();
                        }
                    }
                    ImGui::EndPopup();
                }
            }
            ImGui::TableSetColumnIndex(3);
            if (cc) {
                const ImVec4 from = cc->source == RoleSource::Contract ? t.success : cc->source == RoleSource::User ? t.accent_text : t.text_faint;
                ImGui::TextColored(from, "%s", RoleSourceLabel(cc->source));
            }
            ImGui::TableSetColumnIndex(4);
            if (c.numeric) ImGui::TextColored(t.text_dim, "%s to %s", Short(c.min).c_str(), Short(c.max).c_str());
            else if (c.facts.type == ColumnFacts::Type::Temporal || (cc && cc->role == ColumnRole::DateTime && !c.min_text.empty()))
                ImGui::TextColored(t.text_dim, "%s to %s", c.min_text.c_str(), c.max_text.c_str());
            else ImGui::TextColored(t.text_dim, "%s distinct%s", Thousands(c.facts.distinct).c_str(), profile_->exact ? "" : " (about)");
            ImGui::TableSetColumnIndex(5);
            if (c.missing) {
                const std::string text = Thousands(c.missing) + " (" + Percent(c.missing, profile_->rows) + ")";
                if (on_missing) {
                    if (ui::InlineLink((text + "##missing").c_str())) on_missing(c.facts.name);
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip)) ImGui::SetTooltip("Open Missing on %s", c.facts.name.c_str());
                } else {
                    ImGui::TextColored(t.warning, "%s", text.c_str());
                }
            } else {
                ImGui::TextColored(t.text_faint, "0");
            }
            // Empty texts are not missing, but say so (362 empty statements
            // read as "0 missing", board 7).
            if (c.empty_text) {
                ImGui::SameLine();
                ImGui::TextColored(t.text_dim, "%s empty", Thousands(c.empty_text).c_str());
            }
            ImGui::TableSetColumnIndex(6);
            if (c.numeric) ImGui::TextUnformatted(Short(c.mean).c_str());
            ImGui::TableSetColumnIndex(7);
            if (c.numeric) ImGui::TextUnformatted(Short(c.std).c_str());
            ImGui::TableSetColumnIndex(8);
            if (c.numeric) ImGui::TextUnformatted(Short(c.median).c_str());
            ImGui::TableSetColumnIndex(9);
            if (c.numeric && c.outliers) {
                if (on_outliers) {
                    if (ui::InlineLink((Thousands(c.outliers) + "##outliers").c_str())) on_outliers(c.facts.name);
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip))
                        ImGui::SetTooltip("Open Outliers on %s (IQR 1.5, the rule counted here)", c.facts.name.c_str());
                } else {
                    ImGui::TextColored(t.text_dim, "%s", Thousands(c.outliers).c_str());
                }
            }
            ImGui::PopID();
        }
    ImGui::EndTable();
    // What the roles do for training (TOFIX129 D7a G1): a Data Input of the
    // graph carries them, and the batchers keep the kept-out columns away.
    ImGui::PushTextWrapPos(0.0f);
    if (data_input_node_ >= 0) {
        std::string kept_out;
        for (const auto& cc : contract_.columns)
            if (cc.source == RoleSource::User && !IsFeatureRole(cc.role) && cc.role != ColumnRole::Target && cc.name != target_column_)
                kept_out += (kept_out.empty() ? "" : ", ") + cc.name;
        if (kept_out.empty())
            ImGui::TextColored(t.text_faint, "Training reads every numeric column but the label as a feature. Set ID, Group, Weight or "
                                             "Ignore here to keep a column out: the Data Input node carries the roles, so training follows them.");
        else
            ImGui::TextColored(t.text_dim, ICON_FA_GRADUATION_CAP " Training keeps out of the features: %s (the Data Input node carries the roles). "
                                           "The split keeps the rows of one Group value in one part. Weight does not weigh rows, unless it is "
                                           "the Data Loader's Weight column.", kept_out.c_str());
    } else if (roles_editable_) {
        ImGui::TextColored(t.text_faint, "This table is not a Data Input of the graph: roles set here guide dashboards, plots and ML readiness, "
                                         "not training.");
    }
    ImGui::PopTextWrapPos();
}

void ProfileView::RenderDetail() {
    const ui::Tokens& t = ui::CurrentTokens();
    if (selected_ < 0 || selected_ >= static_cast<int>(profile_->columns.size())) {
        ImGui::TextColored(t.text_dim, "COLUMN");
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "Click a column for its distribution and values.");
        ImGui::Spacing();
        ImGui::TextColored(t.text_dim, "ROLES");
        ImGui::TextColored(t.text_faint, "contract = from the graph (the Data Input label is the target); you = set here, saved with the "
                                         "project for this file and used by dashboards and plots; inferred = guessed from the values. "
                                         "Contract first, then yours, then inferred.");
        ImGui::PopTextWrapPos();
    } else {
        const ProfiledColumn& c = profile_->columns[static_cast<size_t>(selected_)];
        const ColumnContract* cc = contract_.Find(c.facts.name);
        ImGui::TextUnformatted(c.facts.name.c_str());
        if (cc) {
            ImGui::SameLine();
            ImGui::TextColored(RoleColour(cc->role), "%s", RoleLabel(cc->role));
            ImGui::SameLine();
            ImGui::TextColored(t.text_dim, "(%s: %s)", RoleSourceLabel(cc->source), cc->reason.c_str());
        }
        // Distribution: histogram for numbers, top values otherwise.
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const float w = ImGui::GetContentRegionAvail().x, h = 110.0f;
        const ImVec2 at = ImGui::GetCursorScreenPos();
        if (!c.hist_counts.empty()) {
            size_t most = 1;
            for (size_t n : c.hist_counts) most = std::max(most, n);
            const float bw = w / static_cast<float>(c.hist_counts.size());
            for (size_t b = 0; b < c.hist_counts.size(); ++b) {
                const float bh = (h - 16) * static_cast<float>(c.hist_counts[b]) / static_cast<float>(most);
                dl->AddRectFilled(ImVec2(at.x + b * bw + 1, at.y + h - 14 - bh), ImVec2(at.x + (b + 1) * bw - 1, at.y + h - 14), ui::ToU32(t.series[1]), 1.5f);
            }
            dl->AddText(ImVec2(at.x, at.y + h - 12), ui::ToU32(t.text_dim), Short(c.min).c_str());
            const std::string hi = Short(c.max);
            dl->AddText(ImVec2(at.x + w - ImGui::CalcTextSize(hi.c_str()).x, at.y + h - 12), ui::ToU32(t.text_dim), hi.c_str());
            ImGui::Dummy(ImVec2(w, h));
            if (on_distribution && c.numeric && ui::LinkButton("More about this column")) on_distribution(c.facts.name);
        } else if (!c.top.empty()) {
            size_t most = 1;
            for (const auto& [v, n] : c.top) most = std::max(most, n);
            const float row = ImGui::GetTextLineHeightWithSpacing();
            for (size_t i = 0; i < c.top.size(); ++i) {
                const float y = at.y + row * static_cast<float>(i);
                const std::string label = c.top[i].first.size() > 18 ? c.top[i].first.substr(0, 17) + ".." : c.top[i].first;
                dl->AddText(ImVec2(at.x, y), ui::ToU32(t.text_dim), label.c_str());
                const float x0 = at.x + w * 0.42f, bw = (w * 0.58f - 50.0f) * static_cast<float>(c.top[i].second) / static_cast<float>(most);
                dl->AddRectFilled(ImVec2(x0, y + 3), ImVec2(x0 + bw, y + row - 3), ui::ToU32(t.series[0]), 2.0f);
                dl->AddText(ImVec2(x0 + bw + 4, y), ui::ToU32(t.text_dim), Thousands(c.top[i].second).c_str());
            }
            ImGui::Dummy(ImVec2(w, row * static_cast<float>(c.top.size())));
            if (c.facts.distinct > c.top.size())
                ImGui::TextColored(t.text_faint, "the %zu most frequent of %s values", c.top.size(), Thousands(c.facts.distinct).c_str());
        }
        // The figures.
        if (ImGui::BeginTable("##figures", 2, ImGuiTableFlags_SizingStretchSame)) {
            const auto row = [&](const char* name, const std::string& value) {
                ImGui::TableNextColumn();
                ImGui::TextColored(t.text_dim, "%s", name);
                ImGui::TableNextColumn();
                ImGui::TextUnformatted(value.c_str());
            };
            row("Non-missing", Thousands(c.facts.non_null));
            row("Missing", Thousands(c.missing) + (c.missing_nan ? " (" + Thousands(c.missing_nan) + " as NaN)" : std::string()) +
                               (c.missing_text ? " (" + Thousands(c.missing_text) + " as text)" : std::string()));
            if (c.empty_text) row("Empty text", Thousands(c.empty_text) + " (not counted as missing)");
            row("Distinct", Thousands(c.facts.distinct) + (profile_->exact ? "" : " (about)"));
            if (c.numeric) {
                row("Min", Short(c.min));
                row("Q1", Short(c.q1));
                row("Median", Short(c.median));
                row("Q3", Short(c.q3));
                row("Max", Short(c.max));
                row("Mean", Short(c.mean));
                row("Std", Short(c.std));
                row("Outliers (1.5 IQR)", Thousands(c.outliers));
            } else if (c.facts.type == ColumnFacts::Type::Text) {
                row("Mean length", Short(c.facts.avg_length));
                if (c.facts.date_share > 0) row("Read as dates", Percent(static_cast<size_t>(c.facts.date_share * 100), 100));
            }
            row("Type", c.sql_type);
            ImGui::EndTable();
        }
        // Texts that mean missing (saved with the project; the profile counts them as missing).
        if (!c.numeric && roles_editable_) {
            if (missing_for_ != c.facts.name) {
                missing_for_ = c.facts.name;
                std::string joined;
                if (const auto* s = ProjectColumnRoles().Find(SourceKey())) {
                    auto it = s->missing_text.find(c.facts.name);
                    if (it != s->missing_text.end())
                        for (const auto& v : it->second) joined += (joined.empty() ? "" : ", ") + v;
                }
                std::snprintf(missing_buf_, sizeof(missing_buf_), "%s", joined.c_str());
            }
            ImGui::Spacing();
            ImGui::TextColored(t.text_dim, "Treat as missing (comma separated, e.g. N/A, -, none)");
            ImGui::SetNextItemWidth(-90.0f);
            ImGui::InputText("##missing_text", missing_buf_, sizeof(missing_buf_));
            ImGui::SameLine();
            if (ui::SecondaryButton("Apply")) {
                std::vector<std::string> texts;
                std::stringstream ss(missing_buf_);
                std::string item;
                while (std::getline(ss, item, ',')) {
                    const size_t a = item.find_first_not_of(' '), b = item.find_last_not_of(' ');
                    if (a != std::string::npos) texts.push_back(item.substr(a, b - a + 1));
                }
                auto& store = ProjectColumnRoles();
                store.SetMissingText(SourceKey(), c.facts.name, texts);
                save_error_.clear();
                store.Save(&save_error_);
                Reprofile();
            }
            // A suggestion: a frequent value that looks like a missing marker.
            for (const auto& [v, n] : c.top) {
                std::string lower = v;
                for (char& ch : lower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                if ((lower == "n/a" || lower == "na" || lower == "none" || lower == "null" || lower == "-" || lower == "?") &&
                    std::string(missing_buf_).find(v) == std::string::npos) {
                    ImGui::TextColored(t.warning, "'%s' appears %s times: treat it as missing?", v.c_str(), Thousands(n).c_str());
                    break;
                }
            }
            // The texts count as missing here only; a step makes them empty
            // cells for the graph and training (TOFIX129 D7a G1).
            std::vector<std::string> saved_texts;
            if (const auto* s = ProjectColumnRoles().Find(SourceKey())) {
                if (const auto it = s->missing_text.find(c.facts.name); it != s->missing_text.end()) saved_texts = it->second;
            }
            if (!saved_texts.empty()) {
                ImGui::PushTextWrapPos(0.0f);
                ImGui::TextColored(t.text_faint, "Counted as missing in Explore and dashboards only; the cells still hold the texts.");
                ImGui::PopTextWrapPos();
                const char* reason = !on_make_empty ? "Prepare is not available" : nullptr;
                if (ui::SecondaryButton("Make them empty in Prepare", reason == nullptr, reason)) make_empty_message_ = on_make_empty(c.facts.name, saved_texts);
                if (reason == nullptr && ImGui::IsItemHovered(ImGuiHoveredFlags_ForTooltip))
                    ImGui::SetTooltip("Adds an SQL step after the data in use that turns these texts in %s into empty cells, as a step on the way to "
                                      "training: Missing's Fill and Drop steps and training then see them as missing.",
                                      c.facts.name.c_str());
                if (!make_empty_message_.empty()) {
                    ImGui::PushTextWrapPos(0.0f);
                    ImGui::TextColored(make_empty_message_.rfind("Added", 0) == 0 ? t.success : t.error, "%s", make_empty_message_.c_str());
                    ImGui::PopTextWrapPos();
                }
            }
        }
    }
    // Correlations (kept from Analyze, now computed).
    if (!profile_->correlations.empty()) {
        ImGui::Spacing();
        ImGui::TextColored(t.text_dim, "STRONGEST CORRELATIONS (Pearson)");
        for (const auto& [a, b, r] : profile_->correlations)
            ImGui::TextColored(std::fabs(r) > 0.5 ? t.text : t.text_dim, "%+.2f  %s \xC2\xB7 %s", r, a.c_str(), b.c_str());
        if (on_correlation && ui::LinkButton("See the matrix")) on_correlation();
    }
}

}  // namespace cyxwiz
