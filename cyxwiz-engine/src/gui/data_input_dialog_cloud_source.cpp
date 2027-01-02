// The Data Input dialog's CyxCloud source (TOFIX164 slice 4b.1, mockup
// approved 2026-10-22): the dataset picker and file list of the signed-in
// account, the Detected line and what the graph remembers. Words and rules
// come from core/cloud_source_presentation; this file only draws and lists.
#include "node_config_dialog.h"
#include "ui_buttons.h"
#include "ui_tokens.h"
#include "../auth/auth_client.h"
#include "../core/cloud_connection.h"
#include "../core/cloud_dataset_file_format.h"
#include "../core/cloud_datasets_presentation.h"
#include "../core/data_input_parameters.h"
#include "data_input_capabilities.h"
#include "../core/engine_config.h"
#include "../network/datastream_client.h"

#include <imgui.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace gui {

namespace view = cyxwiz::cloud_source_view;

namespace {

void FieldLabel(const char* label) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    ImGui::TextColored(t.text_dim, "%s", label);
}

view::DatasetRow Listed(const network::CloudDatasetInfo& dataset) {
    view::DatasetIn in;
    in.id = dataset.id;
    in.name = dataset.name;
    in.trust = static_cast<int>(cyxwiz::cloud_datasets_view::TrustOf(dataset));
    in.size_bytes = dataset.total_size_bytes;
    in.file_count = dataset.file_count;
    return view::MakeDatasetRow(in);
}

ImVec4 ToneColor(view::Tone tone) {
    const auto& t = cyxwiz::ui::CurrentTokens();
    switch (tone) {
        case view::Tone::Accent: return t.accent;
        case view::Tone::Success: return t.success;
        case view::Tone::Warning: return t.warning;
        case view::Tone::Error: return t.error;
        default: return t.text_dim;
    }
}

}  // namespace

// What one listing thread brings back; the dialog polls it each frame.
struct DataInputDialog::CloudListTask {
    std::mutex mutex;
    bool done = false;
    bool ok = false;
    std::string error;
    std::string missing_id, missing;  // a dataset of the node that could not be added to the list, and why
    std::string dataset_id;  // for a file listing
    std::vector<view::DatasetRow> datasets;
    std::string left_out;
    std::vector<view::FileIn> files;
};

bool DataInputDialog::CloudSourceChosen() const { return source_kind_ == SourceKind::CyxCloud; }

void DataInputDialog::RefreshCloudDatasets() {
    auto client = cyxwiz::cloud::Client();
    if (!client || !client->IsConnected()) return;
    auto task = std::make_shared<CloudListTask>();
    cloud_datasets_task_ = task;
    cloud_listed_ = true;
    // The node's dataset may be another account's public one, or one that a
    // very long list leaves out.
    const std::string node_datasets[] = {cloud_remembered_.dataset_id, cloud_selected_dataset_};
    std::thread([client, task, node_datasets] {
        network::AccountDatasets account;
        const auto listed = client->ListDatasets(account);
        const bool ok = static_cast<bool>(listed);
        std::string left_out = cyxwiz::cloud_datasets_view::LeftOutText(account.datasets.size(), account.left_out);
        auto& datasets = account.datasets;
        std::string missing_id, missing;
        for (const std::string& id : node_datasets) {
            const auto is_it = [&id](const network::CloudDatasetInfo& d) { return d.id == id; };
            if (!ok || id.empty() || std::any_of(datasets.begin(), datasets.end(), is_it)) continue;
            network::CloudDatasetInfo dataset;
            std::vector<network::CloudFileInfo> files;
            const auto found = client->GetDatasetInfo(id, dataset, files);
            if (found) {
                datasets.push_back(std::move(dataset));
            } else {
                missing_id = id;
                missing = cyxwiz::cloud_datasets_view::Sentence(found);
            }
        }
        network::OwnFirst(datasets);
        std::lock_guard<std::mutex> lock(task->mutex);
        if (ok) {
            for (const auto& d : datasets) task->datasets.push_back(Listed(d));
            task->left_out = std::move(left_out);
            task->missing_id = std::move(missing_id);
            task->missing = std::move(missing);
        } else {
            task->error = cyxwiz::cloud_datasets_view::Sentence(listed);
        }
        task->ok = ok;
        task->done = true;
    }).detach();
}

void DataInputDialog::RefreshCloudFiles(const std::string& dataset_id) {
    auto client = cyxwiz::cloud::Client();
    if (!client || !client->IsConnected() || dataset_id.empty()) return;
    auto task = std::make_shared<CloudListTask>();
    task->dataset_id = dataset_id;
    cloud_files_task_ = task;
    cloud_files_.clear();
    cloud_files_of_ = dataset_id;
    cloud_files_error_.clear();
    std::thread([client, task, dataset_id] {
        network::CloudDatasetInfo info;
        std::vector<network::CloudFileInfo> files;
        const auto found = client->GetDatasetInfo(dataset_id, info, files);
        const bool ok = static_cast<bool>(found);
        std::lock_guard<std::mutex> lock(task->mutex);
        if (ok) {
            for (const auto& f : files) {
                view::FileIn in;
                in.id = f.id;
                in.name = cyxwiz::CloudFileName(f.path);
                in.size_bytes = f.size_bytes;
                task->files.push_back(std::move(in));
            }
        } else {
            task->error = cyxwiz::cloud_datasets_view::Sentence(found);
        }
        task->ok = ok;
        task->done = true;
    }).detach();
}

// The dialog can stay open while somebody signs out and another account signs in: nothing that
// the first one could see stays. What the graph remembers is the graph's.
void DataInputDialog::CheckCloudAccount() {
    auto& auth = cyxwiz::auth::AuthClient::Instance();
    std::string account = auth.IsAuthenticated() ? auth.GetUserInfo().id : std::string();
    if (account == cloud_account_) return;
    cloud_account_ = std::move(account);
    cloud_datasets_task_.reset();  // an answer on its way is dropped
    cloud_files_task_.reset();
    cloud_listed_ = false;
    cloud_datasets_.clear();
    cloud_files_.clear();
    for (std::string* text : {&cloud_left_out_, &cloud_files_of_, &cloud_datasets_error_, &cloud_missing_id_, &cloud_missing_,
                              &cloud_files_error_, &cloud_selected_dataset_, &cloud_selected_file_}) {
        text->clear();
    }
    const view::View v = view::Build(CloudInput());  // another tab may be open, and its Apply asks too
    cloud_can_apply_ = v.can_apply;
    cloud_apply_blocked_reason_ = v.apply_blocked_reason;
}

void DataInputDialog::PollCloudLists() {
    // A lock guard does not keep its mutex alive. Retain a task owner until
    // after unlocking, even when this is the worker's last remaining owner.
    if (auto task = cloud_datasets_task_) {
        bool done = false;
        {
            std::lock_guard<std::mutex> lock(task->mutex);
            done = task->done;
            if (done) {
                cloud_datasets_error_ = task->ok ? std::string() : task->error;
                if (task->ok) {
                    cloud_datasets_ = std::move(task->datasets);
                    cloud_left_out_ = std::move(task->left_out);
                    cloud_missing_id_ = std::move(task->missing_id);
                    cloud_missing_ = std::move(task->missing);
                }
            }
        }
        if (done) {
            cloud_datasets_task_.reset();
            // A reopened node: highlight what the graph remembers and list its files.
            if (cloud_selected_dataset_.empty() && cloud_remembered_.Any()) {
                for (const auto& d : cloud_datasets_) {
                    if (d.id == cloud_remembered_.dataset_id) {
                        cloud_selected_dataset_ = d.id;
                        cloud_selected_file_ = cloud_remembered_.file_id;
                    }
                }
            }
            if (task->ok && !cloud_selected_dataset_.empty() &&
                (cloud_files_of_ != cloud_selected_dataset_ || !cloud_files_error_.empty())) {
                RefreshCloudFiles(cloud_selected_dataset_);
            }
        }
    }
    if (auto task = cloud_files_task_) {
        bool done = false;
        {
            std::lock_guard<std::mutex> lock(task->mutex);
            done = task->done;
            if (done && task->dataset_id == cloud_selected_dataset_) {
                if (task->ok) {
                    cloud_files_ = std::move(task->files);
                    cloud_files_error_.clear();
                } else {
                    cloud_files_error_ = task->error;
                }
            }
        }
        if (done) cloud_files_task_.reset();
    }
}

view::Input DataInputDialog::CloudInput() const {
    view::Input in;
    auto& auth = cyxwiz::auth::AuthClient::Instance();
    in.signed_in = auth.IsAuthenticated();
    if (in.signed_in) in.account = auth.GetUserInfo().email;
    auto client = cyxwiz::cloud::Client();
    in.browser_opened = client != nullptr;
    in.connected = in.signed_in && client != nullptr && client->IsConnected() && client->HasAuthToken();
    in.gateway = cyxwiz::core::EngineConfig::Instance().GetCloudGatewayAddress();
    in.connect_error = cyxwiz::cloud::LastConnectError();
    in.loading_datasets = cloud_datasets_task_ != nullptr;
    in.datasets_error = cloud_datasets_error_;
    // Only for as long as the node uses it, or it is chosen.
    if (cloud_missing_id_ == cloud_remembered_.dataset_id || cloud_missing_id_ == cloud_selected_dataset_)
        in.missing = cloud_missing_;
    in.left_out = cloud_left_out_;
    in.datasets = cloud_datasets_;
    in.selected_dataset_id = cloud_selected_dataset_;
    in.loading_files = cloud_files_task_ != nullptr;
    if (cloud_files_of_ == cloud_selected_dataset_) {
        in.files = cloud_files_;
        in.files_error = cloud_files_error_;
    }
    in.selected_file_id = cloud_selected_file_;
    in.remembered = cloud_remembered_;
    return in;
}

void DataInputDialog::RenderCloudSource() {
    const auto& t = cyxwiz::ui::CurrentTokens();
    PollCloudLists();
    const view::Input input = CloudInput();
    if (input.connected && !cloud_listed_) RefreshCloudDatasets();
    const view::View v = view::Build(input);
    cloud_can_apply_ = v.can_apply;
    cloud_apply_blocked_reason_ = v.apply_blocked_reason;

    // The connection line, beside the source control when there is room.
    cyxwiz::ui::NextInRow(v.connection.c_str(), cyxwiz::ui::ButtonSize::Small, true);
    ImGui::TextColored(ToneColor(v.connection_tone), "%s", v.connection.c_str());
    if (v.offer_try_again) {
        ImGui::SameLine();
        if (cyxwiz::ui::LinkButton("Try again")) {
            if (auto client = cyxwiz::cloud::Client()) {
                if (client->Connect(input.gateway)) cyxwiz::cloud::SetLastConnectError({});
                else cyxwiz::cloud::SetLastConnectError(client->GetLastError());
            }
            cloud_listed_ = false;
        }
    }
    if (v.offer_open_browser) {
        // On the next line when the row, which holds four source choices, has
        // no room left for it.
        const char* hint = "(upload with the command: cyxcloud dataset put)";
        cyxwiz::ui::NextInRow(hint, cyxwiz::ui::ButtonSize::Small, true);
        ImGui::TextColored(t.text_faint, "%s", hint);
    }

    if (input.connected) {
        // Dataset picker and the files of the chosen dataset, side by side.
        if (ImGui::BeginTable("##cloud_pick", 2, ImGuiTableFlags_SizingStretchSame)) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            FieldLabel("Dataset");
            ImGui::SetNextItemWidth(-FLT_MIN);
            if (ImGui::BeginCombo("##cloud_dataset", v.dataset_name.empty() ? "Pick a dataset" : v.dataset_name.c_str())) {
                ImGuiListClipper rows;
                rows.Begin(static_cast<int>(cloud_datasets_.size()));
                while (rows.Step()) {
                    for (int i = rows.DisplayStart; i < rows.DisplayEnd; ++i) {
                        const auto& row = cloud_datasets_[i];
                        ImGui::PushID(row.id.c_str());
                        if (ImGui::Selectable(row.name.c_str(), row.id == cloud_selected_dataset_)) {
                            cloud_selected_dataset_ = row.id;
                            cloud_selected_file_.clear();
                            cloud_files_.clear();
                            RefreshCloudFiles(row.id);
                            has_changes_ = true;
                        }
                        ImGui::SameLine();
                        ImGui::TextColored(t.text_dim, "%s \xC2\xB7 %s", row.trust.c_str(), row.meta.c_str());
                        ImGui::PopID();
                    }
                }
                ImGui::EndCombo();
            }
            if (!v.datasets_hint.empty()) {
                ImGui::PushTextWrapPos(0.0f);
                ImGui::TextColored(t.text_faint, "%s", v.datasets_hint.c_str());
                ImGui::PopTextWrapPos();
            }
            if (cyxwiz::ui::LinkButton("Refresh")) RefreshCloudDatasets();

            ImGui::TableSetColumnIndex(1);
            FieldLabel("File in the dataset");
            if (!v.files_hint.empty()) {
                ImGui::TextColored(t.text_faint, "%s", v.files_hint.c_str());
            }
            for (const auto& row : v.files) {
                ImGui::PushID(row.id.c_str());
                if (!row.trainable) ImGui::PushStyleColor(ImGuiCol_Text, t.text_faint);
                if (ImGui::Selectable(row.name.c_str(), row.selected)) {
                    cloud_selected_file_ = row.id;
                    has_changes_ = true;
                }
                if (!row.trainable) ImGui::PopStyleColor();
                ImGui::SameLine();
                ImGui::TextColored(t.text_dim, "%s", row.meta.c_str());
                ImGui::PopID();
            }
            ImGui::EndTable();
        }
    }

    if (!v.detected.empty()) {
        FieldLabel("Detected");
        ImGui::TextUnformatted(v.detected.c_str());
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "%s", v.detected_note.c_str());
        ImGui::PopTextWrapPos();
    }

    if (!v.remembered.empty()) {
        FieldLabel("What the graph remembers");
        if (ImGui::BeginTable("##cloud_remembered", 2, ImGuiTableFlags_SizingStretchSame)) {
            for (const auto& pair : v.remembered) {
                ImGui::TableNextColumn();
                ImGui::TextColored(t.text_dim, "%s", pair.key.c_str());
                ImGui::SameLine();
                ImGui::TextUnformatted(pair.value.c_str());
            }
            ImGui::EndTable();
        }
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "%s", v.remembered_note.c_str());
        ImGui::PopTextWrapPos();
    }

    ImGui::Spacing();
    ImGui::TextColored(t.text_faint,
                       "Columns and the row use (table, text, token tagging, time series) come with the first "
                       "sample read; a node trains from the file as it is.");
}

void DataInputDialog::ApplyCloudSource() {
    if (!node_) return;
    const view::View v = view::Build(CloudInput());
    if (!v.can_apply) {
        apply_success_ = false;
        apply_status_message_ = v.apply_blocked_reason;
        return;
    }
    view::Remembered chosen;
    for (const auto& d : cloud_datasets_) {
        if (d.id == cloud_selected_dataset_) {
            chosen.dataset_id = d.id;
            chosen.dataset_name = d.name;
        }
    }
    for (const auto& f : cloud_files_) {
        if (f.id == cloud_selected_file_) {
            chosen.file_id = f.id;
            chosen.file_name = f.name;
            chosen.size_bytes = static_cast<uint64_t>(f.size_bytes);
        }
    }
    // A local dataset this node loaded before the switch is let go.
    if (!loaded_dataset_name_.empty()) UnloadDataset();

    auto& p = node_->parameters;
    p["source_type"] = "cloud";
    p["cloud_dataset_id"] = chosen.dataset_id;
    p["cloud_dataset_name"] = chosen.dataset_name;
    p["cloud_file_id"] = chosen.file_id;
    p["cloud_file_name"] = chosen.file_name;
    p["cloud_size_bytes"] = std::to_string(chosen.size_bytes);
    p["file_type"] = cyxwiz::CloudFileExtensionLower(chosen.file_name) == ".parquet" ? "parquet" : "arrow";
    p["file_category"] = "tabular";
    p["configured"] = "true";
    p["data_loaded"] = "false";
    p.erase("file_path");
    p.erase("folder_path");
    p.erase("type");
    for (const char* key : cyxwiz::data_input_origin::kKeys) p.erase(key);  // they are of a file on this computer
    if (p["dataset_name"].empty() || p["dataset_name"] != loaded_dataset_name_) {
        p["dataset_name"] = data_input::GenerateDatasetName(chosen.file_name, "");
    }
    node_->description = chosen.file_name + " (CyxCloud)";

    cloud_remembered_ = chosen;
    loaded_dataset_name_.clear();
    data_load_state_ = DataLoadState::NotLoaded;
    apply_success_ = true;
    apply_in_progress_ = false;
    apply_status_message_ = view::ApplyMessage(chosen);
    CommitApplied();
    has_changes_ = false;
    spdlog::info("Data Input '{}': CyxCloud file {} ({}) in dataset {} ({}), {} bytes", node_->name, chosen.file_name,
                 chosen.file_id, chosen.dataset_name, chosen.dataset_id, chosen.size_bytes);
}

}  // namespace gui
