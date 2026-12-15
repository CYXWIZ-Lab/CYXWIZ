#include "create_node_dialog.h"

#include "../python_bundle_ui.h"
#include "../python_node_calls.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../../scripting/scripting_engine.h"

#include <imgui.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace cyxwiz {

namespace fs = std::filesystem;

namespace {

constexpr const char* kPopup = "Create node from script###CreateNodeFromScript";

std::vector<CreateNodeFound> ParseFound(const std::string& text) {
    std::vector<CreateNodeFound> found;
    const auto list = nlohmann::json::parse(text);
    for (const auto& node : list) {
        CreateNodeFound f;
        f.name = node.value("name", "");
        f.version = node.value("version", "");
        f.category = node.value("category", "");
        const std::string tier = node.value("tier", "");
        f.term = tier == "term";
        f.tier = tier == "activation" ? "f and df" : tier == "loss" ? "loss" : f.term ? node.value("role", "") + " term" : "module";
        std::string in;
        std::string out;
        for (const auto& pin : node.value("inputs", nlohmann::json::array())) in += (in.empty() ? "" : ", ") + pin.value("name", "");
        for (const auto& pin : node.value("outputs", nlohmann::json::array())) out += (out.empty() ? "" : ", ") + pin.value("name", "");
        f.size = node.value("size", 1);
        f.pins = f.term ? PythonTermNumbers(f.size) : in + " -> " + out;
        for (const auto& p : node.value("parameters", nlohmann::json::array())) {
            std::vector<std::string> choices;
            for (const auto& c : p.value("choices", nlohmann::json::array())) {
                if (c.is_string()) choices.push_back(c.get<std::string>());
            }
            f.settings.push_back(CreateNodeSettingText(p.value("name", ""), p.value("type", ""), p.value("default", ""),
                                                       p.value("validation", ""), choices));
        }
        found.push_back(std::move(f));
    }
    return found;
}

}  // namespace

void CreateNodeDialog::Open(const fs::path& script, std::shared_ptr<scripting::ScriptingEngine> engine) {
    if (pending_.valid()) pending_.wait();  // a call left running by Cancel
    pending_ = {};
    call_ = Call::None;
    script_ = script;
    engine_ = std::move(engine);
    inputs_ = CreateNodeInputs{};
    inputs_.script_name = script.filename().string();
    inputs_.bundle_name = SuggestBundleName(inputs_.script_name);
    inputs_.project_nodes = python_ui::CurrentRoots().project_nodes;
    std::snprintf(name_buf_, sizeof(name_buf_), "%s", inputs_.bundle_name.c_str());
    popup_requested_ = true;

    std::string error;
    if (!engine_ || !engine_->StartPython(&error)) {
        inputs_.stage = CreateNodeStage::Failed;
        inputs_.error = error.empty() ? std::string("Python did not start") : error;
        return;
    }
    StartInspect();
}

std::string CreateNodeDialog::RunningStep() const {
    if (!pending_.valid() || pending_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) return {};
    const char* step = call_ == Call::Inspect ? "Reading " : call_ == Call::Check ? "Checking " : "Writing the node from ";
    return step + script_.filename().string();
}

void CreateNodeDialog::StartInspect() {
    inputs_.stage = CreateNodeStage::Inspecting;
    call_ = Call::Inspect;
    pending_ = python_calls::CallNodes("_engine_inspect", script_.string());
}

void CreateNodeDialog::StartCheck() {
    inputs_.stage = CreateNodeStage::Checking;
    call_ = Call::Check;
    pending_ = python_calls::CallNodes("_engine_check", script_.string());
}

void CreateNodeDialog::StartWrite() {
    inputs_.stage = CreateNodeStage::Writing;
    call_ = Call::Write;
    std::error_code ec;
    fs::create_directories(inputs_.project_nodes, ec);
    pending_ = python_calls::CallNodes("_engine_bundle", script_.string(), inputs_.project_nodes.string(),
                                       inputs_.bundle_name);
}

void CreateNodeDialog::Collect() {
    if (!pending_.valid() || pending_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    const auto [ok, text] = pending_.get();
    const Call call = call_;
    call_ = Call::None;
    if (!ok) {
        inputs_.stage = CreateNodeStage::Failed;
        inputs_.error = text;
        spdlog::warn("Create node from script ({}): {}", inputs_.script_name, text.substr(0, text.find('\n')));
        return;
    }
    try {
        if (call == Call::Inspect) {
            inputs_.nodes = ParseFound(text);
            inputs_.stage = inputs_.nodes.empty() ? CreateNodeStage::NoNodes : CreateNodeStage::Found;
        } else if (call == Call::Check) {
            for (const auto& r : nlohmann::json::parse(text)) {
                const std::string name = r.value("name", "");
                for (auto& node : inputs_.nodes) {
                    if (node.name != name) continue;
                    node.checked = true;
                    node.check = node.term ? PythonTermCheckLine(node.size, r.value("status", ""), r.value("where", ""),
                                                                 r.value("error", ""), node.kind)
                                           : PythonCheckLine(r.value("status", ""), r.value("max_relative_error", 0.0),
                                                             r.value("where", ""), r.value("error", ""), node.kind);
                }
            }
            inputs_.stage = CreateNodeStage::Checked;
        } else if (call == Call::Write) {
            std::string error;
            if (!python_calls::FinishCreatedBundle(fs::path(text), &error)) {
                inputs_.stage = CreateNodeStage::Failed;
                inputs_.error = error;
                return;
            }
            inputs_.written_folder = text;
            inputs_.stage = CreateNodeStage::Written;
            spdlog::info("Created Python node bundle {} from {}", text, inputs_.script_name);
        }
    } catch (const std::exception& e) {
        inputs_.stage = CreateNodeStage::Failed;
        inputs_.error = std::string("Unexpected answer from pycyxwiz: ") + e.what();
    }
}

void CreateNodeDialog::Render() {
    if (popup_requested_) {
        ImGui::OpenPopup(kPopup);
        popup_requested_ = false;
        open_ = true;
    }
    Collect();
    ui::DialogOptions options;
    options.size = ImVec2(620.0f, 520.0f);
    if (!ui::BeginDialog(kPopup, options)) {
        open_ = false;
        return;
    }
    const ui::Tokens& t = ui::CurrentTokens();
    inputs_.bundle_name = name_buf_;
    const CreateNodeView view = BuildCreateNodeView(inputs_);

    ImGui::TextUnformatted(view.title.c_str());
    ImGui::Spacing();
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(view.lead.c_str());
    ImGui::PopTextWrapPos();
    ImGui::Spacing();

    for (const auto& node : inputs_.nodes) {
        if (inputs_.stage == CreateNodeStage::Written || inputs_.stage == CreateNodeStage::Failed) break;
        ImGui::PushID(node.name.c_str());
        ui::BeginCard(node.name.c_str());
        ImGui::TextUnformatted(node.name.c_str());
        ImGui::SameLine();
        const std::string facts = node.version + " \xC2\xB7 " +
                                  (node.category.empty() ? std::string() : node.category + " \xC2\xB7 ") + node.tier;
        ImGui::TextColored(t.text_dim, "%s", facts.c_str());
        const std::string check = node.checked ? node.check : std::string("Not checked yet");
        const ImVec4 colour = !node.checked ? ui::StatusStyleFor(ui::Status::NotVerifiedYet, t).colour
                              : node.kind == PythonCheckKind::Passed ? ui::StatusStyleFor(ui::Status::Verified, t).colour
                              : node.kind == PythonCheckKind::Failed ? ui::StatusStyleFor(ui::Status::Failed, t).colour
                                                                     : ui::StatusStyleFor(ui::Status::NotVerifiedYet, t).colour;
        ui::SameLineRight(ImGui::CalcTextSize(check.c_str()).x);
        ImGui::TextColored(colour, "%s", check.c_str());
        std::string detail = node.pins;
        if (node.settings.empty()) {
            detail += " \xC2\xB7 no settings";
        } else {
            for (const auto& s : node.settings) detail += " \xC2\xB7 " + s;
        }
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(t.text_dim, "%s", detail.c_str());
        ImGui::PopTextWrapPos();
        ui::EndCard();
        ImGui::PopID();
    }

    if (view.show_name) {
        ImGui::Spacing();
        ui::FieldLabel("Bundle name");
        ImGui::BeginDisabled(view.busy);
        ImGui::InputText("##bundle_name", name_buf_, sizeof(name_buf_));
        ImGui::EndDisabled();
        if (!view.name_error.empty()) ImGui::TextColored(t.caution, "%s", view.name_error.c_str());
        if (!view.target.empty()) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(t.text_dim, "Writes to %s", view.target.c_str());
            ImGui::PopTextWrapPos();
        }
    }
    if (!view.note.empty()) {
        ImGui::Spacing();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextColored(inputs_.stage == CreateNodeStage::Failed ? t.caution : t.text_dim, "%s", view.note.c_str());
        ImGui::PopTextWrapPos();
    }

    const bool closes = view.primary_label == "Close";
    const char* reason = view.primary_disabled_reason.empty() ? nullptr : view.primary_disabled_reason.c_str();
    const auto result = ui::EndDialog(view.primary_label.c_str(), closes ? nullptr : "Cancel", view.primary_enabled,
                                      reason, false, /*close_on_primary=*/closes);
    if (result == ui::DialogResult::Primary && !closes) {
        if (inputs_.stage == CreateNodeStage::Found) {
            StartCheck();
        } else if (inputs_.stage == CreateNodeStage::Checked) {
            StartWrite();
        }
    }
    if (result != ui::DialogResult::None && (closes || result == ui::DialogResult::Secondary)) open_ = false;
}

}  // namespace cyxwiz
