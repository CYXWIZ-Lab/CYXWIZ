#include "gui/panels/models_panel.h"

#include "core/node_questions.h"
#include "gui/icons.h"
#include "gui/look.h"
#include "gui/ui_buttons.h"
#include "gui/ui_tokens.h"
#include "gui/ui_widgets.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <utility>

namespace cyxwiz::servernode::gui {

namespace pb = cyxwiz::daemon;
namespace ui = cyxwiz::ui;

namespace {

constexpr const char* kStopDialog = "Stop this model?";
constexpr double kCopiedFor = 2.0;  // seconds
#ifdef _WIN32
constexpr bool kWindows = true;
constexpr const char* kExampleHint = "A command for PowerShell that asks this model once, with input of the right shape";
#else
constexpr bool kWindows = false;
constexpr const char* kExampleHint = "A command for a terminal that asks this model once, with input of the right shape";
#endif

float Room() { return ImGui::GetContentRegionAvail().x; }

float ButtonWide(const char* label) { return ui::ButtonWidth(label, ui::ButtonSize::Regular); }

float ButtonHigh() { return ui::ButtonHeight(ui::ButtonSize::Regular); }

ImVec4 ModelsColour() { return ui::CurrentTokens().series[1]; }
ImVec4 JobsColour() { return ui::CurrentTokens().running; }
ImVec4 FreeColour() { return ui::Mix(CurrentSurfaces().card, ui::CurrentTokens().text, 0.10f); }

}  // namespace

bool ModelsPanel::Copied(const std::string& what) const {
    return copied_ == what && ImGui::GetTime() - copied_at_ < kCopiedFor;
}

void ModelsPanel::Copy(const std::string& what, const std::string& text) {
    ImGui::SetClipboardText(text.c_str());
    copied_ = what;
    copied_at_ = ImGui::GetTime();
}

bool ModelsPanel::Render() {
    const auto& t = ui::CurrentTokens();
    bool to_settings = false;
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {0.0f, 0.0f});
    Say(Face::Page, t.text_bright, "Models");
    const auto& answers = node_.Answers();
    SayOfList(answers.models_problem, answers.models.has_value());
    if (!answers.models) {
        ImGui::PopStyleVar();
        return false;
    }
    const auto page = core::ShowModels(*answers.models, kWindows, core::TimeOf(answers, std::time(nullptr)));
    Paragraph(Face::Body, t.text_dim, page.text);
    if (!problem_.empty()) {
        Gap(12.0f);
        ui::NoticeLine(problem_, t.error);
    }
    Gap(18.0f);
    if (page.models.empty()) {
        BeginCard("##none", Room());
        Say(Face::Title, t.text_bright, "Serve a model that you trained");
        Gap(10.0f);
        if (!page.first.empty()) {
            Paragraph(Face::Body, t.text, page.first);
            Gap(12.0f);
            to_settings = ui::SecondaryButton("Open the settings", true, nullptr, ui::ButtonSize::Regular);
        } else {
            const auto step = [&](const char* number, const char* words, const char* strong = nullptr) {
                const float left = ImGui::GetCursorScreenPos().x;
                Say(Face::Body, t.text, number);
                At(Px(20.0f), left);
                if (strong) {
                    Say(Face::Body, t.text, words);
                    ImGui::SameLine(0.0f, 0.0f);
                    Say(Face::Strong, t.text_bright, strong);
                    ImGui::SameLine(0.0f, 0.0f);
                    Say(Face::Body, t.text, ".");
                } else {
                    Paragraph(Face::Body, t.text, words);
                }
                Gap(6.0f);
            };
            step("1.", "Open it in the CyxWiz Engine on this computer.");
            step("2.", "Choose ", "Deploy > Deploy to Server Node");
            step("3.", "It appears here, with the address that your programs call.");
        }
        Gap(8.0f);
        Paragraph(Face::Body, t.text_dim, page.empty);
        EndCard();
        ImGui::PopStyleVar();
        return to_settings;
    }

    Address(page.address);
    for (const auto& model : page.models) {
        Gap(18.0f);
        ImGui::PushID(model.id.c_str());
        Model(model);
        ImGui::PopID();
    }
    for (const auto& memory : page.memory) {
        Gap(18.0f);
        Memory(memory);
    }
    if (std::exchange(ask_, false)) ImGui::OpenPopup(kStopDialog);
    // The question goes with its model
    const bool there = std::any_of(page.models.begin(), page.models.end(), [&](const auto& model) { return model.id == stop_id_; });
    if (there && Agreed(kStopDialog, core::AskBeforeStopModel(stop_name_), "Stop the model", false)) Stop(stop_id_);
    ImGui::PopStyleVar();
    return to_settings;
}

void ModelsPanel::Address(const std::string& address) {
    const auto& t = ui::CurrentTokens();
    BeginCard("##address", Room());
    const std::string copy = Copied("address") ? "Copied" : ICON_FA_COPY "  Copy";
    const float left = ImGui::GetCursorScreenPos().x, top = ImGui::GetCursorScreenPos().y;
    const float width = ButtonWide(ICON_FA_COPY "  Copy"), room = Room();
    ImGui::BeginGroup();
    SayIn(room - width - Px(16.0f), Face::Small, t.text_dim, "Address for your programs");
    Gap(2.0f);
    SayIn(room - width - Px(16.0f), Face::Address, t.text_bright, address);
    ImGui::EndGroup();
    const float bottom = ImGui::GetCursorScreenPos().y;
    ImGui::SetCursorScreenPos({left + room - width, top + std::floor((bottom - top - ButtonHigh()) * 0.5f)});
    if (ui::SecondaryButton((copy + "##address").c_str(), true, nullptr, ui::ButtonSize::Regular, width)) Copy("address", address);
    ImGui::SetCursorScreenPos({left, bottom});
    ImGui::Dummy({0.0f, 0.0f});
    EndCard();
}

void ModelsPanel::Model(const core::ModelCard& model) {
    const auto& t = ui::CurrentTokens();
    const bool failed = !model.problem.empty();
    BeginCard("##model", Room());
    const float left = ImGui::GetCursorScreenPos().x, top = ImGui::GetCursorScreenPos().y, room = Room(), gap = Px(12.0f);
    const char* const last = failed ? "Remove" : "Stop";
    const std::string example = Copied(model.id) ? "Copied" : "Copy an example";
    const float last_width = ButtonWide(last);
    const float first_width = failed ? ButtonWide("Try again") : model.example.empty() ? 0.0f : WidthOf(Face::Strong, "Copy an example");
    const float actions = last_width + (first_width > 0.0f ? first_width + gap : 0.0f);

    Middle(Face::Title, ButtonHigh());
    Mark(ToneColour(model.tone), 9.0f, Face::Title);
    ImGui::SameLine(0.0f, Px(8.0f));
    const float mark = ImGui::GetCursorScreenPos().x - left;
    const float words = room - mark - actions - 2.0f * gap, state = WidthOf(Face::Body, model.state);
    // Its state goes below where the card is narrow, before the name is cut
    const bool beside = WidthOf(Face::Title, model.name) + gap + state <= words;
    SayIn(beside ? WidthOf(Face::Title, model.name) : words, Face::Title, t.text_bright, model.name);
    const ImVec4& ink = failed ? t.error : t.text_dim;
    if (beside) {
        ImGui::SameLine(0.0f, gap);
        Say(Face::Body, ink, model.state);
    }
    ImGui::SetCursorScreenPos({left + room - actions, top});
    if (failed) {
        if (ui::SecondaryButton("Try again", true, nullptr, ui::ButtonSize::Regular, first_width)) TryAgain(model.id);
        ui::Tooltip("With its file as it is now");
    } else if (first_width > 0.0f) {
        Middle(Face::Strong, ButtonHigh());
        if (Link(Face::Strong, example)) Copy(model.id, model.example);
        ui::Tooltip(kExampleHint);
    }
    ImGui::SetCursorScreenPos({left + room - last_width, top});
    if (ui::SecondaryButton(last, true, nullptr, ui::ButtonSize::Regular, last_width)) {
        problem_.clear();
        if (failed) {
            Stop(model.id);  // nothing is lost by it
        } else {
            stop_id_ = model.id;
            stop_name_ = model.name;
            ask_ = true;
        }
    }
    if (!beside) {
        ImGui::SetCursorScreenPos({left + mark, ImGui::GetCursorScreenPos().y});
        Say(Face::Body, ink, model.state);
    }
    Gap(failed ? 6.0f : 10.0f);
    if (failed) {
        Paragraph(Face::Body, t.text_dim, model.problem);
    } else {
        // Side by side, closer where the card is narrow, and then in a next line
        const auto wide = [](const auto& fact) { return std::max(WidthOf(Face::Small, fact.first), WidthOf(Face::Body, fact.second)); };
        float all = 0.0f, x = 0.0f;
        for (const auto& fact : model.facts) all += wide(fact);
        const float between = std::clamp(std::floor((room - all) / std::max(1.0f, static_cast<float>(model.facts.size()) - 1.0f)),
                                         Px(24.0f), Px(48.0f));
        for (const auto& fact : model.facts) {
            const auto& [name, value] = fact;
            const float width = wide(fact);
            if (x > 0.0f && x + width <= room) {
                At(x, left);
            } else {
                if (x > 0.0f) Gap(10.0f);
                x = 0.0f;
            }
            ImGui::BeginGroup();
            SayIn(std::min(width, room), Face::Small, t.text_dim, name);
            SayIn(std::min(width, room), Face::Body, t.text, value);
            ImGui::EndGroup();
            if (name == "Memory") ui::Tooltip(model.memory_hint.c_str());
            x += width + between;
        }
    }
    EndCard();
}

void ModelsPanel::Memory(const core::SharedMemory& memory) {
    const auto& t = ui::CurrentTokens();
    ImGui::PushID(memory.device.c_str());
    BeginCard("##memory", Room());
    const float left = ImGui::GetCursorScreenPos().x, room = Room();
    const float title = WidthOf(Face::Title, "Memory you lend"), device = std::min(WidthOf(Face::Body, memory.device), room - title - Px(12.0f));
    Say(Face::Title, t.text_bright, "Memory you lend");
    At(room - device, left);
    SayIn(device, Face::Body, t.text_dim, memory.device);
    Gap(12.0f);

    // What jobs have goes on where what models have ends
    const float high = Px(8.0f), round = high * 0.5f;
    const ImVec2 at = ImGui::GetCursorScreenPos();
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const auto part = [&](float to, const ImVec4& colour) {
        if (to > 0.0f) draw->AddRectFilled(at, {at.x + std::max(high, std::round(to * room)), at.y + high}, ImGui::GetColorU32(colour), round);
    };
    part(1.0f, FreeColour());
    if (memory.jobs.fraction > 0.0f) part(std::min(1.0f, memory.models.fraction + memory.jobs.fraction), JobsColour());
    part(memory.models.fraction, ModelsColour());
    ImGui::Dummy({room, high});
    Gap(12.0f);

    float x = 0.0f;
    const auto key = [&](const std::string& words, const ImVec4& colour) {
        if (words.empty()) return;
        const float width = Px(17.0f) + WidthOf(Face::Body, words);
        if (x > 0.0f && x + width <= room) At(x, left);
        else x = 0.0f;
        Mark(colour, 9.0f, Face::Body);
        ImGui::SameLine(0.0f, Px(8.0f));
        SayIn(std::min(room - Px(17.0f), width - Px(17.0f)), Face::Body, t.text, words);
        x += width + Px(26.0f);
    };
    key(memory.models.words, ModelsColour());
    key(memory.jobs.words, JobsColour());
    key(memory.free.words, FreeColour());
    Gap(8.0f);
    Paragraph(Face::Body, t.text_dim, "Models and jobs share this memory. What does not fit any more is refused, with the reason.");
    EndCard();
    ImGui::PopID();
}

void ModelsPanel::Stop(const std::string& id) {
    pb::StopModelRequest request;
    request.set_model(id);
    node_.Ask(&ipc::NodeWatch::Methods::StopModel, request, std::chrono::seconds(60),
              [this](const grpc::Status& status, const pb::StopModelResponse& answer) {
                  problem_ = !status.ok() ? ipc::NodeWatch::WhyNot(status) : answer.success() ? "" : answer.error_message();
                  node_.AskAll();
              });
}

void ModelsPanel::TryAgain(const std::string& id) {
    problem_.clear();
    pb::TryModelAgainRequest request;
    request.set_model(id);
    node_.Ask(&ipc::NodeWatch::Methods::TryModelAgain, request, std::chrono::seconds(30),
              [this](const grpc::Status& status, const pb::TryModelAgainResponse& answer) {
                  problem_ = !status.ok() ? ipc::NodeWatch::WhyNot(status) : answer.success() ? "" : answer.error_message();
                  node_.AskAll();
              });
}

}  // namespace cyxwiz::servernode::gui
