#include "gui/panels/allocation_panel.h"

#include "core/node_questions.h"
#include "core/node_words.h"
#include "gui/look.h"
#include "gui/ui_buttons.h"
#include "gui/ui_tokens.h"
#include "gui/ui_widgets.h"
#include "ipc/job_messages.h"

#include <algorithm>
#include <chrono>

namespace cyxwiz::servernode::gui {

namespace pb = cyxwiz::daemon;
namespace ui = cyxwiz::ui;

namespace {

constexpr const char* kNothingDialog = "Lend nothing any more?";
constexpr const char* kOpenDialog = "Lend it without closing jobs in?";

// What stays for the machine itself: 2 GB or a quarter of a card, two threads or a
// quarter of the processor. Never less than is lent already.
int MostOf(int all, int kept, int lent) { return std::max(all - std::min(kept, all / 4), lent); }

const char* CheckWords(pb::DeviceCheckResult check) {
    switch (check) {
        case pb::DEVICE_CHECK_PASSED: return "Passed its check";
        case pb::DEVICE_CHECK_FAILED: return "Did not pass its check";
        default: return "Not checked yet";
    }
}

// Lent only by its owner's word: it passed its check, and no path of it works closed in
bool OnlyOpen(const pb::NodeDevice& device) { return device.closed_in_path().empty() && !device.open_path().empty(); }

// A sentence, and behind its last word something to press. `hint`: what the mouse finds there
bool SentenceWithLink(const ImVec4& colour, const std::string& words, const std::string& link, bool enabled,
                      const std::string& hint = {}) {
    const float left = ImGui::GetCursorScreenPos().x, width = ImGui::GetContentRegionAvail().x;
    const float end = Paragraph(Face::Body, colour, words) + Px(12.0f);
    const ImVec2 next = ImGui::GetCursorScreenPos();
    const bool behind = end + WidthOf(Face::Body, link) <= width;
    if (behind) ImGui::SetCursorScreenPos({left + end, next.y - LineOf(Face::Body)});
    const bool pressed = Link(Face::Body, link, enabled);
    ui::Tooltip(hint.c_str());
    if (behind) {
        ImGui::SetCursorScreenPos(next);
        ImGui::Dummy({0.0f, 0.0f});
    }
    return pressed;
}

}  // namespace

void AllocationPanel::Render() {
    const auto& t = ui::CurrentTokens();
    const auto& answers = node_.Answers();
    if (meeting_ != node_.Meetings()) {
        meeting_ = node_.Meetings();
        changed_ = applying_ = false;
        devices_.clear();
        said_.clear();
        why_ = -1;
    }
    // The choice the node works with, but not over one that the owner is making
    if (answers.devices && !changed_ && !applying_) {
        devices_.assign(answers.devices->devices().begin(), answers.devices->devices().end());
    }
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, {0.0f, 0.0f});
    Say(Face::Page, t.text_bright, "Devices");
    Gap(4.0f);
    Paragraph(Face::Body, t.text_dim, "What this machine can train on, and how much of it you lend.");
    for (size_t i = 0; i < devices_.size(); ++i) {
        Gap(18.0f);
        Device(devices_[i], static_cast<int>(i));
    }
    SayOfList(answers.devices_problem, answers.devices.has_value());
    if (devices_.empty() && answers.devices) {
        Gap(18.0f);
        Say(Face::Body, t.text_dim, "No device was found.");
    }
    if (changed_ || applying_) {
        Gap(18.0f);
        BeginCard("##changed", ImGui::GetContentRegionAvail().x);
        const float apply = ui::ButtonWidth("Applying...", ui::ButtonSize::Regular);
        const float undo = ui::ButtonWidth("Undo", ui::ButtonSize::Regular);
        WordsBeside(answers.status.active_jobs() > 0
                        ? "Not applied yet. A job that runs keeps what it has; the change counts from the next one."
                        : "Not applied yet. The server hears about it as soon as you apply.",
                    apply + Px(8.0f) + undo);
        if (ui::SecondaryButton("Undo", !applying_, nullptr, ui::ButtonSize::Regular, undo)) changed_ = false;
        ImGui::SameLine(0.0f, Px(8.0f));
        const std::string ending =
            LendsAny() ? "" : core::AskBeforeLendingNothing(ipc::ReadNodeStatus(answers.status.node()));
        if (ui::PrimaryButton(applying_ ? "Applying..." : "Apply", !applying_, nullptr, ui::ButtonSize::Regular, apply)) {
            if (ending.empty()) Apply();
            else ImGui::OpenPopup(kNothingDialog);
        }
        if (Agreed(kNothingDialog, ending.empty() ? "Nobody uses this machine any more." : ending, "Lend nothing")) Apply();
        EndCard();
    }
    if (!said_.empty()) {
        Gap(12.0f);
        ui::NoticeLine(said_, went_wrong_ ? t.error : t.success);
    }
    ImGui::PopStyleVar();
}

void AllocationPanel::Changed() {
    changed_ = true;
    said_.clear();
}

bool AllocationPanel::CheckOf(pb::NodeDevice& device, int index) {
    const auto& t = ui::CurrentTokens();
    auto& choice = *device.mutable_choice();
    if (choice.not_closed_in()) {
        if (SentenceWithLink(t.warning, "Jobs on it are not closed in: they have all the rights of your account on this computer.",
                             "Close them in", !applying_)) {
            choice.set_not_closed_in(false);
            if (OnlyOpen(device)) choice.set_is_enabled(false);
            Changed();
        }
        return false;
    }
    const std::string check = CheckWords(device.check());
    if (OnlyOpen(device)) {
        if (SentenceWithLink(t.text_dim, check + ", but does not work closed in, so it is not lent.",
                             why_ == index ? "Hide why" : "Why", true)) {
            why_ = why_ == index ? -1 : index;
        }
        if (why_ == index) Paragraph(Face::Body, t.text_dim, device.open_because());
        return false;
    }
    const std::string path = device.closed_in_tried() ? device.closed_in_path() + ", closed in" : device.path();
    const std::string words = check + (path.empty() ? "" : ". Jobs use it through " + path + ".");
    if (!device.open_path().empty()) {
        return SentenceWithLink(t.text_dim, words + " " + device.open_path() + " does not work closed in.",
                                "Use " + device.open_path() + " all the same", !applying_, device.open_because());
    }
    Paragraph(Face::Body, device.check() == pb::DEVICE_CHECK_FAILED ? t.error : t.text_dim, words);
    if (!device.problem().empty()) ui::Tooltip(device.problem().c_str());
    return false;
}

void AllocationPanel::Device(pb::NodeDevice& device, int index) {
    const auto& t = ui::CurrentTokens();
    auto& choice = *device.mutable_choice();
    const bool gpu = choice.device_type() == pb::DEVICE_TYPE_GPU;
    ImGui::PushID(index);
    BeginCard("##device", ImGui::GetContentRegionAvail().x);
    const float left = ImGui::GetCursorScreenPos().x, top = ImGui::GetCursorScreenPos().y;
    const float room = ImGui::GetContentRegionAvail().x;
    const float box = CheckBoxWidth("Lend it");
    SayIn(room - box - Px(12.0f), Face::Title, t.text_bright, choice.device_name());
    bool asks = CheckOf(device, index);
    const ImVec2 next = ImGui::GetCursorScreenPos();
    ImGui::SetCursorScreenPos({left + room - box, top});
    bool lent = choice.is_enabled();
    ImGui::BeginDisabled(applying_);
    if (CheckBox("Lend it", &lent)) {
        asks = lent && OnlyOpen(device);
        if (!asks) {
            choice.set_is_enabled(lent);
            if (!lent) choice.set_not_closed_in(false);  // asked again the next time
            Changed();
        }
        lent = choice.is_enabled();
    }
    if (asks) ImGui::OpenPopup(kOpenDialog);
    if (Agreed(kOpenDialog, core::AskBeforeOpenJobs(choice.device_name()), "Lend it all the same", false)) {
        choice.set_not_closed_in(true);
        choice.set_is_enabled(true);
        Changed();
    }
    ImGui::SetCursorScreenPos(next);
    Gap(14.0f);
    Say(Face::Small, t.text_dim, gpu ? "Memory for jobs" : "Threads for jobs");
    Gap(5.0f);
    const int all = gpu ? static_cast<int>(choice.vram_total_mb()) : choice.cores_total();
    if (!gpu && node_.Answers().devices && node_.Answers().devices->uses_all_threads()) {  // a part would be refused
        ImGui::EndDisabled();
        Say(Face::Body, t.text_dim, "All " + core::Grouped(all) + " threads");
        EndCard();
        ImGui::PopID();
        return;
    }
    int given = std::min(gpu ? static_cast<int>(choice.vram_allocated_mb()) : choice.cores_allocated(), all);
    ImGui::BeginDisabled(!lent);
    if (ui::NumberField("##amount", &given, 1, MostOf(all, gpu ? 2048 : 2, given), 0, Px(104.0f),
                        "The rest stays for this machine itself.")) {
        gpu ? choice.set_vram_allocated_mb(static_cast<std::uint64_t>(given)) : choice.set_cores_allocated(given);
        Changed();
    }
    ImGui::EndDisabled();
    ImGui::EndDisabled();
    ImGui::SameLine(0.0f, Px(8.0f));
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "of %s%s", core::Grouped(all).c_str(), gpu ? " MB" : "");
    EndCard();
    ImGui::PopID();
}

bool AllocationPanel::LendsAny() const {
    return std::any_of(devices_.begin(), devices_.end(), [](const auto& one) { return one.choice().is_enabled(); });
}

void AllocationPanel::Apply() {
    applying_ = true;
    said_.clear();
    const auto end = [this](const grpc::Status& status, const std::string& refusal, const char* done) {
        applying_ = false;
        const std::string why = status.ok() ? refusal : ipc::NodeWatch::WhyNot(status);
        went_wrong_ = !why.empty();
        said_ = went_wrong_ ? why : done;
        if (!went_wrong_) changed_ = false;
        node_.AskAll();
    };
    if (!LendsAny()) {  // the node takes no part any more
        pb::DisconnectFromCentralRequest leave;
        for (const auto& one : devices_) *leave.add_allocations() = one.choice();
        node_.Ask(&ipc::NodeWatch::Methods::DisconnectFromCentral, leave, std::chrono::seconds(30),
                  [end](const grpc::Status& status, const pb::DisconnectFromCentralResponse& left) {
                      end(status, left.success() ? "" : left.error_message(), "This machine lends nothing any more.");
                  });
        return;
    }
    // Every device goes along, also those not lent: the node tells two cards of one name apart by their order
    pb::SetAllocationsRequest request;
    for (const auto& one : devices_) *request.add_allocations() = one.choice();
    node_.Ask(&ipc::NodeWatch::Methods::SetAllocations, request, std::chrono::seconds(30),
              [end](const grpc::Status& status, const pb::SetAllocationsResponse& taken) {
                  end(status, taken.success() ? "" : taken.error_message(),
                      taken.connected_to_central() ? "Applied. The server knows it."
                                                   : "Applied. The node is not online yet; it goes online by itself.");
              });
}

}  // namespace cyxwiz::servernode::gui
