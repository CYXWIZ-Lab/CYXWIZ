# ImGui layout patterns (CyxWiz, ImGui 1.91.9)

All buttons use `cyxwiz::ui` styles from `cyxwiz-engine/src/gui/ui_buttons.h`
(see SKILL.md "Buttons"); never default `ImGui::Button`/`SmallButton`.

Working examples: `cyxwiz-engine/src/gui/panels/toolbar_compute_devices.cpp`
(Engine cards), the "Installed packs" part of `toolbar_backend_manager.cpp`,
and `RenderVerificationSummary` in `cyxwiz-engine/src/installer/installer_view.cpp`
(read-only cards). Model: `cyxwiz-engine/src/core/compute_device_presentation.*`.

## Card per object

```cpp
ImGui::PushID(card.key.c_str());
ImGui::BeginChild("card", ImVec2(0.0f, 0.0f),
                  ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY |
                      ImGuiChildFlags_AlwaysUseWindowPadding);
ImGui::Text("%s", card.title.c_str());
ImGui::SameLine();
ImGui::TextDisabled("%s", card.subtitle.c_str());
ImGui::TextColored(kAccent, "%s Recommended for training: %s", ICON_FA_STAR,
                   card.recommended_route.c_str());
ImGui::PushTextWrapPos(0.0f);
ImGui::TextDisabled("%s", card.recommendation_reason.c_str());
ImGui::PopTextWrapPos();
ImGui::Separator();
// ... rows ...
ImGui::EndChild();
ImGui::PopID();
```

## Row that never clips

Draw one table per row, with the same column setup for every row so the
columns line up. Text columns stretch and wrap; the actions column is fixed
and sized to the labels it actually holds.

```cpp
const float actions_width =
    ui::ButtonWidth("Verify again", ui::ButtonSize::Small) +
    ui::ButtonWidth("Details", ui::ButtonSize::Small) +
    ImGui::GetStyle().ItemSpacing.x * 2.0f;
if (ImGui::BeginTable("route", 4, ImGuiTableFlags_SizingStretchProp)) {
    ImGui::TableSetupColumn("route", ImGuiTableColumnFlags_WidthStretch, 1.2f);
    ImGui::TableSetupColumn("status", ImGuiTableColumnFlags_WidthStretch, 1.3f);
    ImGui::TableSetupColumn("summary", ImGuiTableColumnFlags_WidthStretch, 2.8f);
    ImGui::TableSetupColumn("actions", ImGuiTableColumnFlags_WidthFixed, actions_width);
    ImGui::TableNextRow();
    // route | status pill | wrapped summary + badges | Verify + Details
    ImGui::EndTable();
}
```

## Actions menu instead of a button strip

```cpp
if (ui::SecondaryButton("Actions")) ImGui::OpenPopup("pack_actions");
if (ImGui::BeginPopup("pack_actions")) {
    const auto item = [](const char* label, const BackendPackActionDecision& d) {
        const bool clicked = ImGui::MenuItem(label, nullptr, false, d.enabled);
        if (!d.enabled && !d.reason.empty() &&
            ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
            ImGui::SetTooltip("%s", d.reason.c_str());
        }
        return clicked && d.enabled;
    };
    if (item("Install...", install_decision)) { /* ... */ }
    ImGui::Separator();
    if (item("Remove...", remove_decision)) { /* ... */ }
    ImGui::EndPopup();
}
```

## Full-width Details

```cpp
const bool open = details_open_.count(row_key) > 0;
if (ui::LinkButton(open ? "Hide" : "Details")) {
    if (open) details_open_.erase(row_key); else details_open_.insert(row_key);
}
// after the row table:
if (open && ImGui::BeginTable("details", 4, ImGuiTableFlags_SizingStretchProp |
                                            ImGuiTableFlags_BordersOuter |
                                            ImGuiTableFlags_PadOuterX)) {
    for (size_t i = 0; i < details.size(); ++i) {
        if (i % 2 == 0) ImGui::TableNextRow();
        ImGui::TableNextColumn(); ImGui::TextDisabled("%s", details[i].first.c_str());
        ImGui::TableNextColumn();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(details[i].second.c_str());
        ImGui::PopTextWrapPos();
    }
    ImGui::EndTable();
}
```

Read-only screens (installer): `if (ImGui::TreeNodeEx("Details",
ImGuiTreeNodeFlags_SpanAvailWidth)) { ...; ImGui::TreePop(); }`.

## Row identity for actions

```cpp
// renderer
if (ui::SecondaryButton(route.verify_label.c_str())) pending_route_verify_index_ = index;
// where the service starts (same frame, later in the dialog)
if (pending_route_verify_index_ >= 0) {
    const int index = pending_route_verify_index_;
    pending_route_verify_index_ = -1;
    // filter the inventory to exactly that route, then VerifyRoutes (merge)
}
```

## Refresh data written by another process

```cpp
// every 2 s while idle
const auto stamp = ReadEvidenceStamp(path);   // write time + size
if (stamp != last_stamp) { last_stamp = stamp; catalog = platform->Refresh(); }
```

## Local visual check

1. Build in the clean worktree: `cmake --build build-rel --config Release
   --target cyxwiz-engine cyxwiz-installer -- -m:6`.
2. Copy the rebuilt `cyxwiz-*.exe`/`.dll` into the test install base folder
   (back up the originals first). The test install at the time of writing is
   `D:\CyxWiz\runtime\base\<pack>\`.
3. Launch with the root `cyxwiz-runtime-bootstrapper.exe`, so the pack
   folders are on the DLL search path.
4. Ask the owner to open the screen, then take a full-screen screenshot with
   PowerShell (`System.Drawing` `CopyFromScreen`) into `.tmp/` and read it.
