#pragma once

// One presentation of add-ons (plugin packs: optional features such as
// Simulation (MuJoCo) that need no device check) for every screen that
// offers them: CyxWiz Installer > Individual components and Engine >
// Preferences > Installed packs. Pure data in, data out: no ImGui, no global
// state, no backend DLL calls (the installer compiles this file too).

#include "addon_identity.h"
#include "backend_pack_manager_model.h"
#include "installer_pack_presentation.h"

#include <set>
#include <string>
#include <utility>
#include <vector>

namespace cyxwiz {

enum class AddOnCardStatus {
    Optional,           // offered, not ticked
    Selected,           // ticked for installation
    Installed,
    UpdateAvailable,
    UpdateBlocked,
    NeedsEngineUpdate,  // built for another CyxWiz Engine release
    NeedsReinstall,     // installed for another CPU base: no longer loaded
    WithEngineUpdate,   // installed; the CPU base update reinstalls it
    AfterEngineUpdate,  // not installed; it can be added after the CPU base update
    Unavailable,        // not offered by the signed catalog, or unverifiable
    NotPublished,       // a known add-on with no pack for this platform
    Damaged             // installed; its files differ from its signed package
};

using AddOnDetail = std::pair<std::string, std::string>;

struct AddOnCardView {
    std::string key;                 // plugin id: stable card identity
    std::string pack_id;             // catalog pack to install; empty when not published
    std::string installed_pack_id;   // pack to uninstall; empty when not installed
    std::string title;               // "Simulation (MuJoCo)"
    std::string description;
    std::string facts;               // "Version 1  |  3.2 MiB  |  Requires: ..."
    // Why its box is held, and what ticking it brings along; both empty for
    // an add-on that none needs and that needs none.
    std::string held_note;           // "Selected because World Editor needs it. ..."
    std::string needs_note;          // "Installs together with Robot Worlds, which it needs."
    std::string explanation;         // what happens next, in words
    std::string licence;             // third-party licences in the pack
    std::string action_hint;         // a warning line (an update to select, a loss, an unmet need)
    std::string error;               // why signed metadata could not be read
    std::string files_note;          // muted: its files are being checked, or could not be
    AddOnCardStatus status = AddOnCardStatus::Optional;
    std::string status_text;
    InstallerPackPresentationTone tone = InstallerPackPresentationTone::Neutral;
    bool checked = false;            // the card's checkbox
    bool can_select = false;         // the checkbox can change
    // A ticked add-on needs this one: its box is drawn ticked, faded, and
    // cannot change.
    bool held = false;
    // Why the checkbox cannot change, shown on the card in muted text; empty
    // when another line of the card already says why.
    std::string select_disabled_reason;
    // The checkbox's hover text: why it is held or unavailable, or what
    // ticking it brings along.
    std::string box_tooltip;
    bool can_install = false;        // Engine: Install add-on... (opens the installer)
    bool can_repair = false;         // Engine: Repair add-on... (opens the installer, ticked)
    bool can_uninstall = false;      // Uninstall add-on
    // The hover text of Uninstall when other add-ons go with this one:
    // "World Editor needs Robot Worlds, so both are uninstalled."
    std::string uninstall_note;
    std::vector<AddOnDetail> details;  // every fact, empty values skipped
};

// Where the cards are shown. The CyxWiz Installer applies a CPU Engine update
// with its plan; the Engine's Installed packs only shows that one is
// available (the Installer applies it), so the cards say so in its words.
enum class AddOnCardContext { Installer, EngineManager };

// Cards for the known add-ons (in order), then for any other plugin pack the
// catalog or the installation holds. ticked_pack_ids are the packs the user
// ticked for installation; the cards show what that installs, with the add-ons
// those need (ResolveEffectiveSelection). mode is the installation's (the
// Engine, which runs from an installation, passes Maintenance): only
// Maintenance updates the CPU base.
std::vector<AddOnCardView> BuildAddOnCards(
    const std::vector<BackendPackManagerRecord>& records,
    const std::set<std::string>& ticked_pack_ids, AddOnCardContext context,
    CyxWizInstallerMode mode);

// The installer summary's lines for the add-ons a plan installs: each one's
// name, what happens to it when it is installed already ("Simulation
// (MuJoCo), reinstalled for the new CPU Engine", "..., repaired"), and who
// needs it when nothing else selected it ("Robot Worlds (needed by World
// Editor)"). Plan order, which is the install order.
std::vector<std::string> PlannedAddOnLines(
    const BackendPackInstallerPlan& plan,
    const std::vector<BackendPackManagerRecord>& records);

// The summary's add-on lines: the plan's (PlannedAddOnLines) when it is
// valid; when the plan is refused, the add-ons it was asked for by name (the
// ticked ones, those they need, and those a CPU Engine update reinstalls).
// selection is what the plan's ticks install (ResolveEffectiveSelection, for
// the plan's mode). Install order.
std::vector<std::string> SummaryAddOnLines(
    const BackendPackInstallerPlan& plan,
    const EffectiveInstallerSelection& selection,
    const std::vector<BackendPackManagerRecord>& records);

// The pack the installer ticks for `--select <id>`: an add-on named by its
// plugin id or pack id follows its card (the pack the card offers, when its
// checkbox can change); any other id names a compute pack that can be
// installed or updated. Empty when nothing can be ticked. mode is the
// installation's, as for BuildAddOnCards.
std::string ResolvePackToSelect(
    const std::vector<BackendPackManagerRecord>& records,
    const std::string& requested, CyxWizInstallerMode mode);

// The user's ticks that stand after the catalog was read again: those whose box
// can still change, and those of packs that are installed by now, which the
// plan passes over. Any other tick would have the plan refused, or an add-on it
// needs held, with no box left to take it back, so it goes; the card says why
// the add-on cannot be ticked. mode is the installation's, as above.
std::set<std::string> StandingTicks(
    const std::vector<BackendPackManagerRecord>& records,
    const std::set<std::string>& ticked_pack_ids, CyxWizInstallerMode mode);

// What an uninstall confirmation names: "Add-on: Simulation (MuJoCo)" or
// "Component: <pack id>"; of several add-ons that go together, one's name and
// what it needs of the others: "World Editor", "(needs Robot Worlds)".
struct PackRemovalSubject {
    std::string name;
    std::string needs;  // empty when it needs none of them
};

// The words of the uninstall confirmation for one pack: an add-on's own
// wording, the one for an add-on that others need, or the compute component's.
struct PackRemovalWording {
    std::string title;
    std::string body;
    // More than one when the add-ons that need this one go with it: the one
    // asked for, then those.
    std::vector<PackRemovalSubject> subjects;
    std::string reassurance;  // after the names; empty when the body says it
    std::string confirm;
    std::string keep;
};

PackRemovalWording BuildPackRemovalWording(
    const std::vector<BackendPackManagerRecord>& records,
    const std::string& pack_id);

}  // namespace cyxwiz
