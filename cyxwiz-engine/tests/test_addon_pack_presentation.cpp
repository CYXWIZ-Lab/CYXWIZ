// The add-on card (Simulation (MuJoCo)) shared by the CyxWiz Installer's
// Individual components and the Engine's Installed packs: the record path a
// plugin-pack manifest takes through the catalog adapter, the installer
// selection and plan, and the card presentation. Main scenario: the signed
// MuJoCo plugin pack of the 2026-11-24 local end-to-end run.

#include "../src/core/addon_pack_presentation.h"
#include "../src/core/backend_pack_catalog_adapter.h"
#include "../src/core/backend_pack_decision_reconciliation.h"
#include "../src/core/backend_pack_manager_model.h"
#include "backend_pack_platform.h"

#include <algorithm>
#include <filesystem>
#include <cstdlib>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

constexpr const char* kBase = "cyxwiz-base-0.2.0-1-win64-x86_64";
constexpr const char* kMuJoCoPack = "cyxwiz-plugin-mujoco-1.0.0-1-win64-x86_64";
constexpr const char* kMuJoCoPlugin = "com.cyxwiz.simulation.mujoco";
constexpr std::uint64_t kMuJoCoArchiveBytes = 3327509;  // the signed zip

cyxwiz::runtime::VerifiedBackendPackCatalogRecord BaseRecord() {
    cyxwiz::runtime::VerifiedBackendPackCatalogRecord record;
    record.catalog_entry.pack_id = kBase;
    record.catalog_entry.support_status =
        cyxwiz::runtime::BackendPackSupportStatus::Supported;
    record.manifest.emplace();
    auto& manifest = *record.manifest;
    manifest.kind = cyxwiz::runtime::BackendPackManifestKind::Base;
    manifest.pack_id = kBase;
    manifest.backend = "cpu";
    manifest.package_version = "1";
    manifest.platform = cyxwiz::runtime::CurrentBackendPackPlatformId();
    manifest.architecture = cyxwiz::runtime::CurrentBackendPackArchitectureId();
    manifest.runtime_set_id = "e2e-cpu";
    manifest.arrayfire_abi = "arrayfire-3.10";
    manifest.archive.size = 54;
    manifest.licenses = {"arrayfire"};
    manifest.compatibility.device_kinds = {"cpu"};
    manifest.compatibility.recommendation_targets = {"cpu"};
    manifest.compatibility.support_status =
        cyxwiz::runtime::BackendPackSupportStatus::Supported;
    return record;
}

// The MuJoCo pack's signed schema-2 manifest, as the verifier reads it.
cyxwiz::runtime::VerifiedBackendPackCatalogRecord MuJoCoRecord(
    std::string pack_id = kMuJoCoPack, std::string package_version = "1",
    std::string companion_base = kBase) {
    cyxwiz::runtime::VerifiedBackendPackCatalogRecord record;
    record.catalog_entry.pack_id = pack_id;
    record.catalog_entry.support_status =
        cyxwiz::runtime::BackendPackSupportStatus::Supported;
    record.manifest.emplace();
    auto& manifest = *record.manifest;
    manifest.kind = cyxwiz::runtime::BackendPackManifestKind::PluginPack;
    manifest.pack_id = std::move(pack_id);
    manifest.plugin_id = kMuJoCoPlugin;
    manifest.package_version = std::move(package_version);
    manifest.platform = cyxwiz::runtime::CurrentBackendPackPlatformId();
    manifest.architecture = cyxwiz::runtime::CurrentBackendPackArchitectureId();
    manifest.minimum_cyxwiz_release = "0.2.0";
    manifest.maximum_cyxwiz_release = "0.2.0";
    manifest.companion_base_id = std::move(companion_base);
    manifest.archive.size = kMuJoCoArchiveBytes;
    manifest.licenses = {"cyxwiz-package", "gymnasium", "mujoco", "mujoco-third-party"};
    manifest.compatibility.support_status =
        cyxwiz::runtime::BackendPackSupportStatus::Supported;
    return record;
}

cyxwiz::runtime::VerifiedBackendPackCatalogSnapshot Catalog() {
    cyxwiz::runtime::VerifiedBackendPackCatalogSnapshot snapshot;
    snapshot.records = {BaseRecord(), MuJoCoRecord()};
    return snapshot;
}

cyxwiz::runtime::ActiveRuntimeState ActiveBase() {
    cyxwiz::runtime::ActiveRuntimeState active;
    active.runtime_set_id = "e2e-cpu";
    active.generation = 1;
    active.base_pack_id = kBase;
    return active;
}

cyxwiz::runtime::ActivePluginsState ActiveMuJoCo(std::string pack_id = kMuJoCoPack,
                                                 std::string base = kBase) {
    cyxwiz::runtime::ActivePluginsState plugins;
    plugins.base_pack_id = std::move(base);
    plugins.plugins.push_back({kMuJoCoPlugin, std::move(pack_id)});
    return plugins;
}

cyxwiz::AddOnCardView MuJoCoCard(const std::vector<cyxwiz::AddOnCardView>& cards) {
    const auto card = std::find_if(cards.begin(), cards.end(), [](const auto& candidate) {
        return candidate.key == kMuJoCoPlugin;
    });
    Check(card != cards.end(), "The known MuJoCo add-on always has a card");
    return *card;
}

const cyxwiz::BackendPackManagerRecord* FindRecord(
    const std::vector<cyxwiz::BackendPackManagerRecord>& records, const std::string& pack_id) {
    const auto record = std::find_if(records.begin(), records.end(),
                                     [&](const auto& candidate) { return candidate.pack_id == pack_id; });
    return record == records.end() ? nullptr : &*record;
}

// The Installer's cards and --select for an installation (Maintenance).
std::vector<cyxwiz::AddOnCardView> InstallerCards(
    const std::vector<cyxwiz::BackendPackManagerRecord>& records,
    const std::set<std::string>& selected_pack_ids) {
    return cyxwiz::BuildAddOnCards(records, selected_pack_ids, cyxwiz::AddOnCardContext::Installer,
                                   cyxwiz::CyxWizInstallerMode::Maintenance);
}

std::string Resolve(const std::vector<cyxwiz::BackendPackManagerRecord>& records,
                    const std::string& requested) {
    return cyxwiz::ResolvePackToSelect(records, requested,
                                       cyxwiz::CyxWizInstallerMode::Maintenance);
}

// The summary's add-on lines for the user's ticks, as the Installer asks for
// them (Maintenance).
std::vector<std::string> Summary(const cyxwiz::BackendPackInstallerPlan& plan,
                                 const std::set<std::string>& ticked,
                                 const std::vector<cyxwiz::BackendPackManagerRecord>& records) {
    return cyxwiz::SummaryAddOnLines(
        plan,
        cyxwiz::ResolveEffectiveSelection(records, ticked, cyxwiz::CyxWizInstallerMode::Maintenance),
        records);
}

// The Engine's Installed packs cards.
std::vector<cyxwiz::AddOnCardView> EngineCards(
    const std::vector<cyxwiz::BackendPackManagerRecord>& records) {
    return cyxwiz::BuildAddOnCards(records, {}, cyxwiz::AddOnCardContext::EngineManager,
                                   cyxwiz::CyxWizInstallerMode::Maintenance);
}

std::string Detail(const cyxwiz::AddOnCardView& card, const std::string& key) {
    for (const auto& [name, value] : card.details) {
        if (name == key) return value;
    }
    return {};
}

// What an uninstall confirmation lists, one line each.
std::string Subjects(const cyxwiz::PackRemovalWording& wording) {
    std::string lines;
    for (const auto& subject : wording.subjects) {
        lines += (lines.empty() ? "" : "\n") + subject.name +
                 (subject.needs.empty() ? "" : " " + subject.needs);
    }
    return lines;
}

void TestPluginManifestBecomesAnAddOnRecord() {
    const auto records = cyxwiz::BuildBackendPackCatalogRecords(Catalog(), {});
    Check(records.size() == 2, "Fresh install lists the base and the add-on");
    const auto* mujoco = FindRecord(records, kMuJoCoPack);
    Check(mujoco && mujoco->pack_kind == cyxwiz::BackendPackRecordKind::Plugin &&
              mujoco->plugin_id == kMuJoCoPlugin && mujoco->backend.empty() &&
              mujoco->download_size_bytes == kMuJoCoArchiveBytes &&
              mujoco->companion_base_id == kBase && mujoco->provider_requirements.empty() &&
              !mujoco->installed,
          "A plugin-pack manifest is an add-on record, never a backend record");
    Check(mujoco->compatibility &&
              mujoco->compatibility->eligibility ==
                  cyxwiz::runtime::BackendPackEligibility::Compatible &&
              mujoco->compatibility->verification_requirement ==
                  cyxwiz::runtime::BackendPackVerificationRequirement::NotRequired,
          "The add-on matches the catalog's one base and needs no device check");

    // Verification evidence never touches an add-on (it has no route).
    auto reconciled = records;
    cyxwiz::InstallerVerificationSummary stale;
    stale.evidence_available = true;
    stale.evidence_matches_runtime = false;
    cyxwiz::ReconcileBackendPackDecisionEvidence(reconciled, stale);
    const auto* after = FindRecord(reconciled, kMuJoCoPack);
    Check(after->compatibility->verification_requirement ==
                  cyxwiz::runtime::BackendPackVerificationRequirement::NotRequired &&
              after->compatibility->verification_status ==
                  mujoco->compatibility->verification_status,
          "Route evidence must not mark an add-on as needing verification");
}

void TestProfilesNeverIncludeAnAddOn() {
    const auto records = cyxwiz::BuildBackendPackCatalogRecords(Catalog(), {});
    const auto recommended = cyxwiz::ResolveBackendPackInstallerSelection(
        cyxwiz::BackendPackInstallChoice::Recommended, records);
    const auto cpu_only = cyxwiz::ResolveBackendPackInstallerSelection(
        cyxwiz::BackendPackInstallChoice::CpuOnly, records);
    Check(recommended.valid && recommended.pack_ids.empty() && cpu_only.valid &&
              cpu_only.pack_ids.empty(),
          "Neither Recommended nor CPU only installs an add-on");
    Check(cyxwiz::OptionalPacksForThisComputer(records, {}).empty(),
          "The summary's optional-pack hint names compute backends only");
    Check(cyxwiz::IsBackendPackSelectableForInstaller(*FindRecord(records, kMuJoCoPack)),
          "The add-on can be ticked");
}

void TestNotInstalledCard() {
    const auto records = cyxwiz::BuildBackendPackCatalogRecords(Catalog(), {});
    const auto cards = InstallerCards(records, {});
    Check(cards.size() == 1, "One add-on card for one add-on");
    const auto card = MuJoCoCard(cards);
    Check(card.title == "Simulation (MuJoCo)" &&
              card.description ==
                  "Physics simulation for reinforcement learning: MuJoCo environments, the 3D "
                  "viewport and the Environment Library.",
          "The card names the add-on in plain words");
    Check(card.status == cyxwiz::AddOnCardStatus::Optional && card.status_text == "Optional" &&
              card.tone == cyxwiz::InstallerPackPresentationTone::Neutral && !card.checked &&
              card.can_select && card.can_install && !card.can_uninstall,
          "Unticked by default and offered");
    Check(card.facts == "Version 1  |  3.2 MiB  |  Requires: CPU Engine (this release)",
          "Facts: version, the signed archive size, the Engine it is built for: " + card.facts);
    Check(card.facts.find("provider") == std::string::npos &&
              card.explanation ==
                  "Ready to use when the Engine next starts; no device check is needed.",
          "No provider or device-check wording on an add-on");
    Check(card.licence ==
              "Includes MuJoCo by Google DeepMind (Apache-2.0 licence) and Gymnasium task "
              "models (MIT licence).",
          "The licence line names the third-party parts: " + card.licence);
    Check(card.pack_id == kMuJoCoPack && card.installed_pack_id.empty() &&
              Detail(card, "Licence files") == "cyxwiz-package, gymnasium, mujoco, mujoco-third-party" &&
              Detail(card, "Built for CPU Engine") == kBase && Detail(card, "Plugin") == kMuJoCoPlugin,
          "Details keep every signed fact");
}

void TestTickedCardAndPlan() {
    const auto records = cyxwiz::BuildBackendPackCatalogRecords(Catalog(), {});
    const std::set<std::string> ticked{kMuJoCoPack};
    const auto card = MuJoCoCard(InstallerCards(records, ticked));
    Check(card.status == cyxwiz::AddOnCardStatus::Selected && card.status_text == "Selected" &&
              card.tone == cyxwiz::InstallerPackPresentationTone::Accent && card.checked,
          "Ticking selects the add-on");

    const auto selection = cyxwiz::ResolveBackendPackInstallerSelection(
        cyxwiz::BackendPackInstallChoice::Custom, records, {kMuJoCoPack});
    Check(selection.valid, "A ticked add-on alone is a valid Custom choice");
    const auto plan = cyxwiz::BuildBackendPackInstallerPlan(
        selection, records, cyxwiz::CyxWizInstallerMode::FreshInstall);
    Check(plan.valid && plan.install_base && plan.base_pack_id == kBase &&
              plan.pack_ids.empty() &&
              plan.plugin_pack_ids == std::vector<std::string>{kMuJoCoPack} &&
              plan.download_size_bytes == 54 + kMuJoCoArchiveBytes,
          "The add-on installs through its own plan list, after the base");
    Check(plan.message ==
              "Install the required CyxWiz Engine/CPU base and 1 add-on; every compute route "
              "requires local verification",
          "The plan says an add-on is installed: " + plan.message);

    auto maintenance_records =
        cyxwiz::BuildBackendPackCatalogRecords(Catalog(), ActiveBase());
    const auto maintenance = cyxwiz::BuildBackendPackInstallerPlan(
        selection, maintenance_records, cyxwiz::CyxWizInstallerMode::Maintenance);
    Check(maintenance.valid && !maintenance.install_base &&
              maintenance.plugin_pack_ids == std::vector<std::string>{kMuJoCoPack} &&
              maintenance.message ==
                  "1 add-on will be downloaded and installed; no device check is needed",
          "Adding the add-on to an installation: " + maintenance.message);
}

void TestInstalledCard() {
    const auto records =
        cyxwiz::BuildBackendPackCatalogRecords(Catalog(), ActiveBase(), ActiveMuJoCo());
    const auto* record = FindRecord(records, kMuJoCoPack);
    Check(record && record->installed && record->active &&
              record->installed_pack_id == kMuJoCoPack,
          "active-plugins.json marks the add-on installed");
    const auto card = MuJoCoCard(InstallerCards(records, {}));
    Check(card.status == cyxwiz::AddOnCardStatus::Installed && card.status_text == "Installed" &&
              card.tone == cyxwiz::InstallerPackPresentationTone::Success && card.checked &&
              !card.can_select && card.can_uninstall && !card.can_install &&
              card.installed_pack_id == kMuJoCoPack,
          "An installed add-on offers Uninstall add-on");
    Check(card.explanation ==
              "Loaded by the Engine at start. Turn it off for a while in Apps > Plugin Manager.",
          "Installed wording");
    Check(card.select_disabled_reason == "Installed. Use Uninstall add-on to remove it.",
          "The disabled checkbox's reason is shown on the card");
    const auto wording = cyxwiz::BuildPackRemovalWording(records, kMuJoCoPack);
    Check(wording.title == "Uninstall add-on" && Subjects(wording) == "Add-on: Simulation (MuJoCo)" &&
              wording.confirm == "Uninstall add-on" && wording.keep == "Keep add-on" &&
              wording.body.find("compute route") == std::string::npos,
          "The uninstall confirmation speaks of an add-on");
    Check(cyxwiz::BuildPackRemovalWording(records, "opencl-v1").title ==
              "Uninstall backend component",
          "A compute component keeps its own confirmation");

    const auto selection = cyxwiz::ResolveBackendPackInstallerSelection(
        cyxwiz::BackendPackInstallChoice::Custom, records, {kMuJoCoPack});
    const auto plan = cyxwiz::BuildBackendPackInstallerPlan(
        selection, records, cyxwiz::CyxWizInstallerMode::Maintenance);
    Check(plan.valid && plan.plugin_pack_ids.empty() && plan.download_size_bytes == 0,
          "An installed add-on is not downloaded again");

    const auto other_base = cyxwiz::BuildBackendPackCatalogRecords(
        Catalog(), ActiveBase(), ActiveMuJoCo(kMuJoCoPack, "cyxwiz-base-0.1.0-1-win64-x86_64"));
    Check(!FindRecord(other_base, kMuJoCoPack)->installed,
          "Add-ons activated with another base are not installed for this one");

    // An installed add-on the catalog no longer lists stays removable.
    cyxwiz::runtime::VerifiedBackendPackCatalogSnapshot base_only;
    base_only.records = {BaseRecord()};
    const auto unlisted =
        cyxwiz::BuildBackendPackCatalogRecords(base_only, ActiveBase(), ActiveMuJoCo());
    const auto unlisted_card = MuJoCoCard(InstallerCards(unlisted, {}));
    Check(unlisted_card.status == cyxwiz::AddOnCardStatus::Installed &&
              unlisted_card.can_uninstall && unlisted_card.installed_pack_id == kMuJoCoPack,
          "An installed add-on missing from the catalog can still be uninstalled");
}

void TestUpdateAvailableCard() {
    constexpr const char* kNext = "cyxwiz-plugin-mujoco-1.0.0-2-win64-x86_64";
    auto snapshot = Catalog();
    snapshot.records[1] = MuJoCoRecord(kNext, "2");
    snapshot.installed_manifests.push_back(*MuJoCoRecord().manifest);
    const auto records =
        cyxwiz::BuildBackendPackCatalogRecords(snapshot, ActiveBase(), ActiveMuJoCo());
    const auto* record = FindRecord(records, kNext);
    Check(record && record->installed && !record->active && record->update_available,
          "A newer signed package of the installed add-on is an update");
    const auto card = MuJoCoCard(InstallerCards(records, {}));
    Check(card.status == cyxwiz::AddOnCardStatus::UpdateAvailable &&
              card.status_text == "Update available" &&
              card.tone == cyxwiz::InstallerPackPresentationTone::Warning && card.can_select &&
              !card.checked && !card.can_uninstall &&
              card.action_hint == "Select this add-on to review and install its signed update." &&
              card.facts.rfind("Version 2", 0) == 0,
          "Update available asks to select the update");
    const auto ticked = MuJoCoCard(InstallerCards(records, {kNext}));
    Check(ticked.checked && ticked.status_text == "Update selected" && ticked.action_hint.empty(),
          "A ticked update says it installs with the other changes");
    const auto plan = cyxwiz::BuildBackendPackInstallerPlan(
        cyxwiz::ResolveBackendPackInstallerSelection(cyxwiz::BackendPackInstallChoice::Custom,
                                                     records, {kNext}),
        records, cyxwiz::CyxWizInstallerMode::Maintenance);
    Check(plan.valid && plan.plugin_pack_ids == std::vector<std::string>{kNext},
          "The update installs through the add-on plan list");

    auto older = Catalog();
    older.installed_manifests.push_back(*MuJoCoRecord(kNext, "2").manifest);
    const auto blocked = cyxwiz::BuildBackendPackCatalogRecords(
        older, ActiveBase(), ActiveMuJoCo(kNext));
    const auto blocked_card = MuJoCoCard(InstallerCards(blocked, {}));
    Check(blocked_card.status == cyxwiz::AddOnCardStatus::UpdateBlocked &&
              !blocked_card.can_select && blocked_card.can_uninstall,
          "An older catalog package never replaces the installed add-on");
}

void TestBuiltForAnotherEngineCard() {
    auto snapshot = Catalog();
    snapshot.records[1] = MuJoCoRecord(kMuJoCoPack, "1", "cyxwiz-base-0.2.0-2-win64-x86_64");
    const auto records = cyxwiz::BuildBackendPackCatalogRecords(snapshot, ActiveBase());
    const auto card = MuJoCoCard(InstallerCards(records, {}));
    Check(card.status == cyxwiz::AddOnCardStatus::NeedsEngineUpdate &&
              card.status_text == "Needs Engine update" &&
              card.tone == cyxwiz::InstallerPackPresentationTone::Warning && !card.can_select &&
              !card.can_install && card.facts.empty() &&
              card.explanation ==
                  "This add-on is built for a different CyxWiz Engine release. Update the CPU "
                  "Engine first, then add it.",
          "Companion base mismatch: built for another Engine");
    Check(Detail(card, "Built for CPU Engine") == "cyxwiz-base-0.2.0-2-win64-x86_64",
          "Details name the Engine it is built for");
    Check(!cyxwiz::ResolveBackendPackInstallerSelection(cyxwiz::BackendPackInstallChoice::Custom,
                                                        records, {kMuJoCoPack})
               .valid,
          "It cannot be selected for installation");

    // A fresh install whose catalog base differs: the plan refuses it too.
    cyxwiz::BackendPackInstallerSelection forced;
    forced.valid = true;
    forced.pack_ids = {kMuJoCoPack};
    auto fresh = cyxwiz::BuildBackendPackCatalogRecords(Catalog(), {});
    for (auto& record : fresh) {
        if (record.pack_id == kMuJoCoPack) record.companion_base_id = "another-base";
    }
    Check(!cyxwiz::BuildBackendPackInstallerPlan(forced, fresh,
                                                 cyxwiz::CyxWizInstallerMode::FreshInstall)
               .valid,
          "The plan refuses an add-on for another base");
}

void TestNotPublishedAndUnavailableCards() {
    cyxwiz::runtime::VerifiedBackendPackCatalogSnapshot base_only;
    base_only.records = {BaseRecord()};
    const auto missing =
        MuJoCoCard(InstallerCards(cyxwiz::BuildBackendPackCatalogRecords(base_only, {}), {}));
    Check(missing.status == cyxwiz::AddOnCardStatus::NotPublished &&
              missing.status_text == "Not published" && !missing.can_select &&
              missing.pack_id.empty() &&
              missing.explanation ==
                  "No signed MuJoCo add-on is published for this platform and release." &&
              missing.select_disabled_reason.empty(),
          "No pack for this platform: Not published (the explanation is the reason)");

    auto other_platform = Catalog();
    other_platform.records[1].manifest->platform =
        cyxwiz::runtime::CurrentBackendPackPlatformId() == std::string_view("win64") ? "linux64"
                                                                                      : "win64";
    Check(MuJoCoCard(InstallerCards(
                         cyxwiz::BuildBackendPackCatalogRecords(other_platform, {}), {}))
                  .status == cyxwiz::AddOnCardStatus::NotPublished,
          "Another platform's pack does not count as published here");

    auto diagnostic = Catalog();
    diagnostic.records[1].catalog_entry.support_status =
        cyxwiz::runtime::BackendPackSupportStatus::Diagnostic;
    diagnostic.records[1].manifest->compatibility.support_status =
        cyxwiz::runtime::BackendPackSupportStatus::Diagnostic;
    const auto diagnostic_records = cyxwiz::BuildBackendPackCatalogRecords(diagnostic, {});
    const auto diagnostic_card = MuJoCoCard(InstallerCards(diagnostic_records, {}));
    Check(diagnostic_card.status == cyxwiz::AddOnCardStatus::Unavailable &&
              !diagnostic_card.can_select &&
              !cyxwiz::ResolveBackendPackInstallerSelection(
                   cyxwiz::BackendPackInstallChoice::Custom, diagnostic_records, {kMuJoCoPack})
                   .valid,
          "A diagnostic add-on is never offered (plugin delivery is supported-only)");
}

void TestUnknownAddOnGetsAGenericCard() {
    auto snapshot = Catalog();
    auto other = MuJoCoRecord("cyxwiz-plugin-other-1.0.0-1-win64-x86_64");
    other.manifest->plugin_id = "com.example.other";
    other.manifest->licenses = {"cyxwiz-package"};
    snapshot.records.push_back(other);
    const auto cards =
        InstallerCards(cyxwiz::BuildBackendPackCatalogRecords(snapshot, {}), {});
    Check(cards.size() == 2 && cards[0].key == kMuJoCoPlugin && cards[1].key == "com.example.other" &&
              cards[1].title == "com.example.other" &&
              cards[1].licence == "Its licence files come with the add-on." &&
              cards[1].status == cyxwiz::AddOnCardStatus::Optional,
          "Known add-ons come first; another plugin pack still gets a card");
    Check(cyxwiz::AddOnTitle(kMuJoCoPlugin) == "Simulation (MuJoCo)" &&
              cyxwiz::KnownAddOnPluginIds() == std::vector<std::string>{kMuJoCoPlugin},
          "Shared add-on names");
}

// An add-on is called what its plugin calls itself: the signed pack carries
// the plugin.json name and description, for any plugin, with no table entry.
void TestAddOnWordsComeFromThePack() {
    constexpr const char* kFluidPlugin = "org.example.fluid-lab";
    constexpr const char* kFluidPack = "cyxwiz-plugin-fluid-lab-2.0.0-1-win64-x86_64";
    const auto fluid_card = [&](const std::vector<cyxwiz::AddOnCardView>& cards) {
        const auto card = std::find_if(cards.begin(), cards.end(), [&](const auto& candidate) {
            return candidate.key == kFluidPlugin;
        });
        Check(card != cards.end(), "A plugin pack of the catalog has a card");
        return *card;
    };
    auto fluid = MuJoCoRecord(kFluidPack);
    fluid.manifest->plugin_id = kFluidPlugin;
    fluid.manifest->plugin_name = "Fluid Lab";
    fluid.manifest->plugin_description = "Fluid simulation: tanks, pipes and pumps.";
    auto snapshot = Catalog();
    snapshot.records.push_back(fluid);

    const auto offered = cyxwiz::BuildBackendPackCatalogRecords(snapshot, ActiveBase());
    const auto* record = FindRecord(offered, kFluidPack);
    Check(record && record->plugin_name == "Fluid Lab" &&
              record->plugin_description == "Fluid simulation: tanks, pipes and pumps.",
          "The record carries the pack's name and description");
    const auto card = fluid_card(InstallerCards(offered, {}));
    Check(card.title == "Fluid Lab" &&
              card.description == "Fluid simulation: tanks, pipes and pumps." &&
              Detail(card, "Plugin") == kFluidPlugin,
          "The card shows the plugin's own name and description: " + card.title);
    Check(fluid_card(EngineCards(offered)).title == "Fluid Lab", "So does the Engine's card");

    // A pack made before manifests carried them: this release's wording for an
    // add-on it expects, and the plugin id for any other, as before.
    const auto old_mujoco = MuJoCoCard(InstallerCards(offered, {}));
    Check(old_mujoco.title == "Simulation (MuJoCo)" &&
              old_mujoco.description.find("MuJoCo environments") != std::string::npos,
          "An older pack of an expected add-on keeps this release's wording");
    auto old_fluid = snapshot;
    old_fluid.records.back().manifest->plugin_name.clear();
    old_fluid.records.back().manifest->plugin_description.clear();
    const auto old_card = fluid_card(
        InstallerCards(cyxwiz::BuildBackendPackCatalogRecords(old_fluid, ActiveBase()), {}));
    Check(old_card.title == kFluidPlugin &&
              old_card.description == "An optional add-on from the signed catalog.",
          "An older pack of any other plugin shows under its id");

    // The pack's words win over this release's wording
    auto renamed = Catalog();
    renamed.records[1].manifest->plugin_name = "Simulation (MuJoCo 4)";
    renamed.records[1].manifest->plugin_description = "Physics for robots.";
    const auto renamed_card = MuJoCoCard(
        InstallerCards(cyxwiz::BuildBackendPackCatalogRecords(renamed, ActiveBase()), {}));
    Check(renamed_card.title == "Simulation (MuJoCo 4)" &&
              renamed_card.description == "Physics for robots.",
          "A named pack of an expected add-on shows its own words");

    // Installed: the summary lines and the uninstall confirmation use them too
    cyxwiz::runtime::ActivePluginsState active;
    active.base_pack_id = kBase;
    active.plugins.push_back({kFluidPlugin, kFluidPack});
    const auto installed = cyxwiz::BuildBackendPackCatalogRecords(snapshot, ActiveBase(), active);
    Check(Subjects(cyxwiz::BuildPackRemovalWording(installed, kFluidPack)) == "Add-on: Fluid Lab",
          "The uninstall confirmation names the add-on by its own name");
    Check(Summary({}, {kFluidPack}, offered) ==
              std::vector<std::string>{"Fluid Lab"},
          "The summary names it by its own name");
    const auto selection = cyxwiz::ResolveBackendPackInstallerSelection(
        cyxwiz::BackendPackInstallChoice::Custom, offered, {kFluidPack});
    const auto plan = cyxwiz::BuildBackendPackInstallerPlan(
        selection, offered, cyxwiz::CyxWizInstallerMode::Maintenance);
    Check(plan.valid && cyxwiz::PlannedAddOnLines(plan, offered) ==
                            std::vector<std::string>{"Fluid Lab"},
          "The plan names it by its own name: " + plan.message);

    // No longer in the catalog: the name comes from the signed manifest kept
    // when it was installed
    cyxwiz::runtime::VerifiedBackendPackCatalogSnapshot unlisted;
    unlisted.records = {BaseRecord()};
    unlisted.installed_manifests.push_back(*fluid.manifest);
    const auto kept = cyxwiz::BuildBackendPackCatalogRecords(unlisted, ActiveBase(), active);
    Check(fluid_card(InstallerCards(kept, {})).title == "Fluid Lab",
          "An installed add-on the catalog dropped keeps its name");

    // One source of words per plugin: an older pack without words beside a
    // newer one with them. Whichever pack a screen is about, the add-on has
    // the newer pack's name.
    constexpr const char* kFluidNext = "cyxwiz-plugin-fluid-lab-2.1.0-1-win64-x86_64";
    auto old_wordless = fluid;
    old_wordless.manifest->plugin_name.clear();
    old_wordless.manifest->plugin_description.clear();
    old_wordless.manifest->generated_utc = "2026-08-01T00:00:00Z";
    auto newer = MuJoCoRecord(kFluidNext, "2");
    newer.manifest->plugin_id = kFluidPlugin;
    newer.manifest->plugin_name = "Fluid Lab";
    newer.manifest->plugin_description = "Fluid simulation: tanks, pipes and pumps.";
    newer.manifest->generated_utc = "2026-09-01T00:00:00Z";
    cyxwiz::runtime::VerifiedBackendPackCatalogSnapshot mixed;
    mixed.records = {BaseRecord(), old_wordless, newer};
    mixed.installed_manifests.push_back(*old_wordless.manifest);
    const auto mixed_records = cyxwiz::BuildBackendPackCatalogRecords(mixed, ActiveBase(), active);
    const auto* old_record = FindRecord(mixed_records, kFluidPack);
    Check(old_record && old_record->plugin_name.empty() && old_record->installed,
          "The installed older pack carries no words of its own");
    const auto words = cyxwiz::AddOnWordsFor(mixed_records, kFluidPlugin);
    Check(words.title == "Fluid Lab" && words.description == "Fluid simulation: tanks, pipes and pumps.",
          "The add-on's words are its newest named pack's: " + words.title);
    Check(fluid_card(InstallerCards(mixed_records, {})).title == "Fluid Lab" &&
              fluid_card(EngineCards(mixed_records)).title == "Fluid Lab" &&
              Subjects(cyxwiz::BuildPackRemovalWording(mixed_records, kFluidPack)) == "Add-on: Fluid Lab" &&
              Summary({}, {kFluidPack}, mixed_records) ==
                  std::vector<std::string>{"Fluid Lab"} &&
              Summary({}, {kFluidNext}, mixed_records) ==
                  std::vector<std::string>{"Fluid Lab"},
          "The card, the summary and the uninstall confirmation name it alike, for either pack");

    // The name changed between versions: the newest signed name is used
    // everywhere, also where the older pack is the subject.
    auto renamed_old = fluid;
    renamed_old.manifest->plugin_name = "Fluid Bench";
    renamed_old.manifest->generated_utc = "2026-08-01T00:00:00Z";
    cyxwiz::runtime::VerifiedBackendPackCatalogSnapshot two_names;
    two_names.records = {BaseRecord(), newer, renamed_old};  // the list order does not decide
    two_names.installed_manifests.push_back(*renamed_old.manifest);
    const auto two_name_records = cyxwiz::BuildBackendPackCatalogRecords(two_names, ActiveBase(), active);
    Check(cyxwiz::AddOnWordsFor(two_name_records, kFluidPlugin).title == "Fluid Lab" &&
              fluid_card(InstallerCards(two_name_records, {})).title == "Fluid Lab" &&
              Subjects(cyxwiz::BuildPackRemovalWording(two_name_records, kFluidPack)) == "Add-on: Fluid Lab",
          "A renamed add-on shows its newest name");
    // Equal generation times are usual (a release build signs its packs with
    // one): the choice still never follows the order of the list.
    const auto tied = [&](const char* pack_id, const char* name, const char* version) {
        cyxwiz::BackendPackManagerRecord record;
        record.pack_kind = cyxwiz::BackendPackRecordKind::Plugin;
        record.plugin_id = kFluidPlugin;
        record.pack_id = pack_id;
        record.plugin_name = name;
        record.package_version = version;
        record.plugin_words_utc = "2026-08-20T00:00:00Z";
        record.compatibility.emplace();
        record.compatibility->eligibility = cyxwiz::runtime::BackendPackEligibility::Compatible;
        return record;
    };
    const auto title_both_orders = [&](const cyxwiz::BackendPackManagerRecord& left,
                                       const cyxwiz::BackendPackManagerRecord& right) {
        const auto forward = cyxwiz::AddOnWordsFor({left, right}, kFluidPlugin).title;
        const auto backward = cyxwiz::AddOnWordsFor({right, left}, kFluidPlugin).title;
        Check(forward == backward, "The order of the list decided the name: " + forward + " / " + backward);
        return forward;
    };
    Check(title_both_orders(tied("fluid-a", "Version two", "2"), tied("fluid-b", "Version ten", "10")) ==
              "Version ten",
          "On equal times the higher package version names the add-on (10 over 2, as numbers)");
    Check(title_both_orders(tied("fluid-a", "Pack a", "3"), tied("fluid-b", "Pack b", "3")) == "Pack b",
          "On equal times and versions the pack id decides");
    auto other_release = tied("fluid-z", "For another release", "9");
    other_release.compatibility->eligibility = cyxwiz::runtime::BackendPackEligibility::Incompatible;
    auto left_behind = tied("fluid-y", "Left from another Engine", "9");
    left_behind.installed_for_other_base = true;
    Check(title_both_orders(tied("fluid-a", "For this release", "1"), other_release) == "For this release" &&
              title_both_orders(tied("fluid-a", "For this release", "1"), left_behind) == "For this release",
          "On equal times a pack this Engine release can take names the add-on, whatever the versions");
    auto newer_other = other_release;
    newer_other.plugin_words_utc = "2026-09-01T00:00:00Z";
    Check(title_both_orders(tied("fluid-a", "For this release", "1"), newer_other) == "For another release",
          "A newer signed pack still names the add-on (the pack a CPU Engine update installs)");

    Check(cyxwiz::AddOnWordsFor(mixed_records, "org.example.none").title == "org.example.none" &&
              cyxwiz::AddOnWordsFor({}, kMuJoCoPlugin).title == "Simulation (MuJoCo)",
          "No named pack: this release's wording, else the plugin id");

    Check(cyxwiz::AddOnTitle(kFluidPlugin, "Fluid Lab") == "Fluid Lab" &&
              cyxwiz::AddOnTitle(kFluidPlugin) == kFluidPlugin &&
              cyxwiz::AddOnTitle(kMuJoCoPlugin, "Other") == "Other" &&
              cyxwiz::AddOnDescription(kFluidPlugin, "Fluids.") == "Fluids." &&
              cyxwiz::AddOnDescription(kFluidPlugin) ==
                  "An optional add-on from the signed catalog.",
          "Name order: the pack's, this release's, the plugin id");
}

// After a CPU base update the add-on is still listed for the old base: the
// Engine no longer loads it. Its card says so, offers this base's pack when
// the catalog has one, and always offers Uninstall add-on.
void TestAddOnInstalledForAnotherBase() {
    constexpr const char* kOldBase = "cyxwiz-base-0.1.0-1-win64-x86_64";
    constexpr const char* kOldPack = "cyxwiz-plugin-mujoco-0.1.0-1-win64-x86_64";
    const auto old_list = ActiveMuJoCo(kOldPack, kOldBase);

    cyxwiz::runtime::VerifiedBackendPackCatalogSnapshot base_only;
    base_only.records = {BaseRecord()};
    const auto lost = cyxwiz::BuildBackendPackCatalogRecords(base_only, ActiveBase(), old_list);
    const auto* stale = FindRecord(lost, kOldPack);
    Check(stale && stale->installed && !stale->active && stale->installed_for_other_base &&
              stale->plugin_id == kMuJoCoPlugin && stale->companion_base_id == kOldBase,
          "An add-on listed for another base is an installed, inactive record");
    const auto lost_card = MuJoCoCard(InstallerCards(lost, {}));
    Check(lost_card.status == cyxwiz::AddOnCardStatus::NeedsReinstall &&
              lost_card.status_text == "Needs reinstall" &&
              lost_card.tone == cyxwiz::InstallerPackPresentationTone::Warning &&
              lost_card.can_uninstall && lost_card.installed_pack_id == kOldPack &&
              !lost_card.can_select && !lost_card.can_install && !lost_card.checked &&
              lost_card.pack_id.empty() &&
              lost_card.explanation ==
                  "Installed for another CyxWiz Engine release, so the Engine no longer loads "
                  "it. No version for this release is published yet; Uninstall add-on removes "
                  "its files.",
          "With no pack for this base the card offers only Uninstall add-on");
    Check(cyxwiz::BuildPackRemovalWording(lost, kOldPack).title == "Uninstall add-on",
          "Its uninstall confirmation speaks of an add-on");
    Check(Resolve(lost, kMuJoCoPlugin).empty(),
          "Nothing is ticked for it");

    const auto offered = cyxwiz::BuildBackendPackCatalogRecords(Catalog(), ActiveBase(), old_list);
    const auto offered_card = MuJoCoCard(InstallerCards(offered, {}));
    Check(offered_card.status == cyxwiz::AddOnCardStatus::NeedsReinstall &&
              offered_card.status_text == "Needs reinstall" && offered_card.can_select &&
              offered_card.can_install && offered_card.can_uninstall &&
              offered_card.pack_id == kMuJoCoPack && offered_card.installed_pack_id == kOldPack &&
              Detail(offered_card, "Installed pack") == kOldPack &&
              Detail(offered_card, "Installed for CPU Engine") == kOldBase,
          "With a pack for this base the card offers to reinstall it");
    const auto ticked = MuJoCoCard(InstallerCards(offered, {kMuJoCoPack}));
    Check(ticked.checked && ticked.status_text == "Reinstall selected" &&
              ticked.tone == cyxwiz::InstallerPackPresentationTone::Accent,
          "A ticked reinstall says so");
    Check(offered_card.explanation.find("Select it to install") != std::string::npos &&
              ticked.explanation ==
                  "Installed for another CyxWiz Engine release, so the Engine no longer loads "
                  "it. The version for this release installs with the other changes.",
          "Select it ... shows only while the card is unticked: " + ticked.explanation);
    Check(Resolve(offered, kMuJoCoPlugin) == kMuJoCoPack,
          "The Engine's Reinstall add-on ticks this base's pack");
    const auto plan = cyxwiz::BuildBackendPackInstallerPlan(
        cyxwiz::ResolveBackendPackInstallerSelection(cyxwiz::BackendPackInstallChoice::Custom,
                                                     offered, {kMuJoCoPack}),
        offered, cyxwiz::CyxWizInstallerMode::Maintenance);
    Check(plan.valid && plan.plugin_pack_ids == std::vector<std::string>{kMuJoCoPack},
          "The reinstall goes through the add-on plan list");
}

// --select <id>: an add-on follows its card, a compute pack its own rule.
void TestResolvePackToSelect() {
    const auto fresh = cyxwiz::BuildBackendPackCatalogRecords(Catalog(), ActiveBase());
    Check(Resolve(fresh, kMuJoCoPlugin) == kMuJoCoPack &&
              Resolve(fresh, kMuJoCoPack) == kMuJoCoPack,
          "An add-on not installed is ticked by plugin id or pack id");
    const auto installed =
        cyxwiz::BuildBackendPackCatalogRecords(Catalog(), ActiveBase(), ActiveMuJoCo());
    Check(Resolve(installed, kMuJoCoPlugin).empty(),
          "An installed add-on is not ticked again");

    // Two packs of the add-on: the card's pack (the one this base takes) is
    // ticked, never just the first one listed.
    auto two = Catalog();
    two.records.insert(two.records.begin() + 1,
                       MuJoCoRecord("cyxwiz-plugin-mujoco-1.0.0-0-win64-x86_64", "1",
                                    "cyxwiz-base-0.1.0-1-win64-x86_64"));
    const auto two_records = cyxwiz::BuildBackendPackCatalogRecords(two, ActiveBase());
    Check(MuJoCoCard(InstallerCards(two_records, {})).pack_id == kMuJoCoPack &&
              Resolve(two_records, kMuJoCoPlugin) == kMuJoCoPack,
          "The add-on is ticked through its card's pack");
    Check(Resolve(two_records, kBase).empty() &&
              Resolve(two_records, "missing").empty() &&
              Resolve(two_records, "").empty(),
          "The CPU base and unknown ids are never ticked");
}

// A CPU base update with the add-on installed, as the adapter lists it: the
// base with its update, the add-on's pack for the installed base and, when
// the catalog has one, its pack for the new base (installed for the old base,
// so its update is blocked and it does not fit the running base).
constexpr const char* kNewBase = "cyxwiz-base-0.2.0-2-win64-x86_64";
constexpr const char* kNewBasePack = "cyxwiz-plugin-mujoco-1.0.0-3-win64-x86_64";

std::vector<cyxwiz::BackendPackManagerRecord> BaseUpdateRecords(bool old_pack_listed,
                                                                bool new_pack_listed) {
    cyxwiz::BackendPackManagerRecord base;
    base.backend = "cpu";
    base.pack_id = kNewBase;
    base.installed = true;
    base.installed_pack_id = kBase;
    base.update_available = true;
    base.catalog_support = cyxwiz::BackendPackCatalogSupport::Supported;
    base.delivery_metadata_available = true;
    base.download_size_bytes = 54;

    cyxwiz::BackendPackManagerRecord old_pack;
    old_pack.pack_kind = cyxwiz::BackendPackRecordKind::Plugin;
    old_pack.plugin_id = kMuJoCoPlugin;
    old_pack.pack_id = kMuJoCoPack;
    old_pack.installed_pack_id = kMuJoCoPack;
    old_pack.package_version = "1";
    old_pack.companion_base_id = kBase;
    old_pack.download_size_bytes = kMuJoCoArchiveBytes;
    old_pack.licenses = {"gymnasium", "mujoco"};
    old_pack.installed = true;
    old_pack.active = true;
    old_pack.catalog_support = cyxwiz::BackendPackCatalogSupport::Supported;
    old_pack.delivery_metadata_available = true;
    old_pack.compatibility.emplace();
    old_pack.compatibility->eligibility = cyxwiz::runtime::BackendPackEligibility::Compatible;
    old_pack.compatibility->install_recommendation =
        cyxwiz::runtime::BackendPackInstallRecommendation::AvailableAfterVerification;
    old_pack.update_decision = cyxwiz::runtime::BackendPackUpdateDecision{
        cyxwiz::runtime::BackendPackUpdateDisposition::SamePackage,
        "Already installed; no package download is needed"};

    auto new_pack = old_pack;
    new_pack.pack_id = kNewBasePack;
    new_pack.package_version = "3";
    new_pack.companion_base_id = kNewBase;
    new_pack.active = false;
    new_pack.compatibility->eligibility = cyxwiz::runtime::BackendPackEligibility::Incompatible;
    new_pack.compatibility->rule = cyxwiz::runtime::BackendPackCompatibilityRule::CompanionBase;
    new_pack.compatibility->install_recommendation =
        cyxwiz::runtime::BackendPackInstallRecommendation::NotOffered;
    new_pack.update_decision = cyxwiz::runtime::BackendPackUpdateDecision{
        cyxwiz::runtime::BackendPackUpdateDisposition::Unknown,
        "Backend updates require the same companion CPU base"};

    std::vector<cyxwiz::BackendPackManagerRecord> records{base};
    if (old_pack_listed) records.push_back(old_pack);
    if (new_pack_listed) records.push_back(new_pack);
    return records;
}

// Every word on a card, details included.
std::string CardWords(const cyxwiz::AddOnCardView& card) {
    std::string words = card.status_text + '\n' + card.facts + '\n' + card.explanation + '\n' +
                        card.action_hint + '\n' + card.select_disabled_reason;
    for (const auto& [name, value] : card.details) words += '\n' + name + ": " + value;
    return words;
}

// The plan's base update reinstalls the add-on: the card says so in add-on
// words, never in the compute update policy's.
void TestBaseUpdateReinstallsAddOn() {
    for (const bool old_pack_listed : {true, false}) {
        const auto records = BaseUpdateRecords(old_pack_listed, true);
        const auto card = MuJoCoCard(InstallerCards(records, {}));
        Check(card.status == cyxwiz::AddOnCardStatus::WithEngineUpdate &&
                  card.status_text == "Comes with the Engine update" &&
                  card.tone == cyxwiz::InstallerPackPresentationTone::Accent &&
                  card.explanation == "Reinstalled for the new CPU Engine with this update." &&
                  card.checked && !card.can_select && !card.can_install && card.can_uninstall &&
                  card.action_hint.empty(),
              "A base update that reinstalls the add-on says so on its card");
        Check(card.pack_id == kNewBasePack && card.installed_pack_id == kMuJoCoPack &&
                  card.facts == "Version 3  |  3.2 MiB  |  Requires: the CPU Engine update" &&
                  Detail(card, "Installed pack") == kMuJoCoPack &&
                  Detail(card, "Built for CPU Engine") == kNewBase,
              "The card shows the pack the update installs: " + card.facts);
        const auto words = CardWords(card);
        Check(words.find("Backend") == std::string::npos &&
                  words.find("companion") == std::string::npos &&
                  words.find("Update blocked") == std::string::npos,
              "No compute-pack wording on an add-on card: " + words);
        Check(Resolve(records, kMuJoCoPlugin).empty(),
              "Nothing to tick: it comes with the update");
    }

    // The add-on was renamed between the installed pack and the one the CPU
    // Engine update installs: the card shows that pack, under its name.
    for (const bool old_pack_listed : {true, false}) {
        auto renamed = BaseUpdateRecords(old_pack_listed, true);
        bool old_named = false, new_named = false;
        for (auto& record : renamed) {
            if (record.pack_kind != cyxwiz::BackendPackRecordKind::Plugin) continue;
            if (record.pack_id == kNewBasePack) {
                record.plugin_name = "Simulation (MuJoCo 4)";
                record.plugin_description = "Physics for the new Engine.";
                record.plugin_words_utc = "2026-10-01T00:00:00Z";
                new_named = true;
            } else {
                record.plugin_name = "Simulation (MuJoCo 3)";
                record.plugin_description = "Physics for the old Engine.";
                record.plugin_words_utc = "2026-08-01T00:00:00Z";
                old_named = true;
            }
        }
        const auto card = MuJoCoCard(InstallerCards(renamed, {}));
        // The installed pack has a record of its own only while the catalog lists it
        Check((old_named || !old_pack_listed) && new_named && card.pack_id == kNewBasePack &&
                  card.title == "Simulation (MuJoCo 4)" &&
                  card.description == "Physics for the new Engine.",
              "A base-update card shows the words of the pack the update installs: " + card.title);
    }

    // Without a base update the blocked pack keeps add-on words too.
    auto records = BaseUpdateRecords(false, true);
    records.front().update_available = false;
    const auto blocked = MuJoCoCard(InstallerCards(records, {}));
    Check(blocked.status == cyxwiz::AddOnCardStatus::UpdateBlocked &&
              blocked.explanation ==
                  "The catalog's version is built for a different CyxWiz Engine release, so the "
                  "installed version stays until the CPU Engine is updated." &&
              CardWords(blocked).find("Backend") == std::string::npos,
          "A blocked add-on update is explained in add-on words: " + blocked.explanation);
}

// The plan's base update has no pack of the add-on for the new base: the card
// warns that the Engine stops loading it, and offers Uninstall add-on.
void TestBaseUpdateLosesAddOn() {
    const auto records = BaseUpdateRecords(true, false);
    const auto card = MuJoCoCard(InstallerCards(records, {}));
    Check(card.status == cyxwiz::AddOnCardStatus::Installed && card.can_uninstall &&
              card.installed_pack_id == kMuJoCoPack &&
              card.action_hint ==
                  "The CPU Engine update stops loading this add-on until a version for the new "
                  "Engine is published. You can uninstall it.",
          "The card warns that the base update stops the add-on loading: " + card.action_hint);

    // The installed version comes from the manifest kept at installation
    // when the catalog no longer lists the add-on.
    cyxwiz::runtime::VerifiedBackendPackCatalogSnapshot base_only;
    base_only.records = {BaseRecord()};
    base_only.installed_manifests.push_back(*MuJoCoRecord().manifest);
    const auto unlisted = MuJoCoCard(InstallerCards(
        cyxwiz::BuildBackendPackCatalogRecords(base_only, ActiveBase(), ActiveMuJoCo()), {}));
    Check(unlisted.facts == "Version 1  |  Requires: CPU Engine (this release)" &&
              unlisted.licence ==
                  "Includes MuJoCo by Google DeepMind (Apache-2.0 licence) and Gymnasium task "
                  "models (MIT licence).",
          "An unlisted installed add-on keeps its version: " + unlisted.facts);
}

// The add-on records of a base update with the add-on not installed.
std::vector<cyxwiz::BackendPackManagerRecord> NotInstalled(
    std::vector<cyxwiz::BackendPackManagerRecord> records) {
    for (auto& record : records) {
        if (record.pack_kind != cyxwiz::BackendPackRecordKind::Plugin) continue;
        record.installed = false;
        record.active = false;
        record.installed_pack_id.clear();
        record.update_decision.reset();
    }
    return records;
}

// An add-on not installed during a base update: the plan refuses the old
// base's pack, so the card is locked and says it can be added after the update.
void TestBaseUpdateLocksAddOnNotInstalled() {
    for (const bool new_pack_listed : {true, false}) {
        const auto records = NotInstalled(BaseUpdateRecords(true, new_pack_listed));
        cyxwiz::BackendPackInstallerSelection old_pack;
        old_pack.valid = true;
        old_pack.pack_ids = {kMuJoCoPack};
        Check(!cyxwiz::BuildBackendPackInstallerPlan(old_pack, records,
                                                     cyxwiz::CyxWizInstallerMode::Maintenance)
                   .valid,
              "The plan refuses the old base's pack during a base update");
        const auto card = MuJoCoCard(InstallerCards(records, {}));
        Check(card.status == cyxwiz::AddOnCardStatus::AfterEngineUpdate &&
                  card.status_text == "After the Engine update" && !card.checked &&
                  !card.can_select && !card.can_install && !card.can_uninstall &&
                  card.installed_pack_id.empty(),
              "The card is locked during a base update: " + card.status_text);
        Check(card.explanation ==
                  (new_pack_listed
                       ? "This add-on can be added after the CPU Engine update. Install the "
                         "update first, then open the installer again to add it."
                       : "This add-on can be added after the CPU Engine update, once a version "
                         "for the new Engine is published."),
              "The card says it can be added after the update: " + card.explanation);
        Check(new_pack_listed
                  ? card.pack_id == kNewBasePack &&
                        card.facts == "Version 3  |  3.2 MiB  |  Requires: the CPU Engine update"
                  : card.facts.empty(),
              "The facts name the pack for the new Engine, or nothing: " + card.facts);
        Check(Resolve(records, kMuJoCoPlugin).empty() && Resolve(records, kMuJoCoPack).empty(),
              "--select ticks nothing during a base update");
    }
}

// The Engine's Installed packs: a CPU Engine update is only available there,
// so the cards say the Installer applies it; the Installer keeps its words.
void TestEngineManagerWording() {
    const auto kept = BaseUpdateRecords(true, true);
    const auto engine = MuJoCoCard(EngineCards(kept));
    Check(engine.status == cyxwiz::AddOnCardStatus::WithEngineUpdate &&
              engine.status_text == "CPU Engine update available" &&
              engine.explanation ==
                  "A CPU Engine update is available. The CyxWiz Installer reinstalls this "
                  "add-on with it." &&
              engine.can_uninstall && !engine.can_install,
          "The Engine says a CPU Engine update is available: " + engine.explanation);
    const auto engine_words = CardWords(engine);
    Check(engine_words.find("Comes with the Engine update") == std::string::npos &&
              engine_words.find("with this update") == std::string::npos,
          "No installer-time wording in the Engine: " + engine_words);
    const auto installer = MuJoCoCard(InstallerCards(kept, {}));
    Check(installer.status_text == "Comes with the Engine update" &&
              installer.explanation == "Reinstalled for the new CPU Engine with this update.",
          "The Installer keeps its wording: " + installer.explanation);

    const auto lost = MuJoCoCard(EngineCards(BaseUpdateRecords(true, false)));
    Check(lost.status == cyxwiz::AddOnCardStatus::Installed && lost.can_uninstall &&
              lost.action_hint ==
                  "A CPU Engine update is available. Once it is installed, the Engine stops "
                  "loading this add-on until a version for the new Engine is published. You "
                  "can uninstall it.",
          "The Engine warns what the available update does: " + lost.action_hint);

    const auto later = MuJoCoCard(EngineCards(NotInstalled(BaseUpdateRecords(true, true))));
    Check(later.status == cyxwiz::AddOnCardStatus::AfterEngineUpdate && !later.can_install &&
              later.explanation ==
                  "A CPU Engine update is available. This add-on can be added after it: update "
                  "the CPU Engine in the CyxWiz Installer first.",
          "The Engine says a new add-on comes after the update: " + later.explanation);
}

// Recovery and a fresh install never update the base: no base-update state.
void TestNoBaseUpdateStatesWithoutBaseUpdate() {
    cyxwiz::BackendPackInstallerSelection none;
    none.valid = true;
    for (const auto mode :
         {cyxwiz::CyxWizInstallerMode::RecoveryRequired, cyxwiz::CyxWizInstallerMode::FreshInstall}) {
        const auto kept = BaseUpdateRecords(true, true);
        Check(!cyxwiz::BuildBackendPackInstallerPlan(none, kept, mode).update_base &&
                  cyxwiz::FindBaseUpdate(kept, mode) == nullptr,
              "This mode's plan does not update the base");
        const auto card = MuJoCoCard(
            cyxwiz::BuildAddOnCards(kept, {}, cyxwiz::AddOnCardContext::Installer, mode));
        Check(card.status == cyxwiz::AddOnCardStatus::Installed && card.action_hint.empty() &&
                  CardWords(card).find("Engine update") == std::string::npos,
              "No base-update state without a base update: " + card.status_text);
        const auto lost = MuJoCoCard(cyxwiz::BuildAddOnCards(
            BaseUpdateRecords(true, false), {}, cyxwiz::AddOnCardContext::Installer, mode));
        Check(lost.action_hint.empty(), "No loss warning without a base update");
        const auto fresh = MuJoCoCard(cyxwiz::BuildAddOnCards(
            NotInstalled(BaseUpdateRecords(true, true)), {}, cyxwiz::AddOnCardContext::Installer,
            mode));
        Check(fresh.status != cyxwiz::AddOnCardStatus::AfterEngineUpdate,
              "No after-the-update lock without a base update");
    }
}

// The summary lists the add-ons a plan installs, with what happens to each.
void TestPlannedAddOnLines() {
    cyxwiz::BackendPackInstallerSelection none;
    none.valid = true;
    const auto kept = BaseUpdateRecords(true, true);
    const auto update_plan = cyxwiz::BuildBackendPackInstallerPlan(
        none, kept, cyxwiz::CyxWizInstallerMode::Maintenance);
    Check(update_plan.plugin_pack_ids == std::vector<std::string>{kNewBasePack} &&
              cyxwiz::PlannedAddOnLines(update_plan, kept) ==
                  std::vector<std::string>{
                      "Simulation (MuJoCo), reinstalled for the new CPU Engine"},
          "A base update lists the add-on it reinstalls");
    const auto lost = BaseUpdateRecords(true, false);
    Check(cyxwiz::PlannedAddOnLines(
              cyxwiz::BuildBackendPackInstallerPlan(none, lost,
                                                    cyxwiz::CyxWizInstallerMode::Maintenance),
              lost)
              .empty(),
          "An add-on with no pack for the new base is not listed (the warning counts it)");

    const auto fresh = cyxwiz::BuildBackendPackCatalogRecords(Catalog(), ActiveBase());
    const auto fresh_plan = cyxwiz::BuildBackendPackInstallerPlan(
        cyxwiz::ResolveBackendPackInstallerSelection(cyxwiz::BackendPackInstallChoice::Custom,
                                                     fresh, {kMuJoCoPack}),
        fresh, cyxwiz::CyxWizInstallerMode::Maintenance);
    Check(cyxwiz::PlannedAddOnLines(fresh_plan, fresh) ==
              std::vector<std::string>{"Simulation (MuJoCo)"},
          "A new add-on is listed by name");

    const auto stale = cyxwiz::BuildBackendPackCatalogRecords(
        Catalog(), ActiveBase(),
        ActiveMuJoCo("cyxwiz-plugin-mujoco-0.1.0-1-win64-x86_64",
                     "cyxwiz-base-0.1.0-1-win64-x86_64"));
    const auto stale_plan = cyxwiz::BuildBackendPackInstallerPlan(
        cyxwiz::ResolveBackendPackInstallerSelection(cyxwiz::BackendPackInstallChoice::Custom,
                                                     stale, {kMuJoCoPack}),
        stale, cyxwiz::CyxWizInstallerMode::Maintenance);
    Check(cyxwiz::PlannedAddOnLines(stale_plan, stale) ==
              std::vector<std::string>{"Simulation (MuJoCo), reinstalled for this CPU Engine"},
          "A reinstall for this base says so");

    constexpr const char* kNext = "cyxwiz-plugin-mujoco-1.0.0-2-win64-x86_64";
    auto snapshot = Catalog();
    snapshot.records[1] = MuJoCoRecord(kNext, "2");
    snapshot.installed_manifests.push_back(*MuJoCoRecord().manifest);
    const auto updated =
        cyxwiz::BuildBackendPackCatalogRecords(snapshot, ActiveBase(), ActiveMuJoCo());
    const auto updated_plan = cyxwiz::BuildBackendPackInstallerPlan(
        cyxwiz::ResolveBackendPackInstallerSelection(cyxwiz::BackendPackInstallChoice::Custom,
                                                     updated, {kNext}),
        updated, cyxwiz::CyxWizInstallerMode::Maintenance);
    Check(cyxwiz::PlannedAddOnLines(updated_plan, updated) ==
              std::vector<std::string>{"Simulation (MuJoCo), updated"},
          "An add-on update says so");

    // A refused plan still lists the ticked add-ons by name; a valid plan
    // lists its own lines.
    const auto refused_records = NotInstalled(BaseUpdateRecords(true, false));
    cyxwiz::BackendPackInstallerSelection ticked;
    ticked.valid = true;
    ticked.pack_ids = {kBase, kMuJoCoPack};
    const auto refused = cyxwiz::BuildBackendPackInstallerPlan(
        ticked, refused_records, cyxwiz::CyxWizInstallerMode::Maintenance);
    Check(!refused.valid &&
              Summary(refused, {kBase, kMuJoCoPack}, refused_records) ==
                  std::vector<std::string>{"Simulation (MuJoCo)"},
          "A refused plan's summary lists the ticked add-on by name");
    Check(Summary(update_plan, {}, kept) ==
              cyxwiz::PlannedAddOnLines(update_plan, kept),
          "A valid plan's summary lists the plan's add-on lines");
}

// An installed add-on whose files differ from its signed package (the check
// the Engine runs before it loads one): Damaged, with Repair (mockup of
// 2026-11-25: Engine Installed packs, Installer Add-ons).
void TestDamagedCard() {
    auto records =
        cyxwiz::BuildBackendPackCatalogRecords(Catalog(), ActiveBase(), ActiveMuJoCo());
    for (auto& record : records) {
        if (record.pack_id != kMuJoCoPack) continue;
        record.files_checked = true;
        record.files_listed = 15;
        record.files_checked_at = "14:02";
    }
    Check(MuJoCoCard(InstallerCards(records, {})).status == cyxwiz::AddOnCardStatus::Installed &&
              Detail(MuJoCoCard(EngineCards(records)), "Files") == "15 match the signed list" &&
              Detail(MuJoCoCard(EngineCards(records)), "Signed metadata") == "Verified",
          "An add-on whose files match stays Installed, its check under Details");

    const std::string dll =
        std::filesystem::path("bin/mujoco.dll").make_preferred().string();
    for (auto& record : records) {
        if (record.pack_id == kMuJoCoPack)
            record.file_issues = {{"bin/mujoco.dll", cyxwiz::plugin::PackFileProblem::ContentDiffers}};
    }
    const auto engine = MuJoCoCard(EngineCards(records));
    Check(engine.status == cyxwiz::AddOnCardStatus::Damaged && engine.status_text == "Damaged" &&
              engine.tone == cyxwiz::InstallerPackPresentationTone::Danger && engine.can_repair &&
              engine.can_uninstall && !engine.can_install,
          "The Engine's card reads Damaged with Repair add-on... and Uninstall add-on...");
    Check(engine.explanation ==
              dll + " does not match its signed package, so the Engine does not load it. "
                    "Repair puts the signed files back once the Engine is closed; your graphs and projects are "
                    "not touched.",
          "The Engine's wording: " + engine.explanation);
    Check(Detail(engine, "Files") == "1 of 15 differs: " + dll && Detail(engine, "Checked") == "at 14:02" &&
              Detail(engine, "Signed metadata") == "Verified",
          "Details say which file differs and when it was checked");

    const auto unticked = MuJoCoCard(InstallerCards(records, {}));
    Check(unticked.status == cyxwiz::AddOnCardStatus::Damaged && unticked.status_text == "Damaged" &&
              unticked.can_select && !unticked.checked,
          "Unticked, the Installer's card reads Damaged");
    const auto ticked = MuJoCoCard(InstallerCards(records, {kMuJoCoPack}));
    Check(ticked.status_text == "Repair selected" &&
              ticked.tone == cyxwiz::InstallerPackPresentationTone::Accent && ticked.checked &&
              ticked.explanation ==
                  dll + " does not match its signed package, so the Engine does not load this add-on. "
                        "Review & repair puts the signed files back.",
          "Ticked, it reads Repair selected");
    Check(Resolve(records, kMuJoCoPlugin) == kMuJoCoPack,
          "The Engine's Repair add-on... ticks the installed pack (--select)");

    const auto selection = cyxwiz::ResolveBackendPackInstallerSelection(
        cyxwiz::BackendPackInstallChoice::Custom, records, {kMuJoCoPack});
    const auto plan = cyxwiz::BuildBackendPackInstallerPlan(
        selection, records, cyxwiz::CyxWizInstallerMode::Maintenance);
    Check(plan.valid && plan.plugin_pack_ids == std::vector<std::string>{kMuJoCoPack} &&
              plan.repair_plugin_pack_ids == std::vector<std::string>{kMuJoCoPack},
          "A ticked damaged add-on is repaired by the plan: " + plan.message);
    const auto lines = cyxwiz::PlannedAddOnLines(plan, records);
    Check(lines == std::vector<std::string>{"Simulation (MuJoCo), repaired"},
          "The summary says it is repaired");
}

// The third parties in a pack: known ones in words, the rest counted by name.
void TestLicenceLine() {
    const auto line = [](std::vector<std::string> licences) {
        auto catalog = Catalog();
        catalog.records[1].manifest->licenses = std::move(licences);
        return MuJoCoCard(InstallerCards(cyxwiz::BuildBackendPackCatalogRecords(catalog, {}), {})).licence;
    };
    const auto expect = [&](std::vector<std::string> licences, const std::string& expected) {
        const auto actual = line(std::move(licences));
        Check(actual == expected, "Licence line: " + actual + " / expected: " + expected);
    };
    expect({}, "");
    expect({"plugin-license"}, "Its licence files come with the add-on.");
    expect({"plugin-license", "mujoco", "godot"},
           "Includes Godot Engine (MIT licence) and MuJoCo by Google DeepMind (Apache-2.0 licence).");
    expect({"gymnasium", "mujoco", "godot"},
           "Includes Godot Engine (MIT licence), MuJoCo by Google DeepMind (Apache-2.0 licence) and "
           "Gymnasium task models (MIT licence).");
    expect({"plugin-license", "godot", "godot-third-party", "zlib"},
           "Includes Godot Engine (MIT licence) and 1 more (zlib). All licence files come with the add-on.");
    expect({"zlib", "mujoco", "openssl", "godot", "assimp"},
           "Includes Godot Engine (MIT licence), MuJoCo by Google DeepMind (Apache-2.0 licence) and 3 more "
           "(zlib, openssl, assimp). All licence files come with the add-on.");
    expect({"godot", "a", "b", "c", "d", "a"},
           "Includes Godot Engine (MIT licence) and 4 more (a, b, c, ...). All licence files come with the "
           "add-on.");
    expect({"plugin-license", "zlib"},
           "Includes 1 third-party component (zlib). All licence files come with the add-on.");
    expect({"a", "b", "c", "d"},
           "Includes 4 third-party components (a, b, c, ...). All licence files come with the add-on.");
}

// Add-ons that need other add-ons: made-up packs of one signed catalog.
constexpr const char* kWorlds = "com.example.robot-worlds";
constexpr const char* kEditor = "com.example.world-editor";
constexpr const char* kTools = "com.example.asset-tools";
constexpr const char* kTracks = "com.example.track-lab";

std::string PackOf(const std::string& plugin_id, const std::string& version = "1") {
    return plugin_id + "-" + version + "-win64-x86_64";
}

cyxwiz::runtime::VerifiedBackendPackCatalogRecord AddOn(
    const std::string& plugin_id, std::vector<std::string> needs = {},
    const std::string& version = "1", const std::string& base = kBase) {
    auto record = MuJoCoRecord(PackOf(plugin_id, version), version, base);
    auto& manifest = *record.manifest;
    manifest.plugin_id = plugin_id;
    manifest.plugin_name = plugin_id == kWorlds   ? "Robot Worlds"
                           : plugin_id == kEditor ? "World Editor"
                           : plugin_id == kTools  ? "Asset Tools"
                                                  : "Track Lab";
    manifest.plugin_requires = std::move(needs);
    manifest.archive.size = 1024;
    manifest.licenses = {"plugin-license"};
    return record;
}

using AddOns = std::vector<cyxwiz::runtime::VerifiedBackendPackCatalogRecord>;

// Catalog records of an installation with `installed` (their signed manifests
// kept), offered `offered`.
std::vector<cyxwiz::BackendPackManagerRecord> AddOnRecords(const AddOns& offered,
                                                           const AddOns& installed = {}) {
    cyxwiz::runtime::VerifiedBackendPackCatalogSnapshot snapshot;
    snapshot.records = {BaseRecord()};
    snapshot.records.insert(snapshot.records.end(), offered.begin(), offered.end());
    cyxwiz::runtime::ActivePluginsState active;
    active.base_pack_id = kBase;
    for (const auto& record : installed) {
        active.plugins.push_back({record.manifest->plugin_id, record.manifest->pack_id});
        snapshot.installed_manifests.push_back(*record.manifest);
    }
    return cyxwiz::BuildBackendPackCatalogRecords(snapshot, ActiveBase(), active);
}

cyxwiz::AddOnCardView Card(const std::vector<cyxwiz::AddOnCardView>& cards, const std::string& plugin_id) {
    const auto card = std::find_if(cards.begin(), cards.end(),
                                   [&](const auto& candidate) { return candidate.key == plugin_id; });
    Check(card != cards.end(), "Every add-on has a card: " + plugin_id);
    return *card;
}

// The plan the Installer makes of the user's ticks.
cyxwiz::BackendPackInstallerPlan PlanFor(const std::vector<cyxwiz::BackendPackManagerRecord>& records,
                                         const std::set<std::string>& ticked) {
    const auto selection = cyxwiz::ResolveBackendPackInstallerSelection(
        cyxwiz::BackendPackInstallChoice::Custom, records, {ticked.begin(), ticked.end()});
    return cyxwiz::BuildBackendPackInstallerPlan(selection, records,
                                                 cyxwiz::CyxWizInstallerMode::Maintenance);
}

using Lines = std::vector<std::string>;

// The ticks that stay when the Installer has read the catalog again.
std::set<std::string> Standing(const std::vector<cyxwiz::BackendPackManagerRecord>& records,
                               const std::set<std::string>& ticked) {
    return cyxwiz::StandingTicks(records, ticked, cyxwiz::CyxWizInstallerMode::Maintenance);
}

// Ticking an add-on selects the one it needs, and holds its box until the
// needing add-on is unticked.
void TestTickSelectsWhatItNeeds() {
    const auto records = AddOnRecords({AddOn(kEditor, {kWorlds}), AddOn(kWorlds)});

    const auto unticked = InstallerCards(records, {});
    const auto editor = Card(unticked, kEditor);
    Check(editor.facts ==
              "Version 1  |  1.0 KiB  |  Requires: CPU Engine (this release), Robot Worlds",
          "The facts name what the add-on needs after the Engine: " + editor.facts);
    Check(editor.needs_note == "Needs the Robot Worlds add-on: ticking this also selects Robot Worlds." &&
              editor.box_tooltip == editor.needs_note && editor.held_note.empty() && !editor.held &&
              editor.can_select && !editor.checked,
          "Unticked, the card says what ticking brings along: " + editor.needs_note);
    const auto worlds = Card(unticked, kWorlds);
    Check(worlds.status == cyxwiz::AddOnCardStatus::Optional && worlds.can_select && !worlds.checked &&
              worlds.needs_note.empty() && worlds.held_note.empty() && worlds.box_tooltip.empty() &&
              worlds.facts == "Version 1  |  1.0 KiB  |  Requires: CPU Engine (this release)",
          "An add-on that needs none, and that no ticked one needs, is as it was");

    const auto ticked = InstallerCards(records, {PackOf(kEditor)});
    Check(Card(ticked, kEditor).needs_note == "Installs together with Robot Worlds, which it needs." &&
              Card(ticked, kEditor).checked && Card(ticked, kEditor).can_select,
          "Ticked, the card says what installs with it: " + Card(ticked, kEditor).needs_note);
    const auto held = Card(ticked, kWorlds);
    Check(held.checked && held.held && !held.can_select &&
              held.status == cyxwiz::AddOnCardStatus::Selected && held.status_text == "Selected",
          "The needed add-on is selected and its box is held");
    Check(held.held_note ==
              "Selected because World Editor needs it. To leave it out, untick World Editor first.",
          "The held card's note: " + held.held_note);
    Check(held.box_tooltip == "World Editor needs Robot Worlds. Untick World Editor first." &&
              held.select_disabled_reason.empty(),
          "The held box's hover text: " + held.box_tooltip);

    // The user's own tick of the needed add-on stays when the needing one goes
    const auto both = Card(InstallerCards(records, {PackOf(kEditor), PackOf(kWorlds)}), kWorlds);
    Check(both.checked && both.held && !both.can_select, "Held while it is needed, ticked or not");
    const auto own = Card(InstallerCards(records, {PackOf(kWorlds)}), kWorlds);
    Check(own.checked && !own.held && own.can_select && own.held_note.empty() && own.box_tooltip.empty(),
          "Its own tick stays, free again");
    Check(!Card(InstallerCards(records, {}), kWorlds).checked,
          "Selected by need alone, it goes with the add-on that needed it");

    const auto plan = PlanFor(records, {PackOf(kEditor)});
    Check(plan.valid && plan.plugin_pack_ids == Lines{PackOf(kWorlds), PackOf(kEditor)} &&
              plan.download_size_bytes == 2048 &&
              plan.message == "2 add-ons will be downloaded and installed; no device check is needed",
          "The plan installs the needed add-on first: " + plan.message);
    const Lines summary{"Robot Worlds (needed by World Editor)", "World Editor"};
    Check(Summary(plan, {PackOf(kEditor)}, records) == summary,
          "The summary says who needs it, in install order");
    Check(Summary({}, {PackOf(kEditor)}, records) == summary,
          "So does the summary of a refused plan");
    const auto both_plan = PlanFor(records, {PackOf(kEditor), PackOf(kWorlds)});
    Check(both_plan.plugin_pack_ids == plan.plugin_pack_ids &&
              Summary(both_plan, {}, records) == Lines{"Robot Worlds", "World Editor"},
          "An add-on the user ticked too is listed by its name alone");

    Check(Resolve(records, kEditor) == PackOf(kEditor) && Resolve(records, kWorlds) == PackOf(kWorlds),
          "--select ticks the add-on asked for; the needed one follows from it");

    // The Engine has no boxes: its card says what the Installer will do
    const auto engine = Card(EngineCards(records), kEditor);
    Check(engine.needs_note ==
                  "Needs the Robot Worlds add-on: the CyxWiz Installer selects Robot Worlds with it." &&
              engine.can_install,
          "The Engine's wording: " + engine.needs_note);
}

// Names join naturally: one, two, three.
void TestSeveralAddOnsNeedOne() {
    const auto records = AddOnRecords({AddOn(kEditor, {kWorlds}), AddOn(kTools, {kWorlds}),
                                       AddOn(kTracks, {kWorlds}), AddOn(kWorlds)});
    const auto two = Card(InstallerCards(records, {PackOf(kEditor), PackOf(kTools)}), kWorlds);
    Check(two.held_note == "Selected because Asset Tools and World Editor need it. To leave it out, "
                           "untick Asset Tools and World Editor first." &&
              two.box_tooltip ==
                  "Asset Tools and World Editor need Robot Worlds. Untick Asset Tools and World Editor first.",
          "Two add-ons need it: " + two.held_note + " / " + two.box_tooltip);
    const std::set<std::string> ticked{PackOf(kEditor), PackOf(kTools), PackOf(kTracks)};
    const auto three = Card(InstallerCards(records, ticked), kWorlds);
    Check(three.held_note == "Selected because Asset Tools, Track Lab and World Editor need it. To leave "
                             "it out, untick Asset Tools, Track Lab and World Editor first." &&
              three.box_tooltip == "Asset Tools, Track Lab and World Editor need Robot Worlds. Untick "
                                   "Asset Tools, Track Lab and World Editor first.",
          "Three add-ons need it: " + three.held_note + " / " + three.box_tooltip);
    const auto plan = PlanFor(records, ticked);
    Check(plan.plugin_pack_ids ==
                  Lines{PackOf(kWorlds), PackOf(kTools), PackOf(kTracks), PackOf(kEditor)} &&
              Summary(plan, {}, records) ==
                  Lines{"Robot Worlds (needed by Asset Tools, Track Lab and World Editor)",
                        "Asset Tools", "Track Lab", "World Editor"},
          "One pack for all three, installed once and first");

    // One that needs two
    const auto needs_two = AddOnRecords({AddOn(kTools, {kWorlds, kEditor}), AddOn(kEditor), AddOn(kWorlds)});
    Check(Card(InstallerCards(needs_two, {}), kTools).needs_note ==
              "Needs the Robot Worlds and World Editor add-ons: ticking this also selects Robot Worlds "
              "and World Editor.",
          "Two needs: " + Card(InstallerCards(needs_two, {}), kTools).needs_note);
}

// Asset Tools needs World Editor, which needs Robot Worlds.
void TestNeedsThroughTheChain() {
    const auto records =
        AddOnRecords({AddOn(kTools, {kEditor}), AddOn(kEditor, {kWorlds}), AddOn(kWorlds)});
    const auto cards = InstallerCards(records, {PackOf(kTools)});
    Check(Card(cards, kTools).needs_note ==
              "Installs together with Robot Worlds and World Editor, which it needs.",
          "The whole chain comes along: " + Card(cards, kTools).needs_note);
    Check(Card(cards, kTools).facts ==
              "Version 1  |  1.0 KiB  |  Requires: CPU Engine (this release), World Editor",
          "The facts keep to what the add-on itself declares");
    // Every held box names the tick that can be taken back, not a held one
    Check(Card(cards, kEditor).box_tooltip == "Asset Tools needs World Editor. Untick Asset Tools first." &&
              Card(cards, kWorlds).box_tooltip ==
                  "Asset Tools needs Robot Worlds. Untick Asset Tools first.",
          "A held box names what the user can untick: " + Card(cards, kWorlds).box_tooltip);
    Check(Card(cards, kEditor).held_note.find("Asset Tools needs it") != std::string::npos &&
              Card(cards, kEditor).needs_note == "Installs together with Robot Worlds, which it needs.",
          "One in the middle is held and brings its own need");
    Check(PlanFor(records, {PackOf(kTools)}).plugin_pack_ids ==
              Lines{PackOf(kWorlds), PackOf(kEditor), PackOf(kTools)},
          "Needed first, against the pack ids' own order");
    const auto two = Card(InstallerCards(records, {PackOf(kTools), PackOf(kEditor)}), kWorlds);
    Check(two.box_tooltip ==
              "Asset Tools and World Editor need Robot Worlds. Untick Asset Tools and World Editor first.",
          "Both ticks keep it: " + two.box_tooltip);
}

// A need that cannot be met: the box is unavailable and says why.
void TestNeedThatCannotBeMet() {
    const auto reason = [](const AddOns& offered, const std::string& why) {
        const auto records = AddOnRecords(offered);
        const auto card = Card(InstallerCards(records, {}), kEditor);
        const std::string expected = "Needs the " + why;
        Check(card.status == cyxwiz::AddOnCardStatus::Unavailable && card.status_text == "Unavailable" &&
                  !card.can_select && !card.can_install && !card.checked && card.explanation == expected &&
                  card.box_tooltip == expected && card.needs_note.empty(),
              "Unavailable, with the reason: " + card.explanation);
        Check(Resolve(records, kEditor).empty(), "--select cannot tick it either: " + why);
        const auto plan = PlanFor(records, {PackOf(kEditor)});
        Check(!plan.valid && plan.message == "World Editor needs the " + why && plan.plugin_pack_ids.empty(),
              "The plan refuses it with the same reason: " + plan.message);
        Check(!Card(EngineCards(records), kEditor).can_install &&
                  Card(EngineCards(records), kEditor).explanation == expected,
              "The Engine offers no Install button for it");
        // Ticked before the catalog changed: the tick goes, its box cannot change
        Check(Standing(records, {PackOf(kEditor)}).empty(), "A tick that became impossible does not stay");
    };
    reason({AddOn(kEditor, {kWorlds})},
           std::string(kWorlds) + " add-on, which the current signed release does not offer.");
    reason({AddOn(kEditor, {kMuJoCoPlugin})},
           "Simulation (MuJoCo) add-on, which the current signed release does not offer.");
    auto diagnostic = AddOn(kWorlds);
    diagnostic.catalog_entry.support_status = cyxwiz::runtime::BackendPackSupportStatus::Diagnostic;
    diagnostic.manifest->compatibility.support_status =
        cyxwiz::runtime::BackendPackSupportStatus::Diagnostic;
    reason({AddOn(kEditor, {kWorlds}), diagnostic},
           "Robot Worlds add-on, which is published for testing only.");
    auto blocked = AddOn(kWorlds);
    blocked.catalog_entry.support_status = cyxwiz::runtime::BackendPackSupportStatus::Blocked;
    reason({AddOn(kEditor, {kWorlds}), blocked},
           "Robot Worlds add-on, which the current signed release does not offer.");
    reason({AddOn(kEditor, {kWorlds}), AddOn(kWorlds, {}, "1", "cyxwiz-base-0.1.0-1-win64-x86_64")},
           "Robot Worlds add-on, which is built for a different CyxWiz Engine release.");
    // Through the chain: the one that is missing is named
    reason({AddOn(kEditor, {kTools}), AddOn(kTools, {kWorlds})},
           std::string(kWorlds) + " add-on, which the current signed release does not offer.");
}

// A circle of needs, or a need on itself, is refused with a reason; it never
// hangs. (The signed field cannot name its own plugin; the model does not
// rely on that.)
void TestNeedsInACircle() {
    const auto expect = [](const std::vector<cyxwiz::BackendPackManagerRecord>& records,
                           const std::string& plugin_id, const std::string& why) {
        const auto card = Card(InstallerCards(records, {}), plugin_id);
        Check(card.status == cyxwiz::AddOnCardStatus::Unavailable && !card.can_select &&
                  card.explanation == why && card.box_tooltip == why,
              "A circle is unavailable: " + card.explanation);
        const auto plan = PlanFor(records, {PackOf(plugin_id)});
        Check(!plan.valid && plan.plugin_pack_ids.empty() && !plan.message.empty(),
              "and refused by the plan: " + plan.message);
        Check(Resolve(records, plugin_id).empty(), "and not ticked by --select");
    };
    expect(AddOnRecords({AddOn(kWorlds, {kWorlds})}), kWorlds,
           "Needs itself, so it cannot be installed.");
    const auto two = AddOnRecords({AddOn(kWorlds, {kEditor}), AddOn(kEditor, {kWorlds}), AddOn(kTools, {kWorlds})});
    expect(two, kWorlds, "Needs itself through the World Editor add-on, so it cannot be installed.");
    expect(two, kEditor, "Needs itself through the Robot Worlds add-on, so it cannot be installed.");
    expect(two, kTools,
           "Needs the Robot Worlds add-on, which needs itself through the World Editor add-on, so neither "
           "can be installed.");
    const auto three =
        AddOnRecords({AddOn(kWorlds, {kEditor}), AddOn(kEditor, {kTools}), AddOn(kTools, {kWorlds})});
    expect(three, kWorlds,
           "Needs itself through the World Editor and Asset Tools add-ons, so it cannot be installed.");
    // All ticked at once, and installed by hand: still no hang
    Check(!PlanFor(three, {PackOf(kWorlds), PackOf(kEditor), PackOf(kTools)}).valid, "All three ticked");
    const AddOns circle{AddOn(kWorlds, {kEditor}), AddOn(kEditor, {kWorlds})};
    const auto installed = AddOnRecords(circle, circle);
    Check(cyxwiz::PacksUninstalledWith(installed, PackOf(kWorlds)) ==
              Lines{PackOf(kEditor), PackOf(kWorlds)},
          "Uninstalling one of a circle takes the other, and the one asked for last");
}

// A needed add-on that is there already, or has to be put right first.
void TestNeededAddOnAlreadyInstalled() {
    const AddOns offered{AddOn(kEditor, {kWorlds}), AddOn(kWorlds)};
    const auto records = AddOnRecords(offered, {AddOn(kWorlds)});
    const auto cards = InstallerCards(records, {PackOf(kEditor)});
    Check(Card(cards, kEditor).needs_note.empty() && Card(cards, kEditor).status_text == "Selected" &&
              Card(cards, kEditor).facts.ends_with("Requires: CPU Engine (this release), Robot Worlds"),
          "Nothing comes along when it is installed; the facts still name it");
    Check(Card(cards, kWorlds).status == cyxwiz::AddOnCardStatus::Installed && !Card(cards, kWorlds).held &&
              Card(cards, kWorlds).held_note.empty() && Card(cards, kWorlds).uninstall_note.empty(),
          "An installed add-on is not held by a tick");
    Check(PlanFor(records, {PackOf(kEditor)}).plugin_pack_ids == Lines{PackOf(kEditor)},
          "An installed need is not downloaded again");

    // What an installed add-on needs counts as well: it may be gone
    const auto broken = AddOnRecords({AddOn(kTools, {kEditor}), AddOn(kEditor, {kWorlds}), AddOn(kWorlds)},
                                     {AddOn(kEditor, {kWorlds})});
    Check(PlanFor(broken, {PackOf(kTools)}).plugin_pack_ids == Lines{PackOf(kWorlds), PackOf(kTools)},
          "A need of an installed need is installed too");

    // An update of the needed add-on comes along: a pack names no versions,
    // and the catalog's packs belong together
    const auto update = AddOnRecords({AddOn(kEditor, {kWorlds}), AddOn(kWorlds, {}, "2")}, {AddOn(kWorlds)});
    const auto update_plan = PlanFor(update, {PackOf(kEditor)});
    Check(cyxwiz::PlannedAddOnLines(update_plan, update) ==
              Lines{"Robot Worlds, updated (needed by World Editor)", "World Editor"},
          "The needed add-on's update installs with it");
    const auto updated = Card(InstallerCards(update, {PackOf(kEditor)}), kWorlds);
    Check(updated.held && updated.checked && !updated.can_select && updated.status_text == "Update selected",
          "Its update is held like an add-on that is not installed");

    // Damaged: repaired first
    auto damaged = records;
    for (auto& record : damaged) {
        if (record.plugin_id != kWorlds) continue;
        record.files_checked = true;
        record.files_listed = 3;
        record.file_issues = {{"bin/worlds.dll", cyxwiz::plugin::PackFileProblem::ContentDiffers}};
    }
    const auto repair_plan = PlanFor(damaged, {PackOf(kEditor)});
    Check(repair_plan.plugin_pack_ids == Lines{PackOf(kWorlds), PackOf(kEditor)} &&
              repair_plan.repair_plugin_pack_ids == Lines{PackOf(kWorlds)} &&
              cyxwiz::PlannedAddOnLines(repair_plan, damaged).front() ==
                  "Robot Worlds, repaired (needed by World Editor)",
          "A damaged need is repaired before the add-on that needs it");
    // Damaged and no longer offered: the needing add-on cannot be ticked
    auto lost = AddOnRecords({AddOn(kEditor, {kWorlds})}, {AddOn(kWorlds)});
    Check(Card(InstallerCards(lost, {}), kEditor).can_select, "Installed and healthy, it is enough");
    for (auto& record : lost) {
        if (record.plugin_id != kWorlds) continue;
        record.files_checked = true;
        record.files_error = "Its signed record could not be read";
    }
    Check(Card(InstallerCards(lost, {}), kEditor).explanation ==
              "Needs the Robot Worlds add-on, which is damaged and cannot be repaired now.",
          "A damaged need without its pack: " + Card(InstallerCards(lost, {}), kEditor).explanation);

    // Installed for another base: reinstalled for this one
    cyxwiz::runtime::VerifiedBackendPackCatalogSnapshot snapshot;
    snapshot.records = {BaseRecord(), AddOn(kEditor, {kWorlds}), AddOn(kWorlds)};
    cyxwiz::runtime::ActivePluginsState other_base;
    other_base.base_pack_id = "cyxwiz-base-0.1.0-1-win64-x86_64";
    other_base.plugins.push_back({kWorlds, PackOf(kWorlds, "0")});
    const auto stale = cyxwiz::BuildBackendPackCatalogRecords(snapshot, ActiveBase(), other_base);
    const auto stale_plan = PlanFor(stale, {PackOf(kEditor)});
    Check(cyxwiz::PlannedAddOnLines(stale_plan, stale) ==
              Lines{"Robot Worlds, reinstalled for this CPU Engine (needed by World Editor)", "World Editor"},
          "A need installed for another CPU Engine is reinstalled");
    const auto stale_card = Card(InstallerCards(stale, {PackOf(kEditor)}), kWorlds);
    Check(stale_card.held && stale_card.checked && stale_card.status_text == "Reinstall selected" &&
              stale_card.can_uninstall,
          "and its card is held");
}

// A needed add-on that is damaged while the catalog's pack of it cannot
// replace it: the needing add-on says so, and the plan never refuses a tick
// with words about a pack the user did not choose. Its own card says that it
// is damaged and why it cannot be repaired now.
void TestDamagedNeedTheCatalogCannotRepair() {
    const auto damage = [](std::vector<cyxwiz::BackendPackManagerRecord> records) {
        for (auto& record : records) {
            if (record.plugin_id != kWorlds) continue;
            record.files_checked = true;
            record.files_listed = 3;
            record.file_issues = {{"bin/worlds.dll", cyxwiz::plugin::PackFileProblem::ContentDiffers}};
        }
        return records;
    };
    auto same_version = AddOn(kWorlds, {}, "2");
    same_version.catalog_entry.pack_id = same_version.manifest->pack_id = "robot-worlds-rebuilt";
    auto same_pack = AddOn(kWorlds, {}, "2");
    same_pack.manifest->archive.size = 4096;
    const std::string older = "The catalog offers an older version, so the installed version stays.";
    const std::string not_comparable =
        "The catalog's version cannot be compared safely with the installed one, so the installed version stays.";
    const std::string other_engine =
        "The catalog's version is built for a different CyxWiz Engine release, so the installed version stays "
        "until the CPU Engine is updated.";
    const std::string installed_from = "Repair needs the signed pack it was installed from";
    const struct {
        const char* why;
        cyxwiz::runtime::VerifiedBackendPackCatalogRecord offered;
        std::string update_words;  // the card of the undamaged add-on
        std::string no_repair;     // the card of the damaged one
    } cases[] = {{"an older version", AddOn(kWorlds), older, installed_from + ". " + older},
                 {"the same version in another pack", same_version, not_comparable,
                  installed_from + ". " + not_comparable},
                 {"the same pack with other content", same_pack, not_comparable,
                  installed_from + "; the catalog has another one now."},
                 {"a version that cannot be compared", AddOn(kWorlds, {}, "2-beta"), not_comparable,
                  installed_from + ". " + not_comparable},
                 {"a version for another Engine", AddOn(kWorlds, {}, "3", "cyxwiz-base-0.1.0-1-win64-x86_64"),
                  other_engine, installed_from + ". " + other_engine}};
    const std::string damage_words = std::filesystem::path("bin/worlds.dll").make_preferred().string() +
                                     " does not match its signed package, so the Engine does not load ";
    for (const auto& [why, offered, update_words, no_repair] : cases) {
        const auto healthy = AddOnRecords({AddOn(kEditor, {kWorlds}), offered}, {AddOn(kWorlds, {}, "2")});
        Check(PlanFor(healthy, {PackOf(kEditor)}).plugin_pack_ids == Lines{PackOf(kEditor)},
              std::string("Undamaged, the installed one is enough: ") + why);
        const auto intact = Card(InstallerCards(healthy, {}), kWorlds);
        Check(intact.status == cyxwiz::AddOnCardStatus::UpdateBlocked && intact.explanation == update_words &&
                  intact.can_uninstall,
              std::string("and its own card says the update is blocked, for ") + why + ": " + intact.explanation);
        const auto damaged = damage(healthy);
        const auto card = Card(InstallerCards(damaged, {}), kEditor);
        Check(card.status == cyxwiz::AddOnCardStatus::Unavailable && !card.can_select &&
                  card.explanation ==
                      "Needs the Robot Worlds add-on, which is damaged and cannot be repaired now.",
              std::string("The needing add-on says why, for ") + why + ": " + card.explanation);
        const auto plan = PlanFor(damaged, {PackOf(kEditor)});
        Check(!plan.valid && plan.plugin_pack_ids.empty() &&
                  plan.message ==
                      "World Editor needs the Robot Worlds add-on, which is damaged and cannot be repaired now.",
              std::string("and so does the plan, for ") + why + ": " + plan.message);
        const auto own = Card(InstallerCards(damaged, {}), kWorlds);
        Check(own.status == cyxwiz::AddOnCardStatus::Damaged && own.status_text == "Damaged" &&
                  own.tone == cyxwiz::InstallerPackPresentationTone::Danger &&
                  own.explanation == damage_words + "this add-on.",
              std::string("Its own card says it is damaged, for ") + why + ": " + own.status_text + ", " +
                  own.explanation);
        Check(own.select_disabled_reason == no_repair && own.box_tooltip == no_repair && own.action_hint.empty(),
              std::string("and why it cannot be repaired now, for ") + why + ": " + own.select_disabled_reason);
        Check(!own.can_select && !own.checked && !own.can_repair && own.can_uninstall &&
                  own.installed_pack_id == PackOf(kWorlds, "2"),
              std::string("It offers no repair the plan would refuse, only the uninstall, for ") + why);
        const auto engine = Card(EngineCards(damaged), kWorlds);
        Check(engine.status == cyxwiz::AddOnCardStatus::Damaged && engine.explanation == damage_words + "it." &&
                  engine.action_hint == no_repair && !engine.can_repair && !engine.can_install &&
                  engine.can_uninstall,
              std::string("The Engine's card says the same, for ") + why + ": " + engine.explanation + " " +
                  engine.action_hint);
    }
    // A newer version repairs it
    const auto newer = damage(AddOnRecords({AddOn(kEditor, {kWorlds}), AddOn(kWorlds, {}, "3")},
                                           {AddOn(kWorlds, {}, "2")}));
    Check(PlanFor(newer, {PackOf(kEditor)}).plugin_pack_ids == Lines{PackOf(kWorlds, "3"), PackOf(kEditor)},
          "An update puts a damaged need right");
}

// The catalog is read again while add-ons are ticked. A tick no box can take
// back goes, so it neither blocks the plan nor holds the add-on it needs.
void TestTicksAfterTheCatalogChanged() {
    const std::set<std::string> ticked{PackOf(kEditor)};
    const auto offered = AddOnRecords({AddOn(kEditor, {kWorlds}), AddOn(kWorlds)});
    Check(Standing(offered, ticked) == ticked, "Nothing changed: the tick stays");
    const std::set<std::string> both{PackOf(kEditor), PackOf(kWorlds)};
    Check(Standing(offered, both) == both, "So does a tick of an add-on that another one holds");

    const auto with_status = [](cyxwiz::runtime::BackendPackSupportStatus status) {
        auto record = AddOn(kEditor, {kWorlds});
        record.catalog_entry.support_status = record.manifest->compatibility.support_status = status;
        return record;
    };
    auto unverified = AddOn(kEditor, {kWorlds});
    unverified.manifest.reset();
    unverified.manifest_error = "No trusted signature";
    const struct {
        const char* why;
        AddOns offered;
        // Kept, the tick would leave a box that nobody can change: the needed
        // add-on's, held, or its own. A pack with no card leaves none.
        bool stuck;
    } gone[] = {
        {"built for another Engine",
         {AddOn(kEditor, {kWorlds}, "1", "cyxwiz-base-0.1.0-1-win64-x86_64"), AddOn(kWorlds)},
         true},
        {"blocked", {with_status(cyxwiz::runtime::BackendPackSupportStatus::Blocked), AddOn(kWorlds)}, true},
        {"for testing only",
         {with_status(cyxwiz::runtime::BackendPackSupportStatus::Diagnostic), AddOn(kWorlds)},
         true},
        {"its signed details cannot be verified", {unverified, AddOn(kWorlds)}, false},
        {"no longer listed", {AddOn(kWorlds)}, false},
        {"replaced by another version", {AddOn(kEditor, {kWorlds}, "2"), AddOn(kWorlds)}, false},
        {"its need is no longer offered", {AddOn(kEditor, {kWorlds})}, true},
    };
    const auto any_stuck = [](const std::vector<cyxwiz::AddOnCardView>& cards) {
        return std::any_of(cards.begin(), cards.end(), [](const auto& card) {
            return card.held || (card.checked && !card.can_select);
        });
    };
    for (const auto& [why, catalog, stuck] : gone) {
        const auto records = AddOnRecords(catalog);
        Check(any_stuck(InstallerCards(records, both)) == stuck,
              std::string("What the tick does to the boxes when it is kept: ") + why);
        Check(!PlanFor(records, both).valid, std::string("Kept, it has the plan refused: ") + why);
        Check(Standing(records, ticked).empty(), std::string("The tick goes: ") + why);
        // The user's own tick of the needed add-on stays while it is offered
        const bool worlds_offered = catalog.back().manifest->plugin_id == kWorlds;
        const auto standing = Standing(records, both);
        Check(standing == (worlds_offered ? std::set<std::string>{PackOf(kWorlds)} : std::set<std::string>{}),
              std::string("It goes alone: ") + why);
        Check(!any_stuck(InstallerCards(records, standing)),
              std::string("No box is left ticked or held for good: ") + why);
        if (worlds_offered) {
            const auto plan = PlanFor(records, standing);
            Check(plan.valid && plan.plugin_pack_ids == Lines{PackOf(kWorlds)},
                  std::string("The other add-on can be installed: ") + why + ": " + plan.message);
        }
    }

    // An update the installed version no longer takes
    const auto refused = AddOnRecords({AddOn(kEditor)}, {AddOn(kEditor, {}, "2")});
    Check(Standing(refused, ticked).empty(), "An older version is not installed over a newer one");
    // Installed by now: the plan passes over the tick. Once the catalog has
    // dropped or replaced the pack, the plan would refuse it.
    const auto installed = AddOnRecords({AddOn(kEditor, {kWorlds}), AddOn(kWorlds)},
                                        {AddOn(kEditor, {kWorlds}), AddOn(kWorlds)});
    Check(Standing(installed, ticked) == ticked && PlanFor(installed, ticked).valid &&
              PlanFor(installed, ticked).plugin_pack_ids.empty(),
          "A tick of an add-on that is installed by now does no harm");
    Check(Standing(AddOnRecords({AddOn(kWorlds)}, {AddOn(kEditor)}), ticked).empty() &&
              Standing(AddOnRecords({AddOn(kEditor, {}, "2")}, {AddOn(kEditor)}), ticked).empty(),
          "It goes when the catalog drops the installed pack or has an update");
    auto damaged = installed;
    for (auto& record : damaged) {
        if (record.plugin_id == kEditor) record.files_checked = true, record.files_error = "No trusted signature";
    }
    Check(Standing(damaged, ticked) == ticked, "A ticked repair stays");

    // A CPU Engine update arrived: no add-on for the old base can be ticked
    for (const bool there : {true, false}) {
        auto updating = there ? installed : offered;
        updating.front().pack_id = kNewBase;
        updating.front().update_available = true;
        Check(!PlanFor(updating, ticked).valid && Standing(updating, ticked).empty(),
              "A tick for the old CPU Engine goes");
        const auto plan = PlanFor(updating, {});
        Check(plan.valid && plan.update_base, "The update alone can be installed: " + plan.message);
    }

    // Compute packs obey the same rule
    auto compute = offered;
    cyxwiz::BackendPackManagerRecord opencl;
    opencl.backend = "opencl";
    opencl.pack_id = "opencl-v1";
    opencl.catalog_support = cyxwiz::BackendPackCatalogSupport::Supported;
    opencl.delivery_metadata_available = true;
    opencl.compatibility = compute.back().compatibility;
    compute.push_back(opencl);
    Check(Standing(compute, {"opencl-v1"}).size() == 1, "A compute pack on offer stays ticked");
    compute.back().delivery_metadata_available = false;
    Check(Standing(compute, {"opencl-v1", "opencl-v0"}).empty(),
          "One that cannot be verified, or is not listed, does not");
}

// Installed add-ons whose update needs something: an update that cannot be
// installed keeps its state and says why.
void TestUpdateWithAnUnmetNeed() {
    const auto records = AddOnRecords({AddOn(kEditor, {kWorlds}, "2")}, {AddOn(kEditor)});
    const auto card = Card(InstallerCards(records, {}), kEditor);
    const std::string why =
        std::string("Needs the ") + kWorlds + " add-on, which the current signed release does not offer.";
    Check(card.status == cyxwiz::AddOnCardStatus::UpdateAvailable && !card.can_select &&
              card.action_hint == why && card.box_tooltip == why && !card.can_install,
          "An update that needs a missing add-on is not offered: " + card.action_hint);
    Check(Card(EngineCards(records), kEditor).action_hint == why,
          "The Engine's card says so too");
}

// A CPU Engine update reinstalls the installed add-ons, with what their new
// packs need.
void TestBaseUpdateWithNeeds() {
    const auto records = [](const AddOns& offered, const AddOns& installed) {
        auto result = AddOnRecords(offered, installed);
        auto& base = result.front();
        Check(base.backend == "cpu", "The base is listed first");
        base.pack_id = kNewBase;
        base.update_available = true;
        return result;
    };
    const auto next = [](const char* plugin_id, std::vector<std::string> needs = {}) {
        return AddOn(plugin_id, std::move(needs), "3", kNewBase);
    };

    // Installed before it needed anything; its new pack needs Robot Worlds
    const auto joined = records({next(kEditor, {kWorlds}), next(kWorlds), next(kTools)}, {AddOn(kEditor)});
    cyxwiz::BackendPackInstallerSelection empty_choice;
    empty_choice.valid = true;
    const auto plan = cyxwiz::BuildBackendPackInstallerPlan(empty_choice, joined,
                                                            cyxwiz::CyxWizInstallerMode::Maintenance);
    Check(plan.valid && plan.update_base &&
              plan.plugin_pack_ids == Lines{PackOf(kWorlds, "3"), PackOf(kEditor, "3")} &&
              plan.warning.empty(),
          "The update installs what the add-on needs from now on: " + plan.message);
    Check(cyxwiz::PlannedAddOnLines(plan, joined) ==
              Lines{"Robot Worlds (needed by World Editor)",
                    "World Editor, reinstalled for the new CPU Engine"},
          "The summary says why it is there");
    const auto worlds = Card(InstallerCards(joined, {}), kWorlds);
    Check(worlds.status == cyxwiz::AddOnCardStatus::WithEngineUpdate && worlds.checked && !worlds.can_select &&
              worlds.explanation == "Installed with the CPU Engine update because World Editor needs it.",
          "Its card goes with the update: " + worlds.explanation);
    Check(Card(EngineCards(joined), kWorlds).explanation ==
              "A CPU Engine update is available. The CyxWiz Installer installs this add-on with it, because "
              "World Editor needs it.",
          "The Engine's wording: " + Card(EngineCards(joined), kWorlds).explanation);
    Check(Card(InstallerCards(joined, {}), kTools).status == cyxwiz::AddOnCardStatus::AfterEngineUpdate,
          "One that nothing needs still waits for the update");
    // What the ticks install is the plan's list, whether or not it is refused:
    // the update's add-ons are in it, in every mode that applies the update
    const auto packs = [&](cyxwiz::CyxWizInstallerMode mode) {
        Lines ids;
        for (const auto& pack : cyxwiz::ResolveEffectiveSelection(joined, {}, mode).packs)
            ids.push_back(pack.pack_id);
        return ids;
    };
    Check(packs(cyxwiz::CyxWizInstallerMode::Maintenance) == plan.plugin_pack_ids &&
              packs(cyxwiz::CyxWizInstallerMode::FreshInstall).empty() &&
              packs(cyxwiz::CyxWizInstallerMode::RecoveryRequired).empty(),
          "The selection has the add-ons the CPU Engine update installs");
    Check(Summary({}, {}, joined) == Lines{"Robot Worlds (needed by World Editor)", "World Editor"},
          "A refused plan's summary lists them too");

    // Robot Worlds has no pack for the new base: World Editor cannot be kept
    const auto alone = records({next(kEditor, {kWorlds})}, {AddOn(kEditor, {kWorlds}), AddOn(kWorlds)});
    const auto lost = cyxwiz::BuildBackendPackInstallerPlan(empty_choice, alone,
                                                            cyxwiz::CyxWizInstallerMode::Maintenance);
    Check(lost.valid && lost.plugin_pack_ids.empty() &&
              lost.warning ==
                  "2 installed add-ons have no version for the new CPU Engine yet, or need an add-on that has "
                  "none. The Engine stops loading them until one is published; you can uninstall them under "
                  "Add-ons.",
          "An add-on without its need is not promised: " + lost.warning);
    const auto editor = Card(InstallerCards(alone, {}), kEditor);
    Check(editor.status == cyxwiz::AddOnCardStatus::Installed &&
              editor.action_hint ==
                  "Needs the Robot Worlds add-on, which has no version for the new CPU Engine yet. The CPU "
                  "Engine update stops loading this add-on until a version of Robot Worlds for the new Engine "
                  "is published. You can uninstall it.",
          "Its card says what is missing: " + editor.action_hint);
    Check(Card(EngineCards(alone), kEditor).action_hint ==
              "Needs the Robot Worlds add-on, which has no version for the new CPU Engine yet. A CPU Engine "
              "update is available. Once it is installed, the Engine stops loading this add-on until a version "
              "of Robot Worlds for the new Engine is published. You can uninstall it.",
          "So does the Engine's: " + Card(EngineCards(alone), kEditor).action_hint);
    Check(Card(InstallerCards(alone, {}), kWorlds).action_hint ==
              "The CPU Engine update stops loading this add-on until a version for the new Engine is "
              "published. You can uninstall it.",
          "The one that is missing waits for its own version");
    const auto only_need = records({next(kEditor, {kWorlds})}, {AddOn(kEditor)});
    Check(cyxwiz::BuildBackendPackInstallerPlan(empty_choice, only_need,
                                                cyxwiz::CyxWizInstallerMode::Maintenance)
                  .warning ==
              "1 installed add-on needs an add-on that has no version for the new CPU Engine yet. The Engine "
              "stops loading it until one is published; you can uninstall it under Add-ons.",
          "One add-on, lost by its need alone");

    // The new packs need each other: nothing is missing, and none installs
    const auto warning = [&](const std::vector<cyxwiz::BackendPackManagerRecord>& updating) {
        const auto made = cyxwiz::BuildBackendPackInstallerPlan(empty_choice, updating,
                                                                cyxwiz::CyxWizInstallerMode::Maintenance);
        Check(made.valid && made.update_base && made.plugin_pack_ids.empty(),
              "The CPU Engine update goes on: " + made.message);
        return made.warning;
    };
    const auto circle = records({next(kEditor, {kWorlds}), next(kWorlds, {kEditor})}, {AddOn(kEditor)});
    Check(warning(circle) ==
              "1 installed add-on cannot be reinstalled for the new CPU Engine, because add-ons need each other "
              "in a circle. The Engine stops loading it until a version that can be installed is published; you "
              "can uninstall it under Add-ons.",
          "A circle is not a missing version: " + warning(circle));
    const auto circled = Card(InstallerCards(circle, {}), kEditor);
    Check(circled.action_hint ==
              "Needs itself through the Robot Worlds add-on, so it cannot be installed. The CPU Engine update "
              "stops loading this add-on until a version that can be installed is published. You can uninstall "
              "it.",
          "The card of an add-on in a circle: " + circled.action_hint);
    const AddOns mixed_offer{next(kEditor, {kWorlds}), next(kWorlds, {kEditor}), next(kTools, {kTracks})};
    Check(warning(records(mixed_offer, {AddOn(kEditor), AddOn(kTools)})) ==
              "2 installed add-ons need an add-on that has no version for the new CPU Engine yet, or cannot be "
              "reinstalled for it, because add-ons need each other in a circle. The Engine stops loading them "
              "until a version that can be installed is published; you can uninstall them under Add-ons.",
          "A missing need and a circle: " + warning(records(mixed_offer, {AddOn(kEditor), AddOn(kTools)})));
    const auto every_reason = warning(records(mixed_offer, {AddOn(kEditor), AddOn(kTools), AddOn(kTracks)}));
    Check(every_reason.starts_with("3 installed add-ons have no version for the new CPU Engine yet, need an "
                                   "add-on that has none, or cannot be reinstalled for it, because add-ons "
                                   "need each other in a circle. "),
          "Every reason: " + every_reason);
}

// A damaged add-on that cannot be repaired now: its card promises no repair
// and says what is in the way.
void TestDamagedAddOnThatCannotBeRepaired() {
    const auto damage = [](std::vector<cyxwiz::BackendPackManagerRecord> records) {
        for (auto& record : records) {
            if (record.plugin_id != kEditor) continue;
            record.files_checked = true;
            record.files_listed = 3;
            record.file_issues = {{"bin/editor.dll", cyxwiz::plugin::PackFileProblem::ContentDiffers}};
        }
        return records;
    };
    const std::string damaged = std::filesystem::path("bin/editor.dll").make_preferred().string() +
                                " does not match its signed package, so the Engine does not load ";

    const auto withdraw = [](cyxwiz::runtime::VerifiedBackendPackCatalogRecord record) {
        record.catalog_entry.support_status = record.manifest->compatibility.support_status =
            cyxwiz::runtime::BackendPackSupportStatus::Blocked;
        return record;
    };

    // What it needs is not offered, whether its own pack or a newer one needs it
    const std::string need =
        "Needs the Robot Worlds add-on, which the current signed release does not offer.";
    for (const char* version : {"1", "2"}) {
        const auto blocked = damage(AddOnRecords(
            {AddOn(kEditor, {kWorlds}, version), withdraw(AddOn(kWorlds))}, {AddOn(kEditor, {kWorlds})}));
        const auto installer = Card(InstallerCards(blocked, {}), kEditor);
        Check(installer.status == cyxwiz::AddOnCardStatus::Damaged && !installer.can_select &&
                  !installer.can_repair && installer.explanation == damaged + "this add-on." &&
                  installer.action_hint == need && installer.can_uninstall,
              std::string("With a need that cannot be met, version ") + version + " offered: " +
                  installer.explanation + " " + installer.action_hint);
        const auto engine = Card(EngineCards(blocked), kEditor);
        Check(!engine.can_repair && !engine.can_install && engine.explanation == damaged + "it." &&
                  engine.action_hint == need,
              "The Engine's wording: " + engine.explanation + " " + engine.action_hint);
    }

    // Its own pack is not offered, or is another one now, or only a newer
    // version is listed that cannot be installed
    auto other = AddOn(kEditor);
    other.manifest->archive.size = 4096;
    const std::pair<cyxwiz::runtime::VerifiedBackendPackCatalogRecord, std::string> cases[] = {
        {withdraw(AddOn(kEditor)), "Repair needs its signed pack in the catalog; it is not offered now."},
        {other, "Repair needs the signed pack it was installed from; the catalog has another one now."},
        {withdraw(AddOn(kEditor, {}, "2")),
         "The catalog has a newer version, but it cannot be installed now, so this add-on cannot be repaired."}};
    for (const auto& [offered, reason] : cases) {
        const auto records = damage(AddOnRecords({offered}, {AddOn(kEditor)}));
        const auto card = Card(InstallerCards(records, {}), kEditor);
        Check(card.status == cyxwiz::AddOnCardStatus::Damaged && !card.can_select && !card.can_repair &&
                  card.explanation == damaged + "this add-on." && card.select_disabled_reason == reason &&
                  card.action_hint.empty() && card.can_uninstall,
              "No repair from the catalog: " + card.explanation + " " + card.select_disabled_reason);
        const auto shown = Card(EngineCards(records), kEditor);
        Check(!shown.can_repair && shown.explanation == damaged + "it." && shown.action_hint == reason,
              "The Engine's card says it too: " + shown.explanation + " " + shown.action_hint);
    }

    // A newer version that can be installed is an update as ever
    const auto update =
        Card(InstallerCards(damage(AddOnRecords({AddOn(kEditor, {}, "2")}, {AddOn(kEditor)})), {}), kEditor);
    Check(update.status == cyxwiz::AddOnCardStatus::UpdateAvailable && update.can_select,
          "An update that puts it right is offered as one: " + update.status_text);
}

// Uninstalling an add-on that installed ones need takes them with it.
void TestUninstallTogether() {
    const AddOns both{AddOn(kEditor, {kWorlds}), AddOn(kWorlds)};
    const auto records = AddOnRecords(both, both);
    Check(cyxwiz::PacksUninstalledWith(records, PackOf(kWorlds)) == Lines{PackOf(kEditor), PackOf(kWorlds)},
          "The needing add-on goes first");
    Check(cyxwiz::PacksUninstalledWith(records, PackOf(kEditor)) == Lines{PackOf(kEditor)},
          "An add-on that none needs goes alone");
    Check(cyxwiz::PacksUninstalledWith(records, "opencl-v1") == Lines{"opencl-v1"},
          "So does a compute pack");
    const auto removal = cyxwiz::BuildPackRemovalPlan(records, PackOf(kWorlds));
    Check(removal.valid && removal.remove_pack_ids == Lines{PackOf(kEditor), PackOf(kWorlds)} &&
              removal.remove_names == std::map<std::string, std::string>{{PackOf(kEditor), "World Editor"},
                                                                         {PackOf(kWorlds), "Robot Worlds"}},
          "The plan that uninstalls them carries their names");
    const auto compute = cyxwiz::BuildPackRemovalPlan(records, "opencl-v1");
    Check(compute.valid && compute.remove_pack_ids == Lines{"opencl-v1"} && compute.remove_names.empty(),
          "A compute pack goes by its id");
    const auto wording = cyxwiz::BuildPackRemovalWording(records, PackOf(kWorlds));
    Check(wording.title == "Uninstall Robot Worlds?" &&
              wording.body == "World Editor needs Robot Worlds, so both are uninstalled:" &&
              Subjects(wording) == "Robot Worlds\nWorld Editor (needs Robot Worlds)" &&
              wording.confirm == "Uninstall both" && wording.keep == "Cancel",
          "The confirmation names both: " + wording.body + "\n" + Subjects(wording));
    Check(wording.reassurance ==
              "The Engine stops loading them at its next start; your projects are not changed. You can "
              "install both again from this installer.",
          "and what stays: " + wording.reassurance);
    Check(Card(InstallerCards(records, {}), kWorlds).uninstall_note ==
                  "World Editor needs Robot Worlds, so both are uninstalled." &&
              Card(EngineCards(records), kWorlds).uninstall_note ==
                  Card(InstallerCards(records, {}), kWorlds).uninstall_note &&
              Card(InstallerCards(records, {}), kEditor).uninstall_note.empty(),
          "Uninstall says so on hover, in both screens");
    const auto lone = cyxwiz::BuildPackRemovalWording(records, PackOf(kEditor));
    Check(lone.title == "Uninstall add-on" && Subjects(lone) == "Add-on: World Editor" &&
              lone.reassurance.empty(),
          "A lone add-on keeps its confirmation");

    // Several, one of them through another
    const AddOns three{AddOn(kTools, {kEditor}), AddOn(kEditor, {kWorlds}), AddOn(kWorlds)};
    const auto chain = AddOnRecords(three, three);
    Check(cyxwiz::PacksUninstalledWith(chain, PackOf(kWorlds)) ==
              Lines{PackOf(kTools), PackOf(kEditor), PackOf(kWorlds)},
          "Through the chain, each before what it needs");
    const auto chained = cyxwiz::BuildPackRemovalWording(chain, PackOf(kWorlds));
    Check(chained.body == "Asset Tools and World Editor need Robot Worlds, so all 3 are uninstalled:" &&
              Subjects(chained) ==
                  "Robot Worlds\nWorld Editor (needs Robot Worlds)\nAsset Tools (needs World Editor)" &&
              chained.confirm == "Uninstall all 3" &&
              chained.reassurance.ends_with("You can install all 3 again from this installer."),
          "Three: " + chained.body + "\n" + Subjects(chained));
    const AddOns four{AddOn(kTools, {kWorlds}), AddOn(kTracks, {kWorlds}), AddOn(kEditor, {kWorlds}),
                      AddOn(kWorlds)};
    Check(cyxwiz::BuildPackRemovalWording(AddOnRecords(four, four), PackOf(kWorlds)).body ==
              "Asset Tools, Track Lab and World Editor need Robot Worlds, so all 4 are uninstalled:",
          "Four");

    // What counts is the installed pack's need, not the catalog's newer one
    const auto newer = AddOnRecords({AddOn(kEditor, {kWorlds}, "2"), AddOn(kWorlds)},
                                    {AddOn(kEditor), AddOn(kWorlds)});
    Check(cyxwiz::PacksUninstalledWith(newer, PackOf(kWorlds)) == Lines{PackOf(kWorlds)},
          "An installed version that needs nothing stays");
    // and it counts when the catalog lists neither any more
    Check(cyxwiz::PacksUninstalledWith(AddOnRecords({}, both), PackOf(kWorlds)) ==
              Lines{PackOf(kEditor), PackOf(kWorlds)},
          "Add-ons the catalog dropped still go together");
}

}  // namespace

int main() {
    TestPluginManifestBecomesAnAddOnRecord();
    TestProfilesNeverIncludeAnAddOn();
    TestNotInstalledCard();
    TestTickedCardAndPlan();
    TestInstalledCard();
    TestUpdateAvailableCard();
    TestBuiltForAnotherEngineCard();
    TestNotPublishedAndUnavailableCards();
    TestUnknownAddOnGetsAGenericCard();
    TestAddOnWordsComeFromThePack();
    TestAddOnInstalledForAnotherBase();
    TestResolvePackToSelect();
    TestBaseUpdateReinstallsAddOn();
    TestBaseUpdateLosesAddOn();
    TestBaseUpdateLocksAddOnNotInstalled();
    TestEngineManagerWording();
    TestNoBaseUpdateStatesWithoutBaseUpdate();
    TestPlannedAddOnLines();
    TestDamagedCard();
    TestLicenceLine();
    TestTickSelectsWhatItNeeds();
    TestSeveralAddOnsNeedOne();
    TestNeedsThroughTheChain();
    TestNeedThatCannotBeMet();
    TestNeedsInACircle();
    TestNeededAddOnAlreadyInstalled();
    TestDamagedNeedTheCatalogCannotRepair();
    TestTicksAfterTheCatalogChanged();
    TestUpdateWithAnUnmetNeed();
    TestBaseUpdateWithNeeds();
    TestDamagedAddOnThatCannotBeRepaired();
    TestUninstallTogether();
    std::cout << "test_addon_pack_presentation: all checks passed\n";
    return 0;
}
