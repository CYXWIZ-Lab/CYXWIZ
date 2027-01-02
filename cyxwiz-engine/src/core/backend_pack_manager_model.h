#pragma once

#include "../plugin/plugin_pack.h"
#include "backend_pack_compatibility.h"
#include "backend_pack_update_policy.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace cyxwiz {

enum class BackendPackInstallChoice { Recommended, CpuOnly, Custom };

enum class CyxWizInstallerMode { FreshInstall, Maintenance, RecoveryRequired };

enum class CyxWizInstallScope { CurrentUser, AllUsers };

struct CyxWizInstallLocation {
  bool valid = false;
  std::filesystem::path install_root;
  std::filesystem::path runtime_root;
  CyxWizInstallScope scope = CyxWizInstallScope::CurrentUser;
  bool requires_elevation = false;
  std::string message;
};

enum class BackendPackCatalogSupport {
  Unavailable,
  Supported,
  Diagnostic,
  Blocked,
  Revoked
};

enum class BackendPackAction {
  Install,
  Verify,
  Repair,
  Update,
  Remove,
  Details,
  Rollback
};

// A compute pack (the CPU base or an ArrayFire backend pack) or a plugin pack
// (an add-on such as Simulation (MuJoCo)): plugin packs come from schema-2
// manifests, have no backend, device or route, and are listed by plugin id
// in active-plugins.json.
enum class BackendPackRecordKind { Compute, Plugin };

struct BackendPackManagerRecord {
  BackendPackRecordKind pack_kind = BackendPackRecordKind::Compute;
  std::string backend;     // empty for a plugin pack
  std::string plugin_id;   // set for a plugin pack only
  // A plugin pack's own name and description, from its signed manifest;
  // empty for a pack made before manifests carried them. No screen reads
  // them from one record: AddOnWordsFor chooses the add-on's words once.
  std::string plugin_name;
  std::string plugin_description;
  // When that manifest was generated (signed, UTC): which pack is newest.
  std::string plugin_words_utc;
  // The plugin ids of the add-ons this plugin pack needs, from its signed
  // manifest. Ids only: the Engine checks the versions at plugin start.
  std::vector<std::string> plugin_requires;
  // The same for the installed pack, which may be another one than pack_id:
  // what uninstalling an add-on takes with it follows what is installed.
  std::vector<std::string> installed_requires;
  std::string pack_id;
  std::string installed_pack_id;
  std::string package_version;
  std::string runtime_set_id;
  std::string companion_base_id;
  std::filesystem::path catalog_path;
  std::filesystem::path manifest_path;
  std::uint64_t download_size_bytes = 0;
  std::vector<std::string> licenses;
  std::vector<std::string> provider_requirements;
  BackendPackCatalogSupport catalog_support =
      BackendPackCatalogSupport::Unavailable;
  bool installed = false;
  bool active = false;
  // An add-on that active-plugins.json lists for another CPU base: the Engine
  // no longer loads it, and it can be uninstalled.
  bool installed_for_other_base = false;
  bool integrity_verified = false;
  bool qualification_evidence_available = false;
  bool training_authorized = false;
  bool update_available = false;
  std::optional<runtime::BackendPackUpdateDecision> update_decision;
  bool delivery_metadata_available = false;
  std::string delivery_metadata_error;
  std::optional<runtime::BackendPackCompatibilityDecision> compatibility;
  // An installed add-on's files against its signed inventory
  // (CheckInstalledAddOnFiles, core/addon_pack_files.h); nothing is known
  // when files_checked is false. integrity_verified is set when they match.
  bool files_checked = false;
  std::size_t files_listed = 0;
  std::vector<plugin::PackFileIssue> file_issues;
  std::string files_error;       // its signed metadata or the check itself failed
  std::string files_checked_at;  // "14:02"
  bool files_check_pending = false;  // being checked off the UI thread
  std::string files_check_note;      // why its files could not be checked (not damaged)
};

// An installed add-on whose files differ from its signed inventory: the
// Engine does not load it, and Repair puts the signed files back.
bool IsDamagedAddOn(const BackendPackManagerRecord &record);

struct BackendPackManagerContext {
  bool packaged_runtime = false;
  bool catalog_available = false;
  bool delivery_available = false;
  bool repair_available = false;
  bool maintenance_available = false;
  bool maintenance_identity_matches = true;
  bool maintenance_pending = false;
  bool operation_running = false;
  bool training_active = false;
  bool rollback_available = false;
};

struct BackendPackActionDecision {
  bool enabled = false;
  std::string reason;
};

struct BackendPackInstallerSelection {
  bool valid = false;
  bool deactivate_optional_backends = false;
  std::vector<std::string> pack_ids;
  std::string message;
};

struct BackendPackInstallerPlan {
  bool valid = false;
  bool install_base = false;
  bool update_base = false;
  std::string base_pack_id;
  std::vector<std::string> pack_ids;
  // Plugin packs (add-ons) to install or update, in install order
  // (ResolveEffectiveSelection: the ticked ones and those they need);
  // installed after the base and the backend packs, with no route
  // qualification. A base update also queues the new base's pack of every
  // installed add-on, so none is lost.
  std::vector<std::string> plugin_pack_ids;
  // The ones of plugin_pack_ids that are installed and damaged: repaired
  // from their signed pack (the helper's --plugin-pack-id with --repair).
  std::vector<std::string> repair_plugin_pack_ids;
  // The ones of plugin_pack_ids that are there only because other add-ons
  // need them: pack id -> the plugin ids of those add-ons
  // (InstallerSelectedPack::needed_by).
  std::map<std::string, std::vector<std::string>> needed_plugin_packs;
  // In order: an add-on before the one it needs (PacksUninstalledWith).
  std::vector<std::string> remove_pack_ids;
  // What a message calls the add-ons of remove_pack_ids: pack id -> name.
  std::map<std::string, std::string> remove_names;
  std::vector<std::string> deactivate_backends;
  std::uint64_t download_size_bytes = 0;
  std::string message;
  // What the user loses by applying the plan, shown apart from the message
  // in the warning tone (a base update leaves an installed add-on with no
  // version for the new base). Empty when nothing is lost.
  std::string warning;
};

BackendPackActionDecision
EvaluateBackendPackAction(BackendPackAction action,
                          const BackendPackManagerContext &context,
                          const BackendPackManagerRecord *record = nullptr);

BackendPackInstallerSelection ResolveBackendPackInstallerSelection(
    BackendPackInstallChoice choice,
    const std::vector<BackendPackManagerRecord> &catalog_records,
    const std::vector<std::string> &custom_pack_ids = {});

bool HasSelectableCustomBackendPack(
    const std::vector<BackendPackManagerRecord> &catalog_records);

bool IsBackendPackSelectableForInstaller(
    const BackendPackManagerRecord &record);

// The update policy keeps the installed version: the catalog's pack is older,
// or cannot be compared with it safely.
bool IsUpdateRefused(const BackendPackManagerRecord &record);

// Whether the plan can install, update or repair a pack: the catalog offers it
// here and its update is not refused. The plan, the walk of an add-on's needs
// and the add-on cards all ask this, so that none of them offers a pack the
// plan then refuses.
bool CanPlanInstallPack(const BackendPackManagerRecord &record);

// Installed in the version the catalog has, and not damaged: a tick of it
// changes nothing.
bool IsInstalledAndCurrent(const BackendPackManagerRecord &record);

bool IsBackendPackRecommended(const BackendPackManagerRecord &record);

// The CPU base update an installation's plan applies: the catalog's one CPU
// base with an update, when it can be delivered and the mode updates the base
// (Maintenance; a fresh install installs it, recovery changes nothing).
// nullptr when there is none, more than one, or it cannot be delivered (the
// plan then refuses it).
const BackendPackManagerRecord *
FindBaseUpdate(const std::vector<BackendPackManagerRecord> &records,
               CyxWizInstallerMode mode);

// What an add-on is called, everywhere: on its cards, in the summaries and
// plans, in the uninstall confirmation. One choice per plugin from all its
// records, so two screens never name it differently: the signed name and
// description of its newest pack that carries a name (by the manifest's signed
// generation time; on equal times a pack this Engine release can take before
// one for another release, then the higher package version, then the pack
// id; never the order of the list), then this release's wording for an add-on
// it expects, then the plugin id.
struct AddOnWords {
  std::string title;
  std::string description;
};
AddOnWords AddOnWordsFor(const std::vector<BackendPackManagerRecord> &records,
                         const std::string &plugin_id);

// The catalog's pack of an add-on built for a CPU base, as a base update
// installs it (supported, with verified metadata). nullptr when there is none.
const BackendPackManagerRecord *
FindAddOnPackForBase(const std::vector<BackendPackManagerRecord> &records,
                     const std::string &plugin_id,
                     const std::string &base_pack_id);

// An add-on built for another CyxWiz Engine release than this installation's.
bool IsBuiltForAnotherEngine(const BackendPackManagerRecord &record);

// The pack an add-on's card shows, and its tick installs, when the catalog
// lists several packs of one add-on: the update, else the installed one, else
// the first one this installation can take, else the first deliverable one.
// Packs installed for another CPU base are not offers. nullptr when the
// catalog and the installation have none.
const BackendPackManagerRecord *
OfferedAddOnPack(const std::vector<BackendPackManagerRecord> &records,
                 const std::string &plugin_id);

// What an add-on's pack needs before the Engine can start it, through the
// chain (A needs B, B needs C).
struct AddOnNeeds {
  // The packs to install with it: the needed add-ons that are not installed,
  // are damaged, are installed for another CPU base, or have an update (a
  // pack names no versions, so a needed add-on comes in the version the same
  // signed catalog offers). One that is installed and loaded adds no pack.
  std::vector<std::string> pack_ids;
  // Every add-on it needs, installed or not.
  std::set<std::string> plugin_ids;
  // Why a need cannot be met, as the end of a sentence that starts with the
  // add-on's name: "needs the Robot Worlds add-on, which the current signed
  // release does not offer". Empty when all can. An add-on that needs itself,
  // directly or through others, cannot be installed either.
  std::string blocked;
  // The plugin id of the needed add-on that `blocked` is about; empty when
  // add-ons need each other in a circle, where none is missing.
  std::string unmet;
};

// base_update: the CPU base update that is installed with it (FindBaseUpdate),
// so that the needed packs are the new base's; nullptr otherwise.
AddOnNeeds ResolveAddOnNeeds(
    const std::vector<BackendPackManagerRecord> &records,
    const BackendPackManagerRecord &pack,
    const BackendPackManagerRecord *base_update = nullptr);

// One pack an installation's plan takes.
struct InstallerSelectedPack {
  std::string pack_id;
  // The user ticked it, or the CPU base update reinstalls it. False when only
  // the need of another add-on selects it.
  bool chosen = false;
  // The plugin ids of the chosen add-ons that need it, through the chain:
  // unticking those frees it.
  std::vector<std::string> needed_by;
};

struct EffectiveInstallerSelection {
  // The compute packs by pack id, then the add-ons in install order: an
  // add-on after every add-on it needs, and by pack id where no need decides.
  std::vector<InstallerSelectedPack> packs;
  // Why a ticked add-on cannot be installed, as a sentence; empty when all can.
  std::string blocked;
  // A CPU base update only: the installed add-ons it reinstalls, and those it
  // loses, because they have no pack for the new base, or (lost_by_need of
  // them) an add-on they need has none, or (lost_in_circle of them) the new
  // packs need each other in a circle.
  std::size_t kept_add_ons = 0;
  std::size_t lost_add_ons = 0;
  std::size_t lost_by_need = 0;
  std::size_t lost_in_circle = 0;

  const InstallerSelectedPack *Find(const std::string &pack_id) const;
};

// What the user's own ticks install: those packs, the add-ons they need, and
// with the CPU base update that mode applies (FindBaseUpdate) the installed
// add-ons' packs for the new base. The one place that decides it: the plan,
// the cards and the summary all ask here, so a tick is only ever stored as the
// user's own and an add-on stops being selected with the add-on that needed it.
EffectiveInstallerSelection ResolveEffectiveSelection(
    const std::vector<BackendPackManagerRecord> &records,
    const std::set<std::string> &ticked_pack_ids, CyxWizInstallerMode mode);

// The packs that go when one installed pack is uninstalled, in the order to
// remove them: the installed add-ons that need it, through the chain, each
// before the ones it needs, and the pack itself last. Just the pack itself
// when nothing needs it, and for a compute pack.
std::vector<std::string>
PacksUninstalledWith(const std::vector<BackendPackManagerRecord> &records,
                     const std::string &installed_pack_id);

// The plan that uninstalls one installed pack with those that go with it
// (PacksUninstalledWith).
BackendPackInstallerPlan
BuildPackRemovalPlan(const std::vector<BackendPackManagerRecord> &records,
                     const std::string &installed_pack_id);

// selection.pack_ids are the user's own ticks; the plan takes what they
// install (ResolveEffectiveSelection).
BackendPackInstallerPlan BuildBackendPackInstallerPlan(
    const BackendPackInstallerSelection &selection,
    const std::vector<BackendPackManagerRecord> &catalog_records,
    CyxWizInstallerMode mode = CyxWizInstallerMode::Maintenance);

// The same plan for a caller that has what the ticks install already:
// effective is ResolveEffectiveSelection of selection.pack_ids for the same
// records and mode.
BackendPackInstallerPlan BuildBackendPackInstallerPlan(
    const BackendPackInstallerSelection &selection,
    const EffectiveInstallerSelection &effective,
    const std::vector<BackendPackManagerRecord> &catalog_records,
    CyxWizInstallerMode mode);

CyxWizInstallLocation ResolveCyxWizInstallLocation(
    std::filesystem::path install_root,
    CyxWizInstallScope scope = CyxWizInstallScope::CurrentUser);

// GPU packs that suit this computer (compatible, a recommendation target)
// and are neither installed nor chosen: the installer names them so a
// CPU-only Recommended choice does not hide them. Backend names, catalog order.
std::vector<std::string> OptionalPacksForThisComputer(
    const std::vector<BackendPackManagerRecord> &records,
    const std::vector<std::string> &selected_pack_ids);

// The Backend Manager's catalog line: "Signed catalog <id> verified; N
// optional pack(s) for this computer." Add-ons are named (" and 1 add-on")
// only when the catalog offers some; the CPU base is not counted.
std::string BackendPackCatalogSummary(
    const std::string &catalog_id,
    const std::vector<BackendPackManagerRecord> &records);

// The installation folder as typed or pasted: surrounding spaces and one pair
// of surrounding quotes (as Explorer's "Copy as path" adds) are removed.
std::filesystem::path ParseInstallLocationText(std::string_view text);

const char *BackendPackCatalogSupportName(BackendPackCatalogSupport support);
std::string FormatBackendPackByteSize(std::uint64_t bytes);

} // namespace cyxwiz
