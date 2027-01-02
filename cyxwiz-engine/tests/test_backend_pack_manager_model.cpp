#include "../src/core/backend_pack_catalog_adapter.h"
#include "../src/core/backend_pack_manager_model.h"
#include "../src/core/installer_pack_presentation.h"
#include "../src/installer/installer_operation.h"
#include "../src/installer/installer_cancellation_channel.h"
#include "../src/installer/installer_helper_session.h"
#include "../src/installer/installer_progress_channel.h"
#include "../src/installer/installer_transaction_journal.h"
#include "backend_pack_platform.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

int RunBackendPackCatalogAcceptance(const char* root, const char* current_utc,
                                   const char* archive, const char* destination);

namespace {

void Check(bool condition, const std::string &message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << "\n";
    std::exit(1);
  }
}

cyxwiz::BackendPackManagerRecord Pack(std::string id,
                                      cyxwiz::BackendPackCatalogSupport support,
                                      bool installed = false) {
  cyxwiz::BackendPackManagerRecord pack;
  pack.backend = "opencl";
  pack.pack_id = std::move(id);
  pack.catalog_support = support;
  pack.compatibility.emplace();
  switch (support) {
  case cyxwiz::BackendPackCatalogSupport::Supported:
    pack.compatibility->catalog_support =
        cyxwiz::runtime::BackendPackSupportStatus::Supported;
    pack.compatibility->eligibility =
        cyxwiz::runtime::BackendPackEligibility::Compatible;
    pack.compatibility->install_recommendation = cyxwiz::runtime::
        BackendPackInstallRecommendation::AvailableAfterVerification;
    pack.compatibility->recommendation_target_eligible = true;
    break;
  case cyxwiz::BackendPackCatalogSupport::Diagnostic:
    pack.compatibility->catalog_support =
        cyxwiz::runtime::BackendPackSupportStatus::Diagnostic;
    pack.compatibility->eligibility =
        cyxwiz::runtime::BackendPackEligibility::Compatible;
    pack.compatibility->install_recommendation =
        cyxwiz::runtime::BackendPackInstallRecommendation::DiagnosticOnly;
    break;
  case cyxwiz::BackendPackCatalogSupport::Blocked:
  case cyxwiz::BackendPackCatalogSupport::Revoked:
  case cyxwiz::BackendPackCatalogSupport::Unavailable:
    pack.compatibility->eligibility =
        cyxwiz::runtime::BackendPackEligibility::Incompatible;
    break;
  }
  pack.installed = installed;
  if (installed)
    pack.installed_pack_id = pack.pack_id;
  return pack;
}

void TestInstallerChoices() {
  auto recommended =
      Pack("opencl-v1", cyxwiz::BackendPackCatalogSupport::Supported);
  recommended.compatibility->install_recommendation =
      cyxwiz::runtime::BackendPackInstallRecommendation::Recommended;
  recommended.delivery_metadata_available = true;
  auto diagnostic =
      Pack("oneapi-v1", cyxwiz::BackendPackCatalogSupport::Diagnostic);
  diagnostic.delivery_metadata_available = true;
  auto blocked = Pack("cuda-old", cyxwiz::BackendPackCatalogSupport::Blocked);
  auto base = Pack("base-v1", cyxwiz::BackendPackCatalogSupport::Supported);
  base.backend = "cpu";
  const std::vector records{recommended, diagnostic, blocked, base};

  const auto automatic = cyxwiz::ResolveBackendPackInstallerSelection(
      cyxwiz::BackendPackInstallChoice::Recommended, records);
  Check(automatic.valid &&
            automatic.pack_ids == std::vector<std::string>{"opencl-v1"},
        "Recommended must include only supported recommended packs");

  const auto cpu = cyxwiz::ResolveBackendPackInstallerSelection(
      cyxwiz::BackendPackInstallChoice::CpuOnly, records);
  Check(cpu.valid && cpu.deactivate_optional_backends && cpu.pack_ids.empty(),
        "CPU only must not silently select an optional pack");

  const auto custom = cyxwiz::ResolveBackendPackInstallerSelection(
      cyxwiz::BackendPackInstallChoice::Custom, records, {"oneapi-v1"});
  Check(custom.valid && custom.pack_ids.size() == 1,
        "Custom may explicitly consent to a diagnostic pack");
  const auto rejected = cyxwiz::ResolveBackendPackInstallerSelection(
      cyxwiz::BackendPackInstallChoice::Custom, records, {"cuda-old"});
  Check(!rejected.valid, "Custom must reject catalog-blocked packs");
  auto incompatible =
      Pack("opencl-foreign", cyxwiz::BackendPackCatalogSupport::Supported);
  incompatible.delivery_metadata_available = true;
  incompatible.compatibility->eligibility =
      cyxwiz::runtime::BackendPackEligibility::Incompatible;
  incompatible.compatibility->install_recommendation =
      cyxwiz::runtime::BackendPackInstallRecommendation::NotOffered;
  const auto machine_rejected = cyxwiz::ResolveBackendPackInstallerSelection(
      cyxwiz::BackendPackInstallChoice::Custom, {incompatible},
      {"opencl-foreign"});
  Check(!machine_rejected.valid,
        "Custom must reject a proven-incompatible pack");
  Check(!cyxwiz::IsBackendPackSelectableForInstaller(incompatible),
        "The component selector must disable proven-incompatible packs");
  auto missing_decision =
      Pack("opencl-no-decision", cyxwiz::BackendPackCatalogSupport::Supported);
  missing_decision.delivery_metadata_available = true;
  missing_decision.compatibility.reset();
  const auto missing_decision_rejected =
      cyxwiz::ResolveBackendPackInstallerSelection(
          cyxwiz::BackendPackInstallChoice::Custom, {missing_decision},
          {"opencl-no-decision"});
  Check(!missing_decision_rejected.valid &&
            !cyxwiz::HasSelectableCustomBackendPack({missing_decision}) &&
            !cyxwiz::IsBackendPackSelectableForInstaller(missing_decision),
        "Custom must fail closed when compatibility was not evaluated");
  const auto empty_custom = cyxwiz::ResolveBackendPackInstallerSelection(
      cyxwiz::BackendPackInstallChoice::Custom, records);
  Check(!empty_custom.valid,
        "Custom must require an explicit optional-pack choice");
  auto updating = records;
  updating.back().update_available = true;
  Check(cyxwiz::ResolveBackendPackInstallerSelection(
            cyxwiz::BackendPackInstallChoice::Custom, updating)
            .valid,
        "A CPU base update needs no optional pack with it");
  const auto explicit_base = cyxwiz::ResolveBackendPackInstallerSelection(
      cyxwiz::BackendPackInstallChoice::Custom, records, {"base-v1"});
  Check(!explicit_base.valid,
        "The required CPU base must not enter the optional-pack selection");
  Check(cyxwiz::HasSelectableCustomBackendPack(records),
        "A supported optional pack must enable Custom selection");
  diagnostic.delivery_metadata_available = false;
  blocked.delivery_metadata_available = true;
  Check(!cyxwiz::HasSelectableCustomBackendPack(
            std::vector{diagnostic, blocked, base}),
        "Unavailable and blocked optional packs must not enable Custom "
        "selection");
}

void TestInstallerPackPresentation() {
  auto pack = Pack("cuda-v1", cyxwiz::BackendPackCatalogSupport::Supported,
                   true);
  pack.backend = "cuda";
  pack.active = true;
  pack.delivery_metadata_available = true;
  pack.compatibility->verification_status =
      cyxwiz::runtime::BackendPackRouteVerificationStatus::Passed;
  pack.compatibility->training_authorization =
      cyxwiz::runtime::BackendPackTrainingAuthorizationStatus::Authorized;
  pack.compatibility->performance_status =
      cyxwiz::runtime::BackendPackPerformanceStatus::PreferredMeasured;
  pack.compatibility->install_recommendation =
      cyxwiz::runtime::BackendPackInstallRecommendation::Recommended;
  auto presentation = cyxwiz::BuildInstallerPackPresentation(pack);
  Check(presentation.status == "Best verified" &&
            presentation.tone ==
                cyxwiz::InstallerPackPresentationTone::Success,
        "the preferred verified route must have a customer-safe best label");

  pack.compatibility->verification_status =
      cyxwiz::runtime::BackendPackRouteVerificationStatus::Crashed;
  pack.compatibility->install_recommendation = cyxwiz::runtime::
      BackendPackInstallRecommendation::AvailableAfterVerification;
  presentation = cyxwiz::BuildInstallerPackPresentation(pack);
  Check(presentation.status == "Verification crashed" &&
            presentation.explanation.find("ticket") == std::string::npos &&
            !presentation.action.empty(),
        "a local crash must show a safe reason and recovery action");

  pack.compatibility->eligibility =
      cyxwiz::runtime::BackendPackEligibility::Incompatible;
  pack.compatibility->rule =
      cyxwiz::runtime::BackendPackCompatibilityRule::MinimumDriver;
  pack.compatibility->remediation =
      cyxwiz::runtime::BackendPackRemediation::UpdateDriver;
  pack.compatibility->install_recommendation =
      cyxwiz::runtime::BackendPackInstallRecommendation::NotOffered;
  presentation = cyxwiz::BuildInstallerPackPresentation(pack);
  Check(presentation.status == "Not compatible" &&
            presentation.action.find("Update") != std::string::npos,
        "a minimum-driver mismatch must show bounded remediation");

  pack.compatibility.reset();
  presentation = cyxwiz::BuildInstallerPackPresentation(pack);
  Check(presentation.status == "Active; compatibility unknown" &&
            presentation.tone ==
                cyxwiz::InstallerPackPresentationTone::Warning &&
            !presentation.action.empty(),
        "an installed pack without compatibility evidence must show a warning");
  pack.active = false;
  pack.installed = false;
  presentation = cyxwiz::BuildInstallerPackPresentation(pack);
  Check(presentation.status == "Unavailable" &&
            presentation.tone ==
                cyxwiz::InstallerPackPresentationTone::Danger,
        "an uninstalled pack without compatibility evidence must not appear available");

  // A pack that is not installed yet is verified after install, never
  // "Verification needed" (verification cannot run before installing).
  auto fresh = Pack("opencl-v1", cyxwiz::BackendPackCatalogSupport::Supported,
                    false);
  fresh.backend = "opencl";
  fresh.installed = false;
  fresh.active = false;
  fresh.delivery_metadata_available = true;
  fresh.compatibility->eligibility =
      cyxwiz::runtime::BackendPackEligibility::Unknown;
  fresh.compatibility->install_recommendation = cyxwiz::runtime::
      BackendPackInstallRecommendation::AvailableAfterVerification;
  presentation = cyxwiz::BuildInstallerPackPresentation(fresh);
  Check(presentation.status == "Verified after install" &&
            presentation.tone ==
                cyxwiz::InstallerPackPresentationTone::Accent,
        "a pack that is not installed must say it is verified after install");
  fresh.installed = true;
  presentation = cyxwiz::BuildInstallerPackPresentation(fresh);
  Check(presentation.status == "Verification needed",
        "an installed pack with unknown compatibility still asks for verification");
}

void TestActionPolicy() {
  cyxwiz::BackendPackManagerContext context;
  context.packaged_runtime = true;
  context.catalog_available = true;
  context.delivery_available = true;
  context.maintenance_available = true;
  context.rollback_available = true;
  auto installed =
      Pack("opencl-v1", cyxwiz::BackendPackCatalogSupport::Supported, true);

  Check(cyxwiz::EvaluateBackendPackAction(cyxwiz::BackendPackAction::Verify,
                                          context, &installed)
            .enabled,
        "An installed pack may be locally verified");
  Check(cyxwiz::EvaluateBackendPackAction(cyxwiz::BackendPackAction::Remove,
                                          context, &installed)
            .enabled,
        "An installed optional pack may be removed");
  Check(cyxwiz::EvaluateBackendPackAction(cyxwiz::BackendPackAction::Rollback,
                                          context)
            .enabled,
        "Validated rollback state should enable rollback");
  installed.delivery_metadata_available = true;
  Check(!cyxwiz::EvaluateBackendPackAction(cyxwiz::BackendPackAction::Repair,
                                           context, &installed)
             .enabled,
        "In-process UI must keep active-pack repair exit-only");
  context.repair_available = true;
  Check(cyxwiz::EvaluateBackendPackAction(cyxwiz::BackendPackAction::Repair,
                                          context, &installed)
            .enabled,
        "An exit-safe delivery host may repair the exact installed pack");
  context.maintenance_pending = true;
  Check(!cyxwiz::EvaluateBackendPackAction(cyxwiz::BackendPackAction::Repair,
                                           context, &installed)
             .enabled,
        "A queued maintenance action must block repair");
  context.maintenance_pending = false;
  context.repair_available = false;

  context.training_active = true;
  Check(!cyxwiz::EvaluateBackendPackAction(cyxwiz::BackendPackAction::Verify,
                                           context, &installed)
             .enabled,
        "Verification must remain disabled during training");
  Check(cyxwiz::EvaluateBackendPackAction(cyxwiz::BackendPackAction::Details,
                                          context, &installed)
            .enabled,
        "Read-only details should remain available during training");

  context.training_active = false;
  context.maintenance_available = false;
  Check(!cyxwiz::EvaluateBackendPackAction(cyxwiz::BackendPackAction::Remove,
                                           context, &installed)
             .enabled,
        "UI must not offer a fake removal without lifecycle wiring");
  context.maintenance_available = true;
  context.maintenance_pending = true;
  Check(!cyxwiz::EvaluateBackendPackAction(cyxwiz::BackendPackAction::Remove,
                                           context, &installed)
             .enabled,
        "A queued maintenance request must block a second mutation");
  context.maintenance_pending = false;
  context.maintenance_identity_matches = false;
  Check(!cyxwiz::EvaluateBackendPackAction(cyxwiz::BackendPackAction::Remove,
                                           context, &installed)
             .enabled,
        "Maintenance must reject a process running a stale runtime identity");

  auto upgraded =
      Pack("opencl-v2", cyxwiz::BackendPackCatalogSupport::Supported, true);
  upgraded.installed_pack_id = upgraded.pack_id;
  const auto verify = [&] {
    return cyxwiz::EvaluateBackendPackAction(cyxwiz::BackendPackAction::Verify,
                                             context, &upgraded);
  };
  const auto pending = verify();
  Check(!pending.enabled && pending.reason.find("Restart") != std::string::npos,
        "Verifying a pending upgrade would probe the previous runtime");
  context.maintenance_identity_matches = true;
  Check(verify().enabled, "The upgraded pack can be verified after restart");
  context.packaged_runtime = false;
  context.maintenance_identity_matches = false;
  Check(verify().enabled, "Source builds can verify without a packaged runtime");
}

void TestInstallerPlan() {
  auto current =
      Pack("cuda-v1", cyxwiz::BackendPackCatalogSupport::Supported, true);
  current.backend = "cuda";
  current.installed = true;
  current.active = true;
  current.delivery_metadata_available = true;
  current.download_size_bytes = 100;
  auto missing =
      Pack("opencl-v1", cyxwiz::BackendPackCatalogSupport::Supported, false);
  missing.backend = "opencl";
  missing.delivery_metadata_available = true;
  missing.download_size_bytes = 250;
  const std::vector records{current, missing};

  cyxwiz::BackendPackInstallerSelection selection;
  selection.valid = true;
  selection.pack_ids = {"cuda-v1", "opencl-v1"};
  const auto plan = cyxwiz::BuildBackendPackInstallerPlan(selection, records);
  Check(plan.valid && plan.pack_ids.size() == 1 &&
            plan.pack_ids.front() == "opencl-v1" &&
            plan.download_size_bytes == 250,
        "Installer plan must skip the exact active pack and size downloads");

  missing.delivery_metadata_available = false;
  const auto unavailable = cyxwiz::BuildBackendPackInstallerPlan(
      selection, std::vector{current, missing});
  Check(!unavailable.valid,
        "Installer plan must reject missing signed delivery metadata");

  auto update = current;
  update.pack_id = "cuda-v2";
  update.active = false;
  update.installed_pack_id = "cuda-v1";
  update.update_available = true;
  cyxwiz::BackendPackInstallerSelection cpu_only;
  cpu_only.valid = true;
  cpu_only.deactivate_optional_backends = true;
  const auto cpu_plan = cyxwiz::BuildBackendPackInstallerPlan(
      cpu_only, std::vector{current, update, missing});
  Check(cpu_plan.valid && cpu_plan.pack_ids.empty() &&
            cpu_plan.deactivate_backends == std::vector<std::string>{"cuda"},
        "CPU-only plan must deactivate each active optional backend once");

  current.installed = false;
  current.active = false;
  current.installed_pack_id.clear();
  const auto already_cpu = cyxwiz::BuildBackendPackInstallerPlan(
      cpu_only, std::vector{current, missing});
  Check(already_cpu.valid && already_cpu.deactivate_backends.empty(),
        "CPU-only plan must be a no-op when no optional route is active");
}

void TestFreshInstallerPlan() {
  auto base =
      Pack("base-v1", cyxwiz::BackendPackCatalogSupport::Supported);
  base.backend = "cpu";
  base.runtime_set_id = "set-v1";
  base.delivery_metadata_available = true;
  base.download_size_bytes = 1000;

  auto optional =
      Pack("opencl-v1", cyxwiz::BackendPackCatalogSupport::Supported);
  optional.runtime_set_id = "set-v1";
  optional.companion_base_id = "base-v1";
  optional.delivery_metadata_available = true;
  optional.download_size_bytes = 250;

  cyxwiz::BackendPackInstallerSelection selection;
  selection.valid = true;
  selection.pack_ids = {"opencl-v1"};
  const auto plan = cyxwiz::BuildBackendPackInstallerPlan(
      selection, std::vector{base, optional},
      cyxwiz::CyxWizInstallerMode::FreshInstall);
  Check(plan.valid && plan.install_base && plan.base_pack_id == "base-v1" &&
            plan.pack_ids == std::vector<std::string>{"opencl-v1"} &&
            plan.download_size_bytes == 1250,
        "Fresh plan must compose one required base with compatible optional "
        "packs");

  auto foreign = optional;
  foreign.pack_id = "opencl-v2";
  foreign.companion_base_id = "base-v2";
  selection.pack_ids = {"opencl-v2"};
  const auto incompatible = cyxwiz::BuildBackendPackInstallerPlan(
      selection, std::vector{base, foreign},
      cyxwiz::CyxWizInstallerMode::FreshInstall);
  Check(!incompatible.valid,
        "Fresh plan must reject a backend pack from another base runtime set");

  auto incompatible_base = base;
  incompatible_base.compatibility->eligibility =
      cyxwiz::runtime::BackendPackEligibility::Incompatible;
  incompatible_base.compatibility->install_recommendation =
      cyxwiz::runtime::BackendPackInstallRecommendation::NotOffered;
  selection.pack_ids = {"opencl-v1"};
  const auto incompatible_base_plan = cyxwiz::BuildBackendPackInstallerPlan(
      selection, std::vector{incompatible_base, optional},
      cyxwiz::CyxWizInstallerMode::FreshInstall);
  Check(!incompatible_base_plan.valid,
        "Fresh plan must reject an incompatible required CPU base");

  const auto missing_base = cyxwiz::BuildBackendPackInstallerPlan(
      selection, std::vector{foreign},
      cyxwiz::CyxWizInstallerMode::FreshInstall);
  Check(!missing_base.valid,
        "Fresh plan must fail closed without a signed CPU base");
}

void TestPackPlatformIdentity() {
  const auto platform = cyxwiz::runtime::CurrentBackendPackPlatformId();
  const auto architecture = cyxwiz::runtime::CurrentBackendPackArchitectureId();
  Check(platform == "win64" || platform == "linux64" || platform == "macos",
        "Desktop pack platform must use a signed manifest identifier");
  Check(architecture == "x86_64" || architecture == "arm64",
        "Desktop pack architecture must use a signed manifest identifier");
#ifdef _WIN32
  Check(cyxwiz::runtime::CurrentEngineExecutableName() == "cyxwiz-engine.exe" &&
            cyxwiz::runtime::CurrentRouteProbeExecutableName() ==
                "cyxwiz-route-probe.exe" &&
            cyxwiz::runtime::CurrentBackendPackInstallerExecutableName() ==
                "cyxwiz-backend-pack-installer.exe",
        "Windows package tools must use executable suffixes");
#else
  Check(cyxwiz::runtime::CurrentEngineExecutableName() == "cyxwiz-engine" &&
            cyxwiz::runtime::CurrentRouteProbeExecutableName() ==
                "cyxwiz-route-probe" &&
            cyxwiz::runtime::CurrentBackendPackInstallerExecutableName() ==
                "cyxwiz-backend-pack-installer",
        "Unix package tools must use suffix-free executable names");
#endif
}

void TestMultiTargetCpuCatalogPlan() {
  cyxwiz::runtime::VerifiedBackendPackCatalogSnapshot snapshot;
  for (const auto &target : std::vector<std::pair<std::string, std::string>>{
           {"win64", "x86_64"}, {"linux64", "x86_64"},
           {"macos", "x86_64"}, {"macos", "arm64"}}) {
    cyxwiz::runtime::VerifiedBackendPackCatalogRecord record;
    record.catalog_entry.pack_id = target.first + "-" + target.second;
    record.catalog_entry.support_status = cyxwiz::runtime::BackendPackSupportStatus::Supported;
    record.manifest.emplace();
    auto &manifest = *record.manifest;
    manifest.pack_id = record.catalog_entry.pack_id;
    manifest.backend = "cpu";
    manifest.kind = cyxwiz::runtime::BackendPackManifestKind::Base;
    manifest.platform = target.first;
    manifest.architecture = target.second;
    manifest.runtime_set_id = "runtime-" + manifest.pack_id;
    manifest.arrayfire_abi = "arrayfire-3.10";
    manifest.compatibility.support_status = record.catalog_entry.support_status;
    snapshot.records.push_back(std::move(record));
  }
  auto records = cyxwiz::BuildBackendPackCatalogRecords(snapshot, {});
  Check(records.size() == 1 && records.front().backend == "cpu",
        "Four-platform catalog must expose exactly this machine's CPU base");
  const auto selection = cyxwiz::ResolveBackendPackInstallerSelection(
      cyxwiz::BackendPackInstallChoice::CpuOnly, records);
  Check(cyxwiz::BuildBackendPackInstallerPlan(selection, records,
            cyxwiz::CyxWizInstallerMode::FreshInstall).valid,
        "Supported multi-platform CPU catalog must yield a fresh install plan");
  records.front().catalog_support = cyxwiz::BackendPackCatalogSupport::Diagnostic;
  Check(!cyxwiz::BuildBackendPackInstallerPlan(selection, records,
             cyxwiz::CyxWizInstallerMode::FreshInstall).valid,
        "Diagnostic CPU packages must not silently become installable");
}

void TestCatalogAdapter() {
  cyxwiz::runtime::VerifiedBackendPackCatalogSnapshot snapshot;
  snapshot.catalog_path = "C:/CyxWiz/runtime/catalogs/current.json";
  cyxwiz::runtime::VerifiedBackendPackCatalogRecord candidate;
  candidate.catalog_entry.pack_id = "opencl-v2";
  candidate.catalog_entry.support_status =
      cyxwiz::runtime::BackendPackSupportStatus::Supported;
  candidate.manifest_path =
      "C:/CyxWiz/runtime/catalogs/manifests/opencl-v2.json";
  candidate.manifest.emplace();
  candidate.manifest->pack_id = "opencl-v2";
  candidate.manifest->kind =
      cyxwiz::runtime::BackendPackManifestKind::BackendPack;
  candidate.manifest->backend = "opencl";
  candidate.manifest->package_version = "2.0.0";
  candidate.manifest->platform =
      cyxwiz::runtime::CurrentBackendPackPlatformId();
  candidate.manifest->architecture =
      cyxwiz::runtime::CurrentBackendPackArchitectureId();
  candidate.manifest->runtime_set_id = "set-v1";
  candidate.manifest->companion_base_id = "base-v1";
  candidate.manifest->arrayfire_abi = "arrayfire-3.9";
  candidate.manifest->archive.size = 5 * 1024 * 1024;
  candidate.manifest->licenses = {"arrayfire"};
  candidate.manifest->compatibility.provider_types = {"opencl-icd"};
  candidate.manifest->compatibility.device_kinds = {"gpu"};
  candidate.manifest->compatibility.minimum_identity_confidence =
      "stable_hardware";
  candidate.manifest->compatibility.recommendation_targets = {"opencl"};
  candidate.manifest->compatibility.support_status =
      cyxwiz::runtime::BackendPackSupportStatus::Supported;
  snapshot.records.push_back(candidate);

  cyxwiz::runtime::VerifiedBackendPackCatalogRecord unavailable;
  unavailable.catalog_entry.pack_id = "cuda-v2";
  unavailable.catalog_entry.support_status =
      cyxwiz::runtime::BackendPackSupportStatus::Supported;
  unavailable.manifest_error =
      "Manifest SHA-256 differs from the signed catalog";
  snapshot.records.push_back(unavailable);

  cyxwiz::runtime::ActiveRuntimeState active;
  active.runtime_set_id = "set-v1";
  active.base_pack_id = "base-v1";
  active.packs.push_back({"opencl", "opencl-v1"});
  active.packs.push_back({"oneapi", "oneapi-local"});
  cyxwiz::runtime::BackendPackCompatibilityContext compatibility_context;
  compatibility_context.platform =
      cyxwiz::runtime::CurrentBackendPackPlatformId();
  compatibility_context.architecture =
      cyxwiz::runtime::CurrentBackendPackArchitectureId();
  compatibility_context.runtime_set_id = "set-v1";
  compatibility_context.base_pack_id = "base-v1";
  compatibility_context.arrayfire_abi = "arrayfire-3.9";
  cyxwiz::runtime::BackendPackMatchedDevice device;
  device.provider = "intel";
  device.provider_types = {"opencl-icd"};
  device.device_kind = cyxwiz::runtime::BackendPackDeviceKind::Gpu;
  device.identity_confidence =
      cyxwiz::runtime::BackendPackIdentityConfidence::StableHardware;
  compatibility_context.devices.push_back(std::move(device));
  const auto unknown_records = cyxwiz::BuildBackendPackCatalogRecords(
      snapshot, active, compatibility_context);
  Check(!unknown_records.front().update_available &&
            unknown_records.front().update_decision &&
            unknown_records.front().update_decision->disposition ==
                cyxwiz::runtime::BackendPackUpdateDisposition::Unknown,
        "Different package IDs alone must not authorize an update");
  auto installed_manifest = *candidate.manifest;
  installed_manifest.pack_id = "opencl-v1";
  installed_manifest.package_version = "1.0.0";
  snapshot.installed_manifests.push_back(installed_manifest);
  const auto records = cyxwiz::BuildBackendPackCatalogRecords(
      snapshot, active, compatibility_context);
  Check(records.size() == 4, "Catalog view must retain the required base and "
                             "current packs absent from the catalog");
  const auto &update = records[0];
  Check(
      update.pack_id == "opencl-v2" && update.installed && !update.active &&
          update.installed_pack_id == "opencl-v1" && update.update_available &&
          update.delivery_metadata_available &&
          update.compatibility.has_value() &&
          update.compatibility->eligibility ==
              cyxwiz::runtime::BackendPackEligibility::Compatible &&
          !cyxwiz::IsBackendPackRecommended(update) &&
          update.licenses == std::vector<std::string>{"arrayfire"} &&
          update.provider_requirements ==
              std::vector<std::string>{"opencl-icd"},
      "Catalog view must expose signed consent data and exact update identity");
  const auto records_without_device_facts =
      cyxwiz::BuildBackendPackCatalogRecords(snapshot, active);
  Check(
      records_without_device_facts.front().compatibility.has_value() &&
          records_without_device_facts.front().compatibility->eligibility ==
              cyxwiz::runtime::BackendPackEligibility::Unknown &&
          !cyxwiz::IsBackendPackRecommended(
              records_without_device_facts.front()) &&
          cyxwiz::HasSelectableCustomBackendPack(records_without_device_facts),
      "unknown device facts must keep a supported pack visible for explicit "
      "verification without recommending it");
  Check(!records[1].delivery_metadata_available &&
            !records[1].delivery_metadata_error.empty(),
        "Invalid per-pack metadata must stay visible but unavailable");

  cyxwiz::BackendPackManagerContext context;
  context.packaged_runtime = true;
  context.catalog_available = true;
  context.delivery_available = true;
  Check(cyxwiz::EvaluateBackendPackAction(cyxwiz::BackendPackAction::Update,
                                          context, &update)
            .enabled,
        "A verified catalog target may update an installed backend");
  Check(
      !cyxwiz::EvaluateBackendPackAction(cyxwiz::BackendPackAction::Repair,
                                         context, &update)
           .enabled,
      "Repair must not relabel an older installed pack as the catalog target");
  Check(!cyxwiz::EvaluateBackendPackAction(cyxwiz::BackendPackAction::Install,
                                           context, &records[1])
             .enabled,
        "Missing verified manifest metadata must disable delivery");

  cyxwiz::BackendPackInstallerSelection selection;
  selection.valid = true;
  selection.pack_ids = {"opencl-v2"};
  auto blocked_snapshot = snapshot;
  blocked_snapshot.installed_manifests.front().package_version = "3.0.0";
  const auto blocked_records = cyxwiz::BuildBackendPackCatalogRecords(
      blocked_snapshot, active, compatibility_context);
  Check(!blocked_records.front().update_available &&
            !cyxwiz::EvaluateBackendPackAction(cyxwiz::BackendPackAction::Update,
                context, &blocked_records.front()).enabled &&
            !cyxwiz::BuildBackendPackInstallerPlan(selection, blocked_records,
                cyxwiz::CyxWizInstallerMode::Maintenance).valid &&
            cyxwiz::BuildInstallerPackPresentation(blocked_records.front()).status == "Update blocked",
        "An older candidate must be blocked in actions, plans, and presentation");
  auto same_active = active;
  same_active.packs.front().pack_id = "opencl-v2";
  auto same_snapshot = snapshot;
  same_snapshot.installed_manifests = {*candidate.manifest};
  const auto same_records = cyxwiz::BuildBackendPackCatalogRecords(
      same_snapshot, same_active, compatibility_context);
  const auto same_plan = cyxwiz::BuildBackendPackInstallerPlan(selection, same_records,
      cyxwiz::CyxWizInstallerMode::Maintenance);
  Check(same_plan.valid && same_plan.pack_ids.empty() && same_plan.download_size_bytes == 0,
        "Re-selecting the identical installed package must not schedule another download");
}

void TestDisplayFormatting() {
  Check(cyxwiz::FormatBackendPackByteSize(0) == "Unavailable",
        "Unknown signed size needs an explicit label");
  Check(cyxwiz::FormatBackendPackByteSize(5 * 1024 * 1024) == "5.0 MiB",
        "Signed download size should be human readable");
}

void TestInstallLocation() {
#ifdef _WIN32
  const std::filesystem::path absolute_root = "C:\\Users\\test\\CyxWiz";
  const std::filesystem::path filesystem_root = "C:\\";
#else
  const std::filesystem::path absolute_root = "/home/test/CyxWiz";
  const std::filesystem::path filesystem_root = "/";
#endif
  const auto current_user = cyxwiz::ResolveCyxWizInstallLocation(
      absolute_root, cyxwiz::CyxWizInstallScope::CurrentUser);
  const auto all_users = cyxwiz::ResolveCyxWizInstallLocation(
      absolute_root / "." / "product" / "..",
      cyxwiz::CyxWizInstallScope::AllUsers);
  const auto relative = cyxwiz::ResolveCyxWizInstallLocation("relative/CyxWiz");
  const auto root = cyxwiz::ResolveCyxWizInstallLocation(filesystem_root);
  Check(current_user.valid && current_user.install_root == absolute_root &&
            current_user.runtime_root == absolute_root / "runtime" &&
            !current_user.requires_elevation && all_users.valid &&
            all_users.install_root == absolute_root &&
            all_users.requires_elevation && !relative.valid && !root.valid,
        "Installation locations must be absolute, normalized, non-root, and "
        "least-privilege by default");

  // A pasted path with spaces or Explorer's quotes is the same folder.
  const auto typed = absolute_root.u8string();
  const std::string plain(typed.begin(), typed.end());
  Check(cyxwiz::ParseInstallLocationText("  " + plain + " \t") == absolute_root &&
            cyxwiz::ParseInstallLocationText("\"" + plain + "\"") == absolute_root &&
            cyxwiz::ParseInstallLocationText(" '" + plain + "' ") == absolute_root &&
            cyxwiz::ResolveCyxWizInstallLocation(
                cyxwiz::ParseInstallLocationText(" \"" + plain + "\" ")).valid &&
            cyxwiz::ParseInstallLocationText("   ").empty(),
        "A typed or pasted location is trimmed of spaces and surrounding quotes");
}

// The Recommended profile installs the CPU base only; the summary names the
// GPU packs that suit this computer so they are not missed.
void TestOptionalPacksForThisComputer() {
  using cyxwiz::BackendPackCatalogSupport;
  auto cpu = Pack("base", BackendPackCatalogSupport::Supported);
  cpu.backend = "cpu";
  auto cuda = Pack("cuda-pack", BackendPackCatalogSupport::Supported);
  cuda.backend = "cuda";
  auto opencl = Pack("opencl-pack", BackendPackCatalogSupport::Supported);
  auto oneapi = Pack("oneapi-pack", BackendPackCatalogSupport::Supported);
  oneapi.backend = "oneapi";
  oneapi.compatibility->recommendation_target_eligible = false;  // never recommended
  auto blocked = Pack("blocked-pack", BackendPackCatalogSupport::Blocked);
  auto installed = Pack("installed-pack", BackendPackCatalogSupport::Supported, true);
  installed.backend = "vulkan";
  const std::vector records{cpu, cuda, opencl, oneapi, blocked, installed};
  Check(cyxwiz::OptionalPacksForThisComputer(records, {}) ==
            std::vector<std::string>({"cuda", "opencl"}),
        "With nothing chosen, the summary names CUDA and OpenCL");
  Check(cyxwiz::OptionalPacksForThisComputer(records, {"cuda-pack"}) ==
            std::vector<std::string>({"opencl"}),
        "A chosen pack is not named again");
  Check(cyxwiz::OptionalPacksForThisComputer(records, {"cuda-pack", "opencl-pack"}).empty(),
        "Nothing is named when every suitable pack is chosen");
}

void TestMaintenanceBaseUpdatePlan() {
  cyxwiz::BackendPackManagerRecord base;
  base.backend = "cpu";
  base.pack_id = "base-v2";
  base.installed = true;
  base.installed_pack_id = "base-v1";
  base.update_available = true;
  base.runtime_set_id = "set-v2";
  base.catalog_support = cyxwiz::BackendPackCatalogSupport::Supported;
  base.delivery_metadata_available = true;
  base.download_size_bytes = 1000;

  cyxwiz::BackendPackInstallerSelection recovery_selection;
  recovery_selection.valid = true;
  recovery_selection.deactivate_optional_backends = true;
  const auto recovery = cyxwiz::BuildBackendPackInstallerPlan(
      recovery_selection, std::vector{base}, cyxwiz::CyxWizInstallerMode::RecoveryRequired);
  Check(!recovery.valid && !recovery.install_base && !recovery.update_base &&
            recovery.pack_ids.empty() && recovery.deactivate_backends.empty(),
        "Recovery mode must not build install, update, or deactivation plans");

  auto optional =
      Pack("opencl-v2", cyxwiz::BackendPackCatalogSupport::Supported);
  optional.runtime_set_id = "set-v2";
  optional.companion_base_id = "base-v2";
  optional.delivery_metadata_available = true;
  optional.download_size_bytes = 250;

  cyxwiz::BackendPackInstallerSelection selection;
  selection.valid = true;
  selection.pack_ids = {"opencl-v2"};
  const auto plan = cyxwiz::BuildBackendPackInstallerPlan(
      selection, std::vector{base, optional},
      cyxwiz::CyxWizInstallerMode::Maintenance);
  Check(plan.valid && !plan.install_base && plan.update_base &&
            plan.base_pack_id == "base-v2" &&
            plan.pack_ids == std::vector<std::string>{"opencl-v2"} &&
            plan.download_size_bytes == 1250,
        "Maintenance plan must update the signed base before compatible optional packs");

  optional.companion_base_id = "base-v1";
  const auto incompatible = cyxwiz::BuildBackendPackInstallerPlan(
      selection, std::vector{base, optional},
      cyxwiz::CyxWizInstallerMode::Maintenance);
  Check(!incompatible.valid,
        "Maintenance update must reject optional packs from the old base closure");
}

void TestInstallerProgressChannel() {
  const auto token = cyxwiz::installer::CreateInstallerProgressToken();
  Check(cyxwiz::installer::IsInstallerProgressToken(token) &&
            !cyxwiz::installer::IsInstallerProgressToken("../escape"),
        "Progress tokens must be bounded path-safe identities");
  const auto product_root = std::filesystem::temp_directory_path() /
                            ("cyxwiz-progress-test-" + token);
  const auto root = product_root / "runtime";
  const auto path = cyxwiz::installer::InstallerProgressPath(root, token);
  const cyxwiz::installer::InstallerHelperProgress expected{
      "acquiring", 64, 128, 0, 0, "Downloading test package"};
  Check(!path.empty() &&
            cyxwiz::installer::PublishInstallerProgress(path, expected),
        "The helper must publish a bounded progress snapshot");
  const auto actual = cyxwiz::installer::ReadInstallerProgress(path);
  Check(actual.has_value() && actual->stage == expected.stage &&
            actual->completed_bytes == expected.completed_bytes &&
            actual->total_bytes == expected.total_bytes &&
            actual->message == expected.message,
        "The GUI must read the exact helper progress snapshot");
  Check(cyxwiz::installer::InstallerCancellationPath("../escape").empty() &&
            cyxwiz::installer::RequestInstallerCancellation(token) &&
            cyxwiz::installer::IsInstallerCancellationRequested(token),
        "Cancellation requests must use the same bounded path-safe identity");
  cyxwiz::installer::ClearInstallerCancellation(token);
  Check(!cyxwiz::installer::IsInstallerCancellationRequested(token),
        "Cancellation cleanup must remove the completed helper request");
  std::string session_error;
  {
    cyxwiz::installer::InstallerHelperSession first;
    cyxwiz::installer::InstallerHelperSession overlapping;
    Check(first.Open(root, cyxwiz::installer::CurrentInstallerProcessId(),
                     session_error) &&
              !first.ParentExited() &&
              !overlapping.Open(
                  root, cyxwiz::installer::CurrentInstallerProcessId(),
                  session_error) &&
              session_error.find("CyxWiz is in use.") != std::string::npos,
          "Only one helper may own an installation root at a time");
    cyxwiz::runtime::RuntimeOperationLock repair;
    Check(first.OperationLock().Owns(root) &&
              repair.Acquire(root, session_error) ==
                  cyxwiz::runtime::RuntimeOperationLockStatus::Busy,
          "Helper and CPU repair must share one operation lock identity");
  }
  {
    cyxwiz::installer::InstallerHelperSession after_release;
    session_error.clear();
    Check(after_release.Open(
              root, cyxwiz::installer::CurrentInstallerProcessId(),
              session_error),
          "A completed helper must release the installation operation lock");
  }
  std::error_code cleanup_error;
  std::filesystem::remove_all(product_root, cleanup_error);
  std::filesystem::remove(
      cyxwiz::runtime::RuntimeOperationLock::LocationLockPath(root), cleanup_error);
}

void TestInstallerTransactionJournal() {
  const auto token = cyxwiz::installer::CreateInstallerProgressToken();
  const auto root = std::filesystem::temp_directory_path() /
                    ("cyxwiz-journal-test-" + token);
  const auto path = root / "state" / "last-transaction.json";

  cyxwiz::installer::InstallerTransactionRecord record;
  record.transaction_id = token;
  record.started_utc = "2026-08-30T12:00:00Z";
  record.status = "running";
  record.message = "Installation operation started";
  record.runtime_root = root / "runtime";
  record.scope = cyxwiz::CyxWizInstallScope::AllUsers;
  record.plan.valid = true;
  record.plan.install_base = true;
  record.plan.base_pack_id = "base-v1";
  record.plan.pack_ids = {"cuda-v1"};
  record.plan.plugin_pack_ids = {"mujoco-v1"};
  record.plan.remove_pack_ids = {"opencl-v0"};

  std::string error;
  Check(cyxwiz::installer::WriteInstallerTransactionJournal(
            path, record, error) &&
            std::filesystem::is_regular_file(path),
        "The installer must persist a bounded running transaction receipt");
  const auto read_receipt = [&path]() {
    std::ifstream input(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input),
                       std::istreambuf_iterator<char>());
  };
  const auto running = read_receipt();
  Check(running.find("\"status\": \"running\"") != std::string::npos,
        "The initial receipt must be readable before replacement");

  record.completed_utc = "2026-08-30T12:01:00Z";
  record.status = "succeeded";
  record.message.assign(1, static_cast<char>(0xff));
  Check(!cyxwiz::installer::WriteInstallerTransactionJournal(
            path, record, error) &&
            !error.empty() && read_receipt() == running,
        "An encoding failure must preserve the previous receipt");
  record.message = "Installation completed";

  // The Windows pre-delete used to remove even an empty destination directory.
  const auto occupied = path.parent_path() / "occupied";
  std::filesystem::create_directory(occupied);
  Check(!cyxwiz::installer::WriteInstallerTransactionJournal(
            occupied, record, error) &&
            !error.empty() && std::filesystem::is_directory(occupied) &&
            std::filesystem::is_empty(occupied),
        "Failed publication must leave an occupied destination in place");
  std::filesystem::remove(occupied);

#ifdef _WIN32
  const HANDLE held = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ,
                                  nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                                  nullptr);
  Check(held != INVALID_HANDLE_VALUE, "The fixture must lock the old receipt");
  const bool replaced = cyxwiz::installer::WriteInstallerTransactionJournal(
      path, record, error);
  CloseHandle(held);
  Check(!replaced && !error.empty() && read_receipt() == running,
        "A sharing violation during replacement must preserve the old bytes");
#endif

  Check(cyxwiz::installer::WriteInstallerTransactionJournal(
            path, record, error) && error.empty(),
        "The installer must atomically replace the running receipt with its terminal result");

  const auto contents = read_receipt();
  Check(contents.find("\"status\": \"succeeded\"") !=
                std::string::npos &&
            contents.find("\"scope\": \"all_users\"") !=
                std::string::npos &&
            contents.find("cuda-v1") != std::string::npos &&
            contents.find("\"install_plugin_pack_ids\"") != std::string::npos &&
            contents.find("mujoco-v1") != std::string::npos &&
            contents.find("opencl-v0") != std::string::npos,
        "The terminal receipt must preserve the requested install and removal plan");
  for (const auto &entry : std::filesystem::directory_iterator(path.parent_path())) {
    Check(entry.path() == path,
          "Failed and successful writes must clean up their own staging files");
  }

  std::error_code cleanup_error;
  std::filesystem::remove_all(root, cleanup_error);
  Check(!cleanup_error, "The journal test must release its temporary files");
}

void TestInstallerCudaPrerequisite() {
  using cyxwiz::installer::EvaluateInstallerCudaDriverProbe;
  using cyxwiz::installer::InstallerCudaDriverProbe;

  const auto missing =
      EvaluateInstallerCudaDriverProbe(InstallerCudaDriverProbe{});
  Check(!missing.driver_detected && !missing.device_available,
        "CUDA prerequisite detection must distinguish a missing driver");

  InstallerCudaDriverProbe incomplete;
  incomplete.driver_library_found = true;
  const auto incomplete_state =
      EvaluateInstallerCudaDriverProbe(incomplete);
  Check(incomplete_state.driver_detected &&
            !incomplete_state.device_available &&
            incomplete_state.message.find("incomplete") != std::string::npos,
        "CUDA prerequisite detection must reject an incomplete driver API");

  InstallerCudaDriverProbe initialized;
  initialized.driver_library_found = true;
  initialized.required_api_found = true;
  initialized.initialization_status = 0;
  const auto no_device = EvaluateInstallerCudaDriverProbe(initialized);
  Check(no_device.driver_detected && !no_device.device_available,
        "CUDA prerequisite detection must not treat a driver-only host as a device");

  initialized.device_count = 2;
  initialized.driver_api_version = 12060;
  const auto ready = EvaluateInstallerCudaDriverProbe(initialized);
  Check(ready.driver_detected && ready.device_available &&
            ready.device_count == 2 && ready.driver_api_version == "12.6" &&
            ready.message.find("prerequisite is already satisfied") !=
                std::string::npos &&
            ready.message.find("app-local") != std::string::npos,
        "CUDA prerequisite detection must report usable devices without trusting global runtime files");

  const auto actual =
      cyxwiz::installer::DetectInstallerCudaPrerequisite();
  Check(!actual.message.empty() &&
            (!actual.device_available ||
             (actual.driver_detected && actual.device_count > 0)),
        "Native CUDA prerequisite probing must return a self-consistent bounded result");
}

class RecordingInstallerPlatform final
    : public cyxwiz::installer::BackendPackInstallerPlatform {
public:
  void BeginPlanExecution() override { ++plan_begin_count; }
  void EndPlanExecution() override { ++plan_end_count; }
  cyxwiz::installer::InstallerCatalogState Refresh() override { return {}; }
  cyxwiz::installer::InstallerCatalogRefreshResult RefreshOnline() override {
    return {true, "refreshed"};
  }

  cyxwiz::installer::InstallerOperationResult
  InstallBase(
      const std::string &pack_id,
      const cyxwiz::installer::InstallerOperationDetailObserver &observer)
      override {
    calls.push_back("base:" + pack_id);
    if (observer) {
      observer({"acquiring", 50, 100, 0, 0, "Downloading CPU Engine"});
      observer({"registering", 0, 0, 0, 0, "Registering CPU Engine"});
    }
    return Result(pack_id);
  }

  cyxwiz::installer::InstallerOperationResult
  UpdateBase(
      const std::string &pack_id,
      const cyxwiz::installer::InstallerOperationDetailObserver &observer)
      override {
    calls.push_back("update-base:" + pack_id);
    if (observer)
      observer({"activating", 0, 0, 0, 0, "Activating CPU Engine update"});
    return Result(pack_id);
  }

  cyxwiz::installer::InstallerOperationResult
  InstallOrUpdate(
      const std::string &pack_id,
      const cyxwiz::installer::InstallerOperationDetailObserver &observer)
      override {
    calls.push_back("pack:" + pack_id);
    if (observer) {
      observer({"extracting", 75, 100, 3, 4, "Extracting backend"});
      observer({"installing", 100, 100, 4, 4,
                "Adopting verified backend"});
      observer({"activating", 0, 0, 0, 0, "Activating backend"});
    }
    return Result(pack_id);
  }

  cyxwiz::installer::InstallerOperationResult
  InstallPlugin(
      const std::string &pack_id,
      const cyxwiz::installer::InstallerOperationDetailObserver &observer)
      override {
    calls.push_back("plugin:" + pack_id);
    if (observer)
      observer({"activating", 0, 0, 0, 0, "Activating the verified plugin pack"});
    return Result(pack_id);
  }

  cyxwiz::installer::InstallerOperationResult
  RepairPlugin(
      const std::string &pack_id,
      const cyxwiz::installer::InstallerOperationDetailObserver &observer)
      override {
    calls.push_back("repair-plugin:" + pack_id);
    if (observer)
      observer({"activating", 0, 0, 0, 0, "Repairing the plugin pack"});
    return Result(pack_id);
  }

  cyxwiz::installer::InstallerOperationResult
  DeactivateBackend(
      const std::string &backend,
      const cyxwiz::installer::InstallerOperationDetailObserver &observer)
      override {
    calls.push_back("deactivate:" + backend);
    if (observer)
      observer({"removing", 0, 0, 0, 0, "Deactivating backend"});
    return Result(backend);
  }

  cyxwiz::installer::InstallerOperationResult
  RemovePack(
      const std::string &pack_id,
      const cyxwiz::installer::InstallerOperationDetailObserver &observer)
      override {
    calls.push_back("remove:" + pack_id);
    if (observer)
      observer({"removing", 0, 0, 0, 0, "Uninstalling backend pack"});
    return Result(pack_id);
  }

  cyxwiz::installer::InstallerOperationResult LaunchEngine() override {
    calls.push_back("launch");
    return {true, true, "launched"};
  }

  cyxwiz::installer::InstallerOperationResult RequestCancellation() override {
    calls.push_back("cancel");
    return {true, false, "cancellation requested"};
  }

  cyxwiz::installer::InstallerOperationResult OpenInstalledManager() override {
    calls.push_back("manager");
    return {true, true, "manager opened"};
  }

  std::string PlatformName() const override { return "test"; }

  std::string failing_id;
  int plan_begin_count = 0;
  int plan_end_count = 0;
  std::vector<std::string> calls;

private:
  cyxwiz::installer::InstallerOperationResult
  Result(const std::string &id) const {
    if (id == failing_id)
      return {false, false, id + " failed"};
    return {true, true, id + " completed"};
  }
};

void TestInstallerPlanExecution() {
  cyxwiz::BackendPackInstallerPlan plan;
  plan.install_base = true;
  plan.base_pack_id = "base-v1";
  plan.pack_ids = {"cuda-v1", "opencl-v1"};
  plan.remove_pack_ids = {"old-cuda-v0"};
  plan.deactivate_backends = {"oneapi"};

  RecordingInstallerPlatform platform;
  std::vector<cyxwiz::installer::InstallerPlanExecutionProgress> progress;
  const auto result = cyxwiz::installer::ExecuteInstallerPlan(
      platform, plan,
      [&](const auto &snapshot) { progress.push_back(snapshot); });
  Check(result.succeeded && platform.plan_begin_count == 1 &&
            platform.plan_end_count == 1 &&
            platform.calls ==
                std::vector<std::string>{"base:base-v1", "pack:cuda-v1",
                                         "pack:opencl-v1",
                                         "deactivate:oneapi",
                                         "remove:old-cuda-v0"} &&
            !progress.empty() && progress.back().completed_steps == 5 &&
            progress.back().total_steps == 5 &&
            progress.back().overall_fraction == 1.0f &&
            std::any_of(progress.begin(), progress.end(), [](const auto &item) {
              return item.total_bytes == 100 &&
                     item.overall_fraction > 0.0f &&
                     item.overall_fraction < 1.0f;
            }) &&
            std::any_of(progress.begin(), progress.end(), [](const auto &item) {
              return item.stage == "acquiring" && item.phase_index == 3 &&
                     item.phase_count == 6 &&
                     item.phase_label == "Acquire package" &&
                     item.package_index == 1 && item.package_count == 3 &&
                     item.package_id == "base-v1";
            }) &&
            std::any_of(progress.begin(), progress.end(), [](const auto &item) {
              return item.stage == "extracting" && item.phase_index == 4 &&
                     item.phase_count == 6 &&
                     item.phase_label == "Extract and verify package files" &&
                     item.package_index >= 2 && item.package_count == 3 &&
                     !item.package_id.empty() &&
                     item.component_index == 3 &&
                     item.component_count == 4;
            }) &&
            std::any_of(progress.begin(), progress.end(), [](const auto &item) {
              return item.stage == "installing" && item.phase_index == 4 &&
                     item.phase_count == 6 &&
                     item.phase_label == "Extract and verify package files";
            }) &&
            std::any_of(progress.begin(), progress.end(), [](const auto &item) {
              return item.stage == "activating" && item.phase_index == 5 &&
                     item.phase_count == 6 &&
                     item.phase_label == "Activate runtime";
            }) &&
            std::any_of(progress.begin(), progress.end(), [](const auto &item) {
              return item.stage == "registering" && item.phase_index == 6 &&
                     item.phase_count == 6 &&
                     item.phase_label == "Register application";
            }) &&
            std::any_of(progress.begin(), progress.end(), [](const auto &item) {
              return item.stage == "removing" && item.phase_index == 1 &&
                     item.phase_count == 1;
            }),
        "Plan execution must report truthful components, phases, and "
        "operation order");

  RecordingInstallerPlatform failing;
  failing.failing_id = "cuda-v1";
  const auto failed = cyxwiz::installer::ExecuteInstallerPlan(failing, plan);
  Check(!failed.succeeded && failing.plan_begin_count == 1 &&
            failing.plan_end_count == 1 &&
            failed.message.find("cuda-v1 failed") !=
                                 std::string::npos &&
            failing.calls ==
                std::vector<std::string>{"base:base-v1", "pack:cuda-v1"},
        "Plan execution must expose the failure and stop before later "
        "changes");
}

void TestInstallerBaseUpdateExecution() {
  cyxwiz::BackendPackInstallerPlan plan;
  plan.update_base = true;
  plan.base_pack_id = "base-v2";
  plan.pack_ids = {"opencl-v2"};

  RecordingInstallerPlatform platform;
  const auto result =
      cyxwiz::installer::ExecuteInstallerPlan(platform, plan);
  Check(result.succeeded &&
            platform.calls == std::vector<std::string>{
                                  "update-base:base-v2",
                                  "pack:opencl-v2"},
        "Execution must activate the base update before its optional packs");
}

void TestInstallerAddOnExecution() {
  cyxwiz::BackendPackInstallerPlan plan;
  plan.install_base = true;
  plan.base_pack_id = "base-v1";
  plan.pack_ids = {"cuda-v1"};
  plan.plugin_pack_ids = {"mujoco-v1"};

  RecordingInstallerPlatform platform;
  std::vector<cyxwiz::installer::InstallerPlanExecutionProgress> progress;
  const auto result = cyxwiz::installer::ExecuteInstallerPlan(
      platform, plan,
      [&](const auto &snapshot) { progress.push_back(snapshot); });
  Check(result.succeeded &&
            platform.calls == std::vector<std::string>{"base:base-v1",
                                                       "pack:cuda-v1",
                                                       "plugin:mujoco-v1"} &&
            !progress.empty() && progress.back().total_steps == 3 &&
            progress.back().completed_steps == 3 &&
            std::any_of(progress.begin(), progress.end(), [](const auto &item) {
              return item.package_id == "mujoco-v1" && item.package_index == 3 &&
                     item.package_count == 3;
            }),
        "Add-ons install through the plugin path after the base and the "
        "backend packs");

  RecordingInstallerPlatform failing;
  failing.failing_id = "mujoco-v1";
  const auto failed = cyxwiz::installer::ExecuteInstallerPlan(failing, plan);
  Check(!failed.succeeded &&
            failed.message.find("mujoco-v1 failed") != std::string::npos,
        "A failed add-on installation is reported");

  // A damaged add-on in the plan is repaired, not installed again.
  cyxwiz::BackendPackInstallerPlan repair;
  repair.plugin_pack_ids = {"mujoco-v1", "other-v1"};
  repair.repair_plugin_pack_ids = {"mujoco-v1"};
  RecordingInstallerPlatform repairing;
  const auto repaired = cyxwiz::installer::ExecuteInstallerPlan(repairing, repair);
  Check(repaired.succeeded &&
            repairing.calls == std::vector<std::string>{"repair-plugin:mujoco-v1",
                                                        "plugin:other-v1"},
        "A damaged add-on goes to the helper's repair, the others to install");
}

// Add-ons that go together are uninstalled in the plan's order; the first
// failure ends it and the message says, by name, what did not finish and what
// is still installed.
void TestInstallerUninstallsTogether() {
  cyxwiz::BackendPackInstallerPlan plan;
  plan.remove_pack_ids = {"world-editor-v1", "robot-worlds-v1"};
  plan.remove_names = {{"world-editor-v1", "World Editor"},
                       {"robot-worlds-v1", "Robot Worlds"}};
  RecordingInstallerPlatform platform;
  const auto done = cyxwiz::installer::ExecuteInstallerPlan(platform, plan);
  Check(done.succeeded &&
            platform.calls == std::vector<std::string>{"remove:world-editor-v1",
                                                       "remove:robot-worlds-v1"} &&
            done.message == "world-editor-v1 completed\n"
                            "robot-worlds-v1 completed",
        "Both are uninstalled, the needing add-on first");

  RecordingInstallerPlatform first;
  first.failing_id = "world-editor-v1";
  const auto neither = cyxwiz::installer::ExecuteInstallerPlan(first, plan);
  Check(!neither.succeeded &&
            first.calls == std::vector<std::string>{"remove:world-editor-v1"} &&
            neither.message ==
                "world-editor-v1 failed\nThe removal of World Editor did not "
                "finish. Still installed: Robot Worlds.",
        "The first failure stops the rest: " + neither.message);

  RecordingInstallerPlatform second;
  second.failing_id = "robot-worlds-v1";
  const auto one_left = cyxwiz::installer::ExecuteInstallerPlan(second, plan);
  Check(!one_left.succeeded &&
            one_left.message ==
                "world-editor-v1 completed\nrobot-worlds-v1 failed\nThe "
                "removal of Robot Worlds did not finish.",
        "The last one is not called installed: " + one_left.message);

  plan.remove_pack_ids = {"robot-worlds-v1"};
  RecordingInstallerPlatform lone;
  lone.failing_id = "robot-worlds-v1";
  Check(cyxwiz::installer::ExecuteInstallerPlan(lone, plan).message ==
            "robot-worlds-v1 failed",
        "One pack alone keeps its message");
}

// The one of an add-on's packs that its card shows: the update, the installed
// one, one that can be installed, a deliverable one, any; the first listed of
// two alike. The records are named by that order.
void TestOfferedAddOnPack() {
  std::vector<cyxwiz::BackendPackManagerRecord> packs(5);
  for (std::size_t index = 0; index < packs.size(); ++index) {
    packs[index].pack_kind = cyxwiz::BackendPackRecordKind::Plugin;
    packs[index].plugin_id = "com.example.z-worlds";
    packs[index].pack_id = std::to_string(index);
    packs[index].delivery_metadata_available = index < 4;
  }
  packs[0].update_available = packs[0].installed = true;
  packs[1].installed = packs[1].active = true;
  packs[2].catalog_support = cyxwiz::BackendPackCatalogSupport::Supported;
  packs[2].compatibility.emplace();
  packs[2].compatibility->eligibility =
      cyxwiz::runtime::BackendPackEligibility::Compatible;
  packs[2].compatibility->install_recommendation = cyxwiz::runtime::
      BackendPackInstallRecommendation::AvailableAfterVerification;
  do {
    std::vector<cyxwiz::BackendPackManagerRecord> listed;
    for (const auto &pack : packs) {
      listed.push_back(pack);
      const auto first = std::min_element(
          listed.begin(), listed.end(), [](const auto &left, const auto &right) {
            return left.pack_id < right.pack_id;
          });
      const auto *offered =
          cyxwiz::OfferedAddOnPack(listed, "com.example.z-worlds");
      Check(offered == &*first, "Offered: pack " + offered->pack_id +
                                    " instead of " + first->pack_id);
      auto twice = listed;
      twice.insert(twice.end(), listed.begin(), listed.end());
      Check(cyxwiz::OfferedAddOnPack(twice, "com.example.z-worlds") ==
                &twice[static_cast<std::size_t>(first - listed.begin())],
            "Of two alike the first listed is offered");
    }
  } while (std::next_permutation(packs.begin(), packs.end(),
                                 [](const auto &left, const auto &right) {
                                   return left.pack_id < right.pack_id;
                                 }));
  auto elsewhere = packs;
  for (auto &pack : elsewhere)
    pack.installed_for_other_base = true;
  Check(cyxwiz::OfferedAddOnPack(elsewhere, "com.example.z-worlds") ==
                nullptr &&
            cyxwiz::OfferedAddOnPack(packs, "com.example.other") == nullptr,
        "Packs for another base, or of another add-on, are no offers");
}

// The plan installs a needed add-on before the one that needs it, and stops
// before the second when the first fails.
void TestPlanInstallsByNeed() {
  const auto add_on = [](const std::string &name,
                         std::vector<std::string> needs) {
    cyxwiz::BackendPackManagerRecord record;
    record.pack_kind = cyxwiz::BackendPackRecordKind::Plugin;
    record.plugin_id = "com.example." + name;
    record.pack_id = name + "-v1";
    record.plugin_requires = std::move(needs);
    record.catalog_support = cyxwiz::BackendPackCatalogSupport::Supported;
    record.delivery_metadata_available = true;
    record.download_size_bytes = 10;
    record.compatibility.emplace();
    record.compatibility->eligibility =
        cyxwiz::runtime::BackendPackEligibility::Compatible;
    record.compatibility->install_recommendation = cyxwiz::runtime::
        BackendPackInstallRecommendation::AvailableAfterVerification;
    return record;
  };
  // The list is in no helpful order, and neither are the pack ids
  std::vector records{add_on("a-tools", {"com.example.m-editor"}),
                      add_on("b-alone", {}),
                      add_on("m-editor", {"com.example.z-worlds"}),
                      add_on("z-worlds", {})};
  cyxwiz::BackendPackInstallerSelection selection;
  selection.valid = true;
  selection.pack_ids = {"a-tools-v1", "b-alone-v1"};
  const std::vector<std::string> expected{"b-alone-v1", "z-worlds-v1",
                                          "m-editor-v1", "a-tools-v1"};
  const auto plan = cyxwiz::BuildBackendPackInstallerPlan(selection, records);
  Check(plan.valid && plan.plugin_pack_ids == expected &&
            plan.download_size_bytes == 40 &&
            plan.needed_plugin_packs.size() == 2 &&
            plan.needed_plugin_packs.at("z-worlds-v1") ==
                std::vector<std::string>{"com.example.a-tools"},
        "Needed add-ons come first, the rest by pack id: " + plan.message);
  std::reverse(records.begin(), records.end());
  std::reverse(selection.pack_ids.begin(), selection.pack_ids.end());
  Check(cyxwiz::BuildBackendPackInstallerPlan(selection, records)
                .plugin_pack_ids == expected,
        "The order does not follow the list");

  // A fresh installation takes them in the same order, after the base
  auto fresh = records;
  for (auto &record : fresh)
    record.companion_base_id = "base-v1";
  cyxwiz::BackendPackManagerRecord base;
  base.backend = "cpu";
  base.pack_id = "base-v1";
  base.catalog_support = cyxwiz::BackendPackCatalogSupport::Supported;
  base.delivery_metadata_available = true;
  base.download_size_bytes = 1000;
  base.compatibility = records.front().compatibility;
  fresh.push_back(base);
  const auto fresh_plan = cyxwiz::BuildBackendPackInstallerPlan(
      selection, fresh, cyxwiz::CyxWizInstallerMode::FreshInstall);
  Check(fresh_plan.valid && fresh_plan.install_base &&
            fresh_plan.plugin_pack_ids == expected &&
            fresh_plan.needed_plugin_packs == plan.needed_plugin_packs &&
            fresh_plan.download_size_bytes == 1040 &&
            fresh_plan.message ==
                "Install the required CyxWiz Engine/CPU base and 4 add-ons; "
                "every compute route requires local verification",
        "A fresh installation installs the needed add-ons too: " +
            fresh_plan.message);
  RecordingInstallerPlatform platform;
  Check(cyxwiz::installer::ExecuteInstallerPlan(platform, fresh_plan)
                .succeeded &&
            platform.calls ==
                std::vector<std::string>{"base:base-v1", "plugin:b-alone-v1",
                                         "plugin:z-worlds-v1",
                                         "plugin:m-editor-v1",
                                         "plugin:a-tools-v1"},
        "The base goes first");

  // A needed add-on the plan would refuse blocks the need with its own reason:
  // one that is damaged while the update policy keeps the installed version
  using Disposition = cyxwiz::runtime::BackendPackUpdateDisposition;
  for (const auto disposition :
       {Disposition::SamePackage, Disposition::Upgrade, Disposition::Downgrade,
        Disposition::Ambiguous, Disposition::Unknown}) {
    auto damaged = records;
    for (auto &record : damaged) {
      if (record.pack_id != "z-worlds-v1")
        continue;
      record.installed = true;
      record.installed_pack_id = "z-worlds-v0";
      record.update_available = disposition == Disposition::Upgrade;
      record.update_decision = cyxwiz::runtime::BackendPackUpdateDecision{
          disposition, "The update policy's words"};
      record.files_checked = true;
      record.files_error = "No trusted signature";
      Check(cyxwiz::CanPlanInstallPack(record) ==
                (disposition == Disposition::SamePackage ||
                 disposition == Disposition::Upgrade),
            "Only the same package or an upgrade is installed over another");
    }
    const auto needs = cyxwiz::ResolveAddOnNeeds(damaged, damaged.back());
    const auto repair = cyxwiz::BuildBackendPackInstallerPlan(selection, damaged);
    Check(needs.blocked.empty() == repair.valid,
          "The walk of the needs and the plan agree: " + repair.message);
    const bool refused = disposition != Disposition::SamePackage &&
                         disposition != Disposition::Upgrade;
    Check(repair.valid != refused &&
              (!refused ||
               repair.message.ends_with("com.example.z-worlds add-on, which is "
                                        "damaged and cannot be repaired now.")),
          "The plan names the need, not the update policy: " + repair.message);
    // Ticked itself, it is refused in the policy's words
    cyxwiz::BackendPackInstallerSelection itself;
    itself.valid = true;
    itself.pack_ids = {"z-worlds-v1"};
    const auto update = cyxwiz::BuildBackendPackInstallerPlan(itself, damaged);
    Check(update.valid != refused &&
              (update.message == "The update policy's words") == refused,
          "A ticked pack that the update policy refuses: " + update.message);
  }

  RecordingInstallerPlatform failing;
  failing.failing_id = "z-worlds-v1";
  const auto failed = cyxwiz::installer::ExecuteInstallerPlan(failing, plan);
  Check(!failed.succeeded &&
            failing.calls == std::vector<std::string>{"plugin:b-alone-v1",
                                                      "plugin:z-worlds-v1"},
        "An add-on is not installed when the one it needs failed");
}

// An installed add-on is damaged when its check found a file that differs.
// (The repair plan is tested on real catalog records in
// test_addon_pack_presentation.)
void TestDamagedAddOnRecord() {
  cyxwiz::BackendPackManagerRecord addon;
  addon.pack_kind = cyxwiz::BackendPackRecordKind::Plugin;
  addon.plugin_id = "com.cyxwiz.simulation.mujoco";
  addon.pack_id = "mujoco-v1";
  addon.installed_pack_id = "mujoco-v1";
  addon.companion_base_id = "base-v1";
  addon.download_size_bytes = 3355443;
  addon.installed = true;
  addon.active = true;
  addon.catalog_support = cyxwiz::BackendPackCatalogSupport::Supported;
  addon.delivery_metadata_available = true;
  addon.update_decision = cyxwiz::runtime::BackendPackUpdateDecision{
      cyxwiz::runtime::BackendPackUpdateDisposition::SamePackage, "Already installed"};
  addon.files_checked = true;

  Check(!cyxwiz::IsDamagedAddOn(addon), "An add-on whose files match is not damaged");
  addon.files_error = "No trusted signature";
  Check(cyxwiz::IsDamagedAddOn(addon), "An add-on whose signed record fails is damaged");
  addon.files_error.clear();
  addon.file_issues = {{"bin/mujoco.dll", cyxwiz::plugin::PackFileProblem::ContentDiffers}};
  Check(cyxwiz::IsDamagedAddOn(addon), "An add-on with a changed file is damaged");
  addon.files_checked = false;
  Check(!cyxwiz::IsDamagedAddOn(addon), "An add-on not checked is not called damaged");
  addon.files_checked = true;
  addon.installed_for_other_base = true;
  Check(!cyxwiz::IsDamagedAddOn(addon),
        "An add-on installed for another base is not called damaged (it needs a reinstall)");

  // The repair plan names the add-on: by its pack's own name, by this
  // release's wording for an older pack, by its plugin id for any other.
  addon.installed_for_other_base = false;
  addon.compatibility =
      Pack("mujoco-v1", cyxwiz::BackendPackCatalogSupport::Supported).compatibility;
  cyxwiz::BackendPackManagerRecord base;
  base.backend = "cpu";
  base.pack_id = "base-v1";
  base.installed = true;
  base.active = true;
  base.installed_pack_id = "base-v1";
  base.catalog_support = cyxwiz::BackendPackCatalogSupport::Supported;
  base.delivery_metadata_available = true;
  const auto repair_message = [&](const cyxwiz::BackendPackManagerRecord& record) {
    const auto records = std::vector{base, record};
    const auto selection = cyxwiz::ResolveBackendPackInstallerSelection(
        cyxwiz::BackendPackInstallChoice::Custom, records, {record.pack_id});
    return cyxwiz::BuildBackendPackInstallerPlan(
               selection, records, cyxwiz::CyxWizInstallerMode::Maintenance)
        .message;
  };
  const std::string tail =
      " add-on from its signed package; the CPU Engine and compute packs are unchanged";
  Check(repair_message(addon) == "Repair the Simulation (MuJoCo)" + tail,
        "An older pack is named by this release's wording: " + repair_message(addon));
  auto named = addon;
  named.plugin_id = "org.example.fluid-lab";
  named.plugin_name = "Fluid Lab";
  Check(repair_message(named) == "Repair the Fluid Lab" + tail,
        "A pack is named by its own name: " + repair_message(named));
  named.plugin_name.clear();
  Check(repair_message(named) == "Repair the org.example.fluid-lab" + tail,
        "An older pack of another plugin is named by its id: " + repair_message(named));
}

} // namespace

// A base update keeps the installed add-ons: the new base's pack of each is
// queued with it; one with no such pack is named in a warning.
void TestMaintenanceBaseUpdateKeepsAddOns() {
  cyxwiz::BackendPackManagerRecord base;
  base.backend = "cpu";
  base.pack_id = "base-v2";
  base.installed = true;
  base.installed_pack_id = "base-v1";
  base.update_available = true;
  base.catalog_support = cyxwiz::BackendPackCatalogSupport::Supported;
  base.delivery_metadata_available = true;
  base.download_size_bytes = 1000;

  // The installed add-on as the adapter lists it: every catalog pack of the
  // plugin carries the installed pack.
  cyxwiz::BackendPackManagerRecord old_add_on;
  old_add_on.pack_kind = cyxwiz::BackendPackRecordKind::Plugin;
  old_add_on.plugin_id = "com.example.sim";
  old_add_on.pack_id = "sim-v1";
  old_add_on.companion_base_id = "base-v1";
  old_add_on.installed = true;
  old_add_on.active = true;
  old_add_on.installed_pack_id = "sim-v1";
  old_add_on.catalog_support = cyxwiz::BackendPackCatalogSupport::Supported;
  old_add_on.delivery_metadata_available = true;
  auto new_add_on = old_add_on;
  new_add_on.pack_id = "sim-v2";
  new_add_on.companion_base_id = "base-v2";
  new_add_on.active = false;
  new_add_on.download_size_bytes = 300;

  cyxwiz::BackendPackInstallerSelection selection;
  selection.valid = true;
  const auto kept = cyxwiz::BuildBackendPackInstallerPlan(
      selection, std::vector{base, old_add_on, new_add_on},
      cyxwiz::CyxWizInstallerMode::Maintenance);
  Check(kept.valid && kept.update_base &&
            kept.plugin_pack_ids == std::vector<std::string>{"sim-v2"} &&
            kept.download_size_bytes == 1300,
        "A base update queues the new base's pack of an installed add-on");
  Check(kept.message ==
            "Update the signed CyxWiz Engine/CPU base and 1 add-on; the new base activates "
            "CPU-only before optional packs. 1 installed add-on is reinstalled for the new "
            "base, so you keep it",
        "The plan says the add-on is kept: " + kept.message);
  Check(kept.warning.empty(), "Nothing is lost when every add-on is kept");

  // The lookups the add-on cards share with the plan.
  const std::vector lookups{base, old_add_on, new_add_on};
  Check(cyxwiz::FindBaseUpdate(lookups, cyxwiz::CyxWizInstallerMode::Maintenance) ==
            &lookups[0],
        "The deliverable CPU base update is found");
  Check(cyxwiz::FindBaseUpdate(lookups, cyxwiz::CyxWizInstallerMode::RecoveryRequired) ==
                nullptr &&
            cyxwiz::FindBaseUpdate(lookups, cyxwiz::CyxWizInstallerMode::FreshInstall) ==
                nullptr,
        "Recovery and a fresh install apply no base update, as the plan");
  Check(cyxwiz::FindAddOnPackForBase(lookups, "com.example.sim", "base-v2") == &lookups[2] &&
            cyxwiz::FindAddOnPackForBase(lookups, "com.example.sim", "base-v1") == &lookups[1] &&
            cyxwiz::FindAddOnPackForBase(lookups, "com.example.sim", "base-v3") == nullptr &&
            cyxwiz::FindAddOnPackForBase(lookups, "com.example.other", "base-v2") == nullptr &&
            cyxwiz::FindAddOnPackForBase(lookups, "com.example.sim", "") == nullptr,
        "An add-on's pack is found by plugin id and the base it is built for");
  auto second_update = base;
  second_update.pack_id = "base-v3";
  auto undeliverable = base;
  undeliverable.delivery_metadata_available = false;
  auto current = base;
  current.update_available = false;
  constexpr auto kMaintenance = cyxwiz::CyxWizInstallerMode::Maintenance;
  Check(cyxwiz::FindBaseUpdate(std::vector{base, second_update}, kMaintenance) == nullptr &&
            cyxwiz::FindBaseUpdate(std::vector{undeliverable}, kMaintenance) == nullptr &&
            cyxwiz::FindBaseUpdate(std::vector{current}, kMaintenance) == nullptr,
        "Two updates, an undeliverable one or none: no base update");

  auto diagnostic = new_add_on;
  diagnostic.catalog_support = cyxwiz::BackendPackCatalogSupport::Diagnostic;
  for (const auto &records :
       {std::vector{base, old_add_on}, std::vector{base, old_add_on, diagnostic}}) {
    const auto lost = cyxwiz::BuildBackendPackInstallerPlan(
        selection, records, cyxwiz::CyxWizInstallerMode::Maintenance);
    Check(lost.valid && lost.update_base && lost.plugin_pack_ids.empty() &&
              lost.download_size_bytes == 1000,
          "No supported pack for the new base: nothing is queued");
    Check(lost.message ==
              "Update the signed CyxWiz Engine/CPU base; the new base activates CPU-only "
              "before optional packs",
          "The plan message leaves the loss to the warning: " + lost.message);
    Check(lost.warning ==
              "1 installed add-on has no version for the new CPU Engine yet. The Engine stops "
              "loading it until one is published; you can uninstall it under Add-ons.",
          "The plan warns that the add-on stops loading: " + lost.warning);
  }

  // Without a base update, installed add-ons are left as they are.
  base.update_available = false;
  const auto unchanged = cyxwiz::BuildBackendPackInstallerPlan(
      selection, std::vector{base, old_add_on, new_add_on},
      cyxwiz::CyxWizInstallerMode::Maintenance);
  Check(unchanged.valid && !unchanged.update_base && unchanged.plugin_pack_ids.empty() &&
            unchanged.warning.empty(),
        "Add-ons are queued only with a base update");
}

void TestBackendPackCatalogSummary() {
  cyxwiz::BackendPackManagerRecord cpu;
  cpu.backend = "cpu";
  const auto opencl =
      Pack("opencl-v1", cyxwiz::BackendPackCatalogSupport::Supported);
  cyxwiz::BackendPackManagerRecord add_on;
  add_on.pack_kind = cyxwiz::BackendPackRecordKind::Plugin;
  Check(cyxwiz::BackendPackCatalogSummary("c1", {cpu, opencl, opencl}) ==
            "Signed catalog c1 verified; 2 optional pack(s) for this computer.",
        "A compute-only catalog keeps its sentence");
  Check(cyxwiz::BackendPackCatalogSummary("c1", {cpu, opencl, add_on}) ==
            "Signed catalog c1 verified; 1 optional pack(s) and 1 add-on for this computer.",
        "One add-on is named in the singular");
  Check(cyxwiz::BackendPackCatalogSummary("c1", {cpu, add_on, add_on}) ==
            "Signed catalog c1 verified; 0 optional pack(s) and 2 add-ons for this computer.",
        "Several add-ons are named in the plural");
}

int main(int argc, char** argv) {
  if (argc == 4 && std::string(argv[1]) == "--catalog-root")
    return RunBackendPackCatalogAcceptance(argv[2], argv[3], nullptr, nullptr);
  if (argc == 7 && std::string(argv[1]) == "--catalog-root" &&
      std::string(argv[4]) == "--extract")
    return RunBackendPackCatalogAcceptance(argv[2], argv[3], argv[5], argv[6]);
  if (argc != 1) return 2;
  TestInstallerChoices();
  TestActionPolicy();
  TestInstallerPlan();
  TestFreshInstallerPlan();
  TestMaintenanceBaseUpdatePlan();
  TestMaintenanceBaseUpdateKeepsAddOns();
  TestBackendPackCatalogSummary();
  TestPackPlatformIdentity();
  TestCatalogAdapter();
  TestMultiTargetCpuCatalogPlan();
  TestDisplayFormatting();
  TestInstallLocation();
  TestOptionalPacksForThisComputer();
  TestInstallerProgressChannel();
  TestInstallerTransactionJournal();
  TestInstallerCudaPrerequisite();
  TestInstallerPackPresentation();
  TestInstallerPlanExecution();
  TestInstallerBaseUpdateExecution();
  TestInstallerAddOnExecution();
  TestInstallerUninstallsTogether();
  TestOfferedAddOnPack();
  TestPlanInstallsByNeed();
  TestDamagedAddOnRecord();
  std::cout << "Backend pack manager model tests passed\n";
  return 0;
}
