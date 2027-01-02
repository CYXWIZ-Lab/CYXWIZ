#include "addon_pack_presentation.h"
#include "join_words.h"

#include <algorithm>
#include <cctype>
#include <string_view>

namespace cyxwiz {
namespace {

// Third-party components named in a pack's signed licence list, in words and
// in this order. "<component>-third-party" is the notice file of what the
// component itself carries, so it belongs to the same words.
struct LicencePhrase {
    std::string_view component;
    std::string_view phrase;
};

constexpr LicencePhrase kLicencePhrases[] = {
    {"godot", "Godot Engine (MIT licence)"},
    {"mujoco", "MuJoCo by Google DeepMind (Apache-2.0 licence)"},
    {"gymnasium", "Gymnasium task models (MIT licence)"},
};
constexpr std::string_view kThirdPartyNotice = "-third-party";

// The pack's own licence and notice files (package_release.py): no third
// party, so they stay in Details.
constexpr std::string_view kOwnLicences[] = {"cyxwiz-package", "plugin-license"};

std::string Join(const std::vector<std::string>& values,
                 std::string_view separator) {
    std::string result;
    for (const auto& value : values) {
        if (!result.empty()) result += separator;
        result += value;
    }
    return result;
}

bool IsNamedLicence(const std::string& licence) {
    if (std::find(std::begin(kOwnLicences), std::end(kOwnLicences), licence) !=
        std::end(kOwnLicences)) {
        return true;
    }
    std::string_view component = licence;
    if (component.ends_with(kThirdPartyNotice)) {
        component.remove_suffix(kThirdPartyNotice.size());
    }
    return std::any_of(
        std::begin(kLicencePhrases), std::end(kLicencePhrases),
        [&](const auto& phrase) { return phrase.component == component; });
}

// The third parties in a pack: the known ones in words, the others counted,
// up to three of them by the name the signed list gives them.
std::string LicenceLine(const std::vector<std::string>& licences) {
    if (licences.empty()) return {};
    std::vector<std::string> parts;
    for (const auto& phrase : kLicencePhrases) {
        if (std::find(licences.begin(), licences.end(), phrase.component) !=
            licences.end()) {
            parts.emplace_back(phrase.phrase);
        }
    }
    std::vector<std::string> others;
    for (const auto& licence : licences) {
        if (!IsNamedLicence(licence) &&
            std::find(others.begin(), others.end(), licence) == others.end()) {
            others.push_back(licence);
        }
    }
    if (others.empty()) {
        return parts.empty() ? "Its licence files come with the add-on."
                             : "Includes " + JoinWords(parts) + ".";
    }
    constexpr std::size_t kNamed = 3;
    const std::size_t count = others.size();
    if (count > kNamed) {
        others.resize(kNamed);
        others.emplace_back("...");
    }
    parts.push_back(std::to_string(count) +
                    (!parts.empty() ? " more"
                     : count == 1   ? " third-party component"
                                    : " third-party components") +
                    " (" + Join(others, ", ") + ")");
    return "Includes " + JoinWords(parts) +
           ". All licence files come with the add-on.";
}

bool IsAddOn(const BackendPackManagerRecord& record) {
    return record.pack_kind == BackendPackRecordKind::Plugin;
}

// Add-ons by plugin id, as every screen names them.
std::vector<std::string> Titles(
    const std::vector<BackendPackManagerRecord>& records,
    const std::vector<std::string>& plugin_ids) {
    std::vector<std::string> titles;
    for (const auto& plugin_id : plugin_ids) {
        titles.push_back(AddOnWordsFor(records, plugin_id).title);
    }
    return titles;
}

// "A needs X", "A and B need X".
std::string NeedWords(const std::vector<std::string>& needing,
                      const std::string& needed) {
    return JoinWords(needing) + (needing.size() == 1 ? " needs " : " need ") +
           needed;
}

// A reason that ResolveAddOnNeeds gives without its subject, as a sentence of
// its own on the add-on's card.
std::string BlockedSentence(std::string blocked) {
    blocked.front() = static_cast<char>(
        std::toupper(static_cast<unsigned char>(blocked.front())));
    return blocked + ".";
}

// " (needed by A)": why an add-on nobody ticked is in the list.
std::string NeededBy(const std::vector<BackendPackManagerRecord>& records,
                     const std::vector<std::string>& plugin_ids) {
    return " (needed by " + JoinWords(Titles(records, plugin_ids)) + ")";
}

const BackendPackManagerRecord& InstalledAddOn(
    const std::vector<BackendPackManagerRecord>& records,
    const std::string& installed_pack_id) {
    return *std::find_if(records.begin(), records.end(), [&](const auto& record) {
        return IsAddOn(record) && record.installed &&
               record.installed_pack_id == installed_pack_id;
    });
}

std::string AllOf(std::size_t count) {
    return count == 2 ? std::string("both") : "all " + std::to_string(count);
}

// "World Editor needs Robot Worlds, so both are uninstalled". together is
// PacksUninstalledWith's: the add-on asked for is the last one.
std::string UninstallTogether(
    const std::vector<BackendPackManagerRecord>& records,
    const std::vector<std::string>& together) {
    std::vector<std::string> needing;
    for (const auto& pack_id : together) {
        if (pack_id != together.back()) {
            needing.push_back(InstalledAddOn(records, pack_id).plugin_id);
        }
    }
    const auto& needed = InstalledAddOn(records, together.back());
    return NeedWords(Titles(records, needing),
                     AddOnWordsFor(records, needed.plugin_id).title) +
           ", so " + AllOf(together.size()) + " are uninstalled";
}

// One of the add-ons that go together, with what it needs of the others.
PackRemovalSubject RemovedAddOn(
    const std::vector<BackendPackManagerRecord>& records,
    const std::vector<std::string>& together, const std::string& pack_id) {
    const auto& record = InstalledAddOn(records, pack_id);
    PackRemovalSubject subject{AddOnWordsFor(records, record.plugin_id).title, {}};
    if (pack_id == together.back()) return subject;
    std::vector<std::string> needed;
    for (const auto& other : together) {
        const auto& plugin_id = InstalledAddOn(records, other).plugin_id;
        if (std::find(record.installed_requires.begin(),
                      record.installed_requires.end(),
                      plugin_id) != record.installed_requires.end()) {
            needed.push_back(plugin_id);
        }
    }
    subject.needs = "(needs " + JoinWords(Titles(records, needed)) + ")";
    return subject;
}

void AddDetail(std::vector<AddOnDetail>& details, std::string key,
               std::string value) {
    if (!value.empty()) details.emplace_back(std::move(key), std::move(value));
}

// Version, size and what it needs: the Engine (this release, or the CPU
// Engine update the plan installs with it), then the add-ons by name.
std::string Facts(const BackendPackManagerRecord& record, bool for_base_update,
                  const std::vector<BackendPackManagerRecord>& records) {
    std::string facts = "Version " + (record.package_version.empty()
                                          ? std::string("unavailable")
                                          : record.package_version);
    if (record.download_size_bytes > 0) {
        facts += "  |  " + FormatBackendPackByteSize(record.download_size_bytes);
    }
    std::vector<std::string> required;
    if (!record.companion_base_id.empty()) {
        required.emplace_back(for_base_update ? "the CPU Engine update"
                                              : "CPU Engine (this release)");
    }
    for (auto& title : Titles(records, record.plugin_requires)) {
        required.push_back(std::move(title));
    }
    if (!required.empty()) facts += "  |  Requires: " + Join(required, ", ");
    return facts;
}

// The installed add-on against the catalog's pack, in add-on words (the
// update policy's own messages speak of backend packs).
std::string AddOnUpdateWords(const BackendPackManagerRecord& record) {
    if (!record.update_decision) return {};
    using Disposition = runtime::BackendPackUpdateDisposition;
    switch (record.update_decision->disposition) {
        case Disposition::SamePackage:
            return "This version is installed.";
        case Disposition::Upgrade:
            return "A newer signed version is available.";
        case Disposition::Downgrade:
            return "The catalog offers an older version, so the installed "
                   "version stays.";
        case Disposition::Ambiguous:
        case Disposition::Unknown:
            break;
    }
    if (IsBuiltForAnotherEngine(record)) {
        return "The catalog's version is built for a different CyxWiz Engine "
               "release, so the installed version stays until the CPU Engine "
               "is updated.";
    }
    return "The catalog's version cannot be compared safely with the "
           "installed one, so the installed version stays.";
}

constexpr const char* kInstalledReason =
    "Installed. Use Uninstall add-on to remove it.";

void Status(AddOnCardView& card, AddOnCardStatus status, std::string text,
            InstallerPackPresentationTone tone) {
    card.status = status;
    card.status_text = std::move(text);
    card.tone = tone;
}

// An add-on installed for another CPU base: the Engine no longer loads it.
// The card offers this base's pack when the catalog has a deliverable one,
// and always Uninstall add-on for the old pack.
void BuildReinstallCard(AddOnCardView& card,
                        const BackendPackManagerRecord& record,
                        const BackendPackManagerRecord& stale, bool picked) {
    card.can_uninstall = true;
    card.checked = false;
    card.can_select = false;
    card.can_install = false;
    card.action_hint.clear();
    const bool own_record = &record == &stale;
    if (!own_record) {
        AddDetail(card.details, "Installed for CPU Engine",
                  stale.companion_base_id);
    }
    const bool reinstallable = !own_record &&
                               IsBackendPackSelectableForInstaller(record) &&
                               !IsBuiltForAnotherEngine(record);
    if (!reinstallable) {
        Status(card, AddOnCardStatus::NeedsReinstall, "Needs reinstall",
               InstallerPackPresentationTone::Warning);
        card.pack_id.clear();
        card.facts.clear();
        card.explanation =
            "Installed for another CyxWiz Engine release, so the Engine no "
            "longer loads it. No version for this release is published yet; "
            "Uninstall add-on removes its files.";
        return;
    }
    Status(card, AddOnCardStatus::NeedsReinstall,
           picked ? "Reinstall selected" : "Needs reinstall",
           picked ? InstallerPackPresentationTone::Accent
                  : InstallerPackPresentationTone::Warning);
    card.explanation =
        picked ? "Installed for another CyxWiz Engine release, so the Engine "
                 "no longer loads it. The version for this release installs "
                 "with the other changes."
               : "Installed for another CyxWiz Engine release, so the Engine "
                 "no longer loads it. Select it to install the version for "
                 "this release.";
    card.checked = picked;
    card.can_select = true;
    card.can_install = true;
}

// An installed add-on the CPU base update reinstalls (the catalog has its
// pack for the new base). In the Installer it goes with the plan's update,
// nothing to tick; the Engine only says the update is available.
void BuildBaseUpdateCard(AddOnCardView& card, AddOnCardContext context) {
    if (context == AddOnCardContext::Installer) {
        Status(card, AddOnCardStatus::WithEngineUpdate,
               "Comes with the Engine update",
               InstallerPackPresentationTone::Accent);
        card.explanation =
            "Reinstalled for the new CPU Engine with this update.";
    } else {
        Status(card, AddOnCardStatus::WithEngineUpdate,
               "CPU Engine update available",
               InstallerPackPresentationTone::Accent);
        card.explanation =
            "A CPU Engine update is available. The CyxWiz Installer "
            "reinstalls this add-on with it.";
    }
    card.checked = true;
    card.can_select = false;
    card.can_install = false;
    card.can_uninstall = true;
}

// An add-on that is not installed, which the CPU base update brings along
// because an installed one needs it from the new base on.
void BuildNeededByBaseUpdateCard(AddOnCardView& card, AddOnCardContext context,
                                 const std::vector<std::string>& needing) {
    const std::string who =
        JoinWords(needing) + (needing.size() == 1 ? " needs it." : " need it.");
    if (context == AddOnCardContext::Installer) {
        Status(card, AddOnCardStatus::WithEngineUpdate,
               "Comes with the Engine update",
               InstallerPackPresentationTone::Accent);
        card.explanation = "Installed with the CPU Engine update because " + who;
    } else {
        Status(card, AddOnCardStatus::WithEngineUpdate,
               "CPU Engine update available",
               InstallerPackPresentationTone::Accent);
        card.explanation =
            "A CPU Engine update is available. The CyxWiz Installer installs "
            "this add-on with it, because " + who;
    }
    card.checked = true;
}

// An add-on not installed while a CPU base update is pending: the plan
// installs add-ons for the new base only after the update, so the card is
// locked. published: the catalog has its pack for the new base.
void BuildAfterBaseUpdateCard(AddOnCardView& card, AddOnCardContext context,
                              bool published) {
    Status(card, AddOnCardStatus::AfterEngineUpdate, "After the Engine update",
           InstallerPackPresentationTone::Neutral);
    if (!published) card.facts.clear();
    if (context == AddOnCardContext::Installer) {
        card.explanation =
            published ? "This add-on can be added after the CPU Engine "
                        "update. Install the update first, then open the "
                        "installer again to add it."
                      : "This add-on can be added after the CPU Engine "
                        "update, once a version for the new Engine is "
                        "published.";
    } else {
        card.explanation =
            published ? "A CPU Engine update is available. This add-on can "
                        "be added after it: update the CPU Engine in the "
                        "CyxWiz Installer first."
                      : "A CPU Engine update is available. This add-on can "
                        "be added after it, once a version for the new "
                        "Engine is published.";
    }
    card.checked = false;
    card.can_select = false;
    card.can_install = false;
}

// Why a damaged add-on is not loaded: the file that differs (a path keeps
// its spelling), or its signed record.
std::string DamageReason(const BackendPackManagerRecord& record) {
    return record.file_issues.empty()
        ? std::string("Its signed package record could not be verified")
        : plugin::PackRefusalReason(record.file_issues);
}

// "1 of 15 differs: bin\mujoco.dll"
std::string DamagedFiles(const BackendPackManagerRecord& record) {
    if (record.file_issues.empty()) return {};
    std::size_t differing = 0;
    std::string names;
    for (const auto& issue : record.file_issues) {
        if (issue.problem != plugin::PackFileProblem::NotListed) ++differing;
        names += (names.empty() ? "" : ", ") + plugin::PackDisplayPath(issue.path);
    }
    const std::size_t unlisted = record.file_issues.size() - differing;
    std::string text;
    if (differing > 0) {
        text = std::to_string(differing) + " of " + std::to_string(record.files_listed) +
               (differing == 1 ? " differs" : " differ");
    }
    if (unlisted > 0) {
        text += (text.empty() ? "" : ", ") + std::to_string(unlisted) +
                " not in the signed list";
    }
    return text + ": " + names;
}

// What a damaged add-on's card says; that a repair puts it right only when
// one can be made now.
std::string DamagedExplanation(const BackendPackManagerRecord& record,
                               bool can_repair, AddOnCardContext context) {
    const std::string reason = DamageReason(record);
    if (context == AddOnCardContext::Installer) {
        return reason + ", so the Engine does not load this add-on." +
               (can_repair ? " Review & repair puts the signed files back." : "");
    }
    return reason + ", so the Engine does not load it." +
           (can_repair ? " Repair puts the signed files back once the Engine is "
                         "closed; your graphs and projects are not touched."
                       : "");
}

// Why the catalog's pack cannot repair a damaged add-on. The record is active
// when that pack has the installed one's id.
std::string NoRepairReason(const BackendPackManagerRecord& record) {
    if (record.update_available) {
        return "The catalog has a newer version, but it cannot be installed "
               "now, so this add-on cannot be repaired.";
    }
    if (!IsUpdateRefused(record)) {
        return "Repair needs its signed pack in the catalog; it is not offered "
               "now.";
    }
    const std::string needed =
        "Repair needs the signed pack it was installed from";
    return record.active ? needed + "; the catalog has another one now."
                         : needed + ". " + AddOnUpdateWords(record);
}

// An installed add-on whose files differ from its signed package: the
// Engine does not load it. Ticked (the Installer) it is repaired from its
// signed pack; the Engine's card opens the Installer with it ticked.
void BuildDamagedCard(AddOnCardView& card, const BackendPackManagerRecord& record,
                      bool picked, bool selectable, AddOnCardContext context) {
    Status(card, AddOnCardStatus::Damaged, picked ? "Repair selected" : "Damaged",
           picked ? InstallerPackPresentationTone::Accent
                  : InstallerPackPresentationTone::Danger);
    card.explanation = DamagedExplanation(record, selectable, context);
    card.checked = picked;
    card.can_select = selectable;
    card.can_repair = selectable;
    card.can_install = false;
    card.can_uninstall = true;
    if (!selectable) {
        // Under the Installer's box; the Engine's card has none
        (context == AddOnCardContext::Installer ? card.select_disabled_reason
                                                : card.action_hint) =
            NoRepairReason(record);
    }
}

void BuildInstalledCard(AddOnCardView& card) {
    Status(card, AddOnCardStatus::Installed, "Installed",
           InstallerPackPresentationTone::Success);
    card.explanation =
        "Loaded by the Engine at start. Turn it off for a while in "
        "Apps > Plugin Manager.";
    card.checked = true;
    card.select_disabled_reason = kInstalledReason;
    card.can_uninstall = true;
}

// What an add-on that can be ticked has to do with others: a need that cannot
// be met makes its box unavailable, a ticked add-on that needs it holds the
// box, and its own needs are installed with it. selected: its place in what
// the ticks install, or nullptr.
void ApplyNeeds(AddOnCardView& card, const BackendPackManagerRecord& record,
                const InstallerSelectedPack* selected,
                const std::vector<BackendPackManagerRecord>& records,
                AddOnCardContext context) {
    const auto needs = ResolveAddOnNeeds(records, record);
    if (!needs.blocked.empty()) {
        card.box_tooltip = BlockedSentence(needs.blocked);
        card.action_hint.clear();
        card.can_install = false;
        card.can_repair = false;
        card.can_select = false;
        if (card.status == AddOnCardStatus::Optional ||
            card.status == AddOnCardStatus::Selected) {
            Status(card, AddOnCardStatus::Unavailable, "Unavailable",
                   InstallerPackPresentationTone::Danger);
            card.explanation = card.box_tooltip;
            return;
        }
        if (card.status == AddOnCardStatus::NeedsReinstall) {
            card.explanation =
                "Installed for another CyxWiz Engine release, so the Engine no "
                "longer loads it.";
        }
        if (card.status == AddOnCardStatus::Damaged) {
            card.explanation = DamagedExplanation(record, false, context);
        }
        card.action_hint = card.box_tooltip;
        return;
    }
    if (selected && !selected->needed_by.empty()) {
        const auto needing = Titles(records, selected->needed_by);
        const std::string untick = "untick " + JoinWords(needing) + " first.";
        card.held = true;
        card.can_select = false;
        card.held_note = "Selected because " + JoinWords(needing) +
                         (needing.size() == 1 ? " needs" : " need") +
                         " it. To leave it out, " + untick;
        card.box_tooltip =
            NeedWords(needing, card.title) + ". U" + untick.substr(1);
    }
    if (needs.pack_ids.empty()) return;
    std::vector<std::string> plugin_ids;
    for (const auto& pack_id : needs.pack_ids) {
        const auto needed = std::find_if(
            records.begin(), records.end(), [&](const auto& candidate) {
                return IsAddOn(candidate) && candidate.pack_id == pack_id;
            });
        plugin_ids.push_back(needed->plugin_id);
    }
    const std::string names = JoinWords(Titles(records, plugin_ids));
    const std::string add_ons =
        names + (plugin_ids.size() == 1 ? " add-on" : " add-ons");
    card.needs_note =
        selected ? "Installs together with " + names + ", which it needs."
        : context == AddOnCardContext::Installer
            ? "Needs the " + add_ons + ": ticking this also selects " + names + "."
            : "Needs the " + add_ons + ": the CyxWiz Installer selects " + names +
                  " with it.";
}

// base_update: the CPU base update the plan applies (the Installer) or that
// is available (the Engine), or nullptr. selection: what the ticks install.
AddOnCardView BuildCard(const std::string& plugin_id,
                        const BackendPackManagerRecord* record,
                        const BackendPackManagerRecord* stale,
                        const BackendPackManagerRecord* base_update,
                        const std::vector<BackendPackManagerRecord>& records,
                        const EffectiveInstallerSelection& selection,
                        AddOnCardContext context) {
    AddOnCardView card;
    card.key = plugin_id;
    if (!record) record = stale;
    // The add-on's words, as every screen has them (AddOnWordsFor): not the
    // shown pack's own, so a card for an update or a CPU Engine update and
    // the plan beside it name the add-on alike.
    auto words = AddOnWordsFor(records, plugin_id);
    card.title = std::move(words.title);
    card.description = std::move(words.description);
    AddDetail(card.details, "Plugin", plugin_id);

    if (!record) {
        // No pack: only an add-on this release expects gets here.
        const auto* identity = FindAddOnIdentity(plugin_id);
        Status(card, AddOnCardStatus::NotPublished, "Not published",
               InstallerPackPresentationTone::Neutral);
        card.explanation =
            "No signed " +
            (identity ? std::string(identity->short_name) : card.title) +
            " add-on is published for this platform and release.";
        return card;
    }

    // The installed pack, and the add-on's pack for the new base of a CPU
    // base update: the card then shows that one. An installed add-on whose
    // needs the new base cannot meet is not reinstalled, as if it had none.
    const BackendPackManagerRecord* installed =
        stale ? stale : (record->installed ? record : nullptr);
    const BackendPackManagerRecord* next =
        base_update
            ? FindAddOnPackForBase(records, plugin_id, base_update->pack_id)
            : nullptr;
    AddOnNeeds next_needs;
    if (next && installed) {
        next_needs = ResolveAddOnNeeds(records, *next, base_update);
        if (!next_needs.blocked.empty()) next = nullptr;
    }
    if (next) record = next;
    if (installed) {
        const auto together =
            PacksUninstalledWith(records, installed->installed_pack_id);
        if (together.size() > 1) {
            card.uninstall_note = UninstallTogether(records, together) + ".";
        }
    }

    card.pack_id = record->pack_id;
    if (installed) card.installed_pack_id = installed->installed_pack_id;
    card.facts = Facts(*record, next != nullptr, records);
    card.licence = LicenceLine(record->licenses);
    card.error = record->delivery_metadata_error;
    AddDetail(card.details, "Pack", record->pack_id);
    if (installed && installed->installed_pack_id != record->pack_id) {
        AddDetail(card.details, "Installed pack", installed->installed_pack_id);
    }
    AddDetail(card.details, "Version", record->package_version);
    if (record->download_size_bytes > 0) {
        AddDetail(card.details, "Download size",
                  FormatBackendPackByteSize(record->download_size_bytes));
    }
    AddDetail(card.details, "Built for CPU Engine", record->companion_base_id);
    AddDetail(card.details, "Signed catalog",
              BackendPackCatalogSupportName(record->catalog_support));
    AddDetail(card.details, "Licence files", Join(record->licenses, ", "));
    if (!next && record->installed) {
        AddDetail(card.details, "Update", AddOnUpdateWords(*record));
    }
    AddDetail(card.details, "Signed metadata", record->delivery_metadata_error);
    if (installed && installed->files_check_pending) {
        card.files_note = "Checking its files against the signed package...";
        AddDetail(card.details, "Files", "Checking...");
    } else if (installed && !installed->files_check_note.empty()) {
        card.files_note = installed->files_check_note;
    }
    if (installed && installed->files_checked) {
        if (record->delivery_metadata_error.empty()) {
            AddDetail(card.details, "Signed metadata",
                      installed->files_error.empty() ? "Verified"
                                                     : installed->files_error);
        } else {
            AddDetail(card.details, "Installed metadata", installed->files_error);
        }
        if (installed->files_error.empty() || !installed->file_issues.empty()) {
            AddDetail(card.details, "Files",
                      installed->file_issues.empty()
                          ? std::to_string(installed->files_listed) +
                                " match the signed list"
                          : DamagedFiles(*installed));
        }
        AddDetail(card.details, "Checked",
                  installed->files_checked_at.empty()
                      ? std::string{}
                      : "at " + installed->files_checked_at);
    }

    if (next && installed) {
        BuildBaseUpdateCard(card, context);
        return card;
    }
    // The plan refuses an add-on for the old base during a base update.
    const auto* selected = selection.Find(record->pack_id);
    if (base_update && !installed) {
        if (next && selected && !selected->needed_by.empty()) {
            BuildNeededByBaseUpdateCard(card, context,
                                        Titles(records, selected->needed_by));
        } else {
            BuildAfterBaseUpdateCard(card, context, next != nullptr);
        }
        return card;
    }
    if (stale) {
        BuildReinstallCard(card, *record, *stale, selected != nullptr);
        if (!base_update && card.can_select) {
            ApplyNeeds(card, *record, selected, records, context);
        }
        return card;
    }
    // The base update has no pack of this add-on for the new base, or cannot
    // install the one it has: an add-on it needs is missing, or the new packs
    // need each other.
    if (base_update && installed) {
        BuildInstalledCard(card);
        const std::string awaited =
            next_needs.blocked.empty() ? "a version for the new Engine"
            : next_needs.unmet.empty()
                ? "a version that can be installed"
                : "a version of " +
                      AddOnWordsFor(records, next_needs.unmet).title +
                      " for the new Engine";
        card.action_hint =
            (context == AddOnCardContext::Installer
                 ? "The CPU Engine update stops loading this add-on until "
                 : "A CPU Engine update is available. Once it is installed, "
                   "the Engine stops loading this add-on until ") +
            awaited + " is published. You can uninstall it.";
        if (!next_needs.blocked.empty()) {
            card.action_hint =
                BlockedSentence(next_needs.blocked) + " " + card.action_hint;
        }
        return card;
    }

    const bool selectable = CanPlanInstallPack(*record);
    const bool picked = selected != nullptr;

    // Damaged, and no update that can be installed now to replace it: repaired
    // from its own pack, or not now when the catalog has only a pack that
    // cannot take its place.
    if (IsDamagedAddOn(*record) &&
        !(record->update_available && selectable &&
          ResolveAddOnNeeds(records, *record).blocked.empty())) {
        BuildDamagedCard(card, *record, picked, selectable, context);
        if (selectable) ApplyNeeds(card, *record, selected, records, context);
        return card;
    }

    if (IsUpdateRefused(*record)) {
        Status(card, AddOnCardStatus::UpdateBlocked, "Update blocked",
               InstallerPackPresentationTone::Warning);
        card.explanation = AddOnUpdateWords(*record);
        card.checked = true;
        card.select_disabled_reason = kInstalledReason;
        card.can_uninstall = true;
        return card;
    }
    if (record->installed && record->update_available) {
        card.checked = picked;
        card.can_select = selectable;
        card.can_install = selectable;
        if (picked) {
            Status(card, AddOnCardStatus::UpdateAvailable, "Update selected",
                   InstallerPackPresentationTone::Accent);
            card.explanation =
                "Its signed update installs with the other changes; the "
                "Engine loads it at its next start.";
        } else {
            Status(card, AddOnCardStatus::UpdateAvailable, "Update available",
                   InstallerPackPresentationTone::Warning);
            card.action_hint =
                "Select this add-on to review and install its signed update.";
        }
        if (selectable) ApplyNeeds(card, *record, selected, records, context);
        return card;
    }
    if (record->installed) {
        BuildInstalledCard(card);
        return card;
    }
    if (IsBuiltForAnotherEngine(*record)) {
        Status(card, AddOnCardStatus::NeedsEngineUpdate, "Needs Engine update",
               InstallerPackPresentationTone::Warning);
        card.facts.clear();
        card.explanation =
            "This add-on is built for a different CyxWiz Engine release. "
            "Update the CPU Engine first, then add it.";
        return card;
    }
    if (!selectable) {
        Status(card, AddOnCardStatus::Unavailable, "Unavailable",
               InstallerPackPresentationTone::Danger);
        if (!record->delivery_metadata_available) {
            card.explanation =
                "Its signed details could not be verified, so it cannot be "
                "installed.";
        } else if (record->catalog_support ==
                   BackendPackCatalogSupport::Diagnostic) {
            card.explanation =
                "This add-on is published for testing only, not for general "
                "use.";
        } else {
            card.explanation =
                "The current signed release does not offer this add-on.";
        }
        return card;
    }
    if (picked) {
        Status(card, AddOnCardStatus::Selected, "Selected",
               InstallerPackPresentationTone::Accent);
    } else {
        Status(card, AddOnCardStatus::Optional, "Optional",
               InstallerPackPresentationTone::Neutral);
    }
    card.explanation =
        "Ready to use when the Engine next starts; no device check is needed.";
    card.checked = picked;
    card.can_select = true;
    card.can_install = true;
    ApplyNeeds(card, *record, selected, records, context);
    return card;
}

}  // namespace

std::vector<AddOnCardView> BuildAddOnCards(
    const std::vector<BackendPackManagerRecord>& records,
    const std::set<std::string>& ticked_pack_ids, AddOnCardContext context,
    CyxWizInstallerMode mode) {
    std::vector<std::string> plugin_ids = KnownAddOnPluginIds();
    for (const auto& record : records) {
        if (IsAddOn(record) && !record.plugin_id.empty() &&
            std::find(plugin_ids.begin(), plugin_ids.end(), record.plugin_id) ==
                plugin_ids.end()) {
            plugin_ids.push_back(record.plugin_id);
        }
    }
    const auto* base_update = FindBaseUpdate(records, mode);
    const auto selection =
        ResolveEffectiveSelection(records, ticked_pack_ids, mode);
    std::vector<AddOnCardView> cards;
    cards.reserve(plugin_ids.size());
    for (const auto& plugin_id : plugin_ids) {
        // A pack installed for another base is kept apart: the card shows
        // this base's pack and offers to uninstall the old one.
        const auto stale = std::find_if(
            records.begin(), records.end(), [&](const auto& record) {
                return IsAddOn(record) && record.plugin_id == plugin_id &&
                       record.installed_for_other_base;
            });
        auto& card = cards.emplace_back(
            BuildCard(plugin_id, OfferedAddOnPack(records, plugin_id),
                      stale == records.end() ? nullptr : &*stale, base_update,
                      records, selection, context));
        if (card.box_tooltip.empty()) {
            card.box_tooltip = card.can_select ? card.needs_note
                               : !card.select_disabled_reason.empty()
                                   ? card.select_disabled_reason
                                   : card.explanation;
        }
    }
    return cards;
}

std::vector<std::string> PlannedAddOnLines(
    const BackendPackInstallerPlan& plan,
    const std::vector<BackendPackManagerRecord>& records) {
    std::vector<std::string> lines;
    for (const auto& pack_id : plan.plugin_pack_ids) {
        const auto record = std::find_if(
            records.begin(), records.end(), [&](const auto& candidate) {
                return IsAddOn(candidate) && candidate.pack_id == pack_id;
            });
        if (record == records.end()) {
            lines.push_back(pack_id);
            continue;
        }
        std::string line = AddOnWordsFor(records, record->plugin_id).title;
        const auto installed = std::find_if(
            records.begin(), records.end(), [&](const auto& candidate) {
                return IsAddOn(candidate) &&
                       candidate.plugin_id == record->plugin_id &&
                       candidate.installed;
            });
        const bool repair =
            std::find(plan.repair_plugin_pack_ids.begin(),
                      plan.repair_plugin_pack_ids.end(),
                      pack_id) != plan.repair_plugin_pack_ids.end();
        if (repair) {
            line += ", repaired";
        } else if (installed != records.end()) {
            line += plan.update_base ? ", reinstalled for the new CPU Engine"
                    : installed->installed_for_other_base
                        ? ", reinstalled for this CPU Engine"
                        : ", updated";
        }
        const auto needed = plan.needed_plugin_packs.find(pack_id);
        if (needed != plan.needed_plugin_packs.end()) {
            line += NeededBy(records, needed->second);
        }
        lines.push_back(std::move(line));
    }
    return lines;
}

std::vector<std::string> SummaryAddOnLines(
    const BackendPackInstallerPlan& plan,
    const EffectiveInstallerSelection& selection,
    const std::vector<BackendPackManagerRecord>& records) {
    if (plan.valid) return PlannedAddOnLines(plan, records);
    std::vector<std::string> lines;
    for (const auto& selected : selection.packs) {
        const auto record = std::find_if(
            records.begin(), records.end(), [&](const auto& candidate) {
                return IsAddOn(candidate) && candidate.pack_id == selected.pack_id;
            });
        if (record == records.end()) continue;
        lines.push_back(AddOnWordsFor(records, record->plugin_id).title +
                        (selected.chosen ? std::string{}
                                         : NeededBy(records, selected.needed_by)));
    }
    return lines;
}

std::string ResolvePackToSelect(
    const std::vector<BackendPackManagerRecord>& records,
    const std::string& requested, CyxWizInstallerMode mode) {
    if (requested.empty()) return {};
    for (const auto& card : BuildAddOnCards(
             records, {}, AddOnCardContext::Installer, mode)) {
        if (card.key == requested ||
            (!card.pack_id.empty() && card.pack_id == requested)) {
            return card.can_select ? card.pack_id : std::string{};
        }
    }
    const auto record = std::find_if(
        records.begin(), records.end(), [&](const auto& candidate) {
            return !IsAddOn(candidate) && candidate.pack_id == requested;
        });
    if (record == records.end() ||
        !IsBackendPackSelectableForInstaller(*record) ||
        (record->installed && !record->update_available)) {
        return {};
    }
    return record->pack_id;
}

std::set<std::string> StandingTicks(
    const std::vector<BackendPackManagerRecord>& records,
    const std::set<std::string>& ticked_pack_ids, CyxWizInstallerMode mode) {
    // A CPU base update is for the new base's packs: the plan refuses a tick
    // of one for the old base, installed or not.
    const bool base_update = FindBaseUpdate(records, mode) != nullptr;
    std::set<std::string> standing;
    for (const auto& pack_id : ticked_pack_ids) {
        const bool installed =
            !base_update &&
            std::any_of(records.begin(), records.end(), [&](const auto& record) {
                return record.pack_id == pack_id && CanPlanInstallPack(record) &&
                       IsInstalledAndCurrent(record);
            });
        if (installed || ResolvePackToSelect(records, pack_id, mode) == pack_id) {
            standing.insert(pack_id);
        }
    }
    return standing;
}

PackRemovalWording BuildPackRemovalWording(
    const std::vector<BackendPackManagerRecord>& records,
    const std::string& pack_id) {
    const auto add_on = std::find_if(
        records.begin(), records.end(), [&](const auto& record) {
            return IsAddOn(record) && (record.installed_pack_id == pack_id ||
                                       record.pack_id == pack_id);
        });
    const auto together = PacksUninstalledWith(records, pack_id);
    if (add_on != records.end() && together.size() > 1) {
        const std::string all = AllOf(together.size());
        PackRemovalWording wording;
        wording.title =
            "Uninstall " + AddOnWordsFor(records, add_on->plugin_id).title + "?";
        wording.body = UninstallTogether(records, together) + ":";
        // The one asked for first, then those that go with it, the nearest to
        // it first: the removal order the other way round.
        for (auto id = together.rbegin(); id != together.rend(); ++id) {
            wording.subjects.push_back(RemovedAddOn(records, together, *id));
        }
        wording.reassurance =
            "The Engine stops loading them at its next start; your projects are "
            "not changed. You can install " + all + " again from this installer.";
        wording.confirm = "Uninstall " + all;
        wording.keep = "Cancel";
        return wording;
    }
    if (add_on != records.end()) {
        return {"Uninstall add-on",
                "CyxWiz removes this add-on's files and its downloaded "
                "package. The Engine stops loading it at its next start; your "
                "projects are not changed.",
                {{"Add-on: " + AddOnWordsFor(records, add_on->plugin_id).title, {}}},
                {},
                "Uninstall add-on", "Keep add-on"};
    }
    return {"Uninstall backend component",
            "CyxWiz will deactivate this compute route, remove its versioned "
            "package files, and clear its downloaded package cache.",
            {{"Component: " + pack_id, {}}}, {}, "Uninstall", "Keep component"};
}

}  // namespace cyxwiz
