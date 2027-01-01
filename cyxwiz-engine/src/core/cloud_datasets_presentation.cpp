#include "cloud_datasets_presentation.h"

#include "cloud_dataset_file_format.h"
#include "one_line_text.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <iterator>
#include <utility>

namespace cyxwiz::cloud_datasets_view {

using network::CloudDatasetInfo;
using network::CloudProblem;
using network::CloudResult;
using network::PublicDatasetInfo;
using network::TrustLevel;

namespace {

constexpr int64_t kHour = 3600;
constexpr size_t kPublicRows = 500;  // the gateway's longest public list
constexpr const char* kLicenses[] = {"CC0", "CC BY 4.0", "CC BY-NC 4.0", "MIT"};

std::string Lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

bool Holds(const std::string& text, const std::string& lower_part) {
    return Lower(text).find(lower_part) != std::string::npos;
}

bool KnownLicense(const std::string& license) {
    return std::find(std::begin(kLicenses), std::end(kLicenses), license) != std::end(kLicenses);
}

// Characters, not bytes: the gateway counts them so.
size_t Characters(const std::string& text) {
    return static_cast<size_t>(std::count_if(
        text.begin(), text.end(), [](char c) { return (static_cast<unsigned char>(c) & 0xC0) != 0x80; }));
}

std::string Thousands(int64_t number) {
    std::string digits = std::to_string(std::max<int64_t>(number, 0));
    for (int at = static_cast<int>(digits.size()) - 3; at > 0; at -= 3) digits.insert(static_cast<size_t>(at), ",");
    return digits;
}

std::string People(size_t count) {
    return count == 1 ? "one person" : Thousands(static_cast<int64_t>(count)) + " people";
}

// "24 hours", "1 hour", "45 minutes": what is left, rounded up. A wrong clock
// never promises more than the 24 hours there are.
std::string TimeLeft(int64_t seconds) {
    seconds = std::clamp<int64_t>(seconds, 1, 24 * kHour);
    const bool hours = seconds > 59 * 60;
    const int64_t count = hours ? (seconds + kHour - 1) / kHour : (seconds + 59) / 60;
    return std::to_string(count) + (hours ? " hour" : " minute") + (count == 1 ? "" : "s");
}

// The server's words, ended like a sentence. Not capitalised: they may start
// with a dataset's name.
std::string AsSentence(const std::string& words) {
    std::string text = Trimmed(words);
    if (text.empty()) return text;
    const char last = text.back();
    if (last != '.' && last != '!' && last != '?') text += '.';
    return text;
}

bool LooksLikeEmail(const std::string& text) {
    const size_t at = text.find('@');
    if (at == std::string::npos || at == 0 || text.find('@', at + 1) != std::string::npos) return false;
    const std::string host = text.substr(at + 1);
    if (host.find('.') == std::string::npos || host.front() == '.' || host.back() == '.') return false;
    return std::none_of(text.begin(), text.end(), [](unsigned char c) { return c <= ' ' || c == 127; });
}

bool IsPublic(const CloudDatasetInfo& dataset) { return dataset.visibility == "public"; }
// An older gateway does not say who can see a dataset.
bool IsOlder(const CloudDatasetInfo& dataset) { return dataset.visibility.empty(); }

// Made from files in the account's Drive: a deletion takes the dataset, never
// the files, so nothing may promise that they are erased.
bool IsFromDrive(const CloudDatasetInfo& dataset) { return !dataset.source_path.empty(); }
// From before CyxCloud recorded the folder: the other files may be uploads,
// which a deletion does erase.
bool IsPartlyFromDrive(const CloudDatasetInfo& dataset) { return dataset.source_path == "/"; }

void AddFact(std::vector<Fact>& facts, const char* key, std::string value) {
    if (!value.empty()) facts.push_back({key, std::move(value)});
}

}  // namespace

std::string Trimmed(const std::string& text) {
    const char* blanks = " \t\r\n";
    const size_t first = text.find_first_not_of(blanks);
    if (first == std::string::npos) return {};
    return text.substr(first, text.find_last_not_of(blanks) - first + 1);
}

std::string SizeText(int64_t bytes) {
    static constexpr const char* kUnits[] = {"B", "KB", "MB", "GB", "TB"};
    double size = static_cast<double>(std::max<int64_t>(bytes, 0));
    int unit = 0;
    // From 1000, not 1024: "1 GB" reads better than "1001 MB".
    while (size >= 999.5 && unit < 4) {
        size /= 1024.0;
        ++unit;
    }
    // One decimal where it says something: 1.1 GB and 2.4 KB, but 412 MB and 5 GB.
    const double tenths = std::round(size * 10.0) / 10.0;
    const bool decimal = unit > 0 && (unit >= 3 || size < 9.95) && tenths != std::floor(tenths);
    char text[32];
    std::snprintf(text, sizeof(text), decimal ? "%.1f %s" : "%.0f %s", size, kUnits[unit]);
    return text;
}

std::string DayText(int64_t unix_time) {
    if (unix_time <= 0) return {};
    const std::time_t time = static_cast<std::time_t>(unix_time);
    std::tm day{};
#ifdef _WIN32
    if (localtime_s(&day, &time) != 0) return {};
#else
    if (!localtime_r(&time, &day)) return {};
#endif
    static constexpr const char* kMonths[] = {"Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
    return std::to_string(day.tm_mday) + " " + kMonths[day.tm_mon] + " " + std::to_string(day.tm_year + 1900);
}

Cell StorageCell(const network::CloudStorage& storage) {
    if (storage.limit_bytes <= 0 && storage.used_bytes <= 0) return {};
    Cell cell;
    cell.tone = Tone::Dim;
    cell.text = SizeText(storage.used_bytes);
    if (storage.limit_bytes > 0) cell.text += " of " + SizeText(storage.limit_bytes);
    cell.text += " used";
    cell.help = "What your CyxWiz account stores in CyxCloud. Public datasets count too, also those you removed "
                "from your list.";
    if (storage.limit_bytes > 0 && storage.used_bytes >= storage.limit_bytes) {
        cell.tone = Tone::Warning;
        cell.help += " It is full: delete something before you upload more.";
    }
    return cell;
}

Cell TrustCell(TrustLevel level) {
    switch (level) {
        case TrustLevel::Self: return {"Self", "Your own upload - fully trusted.", Tone::Good};
        case TrustLevel::Signed: return {"Signed", "Cryptographically signed by a trusted party.", Tone::Info};
        case TrustLevel::Verified: return {"Verified", "Its files match a known good source.", Tone::Good};
        case TrustLevel::Attested: return {"Attested", "Attested by hardware (TEE or SGX).", Tone::Accent};
        case TrustLevel::Untrusted: break;
    }
    return {"Unknown source",
            "Nobody has checked where this data comes from. Use it only when you trust the account that uploaded it.",
            Tone::Warning};
}

TrustLevel TrustOf(const CloudDatasetInfo& dataset) {
    return !dataset.owned && dataset.trust_level == TrustLevel::Self ? TrustLevel::Untrusted : dataset.trust_level;
}

// ---- My Datasets

Access AccessOf(const CloudDatasetInfo& dataset) {
    // The gateway answers 0 once the 24 hours are over; this computer's clock has no say.
    if (IsPublic(dataset)) return dataset.owned && dataset.undo_until != 0 ? Access::PublicUndo : Access::Public;
    // Never "only you" for a word that this Engine does not know
    if (dataset.visibility != "private") return Access::NotSaid;
    if (!dataset.owned) return Access::SharedWithYou;
    return dataset.share_count > 0 ? Access::YouAndOthers : Access::OnlyYou;
}

Cell WhoCell(const CloudDatasetInfo& dataset, int64_t now) {
    switch (AccessOf(dataset)) {
        case Access::OnlyYou: return {"Only you", "Private. This is how every upload starts.", Tone::Normal};
        case Access::YouAndOthers:
            return {"You and " + People(static_cast<size_t>(dataset.share_count)),
                    "Private, and shared. Actions > Who can see it... shows with whom.", Tone::Accent};
        case Access::SharedWithYou: return {"Shared with you", "It belongs to another account.", Tone::Accent};
        case Access::PublicUndo:
            if (dataset.undo_until <= now)
                return {"Everyone, undo may be over",
                        "Public: everyone with a CyxWiz account can use it. By this computer's clock the 24 hours to "
                        "undo it are over, but CyxCloud's clock counts: Actions > Make private again asks it.",
                        Tone::Good};
            return {"Everyone, undo for " + TimeLeft(dataset.undo_until - now),
                    "Public: everyone with a CyxWiz account can use it. Until this time is over, Actions > Make "
                    "private again takes it back.",
                    Tone::Good};
        case Access::Public:
            return {"Everyone with an account",
                    dataset.owned ? "Public: everyone with a CyxWiz account can use it. It stays public."
                                  : "Public: everyone with a CyxWiz account can use it. It belongs to another account, "
                                    "which shared it with you too.",
                    Tone::Good};
        case Access::NotSaid: break;
    }
    return {"Not known", "The Engine cannot tell who can see it: this CyxCloud server is older than the Engine, or newer.", Tone::Dim};
}

Row MakeRow(const CloudDatasetInfo& dataset, int64_t now) {
    const Access access = AccessOf(dataset);
    Row row;
    row.id = dataset.id;
    row.name = dataset.name;
    row.about = dataset.description;
    row.who = WhoCell(dataset, now);
    row.trust = TrustCell(TrustOf(dataset));
    row.size = SizeText(dataset.total_size_bytes);
    row.files = Thousands(dataset.file_count);
    row.created = DayText(dataset.created_at);
    // On an older gateway the item stays, and says that the server cannot.
    row.can_change_who = dataset.owned && access != Access::PublicUndo && access != Access::Public;
    row.can_make_private = access == Access::PublicUndo;
    row.can_remove = dataset.owned;
    if (row.can_remove)
        row.remove_label = access == Access::Public                            ? "Remove from my list"
                           : access == Access::NotSaid || IsFromDrive(dataset) ? "Delete"
                                                                               : "Delete everywhere";
    return row;
}

std::vector<size_t> Pick(std::span<const CloudDatasetInfo> datasets, const Filter& filter) {
    const std::string text = Lower(Trimmed(filter.text));
    std::vector<size_t> rows;
    for (size_t i = 0; i < datasets.size(); ++i) {
        const CloudDatasetInfo& d = datasets[i];
        if (filter.trust && TrustOf(d) != *filter.trust) continue;
        if (!filter.shared && !d.owned) continue;
        if (!text.empty() && !Holds(d.name, text) && !Holds(d.description, text)) continue;
        rows.push_back(i);
    }
    if (!filter.sort) return rows;
    const auto before = [&](size_t left, size_t right) {
        const CloudDatasetInfo& a = datasets[left];
        const CloudDatasetInfo& b = datasets[right];
        switch (*filter.sort) {
            case Column::Name: return Lower(a.name) < Lower(b.name);
            case Column::Who: {
                const auto x = AccessOf(a), y = AccessOf(b);
                return x != y ? x < y : a.share_count < b.share_count;
            }
            case Column::Trust: return TrustOf(a) < TrustOf(b);
            case Column::Size: return a.total_size_bytes < b.total_size_bytes;
            case Column::Files: return a.file_count < b.file_count;
            case Column::Created: return a.created_at < b.created_at;
        }
        return false;
    };
    std::stable_sort(rows.begin(), rows.end(),
                     [&](size_t a, size_t b) { return filter.ascending ? before(a, b) : before(b, a); });
    return rows;
}

std::string LeftOutText(size_t listed, size_t left_out) {
    if (left_out == 0) return {};
    return "Only " + Thousands(static_cast<int64_t>(listed)) + " of your " +
           Thousands(static_cast<int64_t>(listed + left_out)) + " datasets are listed here.";
}

std::string CutListText(size_t listed, size_t left_out) {
    if (left_out == 0) return {};
    return LeftOutText(listed, left_out) + " The search and the filters look at these only.";
}

std::string CutPublicText(size_t listed, const std::string& search) {
    if (listed < kPublicRows) return {};
    const std::string newest = "The newest " + Thousands(static_cast<int64_t>(listed));
    return search.empty() ? newest + " public datasets are listed here, and there may be more. The search finds the rest."
                          : newest + " matches are listed here, and there may be more. A longer search finds the rest.";
}

std::vector<Fact> DetailFacts(const CloudDatasetInfo& dataset, int64_t now) {
    std::vector<Fact> facts;
    AddFact(facts, "Description", dataset.description);
    AddFact(facts, "Who can see it", WhoCell(dataset, now).text);
    AddFact(facts, "License", dataset.license);
    AddFact(facts, "Shared by", dataset.published_by);
    AddFact(facts, "In your Drive", IsPartlyFromDrive(dataset) ? "Some of its files" : dataset.source_path);
    AddFact(facts, "Trust", TrustCell(TrustOf(dataset)).text);
    AddFact(facts, "Size", SizeText(dataset.total_size_bytes));
    AddFact(facts, "Files", Thousands(dataset.file_count));
    AddFact(facts, "Version", std::to_string(dataset.version));
    AddFact(facts, "Created", DayText(dataset.created_at));
    AddFact(facts, "ID", OneLineText(dataset.id));
    return facts;
}

std::optional<size_t> TrainingFile(std::span<const network::CloudFileInfo> files) {
    std::optional<size_t> best;
    for (size_t i = 0; i < files.size(); ++i) {
        if (!CloudDatasetFileFormatKnown(CloudFileName(files[i].path))) continue;
        if (!best || files[i].size_bytes > files[*best].size_bytes) best = i;
    }
    return best;
}

Verified MakeVerified(const CloudDatasetInfo& dataset, const network::DatasetVerificationResult& result) {
    const std::string& name = dataset.name;
    CloudDatasetInfo checked = dataset;
    checked.trust_level = result.computed_trust_level;
    Verified view;
    view.passed = result.manifest_valid && result.all_files_valid;
    // The gateway compares what it recorded; it does not read the stored data here.
    view.headline = view.passed ? name + ": every file matches its record." : name + " did not pass the check.";
    AddFact(view.facts, "File list", result.manifest_valid ? "As it was recorded" : "Not as it was recorded");
    AddFact(view.facts, "Files", result.all_files_valid ? "As recorded at the upload" : "Some do not match their record");
    AddFact(view.facts, "Trust now", TrustCell(TrustOf(checked)).text);
    if (!result.public_match_name.empty()) {
        char sure[32];
        std::snprintf(sure, sizeof(sure), " (%.0f%% sure)", result.public_match_confidence * 100.0);
        AddFact(view.facts, "Same as public dataset", result.public_match_name + sure);
    }
    AddFact(view.facts, "CyxCloud says", AsSentence(result.message));
    return view;
}

// ---- Public Datasets

bool IsWebAddress(const std::string& url) {
    const std::string start = Lower(url.substr(0, 8));
    const size_t host = start == "https://" ? 8 : start.rfind("http://", 0) == 0 ? 7 : 0;
    if (host == 0 || url.size() <= host) return false;
    return std::none_of(url.begin(), url.end(), [](unsigned char c) {
        return c <= ' ' || c >= 127 || std::string("\"'`<>|^\\").find(static_cast<char>(c)) != std::string::npos;
    });
}

PublicRow MakePublicRow(const PublicDatasetInfo& dataset, const std::string& own_username, bool owned) {
    PublicRow row;
    row.id = dataset.id;
    row.name = dataset.name;
    row.about = dataset.description;
    row.version = dataset.version;
    row.license = dataset.license;
    const std::string files =
        dataset.file_count > 0 ? Thousands(dataset.file_count) + (dataset.file_count == 1 ? " file" : " files") : "";

    const bool own = owned || (!own_username.empty() && dataset.published_by == own_username);
    if (own) row.by = {"You", {}, Tone::Normal};
    else if (!dataset.published_by.empty()) row.by = {dataset.published_by, {}, Tone::Normal};
    else row.by = {"-", "The account that shared it is gone, or this server does not say who it was.", Tone::Dim};
    if (dataset.total_size_bytes > 0) row.size = {SizeText(dataset.total_size_bytes), files, Tone::Normal};
    else row.size = {"-", "This server does not say how large it is.", Tone::Dim};

    row.usable = dataset.cached && !dataset.cached_dataset_id.empty();
    row.use_label = row.usable ? "Use for training" : "Download";
    row.use_help = row.usable
                       ? "Adds a Data Input for this dataset to the graph. A server node trains from it."
                       : "CyxCloud lists this dataset but does not hold its files, so there is nothing to download.";
    row.can_report = !own;

    std::string verifiers;
    for (const auto& name : dataset.verified_by) verifiers += (verifiers.empty() ? "" : ", ") + name;
    AddFact(row.facts, "Verified by", verifiers);
    if (IsWebAddress(dataset.official_url)) row.links.push_back({"Official page", dataset.official_url});
    if (IsWebAddress(dataset.paper_url)) row.links.push_back({"Paper", dataset.paper_url});
    return row;
}

std::vector<size_t> PickPublic(std::span<const PublicDatasetInfo> datasets, const std::string& search) {
    const std::string text = Lower(Trimmed(search));
    std::vector<size_t> rows;
    for (size_t i = 0; i < datasets.size(); ++i) {
        const PublicDatasetInfo& d = datasets[i];
        if (text.empty() || Holds(d.name, text) || Holds(d.description, text) || Holds(d.published_by, text))
            rows.push_back(i);
    }
    return rows;
}

// ---- When there are no rows

std::optional<Message> InsteadOfRows(const ListState& state) {
    if (!state.signed_in)
        return Message{"Sign in to see cloud datasets",
                       "Your own data and everything other people made public need a CyxWiz account.", true, false};
    if (!state.connected)
        return Message{"CyxCloud is not connected",
                       "Check the server address in Preferences > Servers, then try again.", false, true};
    if (state.shown > 0) return std::nullopt;
    if (state.total == 0 || !state.answered) {
        if (!state.last) return Message{"The list could not be loaded", Sentence(state.last), false, true};
        if (!state.loaded) return Message{"Loading datasets...", {}, false, false};
        if (!state.answered) return Message{"Searching all public datasets...", {}, false, false};
    }
    if (state.is_public && state.searched)
        return Message{"No dataset matches", "Clear the search to see the list again.", false, false};
    if (state.is_public)
        return Message{"No public datasets yet",
                       "What people make public appears here for everyone with an account.", false, false};
    if (state.total == 0)
        return Message{"No datasets yet", "Upload a folder with the command: cyxcloud dataset put", false, false};
    return Message{"No dataset matches", "Clear the search, choose Any trust level or tick Show shared.", false, false};
}

// ---- Who can see <name>?

std::span<const char* const> Licenses() { return kLicenses; }

AccessForm FirstForm(const CloudDatasetInfo& dataset) {
    AccessForm form;
    form.who = dataset.share_count > 0 ? Who::OnePerson : Who::OnlyMe;
    form.about = dataset.description;
    if (KnownLicense(dataset.license)) form.license = dataset.license;
    return form;
}

AccessView MakeAccess(const CloudDatasetInfo& dataset, const AccessForm& form, size_t shares,
                      const std::string& own_email) {
    AccessView view;
    view.title = "Who can see " + dataset.name + "?";
    view.only_me_hint = shares == 0 ? "Private. This is how every upload starts."
                                    : "Private. Saving stops sharing it with " + People(shares) + ".";
    view.one_person_hint = "They need a CyxWiz account.";
    view.everyone_hint = "Public. You have 24 hours to undo it; then it stays public.";
    view.save_label = form.who == Who::Everyone ? "Make public" : "Save";

    switch (form.who) {
        case Who::OnlyMe:
            view.step = SaveStep::OnlyMe;
            break;
        case Who::OnePerson: {
            view.step = SaveStep::Share;
            const std::string email = Trimmed(form.email);
            if (email.empty()) view.blocked_reason = "Type the email of their CyxWiz account.";
            else if (!LooksLikeEmail(email)) view.blocked_reason = "This is not a complete email address.";
            else if (!own_email.empty() && Lower(email) == Lower(own_email))
                view.blocked_reason = "This is your own account.";
            else if (!form.download && !form.train)
                view.blocked_reason = "Choose Download it, Train on it, or both.";
            break;
        }
        case Who::Everyone: {
            view.step = SaveStep::Publish;
            const size_t length = Characters(Description(form));
            if (length == 0) view.blocked_reason = "Say what it is, for other people.";
            else if (length > kMaxDescription)
                view.blocked_reason = "Shorten the text: it has " + std::to_string(length) + " of at most " +
                                      std::to_string(kMaxDescription) + " characters.";
            else if (!KnownLicense(form.license)) view.blocked_reason = "Choose a license.";
            else if (!form.rights) view.blocked_reason = "Confirm that you have the right to share this data.";
            break;
        }
    }
    view.can_save = view.blocked_reason.empty();
    return view;
}

std::string Description(const AccessForm& form) { return Trimmed(OneLineText(form.about)); }

std::vector<std::string> Permissions(const AccessForm& form) {
    std::vector<std::string> permissions;
    if (form.download) permissions.push_back("read");
    if (form.train) permissions.push_back("stream");
    return permissions;
}

ShareRow MakeShareRow(const network::DatasetShare& share) {
    // No permission named means both, as the gateway reads it.
    const auto may = [&](const char* permission) {
        return share.permissions.empty() ||
               std::find(share.permissions.begin(), share.permissions.end(), permission) != share.permissions.end();
    };
    ShareRow row;
    row.id = share.id;
    row.who = share.label.empty() ? "One person (their email was not kept)" : share.label;
    row.what = may("read") && may("stream") ? "Download and train" : may("read") ? "Download" : "Train";
    if (const std::string day = DayText(share.created_at); !day.empty()) row.what += ", since " + day;
    return row;
}

// ---- Delete

Removal MakeRemoval(const CloudDatasetInfo& dataset, int64_t limit_bytes) {
    if (IsOlder(dataset))
        return {"Delete " + dataset.name + "?",
                "It leaves CyxCloud's list of datasets, with its shares and access tokens. This cannot be undone.",
                "Delete"};
    if (AccessOf(dataset) == Access::Public)
        return {"Remove " + dataset.name + " from your list?",
                "It is public, so it stays available to everyone with an account and still counts towards your " +
                    (limit_bytes > 0 ? SizeText(limit_bytes) : std::string("storage")) +
                    ". Only CYXWIZ can take it down.",
                "Remove from my list"};
    if (IsPartlyFromDrive(dataset))
        return {"Delete " + dataset.name + "?",
                "Some of its files are in your Drive and stay there. Any others are erased everywhere, which cannot be "
                "undone. Nobody else can read them any more.",
                "Delete"};
    if (IsFromDrive(dataset))
        return {"Delete " + dataset.name + "?",
                "The files stay in your Drive. Nobody else can read them any more.", "Delete"};
    return {"Delete " + dataset.name + "?",
            "It is erased everywhere: the website, the Engine, the command line and every storage computer. This "
            "cannot be undone.",
            "Delete everywhere"};
}

// ---- What the screen says after an action

std::string SavedNotice(const std::string& name, SaveStep step, const std::string& email) {
    return step == SaveStep::Share ? name + " is shared with " + Trimmed(email) + "." : name + " is private.";
}

std::string NotPrivateNotice(const CloudDatasetInfo& dataset) {
    if (IsOlder(dataset) || dataset.visibility == "private") return {};
    if (!IsPublic(dataset))
        return "The Engine cannot tell who can see " + dataset.name + ": this CyxCloud server is newer than it. Update the Engine.";
    return dataset.name + (AccessOf(dataset) == Access::PublicUndo
                               ? " is public. To take it back, choose Actions > Make private again on its row."
                               : " is public, and it stays public. Only CYXWIZ can take it down.");
}

std::string PublishedNotice(const CloudDatasetInfo& dataset, int64_t now) {
    if (AccessOf(dataset) != Access::PublicUndo) return dataset.name + " is public.";
    // It was made public now: a clock that says the 24 hours are over is wrong.
    const int64_t left = dataset.undo_until > now ? dataset.undo_until - now : 24 * kHour;
    return dataset.name + " is public. You can undo this for " + TimeLeft(left) + ".";
}

std::string PrivateAgainNotice(const CloudDatasetInfo& dataset) {
    if (dataset.share_count <= 0) return dataset.name + " is private again.";
    return dataset.name + " is private again. You still share it with " +
           People(static_cast<size_t>(dataset.share_count)) + ".";
}

std::string RemovedNotice(const CloudDatasetInfo& dataset, bool still_public) {
    if (still_public) return dataset.name + " left your list. It is still public.";
    if (IsPartlyFromDrive(dataset)) return dataset.name + " is deleted. Its files in your Drive are still there.";
    if (IsFromDrive(dataset)) return dataset.name + " is deleted. Its files are still in your Drive.";
    return dataset.name + (IsOlder(dataset) ? " is deleted." : " is deleted everywhere.");
}

std::string ReportedNotice(const std::string& name) { return "Thank you. CYXWIZ will look at " + name + "."; }

std::string ReadyNotice(const std::string& name) { return name + " is ready to use in the graph."; }

std::string StoppedSharingNotice(const std::string& name, const std::string& with) {
    return name + " is no longer shared with " + with + ".";
}

std::string NothingToTrainFrom(const std::string& name) {
    return name + " has no Arrow IPC or Parquet file. Server nodes train from those only.";
}

std::string Sentence(const CloudResult& result) {
    switch (result.problem) {
        case CloudProblem::None: return {};
        case CloudProblem::SignIn:
            return "CyxCloud did not accept your sign-in. Sign out and sign in again (Account, top right).";
        case CloudProblem::Unsupported: return "This CyxCloud server does not support this yet.";
        case CloudProblem::Unreachable: return "CyxCloud did not answer. Check your connection and try again.";
        case CloudProblem::MayBeDone:
            return "CyxCloud did not answer. This may have been done: check the list before you try again.";
        case CloudProblem::Refused:
            return Trimmed(result.words).empty() ? "CyxCloud refused this and did not say why."
                                                 : AsSentence(result.words);
        case CloudProblem::Other: break;
    }
    return Trimmed(result.words).empty() ? "CyxCloud could not do this. Try again later."
                                         : "CyxCloud could not do this: " + AsSentence(result.words);
}

std::string LookupSentence(int status, const std::string& server_words) {
    if (status == 200) return {};
    if (status == 0) return "The CyxWiz account server did not answer. Check your connection and try again.";
    if (status == 401 || status == 403)
        return "The CyxWiz account server did not accept your sign-in. Sign out and sign in again.";
    if (!Trimmed(server_words).empty()) return AsSentence(server_words);
    // A server without the lookup answers 404 or 405 without a sentence of its own.
    if (status == 404 || status == 405)
        return "This CyxWiz account server does not support finding people by email yet.";
    return "The CyxWiz account server could not look up this email. Try again later.";
}

}  // namespace cyxwiz::cloud_datasets_view
