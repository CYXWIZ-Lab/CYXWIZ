// The Cloud Browser's words and rules: who can see a dataset, what each row
// offers, the 24 hours to undo, what the dialog accepts, and every refusal as
// one plain sentence.
#include "core/cloud_dataset_file_format.h"
#include "core/cloud_datasets_presentation.h"
#include "core/one_line_text.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace cyxwiz::cloud_datasets_view;
using network::CloudDatasetInfo;
using network::CloudProblem;
using network::TrustLevel;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}
void Same(const std::string& got, const std::string& expected) {
    Check(got == expected, "expected \"" + expected + "\", got \"" + got + "\"");
}

constexpr int64_t kNow = 1798113600;  // 24 Dec 2026, 12:00 UTC
constexpr int64_t kHour = 3600;
constexpr int64_t kMb = 1024 * 1024;

// The four rows of the approved screen.
std::vector<CloudDatasetInfo> Datasets() {
    std::vector<CloudDatasetInfo> all(4);
    all[0].id = "valves";
    all[0].name = "factory-valves";
    all[0].trust_level = TrustLevel::Self;
    all[0].total_size_bytes = 412 * kMb;
    all[0].file_count = 1;
    all[0].created_at = kNow;
    all[0].visibility = "private";
    all[0].owned = true;
    all[1] = all[0];
    all[1].id = "leaves";
    all[1].name = "leaf-photos";
    all[1].total_size_bytes = 1126 * kMb;
    all[1].file_count = 3204;
    all[1].created_at = kNow - 6 * 24 * kHour;
    all[1].share_count = 1;
    all[2] = all[0];
    all[2].id = "words";
    all[2].name = "short-commands";
    all[2].description = "One-word voice commands, one second each.";
    all[2].license = "CC BY 4.0";
    all[2].total_size_bytes = 268 * kMb;
    all[2].file_count = 1050;
    all[2].created_at = kNow - 22 * 24 * kHour;
    all[2].visibility = "public";
    all[3] = all[0];
    all[3].id = "pumps";
    all[3].name = "pump-sounds";
    all[3].total_size_bytes = 830 * kMb;
    all[3].file_count = 620;
    all[3].created_at = kNow - 13 * 24 * kHour;
    all[3].owned = false;
    return all;
}

void CheckRows() {
    const auto all = Datasets();
    const Row valves = MakeRow(all[0], kNow);
    Same(valves.who.text, "Only you");
    Same(valves.size, "412 MB");
    Same(valves.files, "1");
    Same(valves.created, "24 Dec 2026");
    Same(valves.trust.text, "Self");
    Same(valves.remove_label, "Delete everywhere");
    Check(valves.can_change_who && !valves.can_make_private && valves.can_remove, "a private row: change who, delete");

    const Row leaves = MakeRow(all[1], kNow);
    Same(leaves.who.text, "You and one person");
    Same(leaves.size, "1.1 GB");
    Same(leaves.files, "3,204");
    Check(leaves.can_change_who && leaves.can_remove, "a shared row: see with whom, delete");
    auto more = all[1];
    more.share_count = 3;
    Same(MakeRow(more, kNow).who.text, "You and 3 people");

    const Row words = MakeRow(all[2], kNow);
    Same(words.who.text, "Everyone with an account");
    Same(words.remove_label, "Remove from my list");
    Check(!words.can_change_who && !words.can_make_private && words.can_remove,
          "a public row after 24 hours: only its place in the list can change");

    const Row pumps = MakeRow(all[3], kNow);
    Same(pumps.who.text, "Shared with you");
    Same(pumps.trust.text, "Unknown source");  // the gateway says Self, but it is not one's own
    Check(pumps.trust.tone == Tone::Warning, "an unknown source stands out");
    Check(!pumps.can_change_who && !pumps.can_make_private && !pumps.can_remove && pumps.remove_label.empty(),
          "somebody else's row can only be used, looked at and verified");
    auto theirs_public = all[3];
    theirs_public.visibility = "public";
    theirs_public.undo_until = kNow + kHour;
    Check(!MakeRow(theirs_public, kNow).can_make_private && !MakeRow(theirs_public, kNow).can_remove,
          "somebody else's public row cannot be taken back");
    Same(MakeRow(theirs_public, kNow).who.text, "Everyone with an account");  // not only those it is shared with
    Check(MakeRow(theirs_public, kNow).who.help.find("another account") != std::string::npos, "and that it is not one's own");
    for (const size_t i : {size_t{0}, size_t{3}}) {
        auto other_word = all[i];
        other_word.visibility = "organization";
        Same(MakeRow(other_word, kNow).who.text, "Not known");  // a newer server: never "Only you"
    }
}

void CheckUndo() {
    auto d = Datasets()[2];
    d.undo_until = kNow + 24 * kHour;
    const Row fresh = MakeRow(d, kNow);
    Same(fresh.who.text, "Everyone, undo for 24 hours");
    Same(fresh.remove_label, "Delete everywhere");
    Check(fresh.can_make_private && !fresh.can_change_who, "within 24 hours it can be made private again");
    Same(MakeRow(d, kNow + 30 * 60).who.text, "Everyone, undo for 24 hours");
    Same(MakeRow(d, kNow + 23 * kHour).who.text, "Everyone, undo for 1 hour");
    Same(MakeRow(d, kNow + 23 * kHour + 15 * 60).who.text, "Everyone, undo for 45 minutes");
    Same(MakeRow(d, kNow + 24 * kHour - 1).who.text, "Everyone, undo for 1 minute");
    // CyxCloud says whether there is an undo. A fast clock here does not take it away...
    for (const int64_t later : {24 * kHour, 1000 * kHour}) {
        const Row late = MakeRow(d, kNow + later);
        Same(late.who.text, "Everyone, undo may be over");
        Check(late.can_make_private && !late.can_change_who, "the undo stays for as long as CyxCloud offers it");
        Same(late.remove_label, "Delete everywhere");
        Same(PublishedNotice(d, kNow + later), "short-commands is public. You can undo this for 24 hours.");
    }
    Same(MakeRow(d, kNow - 100 * kHour).who.text, "Everyone, undo for 24 hours");  // ...and a slow one promises no more
    d.undo_until = 0;
    const Row over = MakeRow(d, kNow);
    Same(over.who.text, "Everyone with an account");
    Check(!over.can_make_private, "CyxCloud says that the undo is gone");
    Same(over.remove_label, "Remove from my list");
}

void CheckOlderServer() {
    auto d = Datasets()[0];
    d.visibility.clear();
    const Row row = MakeRow(d, kNow);
    Same(row.who.text, "Not known");
    Same(row.remove_label, "Delete");
    Check(row.can_change_who && row.can_remove && !row.can_make_private, "an older server: what one's own rows offer");
    auto shared = d;
    shared.owned = false;  // still "Self" for the server
    Check(!MakeRow(shared, kNow).can_remove && !MakeRow(shared, kNow).can_change_who, "an older server: a shared row stays the owner's");
    Same(MakeRow(shared, kNow).trust.text, "Unknown source");
    const Removal removal = MakeRemoval(d, 0);
    Same(removal.button, "Delete");
    Check(removal.text.find("erased everywhere") == std::string::npos, "an older server keeps the files: no promise to erase");
    Same(RemovedNotice(d, false), "factory-valves is deleted.");
    Check(StorageCell({}).text.empty(), "no storage line when the server does not say");
}

void CheckFilterAndSort() {
    auto all = Datasets();
    const auto names = [&](const Filter& filter) {
        std::string text;
        for (size_t i : Pick(all, filter)) text += (text.empty() ? "" : ",") + all[i].id;
        return text;
    };
    Filter filter;
    Same(names(filter), "valves,leaves,words,pumps");
    filter.text = " PUMP ";
    Same(names(filter), "pumps");
    filter.text = "voice";  // the description counts
    Same(names(filter), "words");
    filter = {};
    filter.trust = TrustLevel::Self;
    Same(names(filter), "valves,leaves,words");  // not what others uploaded
    filter.trust = TrustLevel::Untrusted;
    Same(names(filter), "pumps");
    filter.trust = TrustLevel::Verified;
    Same(names(filter), "");
    all[3].trust_level = TrustLevel::Verified;  // a level that says something about the data stays
    Same(names(filter), "pumps");
    all[3].trust_level = TrustLevel::Self;
    filter = {};
    filter.sort = Column::Trust;
    filter.ascending = false;
    Same(names(filter), "pumps,valves,leaves,words");
    filter = {};
    filter.shared = false;
    Same(names(filter), "valves,leaves,words");
    filter = {};
    filter.sort = Column::Size;
    Same(names(filter), "words,valves,pumps,leaves");
    filter.ascending = false;
    Same(names(filter), "leaves,pumps,valves,words");
    filter.sort = Column::Created;
    Same(names(filter), "valves,leaves,pumps,words");
    filter.sort = Column::Who;
    filter.ascending = true;
    Same(names(filter), "valves,leaves,pumps,words");
    filter.sort = Column::Name;
    Same(names(filter), "valves,leaves,pumps,words");
    std::vector<CloudDatasetInfo> mixed(4);
    for (int i = 0; i < 4; ++i) {
        mixed[i].id = std::to_string(i);
        mixed[i].owned = i == 1 || i == 3;
    }
    OwnFirst(mixed);
    Same(mixed[0].id + mixed[1].id + mixed[2].id + mixed[3].id, "1302");
    Same(LeftOutText(250, 0) + CutListText(250, 0), "");
    Same(LeftOutText(5000, 1234), "Only 5,000 of your 6,234 datasets are listed here.");
    Same(CutListText(5000, 1234), "Only 5,000 of your 6,234 datasets are listed here. The search and the filters look at "
                                  "these only.");
}

void CheckStorageAndSizes() {
    const Cell used = StorageCell({1806 * kMb, 5120 * kMb});
    Same(used.text, "1.8 GB of 5 GB used");
    Check(used.tone == Tone::Dim, "room left: a quiet line");
    Check(StorageCell({5120 * kMb, 5120 * kMb}).tone == Tone::Warning, "a full account is a warning");
    Same(StorageCell({412 * kMb, 0}).text, "412 MB used");  // no limit
    Same(SizeText(0), "0 B");
    Same(SizeText(900), "900 B");
    Same(SizeText(2458), "2.4 KB");
    Same(SizeText(1000 * kMb), "1 GB");
}

void CheckDialog() {
    const auto all = Datasets();
    AccessForm form = FirstForm(all[0]);
    AccessView view = MakeAccess(all[0], form, 0, "me@example.com");
    Same(view.title, "Who can see factory-valves?");
    Check(view.can_save && view.step == SaveStep::OnlyMe && view.save_label == "Save", "private stays private");

    form.who = Who::OnePerson;
    const auto person = [&](const char* email) {
        form.email = email;
        return MakeAccess(all[0], form, 0, "me@example.com");
    };
    for (const char* bad : {"", "  ", "ana", "@example.com", "ana@", "ana@example", "ana@.com", "ana@example.",
                            "a na@example.com", "ana@@example.com"})
        Check(!person(bad).can_save && !person(bad).blocked_reason.empty(), std::string("refused: ") + bad);
    Same(person("Me@Example.com").blocked_reason, "This is your own account.");
    Check(person(" ana@example.com ").can_save && person("ana@example.com").step == SaveStep::Share, "an email is enough");
    Check(Permissions(form) == std::vector<std::string>{"read", "stream"}, "both by default");
    form.download = false;
    Check(MakeAccess(all[0], form, 0, "").can_save && Permissions(form) == std::vector<std::string>{"stream"}, "one is enough");
    form.train = false;
    Check(!MakeAccess(all[0], form, 0, "").can_save, "a share that allows nothing is refused");

    form = {};
    form.who = Who::Everyone;
    const auto publish = [&] { return MakeAccess(all[0], form, 0, ""); };
    Same(publish().save_label, "Make public");
    Same(publish().blocked_reason, "Say what it is, for other people.");
    form.about = " \n ";
    Check(!publish().can_save, "blanks are not a description");
    form.about = "Readings from a valve.";
    Same(publish().blocked_reason, "Choose a license.");
    form.license = "Apache";
    Check(!publish().can_save, "a license outside the list is refused");
    for (const char* license : {"CC0", "CC BY 4.0", "CC BY-NC 4.0", "MIT"}) {
        form.license = license;
        form.rights = false;
        Same(publish().blocked_reason, "Confirm that you have the right to share this data.");
        form.rights = true;
        Check(publish().can_save && publish().step == SaveStep::Publish, std::string("publishes under ") + license);
    }
    form.about = std::string(kMaxDescription, 'a');
    Check(publish().can_save, "500 characters fit");
    form.about += "a";
    Check(!publish().can_save, "501 do not");
    form.about.clear();
    for (size_t i = 0; i < kMaxDescription; ++i) form.about += "\xC3\xA9";  // 1000 bytes, 500 characters
    Check(publish().can_save, "characters are counted, not bytes");
    // What is counted is what is sent: on one line, without blanks around it.
    form.about = "\x1b\n" + std::string(249, 'a') + "\r\n" + std::string(249, 'b') + "\t\v";
    Check(publish().can_save, "500 characters fit, however they were typed");
    Same(Description(form), std::string(249, 'a') + "  " + std::string(249, 'b'));
    form.about = "\v\x1b";
    Same(publish().blocked_reason, "Say what it is, for other people.");
    Check(Licenses().size() == 4, "four licenses");

    // A shared dataset opens on its people; Only me ends every share.
    form = FirstForm(all[1]);
    Check(form.who == Who::OnePerson, "a shared dataset opens on One person");
    form.who = Who::OnlyMe;
    view = MakeAccess(all[1], form, 2, "");
    Check(view.can_save && view.step == SaveStep::OnlyMe, "Only me stops sharing");
    Same(view.only_me_hint, "Private. Saving stops sharing it with 2 people.");

    const ShareRow share = MakeShareRow({"s1", "ana@example.com", {"read", "stream"}, kNow});
    Same(share.who, "ana@example.com");
    Same(share.what, "Download and train, since 24 Dec 2026");
    Same(MakeShareRow({"s2", "", {"stream"}, 0}).what, "Train");
    Same(MakeShareRow({"s3", "", {}, 0}).what, "Download and train");  // none named: both
    Check(!MakeShareRow({"s2", "", {}, 0}).who.empty(), "a share without an email still has a line");
}

void CheckRemoval() {
    const auto all = Datasets();
    const Removal erase = MakeRemoval(all[0], 5120 * kMb);
    Same(erase.title, "Delete factory-valves?");
    Same(erase.text, "It is erased everywhere: the website, the Engine, the command line and every storage computer. "
                     "This cannot be undone.");
    Same(erase.button, "Delete everywhere");
    const Removal leave = MakeRemoval(all[2], 5120 * kMb);
    Same(leave.title, "Remove short-commands from your list?");
    Same(leave.text, "It is public, so it stays available to everyone with an account and still counts towards your "
                     "5 GB. Only CYXWIZ can take it down.");
    Same(leave.button, "Remove from my list");
    // The server says the undo still runs, so a deletion erases the data,
    // whatever this computer's clock says.
    auto undo = all[2];
    undo.undo_until = 1;
    Same(MakeRemoval(undo, 0).button, "Delete everywhere");
    Same(RemovedNotice(all[2], true), "short-commands left your list. It is still public.");
    Same(RemovedNotice(all[0], false), "factory-valves is deleted everywhere.");
}

// Data made from the account's Drive: a deletion leaves the files there.
void CheckRemovalFromDrive() {
    auto d = Datasets()[0];
    d.source_path = "valves/2026";
    Same(MakeRow(d, kNow).remove_label, "Delete");
    const Removal removal = MakeRemoval(d, 5120 * kMb);
    Same(removal.title, "Delete factory-valves?");
    Same(removal.text, "The files stay in your Drive. Nobody else can read them any more.");
    Same(removal.button, "Delete");
    Same(RemovedNotice(d, false), "factory-valves is deleted. Its files are still in your Drive.");
    d.visibility = "public";
    d.undo_until = kNow + kHour;  // public, and still to be undone: the same
    Same(MakeRow(d, kNow).remove_label, "Delete");
    Same(MakeRemoval(d, 0).text, "The files stay in your Drive. Nobody else can read them any more.");
    d.undo_until = 0;  // public for good keeps its own words
    Same(MakeRow(d, kNow).remove_label, "Remove from my list");
    Same(MakeRemoval(d, 0).button, "Remove from my list");
    Same(RemovedNotice(d, true), "factory-valves left your list. It is still public.");

    // From before CyxCloud recorded the folder: the other files may be uploads.
    d = Datasets()[0];
    d.source_path = "/";
    Same(MakeRow(d, kNow).remove_label, "Delete");
    Same(MakeRemoval(d, 0).text,
         "Some of its files are in your Drive and stay there. Any others are erased everywhere, which cannot be undone. "
         "Nobody else can read them any more.");
    Same(MakeRemoval(d, 0).button, "Delete");
    Same(RemovedNotice(d, false), "factory-valves is deleted. Its files in your Drive are still there.");
}

void CheckPublicRows() {
    network::PublicDatasetInfo d;
    d.id = d.cached_dataset_id = "bearing";
    d.name = "bearing-vibration";
    d.description = "Readings from a test motor, healthy and worn.";
    d.version = "1";
    d.license = "CC BY 4.0";
    d.cached = true;
    d.total_size_bytes = 640 * kMb;
    d.file_count = 3;
    d.published_by = "cyxwiz";
    const PublicRow row = MakePublicRow(d, "me", false);
    Same(row.by.text, "cyxwiz");
    Same(row.size.text, "640 MB");
    Same(row.size.help, "3 files");
    Same(row.use_label, "Use for training");
    Check(row.usable && row.can_report && row.facts.empty() && row.links.empty(), "a published row without extras has no Details");
    Check(!MakePublicRow(d, "cyxwiz", false).can_report && MakePublicRow(d, "cyxwiz", false).by.text == "You", "one's own by username");
    Check(MakePublicRow(d, "", true).by.text == "You", "one's own by the list");
    d.published_by.clear();
    Check(MakePublicRow(d, "", false).by.text == "-" && !MakePublicRow(d, "", false).by.help.empty(), "nobody named");

    d.verified_by = {"torchvision", "keras"};
    d.official_url = "https://example.com/bearing";
    d.paper_url = "file:///C:/Windows/system32/calc.exe";
    const PublicRow rich = MakePublicRow(d, "", false);
    Check(rich.facts.size() == 1 && rich.facts[0].value == "torchvision, keras", "who verified it is under Details");
    Check(rich.links.size() == 1 && rich.links[0].label == "Official page", "only web addresses become links");
    d.cached = false;
    const PublicRow absent = MakePublicRow(d, "", false);
    Check(!absent.usable && absent.use_label == "Download" && !absent.use_help.empty(), "no data in CyxCloud: off, and it says why");

    for (const char* good : {"https://example.com/a?b=1&c=2#d", "http://example.com", "HTTPS://example.com/x"})
        Check(IsWebAddress(good), std::string("opens: ") + good);
    for (const char* bad : {"", "https://", "http:example.com", "calc.exe", "C:\\x.exe", "file:///x", "javascript:alert(1)",
                            "https://example.com/ x", "https://example.com/\"&calc", "https://example.com/\n"})
        Check(!IsWebAddress(bad), std::string("does not open: ") + bad);

    const std::vector<network::PublicDatasetInfo> all = {d, d};
    Check(PickPublic(all, "").size() == 2 && PickPublic(all, "WORN").size() == 2 && PickPublic(all, "leaf").empty(),
          "the search covers public datasets too");
}

void CheckMessages() {
    ListState state;
    auto message = InsteadOfRows(state);
    Check(message && message->offer_sign_in && !message->offer_retry, "signed out: the sign-in button");
    Same(message->title, "Sign in to see cloud datasets");
    state.total = state.shown = 3;
    Check(InsteadOfRows(state)->offer_sign_in, "signed out: no rows, even when some are still held");
    state.is_public = true;
    Check(InsteadOfRows(state)->offer_sign_in, "signed out: the public tab shows nothing either");
    state = {};
    state.signed_in = true;
    Check(InsteadOfRows(state)->offer_retry, "no connection: try again");
    state.connected = true;
    Same(InsteadOfRows(state)->title, "Loading datasets...");
    state.last = {CloudProblem::Unreachable, "failed to connect to all addresses"};
    message = InsteadOfRows(state);
    Check(message->offer_retry && message->hint == "CyxCloud did not answer. Check your connection and try again.", "a failed list says so");
    state.last = {};
    state.loaded = true;
    Same(InsteadOfRows(state)->title, "No datasets yet");
    state.is_public = true;
    Same(InsteadOfRows(state)->title, "No public datasets yet");
    // The gateway searches the public ones. Until it has answered, the rows are
    // those of the last search, and none among them says nothing about the rest.
    state.searched = true;
    message = InsteadOfRows(state);
    Same(message->title, "No dataset matches");
    Same(message->hint, "Clear the search to see the list again.");
    state.answered = false;
    for (const size_t total : {0, 2}) {
        state.total = total;
        Same(InsteadOfRows(state)->title, "Searching all public datasets...");
    }
    state.last = {CloudProblem::Unreachable, {}};
    Same(InsteadOfRows(state)->title, "The list could not be loaded");
    Check(InsteadOfRows(state)->offer_retry, "a failed search can be tried again");
    state.shown = 1;
    Check(!InsteadOfRows(state), "rows: the table");
    state = {.signed_in = true, .connected = true, .loaded = true, .total = 2, .searched = true};
    Same(InsteadOfRows(state)->title, "No dataset matches");
    Check(InsteadOfRows(state)->hint.find("Any trust level") != std::string::npos, "one's own list has filters too");

    Same(CutPublicText(499, ""), "");
    Same(CutPublicText(500, ""),
         "The newest 500 public datasets are listed here, and there may be more. The search finds the rest.");
    Same(CutPublicText(500, "leaf"),
         "The newest 500 matches are listed here, and there may be more. A longer search finds the rest.");
}

void CheckOneLine() {
    Same(cyxwiz::OneLineText("a\nb\tc\x1b[2Jd\x7f" "e\xC2\x9B" "f"), "a b c [2Jd e f");
    Same(cyxwiz::OneLineText("\xC3\x96lpumpe \xC2\xB7 \xE2\x82\xAC 5\xC2"), "\xC3\x96lpumpe \xC2\xB7 \xE2\x82\xAC 5\xC2");
}

void CheckSentences() {
    Same(Sentence({}), "");
    Same(Sentence({CloudProblem::Unsupported, ""}), "This CyxCloud server does not support this yet.");
    Same(Sentence({CloudProblem::Unsupported, "unknown method SetDatasetVisibility"}), "This CyxCloud server does not support this yet.");
    Same(Sentence({CloudProblem::Refused, "The 24 hours to undo are over"}), "The 24 hours to undo are over.");
    Same(Sentence({CloudProblem::Refused, "factory-valves is already used."}), "factory-valves is already used.");
    Same(Sentence({CloudProblem::MayBeDone, "Deadline Exceeded"}),
         "CyxCloud did not answer. This may have been done: check the list before you try again.");
    Check(!Sentence({CloudProblem::Refused, " "}).empty() && !Sentence({CloudProblem::Other, ""}).empty() &&
              !Sentence({CloudProblem::SignIn, ""}).empty(), "never an empty message");
    Same(LookupSentence(404, "No CyxWiz account uses this email."), "No CyxWiz account uses this email.");
    Same(LookupSentence(404, ""), "This CyxWiz account server does not support finding people by email yet.");
    Same(LookupSentence(405, ""), "This CyxWiz account server does not support finding people by email yet.");
    Same(LookupSentence(429, "Too many searches. Wait an hour and try again."), "Too many searches. Wait an hour and try again.");
    Check(!LookupSentence(0, "").empty() && !LookupSentence(500, "").empty() && !LookupSentence(401, "").empty(), "every status has words");
}

void CheckNotices() {
    auto d = Datasets()[0];
    Same(SavedNotice(d.name, SaveStep::OnlyMe, ""), "factory-valves is private.");
    Same(NotPrivateNotice(d), "");
    d.visibility = "organization";  // a newer server's word: it is never called private
    Same(NotPrivateNotice(d), "The Engine cannot tell who can see " + d.name + ": this CyxCloud server is newer than it. Update the Engine.");
    d.visibility = "private";
    Same(SavedNotice(d.name, SaveStep::Share, " ana@example.com "), "factory-valves is shared with ana@example.com.");
    Same(PrivateAgainNotice(d), "factory-valves is private again.");
    d.share_count = 1;
    Same(PrivateAgainNotice(d), "factory-valves is private again. You still share it with one person.");
    d.visibility = "public";
    d.undo_until = kNow + 24 * kHour;
    Same(PublishedNotice(d, kNow), "factory-valves is public. You can undo this for 24 hours.");
    Same(NotPrivateNotice(d), "factory-valves is public. To take it back, choose Actions > Make private again on its row.");
    d.undo_until = 0;
    Same(PublishedNotice(d, kNow), "factory-valves is public.");
    Same(NotPrivateNotice(d), "factory-valves is public, and it stays public. Only CYXWIZ can take it down.");
}

// A path inside a dataset starts with the bucket's name on an older gateway
// and without it on a newer one: the same file is found either way.
void CheckFilePaths() {
    for (const char* path : {"user-6712c0ffee12/2026/data.parquet", "u-6712c0ffee12/2026/data.parquet",
                             "user-6712c0ffee12/data.parquet", "2026/data.parquet", "2026\\data.parquet", "data.parquet"})
        Same(cyxwiz::CloudFileName(path), "data.parquet");
    Same(cyxwiz::CloudFileName("user-1/\xD8\xB5\xD9\x88\xD8\xAA.arrow"), "\xD8\xB5\xD9\x88\xD8\xAA.arrow");  // UTF-8
    Same(cyxwiz::CloudFileName("folder/"), "");
    Same(cyxwiz::CloudFileExtensionLower("v1.2/\xD8\xB5.Parquet"), ".parquet");
    Same(cyxwiz::CloudFileExtensionLower("v1.2/readme"), "");
    Same(cyxwiz::CloudFileExtensionLower(".arrow"), "");
    for (const std::string bucket : {"", "user-6712c0ffee12/", "u-6712c0ffee12/"}) {
        std::vector<network::CloudFileInfo> files(4);
        files[0].path = bucket + "notes/readme.txt";
        files[0].size_bytes = 900;
        files[1].path = bucket + "small.parquet";
        files[1].size_bytes = 10;
        files[2].path = bucket + "tables/big.ARROW";
        files[2].size_bytes = 500;
        files[3].path = bucket + "archive.parquet/list.csv";  // the folder's name is not the file's
        files[3].size_bytes = 5000;
        const auto best = TrainingFile(files);
        Check(best && *best == 2, "the largest trainable file, bucket '" + bucket + "'");
        files.resize(1);
        Check(!TrainingFile(files), "no trainable file, bucket '" + bucket + "'");
    }
    Same(NothingToTrainFrom("notes"), "notes has no Arrow IPC or Parquet file. Server nodes train from those only.");
}

void CheckVerified() {
    network::DatasetVerificationResult result;
    result.manifest_valid = result.all_files_valid = true;
    result.computed_trust_level = TrustLevel::Verified;
    result.public_match_name = "MNIST";
    result.public_match_confidence = 0.984;
    result.message = "checked 3 files";
    const auto leaves = Datasets()[1];
    const auto pumps = Datasets()[3];
    const Verified good = MakeVerified(leaves, result);
    Check(good.passed && good.headline == "leaf-photos: every file matches its record.", "passed");
    Same(good.facts[2].value, "Verified");
    result.computed_trust_level = TrustLevel::Self;  // what CyxCloud answers for every upload it does not know
    Same(MakeVerified(leaves, result).facts[2].value, "Self");
    Same(MakeVerified(pumps, result).facts[2].value, "Unknown source");
    for (const Fact& fact : DetailFacts(pumps, kNow))
        if (fact.key == "Trust") Same(fact.value, "Unknown source");
    Check(good.facts.size() == 5 && good.facts[3].value == "MNIST (98% sure)" && good.facts[4].value == "checked 3 files.", "every fact of the check is kept");
    result.all_files_valid = false;
    Check(!MakeVerified(leaves, result).passed, "one damaged file fails it");
    result.all_files_valid = true;
    result.manifest_valid = false;
    Check(!MakeVerified(leaves, result).passed, "a file list that was changed fails it too");
    auto from_drive = Datasets()[2];
    from_drive.source_path = "words/short";
    bool says_where = false;
    for (const Fact& fact : DetailFacts(from_drive, kNow)) says_where |= fact.key == "In your Drive" && fact.value == "words/short";
    Check(says_where, "details say where the files are in Drive");
    from_drive.source_path = "/";
    from_drive.id = "wo\trds";
    for (const Fact& fact : DetailFacts(from_drive, kNow)) {
        if (fact.key == "In your Drive") Same(fact.value, "Some of its files");
        if (fact.key == "ID") Same(fact.value, "wo rds");
    }
    const auto facts = DetailFacts(Datasets()[2], kNow);
    Check(facts.front().value == "One-word voice commands, one second each." && facts.back().value == "words", "details keep the description and the id");
}

}  // namespace

int main() {
    CheckRows();
    CheckUndo();
    CheckOlderServer();
    CheckFilterAndSort();
    CheckStorageAndSizes();
    CheckDialog();
    CheckRemoval();
    CheckRemovalFromDrive();
    CheckPublicRows();
    CheckMessages();
    CheckOneLine();
    CheckSentences();
    CheckNotices();
    CheckFilePaths();
    CheckVerified();
    std::cout << "cloud datasets presentation: all checks passed\n";
    return 0;
}
