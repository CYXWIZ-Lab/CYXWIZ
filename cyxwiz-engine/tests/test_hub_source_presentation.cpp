// The Data Input dialog's Kaggle and Hugging Face sources in words: the
// address, the file list, the question before a large download, the download,
// what the Data Inputs then read, the From line, and the question before a
// file leaves this computer (TOFIX268 slice 268.3).
#include "core/hub_source_presentation.h"

#include "core/cloud_datasets_presentation.h"
#include "core/data_input_parameters.h"
#include "core/path_text.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace hub = cyxwiz::hub;
using namespace cyxwiz::hub_source_view;
using hub::Problem;
using hub::Provider;
using TokenState = cyxwiz::data_sources_view::Token::State;

constexpr uint64_t kMegabyte = 1024 * 1024;
constexpr uint64_t kGigabyte = 1024 * kMegabyte;
constexpr char kSales[] = "example-owner/store-sales";

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

bool Contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// A plugin that reads one format
std::string SignalPlugin(const std::string& path) { return path.ends_with(".sig") ? "Signal file" : ""; }

AskInput Asking(Provider provider, const std::string& typed) {
    AskInput in;
    in.provider = provider;
    in.project_open = true;
    in.typed = typed;
    return in;
}

void CheckAddress() {
    auto v = BuildAsk({});
    Check(!v.can_ask && !v.can_show && v.refusal.action == Action::OpenProject && !v.refusal.action_label.empty(),
          "without a project it only offers to open one");
    Check(v.refusal.text == "Open or create a project first. Downloaded files live in the project's datasets folder.",
          "and says why: " + v.refusal.text);

    v = BuildAsk(Asking(Provider::Kaggle, "  "));
    Check(v.can_ask && !v.can_show && !v.source && !v.show_reason.empty() && !v.refusal.Any(), "an empty field");
    Check(v.read_as == "Dataset" && v.read_as_tone == Tone::Dim, "an empty field is no mistake");
    Check(Contains(v.placeholder, "kaggle.com/datasets/owner/name"), "the example address: " + v.placeholder);

    v = BuildAsk(Asking(Provider::Kaggle, "https://www.kaggle.com/datasets/example-owner/store-sales?resource=download"));
    Check(v.can_show && v.source && v.source->id == kSales && v.read_as == "Dataset" && v.show_reason.empty(), "a dataset's address");
    v = BuildAsk(Asking(Provider::Kaggle, "https://www.kaggle.com/competitions/example-challenge/data"));
    Check(v.can_show && v.source && v.source->kind == hub::Kind::KaggleCompetition && v.read_as == "Competition",
          "a competition's address is read as one");

    // The other provider's address is taken for what it is
    v = BuildAsk(Asking(Provider::Kaggle, "https://huggingface.co/datasets/example-owner/store-sales"));
    Check(v.can_show && v.source && v.source->From() == Provider::HuggingFace && v.read_as == "Dataset on Hugging Face",
          "the other provider's address: " + v.read_as);
    v = BuildAsk(Asking(Provider::HuggingFace, kSales));
    Check(v.can_show && v.source && v.source->From() == Provider::HuggingFace && v.read_as == "Dataset", "a short name");
    Check(Contains(v.placeholder, "huggingface.co"), "its own example address");
    const std::vector<std::string> names(std::begin(kSourceNames), std::end(kSourceNames));
    Check(names.size() == 4 && names[2] == hub::ProviderName(Provider::Kaggle) && names[3] == hub::ProviderName(Provider::HuggingFace),
          "the source switch names them as every other text does");

    v = BuildAsk(Asking(Provider::Kaggle, "https://example.com/data"));
    Check(!v.can_show && !v.source && v.read_as_tone == Tone::Warning && !v.read_as.empty() && v.show_reason == v.read_as,
          "an address of neither is refused in words: " + v.read_as);
    Check(v.read_as_hint.empty(), "with no hint beside it");
}

void CheckToken() {
    for (const auto provider : {Provider::Kaggle, Provider::HuggingFace}) {
        auto in = Asking(provider, kSales);
        auto v = BuildAsk(in);
        Check(v.can_show && v.token.action == Action::OpenPreferences && v.token.tone == Tone::Dim, "no token saved blocks nothing");
        Check(Contains(v.token.text, "None saved. A public dataset needs none"), "and says so: " + v.token.text);
        in.token.state = TokenState::Unreadable;
        v = BuildAsk(in);
        Check(v.can_show && v.token.tone == Tone::Warning && v.token.action == Action::OpenPreferences, "an unreadable token");
        in.token.state = TokenState::Saved;
        Check(BuildAsk(in).token.text == "Saved", "a short token shows no letters");
        in.token.ending = "c93f";
        v = BuildAsk(in);
        Check(v.token.text == "Saved, ends in c93f" && v.token.tone == Tone::Success && v.token.action == Action::None,
              "a saved token: " + v.token.text);
    }
}

void CheckReadingTheList() {
    auto in = Asking(Provider::Kaggle, kSales);
    in.failure = {Problem::Other, "An older refusal.", {}};
    in.listing = true;
    auto v = BuildAsk(in);
    Check(!v.can_show && !v.show_reason.empty() && v.status == "Reading the file list" && !v.refusal.Any(),
          "while the list is read: " + v.status);
    in.progress.files_listed = 1200;
    Check(BuildAsk(in).status == "Reading the file list: 1,200 files so far", "how many so far: " + BuildAsk(in).status);
    in.progress.wait_asked = 30;
    in.progress.wait_seconds = 21;
    v = BuildAsk(in);
    Check(Contains(v.status, "Kaggle asks to wait 30 seconds") && Contains(v.status, "Waiting 21 s"), "a wait: " + v.status);
}

void CheckRefusals() {
    Check(!Refusal({}).Any(), "no failure, no words");
    struct Case {
        hub::Failure failure;
        Action action;
        const char* label;
    };
    const std::string page = "https://www.kaggle.com/datasets/example-owner/store-sales";
    const std::string rules = "https://www.kaggle.com/competitions/example-challenge/rules";
    const std::vector<Case> cases = {
        {{Problem::Token, "Kaggle needs a token of your own.", hub::kKaggleTokenPage}, Action::OpenPreferences, kPreferencesLink},
        {{Problem::RulesNotAccepted, "Accept the rules.", rules}, Action::OpenPage, "Open the rules page"},
        {{Problem::AccessNotGranted, "It may be private.", page}, Action::OpenPage, "Open the dataset page"},
        {{Problem::NotFound, "No such dataset.", {}}, Action::None, ""},
        {{Problem::NoFiles, "There are no files to download.", page}, Action::OpenPage, "Open the dataset page"},
        {{Problem::TooManyRequests, "Wait 40 seconds.", {}}, Action::None, ""},
        {{Problem::Other, "The server could not be reached.", {}}, Action::None, ""},
    };
    for (const auto& c : cases) {
        const auto notice = Refusal(c.failure);
        Check(notice.text == c.failure.message && notice.action == c.action && notice.action_label == c.label,
              "a refusal: " + c.failure.message);
        Check(notice.url == (c.action == Action::OpenPage ? c.failure.link : ""), "its page: " + notice.url);
        Check(notice.tone == (c.failure.problem == Problem::Other ? Tone::Error : Tone::Warning), "its tone");
        auto in = Asking(Provider::Kaggle, kSales);
        in.failure = c.failure;
        const auto v = BuildAsk(in);
        Check(v.refusal.text == c.failure.message && v.can_show, "it stands under the address, which can be asked again");
    }
}

using Files = std::vector<std::pair<std::string, std::optional<uint64_t>>>;

hub::Listing MakeListing(const Files& files) {
    hub::Listing listing;
    for (const auto& [path, bytes] : files) listing.files.push_back({path, {}, bytes});
    return listing;
}

void CheckRows() {
    struct Case {
        const char* name;
        Reading as;
        const char* words;  // a part of them
    };
    const std::vector<Case> cases = {
        {"data/Sales.CSV", Reading::Table, "CSV table"},
        {"sales.tsv", Reading::Table, "TSV table"},
        {"part-0.parquet", Reading::Table, "Parquet table"},
        {"rows.jsonl", Reading::Table, "JSON Lines"},
        {"rows.json", Reading::Table, "when each line is one record"},
        {"notes.txt", Reading::Text, "Text file"},
        {"README.md", Reading::About, "about the dataset"},
        {"docs/Licence.txt", Reading::About, "about the dataset"},
        {"readings.txt", Reading::Text, "Text file"},
        {"photos/1.png", Reading::Image, "Image"},
        {"clips/1.wav", Reading::Audio, "Recording"},
        {"photos.zip", Reading::Zip, "unpacked into a folder"},
        {"sales.xlsx", Reading::None, "cannot read this format"},
        {"scan.sig", Reading::Table, "Signal file (plugin)"},
        {"model.xyz", Reading::Unknown, "Type not known"},
        {"database.sqlite", Reading::Unknown, "downloaded without a Data Input, unless it is ticked alone"},
        {".gitattributes", Reading::Unknown, "Type not known"},
        {"LICENSE", Reading::Unknown, "Type not known"},
        {"odd.caf\xc3\xa9", Reading::Unknown, "Type not known"},
    };
    Files files;
    for (const auto& c : cases) files.emplace_back(c.name, uint64_t{1536});
    files.back().second.reset();
    const auto listing = MakeListing(files);
    const auto rows = BuildRows(listing, SignalPlugin);
    Check(rows.size() == cases.size(), "a row for each file");
    for (size_t i = 0; i < rows.size(); ++i) {
        Check(rows[i].as == cases[i].as && Contains(rows[i].words, cases[i].words),
              std::string("how ") + cases[i].name + " is read: " + rows[i].words);
        // Nobody looked into it: it can as well be a database
        Check(rows[i].as != Reading::Unknown || !Contains(rows[i].words, "text"), "nothing is said of what is in it: " + rows[i].words);
        const auto size = SizeText(listing.files[i]);
        Check(size == (i + 1 < rows.size() ? "1.5 KB" : "Not given"), "its size: " + size);
    }
    for (const auto as : {Reading::Table, Reading::Text, Reading::Image, Reading::Audio, Reading::Zip})
        Check(IsData(as), "the heading's box ticks data");
    for (const auto as : {Reading::None, Reading::About, Reading::Unknown}) Check(!IsData(as), "and nothing else");
    Check(BuildRows(MakeListing({{"scan.sig", uint64_t{1}}}), {}).front().as == Reading::Unknown, "without the plugin its type is not known");
}

// The list and the ticks of one choice
struct Picked {
    hub::FileList list;
    Choice choice;

    Picked(const Files& files, const std::vector<bool>& ticked) {
        list.source = {hub::Kind::KaggleDataset, kSales, "3"};
        list.details.license = "CC BY 4.0";
        list.listing = MakeListing(files);
        choice = Choose(list.listing, BuildRows(list.listing, {}), ticked);
    }
    FilesInput In() const {
        FilesInput in;
        in.list = &list;
        in.choice = &choice;
        in.folder = "datasets/kaggle/example-owner--store-sales/3";
        in.free_bytes = 100 * kGigabyte;
        return in;
    }
};

void CheckFiles() {
    const Picked none({{"sales.csv", kMegabyte}, {"book.xlsx", kMegabyte}}, {false, true});
    auto v = BuildFiles(none.In());
    Check(none.choice.places.empty(), "a file that no Data Input reads is not taken, ticked or not");
    Check(!v.can_download && v.chosen == "No file ticked" && !v.download_reason.empty(), "nothing is ticked");
    Check(v.facts == "version 3 \xC2\xB7 licence CC BY 4.0", "the facts: " + v.facts);
    Check(v.rules_url == "https://www.kaggle.com/datasets/example-owner/store-sales" && !v.rules_label.empty(), "the rules page");
    Check(v.target == "Goes to datasets/kaggle/example-owner--store-sales/3 \xC2\xB7 100.0 GB free on this disk",
          "where they go: " + v.target);
    Check(v.notes.empty() && v.over_limit.empty() && v.question.empty() && !v.refusal.Any(), "and nothing else");

    Picked two({{"sales.csv", 48 * kMegabyte}, {"stores.csv", kMegabyte}, {"open.csv", std::nullopt}}, {true, true, false});
    v = BuildFiles(two.In());
    Check(v.can_download && v.download_reason.empty() && v.chosen == "2 files ticked \xC2\xB7 49.0 MB", "two files: " + v.chosen);
    Picked open({{"sales.csv", kMegabyte}, {"open.csv", std::nullopt}}, {true, true});
    Check(BuildFiles(open.In()).chosen == "2 files ticked \xC2\xB7 1.0 MB and 1 file whose size is not given",
          "a size that is not given: " + BuildFiles(open.In()).chosen);
    Picked only({{"open.csv", std::nullopt}}, {true});
    Check(BuildFiles(only.In()).chosen == "1 file ticked \xC2\xB7 size not given", "no size at all");
    auto unknown_disk = only.In();
    unknown_disk.free_bytes.reset();
    Check(!Contains(BuildFiles(unknown_disk).target, "free") && BuildFiles(unknown_disk).can_download, "a disk that does not say");

    // What the source is
    two.list.details.license.clear();
    Check(BuildFiles(two.In()).facts == "version 3 \xC2\xB7 licence not named", "no licence");
    two.list.source = {hub::Kind::KaggleCompetition, "example-challenge", {}};
    two.list.listing.newest = "2026-12-30";
    v = BuildFiles(two.In());
    Check(v.facts == "files of 2026-12-30 \xC2\xB7 the competition's rules" && v.rules_url.ends_with("/example-challenge/rules"),
          "a competition: " + v.facts);
    two.list.source = {hub::Kind::HuggingFaceDataset, kSales, std::string(40, 'a')};
    two.list.parquet_copy = true;
    two.list.listing.left_out = 2;
    v = BuildFiles(two.In());
    Check(v.facts.starts_with("revision aaaaaaa \xC2\xB7"), "a commit by its first letters: " + v.facts);
    Check(v.notes.size() == 2 && Contains(v.notes[0], "Parquet copy") && Contains(v.notes[1], "2 files are not listed") &&
              Contains(v.notes[1], hub::kOriginFileName),
          "notes about the list");
    Check(VersionText(Provider::HuggingFace, "main") == "revision main" && VersionText(Provider::Kaggle, "").empty(), "other versions");
}

void CheckLimits() {
    Check(LimitBytes(2) == 2 * kGigabyte && LimitBytes(-1) == 0, "the limit in bytes");
    Picked exact({{"a.csv", 2 * kGigabyte}}, {true});
    Check(!IsOverLimit(exact.choice, 2), "exactly the limit does not ask");

    Picked one({{"data/large.csv", 3 * kGigabyte}}, {true});
    auto in = one.In();
    auto v = BuildFiles(in);
    Check(IsOverLimit(one.choice, 2) && v.can_download && v.question.empty(), "over the limit can still be asked for");
    Check(v.over_limit.starts_with("large.csv is over your limit of 2 GB."), "and says so first: " + v.over_limit);
    in.asking = true;
    v = BuildFiles(in);
    Check(v.question == "large.csv is 3.0 GB, over your limit of 2 GB. Download it anyway?", "the question: " + v.question);
    in.ask_above_gb = 5;
    Check(BuildFiles(in).over_limit.empty(), "a higher limit");

    Picked many({{"a.csv", kGigabyte + kGigabyte / 2}, {"b.csv", kGigabyte + kGigabyte / 2}}, {true, true});
    in = many.In();
    in.asking = true;
    v = BuildFiles(in);
    Check(v.over_limit.starts_with("These 2 files are over your limit") &&
              v.question == "These 2 files are 3.0 GB, over your limit of 2 GB. Download them anyway?",
          "several files that are over it together: " + v.question);

    // One whose size nobody gave
    Picked open({{"open.csv", std::nullopt}}, {true});
    in = open.In();
    in.over_limit = "data/open.csv";
    v = BuildFiles(in);
    Check(v.can_download && Contains(v.question, "open.csv is larger than your limit of 2 GB") && Contains(v.question, "Kaggle did not say so"),
          "a file that grew past it: " + v.question);

    // More than the disk holds is refused, asked or not
    in = one.In();
    in.free_bytes = kGigabyte;
    in.asking = true;
    v = BuildFiles(in);
    Check(!v.can_download && v.question.empty() && v.refusal.tone == Tone::Warning, "no room on the disk");
    Check(v.download_reason == "This file needs 3.0 GB and this disk has 1.0 GB free. Untick files or free some space.",
          "and says how much: " + v.download_reason);
    // Unless some of it can be here already: the download knows how much
    in.some_here = true;
    in.asking = false;
    v = BuildFiles(in);
    Check(v.can_download && v.download_reason.empty() && !v.refusal.Any(), "what is here may need no room");

    // Sizes that no disk has do not add up to a small number
    const uint64_t huge = UINT64_MAX - kMegabyte;
    Picked absurd({{"a.csv", huge}, {"b.csv", huge}}, {true, true});
    Check(absurd.choice.bytes == UINT64_MAX && IsOverLimit(absurd.choice, 2) && !BuildFiles(absurd.In()).can_download,
          "absurd sizes are asked about and refused");

    in = one.In();
    in.failure = {Problem::Other, "The connection was cut.", {}};
    v = BuildFiles(in);
    Check(v.refusal.text == "The connection was cut." && v.can_download, "a failed download can be tried again");
}

void CheckDownload() {
    DownloadInput in;
    in.source = {hub::Kind::KaggleDataset, kSales, "3"};
    in.progress.step = hub::Step::Download;
    in.progress.file = "data/sales.csv";
    in.progress.file_number = 1;
    in.progress.file_count = 1;
    in.progress.bytes_done = 24 * kMegabyte;
    in.progress.bytes_total = 48 * kMegabyte;
    auto v = BuildDownload(in);
    Check(v.title == "Downloading example-owner/store-sales from Kaggle" && v.can_cancel && v.wait.empty(), "the title: " + v.title);
    Check(v.fraction == 0.5f && v.line == "24.0 MB of 48.0 MB \xC2\xB7 file sales.csv", "the line: " + v.line);
    in.bytes_per_second = 6.0 * static_cast<double>(kMegabyte);
    in.progress.file_count = 3;
    Check(BuildDownload(in).line == "24.0 MB of 48.0 MB \xC2\xB7 6.0 MB a second \xC2\xB7 file sales.csv (1 of 3)",
          "speed and place: " + BuildDownload(in).line);

    // Larger than the list said, and no size at all
    in.progress.bytes_done = 50 * kMegabyte;
    v = BuildDownload(in);
    Check(v.fraction == 1.0f && !Contains(v.line, " of 48"), "more than was announced: " + v.line);
    in.progress.bytes_total = 0;
    Check(BuildDownload(in).fraction == 0.0f, "no size, no fraction");

    in.progress.wait_asked = 60;
    in.progress.wait_seconds = 12;
    v = BuildDownload(in);
    Check(Contains(v.wait, "Kaggle asks to wait 60 seconds") && Contains(v.wait, "waits once") && v.can_cancel, "a wait: " + v.wait);
    in.progress.wait_seconds = 0;

    in.progress.step = hub::Step::Check;
    Check(BuildDownload(in).line.starts_with("Checking sales.csv (1 of 3)"), "a file that is here");
    in.progress.step = hub::Step::Unpack;
    in.progress.unpacked = 1;
    Check(BuildDownload(in).line.ends_with("1 file so far"), "unpacking: " + BuildDownload(in).line);
    in.cancelling = true;
    v = BuildDownload(in);
    Check(!v.can_cancel && Contains(v.line, "kept for the next time, unless Kaggle gives no version"), "stopping: " + v.line);
}

// The rows in Background Tasks
void CheckTasks() {
    const hub::Source source{hub::Kind::HuggingFaceDataset, kSales, {}};
    Check(ListTaskName(source) == "Listing the files of example-owner/store-sales (Hugging Face)", "the list: " + ListTaskName(source));
    Check(DownloadTaskName(source) == "Downloading example-owner/store-sales (Hugging Face)", "the download: " + DownloadTaskName(source));
    hub::DownloadResult result;
    result.files.resize(1);
    Check(Contains(DownloadTaskEnd(result), "takes the file when its dialog is open"), "one file: " + DownloadTaskEnd(result));
    result.files.resize(3);
    Check(Contains(DownloadTaskEnd(result), "further Data Inputs are made then"),
          "several wait for the dialog: " + DownloadTaskEnd(result));
    result.over_limit = "large.csv";
    Check(Contains(DownloadTaskEnd(result), "size limit") && !Contains(DownloadTaskEnd(result), "Downloaded"),
          "one that stopped at the limit: " + DownloadTaskEnd(result));
}

hub::SavedFile Saved(const fs::path& folder, const std::string& path, std::vector<std::string> members = {}) {
    hub::SavedFile file;
    file.path = path;
    file.place = folder / cyxwiz::PathFromText(path);
    if (!members.empty()) {
        file.folder = file.place;
        file.folder.replace_extension();
        file.members = std::move(members);
    }
    return file;
}

void CheckHandOver() {
    hub::DownloadResult result;
    result.folder = fs::path("data") / "3";
    const auto same = [](const fs::path& a, const fs::path& b) { return a.lexically_normal() == b.lexically_normal(); };

    // A Data Input for each table, one for all the images on the folder they share
    result.files = {Saved(result.folder, "sales.csv"), Saved(result.folder, "photos/a/1.png"), Saved(result.folder, "stores.csv"),
                    Saved(result.folder, "photos/b/2.jpg"), Saved(result.folder, "clips/1.wav")};
    auto handed = HandOver(result, {});
    auto& inputs = handed.inputs;
    Check(inputs.size() == 4 && handed.unknown.empty() && handed.too_long.empty(), "four inputs for five files");
    Check(!inputs[0].folder && inputs[0].name == "sales.csv" && inputs[0].file == "sales.csv" && inputs[0].holds == Reading::Table &&
              same(inputs[0].place, result.files[0].place),
          "the first is the first file");
    Check(inputs[1].folder && inputs[1].name == "photos" && inputs[1].file == "photos/" && inputs[1].holds == Reading::Image &&
              !inputs[1].flat && same(inputs[1].place, result.folder / "photos"),
          "the images' folder, whose folders are the classes");
    Check(inputs[2].name == "stores.csv" && inputs[3].folder && inputs[3].name == "clips" && inputs[3].holds == Reading::Audio &&
              inputs[3].flat,
          "the rest in order, the recordings in a flat folder");
    auto lines = BuildDone(result, handed).lines;
    Check(lines.size() == 1 && Contains(lines[0], "photos, stores.csv, clips") && Contains(lines[0], "Data Input of its own"),
          "the others are named: " + (lines.empty() ? std::string() : lines[0]));

    // Two files of one name are named with their folders
    result.files = {Saved(result.folder, "raw/train.csv"), Saved(result.folder, "clean/train.csv"), Saved(result.folder, "notes.csv")};
    handed = HandOver(result, {});
    lines = BuildDone(result, handed).lines;
    Check(lines.size() == 1 && Contains(lines[0], "clean/train.csv, notes.csv"),
          "the place tells them apart: " + (lines.empty() ? std::string() : lines[0]));

    // Images beside each other at the top: the dataset's own folder
    result.files = {Saved(result.folder, "1.png"), Saved(result.folder, "2.png")};
    handed = HandOver(result, {});
    Check(inputs.size() == 1 && inputs[0].folder && inputs[0].flat && inputs[0].file.empty() &&
              same(inputs[0].place, result.folder) && inputs[0].name == "the images",
          "images with no folder of their own");

    // ZIPs: the folder of the media, the first table, the only text, all texts
    struct Case {
        std::vector<std::string> members;
        const char* place;  // "" is the ZIP's folder
        Reading holds;
        bool folder;
        bool flat;    // of a folder
        size_t left;  // what a Data Input could read besides
    };
    const std::vector<Case> cases = {
        {{"train/a/1.png", "train/b/2.png", "labels.csv", "__MACOSX/train/a/._1.png"}, "train", Reading::Image, true, false, 1},
        {{"b.csv", "c.csv", "a.txt", "logo.png", "README.md"}, "b.csv", Reading::Table, false, false, 3},
        {{"book/text.txt"}, "book/text.txt", Reading::Text, false, false, 0},
        {{"texts/a/1.txt", "texts/b/2.txt"}, "texts", Reading::Text, true, false, 0},
        {{"clips/1.wav", "clips/2.wav"}, "clips", Reading::Audio, true, true, 0},
        {{"model.xyz"}, "", Reading::Unknown, true, true, 0},
    };
    for (const auto& c : cases) {
        result.files = {Saved(result.folder, "all.zip", c.members)};
        handed = HandOver(result, {});
        const auto unpacked = result.folder / "all";
        const std::string place = c.place;
        Check(inputs.size() == 1 && inputs[0].folder == c.folder && inputs[0].left == c.left && inputs[0].name == "all.zip" &&
                  inputs[0].file == "all.zip" && inputs[0].holds == c.holds && (!c.folder || inputs[0].flat == c.flat) &&
                  same(inputs[0].place, place.empty() ? unpacked : unpacked / place),
              "a ZIP with " + c.members.front() + ": " + cyxwiz::PathText(inputs[0].place));
    }
    result.files = {Saved(result.folder, "all.zip", {"b.csv", "c.csv"})};
    lines = BuildDone(result, HandOver(result, {})).lines;
    Check(lines.size() == 1 && Contains(lines[0], "holds 1 file more"), "what a ZIP still holds");

    // Nothing had to be downloaded
    result.files = {Saved(result.folder, "sales.csv")};
    result.files[0].was_here = true;
    lines = BuildDone(result, HandOver(result, {})).lines;
    Check(lines.size() == 1 && lines[0] == "sales.csv is here already and unchanged, so nothing was downloaded.", "it was here");

    // A table in many files does not fill the canvas
    result.files.clear();
    for (size_t i = 0; i < kMostNewInputs + 4; ++i) result.files.push_back(Saved(result.folder, "part-" + std::to_string(i) + ".csv"));
    handed = HandOver(result, {});
    lines = BuildDone(result, handed).lines;
    Check(inputs.size() == kMostNewInputs + 4 && lines.size() == 2, "many files");
    Check(Contains(lines[0], "and 15 more") && lines[1].starts_with("3 files more got no Data Input"), "are said: " + lines[1]);
}

// A file whose name does not say what it is becomes no node nobody can load
void CheckUnknownTypes() {
    hub::DownloadResult result;
    result.folder = fs::path("data") / "3";
    const auto sales = Saved(result.folder, "sales.csv");
    const auto database = Saved(result.folder, "data/database.sqlite");
    const auto model = Saved(result.folder, "model.zip", {"model.xyz"});

    result.files = {database, sales, model};
    auto handed = HandOver(result, {});
    Check(handed.inputs.size() == 1 && handed.inputs[0].name == "sales.csv", "only the table gets a Data Input, wherever it stands");
    const auto done = BuildDone(result, handed);
    Check(done.lines.size() == 1 && Contains(done.lines[0], "without a Data Input, because the type is not known") &&
              Contains(done.lines[0], "database.sqlite, the files of model.zip") && done.warnings.empty(),
          "the others are named: " + done.lines[0]);

    // True as well when they were here before
    result.files.push_back(Saved(result.folder, "stores.csv"));
    for (auto& file : result.files) file.was_here = true;
    const auto again = BuildDone(result, HandOver(result, {})).lines;
    Check(again.size() == 3 && Contains(again[0], "nothing was downloaded") && Contains(again[1], "stores.csv") &&
              again[2] == done.lines[0],
          "three lines: " + again.front());
    for (const size_t line : {size_t{1}, size_t{2}}) Check(!Contains(again[line], "ownloaded"), "none of them says the opposite: " + again[line]);

    result.files = {database, model};
    handed = HandOver(result, {});
    Check(handed.inputs.empty() && handed.unknown.size() == 2, "two of them: the Data Input keeps the source it has");

    result.files = {database};
    handed = HandOver(result, {});
    Check(handed.inputs.size() == 1 && handed.inputs[0].holds == Reading::Unknown && !handed.inputs[0].folder && handed.unknown.empty(),
          "ticked alone it is this Data Input's source");

    // One that is beside the data and was ticked by hand is read as a text
    result.files = {sales, Saved(result.folder, "README.md")};
    Check(HandOver(result, {}).inputs.size() == 2, "a README ticked by hand");
}

// A Data Input that could not open its file is not made either
void CheckLongPaths() {
    hub::DownloadResult result;
    result.folder = fs::path("data") / "3";
    const std::string deep = std::string(600, 'd') + ".csv";
    result.files = {Saved(result.folder, "all.zip", {deep, "short.csv"})};
    auto handed = HandOver(result, {});
    Check(handed.inputs.size() == 1 && handed.inputs[0].place.filename() == "short.csv" && handed.inputs[0].left == 0,
          "the file that can be opened is taken");
    Check(handed.too_long.size() == 1 && handed.too_long[0] == "all.zip", "and the ZIP is named");
    const auto warnings = BuildDone(result, handed).warnings;
    Check(warnings.size() == 1 && Contains(warnings[0], "all.zip holds files whose path is too long") &&
              Contains(warnings[0], "shorter path"),
          "in words: " + (warnings.empty() ? std::string() : warnings[0]));

    result.files = {Saved(result.folder, "all.zip", {deep})};
    handed = HandOver(result, {});
    Check(handed.inputs.empty() && handed.unknown.empty() && !BuildDone(result, handed).warnings.empty(), "none that can be opened");
}

// A ZIP that cannot be unpacked is kept and said, and the other files are used as ever
void CheckKeptZips() {
    hub::DownloadResult result;
    result.folder = fs::path("data") / "3";
    const std::string why = "The ZIP file is locked with a password, which the Engine does not open.";
    const std::string sentence = "raw/locked.zip was kept as it is. It was not unpacked: " + why;
    auto locked = Saved(result.folder, "raw/locked.zip");
    locked.not_unpacked = why;
    const std::vector<std::string> said = {sentence};

    result.files = {locked, Saved(result.folder, "sales.csv")};
    auto handed = HandOver(result, {});
    Check(handed.inputs.size() == 1 && handed.inputs[0].name == "sales.csv" && handed.unknown.empty() && handed.too_long.empty(),
          "the good file is this Data Input's, and the ZIP is no file to open");
    auto done = BuildDone(result, handed);
    Check(done.lines.empty() && done.warnings == said, "the ZIP is said: " + (done.warnings.empty() ? std::string() : done.warnings[0]));
    Check(DownloadTaskEnd(result) == "Downloaded. The Data Input takes the file when its dialog is open. " + sentence,
          "in Background Tasks too: " + DownloadTaskEnd(result));
    // Download again takes no new files: nothing is handed over, and it is said all the same
    Check(BuildDone(result, {}).warnings == said, "without files to hand over");

    // It came alone
    result.files = {locked};
    handed = HandOver(result, {});
    Check(handed.inputs.empty() && handed.unknown.empty() && handed.too_long.empty(), "nothing to open");
    Check(DownloadTaskEnd(result) == "Downloaded. " + sentence, "and no file is promised: " + DownloadTaskEnd(result));

    // It was unpacked once, and what is missing now does not come back: the rest is still read
    auto partly = Saved(result.folder, "all.zip", {"b.csv"});
    partly.not_unpacked = why;
    result.files = {partly};
    handed = HandOver(result, {});
    done = BuildDone(result, handed);
    Check(handed.inputs.size() == 1 && handed.inputs[0].place.filename() == "b.csv", "what is in its folder is used");
    Check(done.warnings.size() == 1 &&
              done.warnings[0] == "all.zip was kept as it is. Files missing from its folder could not be put back: " + why,
          "and the rest is said: " + (done.warnings.empty() ? std::string() : done.warnings[0]));
    Check(Contains(DownloadTaskEnd(result), "takes the file when its dialog is open. all.zip was kept"), "in Background Tasks too");

    // Many of them do not fill the dialog
    result.files.assign(7, locked);
    done = BuildDone(result, HandOver(result, {}));
    Check(done.warnings.size() == 6 && done.warnings[4] == sentence &&
              done.warnings[5] == "2 more ZIP files were kept as well and not unpacked.",
          "the first ones, and how many more: " + (done.warnings.empty() ? std::string() : done.warnings.back()));
}

void CheckOffer() {
    const hub::Source source{hub::Kind::KaggleDataset, kSales, "3"};
    Check(BuildOffer(source, 1) ==
              "1 file of example-owner/store-sales is downloaded from Kaggle. This Data Input does not use it.",
          "one file: " + BuildOffer(source, 1));
    Check(Contains(BuildOffer(source, 12), "12 files of example-owner/store-sales are downloaded") &&
              BuildOffer(source, 12).ends_with("does not use them."),
          "several: " + BuildOffer(source, 12));
}

void CheckOrigin() {
    hub::Downloaded downloaded;
    downloaded.provider = "kaggle";
    downloaded.id = kSales;
    downloaded.version = "3";
    downloaded.license = "CC BY 4.0";
    downloaded.file = "data/sales.csv";
    const auto settings = OriginSettings(downloaded);
    Check(settings.size() == cyxwiz::data_input_origin::kKeys.size(), "provider, name, version and file");
    for (const auto& [key, value] : settings) {
        Check(cyxwiz::data_input_origin::IsKey(key), "a setting of its own: " + key);
        Check(!Contains(value, "://") && !Contains(value, "?"), "never a web address: " + value);
    }

    Check(BuildOrigin({}).from.empty(), "a file from elsewhere has no From line");
    OriginInput in;
    in.provider = "kaggle";
    in.id = kSales;
    in.version = "3";
    auto v = BuildOrigin(in);
    Check(v.from == "Kaggle: example-owner/store-sales, version 3" && v.can_download_again && v.missing.empty(), "the line: " + v.from);
    in.downloaded_at = 1798632000;
    Check(BuildOrigin(in).from == v.from + ", downloaded " + cyxwiz::cloud_datasets_view::DayText(in.downloaded_at),
          "with its day: " + BuildOrigin(in).from);
    in.busy = true;
    Check(!BuildOrigin(in).can_download_again && !BuildOrigin(in).again_tip.empty(), "not while it loads");
    in.busy = false;
    in.there = false;
    Check(Contains(BuildOrigin(in).missing, "Download again gets it from Kaggle"), "a file that is not here");
    // A graph is somebody's file: what it names need not be a dataset
    in.id = "../../elsewhere";
    v = BuildOrigin(in);
    Check(!v.can_download_again && !Contains(v.missing, "Download again"), "no request is made of a name that is none");
    in.provider = "elsewhere";
    Check(BuildOrigin(in).from.empty(), "an unknown provider");
}

void CheckSendQuestion() {
    using cyxwiz::SentFile;
    const SentFile sales{"sales.csv", "kaggle", kSales, "sales.csv", "CC BY 4.0"};
    auto q = BuildSendQuestion({sales}, "lab-node-2");
    Check(q.title == "Send this file to another computer?" && q.confirm == "Send the file", "one file: " + q.title);
    Check(q.lines.size() == 2 &&
              q.lines[0] == "sales.csv was downloaded from Kaggle (example-owner/store-sales, licence CC BY 4.0)." &&
              q.lines[1] == "Training on the Server Node \"lab-node-2\" sends the file to that computer.",
          "it names the source, the licence and the computer: " + q.lines.front());
    Check(q.rules_url == "https://www.kaggle.com/datasets/example-owner/store-sales", "and leads to the rules: " + q.rules_url);

    // Two files of one name are told apart
    const SentFile train{"data.csv", "kaggle", kSales, "train/data.csv", "CC BY 4.0"};
    const SentFile test{"data.csv", "kaggle", kSales, "test/data.csv", "CC BY 4.0"};
    q = BuildSendQuestion({train, test}, "");
    Check(q.lines.size() == 3 &&
              q.lines[0] == "data.csv was downloaded from Kaggle (example-owner/store-sales: train/data.csv, licence CC BY 4.0)." &&
              Contains(q.lines[1], "example-owner/store-sales: test/data.csv,"),
          "each with its place in the dataset: " + q.lines[0]);

    // What only the graph says of a file can lack its place
    const SentFile entry{"train.csv", "kaggle", "example-challenge", "train.csv", "Competition rules"};
    const SentFile photos{"photos", "huggingface", kSales, "", ""};
    q = BuildSendQuestion({entry, photos}, "");
    Check(q.lines.size() == 3 && Contains(q.lines[0], "example-challenge, the competition's rules") &&
              Contains(q.lines[1], "Hugging Face (example-owner/store-sales, licence not named)") && Contains(q.lines[2], "a Server Node"),
          "two files: " + q.lines[1]);
    Check(q.confirm == "Send the files" && q.rules_url.ends_with("/example-challenge/rules"), "the first one's rules");
}

}  // namespace

int main() {
    CheckAddress();
    CheckToken();
    CheckReadingTheList();
    CheckRefusals();
    CheckRows();
    CheckFiles();
    CheckLimits();
    CheckDownload();
    CheckTasks();
    CheckHandOver();
    CheckUnknownTypes();
    CheckLongPaths();
    CheckKeptZips();
    CheckOffer();
    CheckOrigin();
    CheckSendQuestion();
    std::cout << "hub source presentation: address, files, limits, download, hand-over, origin, question. OK\n";
    return 0;
}
