#include "hub_source_presentation.h"

#include "audio_formats.h"
#include "cloud_datasets_presentation.h"
#include "data_input_formats.h"
#include "data_input_parameters.h"
#include "data_input_presentation.h"
#include "image_formats.h"
#include "path_text.h"
#include "portable_name.h"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <string_view>

namespace cyxwiz::hub_source_view {

namespace {

using data_input_view::FormatCount;
using data_input_view::FormatSize;
using hub::Failure;
using hub::Kind;
using hub::Problem;
using hub::Provider;

constexpr char kDot[] = " \xC2\xB7 ";
constexpr char kReadTheRules[] = "Read the rules";
constexpr size_t kNamesShown = 5;

std::string LastPart(std::string_view path) { return std::string(LastPathPart(path)); }

// "csv" for "a/Sales.CSV"; "" for a name without a type, such as ".gitattributes"
std::string TypeOf(const std::string& path) {
    const auto name = LastPathPart(path);
    const auto dot = name.rfind('.');
    if (dot == std::string_view::npos || dot == 0) return {};
    const auto type = AsciiLower(name.substr(dot + 1));
    // No format has other letters, and the check for one need not take them
    const bool plain = std::all_of(type.begin(), type.end(), [](char c) { return c > ' ' && c <= '~'; });
    return plain ? type : std::string();
}

// "README.md", "license.txt": a text that is beside the data
bool IsAboutTheData(const std::string& path) {
    const auto name = LastPathPart(path);
    const auto word = AsciiLower(name.substr(0, name.find('.')));
    for (const std::string_view about : {"readme", "license", "licence", "copying", "notice", "changelog", "citation"})
        if (word == about) return true;
    return false;
}

// By the name, as the dialog itself decides it (data_input_formats.h and the
// types a folder scan looks for)
FileRow ReadingOf(const std::string& path, const PluginFormat& plugin_format) {
    const auto type = TypeOf(path);
    if (type == "zip") return {Reading::Zip, "ZIP: unpacked into a folder"};
    if (image_formats::IsImageExtension(type)) return {Reading::Image, "Image, read with the others of its folder"};
    if (audio_formats::IsReadExtension(type)) return {Reading::Audio, "Recording, read with the others of its folder"};
    if (type == "txt" || type == "text" || type == "md") {
        if (IsAboutTheData(path)) return {Reading::About, "Text file about the dataset"};
        return {Reading::Text, "Text file"};
    }
    const auto* format = type.empty() ? nullptr : data_input::DetectFormat("file." + type);
    if (format && data_input::Runnable(*format)) {
        if (type == "json") return {Reading::Table, "JSON Lines table, when each line is one record"};
        const bool hdf5 = format->dependency == data_input::SourceDependency::Hdf5;
        return {Reading::Table, std::string(format->label) + (hdf5 ? " file" : " table")};
    }
    if (plugin_format) {
        const auto label = plugin_format(path);
        if (!label.empty()) return {Reading::Table, label + " (plugin)"};
    }
    if (format) return {Reading::None, std::string(format->label) + ": the Data Input cannot read this format"};
    // It can be plain text or a database: only a look into it could tell
    return {Reading::Unknown, "Type not known: downloaded without a Data Input, unless it is ticked alone"};
}

std::string LimitText(int gb) { return std::to_string(gb) + " GB"; }

std::string FilesText(size_t files) { return FormatCount(static_cast<int64_t>(files)) + (files == 1 ? " file" : " files"); }

// "a, b, c and 4 more"
std::string FirstNames(const std::vector<std::string>& names) {
    std::string text;
    for (size_t i = 0; i < names.size() && i < kNamesShown; ++i) text += (i > 0 ? ", " : "") + names[i];
    if (names.size() > kNamesShown) text += " and " + std::to_string(names.size() - kNamesShown) + " more";
    return text;
}

// One sentence for each ZIP that was not unpacked; it is no fault of the whole download
std::vector<std::string> KeptZips(const hub::DownloadResult& result) {
    std::vector<std::string> sentences;
    size_t more = 0;
    for (const auto& file : result.files) {
        if (file.not_unpacked.empty()) continue;
        if (sentences.size() == kNamesShown) {
            ++more;
            continue;
        }
        const char* what = file.folder.empty() ? "It was not unpacked: " : "Files missing from its folder could not be put back: ";
        sentences.push_back(file.path + " was kept as it is. " + what + file.not_unpacked);
    }
    if (more > 0)
        sentences.push_back(std::to_string(more) + (more == 1 ? " more ZIP file was" : " more ZIP files were") +
                            " kept as well and not unpacked.");
    return sentences;
}

std::string LicenseText(bool competition, const std::string& license) {
    if (competition) return "the competition's rules";
    return license.empty() ? "licence not named" : "licence " + license;
}

std::string TaskName(const char* what, const hub::Source& source) {
    return std::string(what) + " " + source.id + " (" + hub::ProviderName(source.From()) + ")";
}

std::string WaitText(Provider provider, const hub::JobProgress& progress) {
    return std::string(hub::ProviderName(provider)) + " asks to wait " + std::to_string(progress.wait_asked) +
           " seconds. The Engine waits once and tries again, then stops and says so. Waiting " +
           std::to_string(progress.wait_seconds) + " s.";
}

const data_sources_view::Provider* FindProvider(const std::string& id) {
    for (const auto& provider : data_sources_view::Providers())
        if (id == provider.id) return &provider;
    return nullptr;
}

Notice TokenNotice(Provider provider, const data_sources_view::Token& token) {
    using State = data_sources_view::Token::State;
    if (token.state == State::Saved)
        return {token.ending.empty() ? "Saved" : "Saved, ends in " + token.ending, Tone::Success, Action::None, {}, {}};
    if (token.state == State::Unreadable)
        return {"The saved token could not be read. Save it again in", Tone::Warning, Action::OpenPreferences,
                kPreferencesLink, {}};
    return {provider == Provider::Kaggle
                ? "None saved. A public dataset needs none; a competition's files need one. Add it in"
                : "None saved. A public dataset needs none; a gated or private one needs one. Add it in",
            Tone::Dim, Action::OpenPreferences, kPreferencesLink, {}};
}

// "a/b/" for "a/b/1.png" and "a/b/c/2.png"; "" when they share no folder
std::string CommonFolder(const std::vector<std::string>& paths) {
    if (paths.empty()) return {};
    auto folder = paths.front().substr(0, paths.front().rfind('/') + 1);
    for (const auto& path : paths)
        while (!path.starts_with(folder)) folder.erase(folder.rfind('/', folder.size() - 2) + 1);
    return folder;
}

// Whether none of them is in a folder below the one they share: such folders
// name the classes of what is in them
bool IsFlat(const std::vector<std::string>& paths, const std::string& shared) {
    return std::none_of(paths.begin(), paths.end(),
                        [&shared](const std::string& path) { return path.find('/', shared.size()) != std::string::npos; });
}

std::filesystem::path Below(const std::filesystem::path& folder, const std::string& path) {
    if (path.empty()) return folder;
    // "a/b/" is the folder a/b
    return (folder / PathFromText(path.back() == '/' ? path.substr(0, path.size() - 1) : path)).make_preferred();
}

// What macOS and file managers leave in a ZIP
bool IsLeftover(const std::string& member) {
    return member.starts_with("__MACOSX/") || LastPathPart(member).starts_with('.');
}

// Its place is the ZIP's folder, and Reading::Unknown, when no file in it says
// that it is data
HandedInput FromZip(const hub::SavedFile& zip, const PluginFormat& plugin_format, bool& too_long) {
    std::vector<std::string> tables, texts, images, recordings;
    for (const auto& member : zip.members) {
        if (IsLeftover(member)) continue;
        std::vector<std::string>* kind = nullptr;
        switch (ReadingOf(member, plugin_format).as) {
            case Reading::Table: kind = &tables; break;
            case Reading::Text: kind = &texts; break;
            case Reading::Image: kind = &images; break;
            case Reading::Audio: kind = &recordings; break;
            case Reading::Zip:
            case Reading::About:
            case Reading::Unknown:
            case Reading::None: break;
        }
        if (!kind) continue;
        if (hub::CanBeRead(Below(zip.folder, member))) kind->push_back(member);
        else too_long = true;
    }
    HandedInput input;
    input.file = zip.path;
    input.name = LastPart(zip.path);
    const size_t all = tables.size() + texts.size() + images.size() + recordings.size();
    const bool more_images = images.size() >= recordings.size();
    const auto& media = more_images ? images : recordings;
    if (media.size() <= tables.size() && (!tables.empty() || texts.size() == 1)) {
        input.holds = tables.empty() ? Reading::Text : Reading::Table;
        input.place = Below(zip.folder, tables.empty() ? texts.front() : tables.front());
        input.left = all - 1;
        return input;
    }
    const auto& used = media.empty() ? texts : media;
    const auto shared = CommonFolder(used);
    input.folder = true;
    input.place = Below(zip.folder, shared);
    input.flat = IsFlat(used, shared);
    input.left = all - used.size();
    if (!media.empty()) input.holds = more_images ? Reading::Image : Reading::Audio;
    else if (!texts.empty()) input.holds = Reading::Text;
    return input;
}

}  // namespace

Notice Refusal(const Failure& failure) {
    if (!failure.Failed()) return {};
    Notice notice{failure.message, Tone::Warning, Action::None, {}, {}};
    switch (failure.problem) {
        case Problem::Token:
            notice.action = Action::OpenPreferences;
            notice.action_label = kPreferencesLink;
            return notice;
        case Problem::RulesNotAccepted: notice.action_label = "Open the rules page"; break;
        case Problem::Other: notice.tone = Tone::Error; [[fallthrough]];
        default: notice.action_label = "Open the dataset page"; break;
    }
    if (failure.link.empty()) {
        notice.action_label.clear();
    } else {
        notice.action = Action::OpenPage;
        notice.url = failure.link;
    }
    return notice;
}

std::string VersionText(Provider provider, const std::string& version) {
    if (version.empty()) return {};
    if (provider == Provider::Kaggle) {
        // Without a version it is the newest file's date (FileList::Version)
        const bool number = version.find_first_not_of("0123456789") == std::string::npos;
        return (number ? "version " : "files of ") + version;
    }
    // A commit by its first letters, as its own page shows it
    constexpr size_t kCommitLetters = 40;
    return "revision " + (version.size() == kCommitLetters ? version.substr(0, 7) : version);
}

AskView BuildAsk(const AskInput& in) {
    AskView v;
    if (!in.project_open) {
        v.refusal = {"Open or create a project first. Downloaded files live in the project's datasets folder.", Tone::Warning,
                     Action::OpenProject, "Open project...", {}};
        return v;
    }
    v.can_ask = true;
    const bool kaggle = in.provider == Provider::Kaggle;
    v.placeholder = kaggle ? "https://www.kaggle.com/datasets/owner/name" : "https://huggingface.co/datasets/owner/name";
    v.token = TokenNotice(in.provider, in.token);
    v.read_as_hint = kaggle ? "read from the address; a competition address is read as a competition"
                            : "a gated dataset needs your token and your yes on its page";
    const auto parsed = hub::ParseSource(in.typed, in.provider);
    if (parsed.Ok()) {
        v.source = parsed.source;
        v.read_as = parsed.source.kind == Kind::KaggleCompetition ? "Competition" : "Dataset";
        if (parsed.source.From() != in.provider) {
            v.read_as += std::string(" on ") + hub::ProviderName(parsed.source.From());
            v.read_as_hint = "Show files goes on there";
        }
    } else if (in.typed.find_first_not_of(" \t\r\n") == std::string::npos) {
        v.read_as = "Dataset";
        v.read_as_tone = Tone::Dim;
    } else {
        v.read_as = parsed.error;
        v.read_as_tone = Tone::Warning;
        v.read_as_hint.clear();
    }

    if (in.listing) {
        v.show_reason = "The file list is being read";
        v.status = in.progress.wait_seconds > 0 ? WaitText(in.provider, in.progress) : "Reading the file list";
        if (in.progress.wait_seconds == 0 && in.progress.files_listed > 0)
            v.status += ": " + FilesText(static_cast<size_t>(in.progress.files_listed)) + " so far";
        return v;
    }
    v.can_show = parsed.Ok();
    if (!parsed.Ok()) v.show_reason = parsed.error;
    v.refusal = Refusal(in.failure);
    return v;
}

std::vector<FileRow> BuildRows(const hub::Listing& listing, const PluginFormat& plugin_format) {
    std::vector<FileRow> rows;
    rows.reserve(listing.files.size());
    for (const auto& file : listing.files) rows.push_back(ReadingOf(file.path, plugin_format));
    return rows;
}

std::string SizeText(const hub::File& file) { return file.bytes ? FormatSize(*file.bytes) : "Not given"; }

Choice Choose(const hub::Listing& listing, const std::vector<FileRow>& rows, const std::vector<bool>& ticked) {
    Choice choice;
    for (size_t i = 0; i < rows.size() && i < ticked.size(); ++i) {
        if (!ticked[i] || rows[i].as == Reading::None) continue;
        choice.places.push_back(i);
        const auto& file = listing.files.at(i);
        if (!file.bytes) {
            ++choice.unknown;
            continue;
        }
        choice.bytes = hub::AddBytes(choice.bytes, *file.bytes);
        if (*file.bytes > choice.largest_bytes) {
            choice.largest_bytes = *file.bytes;
            choice.largest = LastPart(file.path);
        }
    }
    return choice;
}

uint64_t LimitBytes(int ask_above_gb) { return static_cast<uint64_t>((std::max)(ask_above_gb, 0)) * 1024 * 1024 * 1024; }

bool IsOverLimit(const Choice& choice, int ask_above_gb) { return choice.bytes > LimitBytes(ask_above_gb); }

FilesView BuildFiles(const FilesInput& in) {
    FilesView v;
    const auto& list = *in.list;
    const auto provider = list.source.From();
    const auto version = VersionText(provider, list.Version());
    v.facts = (version.empty() ? "" : version + kDot) +
              LicenseText(list.source.kind == Kind::KaggleCompetition, list.details.license);
    v.rules_label = kReadTheRules;
    v.rules_url = hub::RulesUrl(list.source);
    if (list.parquet_copy)
        v.notes.push_back("This dataset is made by a Python script. The Engine does not run downloaded code. Its Parquet "
                          "copy is listed instead.");
    if (list.listing.left_out > 0)
        v.notes.push_back(FilesText(static_cast<size_t>(list.listing.left_out)) +
                          (list.listing.left_out == 1 ? " is" : " are") +
                          " not listed: the name is not safe on this computer, too long, used twice, or one the Engine uses "
                          "itself, such as " + hub::kOriginFileName + ".");
    v.refusal = Refusal(in.failure);

    const auto& choice = *in.choice;
    const size_t files = choice.places.size();
    v.target = "Goes to " + in.folder + (in.free_bytes ? kDot + FormatSize(*in.free_bytes) + " free on this disk" : "");
    if (files == 0) {
        v.chosen = "No file ticked";
        v.download_reason = "Tick a file first";
        return v;
    }
    v.chosen = FilesText(files) + " ticked" + kDot + FormatSize(choice.bytes);
    if (choice.unknown == files) v.chosen = FilesText(files) + " ticked" + kDot + "size not given";
    else if (choice.unknown > 0) v.chosen += " and " + FilesText(choice.unknown) + " whose size is not given";

    const std::string these = files == 1 ? "This file needs " : "These files need ";
    if (in.free_bytes && choice.bytes > *in.free_bytes && !in.some_here) {
        v.download_reason = these + FormatSize(choice.bytes) + " and this disk has " + FormatSize(*in.free_bytes) +
                            " free. Untick files or free some space.";
        v.refusal = {v.download_reason, Tone::Warning, Action::None, {}, {}};
        return v;
    }
    v.can_download = true;

    const auto limit = LimitText(in.ask_above_gb);
    const bool one_is_over = choice.largest_bytes > LimitBytes(in.ask_above_gb);
    const std::string all = "These " + FilesText(files);
    if (IsOverLimit(choice, in.ask_above_gb))
        v.over_limit = (one_is_over ? choice.largest + " is" : all + " are") + " over your limit of " + limit +
                       ". Download asks you once more before it starts. Change the limit in " + kPreferencesLink + ".";
    if (!in.over_limit.empty()) {
        v.question = LastPart(in.over_limit) + " is larger than your limit of " + limit + ", or takes the download over it. " +
                     hub::ProviderName(provider) + " did not say so before. Download it anyway?";
    } else if (in.asking) {
        v.question = files == 1 ? choice.largest + " is " + FormatSize(choice.bytes) + ", over your limit of " + limit +
                                      ". Download it anyway?"
                                : all + " are " + FormatSize(choice.bytes) + ", over your limit of " + limit +
                                      ". Download them anyway?";
    }
    return v;
}

DownloadView BuildDownload(const DownloadInput& in) {
    DownloadView v;
    const auto& now = in.progress;
    const std::string name = hub::ProviderName(in.source.From());
    v.title = "Downloading " + in.source.id + " from " + name;
    v.can_cancel = !in.cancelling;
    if (now.bytes_total > 0)
        v.fraction = static_cast<float>((std::min)(1.0, static_cast<double>(now.bytes_done) / static_cast<double>(now.bytes_total)));
    if (in.cancelling) {
        v.line = "Stopping. What is here of the file is kept for the next time, unless " + name +
                 " gives no version to go on from.";
        return v;
    }
    if (now.wait_seconds > 0) v.wait = WaitText(in.source.From(), now);

    std::string file = LastPart(now.file);
    if (now.file_count > 1)
        file += " (" + std::to_string(now.file_number) + " of " + std::to_string(now.file_count) + ")";
    switch (now.step) {
        case hub::Step::Check: v.line = "Checking " + file + ", which is here already"; return v;
        case hub::Step::Unpack:
            v.line = "Unpacking " + file + ": " + FilesText(static_cast<size_t>(now.unpacked)) + " so far";
            return v;
        case hub::Step::List:
        case hub::Step::Download: break;
    }
    v.line = FormatSize(now.bytes_done);
    // A file can arrive larger than the list says
    if (now.bytes_total >= now.bytes_done && now.bytes_total > 0) v.line += " of " + FormatSize(now.bytes_total);
    if (in.bytes_per_second > 0.0)
        v.line += kDot + FormatSize(static_cast<uint64_t>(in.bytes_per_second)) + " a second";
    if (!file.empty()) v.line += std::string(kDot) + "file " + file;
    return v;
}

std::string ListTaskName(const hub::Source& source) { return TaskName("Listing the files of", source); }
std::string DownloadTaskName(const hub::Source& source) { return TaskName("Downloading", source); }
std::string DownloadTaskEnd(const hub::DownloadResult& result) {
    if (!result.over_limit.empty()) return "Stopped at your size limit. The Data Input dialog asks whether to go on.";
    const auto to_take = std::count_if(result.files.begin(), result.files.end(), [](const hub::SavedFile& file) {
        return file.not_unpacked.empty() || !file.folder.empty();
    });
    std::string text = "Downloaded.";
    if (to_take == 1) text += " The Data Input takes the file when its dialog is open.";
    else if (to_take > 1)
        text += " The Data Input takes the files when its dialog is open; the further Data Inputs are made then.";
    for (const auto& sentence : KeptZips(result)) text += " " + sentence;
    return text;
}

HandedFiles HandOver(const hub::DownloadResult& result, const PluginFormat& plugin_format) {
    // Images, or recordings, that came one by one: one input on the folder they share
    struct Media {
        std::optional<size_t> at;  // its place in `inputs`
        std::vector<std::string> paths;
    };
    std::array<Media, 2> media;
    HandedFiles handed;
    auto& inputs = handed.inputs;
    const bool alone = result.files.size() == 1;
    for (const auto& file : result.files) {
        if (!file.not_unpacked.empty() && file.members.empty()) continue;
        const auto as = ReadingOf(file.path, plugin_format).as;
        if (as == Reading::Zip) {
            bool too_long = false;
            auto input = FromZip(file, plugin_format, too_long);
            if (too_long) handed.too_long.push_back(input.name);
            if (input.holds != Reading::Unknown || (alone && !too_long)) inputs.push_back(std::move(input));
            else if (!too_long) handed.unknown.push_back("the files of " + input.name);
        } else if (as == Reading::Image || as == Reading::Audio) {
            auto& group = media[as == Reading::Image ? 0 : 1];
            if (!group.at) {
                group.at = inputs.size();
                HandedInput input;
                input.place = file.place;  // the folder it shares with the others is above it
                input.folder = true;
                input.holds = as;
                inputs.push_back(std::move(input));
            }
            group.paths.push_back(file.path);
        } else if (as == Reading::Unknown && !alone) {
            handed.unknown.push_back(LastPart(file.path));
        } else {
            HandedInput input;
            input.place = file.place;
            input.file = file.path;
            input.name = LastPart(file.path);
            input.holds = as;
            inputs.push_back(std::move(input));
        }
    }
    for (const auto& group : media) {
        if (!group.at) continue;
        auto& input = inputs[*group.at];
        const auto& first = group.paths.front();
        input.file = CommonFolder(group.paths);
        input.flat = IsFlat(group.paths, input.file);
        const auto below = std::count(first.begin() + static_cast<std::ptrdiff_t>(input.file.size()), first.end(), '/');
        for (std::ptrdiff_t up = 0; up <= below; ++up) input.place = input.place.parent_path();
        if (!input.file.empty()) input.name = LastPart(std::string_view(input.file).substr(0, input.file.size() - 1));
        else input.name = input.holds == Reading::Image ? "the images" : "the recordings";
    }
    return handed;
}

DoneView BuildDone(const hub::DownloadResult& result, const HandedFiles& handed) {
    DoneView v;
    auto& lines = v.lines;
    const auto& inputs = handed.inputs;
    const bool all_here = std::all_of(result.files.begin(), result.files.end(), [](const auto& file) { return file.was_here; });
    if (all_here && !result.files.empty())
        lines.push_back((result.files.size() == 1 ? LastPart(result.files.front().path) + " is" : "All files are") +
                        " here already and unchanged, so nothing was downloaded.");
    // Two files of one name in different folders are told apart by their place
    const auto shown = [&inputs](const HandedInput& input) {
        const auto of_that_name =
            std::count_if(inputs.begin(), inputs.end(), [&input](const HandedInput& other) { return other.name == input.name; });
        return of_that_name > 1 && !input.file.empty() ? input.file : input.name;
    };
    std::vector<std::string> others;
    for (size_t i = 1; i < inputs.size() && i <= kMostNewInputs; ++i) others.push_back(shown(inputs[i]));
    if (!others.empty())
        lines.push_back("Also in the folder: " + FirstNames(others) +
                        ". Each gets a Data Input of its own on the canvas; join them in a SQL step.");
    if (inputs.size() > kMostNewInputs + 1)
        lines.push_back(FilesText(inputs.size() - kMostNewInputs - 1) +
                        " more got no Data Input of their own. They are in the same folder of the project.");
    for (const auto& input : inputs)
        if (input.left > 0)
            lines.push_back(input.name + " holds " + FilesText(input.left) +
                            " more that a Data Input can read, unpacked in the same folder. Choose one with Browse file.");
    if (!handed.unknown.empty())
        lines.push_back("In the folder without a Data Input, because the type is not known: " + FirstNames(handed.unknown) + ".");
    v.warnings = KeptZips(result);
    if (!handed.too_long.empty())
        v.warnings.push_back(FirstNames(handed.too_long) + (handed.too_long.size() == 1 ? " holds" : " hold") +
                             " files whose path is too long for a Data Input to open on this computer. Move the project to a "
                             "folder with a shorter path, then choose them with Browse file.");
    return v;
}

std::string BuildOffer(const hub::Source& source, size_t files) {
    return FilesText(files) + " of " + source.id + (files == 1 ? " is" : " are") + " downloaded from " +
           hub::ProviderName(source.From()) + ". This Data Input does not use " + (files == 1 ? "it" : "them") + ".";
}

std::vector<std::pair<std::string, std::string>> OriginSettings(const hub::Downloaded& downloaded) {
    return {{data_input_origin::kProviderKey, downloaded.provider},
            {data_input_origin::kIdKey, downloaded.id},
            {data_input_origin::kVersionKey, downloaded.version},
            {data_input_origin::kFileKey, downloaded.file}};
}

OriginView BuildOrigin(const OriginInput& in) {
    OriginView v;
    const auto* provider = FindProvider(in.provider);
    if (!provider || in.id.empty()) return v;
    v.from = std::string(provider->name) + ": " + in.id;
    if (const auto version = VersionText(provider->source, in.version); !version.empty()) v.from += ", " + version;
    if (const auto day = cloud_datasets_view::DayText(in.downloaded_at); !day.empty()) v.from += ", downloaded " + day;
    const std::string name = provider->name;
    const bool known = hub::SavedSource(in.provider, in.id, in.version).has_value();
    v.can_download_again = known && !in.busy;
    if (!known) v.again_tip = "The graph names no dataset that " + name + " could be asked for";
    else if (in.busy) v.again_tip = "This Data Input is loading or downloading already";
    else v.again_tip = "Ask " + name + " for it again. What is here and unchanged is not downloaded twice.";
    if (!in.there)
        v.missing = std::string("It is not on this computer. ") + (known ? "Download again gets it from " : "It came from ") +
                    name + ".";
    return v;
}

SendQuestion BuildSendQuestion(const std::vector<SentFile>& files, const std::string& node_name) {
    SendQuestion question;
    const bool one = files.size() == 1;
    question.title = one ? "Send this file to another computer?" : "Send these files to another computer?";
    question.confirm = one ? "Send the file" : "Send the files";
    question.rules_label = kReadTheRules;
    for (const auto& file : files) {
        const auto* provider = FindProvider(file.provider);
        if (!provider) continue;
        const auto source = hub::SavedSource(file.provider, file.id, {});
        // "sales.csv" can be in several folders of one dataset
        const auto place = file.path.empty() || file.path == file.name ? file.id : file.id + ": " + file.path;
        question.lines.push_back(file.name + " was downloaded from " + provider->name + " (" + place + ", " +
                                 LicenseText(source && source->kind == Kind::KaggleCompetition, file.license) + ").");
        if (question.rules_url.empty() && source) question.rules_url = hub::RulesUrl(*source);
    }
    const std::string node = node_name.empty() ? "a Server Node" : "the Server Node \"" + node_name + "\"";
    question.lines.push_back("Training on " + node + (one ? " sends the file" : " sends these files") + " to that computer.");
    return question;
}

}  // namespace cyxwiz::hub_source_view
