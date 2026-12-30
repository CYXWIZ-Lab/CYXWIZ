// Downloads a dataset's files from Kaggle or Hugging Face into a folder with
// the Engine's own code (core/hub_datasets, core/https_download,
// core/archive_extract), without the GUI. For a developer to try a real
// provider: the tests use a server on this computer and never the network.
//
// Usage: tool_dataset_download <kaggle|huggingface> <source> <datasets folder>
//        [--files N] [--max-mb M]
//   <source>   a web address of the dataset or competition, or "owner/name"
//   --files    at most this many files (default 5)
//   --max-mb   skips a file larger than this (default 50)
//
// The token saved in Preferences > Data sources is read from the system's
// store and sent only to the provider's own address. It is never printed.
// Exit code: 0 when every chosen file arrived, 1 otherwise.
#include "../src/core/archive_extract.h"
#include "../src/core/credential_store.h"
#include "../src/core/hub_datasets.h"
#include "../src/core/https_download.h"
#include "../src/core/path_text.h"
#include "../src/core/plain_text_source.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>

namespace {

using namespace cyxwiz;
namespace fs = std::filesystem;

constexpr uint64_t kMb = 1024 * 1024;

int Fail(const std::string& message, const std::string& link = {}) {
    std::cerr << message << "\n";
    if (!link.empty()) std::cerr << "See " << link << "\n";
    return 1;
}

int Fail(const hub::Failure& failure) { return Fail(failure.message, failure.link); }

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        return Fail("Usage: tool_dataset_download <kaggle|huggingface> <source> <datasets folder> [--files N] "
                    "[--max-mb M]");
    }
    const std::string_view from = argv[1];
    if (from != "kaggle" && from != "huggingface") return Fail("The provider is kaggle or huggingface.");
    const auto provider = from == "kaggle" ? hub::Provider::Kaggle : hub::Provider::HuggingFace;
    const fs::path root = PathFromText(argv[3]);
    size_t max_files = 5;
    uint64_t max_bytes = 50 * kMb;
    for (int i = 4; i + 1 < argc; i += 2) {
        const std::string_view option = argv[i];
        const auto number = std::strtoull(argv[i + 1], nullptr, 10);
        if (option == "--files") max_files = static_cast<size_t>(number);
        else if (option == "--max-mb") max_bytes = number * kMb;
        else return Fail("Unknown option " + std::string(option));
    }

    auto parsed = hub::ParseSource(argv[2], provider);
    if (!parsed.Ok()) return Fail(parsed.error);
    hub::Source source = parsed.source;

    const core::CredentialRead saved = core::SystemCredentialStore().Read(
        source.From() == hub::Provider::Kaggle ? core::kKaggleTokenName : core::kHuggingFaceTokenName);
    if (saved.state == core::CredentialRead::State::Failed) return Fail(saved.error);
    const bool with_token = saved.state == core::CredentialRead::State::Found;
    HttpsAccess access;
    access.token = saved.secret.View();
    access.token_hosts = hub::ProviderHosts(source.From());
    std::cout << hub::ProviderName(source.From()) << " " << source.id << ", "
              << (with_token ? "with the saved token" : "without a token") << "\n";

    hub::Details details = hub::KnownDetails(source);
    for (const auto& request : hub::DetailsRequests(source)) {
        const auto answer = FetchText(request, access, hub::kMaxAnswerBytes);
        if (!answer.Ok()) return Fail(hub::ExplainFailure(source, answer, with_token));
        if (const auto failure = hub::ReadDetails(source, answer.text, with_token, details); failure.Failed())
            return Fail(failure);
    }
    if (source.version.empty()) source.version = details.version;
    std::cout << "Version: " << (source.version.empty() ? "(none named)" : source.version)
              << ", licence: " << (details.license.empty() ? "(none named)" : details.license)
              << (details.gated ? ", access on request" : "") << "\n";

    hub::Listing listing;
    std::string page;
    do {
        const auto answer = FetchText(hub::FilesRequest(source, page), access, hub::kMaxAnswerBytes);
        if (!answer.Ok()) return Fail(hub::ExplainFailure(source, answer, with_token));
        if (const auto failure = hub::AppendPage(source, answer.text, answer.link, with_token, listing);
            failure.Failed())
            return Fail(failure);
        page = listing.next_page;
    } while (!page.empty());
    if (const auto failure = hub::CheckListing(source, listing); failure.Failed()) return Fail(failure);
    std::cout << listing.files.size() << " file(s) listed, " << listing.left_out << " left out\n";

    const fs::path folder = root / hub::DownloadFolder(source, listing);
    std::cout << "Into " << PathText(folder) << "\n";
    size_t taken = 0;
    bool all_arrived = true;
    for (const auto& file : listing.files) {
        if (taken == max_files) break;
        if (file.bytes && *file.bytes > max_bytes) {
            std::cout << "  skipped (larger than the limit): " << file.path << "\n";
            continue;
        }
        ++taken;
        const fs::path target = folder / PathFromText(file.Local());
        const auto answer = DownloadToFile(hub::FileRequest(source, file.path), target, access, max_bytes);
        if (!answer.Ok()) {
            all_arrived = false;
            const auto failure = hub::ExplainFailure(source, answer, with_token);
            std::cout << "  FAILED " << file.path << ": " << failure.message << "\n";
            continue;
        }
        std::cout << "  " << file.path << ": " << answer.bytes << " bytes, sha256 " << answer.sha256.substr(0, 12)
                  << (answer.resumed_from ? " (went on from an earlier part)" : "") << "\n";
        if (!IsZipFile(target)) continue;
        // Kaggle sends a large file as a ZIP of that one file
        fs::path unpacked = target;
        unpacked += ".unpacked";
        const auto extracted = ExtractZip(target, unpacked, {1000, 20 * max_bytes});
        if (extracted.outcome != ExtractOutcome::Ok) {
            all_arrived = false;
            std::cout << "    not unpacked: " << extracted.message << "\n";
            continue;
        }
        std::cout << "    a ZIP: unpacked " << extracted.files.size() << " file(s) into " << PathText(unpacked) << "\n";
    }
    if (taken == 0) return Fail("No file was within the limits.");
    return all_arrived ? 0 : 1;
}
