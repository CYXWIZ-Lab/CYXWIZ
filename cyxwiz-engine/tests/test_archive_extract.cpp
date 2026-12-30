// A downloaded ZIP file unpacked into a folder: what is refused, that the
// limits count what is written, and that a failure leaves nothing behind
// (TOFIX268 slice 268.4). The ZIP files are made here, some then changed.
#include "core/archive_extract.h"

#include "backend_pack_path.h"
#include "core/path_text.h"
#include "core/plain_text_source.h"
#include "core/portable_name.h"
#include "core/user_folders.h"

#include <archive.h>
#include <archive_entry.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace cyxwiz;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << "\n";
        std::exit(1);
    }
}

bool Contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

struct Entry {
    std::string name;
    std::string text = {};
    unsigned type = AE_IFREG;  // AE_IFLNK: `text` is where it leads
};

void WriteZip(const fs::path& path, const std::vector<Entry>& entries, bool compressed = false) {
    const std::unique_ptr<archive, decltype(&archive_write_free)> writer(archive_write_new(), archive_write_free);
    Check(archive_write_set_format_zip(writer.get()) == ARCHIVE_OK, "the ZIP format");
    Check((compressed ? archive_write_zip_set_compression_deflate(writer.get())
                      : archive_write_zip_set_compression_store(writer.get())) == ARCHIVE_OK,
          "how the ZIP stores its files");
#ifdef _WIN32
    Check(archive_write_open_filename_w(writer.get(), path.c_str()) == ARCHIVE_OK, "the ZIP opens");
#else
    Check(archive_write_open_filename(writer.get(), path.c_str()) == ARCHIVE_OK, "the ZIP opens");
#endif
    for (const auto& item : entries) {
        const std::unique_ptr<archive_entry, decltype(&archive_entry_free)> entry(archive_entry_new(), archive_entry_free);
        archive_entry_set_pathname(entry.get(), item.name.c_str());
        archive_entry_set_filetype(entry.get(), item.type);
        archive_entry_set_perm(entry.get(), item.type == AE_IFDIR ? 0755 : 0644);
        const bool file = item.type == AE_IFREG;
        if (item.type == AE_IFLNK) archive_entry_set_symlink(entry.get(), item.text.c_str());
        archive_entry_set_size(entry.get(), file ? static_cast<la_int64_t>(item.text.size()) : 0);
        Check(archive_write_header(writer.get(), entry.get()) == ARCHIVE_OK, "the header of " + item.name);
        if (file && !item.text.empty())
            Check(archive_write_data(writer.get(), item.text.data(), item.text.size()) == static_cast<la_ssize_t>(item.text.size()),
                  "the bytes of " + item.name);
    }
    Check(archive_write_close(writer.get()) == ARCHIVE_OK, "the ZIP closes");
}

std::string ReadFile(const fs::path& path) {
    std::ifstream file(runtime::BackendPackIoPath(path), std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void WriteFile(const fs::path& path, const std::string& bytes) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    Check(file.good(), "a test file is written");
}

// Every `from` in the file becomes `to`, which has the same length
void Replace(const fs::path& path, const std::string& from, const std::string& to) {
    auto bytes = ReadFile(path);
    int found = 0;
    for (size_t at = bytes.find(from); at != std::string::npos; at = bytes.find(from, at + to.size())) {
        bytes.replace(at, from.size(), to);
        ++found;
    }
    Check(found > 0 && from.size() == to.size(), "there is something to change in the ZIP");
    WriteFile(path, bytes);
}

// Says that the names in the ZIP are UTF-8: bit 11 of the flags, in each
// file's own header and in the list at the end
void MarkNamesAsUtf8(const fs::path& path) {
    auto bytes = ReadFile(path);
    const auto mark = [&bytes](const std::string& header, size_t flags) {
        for (size_t at = bytes.find(header); at != std::string::npos; at = bytes.find(header, at + header.size()))
            bytes[at + flags + 1] = static_cast<char>(bytes[at + flags + 1] | 0x08);
    };
    mark("PK\x03\x04", 6);
    mark("PK\x01\x02", 8);
    WriteFile(path, bytes);
}

std::string LittleEndian(uint32_t value) {
    std::string bytes;
    for (int shift = 0; shift < 32; shift += 8) bytes += static_cast<char>((value >> shift) & 0xffu);
    return bytes;
}

// In the user folders of this test process alone
// (tests/support/scratch_user_folders.cpp)
class TestFolder {
public:
    TestFolder() : path_(runtime::BackendPackIoPath(UserFile(UserCacheDir(), "archive_extract"))) { Empty(); }
    ~TestFolder() {
        std::error_code ignored;
        fs::remove_all(path_, ignored);
    }
    TestFolder(const TestFolder&) = delete;
    TestFolder& operator=(const TestFolder&) = delete;

    void Empty() const {
        fs::remove_all(path_);
        fs::create_directories(path_);
    }
    fs::path Zip() const { return path_ / "data.zip"; }
    fs::path Out() const { return path_ / "data"; }
    // What is there besides the ZIP file itself
    std::vector<std::string> Others() const {
        std::vector<std::string> names;
        for (const auto& item : fs::directory_iterator(path_))
            if (item.path().filename() != Zip().filename()) names.push_back(PathText(item.path().filename()));
        return names;
    }

private:
    fs::path path_;
};

constexpr ExtractLimits kPlenty{1000, 100 * 1024 * 1024};

void CheckRefused(const TestFolder& folder, const ExtractLimits& limits, ExtractOutcome expected, const std::string& what) {
    const auto answer = ExtractZip(folder.Zip(), folder.Out(), limits);
    Check(answer.outcome == expected,
          what + ": outcome " + std::to_string(static_cast<int>(answer.outcome)) + ", \"" + answer.message + "\"");
    Check(!answer.message.empty() && answer.files.empty() && answer.bytes == 0, what + ": words, and no files");
    const auto others = folder.Others();
    Check(others.empty(), what + ": nothing is left behind, not " + (others.empty() ? std::string() : others.front()));
}

void TestGoodZip(const TestFolder& folder) {
    const std::string long_name = std::string(120, 'a') + "/" + std::string(120, 'b') + "/" + std::string(60, 'c') + ".csv";
    const std::string large(3000000, 'x');
    for (const bool compressed : {false, true}) {
        folder.Empty();
        WriteZip(folder.Zip(),
                 {{"data/", "", AE_IFDIR}, {"data/a.csv", "x,y\n1,2\n"}, {"empty.txt"}, {"deep/er/b.bin", large}, {long_name, "far"}},
                 compressed);
        Check(IsZipFile(folder.Zip()), "it is seen as a ZIP");
        // What a stopped Engine left is cleared away first
        const auto leftover = fs::path(folder.Out()) += ".cyxunpack";
        fs::create_directories(leftover);
        WriteFile(leftover / "old.txt", "old");

        uint64_t last_files = 0;
        uint64_t last_bytes = 0;
        const auto total = large.size() + 11;
        // Four files, and five folders of which the ZIP itself names one
        const auto answer = ExtractZip(folder.Zip(), folder.Out(), {9, total}, [&](uint64_t files, uint64_t bytes) {
            last_files = files;
            last_bytes = bytes;
            return true;
        });
        Check(answer.Ok() && answer.message.empty(), "a good ZIP, exactly at both limits: " + answer.message);
        Check(answer.files == std::vector<std::string>{"data/a.csv", "empty.txt", "deep/er/b.bin", long_name}, "its files, in order");
        Check(answer.bytes == total && last_bytes == total && last_files == 4, "how much was written");
        Check(ReadFile(folder.Out() / "data" / "a.csv") == "x,y\n1,2\n", "a file in a folder");
        Check(ReadFile(folder.Out() / "deep" / "er" / "b.bin") == large, "a large file in folders the ZIP does not name");
        Check(fs::file_size(folder.Out() / "empty.txt") == 0, "an empty file");
        Check(ReadFile(folder.Out() / PathFromText(long_name)) == "far", "a path longer than Windows' old limit");
        Check(folder.Others() == std::vector<std::string>{"data"} && !fs::exists(folder.Out() / "old.txt"), "only the folder is there");
    }

    // The folder is there now: it stays as it is
    const auto again = ExtractZip(folder.Zip(), folder.Out(), kPlenty);
    Check(again.outcome == ExtractOutcome::FileError && ReadFile(folder.Out() / "data" / "a.csv") == "x,y\n1,2\n", "never over a folder");
}

void TestUnsafeNames(const TestFolder& folder) {
    folder.Empty();
    for (const std::string name : {"../up.txt", "a/../../up.txt", "/root.txt", "C:/disk.txt", "a//b.txt", "a/./b.txt",
                                   "line\nend.txt"}) {
        WriteZip(folder.Zip(), {{"good.txt", "good"}, {name, "bad"}});
        CheckRefused(folder, kPlenty, ExtractOutcome::Refused, "the name " + name);
    }
    WriteZip(folder.Zip(), {{"good.txt", "good"}, {"../", "", AE_IFDIR}});
    CheckRefused(folder, kPlenty, ExtractOutcome::Refused, "a folder that leads out");
    // libarchive turns a backslash into "/" while it writes, so it goes in later
    WriteZip(folder.Zip(), {{"..!up.txt", "bad"}});
    Replace(folder.Zip(), "..!up.txt", "..\\up.txt");
    CheckRefused(folder, kPlenty, ExtractOutcome::Refused, "a name with a backslash");

    // Two files of one name, also where only case tells them apart
    WriteZip(folder.Zip(), {{"a.txt", "1"}, {"a.txt", "2"}});
    CheckRefused(folder, kPlenty, ExtractOutcome::Refused, "a name twice");
    WriteZip(folder.Zip(), {{"a.txt", "1"}, {"A.TXT", "2"}});
    CheckRefused(folder, kPlenty, ExtractOutcome::Refused, "a name twice but for its case");
    WriteZip(folder.Zip(), {{"a", "1"}, {"a/b", "2"}});
    CheckRefused(folder, kPlenty, ExtractOutcome::Refused, "a file that is also a folder");
    WriteZip(folder.Zip(), {{"a/b", "1"}, {"a", "2"}});
    CheckRefused(folder, kPlenty, ExtractOutcome::Refused, "a folder that is also a file");
}

// Names that Windows cannot hold are changed, on every system alike
void TestChangedNames(const TestFolder& folder) {
    folder.Empty();
    WriteZip(folder.Zip(), {{"what?.txt", "1"}, {"rec_10:30:00.wav", "2"}, {"a/aux.txt", "3"}, {"end./b.txt", "4"}});
    const auto answer = ExtractZip(folder.Zip(), folder.Out(), kPlenty);
    Check(answer.Ok(), "names of another system unpack: " + answer.message);
    Check(answer.files == std::vector<std::string>{"what_.txt", "rec_10_30_00.wav", "a/_aux.txt", "end._/b.txt"},
          "the names on the disk are reported");
    Check(ReadFile(folder.Out() / "what_.txt") == "1" && ReadFile(folder.Out() / "end._" / "b.txt") == "4", "the files are there");

    folder.Empty();
    WriteZip(folder.Zip(), {{"what?.txt", "1"}, {"what*.txt", "2"}});
    CheckRefused(folder, kPlenty, ExtractOutcome::Refused, "two names that become one");
}

void TestLongAndDeepNames(const TestFolder& folder) {
    folder.Empty();
    const auto unpacks = [&folder](const std::string& name) {
        WriteZip(folder.Zip(), {{name, "1"}});
        const auto answer = ExtractZip(folder.Zip(), folder.Out(), kPlenty);
        Check(answer.Ok() && answer.files == std::vector<std::string>{name}, "it unpacks: " + answer.message);
        folder.Empty();
    };
    const auto refused = [&folder](const std::string& name, const std::string& words, const std::string& what) {
        WriteZip(folder.Zip(), {{name, "1"}});
        CheckRefused(folder, kPlenty, ExtractOutcome::Refused, what);
        const auto message = ExtractZip(folder.Zip(), folder.Out(), kPlenty).message;
        Check(Contains(message, words), what + " says why: " + message);
    };
    unpacks(std::string(kMaxSafePartBytes, 'a'));
    refused(std::string(kMaxSafePartBytes + 1, 'a'), "too long", "a name that is too long");
    const std::string half((kMaxSafePathBytes - 2) / 2, 'a');
    unpacks(half + "/" + half + "b");
    refused(half + "/" + half + "/b", "too long", "a path that is too long");

    std::string folders;
    for (size_t i = 1; i < kMaxArchiveDepth; ++i) folders += "d/";
    unpacks(folders + "f");
    refused(folders + "d/f", "too many folders", "a path that is too deep");
}

// Names with other letters than ASCII. This program sets no locale, as the
// Engine sets none. The ZIP is written with plain names of the same length:
// libarchive would turn other letters into the system's own.
void TestNamesOutsideAscii(const TestFolder& folder) {
    const std::string accented = "caf\xc3\xa9";
    const std::string japanese = "\xe6\x97\xa5";
    for (const bool marked : {true, false}) {
        const std::string what = marked ? "names said to be UTF-8" : "UTF-8 names in a ZIP that does not say so";
        folder.Empty();
        WriteZip(folder.Zip(), {{"plain.csv", "1"}, {"caf!!.csv", "2"}, {"$$$/caf!!.csv", "3"}});
        Replace(folder.Zip(), "caf!!", accented);
        Replace(folder.Zip(), "$$$", japanese);
        if (marked) MarkNamesAsUtf8(folder.Zip());
        const auto answer = ExtractZip(folder.Zip(), folder.Out(), kPlenty);
        Check(answer.Ok() && answer.files.size() == 3, what + " unpack: " + answer.message);
        Check(ReadFile(folder.Out() / "plain.csv") == "1" && ReadFile(folder.Out() / PathFromText(accented + ".csv")) == "2" &&
                  ReadFile(folder.Out() / PathFromText(japanese + "/" + accented + ".csv")) == "3",
              what + ": the files are there");

        folder.Empty();
        WriteZip(folder.Zip(), {{"plain.csv", "1"}, {"caf!!.csv", "2"}});
        Replace(folder.Zip(), "caf!!", "caf\xff\xff");
        if (marked) MarkNamesAsUtf8(folder.Zip());
        CheckRefused(folder, kPlenty, ExtractOutcome::Refused, what + ", which are not");
        const auto message = ExtractZip(folder.Zip(), folder.Out(), kPlenty).message;
        Check(Contains(message, "not readable text"), what + ", which are not, says why: " + message);
    }
}

// Two names that are apart as they are compared here, and one file on a disk
// that ignores the case of every letter
void TestNamesOneToTheDisk(const TestFolder& folder) {
    folder.Empty();
    const std::string lower = "caf\xc3\xa9";
    const std::string upper = "caf\xc3\x89";
    fs::create_directories(folder.Out());
    WriteFile(folder.Out() / PathFromText(lower), "1");
    const bool one = fs::exists(folder.Out() / PathFromText(upper));
    folder.Empty();
    if (!one) {
        std::cout << "skipped: this disk keeps the two names apart\n";
        return;
    }
    const auto check = [&](const std::string& end, const std::string& what) {
        WriteZip(folder.Zip(), {{"caf!!", "1"}, {"caf$$" + end, "2"}});
        Replace(folder.Zip(), "caf!!", lower);
        Replace(folder.Zip(), "caf$$", upper);
        MarkNamesAsUtf8(folder.Zip());
        CheckRefused(folder, kPlenty, ExtractOutcome::Refused, what);
        const auto message = ExtractZip(folder.Zip(), folder.Out(), kPlenty).message;
        Check(Contains(message, "twice"), what + " says why: " + message);
    };
    check("", "two files that are one to the disk");
    check("/b.txt", "a file and a folder that are one to the disk");
}

void TestLinksAndPasswords(const TestFolder& folder) {
    folder.Empty();
    WriteZip(folder.Zip(), {{"good.txt", "good"}, {"link", "../../secret", AE_IFLNK}});
    CheckRefused(folder, kPlenty, ExtractOutcome::Refused, "a link");

    // The first bit of the flags says "locked": in the file's own header and
    // in the list at the end
    WriteZip(folder.Zip(), {{"locked.txt", "text"}});
    auto bytes = ReadFile(folder.Zip());
    const auto local = bytes.find("PK\x03\x04");
    const auto central = bytes.find("PK\x01\x02");
    Check(local != std::string::npos && central != std::string::npos, "both headers of the file");
    bytes[local + 6] = static_cast<char>(bytes[local + 6] | 1);
    bytes[central + 8] = static_cast<char>(bytes[central + 8] | 1);
    WriteFile(folder.Zip(), bytes);
    CheckRefused(folder, kPlenty, ExtractOutcome::Refused, "a password");
    Check(Contains(ExtractZip(folder.Zip(), folder.Out(), kPlenty).message, "password"), "and it says so");
}

void TestLimits(const TestFolder& folder) {
    folder.Empty();
    WriteZip(folder.Zip(), {{"a.txt", "1"}, {"b.txt", "2"}, {"c.txt", "3"}});
    CheckRefused(folder, {2, 1000}, ExtractOutcome::TooManyEntries, "too many files");
    CheckRefused(folder, {1000, 2}, ExtractOutcome::TooLarge, "too many bytes together");
    CheckRefused(folder, {}, ExtractOutcome::TooManyEntries, "limits nobody set allow nothing");

    // A folder counts also when only a file's name tells of it, and once
    WriteZip(folder.Zip(), {{"a/b/c.txt", "1"}, {"a/b/d.txt", "2"}});
    CheckRefused(folder, {3, 1000}, ExtractOutcome::TooManyEntries, "too many files and folders");
    Check(ExtractZip(folder.Zip(), folder.Out(), {4, 1000}).Ok(), "two files in two folders are four");
    fs::remove_all(folder.Out());

    // A small ZIP that grows, and says it does not
    constexpr uint32_t kGrown = 5000000;
    WriteZip(folder.Zip(), {{"grows.bin", std::string(kGrown, '\0')}}, true);
    Check(fs::file_size(folder.Zip()) < 100000, "the ZIP itself is small");
    CheckRefused(folder, {10, 1000000}, ExtractOutcome::TooLarge, "a file that grows past the limit");
    Replace(folder.Zip(), LittleEndian(kGrown), LittleEndian(10));
    CheckRefused(folder, {10, 1000000}, ExtractOutcome::TooLarge, "a file that grows past the limit, unannounced");
}

void TestDamage(const TestFolder& folder) {
    folder.Empty();
    CheckRefused(folder, kPlenty, ExtractOutcome::NotReadable, "no file at all");
    WriteFile(folder.Zip(), "<html>Sign in first</html>");
    CheckRefused(folder, kPlenty, ExtractOutcome::NotReadable, "another kind of file");
    WriteZip(folder.Zip(), {{"a.txt", "hello world"}, {"b.txt", std::string(5000, 'b')}});
    const auto whole = ReadFile(folder.Zip());
    Replace(folder.Zip(), "hello", "jello");
    CheckRefused(folder, kPlenty, ExtractOutcome::NotReadable, "bytes that do not match their checksum");
    WriteFile(folder.Zip(), whole.substr(0, 2500));
    CheckRefused(folder, kPlenty, ExtractOutcome::NotReadable, "a ZIP cut short");
}

void TestCancel(const TestFolder& folder) {
    folder.Empty();
    WriteZip(folder.Zip(), {{"a.txt", "1"}, {"b.txt", "2"}});
    for (const uint64_t after : {uint64_t{0}, uint64_t{1}}) {
        const auto answer = ExtractZip(folder.Zip(), folder.Out(), kPlenty, [after](uint64_t files, uint64_t) { return files < after; });
        Check(answer.outcome == ExtractOutcome::Cancelled && answer.files.empty(), "cancelled after " + std::to_string(after));
        Check(folder.Others().empty(), "a cancelled one leaves nothing behind");
    }
}

}  // namespace

int main() {
    const TestFolder folder;
    TestGoodZip(folder);
    TestUnsafeNames(folder);
    TestChangedNames(folder);
    TestLongAndDeepNames(folder);
    TestNamesOutsideAscii(folder);
    TestNamesOneToTheDisk(folder);
    TestLinksAndPasswords(folder);
    TestLimits(folder);
    TestDamage(folder);
    TestCancel(folder);
    std::cout << "archive extract: OK\n";
    return 0;
}
