#pragma once
// What the tests of downloaded files share: a server on this computer that
// remembers what it was asked, a folder of the test's own, and ZIP files made
// on the spot (TOFIX268). Include it before anything that brings in windows.h.

#include <httplib.h>

#include "backend_pack_path.h"
#include "core/path_text.h"
#include "core/user_folders.h"

#include <cyxwiz/utilities.h>

#include <archive.h>
#include <archive_entry.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace download_test {

// Ends without the destructors: a server's thread may still be running
inline void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cout.flush();
        std::cerr << "FAIL: " << message << std::endl;
        std::_Exit(1);
    }
}

inline bool Contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

inline std::string Sha256(const std::string& text) { return cyxwiz::Utilities::HashText(text, "sha256").sha256_hash; }

inline std::string ReadFile(const std::filesystem::path& path) {
    std::ifstream file(cyxwiz::runtime::BackendPackIoPath(path), std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

inline void WriteFile(const std::filesystem::path& path, const std::string& bytes) {
    std::ofstream file(cyxwiz::runtime::BackendPackIoPath(path), std::ios::binary | std::ios::trunc);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    Check(file.good(), "a test file is written");
}

// In the user folders of this test process alone (scratch_user_folders.cpp)
class TestFolder {
public:
    explicit TestFolder(const std::string& name) : path_(cyxwiz::UserFile(cyxwiz::UserCacheDir(), name)) { Empty(); }
    ~TestFolder() {
        std::error_code ignored;
        std::filesystem::remove_all(Disk(), ignored);
    }
    TestFolder(const TestFolder&) = delete;
    TestFolder& operator=(const TestFolder&) = delete;

    void Empty() const {
        std::filesystem::remove_all(Disk());
        std::filesystem::create_directories(Disk());
    }
    const std::filesystem::path& Path() const { return path_; }
    // Below it, as the disk takes it however long it is
    std::filesystem::path operator/(const std::string& name) const {
        return cyxwiz::runtime::BackendPackIoPath(path_ / cyxwiz::PathFromText(name));
    }
    // The files and folders right in it, in order
    std::vector<std::string> Names() const {
        std::vector<std::string> names;
        for (const auto& entry : std::filesystem::directory_iterator(Disk()))
            names.push_back(cyxwiz::PathText(entry.path().filename()));
        std::sort(names.begin(), names.end());
        return names;
    }
    // "" when it is empty
    std::string FirstName() const {
        const auto names = Names();
        return names.empty() ? std::string() : names.front();
    }
    // Every file, however deep, "/" between the folders, in order
    std::vector<std::string> Files() const {
        std::vector<std::string> files;
        const auto root = Disk();
        for (const auto& entry : std::filesystem::recursive_directory_iterator(root))
            if (entry.is_regular_file()) files.push_back(cyxwiz::GenericPathText(entry.path().lexically_relative(root)));
        std::sort(files.begin(), files.end());
        return files;
    }

private:
    std::filesystem::path Disk() const { return cyxwiz::runtime::BackendPackIoPath(path_); }

    const std::filesystem::path path_;
};

// A server on 127.0.0.1, which "localhost" reaches too: two hosts, one server
class Site {
public:
    using Answer = std::function<void(const httplib::Request&, httplib::Response&)>;

    Site() {
        const auto handle = [this](const httplib::Request& request, httplib::Response& response) {
            Answer answer;
            {
                const std::lock_guard<std::mutex> lock(mutex_);
                seen_.push_back(request);
                answer = answer_;
            }
            answer(request, response);
        };
        server_.Get(".*", handle);
        server_.Post(".*", handle);
        // Nothing written of an answer's start: the connection is closed
        server_.set_header_writer([this](httplib::Stream& stream, httplib::Headers& headers) {
            return hang_ups_ > 0 && hang_ups_-- > 0 ? 0 : httplib::detail::write_headers(stream, headers);
        });
        port_ = server_.bind_to_any_port("127.0.0.1");
        Check(port_ > 0, "the test server binds a port");
        thread_ = std::thread([this] { server_.listen_after_bind(); });
        server_.wait_until_ready();
    }
    ~Site() {
        server_.stop();
        thread_.join();
    }
    Site(const Site&) = delete;
    Site& operator=(const Site&) = delete;

    // From now on; forgets what was seen before
    void Answers(Answer answer) {
        const std::lock_guard<std::mutex> lock(mutex_);
        answer_ = std::move(answer);
        seen_.clear();
    }
    // The next `times` requests get no answer: their connection is closed
    void HangUp(int times) { hang_ups_ = times; }
    std::vector<httplib::Request> Requests() {
        const std::lock_guard<std::mutex> lock(mutex_);
        return seen_;
    }
    // Over how many connections the requests came
    size_t Connections() {
        const std::lock_guard<std::mutex> lock(mutex_);
        std::set<int> ports;
        for (const auto& request : seen_) ports.insert(request.remote_port);
        return ports.size();
    }
    std::string Url(const std::string& target, const std::string& host = "127.0.0.1") const {
        return "http://" + host + ":" + std::to_string(port_) + target;
    }
    int Port() const { return port_; }

private:
    httplib::Server server_;
    std::thread thread_;
    int port_ = 0;
    std::atomic<int> hang_ups_{0};
    std::mutex mutex_;
    Answer answer_;
    std::vector<httplib::Request> seen_;
};

struct Entry {
    std::string name;
    std::string text = {};
    unsigned type = AE_IFREG;  // AE_IFLNK: `text` is where it leads
};

inline void WriteZip(const std::filesystem::path& path, const std::vector<Entry>& entries, bool compressed = false) {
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

// The ZIP's bytes, for a server to send
inline std::string ZipBytes(const TestFolder& folder, const std::vector<Entry>& entries) {
    const auto path = folder / "made.zip";
    WriteZip(path, entries);
    auto bytes = ReadFile(path);
    std::filesystem::remove(path);
    return bytes;
}

}  // namespace download_test
