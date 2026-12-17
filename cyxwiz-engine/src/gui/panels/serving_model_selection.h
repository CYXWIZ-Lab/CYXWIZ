#pragma once

#include "../../core/path_text.h"
#include <chrono>
#include <filesystem>
#include <string>
#include <utility>

namespace cyxwiz {

// The last explicit export or manual choice belongs to the session. An
// automatically suggested package belongs to the current project only.
class ServingModelSelection {
public:
    std::string path;

    void Select(std::string value) {
        path = std::move(value);
        Edited();
    }

    void Edited() {
        automatic_ = path.empty();
        refresh_at_ = {};
    }

    void Suggest(const std::string& project, bool reopening = false) {
        if (reopening) refresh_at_ = {};
        if (!automatic_ || (!reopening && project == project_)) return;
        project_ = project;
        path.clear();
        refresh_at_ = {};
        if (project.empty()) return;
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path newest;
        fs::file_time_type latest{};
        for (fs::directory_iterator it(PathFromText(project) / "exports", ec), end; !ec && it != end; it.increment(ec)) {
            if (it->path().extension() != ".cyxmodel" || !it->is_regular_file(ec)) continue;
            const auto written = it->last_write_time(ec);
            if (!ec && (newest.empty() || written > latest || (written == latest && it->path() < newest))) {
                newest = it->path();
                latest = written;
            }
        }
        path = PathText(newest);
    }

    struct Details {
        bool valid = false;
        bool folder = false;
        uintmax_t bytes = 0;
        size_t files = 0;
    };

    // Never enumerate a directory at the frame rate. An edit invalidates the
    // display immediately. Starting a deployment checks the path again.
    const Details& Inspect(std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) {
        if (now < refresh_at_) return details_;
        refresh_at_ = now + std::chrono::seconds(1);
        details_ = {};
        if (path.empty()) return details_;
        namespace fs = std::filesystem;
        std::error_code ec;
        const auto file = PathFromText(path);
        const auto status = fs::status(file, ec);
        if (fs::is_directory(status)) {
            details_.folder = true;
            for (fs::directory_iterator it(file, ec), end; !ec && it != end; it.increment(ec))
                if (it->is_regular_file(ec)) ++details_.files;
        } else if (fs::is_regular_file(status)) {
            details_.bytes = fs::file_size(file, ec);
        } else {
            return details_;
        }
        details_.valid = !ec;
        return details_;
    }

private:
    std::string project_;
    bool automatic_ = true;
    std::chrono::steady_clock::time_point refresh_at_{};
    Details details_;
};

}  // namespace cyxwiz
