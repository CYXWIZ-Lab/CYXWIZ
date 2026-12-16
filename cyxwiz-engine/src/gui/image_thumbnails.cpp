#include "image_thumbnails.h"

#include "icons.h"
#include "ui_tokens.h"
#include "../core/texture_manager.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>

namespace gui {

namespace {
constexpr size_t kMaxQueued = 400;  // older requests (scrolled away) are dropped

// A label on a wash of the window tone.
void Label(ImDrawList* dl, const ImVec2& at, const std::string& text, const ImVec4& colour) {
    const cyxwiz::ui::Tokens& t = cyxwiz::ui::CurrentTokens();
    const ImVec2 size = ImGui::CalcTextSize(text.c_str());
    dl->AddRectFilled(ImVec2(at.x - 3.0f, at.y - 1.0f), ImVec2(at.x + size.x + 3.0f, at.y + size.y + 1.0f),
                      cyxwiz::ui::ToU32(cyxwiz::ui::WithAlpha(t.bg_window, 0.8f)), 3.0f);
    dl->AddText(at, cyxwiz::ui::ToU32(colour), text.c_str());
}
}  // namespace

void ThumbnailPlacement(const ImageThumbnails::Thumb& thumb, bool fill, const ImVec2& at, float size, ImVec2* p0, ImVec2* p1,
                        ImVec2* uv0, ImVec2* uv1) {
    *uv0 = ImVec2(0, 0);
    *uv1 = ImVec2(1, 1);
    *p0 = at;
    *p1 = ImVec2(at.x + size, at.y + size);
    if (thumb.width <= 0 || thumb.height <= 0) return;
    const float aspect = static_cast<float>(thumb.width) / static_cast<float>(thumb.height);
    if (fill) {
        if (aspect > 1.0f) *uv0 = ImVec2((1.0f - 1.0f / aspect) * 0.5f, 0.0f), *uv1 = ImVec2(1.0f - uv0->x, 1.0f);
        else *uv0 = ImVec2(0.0f, (1.0f - aspect) * 0.5f), *uv1 = ImVec2(1.0f, 1.0f - uv0->y);
    } else {
        const float w = aspect >= 1.0f ? size : size * aspect;
        const float h = aspect >= 1.0f ? size / aspect : size;
        *p0 = ImVec2(at.x + (size - w) * 0.5f, at.y + (size - h) * 0.5f);
        *p1 = ImVec2(p0->x + w, p0->y + h);
    }
}

PreviewTextures UploadPreviewPicture(const cyxwiz::PreviewPicture& picture, std::vector<uint32_t>& made,
                                     bool with_sheet) {
    PreviewTextures out;
    if (picture.rgba.empty() || picture.width <= 0 || picture.height <= 0) return out;
    auto& textures = cyxwiz::TextureManager::Instance();
    const auto upload = [&](const uint8_t* rgba, int width, int height) {
        const uint32_t id = textures.CreateTextureFromUint8Data(rgba, width, height, 4);
        if (id) made.push_back(id);
        return id;
    };
    out.first = upload(picture.rgba.data(), picture.width, picture.height);
    if (!with_sheet || picture.more.empty()) return out;
    out.sheet.push_back({static_cast<ImTextureID>(out.first), picture.first_name});
    for (const auto& tile : picture.more)
        out.sheet.push_back({static_cast<ImTextureID>(upload(tile.rgba.data(), static_cast<int>(tile.width),
                                                             static_cast<int>(tile.height))),
                             tile.name});
    return out;
}

bool ThumbnailTile(ImageThumbnails& thumbs, const cyxwiz::image_gallery::Row& row, float size, bool fill,
                   const ThumbnailText& text, bool selected, bool* opened) {
    const cyxwiz::ui::Tokens& t = cyxwiz::ui::CurrentTokens();
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const bool clicked = ImGui::InvisibleButton("##tile", ImVec2(size, size));
    const bool hovered = ImGui::IsItemHovered();
    if (opened && hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) *opened = true;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImVec2 end(at.x + size, at.y + size);
    const auto thumb = thumbs.Get(row.path);
    dl->AddRectFilled(at, end, cyxwiz::ui::ToU32(t.bg_input), 4.0f);
    if (thumb.texture) {
        ImVec2 p0, p1, uv0, uv1;
        ThumbnailPlacement(thumb, fill, at, size, &p0, &p1, &uv0, &uv1);
        dl->AddImageRounded(thumb.texture, p0, p1, uv0, uv1, IM_COL32_WHITE, fill ? 4.0f : 0.0f);
    } else if (thumb.failed || !row.readable) {
        const ImVec2 icon = ImGui::CalcTextSize(ICON_FA_TRIANGLE_EXCLAMATION);
        dl->AddText(ImVec2(at.x + (size - icon.x) * 0.5f, at.y + (size - icon.y) * 0.5f), cyxwiz::ui::ToU32(t.caution),
                    ICON_FA_TRIANGLE_EXCLAMATION);
    }
    dl->PushClipRect(at, end, true);
    const float line = ImGui::GetTextLineHeight();
    if (text.size && !text.size->empty()) Label(dl, ImVec2(at.x + 5.0f, at.y + 4.0f), *text.size, t.text_dim);
    if (text.flag && !text.flag->empty()) {
        const float w = ImGui::CalcTextSize(text.flag->c_str()).x;
        Label(dl, ImVec2(end.x - w - 7.0f, at.y + 4.0f), *text.flag, t.caution);
    }
    float tag_w = 0.0f;
    if (text.tag && !text.tag->empty()) {
        Label(dl, ImVec2(at.x + 5.0f, end.y - line - 5.0f), *text.tag, t.text);
        tag_w = ImGui::CalcTextSize(text.tag->c_str()).x + 12.0f;
    }
    if (text.name && !text.name->empty()) {
        const float w = ImGui::CalcTextSize(text.name->c_str()).x;
        Label(dl, ImVec2(std::max(at.x + 5.0f + tag_w, end.x - w - 7.0f), end.y - line - 5.0f), *text.name, t.text_dim);
    }
    dl->PopClipRect();
    if (selected) {
        dl->AddRectFilled(at, end, cyxwiz::ui::ToU32(t.selection), 4.0f);
        dl->AddRect(ImVec2(at.x + 1.0f, at.y + 1.0f), ImVec2(end.x - 1.0f, end.y - 1.0f), cyxwiz::ui::ToU32(t.accent), 4.0f, 0, 2.0f);
    }
    else if (hovered) dl->AddRectFilled(at, end, cyxwiz::ui::ToU32(t.hover), 4.0f);
    if (hovered) ImGui::SetTooltip("%s", text.tooltip ? text.tooltip->c_str() : row.file.c_str());
    return clicked;
}

ImageThumbnails::ImageThumbnails(int size, size_t capacity)
    : size_(std::max(8, size)), capacity_(std::max<size_t>(16, capacity)) {
    for (int i = 0; i < 2; ++i) workers_.emplace_back([this] { Work(); });
}

ImageThumbnails::~ImageThumbnails() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        requests_.clear();
    }
    wake_.notify_all();
    for (auto& w : workers_) w.join();
    auto& textures = cyxwiz::TextureManager::Instance();
    for (const auto& [path, entry] : entries_)
        if (entry.thumb.texture) textures.DeleteTexture(static_cast<uint32_t>(entry.thumb.texture));
}

ImageThumbnails::Thumb ImageThumbnails::Get(const std::string& path) {
    Entry& entry = entries_[path];
    entry.used = frame_;
    if (entry.thumb.texture || entry.thumb.failed) return entry.thumb;
    if (!entry.queued) {
        entry.queued = true;
        std::lock_guard<std::mutex> lock(mutex_);
        requests_.push_back(path);
        while (requests_.size() > kMaxQueued) {
            // The oldest request was for a page no longer shown: ask again when drawn.
            const auto old = entries_.find(requests_.front());
            if (old != entries_.end()) old->second.queued = false;
            requests_.pop_front();
        }
        wake_.notify_one();
    }
    return entry.thumb;
}

void ImageThumbnails::Pump(int max_uploads) {
    ++frame_;
    std::vector<Decoded> ready;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const size_t n = std::min(done_.size(), static_cast<size_t>(std::max(1, max_uploads)));
        ready.assign(std::make_move_iterator(done_.begin()), std::make_move_iterator(done_.begin() + n));
        done_.erase(done_.begin(), done_.begin() + n);
    }
    if (!ready.empty()) wake_.notify_all();
    auto& textures = cyxwiz::TextureManager::Instance();
    for (auto& d : ready) {
        Entry& entry = entries_[d.path];
        entry.queued = false;
        if (d.failed) {
            entry.thumb.failed = true;
            continue;
        }
        const uint32_t id = textures.CreateTextureFromUint8Data(d.rgba.data(), d.width, d.height, 4);
        entry.thumb.texture = static_cast<ImTextureID>(id);
        entry.thumb.width = d.width;
        entry.thumb.height = d.height;
    }
    // Over capacity: drop what was drawn longest ago (never this frame's).
    if (entries_.size() > capacity_) {
        std::vector<std::pair<uint64_t, std::string>> by_age;
        for (const auto& [path, entry] : entries_)
            if (entry.used + 1 < frame_ && !entry.queued) by_age.push_back({entry.used, path});
        std::sort(by_age.begin(), by_age.end());
        for (size_t i = 0; i < by_age.size() && entries_.size() > capacity_; ++i) {
            const auto it = entries_.find(by_age[i].second);
            if (it->second.thumb.texture) textures.DeleteTexture(static_cast<uint32_t>(it->second.thumb.texture));
            entries_.erase(it);
        }
    }
}

void ImageThumbnails::Work() {
    for (;;) {
        std::string path;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            // A hidden or slow view can stop pumping uploads. Keep pending
            // work as file paths instead of expanding it into RGBA buffers.
            // One other worker can still finish an already-started decode.
            wake_.wait(lock, [this] {
                return stop_ || (!requests_.empty() && done_.size() < std::min(capacity_, kMaxQueued));
            });
            if (stop_) return;
            path = std::move(requests_.back());  // the newest: what is on screen now
            requests_.pop_back();
        }
        Decoded d;
        try {
            d = Decode(path);
        } catch (const cv::Exception&) {
            d.failed = true;
        }
        d.path = std::move(path);
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_) return;
        done_.push_back(std::move(d));
    }
}

ImageThumbnails::Decoded ImageThumbnails::Decode(const std::string& path) const {
    Decoded d;
    // 8-bit BGR, as the Engine shows colour. EXIF orientation is ignored, as
    // training, the index and the viewer read the pixels as stored: a phone
    // photo shows here the way the model gets it.
    cv::Mat image = cv::imread(path, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
    if (image.empty()) {
        d.failed = true;
        return d;
    }
    const double scale = std::min(1.0, static_cast<double>(size_) / std::max(image.cols, image.rows));
    d.width = std::max(1, static_cast<int>(image.cols * scale + 0.5));
    d.height = std::max(1, static_cast<int>(image.rows * scale + 0.5));
    if (image.cols != d.width || image.rows != d.height)
        cv::resize(image, image, cv::Size(d.width, d.height), 0, 0, cv::INTER_AREA);
    d.rgba.resize(static_cast<size_t>(d.width) * d.height * 4);
    cv::Mat rgba(d.height, d.width, CV_8UC4, d.rgba.data());
    cv::cvtColor(image, rgba, cv::COLOR_BGR2RGBA);
    return d;
}

}  // namespace gui
