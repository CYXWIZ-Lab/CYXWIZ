#pragma once

// Thumbnails of image files for the image gallery and the Data Input
// dialog's preview (TOFIX178 1.3e): the whole image inside size x size,
// aspect kept (a tile crops it to its square when drawn). Files are decoded
// (OpenCV) and shrunk on two worker threads, newest request first; the
// textures are made on the UI thread in Pump(). At most `capacity` textures
// are kept, the least recently drawn go first.

#include "../core/image_gallery_presentation.h"
#include "../core/image_pipeline_preview.h"
#include "ui_widgets.h"

#include <imgui.h>

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace gui {

class ImageThumbnails {
public:
    ImageThumbnails(int size, size_t capacity);
    ~ImageThumbnails();
    ImageThumbnails(const ImageThumbnails&) = delete;
    ImageThumbnails& operator=(const ImageThumbnails&) = delete;

    struct Thumb {
        ImTextureID texture = 0;   // 0 while loading or when unreadable
        int width = 0, height = 0;
        bool failed = false;       // the file cannot be read as an image
    };
    // The thumbnail of `path`, asking for it when it is not there yet.
    Thumb Get(const std::string& path);
    // UI thread, once a frame: makes textures for decoded files and drops the
    // ones over capacity.
    void Pump(int max_uploads = 12);

private:
    struct Decoded {
        std::string path;
        std::vector<unsigned char> rgba;
        int width = 0, height = 0;
        bool failed = false;
    };
    struct Entry {
        Thumb thumb;
        uint64_t used = 0;
        bool queued = false;
    };
    void Work();
    Decoded Decode(const std::string& path) const;

    const int size_;
    const size_t capacity_;
    uint64_t frame_ = 0;
    std::map<std::string, Entry> entries_;   // UI thread only

    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<std::string> requests_;       // newest at the back
    std::vector<Decoded> done_;
    bool stop_ = false;
    std::vector<std::thread> workers_;
};

// What a tile shows over its picture (each may be null or empty).
struct ThumbnailText {
    const std::string* tag = nullptr;      // the class, bottom left
    const std::string* name = nullptr;     // the file name, bottom right
    const std::string* size = nullptr;     // "1023 x 768", top left
    const std::string* flag = nullptr;     // a failed check, top right
    const std::string* tooltip = nullptr;  // the hover text (null: the file name)
};

// The texture coordinates that crop a thumbnail to the tile's square
// (fill) or keep it whole (fit), and where it goes in the tile.
void ThumbnailPlacement(const ImageThumbnails::Thumb& thumb, bool fill, const ImVec2& at, float size, ImVec2* p0, ImVec2* p1,
                        ImVec2* uv0, ImVec2* uv1);

// A square tile of an image (Explore > Images, the Data Input dialog's
// strip, a Plot node's gallery): the thumbnail (or its placeholder), its
// labels, hover and selection washes. Returns true when clicked; `opened`
// on a double-click.
bool ThumbnailTile(ImageThumbnails& thumbs, const cyxwiz::image_gallery::Row& row, float size, bool fill,
                   const ThumbnailText& text, bool selected, bool* opened = nullptr);

// A preview picture on the GPU (Data Studio's image recipe, a Plot node's
// before-and-after): `first` its texture (a sheet's first tile), `sheet`
// every tile with its name when the picture is a sheet of channels and
// `with_sheet` asks for them (empty otherwise). Each texture made is added
// to `made`, for the caller to delete; a picture without pixels makes none.
struct PreviewTextures {
    uint32_t first = 0;
    std::vector<cyxwiz::ui::SheetTile> sheet;
};
PreviewTextures UploadPreviewPicture(const cyxwiz::PreviewPicture& picture, std::vector<uint32_t>& made,
                                     bool with_sheet = true);

}  // namespace gui
