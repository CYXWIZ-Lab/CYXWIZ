// Explore > Samples > Viewer: zoom, pan, rotation and flip (core/image_viewer)
// and the full-size pixels, histograms and channel planes (core/image_pixels).
#include "../src/core/annotation_manager.h"
#include "../src/core/image_pixels.h"
#include "../src/core/image_viewer.h"
#include "../src/core/texture_manager.h"
#include "../src/gui/preview/image_preview.h"
#include "../src/gui/image_thumbnails.h"

#include <glad/glad.h>
#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <cmath>
#include <thread>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <string>

namespace {

namespace fs = std::filesystem;
namespace iv = cyxwiz::image_viewer;

int failures = 0;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

void CheckAnnotations(const fs::path& dir) {
    using namespace cyxwiz;
    const std::vector<Point2D> square{{0.2f, 0.9f}, {1.8f, 0.4f}, {1.6f, 1.1f}, {0.1f, 1.5f}};
    const auto counts = LabelingUtils::PolygonToRLE(square, 4, 3);
    Check(counts == std::vector<int>({0, 2, 1, 2, 7}), "COCO counts start with background and scan columns");
    const std::vector<std::vector<Point2D>> cases{square, {{1, 1}, {1, 1}, {1, 1}},
                                                 {{-2, 0}, {5, 2}, {2, 4}}, {{0, 0}, {3, 0}, {3, 2}, {0, 2}}};
    for (const auto& contour : cases) {
        const auto encoded = LabelingUtils::PolygonToRLE(contour, 4, 3);
        Check(LabelingUtils::RLEToMask(encoded, 4, 3) == LabelingUtils::CreateMaskFromContour(contour, 4, 3, true),
              "byte encoding matches the filled mask");
    }
    Check(LabelingUtils::PolygonToRLE({{0, 0}, {1, 1}}, 4, 3).empty(), "incomplete polygon has no counts");

    AnnotationManager manager;
    const int label = manager.AddClass("example", "plant");
    const int id = manager.AddAnnotation("example", 4, label, AnnotationType::Polygon, square, {}, 4, 3);
    auto& image = manager.GetAnnotationSet("example")->images.at(4);
    const auto saved = image.ToJson();
    auto restored = ImageAnnotations::FromJson(saved);
    Check(id == 1 && restored.ToJson() == saved && restored.annotations.size() == 1,
          "annotation JSON preserves image and next ID");
    const auto& item = restored.annotations.at(0);
    Check(item.class_name == "plant" && item.rle == counts && item.polygon.size() == square.size(),
          "stored class and polygon counts");
    Check(image.AddAnnotation(item) == 2 && item.id == 1 && image.annotations.back().rle == counts,
          "adding an lvalue leaves its ID and counts intact");

    const auto path = dir / "annotations.json";
    Check(manager.ExportCOCO("example", path.string()), "export annotation file");
    std::ifstream stream(path);
    const auto coco = nlohmann::json::parse(stream);
    const auto& rows = coco.at("annotations");
    const auto& points = rows.at(0).at("segmentation").at(0);
    Check(rows.size() == 2 && rows.at(1).at("id") == 2 && rows.at(0).at("image_id") == 5 &&
              rows.at(0).at("category_id") == label + 1 && points.size() == 8 &&
              points.at(0).get<float>() == square.front().x && points.at(7).get<float>() == square.back().y,
          "COCO keeps original coordinates and one-based IDs");
}

// Record the GL ownership calls without a window or driver context.
std::set<GLuint> live_textures;
GLuint next_texture_id = 1;
int updates = 0;

void APIENTRY Generate(GLsizei n, GLuint* ids) {
    for (GLsizei i = 0; i < n; ++i) {
        ids[i] = next_texture_id++;
        live_textures.insert(ids[i]);
    }
}
void APIENTRY Destroy(GLsizei n, const GLuint* ids) {
    for (GLsizei i = 0; i < n; ++i) Check(live_textures.erase(ids[i]) == 1, "delete a live texture exactly once");
}
void APIENTRY Bind(GLenum, GLuint) {}
void APIENTRY Parameter(GLenum, GLenum, GLint) {}
void APIENTRY Parameters(GLenum, GLenum, const GLint*) {}
void APIENTRY PixelStore(GLenum, GLint) {}
std::vector<uint8_t> uploaded_pixel;
void APIENTRY Upload(GLenum, GLint, GLint, GLsizei width, GLsizei height, GLint, GLenum format,
                     GLenum, const void* data) {
    if (width == 1 && height == 1 && format == GL_RGBA && data) {
        const auto* p = static_cast<const uint8_t*>(data);
        uploaded_pixel.assign(p, p + 4);
    }
}
void APIENTRY Update(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, const void*) { ++updates; }
void APIENTRY GetInteger(GLenum name, GLint* value) {
    Check(name == GL_MAX_TEXTURE_SIZE, "query the texture limit");
    *value = 2048;
}

template<typename T>
struct ScopedStub {
    T& function;
    T saved;
    ScopedStub(T& target, T replacement) : function(target), saved(target) { function = replacement; }
    ~ScopedStub() { function = saved; }
};

void CheckFileTextureLifetime();

void CheckTextureOwnership(const fs::path& dir) {
    const ScopedStub generate(glGenTextures, &Generate);
    const ScopedStub destroy(glDeleteTextures, &Destroy);
    const ScopedStub bind(glBindTexture, &Bind);
    const ScopedStub parameter(glTexParameteri, &Parameter);
    const ScopedStub parameters(glTexParameteriv, &Parameters);
    const ScopedStub pixel_store(glPixelStorei, &PixelStore);
    const ScopedStub upload(glTexImage2D, &Upload);
    const ScopedStub update(glTexSubImage2D, &Update);
    const ScopedStub get_integer(glGetIntegerv, &GetInteger);
    auto& manager = cyxwiz::TextureManager::Instance();
    const float data[8] = {};
    const auto colour = manager.CreateTextureFromFloatData(data, 2, 1, 4);
    Check(colour && manager.GetMemoryUsage() == 8, "two uncached RGBA pixels");
    Check(manager.UpdateTexture(colour, data, 1, 1, 4) &&
              !manager.UpdateTexture(colour, data, 3, 1, 1) &&
              !manager.UpdateTexture(colour, data, 1, 1, 5) &&
              !manager.UpdateTexture(9999, data, 1, 1, 1) && updates == 1 && manager.GetMemoryUsage() == 8,
          "only valid subimages upload and the allocation size stays fixed");

    manager.SetMaxCacheSize(2);
    const auto cached = [&](const char* key) { return manager.GetOrCreateCachedTexture(key, data, 2, 1, 1); };
    const auto a = cached("a"), b = cached("b");
    Check(a && b && cached("a") == a && manager.GetMemoryUsage() == 12, "a cache hit updates recency");
    Check(!manager.GetOrCreateCachedTexture("bad", nullptr, 2, 1, 1) && live_textures.contains(b),
          "failed creation leaves the previous cache intact");
    const auto c = cached("c");
    Check(live_textures == std::set<GLuint>{colour, a, c} && manager.GetMemoryUsage() == 12,
          "eviction retires only the oldest ID");
    manager.DeleteTexture(a);
    manager.DeleteTexture(a);
    const auto replacement = cached("a");
    manager.SetMaxCacheSize(1);
    Check(replacement != a && live_textures == std::set<GLuint>{colour, replacement} && manager.GetMemoryUsage() == 10,
          "explicit deletion removes stale age entries before key reuse");
    manager.SetMaxCacheSize(0);
    Check(!cached("disabled") && live_textures == std::set<GLuint>{colour} && manager.GetMemoryUsage() == 8,
          "disabled cache retains only explicit textures");
    manager.SetMaxCacheSize(100);
    Check(cached("back") != 0, "cache can be re-enabled");
    manager.ClearCache();
    Check(live_textures == std::set<GLuint>{colour} && manager.GetMemoryUsage() == 8, "clear preserves explicit textures");
    manager.DeleteTexture(colour);
    Check(manager.GetMemoryUsage() == 0 && live_textures.empty(), "explicit delete releases the allocation");

    const auto transparent = (dir / "transparent.png").string();
    Check(cv::imwrite(transparent, cv::Mat(1, 1, CV_8UC4, cv::Scalar(4, 17, 33, 119))),
          "write file preview with alpha");
    const auto rgba = manager.LoadTextureFromFile(transparent);
    Check(rgba && uploaded_pixel == std::vector<uint8_t>({33, 17, 4, 119}),
          "file upload matches the viewer RGBA conversion");
    manager.DeleteTexture(rgba);

    const std::string path = (dir / "strip.png").string();
    cv::imwrite(path, cv::Mat(2215, 1, CV_8UC1, cv::Scalar(32)));
    int w = 0, h = 0;
    Check(manager.LoadTextureFromFile(path, &w, &h) && w == 1 && h == 2048 && manager.GetMemoryUsage() == 2048 * 4,
          "file uploads reach the exact texture limit");
    Check(cached("final") != 0, "cached and explicit IDs coexist");
    manager.DeleteAllTextures();
    Check(manager.GetMemoryUsage() == 0 && live_textures.empty(), "shutdown releases both ownership paths");
    CheckFileTextureLifetime();

    // Request more files than the decoder backlog can hold. Track this
    // whole page as visible, and let Pump consume just one upload per frame.
    {
        gui::ImageThumbnails thumbs(8, 16);
        std::vector<std::string> files;
        for (int i = 0; i < 21; ++i) {
            files.push_back((dir / ("thumb" + std::to_string(i) + ".png")).string());
            Check(cv::imwrite(files.back(), cv::Mat(8, 16, CV_8UC3, cv::Scalar(i, 45, 103))), "write thumbnail");
            thumbs.Get(files.back());
        }
        const auto bad = (dir / "broken.png").string();
        thumbs.Get(bad);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        bool complete = false;
        do {
            thumbs.Pump(1);
            complete = thumbs.Get(bad).failed;
            for (const auto& thumbnail_path : files) {
                const auto tile = thumbs.Get(thumbnail_path);
                if (!tile.texture || tile.width != 8 || tile.height != 4) complete = false;
            }
            if (!complete) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        } while (!complete && std::chrono::steady_clock::now() < deadline);
        Check(complete && live_textures.size() == files.size(), "slow uploads resume and preserve aspect ratio");
        thumbs.Pump(1);
        thumbs.Pump(1);
        Check(live_textures.size() <= 16, "offscreen thumbnails evicted to capacity");
    }
    Check(live_textures.empty() && manager.GetMemoryUsage() == 0, "thumbnail shutdown retires all uploads");
    manager.DeleteAllTextures();
}

bool Near(float a, float b) { return std::fabs(a - b) < 1e-3f; }

void CheckZoom() {
    // 1023 x 768 in a 744 x 560 area: the width limits it (744 / 1023).
    Check(Near(iv::FitZoom({}, 1023, 768, 744.0f, 560.0f), 744.0f / 1023.0f), "fit by the width");
    // A quarter turn swaps the sides: 768 wide, 1023 tall.
    Check(Near(iv::FitZoom({1, false}, 1023, 768, 744.0f, 560.0f), 560.0f / 1023.0f), "fit after a quarter turn");
    Check(Near(iv::FitZoom({}, 20, 10, 800.0f, 800.0f), 16.0f), "a small image enlarges up to 16x");
    Check(Near(iv::StepZoom(0.6667f, 1), 1.0f) && Near(iv::StepZoom(0.6667f, -1), 0.5f), "a fitted 2/3 is the 67 % step");
    Check(Near(iv::StepZoom(16.0f, 1), 16.0f) && Near(iv::StepZoom(0.0625f, -1), 0.0625f), "steps stop at the ends");
    Check(iv::ZoomText(0.667f) == "67 %" && iv::ZoomText(16.0f) == "1600 %", "zoom text");

    // Zooming at a point keeps that point over the same pixel.
    const iv::View before{1.0f, 10.0f, -4.0f};
    const iv::View after = iv::ZoomAt(before, 4.0f, 50.0f, 30.0f);
    // The pixel under (50, 30) sits (50 - 10, 30 + 4) / zoom from the image centre.
    Check(Near((50.0f - after.pan_x) / after.zoom, (50.0f - before.pan_x) / before.zoom) &&
              Near((30.0f - after.pan_y) / after.zoom, (30.0f - before.pan_y) / before.zoom),
          "zoom at a point keeps its pixel");
}

void CheckOrientation() {
    int x = 0, y = 0;
    // 4 x 2 image. Shown as it is: (0.5, 0.5) is pixel (0, 0); (3.5, 1.5) is (3, 1).
    Check(iv::SourcePixel({}, 4, 2, 0.5f, 0.5f, &x, &y) && x == 0 && y == 0, "top left");
    Check(iv::SourcePixel({}, 4, 2, 3.5f, 1.5f, &x, &y) && x == 3 && y == 1, "bottom right");
    Check(!iv::SourcePixel({}, 4, 2, 4.5f, 0.5f, &x, &y), "outside the image");
    // Mirrored: the shown top left is the image's top right.
    Check(iv::SourcePixel({0, true}, 4, 2, 0.5f, 0.5f, &x, &y) && x == 3 && y == 0, "flip");
    // A clockwise quarter turn shows 2 wide, 4 tall; its top left is the
    // image's bottom left, its top right the image's top left.
    Check(iv::SourcePixel({1, false}, 4, 2, 0.5f, 0.5f, &x, &y) && x == 0 && y == 1, "quarter turn: top left");
    Check(iv::SourcePixel({1, false}, 4, 2, 1.5f, 0.5f, &x, &y) && x == 0 && y == 0, "quarter turn: top right");
    Check(iv::SourcePixel({1, false}, 4, 2, 1.5f, 3.5f, &x, &y) && x == 3 && y == 0, "quarter turn: bottom right");
    // A half turn: the shown top left is the image's bottom right.
    Check(iv::SourcePixel({2, false}, 4, 2, 0.5f, 0.5f, &x, &y) && x == 3 && y == 1, "half turn");
    const auto uv = iv::CornerUVs({1, false});
    Check(Near(uv[0].u, 0.0f) && Near(uv[0].v, 1.0f) && Near(uv[1].u, 0.0f) && Near(uv[1].v, 0.0f), "quarter turn corners");
    float w = 0, h = 0;
    iv::ShownSize({3, true}, 4, 2, &w, &h);
    Check(Near(w, 2.0f) && Near(h, 4.0f), "three quarter turn swaps the sides");
    Check(iv::HexColour(81, 71, 61) == "#51473d", "hex colour");
}

void CheckPixels(const fs::path& dir) {
    // 2 x 1 colour PNG: pure red, pure blue (OpenCV writes BGR).
    cv::Mat colour(1, 2, CV_8UC3);
    colour.at<cv::Vec3b>(0, 0) = {0, 0, 255};
    colour.at<cv::Vec3b>(0, 1) = {255, 0, 0};
    const std::string path = (dir / "two.png").string();
    cv::imwrite(path, colour);
    const auto pixels = cyxwiz::DecodeImagePixels(path);
    Check(pixels.error.empty() && pixels.width == 2 && pixels.height == 1 && pixels.channels == 3 && pixels.bits == 8,
          "colour PNG decodes");
    Check(pixels.rgba.size() == 8 && pixels.rgba[0] == 255 && pixels.rgba[2] == 0 && pixels.rgba[6] == 255 && pixels.rgba[3] == 255,
          "RGBA order, opaque");
    const auto h = cyxwiz::ComputeHistograms(pixels);
    Check(h.red.bins[31] == 1 && h.red.bins[0] == 1 && std::fabs(h.red.mean - 127.5) < 1e-9 &&
              std::fabs(h.red.std_dev - 127.5) < 1e-9,
          "red histogram, mean and std");
    // Luminance as the Grayscale node: red 0.2989 * 255 = 76, blue 0.114 * 255 = 29.
    const auto grey = cyxwiz::PlaneRgba(pixels, cyxwiz::ImagePlane::Luminance);
    Check(grey.size() == 8 && grey[0] == 76 && grey[4] == 29 && grey[1] == 76 && grey[3] == 255, "luminance plane");
    Check(h.luminance.bins[76 / 8] == 1 && h.luminance.bins[29 / 8] == 1, "luminance histogram");

    // 16-bit colour with alpha scales to 8 bits; alpha has its own histogram.
    cv::Mat grey_alpha(1, 1, CV_16UC4, cv::Scalar(65535, 65535, 65535, 32896));
    const std::string ga = (dir / "ga.png").string();
    cv::imwrite(ga, grey_alpha);
    const auto ga_pixels = cyxwiz::DecodeImagePixels(ga);
    Check(ga_pixels.channels == 4 && ga_pixels.bits == 16 && ga_pixels.HasAlpha() && ga_pixels.rgba[0] == 255 &&
              ga_pixels.rgba[3] == 128,
          "16-bit RGBA");
    Check(cyxwiz::ComputeHistograms(ga_pixels).alpha.bins[128 / 8] == 1, "alpha histogram");

    // The display copy: shrunk to the texture limit, aspect kept; the full
    // pixels stay for the readout.
    cv::Mat wide(2, 8, CV_8UC3, cv::Scalar(10, 20, 30));
    const std::string wide_path = (dir / "wide.png").string();
    cv::imwrite(wide_path, wide);
    const auto wide_pixels = cyxwiz::DecodeImagePixels(wide_path);
    const auto shrunk = cyxwiz::MakeImageDisplay(wide_pixels, 4);
    Check(shrunk.width == 4 && shrunk.height == 1 && shrunk.colour.size() == 16 && shrunk.luminance.size() == 16 &&
              shrunk.alpha.empty() && shrunk.colour[0] == 30 && wide_pixels.width == 8,
          "display shrunk to the limit");
    const auto whole = cyxwiz::MakeImageDisplay(wide_pixels, 4096);
    Check(whole.width == 8 && whole.height == 2 && whole.colour == wide_pixels.rgba, "no shrink under the limit");

    // 2215 * (2048.0 / 2215) rounds just below 2048 in double precision.
    cyxwiz::ImagePixels thin;
    thin.width = 2215;
    thin.height = 1;
    thin.channels = 4;
    thin.rgba.assign(2215 * 4, 127);
    const auto strip = cyxwiz::MakeImageDisplay(thin, 2048);
    Check(strip.width == 2048 && strip.height == 1 && strip.colour.size() == 2048 * 4,
          "the longer side reaches the exact texture limit");

    cyxwiz::ImagePixels pair;
    pair.width = 2;
    pair.height = 1;
    pair.channels = 4;
    pair.rgba = {100, 40, 10, 100, 200, 20, 30, 200};
    const auto average = cyxwiz::MakeImageDisplay(pair, 1);
    Check(average.colour == std::vector<uint8_t>({150, 30, 20, 150}) &&
              average.alpha == std::vector<uint8_t>({150, 150, 150, 255}) &&
              average.luminance == std::vector<uint8_t>({65, 65, 65, 255}) && pair.rgba.front() == 100,
          "area-averaged RGBA, alpha and luminance preserve the original readout");
    pair.rgba.pop_back();
    Check(cyxwiz::MakeImageDisplay(pair, 1).colour.empty() && cyxwiz::MakeImageDisplay(pair, 2).colour.empty() &&
              cyxwiz::PlaneRgba(pair, cyxwiz::ImagePlane::Alpha).empty(),
          "incomplete RGBA rows produce no texture or plane");

    // Five channels (a multi-band TIFF): the first three show as colour. This
    // OpenCV cannot write one (imwrite takes 1, 3 or 4 channels), so the
    // check runs only where it can.
    cv::Mat bands(1, 1, CV_8UC(5));
    for (int c = 0; c < 5; ++c) bands.data[c] = static_cast<uchar>(c + 1);  // bands 1 .. 5
    const std::string bands_path = (dir / "bands.tif").string();
    bool written = false;
    try {
        written = cv::imwrite(bands_path, bands);
    } catch (const cv::Exception&) {
    }
    if (written) {
        const auto five = cyxwiz::DecodeImagePixels(bands_path);
        Check(five.error.empty() && five.channels == 3 && five.rgba[0] == 3 && five.rgba[2] == 1,
              "five bands show the first three: " + five.error);
    }

    std::ofstream(dir / "broken.png") << "not an image";
    Check(!cyxwiz::DecodeImagePixels((dir / "broken.png").string()).error.empty(), "a broken file says why");
}

void CheckFileTextureLifetime() {
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_test_image_viewer";
    fs::create_directories(dir);
    const auto left = (dir / "pane.png").string();
    const auto right = (dir / "popup.png").string();
    Check(cv::imwrite(left, cv::Mat(1, 2, CV_8UC3, cv::Scalar(0, 64, 255))) &&
              cv::imwrite(right, cv::Mat(3, 1, CV_8UC3, cv::Scalar(255, 128, 0))),
          "write separate pane and popup fixtures");
    auto& textures = cyxwiz::TextureManager::Instance();
    {
        gui::ImagePreviewRenderer pane, popup;
        const auto first_id = next_texture_id;
        Check(pane.LoadFile(left) && popup.LoadFile(right), "both previews can own a texture");
        Check(live_textures.size() == 2 && textures.GetMemoryUsage() == 20, "both queued images stay alive");
        Check(pane.LoadFile(left) && popup.LoadFile(right) && next_texture_id == first_id + 2,
              "redrawing stable paths skips uploads");
        Check(pane.LoadFile(right) && live_textures.size() == 2 && !live_textures.contains(first_id) &&
                  live_textures.contains(first_id + 1) && textures.GetMemoryUsage() == 24,
              "changing the pane leaves the popup texture alone");
        const auto invalid = (dir / "invalid-preview.png").string();
        std::ofstream(invalid) << "not an image";
        Check(!pane.LoadFile(invalid) && live_textures.size() == 1 && textures.GetMemoryUsage() == 12,
              "failed replacement releases the old pane texture");
        pane.ClearFile();
    }
    Check(live_textures.empty() && textures.GetMemoryUsage() == 0, "destroying previews releases their textures");
}

}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / "cyxwiz_test_image_viewer";
    fs::create_directories(dir);
    CheckZoom();
    CheckOrientation();
    CheckPixels(dir);
    CheckAnnotations(dir);
    CheckTextureOwnership(dir);
    std::error_code ec;
    fs::remove_all(dir, ec);
    if (failures) return 1;
    std::cout << "Image viewer passed\n";
    return 0;
}
