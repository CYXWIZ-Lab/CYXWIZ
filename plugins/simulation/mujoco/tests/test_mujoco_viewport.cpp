// The MuJoCo Viewport's pieces without a window: the GIF writer (decoded back
// here, frame by frame), the recorder (GIF timing from the simulation, PNG
// frames, screenshots read back) and the saved choices (Preferences >
// Simulation) through a PluginContext that keeps settings in memory.

#include "mj_gif_writer.h"
#include "mj_recorder.h"
#include "env/mj_stress.h"
#include "env/mj_inspect.h"
#include "env/mj_physics.h"
#include "env/mj_history.h"
#include "env/mj_ghost.h"
#include "env/mj_model_ref.h"
#include "mj_env_library.h"
#include "mj_env_manager.h"
#include "mj_viewport_settings.h"

#include "plugin/plugin_context.h"

#include <mujoco/mujoco.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <thread>
#include <vector>

using namespace cyxwiz::plugin;
using namespace cyxwiz::plugin::mujoco;

namespace {

int failures = 0;

void Check(bool ok, const std::string& what) {
    if (ok) return;
    ++failures;
    std::printf("FAIL: %s\n", what.c_str());
}

std::vector<uint8_t> ReadFile(const std::filesystem::path& file) {
    std::ifstream in(file, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), {});
}

// A small GIF reader: the canvas size, the loop extension, and each frame's
// delay and palette indices
struct Gif {
    int width = 0, height = 0;
    bool loops = false;
    std::vector<std::array<uint8_t, 3>> palette;
    std::vector<int> delays;
    std::vector<std::vector<uint8_t>> frames;
    std::string error;
};

std::vector<uint8_t> DecodeLzw(const std::vector<uint8_t>& data, int min_code_size, size_t pixels,
                               std::string& error) {
    const int clear = 1 << min_code_size, end = clear + 1;
    std::vector<std::vector<uint8_t>> dict;
    const auto reset = [&] {
        dict.clear();
        for (int i = 0; i < clear; ++i) dict.push_back({static_cast<uint8_t>(i)});
        dict.push_back({});
        dict.push_back({});
    };
    reset();
    int code_size = min_code_size + 1;
    size_t bit = 0;
    std::vector<uint8_t> out;
    int previous = -1;
    while (true) {
        if (bit + code_size > data.size() * 8) {
            error = "the image data ended without the end code";
            return out;
        }
        int code = 0;
        for (int i = 0; i < code_size; ++i, ++bit)
            if (data[bit / 8] & (1 << (bit % 8))) code |= 1 << i;
        if (code == clear) {
            reset();
            code_size = min_code_size + 1;
            previous = -1;
            continue;
        }
        if (code == end) break;
        std::vector<uint8_t> entry;
        if (code < static_cast<int>(dict.size())) {
            entry = dict[code];
            if (previous >= 0) {
                std::vector<uint8_t> added = dict[previous];
                added.push_back(entry[0]);
                dict.push_back(added);
            }
        } else if (code == static_cast<int>(dict.size()) && previous >= 0) {
            entry = dict[previous];
            entry.push_back(entry[0]);
            dict.push_back(entry);
        } else {
            error = "a code past the dictionary";
            return out;
        }
        out.insert(out.end(), entry.begin(), entry.end());
        previous = code;
        if (static_cast<int>(dict.size()) == (1 << code_size) && code_size < 12) ++code_size;
    }
    if (out.size() != pixels) error = "the frame has " + std::to_string(out.size()) + " pixels";
    return out;
}

Gif ReadGif(const std::filesystem::path& file) {
    Gif gif;
    const std::vector<uint8_t> b = ReadFile(file);
    if (b.size() < 13 || std::string(b.begin(), b.begin() + 6) != "GIF89a") {
        gif.error = "not a GIF89a";
        return gif;
    }
    gif.width = b[6] | (b[7] << 8);
    gif.height = b[8] | (b[9] << 8);
    size_t p = 13;
    if (b[10] & 0x80) {
        const size_t entries = size_t{1} << ((b[10] & 7) + 1);
        for (size_t i = 0; i < entries; ++i) gif.palette.push_back({b[p + i * 3], b[p + i * 3 + 1], b[p + i * 3 + 2]});
        p += 3 * entries;
    }
    int delay = 0;
    while (p < b.size()) {
        const uint8_t kind = b[p++];
        if (kind == 0x3B) return gif;  // trailer
        if (kind == 0x21) {
            const uint8_t label = b[p++];
            if (label == 0xF9) delay = b[p + 2] | (b[p + 3] << 8);
            if (label == 0xFF && std::string(b.begin() + p + 1, b.begin() + p + 12) == "NETSCAPE2.0") gif.loops = true;
            while (b[p] != 0) p += b[p] + 1u;
            ++p;
            continue;
        }
        if (kind != 0x2C) {
            gif.error = "an unknown block";
            return gif;
        }
        p += 9;  // the frame's position, size and flags
        const int min_code_size = b[p++];
        std::vector<uint8_t> data;
        while (b[p] != 0) {
            data.insert(data.end(), b.begin() + p + 1, b.begin() + p + 1 + b[p]);
            p += b[p] + 1u;
        }
        ++p;
        gif.frames.push_back(
            DecodeLzw(data, min_code_size, static_cast<size_t>(gif.width) * gif.height, gif.error));
        gif.delays.push_back(delay);
        if (!gif.error.empty()) return gif;
    }
    gif.error = "no trailer";
    return gif;
}

// A frame with a gradient, noise-like detail and a block that moves with `t`,
// so the dictionary fills and clears many times
std::vector<uint8_t> Picture(int width, int height, int t) {
    std::vector<uint8_t> rgb(static_cast<size_t>(width) * height * 3);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            uint8_t* px = &rgb[(static_cast<size_t>(y) * width + x) * 3];
            px[0] = static_cast<uint8_t>(x * 255 / width);
            px[1] = static_cast<uint8_t>(((x * 7 + y * 13 + t * 5) * 2654435761u) >> 24);
            px[2] = (x / 16 + t) % 4 == 0 && y > height / 3 ? 230 : static_cast<uint8_t>(y * 255 / height);
        }
    return rgb;
}

void CheckGifWriter(const std::filesystem::path& dir) {
    const int w = 97, h = 61;  // odd sizes: rows do not line up with anything
    const std::filesystem::path file = dir / "frames.gif";
    std::vector<std::vector<uint8_t>> pictures;
    MjGifWriter gif;
    {
        std::string error;
        Check(gif.Open(file, w, h, error), "the GIF opens: " + error);
        for (int t = 0; t < 4; ++t) {
            pictures.push_back(Picture(w, h, t));
            Check(gif.AddFrame(pictures.back().data(), t == 3 ? 1 : 5 + t, error), "frame " + std::to_string(t) + ": " + error);
        }
        Check(gif.Frames() == 4, "four frames written");
        Check(gif.Close(error), "the GIF closes: " + error);
    }
    const Gif read = ReadGif(file);
    Check(read.error.empty(), "the GIF reads back: " + read.error);
    Check(read.width == w && read.height == h && read.loops, "its size, and it loops");
    Check(read.frames.size() == 4, "four frames read back");
    Check(read.delays == std::vector<int>({5, 6, 7, 2}), "each frame's delay (a delay under 2 becomes 2)");
    Check(read.palette.size() == 256 && !gif.Palette().empty() &&
              std::equal(gif.Palette().begin(), gif.Palette().end(), read.palette.begin()),
          "the file's palette is the one cut from the first frame");
    for (size_t f = 0; f < read.frames.size() && f < pictures.size(); ++f) {
        bool same = true;
        for (int y = 0; y < h && same; ++y)
            for (int x = 0; x < w && same; ++x) {
                const uint8_t* px = &pictures[f][(static_cast<size_t>(y) * w + x) * 3];
                same = read.frames[f][static_cast<size_t>(y) * w + x] == gif.IndexOf(px[0], px[1], px[2], x, y);
            }
        Check(same, "frame " + std::to_string(f) + " decodes to the palette indices written");
    }
}

// The walk's bug: a grey sky came back purple and green. A grey gradient
// with a few coloured shapes (a rendered scene's make-up) keeps its greys
void CheckGifColours(const std::filesystem::path& dir) {
    const int w = 320, h = 180;
    std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* px = &rgb[(static_cast<size_t>(y) * w + x) * 3];
            const uint8_t grey = static_cast<uint8_t>(90 + y * 80 / h);  // sky: 90 .. 170
            px[0] = px[1] = px[2] = grey;
            if (y > h / 2 && ((x / 20 + y / 20) & 1)) px[0] = px[1] = px[2] = 20;                 // floor squares
            if (y > h / 2 && !((x / 20 + y / 20) & 1)) { px[0] = 200; px[1] = 225; px[2] = 205; }  // pale green squares
            if (x > 140 && x < 200 && y > 60 && y < 70) { px[0] = 190; px[1] = 140; px[2] = 90; }  // the body
        }
    MjGifWriter gif;
    std::string error;
    Check(gif.Open(dir / "colours.gif", w, h, error) && gif.AddFrame(rgb.data(), 5, error) && gif.Close(error),
          "a scene-like frame is written: " + error);
    const Gif read = ReadGif(dir / "colours.gif");
    Check(read.error.empty() && read.frames.size() == 1, "and reads back: " + read.error);
    if (read.frames.size() != 1) return;
    double total = 0.0;
    int worst_tint = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const uint8_t* px = &rgb[(static_cast<size_t>(y) * w + x) * 3];
            const auto& c = read.palette[read.frames[0][static_cast<size_t>(y) * w + x]];
            for (int ch = 0; ch < 3; ++ch) total += std::abs(int(c[ch]) - int(px[ch]));
            if (px[0] == px[1] && px[1] == px[2])
                worst_tint = std::max({worst_tint, std::abs(int(c[0]) - int(c[1])), std::abs(int(c[1]) - int(c[2]))});
        }
    const double mean = total / (3.0 * w * h);
    Check(mean < 4.0, "colours come back within 4 levels on average (got " + std::to_string(mean) + ")");
    Check(worst_tint <= 8, "greys stay grey: no channel more than 8 levels off the others (got " +
                               std::to_string(worst_tint) + ")");
}

bool WaitForResult(MjRecorder& recorder, MjRecorder::Result& result) {
    for (int i = 0; i < 500; ++i) {
        if (recorder.TakeResult(result)) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}

// Bottom row first, as the renderer reads it
std::vector<unsigned char> RendererFrame(int width, int height, int t) {
    const std::vector<uint8_t> top = Picture(width, height, t);
    std::vector<unsigned char> bottom(top.size());
    const size_t row = static_cast<size_t>(width) * 3;
    for (int y = 0; y < height; ++y) std::copy_n(top.data() + row * y, row, bottom.data() + row * (height - 1 - y));
    return bottom;
}

void CheckRecorder(const std::filesystem::path& dir) {
    const int w = 800, h = 300;  // wider than a GIF's 640: scaled down
    // A GIF timed by the simulation: 0.05 s steps play as 5 hundredths
    {
        MjRecorder recorder;
        std::string error;
        Check(recorder.Start(dir / "run.gif", MjRecorder::Format::Gif, error), "a GIF recording starts: " + error);
        Check(!recorder.Start(dir / "again.gif", MjRecorder::Format::Gif, error), "a second one is refused");
        const auto frame = RendererFrame(w, h, 0);
        double t = 0.0;
        for (int i = 0; i < 10; ++i, t += 0.05) {
            recorder.AddFrame(RendererFrame(w, h, i), w, h, t);
            recorder.AddFrame(frame, w, h, t);  // the scene has not moved: not taken
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        recorder.AddFrame(frame, w, h, 0.0);  // an episode's reset sends the clock back
        Check(recorder.Frames() == 11, "a frame each time the simulation time moves (11, got " +
                                           std::to_string(recorder.Frames()) + ")");
        recorder.Stop();
        MjRecorder::Result result;
        Check(WaitForResult(recorder, result) && result.ok, "the GIF is written: " + result.error);
        Check(result.frames == 11 && result.path == dir / "run.gif", "the result names the file and the frames");
        const Gif read = ReadGif(dir / "run.gif");
        Check(read.error.empty() && read.width == 640 && read.height == 240, "scaled to 640 wide, the same shape");
        Check(read.frames.size() == 11, "11 frames in the GIF");
        int total = 0;
        for (const int d : read.delays) total += d;
        Check(!read.delays.empty() && read.delays.front() == 5 && total == 55,
              "each 0.05 s step plays 5 hundredths; after the reset the last step's length (55 in all, got " +
                  std::to_string(total) + ")");
    }
    // PNG frames into a folder
    {
        MjRecorder recorder;
        std::string error;
        Check(recorder.Start(dir / "frames", MjRecorder::Format::PngFrames, error), "PNG frames start: " + error);
        for (int i = 0; i < 3; ++i) recorder.AddFrame(RendererFrame(64, 32, i), 64, 32, i * 0.02);
        recorder.Stop();
        MjRecorder::Result result;
        Check(WaitForResult(recorder, result) && result.ok && result.frames == 3, "three PNG frames: " + result.error);
        int x = 0, y = 0, n = 0;
        unsigned char* png = stbi_load((dir / "frames" / "frame_000003.png").string().c_str(), &x, &y, &n, 3);
        Check(png && x == 64 && y == 32, "frame_000003.png is 64 x 32");
        if (png) {
            const auto top = Picture(64, 32, 2);
            Check(std::equal(top.begin(), top.end(), png), "the PNG holds the frame with its top row first");
            stbi_image_free(png);
        }
    }
    // A recording where nothing moved says so and leaves no empty folder
    {
        MjRecorder recorder;
        std::string error;
        Check(recorder.Start(dir / "still", MjRecorder::Format::PngFrames, error), "a still recording starts");
        recorder.Stop();
        MjRecorder::Result result;
        Check(WaitForResult(recorder, result) && !result.ok && result.error.find("did not move") != std::string::npos,
              "no frame: the result says the simulation did not move");
        Check(!std::filesystem::exists(dir / "still"), "and its empty folder is gone");
    }
    // A screenshot reads back the right way up
    {
        std::string error;
        Check(MjRecorder::SavePng(dir / "shot.png", RendererFrame(40, 20, 1), 40, 20, error), "screenshot: " + error);
        int x = 0, y = 0, n = 0;
        unsigned char* png = stbi_load((dir / "shot.png").string().c_str(), &x, &y, &n, 3);
        const auto top = Picture(40, 20, 1);
        Check(png && x == 40 && y == 20 && std::equal(top.begin(), top.end(), png), "the screenshot's pixels");
        if (png) stbi_image_free(png);
        Check(!MjRecorder::SavePng(dir / "none.png", {}, 40, 20, error) && !error.empty(), "no frame yet: refused");
    }
}

// Settings in memory, as a host without a settings store keeps them
class SettingsContext final : public PluginContext {
public:
    const std::string& GetPluginId() const override { return id_; }
    const std::filesystem::path& GetPluginDir() const override { return dir_; }
    AssistantContextSnapshot GetAssistantContextSnapshot() const override { return {}; }
    void LogInfo(const std::string&) override {}
    void LogWarn(const std::string&) override {}
    void LogError(const std::string&) override {}
    void LogDebug(const std::string&) override {}
    bool RegisterNodeProvider(INodeProvider*) override { return false; }
    bool RegisterPanelProvider(IPanelProvider*) override { return false; }
    bool RegisterDataProvider(IDataProvider*) override { return false; }
    bool RegisterTrainingHook(ITrainingHook*) override { return false; }
    bool RegisterAnalyticsProvider(IAnalyticsProvider*) override { return false; }
    PluginUi* GetUi() override { return nullptr; }
    bool ShowPanel(const std::string&) override { return false; }
    void RequestFullFrameRate() override {}
    std::filesystem::path GetProjectDir() const override { return {}; }
    std::string GetSetting(const std::string& key, const std::string& fallback) const override {
        const auto it = values.find(key);
        return it == values.end() ? fallback : it->second;
    }
    void SetSetting(const std::string& key, const std::string& value) override { values[key] = value; }
    IProgramService* GetPrograms() override { return nullptr; }
    std::map<std::string, std::string> values;

private:
    std::string id_ = "test";
    std::filesystem::path dir_;
};

void CheckSettings() {
    SettingsContext ctx;
    const ViewportDefaults fresh = LoadViewportDefaults(ctx);
    Check(fresh.playback_camera == PlaybackCamera::ModelTrack && fresh.live_numbers &&
              fresh.record_format == MjRecorder::Format::Gif && !fresh.record_until_stop && fresh.scene == SceneOptions{},
          "nothing saved: the track camera, live numbers on, GIF until the episode ends, MuJoCo's scene");

    ViewportDefaults d;
    d.playback_camera = PlaybackCamera::FollowRoot;
    d.live_numbers = false;
    d.record_format = MjRecorder::Format::PngFrames;
    d.record_until_stop = true;
    d.scene.contact_forces = true;
    d.scene.shadows = false;
    d.scene.endless_floor = false;
    d.scene.frames = mjFRAME_BODY;
    d.scene.labels = mjLABEL_JOINT;
    d.scene.geom_groups[3] = true;
    d.scene.site_groups[0] = false;
    SaveViewportDefaults(ctx, d);
    const ViewportDefaults back = LoadViewportDefaults(ctx);
    Check(back.playback_camera == PlaybackCamera::FollowRoot && !back.live_numbers &&
              back.record_format == MjRecorder::Format::PngFrames && back.record_until_stop,
          "the saved choices read back");
    Check(back.scene == d.scene, "the saved scene options read back");

    Check(DecodeScene("not json") == SceneOptions{} && DecodeScene("") == SceneOptions{},
          "broken text gives MuJoCo's scene");
    SceneOptions odd = DecodeScene(R"({"frames": 99, "labels": -1, "geom_groups": "1x", "sky": "yes"})");
    Check(odd == SceneOptions{}, "values out of range or of the wrong kind keep their defaults");
    Check(PlaybackCameraFromKey("follow") == PlaybackCamera::FollowRoot &&
              PlaybackCameraFromKey("free") == PlaybackCamera::Free &&
              PlaybackCameraFromKey("anything") == PlaybackCamera::ModelTrack,
          "camera keys read back, unknown ones give the track camera");
}

// The Stress panel's grounds: seeded, scaled by difficulty, along the run
void CheckGrounds() {
    double spacing = 0.0;
    Check(GroundHeights(MjGround{}, spacing).empty() && GroundBoxes(MjGround{}).empty(), "Flat adds nothing");

    const MjGround rough{MjGroundKind::Rough, 0.5, 3};
    const std::vector<double> bumps = GroundHeights(rough, spacing);
    Check(spacing == 0.4 && bumps.size() == static_cast<size_t>(kGroundLength / 0.4) + 1, "Rough: a bump every 0.4 m");
    const double top = *std::max_element(bumps.begin(), bumps.end());
    Check(bumps.front() == 0.0 && top <= 0.02 + 0.13 * 0.5 + 1e-12 && top > 0.04, "Rough 0.5: bumps up to 8.5 cm");
    double again_spacing = 0.0;
    Check(GroundHeights(rough, again_spacing) == bumps, "the same seed gives the same ground");
    Check(GroundHeights(MjGround{MjGroundKind::Rough, 0.5, 4}, again_spacing) != bumps, "another seed another");
    const std::vector<double> gentle = GroundHeights(MjGround{MjGroundKind::Rough, 0.0, 3}, again_spacing);
    Check(*std::max_element(gentle.begin(), gentle.end()) <= 0.02 + 1e-12, "difficulty 0: bumps up to 2 cm");

    const std::vector<double> hills = GroundHeights(MjGround{MjGroundKind::Slopes, 1.0, 3}, spacing);
    double steepest = 0.0;
    for (size_t i = 1; i < hills.size(); ++i) steepest = std::max(steepest, std::abs(hills[i] - hills[i - 1]) / spacing);
    Check(spacing == 0.1 && *std::min_element(hills.begin(), hills.end()) >= 0.0 &&
              steepest <= std::tan(0.35) + 1e-9 && steepest > std::tan(0.35) * 0.9,
          "Slopes 1.0: hills at up to 0.35 rad, never below the floor");

    const MjGround steps{MjGroundKind::Steps, 1.0, 5};
    const std::vector<MjGroundBox> stairs = GroundBoxes(steps);
    bool whole_steps = !stairs.empty();
    for (const auto& box : stairs) {
        const double level = box.height / 0.15;
        whole_steps = whole_steps && std::abs(level - std::round(level)) < 1e-9 && level >= 1.0 && box.x1 > box.x0 &&
                      box.x1 <= kGroundLength;
    }
    Check(whole_steps, "Steps 1.0: boxes of whole 15 cm steps, inside the ground");

    const std::vector<MjGroundBox> blocks = GroundBoxes(MjGround{MjGroundKind::Obstacles, 0.0, 5});
    bool apart = blocks.size() > 30;
    for (size_t i = 0; i < blocks.size(); ++i) {
        apart = apart && blocks[i].height <= 0.05 + 1e-12 && blocks[i].height >= 0.025 - 1e-12;
        if (i) apart = apart && blocks[i].x0 - blocks[i - 1].x1 >= 2.0;
    }
    Check(apart, "Obstacles 0.0: blocks up to 5 cm, at least 2 m apart");
}

// Which object slot a throw takes
void CheckObjectSlots() {
    MjScene scene;
    const MjThrownObject ball{MjShape::Ball, {0.2, 0.0, 0.0}, 2.0};
    const MjThrownObject box{MjShape::Box, {0.3, 0.3, 0.3}, 5.0};
    Check(PickObjectSlot(scene, ball, -1) == 0 && scene.objects.size() == 1, "the first throw makes slot 0");
    Check(PickObjectSlot(scene, ball, 0) == 1 && scene.objects.size() == 2,
          "the same ball again while the first may still be out: a second slot");
    Check(PickObjectSlot(scene, ball, 1) == 0 && scene.objects.size() == 2, "then the two balls take turns");
    Check(PickObjectSlot(scene, box, 0) == 2 && PickObjectSlot(scene, box, 2) == 3 && scene.objects.size() == 4,
          "a box takes new slots");
    for (int i = 4; i < kMaxThrownObjects; ++i)
        PickObjectSlot(scene, MjThrownObject{MjShape::Cylinder, {0.1 * i, 0.1, 0.0}, 1.0}, i - 1);
    Check(scene.objects.size() == static_cast<size_t>(kMaxThrownObjects), "up to eight slots");
    const MjThrownObject heavy{MjShape::Ball, {0.4, 0.0, 0.0}, 9.0};
    const int replaced = PickObjectSlot(scene, heavy, kMaxThrownObjects - 1);
    Check(replaced == 0 && scene.objects.size() == static_cast<size_t>(kMaxThrownObjects) && scene.objects[0] == heavy,
          "with eight out, a new object replaces the slot after the last one thrown");
    Check((MjThrownObject{MjShape::Ball, {0.2, 0.5, 0.9}, 2.0}) == ball, "sizes a ball does not use do not count");
    Check((MjThrownObject{MjShape::Capsule, {0.5, 0.1, 0.0}, 1.0}) != (MjThrownObject{MjShape::Cylinder, {0.5, 0.1, 0.0}, 1.0}),
          "the shape counts");
    const std::array<double, 3> left = Direction(90.0, 0.0), above = Direction(0.0, 90.0);
    Check(std::abs(left[1] - 1.0) < 1e-12 && std::abs(left[0]) < 1e-12 && std::abs(above[2] - 1.0) < 1e-12,
          "around 90 is +y (left of the run), up 90 is straight above");
}

// What the Stress panel says happened
void CheckStressLog() {
    MjStressLog log;
    log.Add(1.0, 1, "Kick 1.5 m/s back");
    log.Observe(2.0, 1, false, false);
    Check(log.Events().front().outcome == MjStressLog::Outcome::Watching, "watched for 3 s");
    log.Observe(4.1, 1, false, false);
    Check(log.Events().front().outcome == MjStressLog::Outcome::StayedUp &&
              MjStressLog::OutcomeText(log.Events().front()) == "stayed up",
          "upright 3 s later: stayed up");

    log.Add(5.0, 1, "Ball 0.20 m, 2.0 kg at 6.0 m/s from ahead");
    log.Observe(5.5, 1, true, false);
    Check(log.Events().front().outcome == MjStressLog::Outcome::Flipped &&
              MjStressLog::OutcomeText(log.Events().front()) == "flipped over at 5.50 s",
          "upside down: flipped over, with the time");

    log.Add(6.0, 1, "Kick 3.0 m/s up");
    log.Observe(6.4, 1, false, false);
    log.Observe(0.0, 2, false, true);
    Check(log.Events().front().outcome == MjStressLog::Outcome::Fell &&
              MjStressLog::OutcomeText(log.Events().front()) == "fell at 6.40 s, episode ended",
          "the episode ended by the task: fell, at the episode's last time");

    log.Add(1.0, 2, "Kick 1.5 m/s forward");
    log.Observe(1.2, 2, false, false);
    log.Observe(0.0, 3, false, false);
    Check(log.Events().front().outcome == MjStressLog::Outcome::StayedUp, "cut at the step limit: stayed up");

    log.Add(0.5, 3, "Kick 1.5 m/s back");
    log.EndEpisodeByUser();
    Check(log.Events().front().outcome == MjStressLog::Outcome::NewEpisode, "the user started a new episode");
    log.Note(0.6, 3, "Rough 0.40, seed 7: from the next episode");
    log.Observe(9.0, 3, false, false);
    Check(log.Events().front().outcome == MjStressLog::Outcome::Note &&
              MjStressLog::OutcomeText(log.Events().front()).empty(),
          "a note has nothing to watch");
    for (int i = 0; i < 80; ++i) log.Add(1.0, 4, "Kick");
    Check(log.Events().size() == MjStressLog::kKept, "the log keeps the last 50");
    log.Clear();
    Check(log.Events().empty(), "Clear empties it");

    MjThrow above;
    above.up = 90.0;
    above.speed = 4.0;
    MjThrow angled;
    angled.around = 40.0;
    angled.up = 25.0;
    Check(DescribeKick({0.0, 0.0, 1.5}, 0.0) == "Kick 1.5 m/s up" &&
              DescribeKick({-1.5, 0.0, 0.0}, 0.2) == "Push 1.5 m/s back over 0.20 s" &&
              DescribeKick({0.0, 2.0, 0.0}, 0.0) == "Kick 2.0 m/s at 90\xC2\xB0, up 0\xC2\xB0" &&
              DescribeThrow(MjThrownObject{MjShape::Box, {0.6, 0.15, 0.1}, 3.0}, angled) ==
                  "Box 0.60\xC3\x97" "0.15\xC3\x97" "0.10 m, 3.0 kg at 6.0 m/s from 40\xC2\xB0, up 25\xC2\xB0" &&
              DescribeThrow(MjThrownObject{MjShape::Ball, {0.3, 0.0, 0.0}, 5.0}, above) ==
                  "Ball 0.30 m, 5.0 kg at 4.0 m/s from above" &&
              DescribeGround(MjGround{MjGroundKind::Steps, 0.25, 9}) == "Steps 0.25, seed 9" &&
              DescribeGround(MjGround{}) == "Flat",
          "the event wording");
}

void CheckStressSettings() {
    SettingsContext ctx;
    const StressOptions fresh = LoadViewportDefaults(ctx).stress;
    Check(fresh == StressOptions{} && !fresh.panel_open && fresh.ground.kind == MjGroundKind::Rough,
          "nothing saved: the panel closed, a 1.5 m/s kick, a 0.2 m 2 kg ball, Rough 0.40 offered");
    ViewportDefaults d;
    d.stress.panel_open = true;
    d.stress.kick_speed = 3.0;
    d.stress.kick_seconds = 0.2;
    d.stress.object = MjThrownObject{MjShape::Capsule, {0.5, 0.1, 0.3}, 8.0};
    d.stress.any_shape = true;
    d.stress.how.speed = 9.0;
    d.stress.how.around = 135.0;
    d.stress.how.up = 30.0;
    d.stress.how.distance = 4.5;
    d.stress.tumble = true;
    d.stress.auto_throw = true;
    d.stress.auto_throw_seconds = 2.0;
    d.stress.size_low = 0.8;
    d.stress.size_high = 1.5;
    d.stress.mass_low = 0.25;
    d.stress.mass_high = 4.0;
    d.stress.auto_disturb = true;
    d.stress.auto_seconds = 2.5;
    d.stress.ground = MjGround{MjGroundKind::Obstacles, 0.75, 1234};
    SaveViewportDefaults(ctx, d);
    Check(LoadViewportDefaults(ctx).stress == d.stress, "the Stress panel's choices read back");
    const StressOptions odd =
        DecodeStress(R"({"kick_speed": 99, "size": [0, 1, 1], "shape": "Torus", "up": 120, "ground": "Lava",
                         "difficulty": 2, "size_range": [2, 1]})");
    Check(odd == StressOptions{}, "values out of range or unknown keep their defaults");
    Check(DecodeStress("not json") == StressOptions{}, "broken text gives the defaults");
}

// Inspect (P2): the selected body, a joint set within its range, the
// actuators, keyframes and the panel's saved choices, on HalfCheetah
void CheckInspect(const std::filesystem::path& dir) {
    const std::string path = std::string(CYXWIZ_MUJOCO_ASSETS_DIR) + "/half_cheetah.xml";
    MjSceneBuilder builder;
    std::string error;
    Check(builder.Load(path, error) && builder.Path() == path, "the builder reads HalfCheetah and keeps its path: " + error);
    mjModel* m = builder.Build(MjScene{}, error);
    Check(m != nullptr, "HalfCheetah builds: " + error);
    if (!m) return;
    mjData* d = mj_makeData(m);
    mj_forward(m, d);
    const int bthigh = mj_name2id(m, mjOBJ_BODY, "bthigh");
    const MjBodyInfo info = InspectBody(m, d, bthigh, builder.Robot());
    double robot_mass = 0.0;
    for (int b = 1; b < m->nbody; ++b) robot_mass += m->body_mass[b];
    Check(info.name == "bthigh" && info.parent_name == "torso" && info.mass > 0.0 &&
              std::abs(info.robot_mass - robot_mass) < 1e-9,
          "bthigh: its parent, its mass and the robot's");
    Check(info.joints.size() == 1 && info.joints[0].name == "bthigh" && info.joints[0].scalar &&
              info.joints[0].limited && std::abs(info.joints[0].low + 0.52) < 1e-9 &&
              std::abs(info.joints[0].high - 1.05) < 1e-9 && info.joints[0].stiffness == 240.0,
          "its hinge: range -0.52..1.05, stiffness 240");
    const MjBodyInfo torso = InspectBody(m, d, mj_name2id(m, mjOBJ_BODY, "torso"), builder.Robot());
    Check(torso.joints.size() == 3 && torso.joints[0].type == mjJNT_SLIDE && !torso.joints[0].limited &&
              torso.parent_name == "the world",
          "the torso: rootx, rootz, rooty, unlimited, on the world");
    Check(InspectBody(m, d, 0, builder.Robot()).id == -1 && InspectBody(m, d, static_cast<int>(m->nbody), builder.Robot()).id == -1,
          "the world body or none: nothing to inspect");

    const int bshin = mj_name2id(m, mjOBJ_BODY, "bshin");
    const double before = d->xipos[3 * bshin + 2];
    Check(SetJointValue(m, d, info.joints[0].id, 5.0) && d->qpos[m->jnt_qposadr[info.joints[0].id]] == 1.05,
          "a joint set past its range stops at the range");
    Check(d->xipos[3 * bshin + 2] != before, "the state is computed again: the shin below it moved");
    Check(!SetJointValue(m, d, -1, 0.0), "no joint: nothing set");

    const auto actuators = InspectActuators(m, d);
    Check(actuators.size() == 6 && actuators[0].name == "bthigh" && actuators[0].limited && actuators[0].low == -1.0,
          "six actuators, controls -1..1");
    d->ctrl[0] = 0.4;
    mj_forward(m, d);
    Check(std::abs(InspectActuators(m, d)[0].force - 48.0) < 1e-9, "bthigh at 0.4: 48 N m at the joint (gear 120)");

    // Keyframes
    const MjKeyframe crouch = CaptureKeyframe(m, d, "crouch", "12:04");
    Check(crouch.state.size() == static_cast<size_t>(mj_stateSize(m, kKeyframeState)), "a keyframe holds the state");
    mj_resetData(m, d);
    mj_forward(m, d);
    Check(ApplyKeyframe(m, d, crouch, error) && d->qpos[m->jnt_qposadr[info.joints[0].id]] == 1.05 &&
              d->ctrl[0] == 0.4,
          "loading it puts the joint and the controls back: " + error);
    MjKeyframe other = crouch;
    other.state.pop_back();
    Check(!ApplyKeyframe(m, d, other, error) && error.find("another version") != std::string::npos,
          "a keyframe of another version of the model is refused: " + error);
    const auto file = KeyframesFile(dir, *ParseModelRef("builtin:half_cheetah.xml"));
    Check(file.parent_path() == dir / "mujoco" / "keyframes" && file.stem().string().rfind("half_cheetah-", 0) == 0 &&
              file.extension() == ".json",
          "saved in the project, named after the model file: " + file.filename().string());
    Check(KeyframesFile(dir, *ParseModelRef("builtin:half_cheetah.xml")) == file, "the same model, the same keyframes");
    Check(KeyframesFile(dir, *ParseModelRef("menagerie:a/scene.xml@1")) !=
              KeyframesFile(dir, *ParseModelRef("menagerie:b/scene.xml@1")),
          "two models with one file name keep their own keyframes (Menagerie's scene.xml)");
    Check(KeyframesFile(dir, *ParseModelRef("menagerie:a/scene.xml@1")) !=
              KeyframesFile(dir, *ParseModelRef("menagerie:a/scene.xml@2")),
          "another version of a robot keeps its own keyframes");
    Check(SaveKeyframes(file, {crouch}, path, error), "saved: " + error);
    const auto loaded = LoadKeyframes(file);
    Check(loaded.size() == 1 && loaded[0].name == "crouch" && loaded[0].saved == "12:04" && loaded[0].state == crouch.state,
          "and read back");
    Check(DecodeKeyframes("not json").empty() && LoadKeyframes(dir / "none.json").empty(), "broken or missing: none");
    Check(ModelKeyframes(m).empty(), "HalfCheetah's file has no keyframes of its own");

    // The panel's saved choices
    SettingsContext ctx;
    Check(LoadViewportDefaults(ctx).inspect == InspectOptions{}, "nothing saved: Inspect closed, controls not held");
    ViewportDefaults saved;
    saved.inspect = InspectOptions{true, true};
    SaveViewportDefaults(ctx, saved);
    Check(LoadViewportDefaults(ctx).inspect == saved.inspect, "Inspect's choices read back");
    Check(DecodeInspect("[1]") == InspectOptions{}, "broken text gives the defaults");
    mj_deleteData(d);
    mj_deleteModel(m);
}

// Physics (P3a): switches, what differs from the file, and the options kept
// across a scene change and a reload, cleared by another file
void CheckPhysics() {
    const std::string path = std::string(CYXWIZ_MUJOCO_ASSETS_DIR) + "/half_cheetah.xml";
    MjEnvManager env;
    Check(env.LoadModel(path), "HalfCheetah loads");
    if (!env.IsLoaded()) return;
    const mjOption file = *env.FileOption();
    Check(PhysicsChanges(*env.Option(), file).empty(), "a fresh model has the file's physics");
    mjOption option = file;
    option.integrator = mjINT_IMPLICITFAST;
    option.gravity[2] = -3.7;
    const auto& contacts = PhysicsSwitches()[0];
    Check(SwitchOn(option, contacts), "contacts are on in the file");
    SetSwitch(option, contacts, false);
    Check(!SwitchOn(option, contacts) && (option.disableflags & mjDSBL_CONTACT), "off sets the disable bit");
    const auto& energy = PhysicsSwitches().back();
    SetSwitch(option, energy, true);
    Check(SwitchOn(option, energy) && (option.enableflags & mjENBL_ENERGY), "energy is an enable bit");
    Check(PhysicsChanges(option, file) == "integrator, gravity, contacts, energy",
          "the differences in words: " + PhysicsChanges(option, file));
    env.SetOption(option);
    std::string error;
    MjScene rough;
    rough.ground = MjGround{MjGroundKind::Rough, 0.4, 7};
    Check(env.ChangeScene(rough, error) && env.Option()->integrator == mjINT_IMPLICITFAST &&
              env.Option()->gravity[2] == -3.7,
          "a scene change keeps the options: " + error);
    Check(env.Reload(error) && env.Option()->integrator == mjINT_IMPLICITFAST, "Reload keeps them: " + error);
    env.ClearOption();
    Check(PhysicsChanges(*env.Option(), file).empty(), "Back to the file's values");
    env.SetOption(option);
    Check(env.LoadModel(path) && PhysicsChanges(*env.Option(), *env.FileOption()).empty(),
          "opening a model file starts with its own physics");
}

// The timeline's history (P3b, P3c): its length in simulated time across
// episodes, the plots' window, going on from a step back, a state put back,
// and the plots' saved choices
void CheckHistory() {
    MjHistory history;
    history.SetLimit(1.0, 1000);
    auto entry = [](int episode, int step, double time) {
        MjHistoryEntry e;
        e.episode = episode;
        e.step = step;
        e.time = time;
        return e;
    };
    for (int i = 0; i <= 30; ++i) history.Add(entry(1, i, 0.1 * i));
    Check(history.Size() == 11 && history.At(0).step == 20 && history.Newest().step == 30,
          "1 s kept at 0.1 s a step: the last 11 steps");
    history.Add(entry(2, 0, 0.0));  // a new episode starts its clock again: no time between them
    history.Add(entry(2, 1, 0.1));
    Check(history.Size() == 12 && history.At(0).step == 21, "the time counts over episodes");
    Check(history.CountWithin(0.5) == 2, "the plots' window stays in the newest episode");
    history.TruncateAfter(3);
    Check(history.Size() == 4 && history.Newest().step == 24, "going on from a step back drops what followed");
    history.Add(entry(1, 25, 2.5));
    Check(history.Newest().step == 25, "and it grows again from there");
    MjHistory capped;
    capped.SetLimit(0.0, 5);
    for (int i = 0; i < 9; ++i) capped.Add(entry(1, i, 0.1 * i));
    Check(capped.Size() == 5 && capped.At(0).step == 4, "no time limit: the count caps it (a played episode)");

    const std::string path = std::string(CYXWIZ_MUJOCO_ASSETS_DIR) + "/half_cheetah.xml";
    mjModel* m = mj_loadXML(path.c_str(), nullptr, nullptr, 0);
    if (!m) return;
    mjData* d = mj_makeData(m);
    d->qpos[3] = 0.4;
    d->ctrl[0] = 0.6;
    mj_forward(m, d);
    const MjHistoryEntry kept = MjHistory::Capture(m, d, 3, 17, 1.25, 1);
    Check(kept.episode == 3 && kept.step == 17 && kept.reward == 1.25 && kept.controls.size() == 6 &&
              kept.sensors.empty(),
          "a step keeps its episode, step, reward and controls (HalfCheetah has no sensors)");
    mj_resetData(m, d);
    Check(MjHistory::Apply(m, d, kept) && d->qpos[3] == 0.4 && d->ctrl[0] == 0.6, "a step back puts them back");
    MjHistoryEntry wrong = kept;
    wrong.state.pop_back();
    Check(!MjHistory::Apply(m, d, wrong), "a state of another model is not put back");
    mj_deleteData(d);
    mj_deleteModel(m);

    SettingsContext ctx;
    Check(LoadViewportDefaults(ctx).timeline == TimelineOptions{}, "nothing saved: plots hidden, reward and joint");
    ViewportDefaults saved;
    saved.timeline = TimelineOptions{true, kPlotSpeed | kPlotControls};
    SaveViewportDefaults(ctx, saved);
    Check(LoadViewportDefaults(ctx).timeline == saved.timeline, "the plots' choices read back");
    Check(DecodeTimeline(R"({"signals": 4096})") == TimelineOptions{}, "unknown signals keep the defaults");
}

// The ghost (TOFIX212 P3d): a second state put on the shown model, its bodies
// where the source's are; a state of another model is refused; Clear and
// another model leave nothing to draw
void CheckGhost() {
    const std::string path = std::string(CYXWIZ_MUJOCO_ASSETS_DIR) + "/half_cheetah.xml";
    mjModel* m = mj_loadXML(path.c_str(), nullptr, nullptr, 0);
    if (!m) return;
    mjData* d = mj_makeData(m);
    d->qpos[0] = 1.5;  // ahead of the start
    d->qpos[3] = -0.3;
    for (int i = 0; i < 20; ++i) mj_step(m, d);
    mj_forward(m, d);  // the bodies where the stepped state puts them (mj_step leaves the last ones)
    std::vector<mjtNum> state(static_cast<size_t>(mj_stateSize(m, mjSTATE_FULLPHYSICS)));
    mj_getState(m, d, state.data(), mjSTATE_FULLPHYSICS);
    MjGhost ghost;
    Check(ghost.Data(m) == nullptr, "nothing applied: nothing to draw");
    Check(ghost.Apply(m, state) && ghost.Data(m) != nullptr && ghost.State() == state, "a state is put on the model");
    bool same = ghost.Data(m) != nullptr;
    for (int i = 0; same && i < 3 * m->nbody; ++i) same = ghost.Data(m)->xpos[i] == d->xpos[i];
    Check(same, "its bodies are where the source's are");
    std::vector<mjtNum> wrong = state;
    wrong.pop_back();
    Check(!ghost.Apply(m, wrong) && ghost.State() == state, "a state of another model is refused, the last stays");
    mjModel* other = mj_loadXML((std::string(CYXWIZ_MUJOCO_ASSETS_DIR) + "/hopper.xml").c_str(), nullptr, nullptr, 0);
    if (other) {
        Check(ghost.Data(other) == nullptr, "on another model there is nothing to draw");
        mj_deleteModel(other);
    }
    ghost.Clear();
    Check(ghost.Data(m) == nullptr && ghost.State().empty(), "Clear leaves nothing to draw");
    Check(ghost.Apply(m, state) && ghost.Data(m) != nullptr, "and a state is put on the model again after it");
    mj_deleteData(d);
    mj_deleteModel(m);
}

// Model references (TOFIX219): the same name on every machine, found in the
// project's copy first, then the shared download of that commit
void CheckModelRef(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    const auto touch = [](const fs::path& p) {
        fs::create_directories(p.parent_path());
        std::ofstream(p) << "<mujoco/>";
    };
    const std::string sha = "2f1a9c3b7d40e1f2a3b4c5d6e7f8091a2b3c4d5e";
    MjModelRoots roots;
    roots.builtin = CYXWIZ_MUJOCO_ASSETS_DIR;
    roots.menagerie = dir / "home" / "menagerie";
    roots.project = dir / "proj";

    // Text: each kind reads back as written
    for (const std::string& text : std::vector<std::string>{"builtin:half_cheetah.xml", "menagerie:franka_emika_panda/scene.xml@" + sha,
                                   "menagerie:google_robot/scene.xml", "project:mujoco/models/arm/arm.xml",
                                   "D:/robots/arm.xml"}) {
        const auto ref = ParseModelRef(text);
        Check(ref && FormatModelRef(*ref) == text, "a reference reads back as written: " + text);
    }
    const auto franka = ParseModelRef("menagerie:franka_emika_panda/scene.xml@" + sha);
    Check(franka && franka->kind == MjRefKind::Menagerie && franka->robot == "franka_emika_panda" &&
              franka->file == "scene.xml" && franka->commit == sha,
          "a Menagerie reference names the robot, its file and the commit");
    Check(!ParseModelRef(""), "no text: no reference");
    Check(ParseModelRef("C:/models/a.xml")->kind == MjRefKind::Path, "a plain path is a Path reference");

    // Built in
    auto r = ResolveModelRef(*ParseModelRef("builtin:half_cheetah.xml"), roots);
    Check(r.where == MjModelWhere::Builtin && r.portable && fs::exists(r.file), "a built-in model is found");
    r = ResolveModelRef(*ParseModelRef("builtin:no_such.xml"), roots);
    Check(r.where == MjModelWhere::Missing && !r.why.empty(), "a built-in model the plugin lacks is missing");

    // Menagerie: missing, then the shared download of that commit, then the project's copy first
    r = ResolveModelRef(*franka, roots);
    Check(r.where == MjModelWhere::Missing &&
              r.why == "Not on this PC: MuJoCo Menagerie franka_emika_panda, version 2f1a9c3.",
          "a robot not downloaded says which version is missing: " + r.why);
    const fs::path shared = MenagerieFolder(roots.menagerie, "franka_emika_panda", sha);
    Check(shared.filename() == "franka_emika_panda@2f1a9c3b7d40", "a download's folder names its commit");
    touch(shared / "scene.xml");
    Check(ResolveModelRef(*franka, roots).where == MjModelWhere::Missing,
          "a pinned folder without its manifest (a download that stopped) is not found");
    MjModelManifest m;
    m.robot = "franka_emika_panda";
    m.commit = sha;
    m.date = "2026-11-13 15:40";
    m.bytes = 38200000;
    m.files = 49;
    std::string error;
    Check(WriteModelManifest(shared, m, error) && ReadModelManifest(shared) == m, "a manifest reads back: " + error);
    r = ResolveModelRef(*franka, roots);
    Check(r.where == MjModelWhere::SharedDownload && r.portable && r.file == shared / "scene.xml",
          "a pinned shared download is found and portable");
    const auto other_commit = ParseModelRef("menagerie:franka_emika_panda/scene.xml@a7c22e1aaaaaaaaaaaaa");
    Check(ResolveModelRef(*other_commit, roots).where == MjModelWhere::Missing,
          "another commit of the robot is another download");
    const fs::path copy = ProjectModelsFolder(roots.project) / "franka_emika_panda";
    touch(copy / "scene.xml");
    WriteModelManifest(copy, m, error);
    r = ResolveModelRef(*franka, roots);
    Check(r.where == MjModelWhere::ProjectCopy && r.portable && r.file == copy / "scene.xml",
          "the project's copy of the robot comes first");
    Check(ResolveModelRef(*other_commit, roots).where == MjModelWhere::Missing,
          "the project's copy of another version does not stand in for the version named");
    // A robot downloaded before versions were kept
    touch(roots.menagerie / "google_robot" / "scene.xml");
    r = ResolveModelRef(*ParseModelRef("menagerie:google_robot/scene.xml"), roots);
    Check(r.where == MjModelWhere::SharedDownload && !r.portable &&
              DescribeWhere(r).find("version unknown") != std::string::npos,
          "an unpinned download is found, not portable");

    // The project's own file, and a file elsewhere
    touch(roots.project / "mujoco" / "models" / "arm" / "arm.xml");
    r = ResolveModelRef(*ParseModelRef("project:mujoco/models/arm/arm.xml"), roots);
    Check(r.where == MjModelWhere::InProject && r.portable, "a model in the project is found");
    touch(dir / "elsewhere" / "arm.xml");
    r = ResolveModelRef(*ParseModelRef((dir / "elsewhere" / "arm.xml").string()), roots);
    Check(r.where == MjModelWhere::Elsewhere && !r.portable, "a file elsewhere is found, not portable");
    Check(ResolveModelRef(*ParseModelRef("menagerie:../../x/scene.xml@1"), roots).where == MjModelWhere::Missing,
          "a reference that climbs out of its folder is refused");
    r = ResolveModelRef(*ParseModelRef("menagerie:franka_emika_panda/scene.xml@/../../../x"), roots);
    Check(r.where == MjModelWhere::Missing && r.why.find("not a Menagerie version") != std::string::npos,
          "a version that is not a commit id is refused: " + r.why);
    Check(ResolveModelRef(*ParseModelRef("menagerie:franka_emika_panda/scene.xml@main"), roots).where ==
              MjModelWhere::Missing,
          "a branch name is not a version");
    Check(ValidCommit(sha) && ValidCommit("2f1a9c3") && !ValidCommit("main") && !ValidCommit("2F1A9C3"),
          "commit ids: 7 to 40 lowercase hex");
    Check(SafeFolderName("..\\evil/arm.xml") == "_evil_arm.xml" && SafeFolderName("..") == "model",
          "a folder name from a URL keeps no separators or leading dots: " + SafeFolderName("..\\evil/arm.xml"));

    // Copying a model's folder: never the drive, never over a folder, finished only with its manifest
    uint64_t bytes = 0;
    Check(!CopyModelFolder(fs::path(dir).root_path(), dir / "x", {}, 1000000, bytes, error),
          "a drive's root is never copied: " + error);
    const fs::path dest = dir / "proj2" / "mujoco" / "models" / "franka_emika_panda";
    Check(CopyModelFolder(shared, dest, m, 1000000, bytes, error) && ReadModelManifest(dest) && fs::exists(dest / "scene.xml") &&
              !fs::exists(dest.parent_path() / "franka_emika_panda.copying"),
          "a folder is copied with its manifest written last: " + error);
    Check(!CopyModelFolder(shared, dest, m, 1000000, bytes, error) && error.find("exists already") != std::string::npos,
          "an existing copy is never replaced: " + error);
    Check(!CopyModelFolder(shared, dir / "proj2" / "too_big", m, 2, bytes, error), "a folder over the limit is refused");
    Check(UniqueFolder(dest.parent_path(), "franka_emika_panda").filename() == "franka_emika_panda_2",
          "a folder name in use gets a number");

    // The reference a picked file gets
    Check(RefForFile(shared / "scene.xml", roots) == *franka, "a shared download's file -> its Menagerie reference");
    Check(RefForFile(copy / "scene.xml", roots) == *franka, "the project's copy -> the same Menagerie reference");
    Check(FormatModelRef(RefForFile(roots.menagerie / "google_robot" / "scene.xml", roots)) ==
              "menagerie:google_robot/scene.xml",
          "an unpinned download -> its robot, version unknown");
    Check(FormatModelRef(RefForFile(roots.project / "mujoco" / "models" / "arm" / "arm.xml", roots)) ==
              "project:mujoco/models/arm/arm.xml",
          "another file in the project -> project:");
    Check(FormatModelRef(RefForFile(fs::path(CYXWIZ_MUJOCO_ASSETS_DIR) / "half_cheetah.xml", roots)) ==
              "builtin:half_cheetah.xml",
          "the plugin's asset -> builtin:");
    Check(RefForFile(dir / "elsewhere" / "arm.xml", roots).kind == MjRefKind::Path, "any other file -> its path");
}

// The Library finds each robot where this PC has it: the project's copy, the
// newest pinned shared download, or one downloaded before versions were
// kept; the project's own models; the versions the project needs
void CheckLibraryRescan(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    const auto touch = [](const fs::path& p) {
        fs::create_directories(p.parent_path());
        std::ofstream(p) << "<mujoco/>";
    };
    const fs::path menagerie = dir / "lib" / "menagerie";
    const fs::path project = dir / "lib" / "proj";
    const std::string old_sha = "1111111111111111111111111111111111111111";
    const std::string new_sha = "2f1a9c3b7d40e1f2a3b4c5d6e7f8091a2b3c4d5e";
    std::string error;
    const auto download = [&](const std::string& robot, const std::string& sha, const std::string& date) {
        const fs::path folder = MenagerieFolder(menagerie, robot, sha);
        touch(folder / "scene.xml");
        MjModelManifest m;
        m.robot = robot;
        m.commit = sha;
        m.date = date;
        m.bytes = 1000;
        WriteModelManifest(folder, m, error);
    };
    download("franka_emika_panda", old_sha, "2026-10-01 10:00");
    download("franka_emika_panda", new_sha, "2026-11-13 15:40");
    touch(menagerie / "google_robot" / "scene.xml");  // downloaded before versions were kept

    MjEnvLibrary library;
    library.SetAssetsDir(CYXWIZ_MUJOCO_ASSETS_DIR);
    library.SetMenagerieRoot(menagerie.string());
    library.Rescan();
    const auto find = [&](const std::string& id) -> const EnvInfo* {
        for (const auto& e : library.GetAll())
            if (e.id == id) return &e;
        return nullptr;
    };
    const EnvInfo* franka = find("franka_emika_panda");
    Check(franka && franka->where == MjModelWhere::SharedDownload && franka->commit == new_sha && !franka->requires_download,
          "a robot downloaded twice shows its newest version");
    Check(franka && library.GetAssetPath(*franka) == (MenagerieFolder(menagerie, "franka_emika_panda", new_sha) / "scene.xml").string(),
          "and loads that version");
    Check(franka && FormatModelRef(library.RefFor(*franka)) == "menagerie:franka_emika_panda/scene.xml@" + new_sha,
          "its reference names that version");
    const EnvInfo* google = find("google_robot");
    Check(google && google->where == MjModelWhere::SharedDownload && google->commit.empty(),
          "a robot downloaded before versions were kept is found, version unknown");
    const EnvInfo* g1 = find("unitree_g1");
    Check(g1 && g1->where == MjModelWhere::Missing && g1->requires_download, "a robot not downloaded needs a download");
    const EnvInfo* cheetah = find("half_cheetah");
    Check(cheetah && FormatModelRef(library.RefFor(*cheetah)) == "builtin:half_cheetah.xml", "a built-in model's reference");

    // A project: its copy of Franka comes first; its own model is listed
    const fs::path copy = ProjectModelsFolder(project) / "franka_emika_panda";
    touch(copy / "scene.xml");
    MjModelManifest copied;
    copied.robot = "franka_emika_panda";
    copied.commit = new_sha;
    copied.date = "2026-11-13 16:00";
    WriteModelManifest(copy, copied, error);
    touch(ProjectModelsFolder(project) / "my_arm" / "arm.xml");
    MjModelManifest url;
    url.source = "url";
    url.url = "https://example.org/arm.xml";
    WriteModelManifest(ProjectModelsFolder(project) / "my_arm", url, error);
    library.SetProjectDir(project.string());
    library.Rescan();
    franka = find("franka_emika_panda");
    Check(franka && franka->where == MjModelWhere::ProjectCopy && library.GetAssetPath(*franka) == (copy / "scene.xml").string(),
          "the project's copy comes first");
    const EnvInfo* arm = find("project_my_arm");
    Check(arm && arm->source == EnvSource::Project && arm->description == "Imported from https://example.org/arm.xml" &&
              FormatModelRef(library.RefFor(*arm)) == "project:mujoco/models/my_arm/arm.xml",
          "the project's own model is listed with a project reference");
    Check(!find("project_franka_emika_panda"), "a Menagerie copy shows on its robot's card, not as its own");

    // The versions the project names
    library.SetNeeded({*ParseModelRef("menagerie:unitree_g1/scene.xml@a7c22e1aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
                       *ParseModelRef("menagerie:franka_emika_panda/scene.xml@" + new_sha)});
    g1 = find("unitree_g1");
    franka = find("franka_emika_panda");
    Check(g1 && g1->needed_commit == "a7c22e1aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "a needed version this PC lacks marks its robot");
    Check(franka && franka->needed_commit.empty(), "a needed version this PC has marks nothing");

    // Another project: the first one's models go
    library.SetProjectDir((dir / "lib" / "other").string());
    library.Rescan();
    Check(!find("project_my_arm") && find("franka_emika_panda")->where == MjModelWhere::SharedDownload,
          "another project: the first one's models and copies are not listed");
}

}  // namespace

int main() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "cyxwiz_test_mujoco_viewport";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir);
    CheckGifWriter(dir);
    CheckGifColours(dir);
    CheckRecorder(dir);
    CheckSettings();
    CheckGrounds();
    CheckObjectSlots();
    CheckStressLog();
    CheckStressSettings();
    CheckInspect(dir);
    CheckPhysics();
    CheckHistory();
    CheckGhost();
    CheckModelRef(dir);
    CheckLibraryRescan(dir);
    std::filesystem::remove_all(dir, ec);
    if (failures == 0) std::printf("test_mujoco_viewport: all checks passed\n");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
