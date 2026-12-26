#include "audio_player.h"

// The Engine reads and writes sound files with libsndfile: only miniaudio's
// device layer and its resampler are compiled.
#define MA_NO_DECODING
#define MA_NO_ENCODING
#define MA_NO_GENERATION
#define MA_NO_RESOURCE_MANAGER
#define MA_NO_NODE_GRAPH
#define MA_NO_ENGINE
#define MINIAUDIO_IMPLEMENTATION
#include <miniaudio.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

namespace cyxwiz {

namespace {

// The rates the resampler takes to a device's.
constexpr int kMinRate = 1000;
constexpr int kMaxRate = 384000;

struct Sound {
    std::shared_ptr<const std::vector<float>> samples;
    int rate = 0;
    size_t first = 0;     // the sample it starts at
    uint64_t number = 0;  // of the Play that asked for it
};

// What the device's thread reads. It is set before the device starts and freed
// after it is closed, so the callback takes no lock and frees nothing.
struct Feed {
    const float* samples = nullptr;
    size_t count = 0;
    std::atomic<size_t> next{0};
};

void FillOutput(ma_device* device, void* output, const void*, ma_uint32 frames) {
    auto& feed = *static_cast<Feed*>(device->pUserData);
    const size_t next = feed.next.load(std::memory_order_relaxed);
    const size_t take = std::min<size_t>(frames, feed.count - next);
    // miniaudio cleared the output: what is left of it stays silent.
    if (take) std::memcpy(output, feed.samples + next, take * sizeof(float));
    feed.next.store(next + take, std::memory_order_release);
}

std::string OpenError(ma_result result) {
    if (result == MA_NO_DEVICE || result == MA_NO_BACKEND)
        return "No sound device was found. Connect speakers or headphones and play again.";
    return std::string("The sound device did not open (") + ma_result_description(result) +
           "). Check the system's sound settings and play again.";
}

// An open device playing one sound.
class OpenDevice {
public:
    ~OpenDevice() {
        // Stopping first plays what the device still holds of the sound's end.
        if (device_open_) {
            ma_device_stop(&device_);
            ma_device_uninit(&device_);
        }
        if (context_open_) ma_context_uninit(&context_);
    }
    // Empty, or why no sound comes.
    std::string Start(const Sound& sound, AudioPlayer::Output output) {
        const ma_backend silent = ma_backend_null;
        const bool system = output == AudioPlayer::Output::System;
        // The system's backends without the null one: a PC with no sound device
        // must say so, not play to nothing.
        ma_backend backends[MA_BACKEND_COUNT];
        ma_uint32 count = 0;
        for (int b = 0; b < static_cast<int>(ma_backend_null); ++b)
            if (b != static_cast<int>(ma_backend_custom)) backends[count++] = static_cast<ma_backend>(b);
        ma_result result = ma_context_init(system ? backends : &silent, system ? count : 1, nullptr, &context_);
        if (result != MA_SUCCESS) return OpenError(result);
        context_open_ = true;

        sound_ = sound;
        feed_.samples = sound_.samples->data();
        feed_.count = sound_.samples->size();
        feed_.next.store(sound_.first, std::memory_order_relaxed);
        ma_device_config config = ma_device_config_init(ma_device_type_playback);
        config.playback.format = ma_format_f32;
        config.playback.channels = 1;
        config.sampleRate = static_cast<ma_uint32>(sound_.rate);
        config.dataCallback = FillOutput;
        config.pUserData = &feed_;
        // miniaudio resamples to the device's rate, the same on every system,
        // with its steepest filter: speech at 8 kHz has images just above 4 kHz.
        config.wasapi.noAutoConvertSRC = MA_TRUE;
        config.resampling.linear.lpfOrder = MA_MAX_FILTER_ORDER;
        result = ma_device_init(&context_, &config, &device_);
        if (result != MA_SUCCESS) return OpenError(result);
        device_open_ = true;
        result = ma_device_start(&device_);
        return result == MA_SUCCESS ? std::string() : OpenError(result);
    }
    size_t Next() const { return feed_.next.load(std::memory_order_acquire); }
    bool Ended() const { return Next() >= feed_.count; }
    // False: the device went away in the middle of the sound.
    bool Running() const { return ma_device_get_state(&device_) == ma_device_state_started; }

private:
    ma_context context_{};
    ma_device device_{};
    bool context_open_ = false, device_open_ = false;
    Sound sound_;
    Feed feed_;
};

}  // namespace

struct AudioPlayer::Impl {
    explicit Impl(Output chosen) : output(chosen) {}

    const Output output;
    mutable std::mutex mutex;  // held for a few assignments at a time
    std::condition_variable changed;
    std::optional<Sound> asked;  // taken by the thread
    uint64_t number = 0;         // of the last Play or Stop: what is older is over
    bool playing = false;
    bool closing = false;
    std::string id, error;
    double position = 0.0;
    std::thread thread;  // started by the first Play

    void Run();
    // Plays `sound` until its end, a newer Play or Stop, or an error.
    void PlayOne(const Sound& sound);
};

void AudioPlayer::Impl::PlayOne(const Sound& sound) {
    using namespace std::chrono_literals;
    OpenDevice device;  // closed after the lock below is let go
    std::string failed = device.Start(sound, output);
    std::unique_lock lock(mutex);
    const auto over = [&] { return closing || number != sound.number; };
    while (failed.empty() && !over() && !device.Ended()) {
        if (!device.Running()) {
            failed = "The sound device stopped. Check that it is still connected and play again.";
            break;
        }
        position = static_cast<double>(device.Next()) / sound.rate;
        changed.wait_for(lock, 10ms, over);
    }
    if (over()) return;
    playing = false;
    position = 0.0;
    error = std::move(failed);
}

void AudioPlayer::Impl::Run() {
    for (;;) {
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return closing || asked; });
        if (closing) return;
        const Sound sound = std::move(*asked);
        asked.reset();
        lock.unlock();
        PlayOne(sound);
    }
}

AudioPlayer::AudioPlayer(Output output) : impl_(std::make_unique<Impl>(output)) {}

AudioPlayer::~AudioPlayer() {
    {
        std::lock_guard lock(impl_->mutex);
        impl_->closing = true;
    }
    impl_->changed.notify_all();
    if (impl_->thread.joinable()) impl_->thread.join();
}

bool AudioPlayer::Play(std::shared_ptr<const std::vector<float>> samples, int sample_rate, const std::string& id,
                       double from) {
    std::string refused;
    size_t first = 0;
    if (!samples || samples->empty()) {
        refused = "There is no sound to play.";
    } else if (sample_rate < kMinRate || sample_rate > kMaxRate) {
        refused = "A sound at " + std::to_string(sample_rate) + " Hz cannot be played: the rate must be from " +
                  std::to_string(kMinRate) + " to " + std::to_string(kMaxRate) + " Hz.";
    } else if (from > 0.0 && from * sample_rate < static_cast<double>(samples->size())) {
        first = static_cast<size_t>(from * sample_rate);
    }
    {
        std::lock_guard lock(impl_->mutex);
        ++impl_->number;
        impl_->id = id;
        impl_->error = refused;
        impl_->position = refused.empty() ? static_cast<double>(first) / sample_rate : 0.0;
        impl_->playing = refused.empty();
        impl_->asked.reset();
        if (refused.empty()) impl_->asked = Sound{std::move(samples), sample_rate, first, impl_->number};
    }
    impl_->changed.notify_all();
    if (refused.empty() && !impl_->thread.joinable()) impl_->thread = std::thread([this] { impl_->Run(); });
    return refused.empty();
}

void AudioPlayer::Stop() {
    {
        std::lock_guard lock(impl_->mutex);
        if (!impl_->playing) return;
        ++impl_->number;
        impl_->playing = false;
        impl_->position = 0.0;
        impl_->asked.reset();
    }
    impl_->changed.notify_all();
}

bool AudioPlayer::Playing() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->playing;
}

bool AudioPlayer::Playing(const std::string& id) const {
    std::lock_guard lock(impl_->mutex);
    return impl_->playing && impl_->id == id;
}

double AudioPlayer::Position() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->position;
}

std::string AudioPlayer::Error(const std::string& id) const {
    std::lock_guard lock(impl_->mutex);
    return impl_->id == id ? impl_->error : std::string();
}

}  // namespace cyxwiz
