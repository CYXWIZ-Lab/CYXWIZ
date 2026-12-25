#pragma once

// Plays one sound at a time on the system's sound device (miniaudio). No ImGui.
//
// Opening and closing a sound device can take a good part of a second, so a
// thread of the player's own does it: every call here returns at once. The
// device is opened when a sound starts and closed when it ends, so none is
// open while nothing plays and a newly plugged one is used by the next Play.
// Call from one thread (the UI's).

#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

class AudioPlayer {
public:
    enum class Output {
        System,
        Silent,  // plays in real time to no device: tests need no sound card
    };

    explicit AudioPlayer(Output output = Output::System);
    ~AudioPlayer();
    AudioPlayer(const AudioPlayer&) = delete;
    AudioPlayer& operator=(const AudioPlayer&) = delete;

    // Plays one channel of samples (full scale at -1 and 1) in place of what
    // plays now. `id` names the sound for the screens that share the player.
    // `from`: the seconds into it where it starts (0 for one not inside it).
    // False: it cannot be played (Error() says why); what played has stopped.
    bool Play(std::shared_ptr<const std::vector<float>> samples, int sample_rate, const std::string& id,
              double from = 0.0);
    void Stop();

    // From Play until the sound's end, Stop or an error.
    bool Playing() const;
    bool Playing(const std::string& id) const;
    // The seconds of the sound handed to the device; 0 when nothing plays.
    double Position() const;
    // Why the last Play of `id` made no sound or broke off; empty when it did not.
    std::string Error(const std::string& id) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cyxwiz
