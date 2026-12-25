#include "sound_pieces.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace cyxwiz {

namespace {

// Puts a piece that starts at `first` of `made` after what is there, fading in
// over the samples the two share: the first of them stay as they are, the last
// are the piece's.
void FadeIn(const float* piece, int64_t length, int64_t shared, float* made) {
    const int64_t alone = shared / 4, fade = shared - 2 * alone;
    for (int64_t i = 0; i < fade; ++i) {
        const auto share =
            static_cast<float>(0.5 - 0.5 * std::cos(3.14159265358979323846 * (static_cast<double>(i) + 0.5) /
                                                    static_cast<double>(fade)));
        // As a step from one to the other, so two equal values give that value.
        float& at = made[alone + i];
        at += share * (piece[alone + i] - at);
    }
    std::copy(piece + alone + fade, piece + length, made + alone + fade);
}

}  // namespace

SoundPieces SoundPieces::Of(int64_t piece, int64_t overlap, int64_t hop) {
    SoundPieces pieces;
    pieces.piece = piece;
    pieces.step = hop > 0 ? (piece - overlap) / hop * hop : 0;
    if (piece < 1 || overlap < 0 || pieces.step < 1)
        throw std::invalid_argument("pieces of " + std::to_string(piece) + " samples that share " +
                                    std::to_string(overlap) + " leave no step of " + std::to_string(hop));
    return pieces;
}

size_t SoundPieces::Count(int64_t samples) const {
    if (samples <= piece) return samples > 0 ? 1 : 0;
    // The last piece has more samples than it shares with the one before it.
    return static_cast<size_t>((samples - (piece - step) + step - 1) / step);
}

int64_t SoundPieces::Length(size_t index, int64_t samples) const { return std::min(piece, samples - First(index)); }

bool RunInPieces(const std::vector<float>& sound, const SoundPieces& pieces, size_t at_once, const PieceModel& model,
                 const std::function<bool(size_t done, size_t count)>& go_on, std::vector<float>& made) {
    const auto samples = static_cast<int64_t>(sound.size());
    const size_t count = pieces.Count(samples);
    made.assign(sound.size(), 0.0f);
    for (size_t done = 0; done < count;) {
        if (go_on && !go_on(done, count)) return false;
        const int64_t length = pieces.Length(done, samples);
        size_t batch = 1;
        while (batch < at_once && done + batch < count && pieces.Length(done + batch, samples) == length) ++batch;
        std::vector<float> heard;
        heard.reserve(batch * static_cast<size_t>(length));
        for (size_t i = 0; i < batch; ++i) {
            const auto first = sound.begin() + pieces.First(done + i);
            heard.insert(heard.end(), first, first + length);
        }
        const std::vector<float> given = model(heard, batch, length);
        if (given.size() != heard.size())
            throw std::runtime_error("the model gives " + std::to_string(given.size()) + " samples for " +
                                     std::to_string(heard.size()));
        for (size_t i = 0; i < batch; ++i) {
            const size_t index = done + i;
            FadeIn(given.data() + i * static_cast<size_t>(length), length, index == 0 ? 0 : pieces.piece - pieces.step,
                   made.data() + pieces.First(index));
        }
        done += batch;
    }
    return true;
}

}  // namespace cyxwiz
