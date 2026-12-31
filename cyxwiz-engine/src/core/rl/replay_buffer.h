#pragma once

// The off-policy learners' replay buffer (SAC, TD3, DQN) on the training
// device (TOFIX216 S3, owner D3): the
// last `capacity` transitions as one ArrayFire table, written as a ring and
// sampled uniformly with replacement, as Stable-Baselines3's ReplayBuffer
// does (handle_timeout_termination: an episode cut by a time limit is not
// done; its next observation is the episode's final one). GUI-free.

#include <cyxwiz/tensor.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz::rl {

class ReplayBuffer {
public:
    // On the current ArrayFire device. Throws std::runtime_error, saying how
    // much it needed, when the device cannot hold it.
    // learner: the node a buffer too big for the device is lowered on ("SAC")
    ReplayBuffer(int64_t capacity, size_t observation_size, size_t action_size, const std::string& learner);
    ~ReplayBuffer();
    ReplayBuffer(const ReplayBuffer&) = delete;
    ReplayBuffer& operator=(const ReplayBuffer&) = delete;

    // `rows` transitions (one per copy), each row-major: observations [rows,
    // obs], actions [rows, act] in [-1, 1], rewards [rows], next observations
    // [rows, obs] and terminated [rows] (1: the episode ended on its own).
    // Past the capacity the oldest rows are overwritten.
    void Add(const float* observations, const float* actions, const float* rewards, const float* next_observations,
             const uint8_t* terminated, size_t rows);

    int64_t Size() const { return size_; }
    int64_t Capacity() const { return capacity_; }
    // Transitions added since the run began. The buffer holds the last Size()
    // of them, transition t in row t % Capacity().
    int64_t Added() const { return added_; }
    // The values of a transition: observation, action, reward, next
    // observation, done (what Read gives and Write takes, a row each)
    size_t Width() const;
    // Transitions [from, from + count), which the buffer still holds, to the host
    std::vector<float> Read(int64_t from, int64_t count) const;
    // A run's transitions back into an empty buffer, in order: `rows` [count x
    // Width()] are the ones from `from` on. The first call sets where the
    // buffer starts; each later one goes on where the last ended.
    void Write(int64_t from, const float* rows, int64_t count);
    uint64_t Bytes() const;  // what the table holds on the device
    // What a buffer of `capacity` transitions holds on the device (0 for
    // none): per transition the observation and the next one, the action,
    // the reward and whether the episode ended, float32 each
    static uint64_t BytesFor(int64_t capacity, size_t observation_size, size_t action_size);

    struct Batch {
        Tensor observations;       // [B, obs]
        Tensor actions;            // [B, act]
        Tensor rewards;            // [B, 1]
        Tensor next_observations;  // [B, obs]
        Tensor dones;              // [B, 1]
    };
    // `batch` rows drawn uniformly with replacement from the stored ones;
    // one seed, one draw on every device. Throws when the buffer is empty.
    Batch Sample(size_t batch, uint64_t seed) const;

private:
    struct Table;
    std::unique_ptr<Table> table_;
    int64_t capacity_ = 0;
    size_t observation_size_ = 0;
    size_t action_size_ = 0;
    int64_t size_ = 0;
    int64_t added_ = 0;  // the next transition goes to row added_ % capacity_
};

}  // namespace cyxwiz::rl
