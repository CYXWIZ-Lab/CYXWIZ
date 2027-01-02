// job_pipe.h - how the messages of node_job.proto lie on the pipes between the node and the
// program that trains a job (cyxwiz-node-job), and the codes that program ends with.
#pragma once

#include <google/protobuf/message_lite.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace cyxwiz::servernode {

// A graph has at most 16 MB when it comes to the node. The program has little to say.
inline constexpr std::size_t kMostToJob = 64 * 1024 * 1024;
inline constexpr std::size_t kMostFromJob = 64 * 1024;

inline constexpr std::size_t kPipeLengthBytes = 4;

// The message after its length
inline std::string PackedForPipe(const google::protobuf::MessageLite& message) {
    std::string packed(kPipeLengthBytes, '\0');
    message.AppendToString(&packed);
    const auto length = static_cast<std::uint32_t>(packed.size() - kPipeLengthBytes);
    for (std::size_t i = 0; i < kPipeLengthBytes; ++i) packed[i] = static_cast<char>(length >> (8 * i) & 0xFF);
    return packed;
}

inline std::uint32_t PipeLength(const char* four_bytes) {
    std::uint32_t length = 0;
    for (std::size_t i = 0; i < kPipeLengthBytes; ++i) {
        length |= static_cast<std::uint32_t>(static_cast<unsigned char>(four_bytes[i])) << (8 * i);
    }
    return length;
}

// What cyxwiz-node-job ends with when it cannot go on
inline constexpr int kJobExitFault = 70;
inline constexpr int kJobExitNoMemory = 71;

}  // namespace cyxwiz::servernode
