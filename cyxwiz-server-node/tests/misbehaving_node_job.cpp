// What a program in the place of cyxwiz-node-job can do wrong; the job's graph names it.
// The tests of the node use it: each of these ends that job, and nothing else.
#include "core/training_failure.h"
#include "job_pipe.h"
#include "node_job.pb.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <unistd.h>
extern char** environ;
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <thread>

namespace {

namespace fs = std::filesystem;
namespace nodejob = cyxwiz::nodejob;
using namespace cyxwiz::servernode;

void Write(const std::string& bytes) {
    std::fwrite(bytes.data(), 1, bytes.size(), stdout);
    std::fflush(stdout);
}

void Say(const nodejob::FromJob& message) { Write(PackedForPipe(message)); }

nodejob::ToJob Hear() {
    nodejob::ToJob message;
    char length[kPipeLengthBytes];
    if (std::fread(length, 1, sizeof(length), stdin) != sizeof(length)) std::_Exit(0);
    std::string packed(PipeLength(length), '\0');
    if (std::fread(packed.data(), 1, packed.size(), stdin) != packed.size()) std::_Exit(0);
    message.ParseFromString(packed);
    return message;
}

void StayForever() {
    while (true) std::this_thread::sleep_for(std::chrono::hours(1));
}

void SayBatch(int epoch, int batch) {
    nodejob::FromJob message;
    message.mutable_batch()->set_epoch(epoch);
    message.mutable_batch()->set_batch(batch);
    message.mutable_batch()->set_batches(10);
    Say(message);
}

void SayEnd(nodejob::Ended::How how, int failure = 0, const std::string& error = {}) {
    nodejob::FromJob message;
    message.mutable_ended()->set_how(how);
    message.mutable_ended()->set_failure(failure);
    message.mutable_ended()->set_error(error);
    Say(message);
}

// Everything this program was given besides its messages
std::string WhatItKnows(int argc, char** argv) {
    std::string known;
    for (int i = 1; i < argc; ++i) known += std::string("argument ") + argv[i] + "\n";
    for (char** entry = environ; *entry; ++entry) {
        const std::string text = *entry;
        known += text.substr(0, text.find('=', 1)) + "\n";
    }
    return known;
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
#endif
    nodejob::FromJob message;
    message.mutable_ready();
    Say(message);
    const auto job = Hear().job();
    const std::string does = job.graph_json();
    if (does == "ends before it has its device") std::_Exit(9);
    if (does == "no memory before it has its device") std::_Exit(kJobExitNoMemory);
    if (does == "says no memory before it has its device") {
        SayEnd(nodejob::Ended::FAILED, static_cast<int>(cyxwiz::TrainingFailureKind::OutOfMemory), "no room");
        StayForever();
    }

    message.mutable_route_active();
    Say(message);
    if (does == "says what it knows") {
        SayEnd(nodejob::Ended::FAILED, 1, WhatItKnows(argc, argv));
        StayForever();
    }
    if (does == "a batch before the start") SayBatch(1, 1);
    if (does == "finished without a start") SayEnd(nodejob::Ended::FINISHED);
    if (does == "much too much memory") {
        message.mutable_memory_needed()->set_bytes_needed(std::numeric_limits<std::uint64_t>::max());
        Say(message);
        const auto answer = Hear().answer();
        SayEnd(nodejob::Ended::FAILED, answer.failure(), answer.go_on() ? "it may" : answer.reason());
    }

    message.mutable_started()->set_epochs(3);
    message.mutable_started()->set_batch_size(8);
    Say(message);
    SayBatch(1, 5);
    if (does == "crash") {
        volatile int* nowhere = nullptr;
        *nowhere = 1;
    }
    if (does == "no memory") std::_Exit(kJobExitNoMemory);
    if (does == "text") Write("epoch 1: loss 0.5\n");
    if (does == "no message") Write(std::string("\x03\0\0\0\xff\xff\xff", 7));
    if (does == "a long message") {
        message.mutable_ended()->set_error(std::string(kMostFromJob + 1, 'x'));
        Say(message);
    }
    if (does == "nothing said") Say(nodejob::FromJob());
    if (does == "a batch again") SayBatch(1, 5);
    if (does == "an epoch too many") SayBatch(4, 1);
    if (does == "no number" || does == "no end") {
        message.mutable_epoch()->set_epoch(1);
        message.mutable_epoch()->set_loss(does == "no end" ? std::numeric_limits<float>::infinity()
                                                           : std::numeric_limits<float>::quiet_NaN());
        Say(message);
    }
    if (does == "a checkpoint without a hash") {
        message.mutable_checkpoint_written()->set_model_sha256("../../elsewhere");
        Say(message);
    }
    if (does == "a model nobody asked for") {
        message.mutable_model_written();
        Say(message);
    }
    if (does == "stopped by nobody") SayEnd(nodejob::Ended::STOPPED);
    if (does == "a reason without a failure") {
        SayEnd(nodejob::Ended::FINISHED, static_cast<int>(cyxwiz::TrainingFailureKind::DeviceError));
    }
    if (does == "more tokens than there are numbers") {
        message.mutable_ended()->set_how(nodejob::Ended::FINISHED);
        message.mutable_ended()->set_samples_trained(std::numeric_limits<std::int64_t>::max() / 2);
        message.mutable_ended()->set_tokens_per_sample(3);
        Say(message);
    }
    if (does == "stops, and breaks off with its model") {
        while (!Hear().orders().stop()) {
        }
        SayEnd(nodejob::Ended::STOPPED);
        while (!Hear().has_save_model()) {
        }
        std::_Exit(9);
    }
    if (does == "an unknown failure") SayEnd(nodejob::Ended::FAILED, 4711);
    if (does == "says no more") std::fclose(stdout);
    if (does.rfind("model", 0) != 0) StayForever();

    SayEnd(nodejob::Ended::FINISHED);
    const fs::path file = std::u8string(reinterpret_cast<const char8_t*>(Hear().save_model().file().c_str()));
    if (does == "model of somebody else") {
        // A second name of a file outside the folder it was given
        const auto outside = fs::path(job.checkpoint_folder()).parent_path() / "not_of_the_job.txt";
        fs::create_directories(outside.parent_path());
        std::ofstream(outside) << "the owner's";
        fs::create_hard_link(outside, file);
    } else if (does == "model that is a folder") {
        fs::create_directories(file);
    } else if (does == "model") {
        std::ofstream(file) << "CYXW";
    }
    if (does == "model and no answer") StayForever();
    message.mutable_model_written()->clear_problem();
    Say(message);
    StayForever();
}
