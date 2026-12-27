#include <catch2/catch_test_macros.hpp>

#include <cyxwiz/cyxwiz.h>
#include <cyxwiz/device_memory.h>

#include <arrayfire.h>

#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

// The CPU backend, whatever the machine's default is: these checks are about
// the bookkeeping, not about a graphics card.
namespace {
void UseCpu() {
    cyxwiz::Initialize();
    af::setBackend(AF_BACKEND_CPU);
}
}  // namespace

TEST_CASE("ArrayFire opens no window", "[device_memory]") {
    // On the device the tests were asked to use: the CPU never has one
    cyxwiz::Initialize();
    af::constant(1.0f, 4).eval();
    REQUIRE(std::getenv("AF_DISABLE_GRAPHICS") != nullptr);
#ifdef _WIN32
    std::string windows;
    EnumWindows(
        [](HWND window, LPARAM found) -> BOOL {
            DWORD owner = 0;
            char name[100] = {};
            GetWindowThreadProcessId(window, &owner);
            GetClassNameA(window, name, sizeof(name));
            if (owner == GetCurrentProcessId()) *reinterpret_cast<std::string*>(found) += std::string(name) + " ";
            return TRUE;
        },
        reinterpret_cast<LPARAM>(&windows));
    CHECK(windows.find("GLFW") == std::string::npos);
#endif
}

TEST_CASE("Held device memory follows what ArrayFire allocates", "[device_memory]") {
    UseCpu();
    af::deviceGC();
    const auto before = cyxwiz::ReadDeviceMemoryHeld();
    REQUIRE(before.known);
    {
        af::array block = af::constant(1.0f, 1 << 20);  // 4 MB of float32
        block.eval();
        const auto during = cyxwiz::ReadDeviceMemoryHeld();
        REQUIRE(during.known);
        REQUIRE(during.in_use_bytes >= before.in_use_bytes + (4u << 20));
        REQUIRE(during.allocated_bytes >= during.in_use_bytes);
        REQUIRE(during.buffers_in_use >= before.buffers_in_use + 1);
    }
    // The array is gone: its buffer is no longer in use, but is kept for reuse.
    const auto after = cyxwiz::ReadDeviceMemoryHeld();
    REQUIRE(after.in_use_bytes + (4u << 20) <= after.allocated_bytes);
}

TEST_CASE("Releasing unused device memory reports what it gave back", "[device_memory]") {
    UseCpu();
    {
        af::array block = af::constant(2.0f, 1 << 21);  // 8 MB
        block.eval();
    }
    const auto released = cyxwiz::FreeUnusedDeviceMemory();
    REQUIRE(released.ran);
    REQUIRE(released.freed_bytes() >= (8u << 20));
    REQUIRE(released.allocated_after == cyxwiz::ReadDeviceMemoryHeld().allocated_bytes);
    // Nothing left to give back.
    REQUIRE(cyxwiz::FreeUnusedDeviceMemory().freed_bytes() == 0);
    // The call without an answer (the SDK's first form) frees the same way.
    {
        af::array block = af::constant(4.0f, 1 << 20);
        block.eval();
    }
    cyxwiz::ReleaseUnusedDeviceMemory();
    REQUIRE(cyxwiz::FreeUnusedDeviceMemory().freed_bytes() == 0);
}

TEST_CASE("What is kept for reuse is bounded by the device's memory", "[device_memory]") {
    const auto too_much = [](std::uint64_t allocated_mb, std::uint64_t in_use_mb, std::uint64_t device_mb) {
        cyxwiz::DeviceMemoryHeld held;
        held.known = true;
        held.allocated_bytes = allocated_mb << 20;
        held.in_use_bytes = in_use_mb << 20;
        return cyxwiz::KeptDeviceMemoryIsTooMuch(held, device_mb << 20);
    };
    REQUIRE_FALSE(too_much(2400, 1500, 4096));  // under 60 % of the device
    REQUIRE(too_much(2500, 1500, 4096));
    REQUIRE_FALSE(too_much(3000, 2700, 4096));  // little to free: the arrays themselves are large
    REQUIRE_FALSE(too_much(1000, 0, 0));        // a device whose memory is not known
    REQUIRE(too_much(1100, 0, 0));
    REQUIRE_FALSE(too_much(5000, 3000, 0));
    REQUIRE_FALSE(cyxwiz::KeptDeviceMemoryIsTooMuch({}, 0));
}

TEST_CASE("ArrayFire reuses buffers past its own count of 1000, and the bound frees them", "[device_memory]") {
    UseCpu();
    af::deviceGC();
    std::vector<af::array> held;
    for (int i = 0; i < 1100; ++i) {
        held.push_back(af::constant(static_cast<float>(i), 16));
        held.back().eval();
    }
    {
        af::array block = af::constant(1.0f, 1 << 20);  // 4 MB
        block.eval();
    }
    const auto kept = cyxwiz::ReadDeviceMemoryHeld();
    af::array other = af::constant(2.0f, 32);
    other.eval();
    // The 4 MB buffer outlives another allocation.
    REQUIRE(kept.allocated_bytes >= kept.in_use_bytes + (4u << 20));
    REQUIRE(cyxwiz::ReadDeviceMemoryHeld().allocated_bytes >= kept.allocated_bytes);
    REQUIRE_FALSE(cyxwiz::BoundKeptDeviceMemory());
    held.clear();
    {
        af::array block = af::constant(1.0f, 300 << 20);  // 1.2 GB unused is past the bound
        block.eval();
    }
    REQUIRE(cyxwiz::BoundKeptDeviceMemory());
    REQUIRE(cyxwiz::ReadDeviceMemoryHeld().allocated_bytes < (64u << 20));
}

TEST_CASE("Another thread sees the last reading without touching ArrayFire", "[device_memory]") {
    UseCpu();
    af::array block = af::constant(3.0f, 1 << 18);
    block.eval();
    const auto read = cyxwiz::ReadDeviceMemoryHeld();
    cyxwiz::DeviceMemoryHeld seen;
    std::thread watcher([&seen] { seen = cyxwiz::LastDeviceMemoryHeld(); });
    watcher.join();
    REQUIRE(seen.known);
    REQUIRE(seen.allocated_bytes == read.allocated_bytes);
    REQUIRE(seen.in_use_bytes == read.in_use_bytes);
    REQUIRE(seen.buffers == read.buffers);
    REQUIRE(seen.buffers_in_use == read.buffers_in_use);
    REQUIRE(seen.age_seconds >= 0.0);
    REQUIRE(seen.age_seconds < 5.0);  // just taken
    REQUIRE(read.age_seconds == 0.0);  // a fresh reading has no age
}

TEST_CASE("The device's free memory is known or says who did not answer", "[device_memory]") {
    // No such device: never a guess.
    const auto nobody = cyxwiz::ReadDeviceMemoryFree("00000000000000000000000000000000");
    REQUIRE(!nobody.known);
    REQUIRE(nobody.total_bytes == 0);
    REQUIRE(nobody.source == "Not reported by this driver");
    // The only device, when the machine has a source: free never exceeds total.
    const auto only = cyxwiz::ReadDeviceMemoryFree("");
    if (only.known) {
        REQUIRE(only.total_bytes > 0);
        REQUIRE(only.free_bytes <= only.total_bytes);
        REQUIRE(only.source == "NVIDIA management library");
    } else {
        REQUIRE(only.source == "Not reported by this driver");
    }
}

TEST_CASE("A listed CUDA device carries its free memory when the driver's library answers", "[device_memory][devices]") {
    cyxwiz::Initialize();
    if (!cyxwiz::ReadDeviceMemoryFree("").known) return;  // no NVIDIA library, or several cards
    bool cuda_seen = false;
    for (const auto& device : cyxwiz::Device::GetAvailableDevices()) {
        if (device.type != cyxwiz::DeviceType::CUDA || !device.hardware_uuid_known) continue;
        cuda_seen = true;
        const auto free_memory = cyxwiz::ReadDeviceMemoryFree(device.hardware_uuid);
        REQUIRE(free_memory.known);  // the CUDA UUID names the same card to the library
        REQUIRE(device.memory_available_known);
        REQUIRE(device.memory_total_known);
        REQUIRE(device.memory_available <= device.memory_total);
        // Two sources for the total (CUDA and the management library) agree within 1 %.
        const double ratio = static_cast<double>(free_memory.total_bytes) / static_cast<double>(device.memory_total);
        REQUIRE(ratio > 0.99);
        REQUIRE(ratio < 1.01);
    }
    if (!cuda_seen) SUCCEED("no CUDA device listed");
}
