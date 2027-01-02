#pragma once

#include "../core/execution_device_preferences.h"

#include <algorithm>
#include <cctype>
#include <limits>
#include <string_view>

namespace cyxwiz {

// Only for displaying the device list. Startup, selection and verification
// already publish an inventory. Refresh and execution preflight still perform
// live probes, even when the current selection has a cached resolution.
inline std::vector<DeviceInfo> DeviceInventoryForDisplay(bool refresh) {
    if (refresh) return ResolveExecutionRoute(Device::GetAvailableDevices()).inventory;
    return EnsureExecutionRouteResolution().inventory;
}

// Match the case-insensitive comparison used by ResolvePhysicalDeviceRoute
// without copying all card metadata back into DeviceInfo on every frame.
template <typename Card>
bool SameCardFingerprint(const Card& card, std::string_view fingerprint) {
    if (!card.physical_fingerprint_known || fingerprint.empty()) return false;
    return std::equal(fingerprint.begin(), fingerprint.end(),
                      card.physical_fingerprint.begin(), card.physical_fingerprint.end(),
                      [](unsigned char a, unsigned char b) { return std::tolower(a) == std::tolower(b); });
}

// Saved and queued selections follow a unique physical device on reorder.
// Only older selections without a fingerprint use the saved ordinal alone.
template <typename Cards>
int DeviceCardForSelection(const Cards& cards, const std::optional<PendingExecutionDeviceSelection>& selection) {
    if (!selection) return -1;
    int match = -1;
    for (size_t i = 0; i < cards.size(); ++i) {
        const auto& card = cards[i];
        if (static_cast<DeviceType>(card.type) != selection->type) continue;
        if (selection->physical_fingerprint.empty() ? card.device_id != selection->device_id
                                                    : !SameCardFingerprint(card, selection->physical_fingerprint))
            continue;
        if (match >= 0 || i > static_cast<size_t>((std::numeric_limits<int>::max)())) return -1;
        match = static_cast<int>(i);
    }
    return match;
}

// A historical run and the target of a single Verify must still refer
// to the same route. Never redirect a verification to a new ordinal.
template <typename Card>
bool MatchesRecordedDevice(const Card& card, DeviceType type, int device_id, std::string_view fingerprint) {
    return static_cast<DeviceType>(card.type) == type && card.device_id == device_id &&
           (fingerprint.empty() || SameCardFingerprint(card, fingerprint));
}

template <typename Cards>
int VerificationDeviceIndex(const Cards& previous, int selected, const std::vector<DeviceInfo>& devices) {
    if (selected < 0 || static_cast<size_t>(selected) >= previous.size()) return -1;
    const auto& old = previous[static_cast<size_t>(selected)];
    const std::string_view fingerprint = old.physical_fingerprint_known
        ? std::string_view(old.physical_fingerprint) : std::string_view{};
    int match = -1;
    for (size_t i = 0; i < devices.size(); ++i) {
        if (!MatchesRecordedDevice(devices[i], static_cast<DeviceType>(old.type), old.device_id, fingerprint)) continue;
        if (match >= 0 || i > static_cast<size_t>((std::numeric_limits<int>::max)())) return -1;
        match = static_cast<int>(i);
    }
    return match;
}

// Pending edits are longer-lived than a Verify click. Do not carry an
// unconfirmed candidate across a refreshed inventory.
template <typename Cards>
int RefreshedDeviceCandidate(const Cards& previous, int selected, const std::vector<DeviceInfo>& devices) {
    if (selected < 0 || static_cast<size_t>(selected) >= previous.size()) return -1;
    const auto& old = previous[static_cast<size_t>(selected)];
    if (!old.physical_fingerprint_known || old.physical_fingerprint.empty()) return -1;
    return VerificationDeviceIndex(previous, selected, devices);
}

}  // namespace cyxwiz
