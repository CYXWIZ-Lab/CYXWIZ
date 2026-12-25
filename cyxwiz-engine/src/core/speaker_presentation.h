#pragma once

// What the screens say of a graph that tells people apart (TOFIX251 251.21e,
// the approved boards), without ImGui: the lines under the settings of the Data
// Split, Cosine Dense, Angular Margin Loss and Pair Metrics in Properties, and
// their "What it does" rows. In a graph over recordings the classes are people;
// elsewhere they are classes (ClassWordsFor). tests/test_speaker_presentation
// checks the words.

#include "audio_input_presentation.h"

#include <string>
#include <vector>

namespace cyxwiz::speaker_view {

// A line under one of a node's settings (`after`: its parameter's name).
struct SettingsNote {
    std::string after;
    std::string text;
};

// Empty for every other node. `compiled`: the last compile, or null.
std::vector<SettingsNote> SettingsNotes(const ::gui::MLNode& node, const TrainingConfiguration* compiled);

// The rows of Attentive Pool, Cosine Dense, Angular Margin Loss and Pair
// Metrics; empty for every other node.
std::vector<audio_input_view::Row> WhatItDoes(const ::gui::MLNode& node, const TrainingConfiguration* compiled);

// The layer the graph's side nodes read, as Properties names it: its name, and
// its size when the name does not say it ("Dense 192").
std::string EmbeddingLayerText(const TrainingConfiguration& compiled);

}  // namespace cyxwiz::speaker_view
