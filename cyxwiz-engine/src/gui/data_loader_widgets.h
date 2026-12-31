#pragma once

// What Properties and the Data Loader's dialog draw the same way.

#include "../core/data_loader_presentation.h"

#include <imgui.h>

#include <cstddef>
#include <string>

namespace gui::data_loader_ui {

// The label of a dialog's row; what comes next is drawn beside it.
void Field(const char* label);

// A type of data: a dot in its colour, then its word. `place`: its place in
// the list of types; past the end is a type that is not there.
ImVec4 TypeColour(size_t place);
void TypeWord(const std::string& word, size_t place);
// The dot alone, on the line of a field.
void TypeDot(size_t place);

// Why a pin's tick cannot be taken off; null: it can.
const char* WhyPinStays(const cyxwiz::loader_view::NodePins& node, size_t pins);

// How a run ends: all epochs, or a number of steps or minutes. True when
// changed; `width` 0: as wide as its words.
bool StopAfterEditor(cyxwiz::loader_view::Settings& settings, float width = 0.0f);

}  // namespace gui::data_loader_ui
