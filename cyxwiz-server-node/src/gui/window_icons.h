// window_icons.h - the icons that the window loads: those of its own pages, and those of
// the Engine's widgets that it draws. The whole icon font would fill half of its texture.
// test_window_pages reads the sources and fails when one is used that is not here.
#pragma once

#include "gui/icons.h"

namespace cyxwiz::servernode::gui {

inline constexpr const char* kWindowIcons[] = {
    // Its pages
    ICON_FA_COPY,
    ICON_FA_CUBE,
    ICON_FA_FILE_LINES,
    ICON_FA_GAUGE,
    ICON_FA_GEAR,
    ICON_FA_LIST_CHECK,
    ICON_FA_MICROCHIP,
    // The Engine's widgets: the search field, the states
    ICON_FA_CIRCLE_CHECK,
    ICON_FA_CIRCLE_XMARK,
    ICON_FA_CLOCK,
    ICON_FA_MAGNIFYING_GLASS,
    ICON_FA_SPINNER,
    ICON_FA_STAR,
    ICON_FA_TRIANGLE_EXCLAMATION,
    ICON_FA_WRENCH,
};

}  // namespace cyxwiz::servernode::gui
