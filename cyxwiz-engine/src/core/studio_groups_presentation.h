#pragma once
#include <string>
#include <vector>

namespace cyxwiz::studio_groups {
struct Rect { float x, y, w, h; };
struct Card {
    int id;
    Rect bounds; // offsets from the saved anchor for arrangement, absolute when measuring
    float previous_y;
};
struct Group { int id; std::vector<int> members; float padding; };
struct Edge { int id, from, to; };
// -1 is the leading edge, +1 the trailing edge. A zero pair moves the note.
struct NoteHandle { int x = 0, y = 0; };
NoteHandle NoteHit(Rect screen, float x, float y, bool minimized);
Rect DragNote(Rect start, NoteHandle handle, float dx, float dy);
struct Note { int id, owner; float width, height; };
struct Placement { int id; float x, y; int row; };
struct Plan {
    std::vector<Placement> cards, notes;
    float width = 0, height = 0;
    int rows = 0;
    std::string reason;
};
struct Boundary {
    std::vector<int> incoming, outgoing;
    bool ambiguous = false;
};
Rect Enclose(const std::vector<Rect>& cards, float padding, float header);
bool Intersects(Rect a, Rect b);
// Downward offsets in display space. No change to the saved graph.
std::vector<float> RowClearance(const std::vector<Rect>& rows, float gap);
Boundary Connections(const Group& group, const std::vector<Group>& groups, const std::vector<Edge>& edges);
Plan Arrange(const std::vector<Card>& cards, const std::vector<Group>& groups,
             const std::vector<Edge>& edges, const std::vector<Note>& notes,
             int columns, float canvas_width, float canvas_height);
} // namespace cyxwiz::studio_groups
