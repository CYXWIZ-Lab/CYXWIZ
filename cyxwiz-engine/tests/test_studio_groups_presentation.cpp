#include "core/studio_groups_presentation.h"
#include <cstdlib>
#include <iostream>
#include <set>
using namespace cyxwiz::studio_groups;
static void Check(bool ok, const char* what) {
    if (!ok) { std::cerr << what << '\n'; std::exit(1); }
}
int main() {
    const Rect starting_bounds{10, 20, 200, 100};
    for (int x : {-1, 0, 1}) for (int y : {-1, 0, 1}) {
        const auto handle = NoteHit(starting_bounds, 110.f + 99*x, 70.f + 49*y, false);
        Check(handle.x == x && handle.y == y, "all note edges, corners and body");
        const auto moved = DragNote(starting_bounds, handle, 15, -10);
        Check(moved.w == 200 + 15*x && moved.h == 100 - 10*y, "resize axes");
        Check(moved.x == (x < 0 || (!x && !y) ? 25 : 10) &&
              moved.y == (y < 0 || (!x && !y) ? 10 : 20), "opposite edges anchored");
    }
    const auto small = DragNote(starting_bounds, {-1, -1}, 400, 400);
    Check(small.x == 90 && small.y == 64 && small.w == 120 && small.h == 56, "note minimum");
    Check(NoteHit({10,20,40,14}, 30, 21, true).y == 0, "minimized title still moves");
    Check(NoteHit({10,20,40,20}, 49, 30, false).x == 1, "low zoom right edge");
    std::vector<Card> nodes;
    std::vector<Edge> edges;
    std::vector<Group> groups;
    for (int i=1;i<=160;++i) {
        nodes.push_back({i,{-63,-80,190,i%7?200.f:260.f},0.f});
        if (i>1) edges.push_back({i,i-1,i});
    }
    groups.push_back({3,{21,22,23,24,25,26,27,28,29},20});
    edges.push_back({161,20,26});
    edges.push_back({162,29,35});
    auto b=Connections(groups.front(),groups,edges);
    Check(!b.ambiguous && b.incoming==std::vector<int>{21,161} && b.outgoing==std::vector<int>{30,162},"boundary");
    for (int width : {0,6,10,14}) {
        auto p=Arrange(nodes,groups,edges,{{1,3,285,120},{2,-1,210,100}},width,1550,760);
        Check(p.reason.empty() && p.rows>1 && p.cards.size()==160 && p.notes.size()==2,"plan");
        Check(p.cards[20].row==p.cards[28].row,"group split");
        std::vector<Rect> seen;
        for(auto c:p.cards){
            auto r=nodes[c.id-1].bounds;
            r.x+=c.x; r.y+=c.y;
            for(auto q:seen) Check(!Intersects(q,r),"overlap");
            seen.push_back(r);
        }
        for(auto note:p.notes) for(auto r:seen) Check(!Intersects({note.x,note.y,210,100},r),"note collision");
    }
    auto gaps=RowClearance({{0,160,100,90},{0,80,100,90},{0,0,100,90},{110,15,100,90}},6);
    Check(gaps==std::vector<float>{32,16,0,0},"row offsets must accumulate, without moving neighbours");
    auto r=Enclose({{10,20,50,60},{100,40,95,150}},12,25);
    Check(r.x==-2 && r.y==-17 && r.w==209 && r.h==219,"measured bounds");
    edges.push_back({163,160,1});
    Check(!Arrange(nodes,groups,edges,{},0,800,500).reason.empty(),"cycle");
    groups.push_back({4,{22},20});
    Check(Connections(groups.front(),groups,edges).ambiguous,"shared group");
    std::cout << "Studio groups presentation checks passed\n";
}
