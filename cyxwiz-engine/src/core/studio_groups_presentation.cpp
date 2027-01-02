#include "studio_groups_presentation.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace cyxwiz::studio_groups {
NoteHandle NoteHit(Rect r, float x, float y, bool minimized) {
    // Screen-space grips stay usable through zoom. Preserve a drag area on tiny cards.
    const auto edge = [](float local, float length) {
        const float grip = std::min(5.f, length * .16f);
        return local < grip ? -1 : local >= length - grip ? 1 : 0;
    };
    if (x < r.x || x >= r.x + r.w || y < r.y || y >= r.y + r.h) return {};
    return {edge(x - r.x, r.w), minimized ? 0 : edge(y - r.y, r.h)};
}

Rect DragNote(Rect r, NoteHandle handle, float dx, float dy) {
    if (!handle.x && !handle.y) return {r.x + dx, r.y + dy, r.w, r.h};
    // Clamp in graph coordinates. Keep the opposite edge fixed, including
    // when shrinking past the limit or opening a smaller legacy note.
    const auto resize = [](int edge, float delta, float minimum, float& pos, float& length) {
        if (!edge) return;
        const float next = std::max(std::min(minimum, length), length + edge * delta);
        if (edge < 0) pos += length - next;
        length = next;
    };
    resize(handle.x, dx, 120.f, r.x, r.w);
    resize(handle.y, dy, 56.f, r.y, r.h);
    return r;
}

Rect Enclose(const std::vector<Rect>& cards, float padding, float header) {
    if (cards.empty()) return {};
    float x = cards.front().x, y = cards.front().y, right = x, bottom = y;
    for (auto r : cards) {
        x = std::min(x, r.x);
        y = std::min(y, r.y);
        right = std::max(right, r.x + r.w);
        bottom = std::max(bottom, r.y + r.h);
    }
    return {x - padding, y - padding - header, right - x + 2 * padding, bottom - y + 2 * padding + header};
}
bool Intersects(Rect a, Rect b) {
    return a.x < b.x+b.w && b.x < a.x+a.w && a.y < b.y+b.h && b.y < a.y+a.h;
}
std::vector<float> RowClearance(const std::vector<Rect>& rows, float gap) {
    std::vector<size_t> order;
    for (size_t i=0; i<rows.size(); ++i) if (rows[i].w>0) order.push_back(i);
    std::stable_sort(order.begin(),order.end(),[&](size_t a, size_t b){return rows[a].y<rows[b].y;});
    std::vector<float> offsets(rows.size());
    for (size_t i=0; i<order.size(); ++i) {
        const auto b=rows[order[i]];
        for (size_t j=0; j<i; ++j) {
            const auto a=rows[order[j]];
            if (a.x>=b.x+b.w || a.x+a.w<=b.x || a.y>=b.y) continue;
            offsets[order[i]]=std::max(offsets[order[i]],a.y+a.h+offsets[order[j]]+gap-b.y);
        }
    }
    return offsets;
}

Boundary Connections(const Group& group, const std::vector<Group>& groups, const std::vector<Edge>& edges) {
    Boundary out;
    const std::unordered_set<int> inside(group.members.begin(), group.members.end());
    out.ambiguous = inside.empty() || inside.size() != group.members.size();
    for (const auto& other : groups) {
        if (other.id == group.id) continue;
        for (int id : other.members) if (inside.contains(id)) out.ambiguous = true;
    }
    for (auto e : edges) {
        const bool a = inside.contains(e.from), b = inside.contains(e.to);
        if (a != b) (a ? out.outgoing : out.incoming).push_back(e.id);
    }
    return out;
}

Plan Arrange(const std::vector<Card>& cards, const std::vector<Group>& groups,
             const std::vector<Edge>& edges, const std::vector<Note>& notes,
             int columns, float canvas_width, float canvas_height) {
    const auto reject = [](const char* message) { Plan p; p.reason = message; return p; };
    if (cards.empty()) return reject("Add nodes to the canvas first.");
    using Index = size_t;
    const auto n = cards.size();
    std::unordered_map<int, Index> index;
    std::vector<int> owner(n, -1), rank(n), degree(n);
    std::vector<std::vector<Index>> next(n);
    float margin = 20;
    for (Index i = 0; i < n; ++i) {
        const auto r = cards[i].bounds;
        if (!index.emplace(cards[i].id, i).second || !std::isfinite(r.x+r.y+r.w+r.h) ||
            r.w <= 0 || r.h <= 0) return reject("Wait for all cards to be measured.");
    }
    for (const auto& g : groups) {
        margin = std::max(margin, g.padding);
        for (int id : g.members) {
            if (!index.contains(id)) return reject("Check the missing members in your groups.");
            auto& target = owner[index.at(id)];
            if (target != -1) return reject("Release shared group members before arranging.");
            target = g.id;
        }
    }
    for (auto e : edges) {
        if (!index.contains(e.from) || !index.contains(e.to)) return reject("Check the graph for missing link endpoints.");
        next[index.at(e.from)].push_back(index.at(e.to));
        ++degree[index.at(e.to)];
    }
    // Kahn's algorithm. Every data dependency advances at least one column.
    std::vector<Index> queue;
    for (Index i=0; i<n; ++i) if (!degree[i]) queue.push_back(i);
    for (Index i=0; i<queue.size(); ++i) {
        const Index a = queue[i];
        for (Index b : next[a]) {
            rank[b] = std::max(rank[b], rank[a]+1);
            if (--degree[b] == 0) queue.push_back(b);
        }
    }
    if (queue.size() != n) return reject("This graph contains a cycle. Keep manual placement for the loop.");
    const int depth = 1 + *std::max_element(rank.begin(), rank.end());
    std::vector<std::vector<Index>> lanes(depth);
    for (Index i=0; i<n; ++i) lanes[rank[i]].push_back(i);
    for (auto& lane : lanes) std::stable_sort(lane.begin(),lane.end(),[&](Index a, Index b) {
        return cards[a].previous_y < cards[b].previous_y;
    });
    // Group spans constrain the points where a row may break.
    std::vector<int> end(depth);
    for (int i=0; i<depth; ++i) end[i]=i;
    for (const auto& g : groups) {
        int first=depth, last=-1;
        for (int id : g.members) {
            const int r=rank[index.at(id)];
            first=std::min(first,r);
            last=std::max(last,r);
        }
        if (last>=0) end[first]=std::max(end[first],last);
    }
    Plan best;
    float score=-1;
    for (int width=columns>0?columns:4; width<=(columns>0?columns:32); width+=2) {
        Plan p;
        p.cards.resize(n);
        std::vector<Rect> placed(n);
        int col=0;
        float y=margin+90;
        while (col<depth) {
            const int first=col;
            int last=end[first];
            for (int i=first; i<=last; ++i) last=std::max(last,end[i]);
            while (last+1<depth && last+1-first<width) {
                int limit=end[last+1];
                for (int i=last+1; i<=limit; ++i) limit=std::max(limit,end[i]);
                if (limit-first>=width) break;
                last=limit;
            }
            float x=margin,bottom=y;
            for (;col<=last;++col) {
                float top=y,w=0;
                if (col>first && owner[lanes[col].front()]!=owner[lanes[col-1].front()]) x+=2*margin+42;
                for (Index i : lanes[col]) {
                    const auto r=cards[i].bounds;
                    p.cards[i]={cards[i].id,x-r.x,top-r.y,p.rows};
                    placed[i]={x,top,r.w,r.h};
                    bottom=std::max(bottom,top+r.h);
                    top+=r.h+80;
                    w=std::max(w,r.w);
                }
                p.width=std::max(p.width,x+w+margin);
                x+=w+72;
            }
            // Attachments get a dedicated shelf below this row, outside all group bounds.
            float shelf=margin;
            for (const auto& note : notes) {
                if (note.owner<0) continue;
                const auto it=std::find_if(groups.begin(),groups.end(),[&](const auto& g){return g.id==note.owner;});
                if (it==groups.end() || it->members.empty() || rank[index.at(it->members.front())]<first ||
                    rank[index.at(it->members.front())]>last) continue;
                float left=p.width;
                for (int id : it->members) left=std::min(left,placed[index.at(id)].x);
                shelf=std::max(shelf,left);
                p.notes.push_back({note.id,shelf,bottom+margin+28,p.rows});
                shelf+=note.width+32;
                p.width=std::max(p.width,shelf);
                p.height=std::max(p.height,bottom+margin+28+note.height);
            }
            p.height=std::max(p.height,bottom+margin);
            y=p.height+margin+164;
            ++p.rows;
        }
        const float free_x=p.width+62;
        float free_y=0;
        for (const auto& note : notes) {
            if (note.owner>=0 && std::any_of(p.notes.begin(),p.notes.end(),[&](auto a){return a.id==note.id;})) continue;
            p.notes.push_back({note.id,free_x,free_y,-1});
            p.width=std::max(p.width,free_x+note.width);
            free_y+=note.height+34;
            p.height=std::max(p.height,free_y);
        }
        const float fit=std::min(std::max(1.f,canvas_width)/p.width,std::max(1.f,canvas_height)/p.height);
        if (fit>score) { score=fit; best=std::move(p); }
        if (width>=depth) break;
    }
    return best;
}
} // namespace cyxwiz::studio_groups
