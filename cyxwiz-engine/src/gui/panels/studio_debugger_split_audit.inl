// Shared with the sample trace's compact and full-width workspaces.
namespace split_view {
using std::to_string;
using debug_prep::Part;
using debug_prep::History;

std::string Interval(int64_t first, int64_t last) {
    return first == last ? to_string(first) : to_string(first) + " to " + to_string(last);
}
ImVec4 Tint(int part) {
    return part == 0 ? DebuggerSuccess() : part == 1 ? DebuggerAccentText() :
           part == 2 ? DebuggerInfo() : DebuggerMuted();
}
void Caption(const char* label, const std::string& text, ImVec4 color) {
    CardHeading(label);
    Note(text, color);
}
void SourceChecks(const st::Facts& f, const bh::Pass* batch) {
    Note("Checks performed at launch. Matching local row numbers in separate files do not identify the same item.");
    const auto pair = [](const char* name, const st::PairCheck& check) {
        Caption(name, st::PairTitle(check), st::PairVerified(check) ? DebuggerSuccess() : DebuggerWarning());
        Note(st::PairExplanation(check));
    };
    pair("Train / Validation", f.pairs.validation);
    pair("Train / Test", f.pairs.test);
    Caption("Validation / Test", "No independent comparison recorded", DebuggerMuted());
    Note("These checks do not detect similar images, paraphrases or related people.");
    if (batch && !batch->rows.empty()) {
        auto rows = batch->rows;
        std::sort(rows.begin(), rows.end());
        auto first = std::lower_bound(rows.begin(), rows.end(), int64_t(0));
        const auto known = rows.end() - first;
        const auto distinct = std::unique(first, rows.end()) - first;
        CardHeading("Recorded training batch");
        Fact("Identified draws", to_string(known) + " of " + to_string(rows.size()));
        if (known) Fact("Repeated draws", to_string(known - distinct));
        Note("Resampling within Train can draw a row more than once. This alone does not cross a split.");
    }
    if (f.before_split > 0 || f.after_split > 0) {
        CardHeading("Excluded items");
        Exclusions(f);
    }
}
void GroupMatrix(const st::Facts& f) {
    const auto& g = f.groups;
    if (!g.Valid()) {
        Caption("Group separation", "No group assignments recorded", DebuggerWarning());
        Note("A split policy alone cannot confirm separation. A grouped manifest or a whole-class split can record anonymous counts.");
        return;
    }
    if (!g.checked) {
        Caption(g.basis.c_str(), "No usable group keys", DebuggerWarning());
        Fact("Assignments checked", "0 of " + to_string(g.assigned));
        return;
    }
    const bool comparable = std::count_if(f.assigned.begin(), f.assigned.end(), [](auto n){return n > 0;}) > 1;
    const bool clear = comparable && !g.shared && g.Complete();
    Caption(g.basis.c_str(), !comparable ? "Need two populated roles to check separation" :
            g.shared ? to_string(g.shared) + " groups cross roles" :
            clear ? "No group crosses roles" : "No crossing found in the checked subset",
            clear ? DebuggerSuccess() : DebuggerWarning());
    Fact("Assignments checked", to_string(g.checked) + " of " + to_string(g.assigned));
    Fact("Distinct groups", to_string(g.distinct));
    if (!g.Complete()) Note("Some keys were missing or the scan reached a limit. Separation remains unverified.");
    if (f.assigned.size() == 3) {
        const auto count = [&](int k, int a, int b) {
            if (!f.assigned[a] || !f.assigned[b]) return std::string("No pair");
            if (!g.crossings[k] && !g.Complete()) return std::string("Unknown");
            return to_string(g.crossings[k]);
        };
        Fact("Train / Validation", count(0, 0, 1));
        Fact("Train / Test", count(1, 0, 2));
        Fact("Validation / Test", count(2, 1, 2));
    }
    if (f.assigned.size() == 3) {
        CardHeading("Achieved split");
        for (size_t i = 0; i < 3; ++i) {
            const auto share = double(f.assigned[i]) / g.assigned;
            Score(roles[i], share, Percent(share) + (g.requested.size() == 3 ?
                  "   requested " + Percent(g.requested[i]) : ""), Tint(int(i)));
        }
        Note("Keeping each group together can change the requested proportions.");
    }
    if (g.examples.empty()) return;
    CardHeading("Rows per group");
    Note(to_string(g.examples.size()) + " of " + to_string(g.distinct) + " anonymous groups. Shared groups appear first.");
    if (ImGui::BeginTable("##groupRows", 4, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchSame)) {
        for (auto name : {"Group", "Train", "Val", "Test"}) {
            ImGui::TableNextColumn();
            Note(name);
        }
        size_t i = 0;
        for (const auto& counts : g.examples) {
            ImGui::TableNextColumn();
            const bool shared = int64_t(i) < g.shared;
            Note((shared ? "! " : "") + to_string(++i), shared ? DebuggerWarning() : DebuggerBright());
            for (int part = 0; part < 3; ++part) {
                ImGui::TableNextColumn();
                Note(counts[part] ? to_string(counts[part]) : "-", counts[part] ? Tint(part) : DebuggerMuted());
            }
        }
        ImGui::EndTable();
    }
}
std::string WindowName(const st::WindowSpan& w) {
    return "W" + to_string(w.row) + "  " + (w.part < 0 ? "Excluded" : Part(w.part));
}

bool HasWindowPair(const st::WindowAudit& w) {
    const auto role = std::find_if(w.spans.begin(), w.spans.end(), [](const auto& s){return s.part >= 0;});
    return role != w.spans.end() && std::any_of(role, w.spans.end(),
        [&](const auto& s){return s.part >= 0 && s.part != role->part;});
}

void Timeline(SplitSelection& state, const st::WindowAudit& w) {
    if (w.spans.empty()) {
        Caption("Time boundaries", "Target intervals unavailable", DebuggerWarning());
        Note("A recorded window split needs target positions and assigned roles. The split name does not prove temporal separation.");
        return;
    }
    if (!state.pairs) state.pairs = st::WindowPairs(w);
    const auto& pairs = *state.pairs;
    const bool comparable = HasWindowPair(w);
    const bool clear = comparable && pairs.empty() && w.Complete();
    Caption("Cross-role targets", !comparable ? "Need two retained roles to compare targets" :
            !pairs.empty() ? to_string(pairs.size()) + " overlapping window pairs" :
            clear ? "No shared targets" : "No overlap in retained windows", clear ? DebuggerSuccess() : DebuggerWarning());
    Fact("Windows retained", to_string(w.spans.size()) + " of " + to_string(w.total));
    Fact("Excluded windows", to_string(w.purged));
    if (!w.Complete()) Note("Partial coverage. Other pairs may share targets.", DebuggerWarning());
    if (!pairs.empty()) {
        if (state.window == SIZE_MAX) state.window = pairs.front().a;
        const auto& p = pairs[state.pair];
        if (state.window == p.a || state.window == p.b) {
            Fact("Overlap", to_string(state.pair + 1) + " of " + to_string(pairs.size()));
            const auto prior = state.pair;
            Pager(state.pair, pairs.size());
            if (prior != state.pair) state.window = pairs[state.pair].a;
        } else if (ui::LinkButton("Go to first overlap")) {
            state.pair = 0;
            state.window = pairs.front().a;
        }
    }
    if (state.window == SIZE_MAX) state.window = 0;
    auto& selected = state.window;
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::BeginCombo("##window", WindowName(w.spans[selected]).c_str())) {
        for (size_t i = 0; i < w.spans.size(); ++i) {
            if (ImGui::Selectable(WindowName(w.spans[i]).c_str(), selected == i)) selected = i;
            if (selected == i) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    Tip("Choose a retained window by its position in the prepared table.");
    const size_t focus = selected;
    const auto& span = w.spans[focus];
    const auto touches = [&](const auto& p) { return selected == p.a || selected == p.b; };
    const auto hit = std::find_if(pairs.begin(), pairs.end(), touches);
    if (hit != pairs.end() && !touches(pairs[state.pair])) state.pair = size_t(hit - pairs.begin());
    if (hit != pairs.end()) {
        for (size_t i = 0; i < pairs.size(); ++i) {
            const auto& p = pairs[i];
            if (!touches(p)) continue;
            const auto other = selected == p.a ? p.b : p.a;
            if (ui::GhostButton(WindowName(w.spans[other]).c_str(), true, nullptr, i == state.pair, ui::ButtonSize::Small))
                state.pair = i;
            Tip("Highlight only the targets shared by these two windows.");
            SameLineIfFits(96.f);
            Note(Interval(p.first, p.last), DebuggerWarning());
        }
    } else if (span.part < 0) Note("This window was excluded from role comparisons.");
    else if (comparable) Note("No shared targets with other retained roles for this window.");
    const auto* pair = hit == pairs.end() ? nullptr : &pairs[state.pair];
    const auto other = pair ? (pair->a == selected ? pair->b : pair->a) : selected;
    if (pair) {
        Fact("Shared target rows", Interval(pair->first, pair->last));
        if (ui::LinkButton("Inspect other window")) selected = other;
        Tip("Switch the selected side of this pair without changing the overlap.");
    }
    Note("Zero-based source positions. Gray shows input history. Color shows targets. Gold marks the selected intersection.");
    // Show neighbors and always include both sides, even across a sampling gap.
    size_t begin = focus > 3 ? focus - 3 : 0;
    const auto end = std::min(w.spans.size(), begin + 7);
    const auto visible = [&](size_t j) { return (j >= begin && j < end) || j == other; };
    int64_t lo = span.first, hi = span.last;
    for (size_t i = 0; i < w.spans.size(); ++i) if (visible(i)) {
        const auto start = st::HistoryStart(w, w.spans[i]);
        lo = std::min(lo, start < 0 ? w.spans[i].first : start);
        hi = std::max(hi, w.spans[i].last);
    }
    for (size_t i = 0; i < w.spans.size(); ++i) if (visible(i)) {
        const auto& s = w.spans[i];
        const auto name = WindowName(s) + "    " + Interval(s.first, s.last);
        ImGui::PushID(int(i));
        if (ImGui::Selectable(name.c_str(), i == focus || i == other)) {
            selected = i;
            const auto next = std::find_if(pairs.begin(), pairs.end(), touches);
            if (next != pairs.end() && !touches(pairs[state.pair])) state.pair = size_t(next - pairs.begin());
        }
        const auto history = st::HistoryStart(w, s);
        Tip((history >= 0 ? "Input rows " + Interval(history, st::HistoryEnd(w, s)) :
                           std::string("Input range unavailable")).c_str());
        const auto origin = ImGui::GetCursorScreenPos();
        const auto width = std::max(1.f, ImGui::GetContentRegionAvail().x);
        const auto x = [&](int64_t row) { return width * float(double(row - lo) / double(hi - lo + 1)); };
        const auto bar = [&](int64_t a, int64_t b, ImVec4 color) {
            const float left = std::min(x(a), width - 1);
            ImGui::GetWindowDrawList()->AddRectFilled({origin.x + left, origin.y},
                {origin.x + std::max(left + 1, x(b + 1)), origin.y + 6}, DebuggerU32(color));
        };
        if (history >= 0) bar(history, st::HistoryEnd(w, s), DebuggerMuted());
        bar(s.first, s.last, Tint(s.part));
        if (pair && (i == pair->a || i == pair->b)) bar(pair->first, pair->last, DebuggerWarning());
        ImGui::Dummy({width, 7});
        ImGui::PopID();
    }
    Note("Shared inputs alone do not count as shared targets. Excluded windows are omitted from pair counts.");
}
void FitVerdict(st::FitResult result) {
    if (result == st::FitResult::Unknown) Note("Insufficient evidence for an independent numerical check.");
    else if (result == st::FitResult::Consistent) Note("Consistent with the Train calculation", DebuggerSuccess());
    else Note("The Train calculation differs. Check the fit scope, loaded transforms or restored checkpoint.", DebuggerWarning());
    Tip("The check allows 0.000001 absolute and 0.00001 relative error. Matching values cannot identify fit rows.");
}

void RowMap(SplitSelection& s, const History& h) {
    const float width = std::max(12.f, ImGui::GetContentRegionAvail().x);
    const int cols = std::max(1, int(width / 10.f));
    const auto at = ImGui::GetCursorScreenPos();
    const auto cells = int(h.rows.size());
    const int lines = (cells + cols - 1) / cols;
    ImGui::InvisibleButton("##roles", {width, lines * 10.f});
    if (ImGui::IsItemHovered()) {
        const auto mouse = ImGui::GetMousePos();
        const int x = int((mouse.x - at.x) / 10), y = int((mouse.y - at.y) / 10);
        const int i = x + y * cols;
        if (x < cols && i >= 0 && i < cells) {
            const auto& r = h.rows[i];
            ImGui::SetTooltip("Row %zu   %s\n%s", h.first + i, Part(r.part),
                r.missing[s.column] ? "Missing at source" : "Observed at source");
            if (ImGui::IsItemClicked()) s.row = i;
        }
    }
    auto* draw = ImGui::GetWindowDrawList();
    for (int i = 0; i < cells; ++i) {
        const float x = at.x + 10.f * (i % cols), y = at.y + 10.f * (i / cols);
        auto c = DebuggerU32(Tint(h.rows[i].part));
        if (h.rows[i].missing[s.column]) draw->AddRect({x+1,y+1},{x+8,y+8},c);
        else draw->AddRectFilled({x+1,y+1},{x+8,y+8},c);
        if (s.row == size_t(i)) draw->AddRect({x,y},{x+10,y+10}, DebuggerU32(DebuggerBright()));
    }
}

bool FitHistory(SplitSelection& s, const History* h, const st::Facts& facts) {
    if (h && h->vocabulary.Available()) {
        const auto& v = h->vocabulary;
        Caption("Token vocabulary", st::VocabularyTitle(v), DebuggerBright());
        Fact("Local fit records", to_string(v.fitted));
        if (v.applied >= 0) Fact("Applied records", to_string(v.applied));
        Note(st::VocabularyExplanation(v));
        Note("Only counts and fit policy were saved. Individual words and contributing row identities are unavailable.");
        return false;
    }
    if (!h || !h->mapped || h->columns.empty() || h->rows.empty()) {
        Caption("Preprocessing", "Fit history unavailable", DebuggerWarning());
        Note(h && !h->reason.empty() ? h->reason : "No verified path links retained values to the original input rows.");
        return false;
    }
    if (facts.assigned.size() == 3 && (facts.assigned[0] != int64_t(h->train) ||
        facts.assigned[1] != int64_t(h->validation) || facts.assigned[2] != int64_t(h->test))) {
        Caption("Role counts disagree", "The preparation history and the recording give different split sizes.", DebuggerWarning());
        Note("Review the separate histories in Runtime before interpreting the fit.");
        return false;
    }
    if (s.row >= h->rows.size()) s.row = h->selected >= h->first && h->selected - h->first < h->rows.size() ?
            h->selected - h->first : 0;
    if (s.column >= h->columns.size()) s.column = 0;
    ImGui::SetNextItemWidth(-1.f);
    if (ImGui::BeginCombo("##column", h->columns[s.column].name.c_str())) {
        for (size_t j = 0; j < h->columns.size(); ++j) {
            ImGui::PushID(int(j));
            if (ImGui::Selectable(h->columns[j].name.c_str(), j == s.column)) s.column = j;
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    Tip("Inspect a recorded model feature before normalization.");
    const auto& c = h->columns[s.column];
    if (s.checked != s.column) {
        s.fit = st::CheckFit(*h, s.column);
        s.checked = s.column;
    }
    const auto& f = s.fit;
    Fact("Rows saved", to_string(h->rows.size()) + " of " + to_string(h->total));
    if (!f.complete) Note("Partial or inconsistent coverage. The calculations below describe retained values only.", DebuggerWarning());
    if (h->fill >= 0 && h->normalize >= 0) {
        const char* const steps[] = {"Fill missing", "Normalize"};
        SubViewSelector("##fitStep", steps, 2, &s.transform);
    } else s.transform = h->normalize >= 0 ? 1 : 0;
    if (h->fill < 0 && h->normalize < 0) Note("No Fill or Normalize stage was recorded on this path.");
    else if (!s.transform) {
        Fact("Fill strategy", h->strategy);
        Fact("Observed Train values", to_string(f.observed.count));
        if (c.observed_fill) Fact("First observed fill", Number(c.fill));
        else Note("No missing input was observed for this field.");
        if (h->strategy == "mean" && c.observed_fill) FitVerdict(f.fill);
    } else {
        if (!h->fitted) Fact("Statistics", "Configured or unknown");
        else Fact("Reported fit rows", to_string(h->fitted));
        Fact("Prepared Train rows", to_string(f.prepared.count));
        if (c.normalized) {
            Fact("Saved mean", Number(c.mean));
            Fact("Saved deviation", Number(c.deviation));
            if (h->fitted) FitVerdict(f.scale);
        } else Note("No matching per-feature coefficients were saved.");
    }
    if (ImGui::CollapsingHeader("Verify calculation")) {
        if (f.observed.count) Fact("Observed Train mean", Number(f.observed.mean));
        if (f.prepared.count) {
            Fact("Prepared Train mean", Number(f.prepared.mean));
            Fact("Prepared deviation", Number(f.prepared.Spread()));
        }
        if (f.pooled.count > f.observed.count) {
            Fact("All roles, observed mean", Number(f.pooled.mean));
            Note("This illustrates the effect of including held-out values. It does not describe the actual fit.");
        }
        if (c.bins.size() == debug_prep::kBins) {
            Note("Observed Train distribution");
            // Validated counts are at most kRows. Convert into fixed storage for ImGui.
            static_assert(debug_prep::kRows <= (1u << 24));
            static_assert(debug_prep::kBins <= (std::numeric_limits<int>::max)());
            std::array<float, debug_prep::kBins> bins;
            for (size_t i = 0; i < bins.size(); ++i) bins[i] = static_cast<float>(c.bins[i]);
            ImGui::PlotHistogram("##train", bins.data(), static_cast<int>(bins.size()), 0, nullptr,
                                 0.f, FLT_MAX, {-1, 50});
            Fact("Range", Number(c.low) + " to " + Number(c.high));
        }
        Note("Equal statistics cannot identify the exact rows used to fit. Missing values are excluded from the observed mean.");
    }
    if (ImGui::CollapsingHeader("Row map")) {
        for (int i = 0; i < 3; ++i) {
            if (i) SameLineIfFits(100.f);
            ImGui::TextColored(Tint(i), "%s %zu", Part(i), f.assigned[i]);
        }
        Note("Choose a cell. Outlines mark missing inputs. Gray marks unassigned rows.");
        RowMap(s, *h);
    }
    Pager(s.row, h->rows.size());
    const auto& r = h->rows[s.row];
    const double x = r.values[s.column];
    Caption(("Row " + to_string(h->first + s.row)).c_str(), Part(r.part), Tint(r.part));
    Fact("Source", r.missing[s.column] ? "Missing" : Number(x));
    Fact("Prepared", Number(x));
    if (s.transform && c.normalized && c.deviation > 0)
        Fact("Calculated output", Number((float(x) - float(c.mean)) / float(c.deviation)));
    Note(r.part < 0 ? "Fit eligibility unknown." : r.part > 0 ? "Held out. Expected to receive the transform only." :
        !s.transform && h->strategy == "mean" && r.missing[s.column] ? "A missing value cannot contribute to a mean fill." :
        "Training role. Exact fit membership was not recorded.");
    const bool open = ui::LinkButton("Open row history");
    Tip("Open this recorded row and feature in Runtime data preparation.");
    return open;
}
} // namespace split_view
