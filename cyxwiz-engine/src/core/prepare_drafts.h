#pragma once

#include "data_studio_presentation.h"
#include "guided_sql.h"

#include <map>
#include <optional>
#include <string>
#include <utility>

namespace cyxwiz::studio {

// Only the properties Prepare can overwrite. Compare the original bytes,
// including the guided operations when two forms generate identical SQL.
struct StepSource {
    std::string query;
    std::string operations;

    static const std::string& Parameter(const gui::MLNode& step, const char* key) {
        static const std::string empty;
        const auto it = step.parameters.find(key);
        return it == step.parameters.end() ? empty : it->second;
    }

    static StepSource Read(const gui::MLNode& step) {
        return {Parameter(step, "query"), Parameter(step, guided::kGuidedOpsParameter)};
    }

    bool Matches(const gui::MLNode* step) const {
        return step && step->type == gui::NodeType::SQLQuery && query == Parameter(*step, "query") &&
               operations == Parameter(*step, guided::kGuidedOpsParameter);
    }
};

// In-memory edits only. Never hold a live editor, an Arrow table or a
// pointer into the graph while another step is being edited.
class PrepareDrafts {
public:
    struct Draft {
        StepSource original;
        StepSource edited;
        int mode;
    };

    void Put(int id, Draft draft) { drafts_.insert_or_assign(id, std::move(draft)); }

    std::optional<Draft> Take(int id) {
        auto entry = drafts_.extract(id);
        if (entry.empty()) return std::nullopt;
        return std::move(entry.mapped());
    }

    void Refresh(const GraphSnapshot& graph, bool replaced) {
        if (replaced) {
            drafts_.clear();
            return;
        }
        std::erase_if(drafts_, [&](const auto& item) {
            const auto* step = graph.Find(item.first);
            return !step || step->type != gui::NodeType::SQLQuery;
        });
    }

    bool Has(int id) const { return drafts_.contains(id); }

    bool HasAny(const std::vector<int>& ids) const {
        if (drafts_.empty()) return false;
        for (int id : ids)
            if (Has(id)) return true;
        return false;
    }

private:
    std::map<int, Draft> drafts_;
};

}  // namespace cyxwiz::studio
