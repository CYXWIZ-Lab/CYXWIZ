#include "named_inputs_presentation.h"

#include "sql_step_presentation.h"

#include <algorithm>
#include <cctype>

namespace cyxwiz::named_inputs {

std::string SourceName(const std::string& type, const std::string& name) {
    std::string out;
    for (size_t i = 0; i < type.size(); ++i) {
        const bool starts_word = i > 0 && std::isupper(static_cast<unsigned char>(type[i])) &&
                                 std::islower(static_cast<unsigned char>(type[i - 1]));
        if (starts_word) out += ' ';
        out += type[i];
    }
    return out + " \"" + name + "\"";
}

View BuildView(const NamedInputsDefinition& inputs, const std::vector<std::string>& names,
               const std::vector<Source>& sources, const std::string& graph_error) {
    View view;
    view.count = std::to_string(names.size()) + " of " + std::to_string(inputs.max_count) +
                 (inputs.max_count == 1 ? " input" : " inputs");
    view.add_reason = AddNamedInputBlock(names.size(), inputs);
    view.remove_reason = RemoveNamedInputBlock(names.size(), inputs);
    view.note = view.add_reason.empty() ? std::string(inputs.hint) : view.add_reason;
    if (!graph_error.empty()) view.error = "The graph could not be read: " + graph_error;

    view.rows.reserve(names.size());
    for (size_t i = 0; i < names.size(); ++i) {
        Row row;
        row.name = names[i];
        row.problem = NamedInputProblem(names, inputs, i);
        const auto source = std::find_if(sources.begin(), sources.end(),
                                         [i](const Source& s) { return s.input == static_cast<int>(i); });
        row.connected = source != sources.end();
        if (row.connected) {
            row.source = "from " + SourceName(source->type, source->name);
            if (source->rows >= 0)
                row.source += "  " + sqlstep::FormatCount(source->rows) + (source->rows == 1 ? " row" : " rows");
        } else if (graph_error.empty() && i < inputs.max_count) {
            row.source = "Nothing connected yet. Drag a link onto its pin.";
        }
        view.rows.push_back(std::move(row));
    }
    return view;
}

}  // namespace cyxwiz::named_inputs
