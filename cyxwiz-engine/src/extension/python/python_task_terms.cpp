#include "python_task_terms.h"

#include "python_node_factory.h"
#include "../../plugin/interfaces/i_task_provider.h"

#include <exception>
#include <filesystem>
#include <utility>

#ifdef CYXWIZ_HAS_PYTHON
#include <pybind11/embed.h>
#include <pybind11/stl.h>
namespace py = pybind11;
#endif

namespace cyxwiz {

namespace {

rl::EngineTermParameter::Kind ParameterKind(const std::string& type) {
    using Kind = rl::EngineTermParameter::Kind;
    if (type == "float") return Kind::Number;
    if (type == "int") return Kind::Integer;
    if (type == "bool") return Kind::Flag;
    if (type == "enum") return Kind::Choice;
    if (type == "quantity") return Kind::Quantity;
    return Kind::Text;
}

}  // namespace

rl::EngineTermKind PythonTermKind(const PythonBundle& bundle, const PythonBundleTerm& term, bool approved, bool changed) {
    const ExtensionNodeDescriptor& d = term.descriptor;
    rl::EngineTermKind kind;
    kind.group = static_cast<int>(term.role == "observation" ? plugin::PluginTaskGroup::Observations
                                  : term.role == "ending"     ? plugin::PluginTaskGroup::Ends
                                                              : plugin::PluginTaskGroup::Rewards);
    kind.size = term.size;
    kind.id = rl::kPythonTermPrefix + bundle.id + "/" + d.type_name;
    kind.label = d.metadata.name;
    kind.description = d.metadata.brief_description;
    kind.provider = bundle.id;
    kind.version = d.version;
    kind.content_hash = bundle.content_hash;
    kind.code_path = PythonPathText(bundle.folder / "node.py");
    kind.entry = term.entry_class;
    kind.approved = approved;
    kind.changed = changed;
    for (const auto& p : d.metadata.parameters) {
        rl::EngineTermParameter parameter;
        parameter.name = p.name;
        parameter.kind = ParameterKind(p.type);
        parameter.default_value = p.default_value;
        parameter.description = p.description;
        parameter.choices = p.enum_values;
        if (const auto size = term.quantity_sizes.find(p.name); size != term.quantity_sizes.end())
            parameter.size = size->second;
        kind.parameters.push_back(std::move(parameter));
    }
    kind.check = [d](const std::map<std::string, std::string>& settings) { return CheckPythonNodeSettings(d, settings); };
    return kind;
}

#ifdef CYXWIZ_HAS_PYTHON

namespace {

py::memoryview Floats(const float* values, size_t count) {
    return py::memoryview::from_buffer(values, {static_cast<py::ssize_t>(count)},
                                       {static_cast<py::ssize_t>(sizeof(float))});
}

// What went wrong in a term's code: where, in Python's words, then the whole traceback
std::string Failed(const rl::EngineTerm& term, const std::exception& error) {
    const std::string who = rl::TermFailedWords(term) + term.kind.label + " (Python bundle " + term.kind.provider + ")";
    const auto* python = dynamic_cast<const py::error_already_set*>(&error);
    if (!python) return who + ": " + error.what();
    try {
        const auto said = py::module_::import("pycyxwiz.nodes").attr("_engine_failure")(python->value());
        return who + ", " + said.cast<std::string>();
    } catch (const std::exception&) {  // the error would not be described: its own text
        return who + ": " + error.what();
    }
}

class PythonTerms final : public rl::IEngineTerms {
public:
    ~PythonTerms() override {
        if (Py_IsInitialized()) {
            py::gil_scoped_acquire gil;
            objects_.clear();
            make_step_ = answer_ = end_step_ = py::object();
        } else {  // the interpreter is gone
            for (auto& object : objects_) object.release();
            make_step_.release();
            answer_.release();
            end_step_.release();
        }
    }

    // With the interpreter lock held
    bool Make(const std::vector<rl::EngineTerm>& terms, std::string& error) {
        const py::module_ nodes = py::module_::import("pycyxwiz.nodes");
        make_step_ = nodes.attr("_engine_step");
        answer_ = nodes.attr("_engine_answer");
        end_step_ = nodes.attr("_engine_end_step");
        for (const auto& term : terms) {
            const std::u8string code(term.kind.code_path.begin(), term.kind.code_path.end());
            const std::string folder = PythonPathText(std::filesystem::path(code).parent_path());
            try {
                objects_.push_back(nodes.attr("_engine_create_term")(
                    folder, PythonBundleModuleName(term.kind.provider, term.kind.content_hash), term.kind.content_hash,
                    term.kind.entry, term.settings));
            } catch (const std::exception& e) {
                error = Failed(term, e);
                return false;
            }
        }
        terms_ = terms;
        return true;
    }

    bool Answer(const rl::EngineTermStep& step, int group, float* answers, std::string& error) override {
        const auto copies = static_cast<size_t>(step.copies);
        const py::gil_scoped_acquire gil;
        const rl::EngineTerm* asked = nullptr;
        py::object shown;
        bool answered = false;
        try {
            py::dict quantities;
            for (const auto& q : step.quantities)
                quantities[py::str(q.name)] = py::make_tuple(Floats(q.values, copies * static_cast<size_t>(q.size)), q.size);
            shown = make_step_(
                step.copies, step.seconds, quantities,
                py::make_tuple(Floats(step.actions, copies * static_cast<size_t>(step.action_size)), step.action_size),
                py::make_tuple(Floats(step.observations, copies * static_cast<size_t>(step.observation_size)),
                               step.observation_size),
                Floats(step.terminated, copies), Floats(step.truncated, copies));
            for (size_t t = 0; t < terms_.size(); ++t) {
                if (terms_[t].kind.group != group) continue;
                asked = &terms_[t];
                const size_t numbers = copies * static_cast<size_t>(terms_[t].kind.size);
                answer_(objects_[t], shown,
                        py::memoryview::from_buffer(answers, {static_cast<py::ssize_t>(numbers)},
                                                    {static_cast<py::ssize_t>(sizeof(float))}));
                answers += numbers;
            }
            answered = true;
        } catch (const std::exception& e) {  // a Python error: its message and traceback
            error = asked ? Failed(*asked, e) : std::string("The task's Python terms failed: ") + e.what();
        }
        if (!shown) return false;
        // A term may have kept this Step even if a later term threw.
        try {
            end_step_(shown);
        } catch (const std::exception& e) {
            if (answered) error = std::string("Ending the task's Python step failed: ") + e.what();
            return false;
        }
        return answered;
    }

private:
    std::vector<rl::EngineTerm> terms_;
    std::vector<py::object> objects_;  // one per term
    py::object make_step_, answer_, end_step_;
};

}  // namespace

std::unique_ptr<rl::IEngineTerms> MakePythonTerms(const std::vector<rl::EngineTerm>& terms, std::string& error) {
    if (!PythonNodeRuntime::Instance().Ready(error)) return nullptr;
    const py::gil_scoped_acquire gil;
    auto made = std::make_unique<PythonTerms>();
    try {
        if (!made->Make(terms, error)) return nullptr;
    } catch (const std::exception& e) {
        error = std::string("The task's Python terms cannot run: ") + e.what();
        return nullptr;
    }
    return made;
}

#else  // !CYXWIZ_HAS_PYTHON

std::unique_ptr<rl::IEngineTerms> MakePythonTerms(const std::vector<rl::EngineTerm>&, std::string& error) {
    PythonNodeRuntime::Instance().Ready(error);
    return nullptr;
}

#endif  // CYXWIZ_HAS_PYTHON

}  // namespace cyxwiz
