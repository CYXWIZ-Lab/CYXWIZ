#include "python_task_terms.h"

#include "python_node_factory.h"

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

rl::EngineTermKind PythonTermKind(const PythonBundle& bundle, const PythonBundleTerm& term, bool approved) {
    const ExtensionNodeDescriptor& d = term.descriptor;
    rl::EngineTermKind kind;
    kind.id = rl::kPythonTermPrefix + bundle.id + "/" + d.type_name;
    kind.label = d.metadata.name;
    kind.description = d.metadata.brief_description;
    kind.provider = bundle.id;
    kind.version = d.version;
    kind.content_hash = bundle.content_hash;
    kind.code_path = (bundle.folder / "node.py").string();
    kind.entry = term.entry_class;
    kind.approved = approved;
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

std::string Failed(const std::string& name, const std::string& why) { return "Reward '" + name + "' failed: " + why; }

class PythonTerms final : public rl::IEngineTerms {
public:
    ~PythonTerms() override {
        if (Py_IsInitialized()) {
            py::gil_scoped_acquire gil;
            terms_.clear();
            make_step_ = reward_ = end_step_ = py::object();
        } else {  // the interpreter is gone
            for (auto& [name, term] : terms_) term.release();
            make_step_.release();
            reward_.release();
            end_step_.release();
        }
    }

    // With the interpreter lock held
    bool Make(const std::vector<rl::EngineTerm>& terms, std::string& error) {
        const py::module_ nodes = py::module_::import("pycyxwiz.nodes");
        make_step_ = nodes.attr("_engine_step");
        reward_ = nodes.attr("_engine_reward");
        end_step_ = nodes.attr("_engine_end_step");
        for (const auto& term : terms) {
            const std::string folder = std::filesystem::path(term.kind.code_path).parent_path().string();
            try {
                terms_.emplace_back(term.name, nodes.attr("_engine_create_term")(
                                                   folder, PythonBundleModuleName(term.kind.provider, term.kind.content_hash),
                                                   term.kind.entry, term.settings));
            } catch (const std::exception& e) {
                error = Failed(term.name, e.what());
                return false;
            }
        }
        return true;
    }

    bool Rewards(const rl::EngineTermStep& step, float* rewards, std::string& error) override {
        const auto copies = static_cast<size_t>(step.copies);
        const py::gil_scoped_acquire gil;
        std::string asked;
        try {
            py::dict quantities;
            for (const auto& q : step.quantities)
                quantities[py::str(q.name)] = py::make_tuple(Floats(q.values, copies * static_cast<size_t>(q.size)), q.size);
            const py::object shown = make_step_(
                step.copies, step.seconds, quantities,
                py::make_tuple(Floats(step.actions, copies * static_cast<size_t>(step.action_size)), step.action_size),
                py::make_tuple(Floats(step.observations, copies * static_cast<size_t>(step.observation_size)),
                               step.observation_size),
                Floats(step.terminated, copies), Floats(step.truncated, copies));
            for (size_t t = 0; t < terms_.size(); ++t) {
                asked = terms_[t].first;
                reward_(terms_[t].second, shown,
                        py::memoryview::from_buffer(rewards + t * copies, {static_cast<py::ssize_t>(copies)},
                                                    {static_cast<py::ssize_t>(sizeof(float))}));
            }
            end_step_(shown);
            return true;
        } catch (const std::exception& e) {  // a Python error: its message and traceback
            error = asked.empty() ? std::string("The task's Python terms failed: ") + e.what() : Failed(asked, e.what());
            return false;
        }
    }

private:
    std::vector<std::pair<std::string, py::object>> terms_;
    py::object make_step_, reward_, end_step_;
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
