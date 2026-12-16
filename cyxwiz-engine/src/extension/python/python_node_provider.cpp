#include "python_node_provider.h"

#include "python_node_factory.h"
#include "python_task_terms.h"
#include "../../core/extension_node_registry.h"
#include "../../core/rl_graph_task.h"

#include <cyxwiz/losses/loss_base.h>
#include <cyxwiz/sequential.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <sstream>
#include <system_error>

namespace cyxwiz {

namespace fs = std::filesystem;

namespace {

// The factory of a bundle whose code is not approved: the node is listed and
// saved, compiling it reports why it does not run.
class NotApprovedFactory final : public ITensorNodeFactory, public ITensorLossFactory {
public:
    explicit NotApprovedFactory(std::string message) : message_(std::move(message)) {}

    std::unique_ptr<Loss> CreateLoss(const std::map<std::string, std::string>&, std::string& error) const override {
        error = message_;
        return nullptr;
    }

    ExtensionShapeResult InferOutputShape(const std::vector<size_t>&,
                                          const std::map<std::string, std::string>&) const override {
        return {false, {}, message_};
    }
    std::unique_ptr<Module> CreateModule(const std::vector<size_t>&, const std::map<std::string, std::string>&,
                                         std::string& error) const override {
        error = message_;
        return nullptr;
    }

private:
    std::string message_;
};

void AppendFileStamp(std::ostringstream& out, const fs::path& path) {
    std::error_code ec;
    const auto size = fs::file_size(path, ec);
    const auto time = fs::last_write_time(path, ec);
    out << path.string() << '|' << (ec ? 0 : size) << '|'
        << (ec ? 0LL : static_cast<long long>(time.time_since_epoch().count())) << '\n';
}

}  // namespace

bool PythonNodeProvider::UsesApprovedNode(const std::vector<gui::MLNode>& nodes) const {
    for (const auto& node : nodes) {
        if (gui::TaskNodeGroup(node.type) >= 0) {
            std::vector<rl::TaskTerm> terms;
            std::string error;
            const auto text = node.parameters.find(rl_graph::kTaskTermsParam);
            if (text == node.parameters.end() || !rl::ReadTaskTerms(text->second, terms, error)) continue;
            for (const auto& term : terms) {
                rl::EngineTermKind kind;
                if (rl::EngineTermRegistry::Instance().Find(term.kind, kind) && kind.approved) return true;
            }
            continue;
        }
        if (node.type != gui::NodeType::PluginCustom) continue;
        std::string provider_id;
        std::string type_name;
        if (!SplitExtensionTypeId(node.extension_type_id, provider_id, type_name)) continue;
        for (const auto& state : bundles_) {
            if (state.approved && state.bundle.id == provider_id) return true;
        }
    }
    return false;
}

std::string PythonBundleNotApprovedMessage(const std::string& bundle_id) {
    return "the code of Python node bundle " + bundle_id +
           " is not approved yet; approve it in the Plugin Manager to run it";
}

PythonNodeProvider::PythonNodeProvider(PythonNodeApprovals& approvals) : approvals_(approvals) {}

PythonNodeProvider::~PythonNodeProvider() { Clear(); }

fs::path PythonNodeProvider::ProjectNodesFolder(const fs::path& project_root) { return project_root / "nodes"; }

std::string PythonNodeProvider::Stamp(const std::vector<fs::path>& roots) const {
    std::ostringstream out;
    for (const auto& root : roots) out << "root " << root.string() << '\n';
    for (const auto& folder : FindPythonBundles(roots)) {
        AppendFileStamp(out, folder / "node.json");
        AppendFileStamp(out, folder / "node.py");
    }
    // An approval changes what is registered too.
    for (const auto& a : approvals_.All()) out << "approved " << a.bundle_id << ' ' << a.content_hash << '\n';
    return out.str();
}

bool PythonNodeProvider::Refresh(const std::vector<fs::path>& roots) {
    const std::string stamp = Stamp(roots);
    if (scanned_ && roots == roots_ && stamp == stamp_) return false;
    roots_ = roots;
    stamp_ = stamp;
    scanned_ = true;
    Register();
    return true;
}

void PythonNodeProvider::Rescan() {
    stamp_ = Stamp(roots_);
    scanned_ = true;
    Register();
}

void PythonNodeProvider::Clear() {
    ClearNodes();
    rl::EngineTermRegistry::Instance().Set({}, nullptr);
}

void PythonNodeProvider::ClearNodes() {
    auto& registry = ExtensionNodeRegistry::Instance();
    for (const auto& id : registered_providers_) registry.RemoveByProvider(id);
    registered_providers_.clear();
    bundles_.clear();
    issues_.clear();
}

void PythonNodeProvider::Register() {
    ClearNodes();
    auto& registry = ExtensionNodeRegistry::Instance();
    std::set<std::string> seen_ids;
    std::vector<rl::EngineTermKind> terms;
    for (const auto& folder : FindPythonBundles(roots_)) {
        PythonBundleState state;
        std::string error;
        if (!ReadPythonBundle(folder, state.bundle, error)) {
            issues_.push_back({folder, error});
            spdlog::warn("Python node bundle {} not loaded: {}", folder.string(), error);
            continue;
        }
        // The first root wins (project before user before plugins).
        if (!seen_ids.insert(state.bundle.id).second) {
            issues_.push_back({folder, "another bundle with the id " + state.bundle.id + " is already loaded"});
            continue;
        }
        // A plugin may already own this id.
        const bool taken = std::any_of(state.bundle.nodes.begin(), state.bundle.nodes.end(), [&](const auto& node) {
            return registry.Has(MakeExtensionTypeId(state.bundle.id, node.descriptor.type_name));
        });
        if (taken) {
            issues_.push_back({folder, "the id " + state.bundle.id + " is already used by a loaded plugin"});
            continue;
        }
        state.approved = approvals_.IsApproved(state.bundle.id, state.bundle.content_hash);
        size_t registered = 0;
        for (const auto& node : state.bundle.nodes) {
            ExtensionNodeRegistry::Registration registration;
            registration.descriptor = node.descriptor;
            const bool loss = node.descriptor.kind == ExtensionNodeKind::Loss;
            if (!state.approved) {
                auto refusal = std::make_shared<NotApprovedFactory>(PythonBundleNotApprovedMessage(state.bundle.id));
                if (loss) {
                    registration.loss_factory = refusal;
                } else {
                    registration.tensor_factory = refusal;
                }
            } else if (loss) {
                registration.loss_factory = MakePythonLossFactory(state.bundle, node);
            } else {
                registration.tensor_factory = MakePythonTensorNodeFactory(state.bundle, node);
            }
            if (registry.Register(std::move(registration), error)) {
                ++registered;
            } else {
                issues_.push_back({folder, error});
            }
        }
        const auto approved = approvals_.All();
        const bool changed = !state.approved && std::any_of(approved.begin(), approved.end(), [&state](const auto& a) {
            return a.bundle_id == state.bundle.id;
        });
        for (const auto& term : state.bundle.terms)
            terms.push_back(PythonTermKind(state.bundle, term, state.approved, changed));
        if (registered > 0) registered_providers_.insert(state.bundle.id);
        spdlog::info("Python node bundle {} ({}): {} node(s), {} task term(s), {}", state.bundle.id, folder.string(),
                     registered, state.bundle.terms.size(), state.approved ? "approved" : "not approved yet");
        bundles_.push_back(std::move(state));
    }
    // In one go: a run that starts meanwhile finds the old list or the new one
    rl::EngineTermRegistry::Instance().Set(std::move(terms), &MakePythonTerms);
}

}  // namespace cyxwiz
