// models_panel.h - the models that the owner's own programs ask, how they do that, and
// the memory that models and jobs share
#pragma once

#include "ipc/node_watch.h"

#include <string>

namespace cyxwiz::servernode::gui {

class ModelsPanel {
public:
    explicit ModelsPanel(ipc::NodeWatch& node) : node_(node) {}
    // True: the owner wants to go to the settings
    bool Render();

private:
    void Address(const std::string& address);
    void Model(const core::ModelCard& model);
    void Memory(const core::SharedMemory& memory);
    void Stop(const std::string& id);
    void TryAgain(const std::string& id);
    void Copy(const std::string& what, const std::string& text);
    bool Copied(const std::string& what) const;

    ipc::NodeWatch& node_;
    std::string problem_;
    std::string stop_id_, stop_name_;  // what the question is about
    bool ask_ = false;                 // "Stop" was pressed in this frame
    std::string copied_;               // the address, or a model's id
    double copied_at_ = 0.0;
};

}  // namespace cyxwiz::servernode::gui
