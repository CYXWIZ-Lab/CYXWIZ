#pragma once

namespace cyxwiz::rl {

// Has the graph compiler find an RL graph's environment in the plugin
// environment registry, described as the node's settings make it. The Engine
// and pycyxwiz.rl both call it, so a graph compiles the same in either.
void UseRegistryEnvironments();

}  // namespace cyxwiz::rl
