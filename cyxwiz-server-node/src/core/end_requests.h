// end_requests.h - who asks the node to end from outside: Ctrl+C, a stop signal, the
// console or terminal that closes, the user who signs out, the computer that shuts down.
#pragma once

#include <string>

namespace cyxwiz::servernode::core {

// Calls `end` on each of them. It may only set a flag: on Linux it runs in a signal
// handler. Windows ends the program some 5 s after it said that the console closes or
// the user signs out, sooner when main returns.
// `unsaved`: for the screen Windows shows when the node holds up a shutdown, what it
// still has to save; empty: nothing. Asked on Windows only, from another thread.
void ListenForEnd(void (*end)(), std::string (*unsaved)());

}  // namespace cyxwiz::servernode::core
