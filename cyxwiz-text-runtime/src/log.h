#pragma once

// Messages of the module and of the library underneath, given to the caller's
// log function.

#include "cyxwiz_text_runtime.h"

namespace cyxwiz::text_runtime {

enum class LogLevel { Detail = 0, Note = 1, Warning = 2, Error = 3 };

// `log` null: messages are dropped.
void SetLog(cyxwiz_text_runtime_log log, void* user);

void Log(LogLevel level, const char* text);

// Sends the library's messages, and its last words before it ends the program,
// to Log(). Called before anything else of the library.
void TakeLibraryMessages();

}  // namespace cyxwiz::text_runtime
