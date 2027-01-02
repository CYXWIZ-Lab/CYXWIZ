#pragma once

// Windows only: puts functions of the tests in the place of those a loaded library file calls, by its table of
// imported functions.

#if defined(_WIN32)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <cstring>
#include <vector>

// The table is as it was again when this ends.
class Imports {
public:
    explicit Imports(void* handle) {
        auto* const base = static_cast<unsigned char*>(handle);
        const auto* const dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
        const auto* const headers = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
        const IMAGE_DATA_DIRECTORY& directory = headers->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IMPORT];
        if (directory.VirtualAddress == 0) return;
        for (auto* library = reinterpret_cast<const IMAGE_IMPORT_DESCRIPTOR*>(base + directory.VirtualAddress); library->Name != 0; ++library) {
            const auto* names = reinterpret_cast<const IMAGE_THUNK_DATA*>(base + library->OriginalFirstThunk);
            auto* places = reinterpret_cast<IMAGE_THUNK_DATA*>(base + library->FirstThunk);
            for (; names->u1.AddressOfData != 0; ++names, ++places) {
                if (IMAGE_SNAP_BY_ORDINAL(names->u1.Ordinal)) continue;
                const auto* const import = reinterpret_cast<const IMAGE_IMPORT_BY_NAME*>(base + names->u1.AddressOfData);
                imports_.push_back({reinterpret_cast<const char*>(import->Name), reinterpret_cast<void**>(&places->u1.Function)});
            }
        }
    }
    ~Imports() {
        for (const Changed& changed : changed_) Write(changed.place, changed.before);
    }
    Imports(const Imports&) = delete;
    Imports& operator=(const Imports&) = delete;

    // `before` gets what was called until now. Nothing happens when the file does not call `name`.
    template <typename Function>
    void Point(const char* name, Function& before, Function to) {
        for (const Import& import : imports_) {
            if (std::strcmp(import.name, name) != 0) continue;
            before = reinterpret_cast<Function>(*import.place);
            changed_.push_back({import.place, *import.place});
            Write(import.place, reinterpret_cast<void*>(to));
        }
    }
    size_t Changes() const { return changed_.size(); }

private:
    struct Import {
        const char* name;
        void** place;
    };
    struct Changed {
        void** place;
        void* before;
    };

    static void Write(void** place, void* function) {
        DWORD access = 0;
        VirtualProtect(place, sizeof(void*), PAGE_READWRITE, &access);
        *place = function;
        VirtualProtect(place, sizeof(void*), access, &access);
    }

    std::vector<Import> imports_;
    std::vector<Changed> changed_;
};

#endif
