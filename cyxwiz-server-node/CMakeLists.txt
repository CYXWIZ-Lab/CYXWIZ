cmake_minimum_required(VERSION 3.20)

project(cyxwiz-server-node)

# ========== Options ==========
option(CYXWIZ_BUILD_GUI "Build GUI mode (ImGui-based)" ON)
option(CYXWIZ_BUILD_TUI "Build TUI mode (FTXUI-based)" ON)
option(CYXWIZ_BUILD_DAEMON "Build server daemon" ON)
option(CYXWIZ_BUILD_GUI_CLIENT "Build GUI/TUI client" ON)

# ========== Required Packages ==========
find_package(fmt CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(gRPC CONFIG REQUIRED)
find_package(Protobuf CONFIG REQUIRED)
find_package(Threads REQUIRED)
find_package(httplib CONFIG REQUIRED)
find_package(yaml-cpp CONFIG REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(jwt-cpp CONFIG REQUIRED)

# ArrayFire (and CYXWIZ_HAS_ARRAYFIRE) comes with cyxwiz-backend, which requires it.

# ========== GUI Dependencies (Conditional) ==========
if(CYXWIZ_BUILD_GUI)
    find_package(imgui CONFIG REQUIRED)
    find_package(glfw3 CONFIG REQUIRED)
    find_package(glad CONFIG REQUIRED)
    find_package(Stb REQUIRED)
    find_package(OpenGL REQUIRED)
    # Settings > Network: Browse for the server's CA
    find_package(nfd CONFIG REQUIRED)
    message(STATUS "GUI mode enabled - ImGui dependencies found")
endif()

# ========== TUI Dependencies (Conditional) ==========
if(CYXWIZ_BUILD_TUI)
    find_package(ftxui CONFIG REQUIRED)
    message(STATUS "TUI mode enabled - FTXUI found")
endif()

# ========== Shared training core (TOFIX118 P2) ==========
# Jobs train with the Engine's graph loader, compiler, preparation and
# executor (cyxwiz-training-core); defined once for both hosts.
include(${CMAKE_SOURCE_DIR}/cmake/CyxWizTrainingCore.cmake)

# ========== Shared Core Sources (Used by both daemon and client) ==========
set(SHARED_CORE_SOURCES
    src/core/secret_file.cpp
    src/core/backend_manager.cpp
    src/core/config_manager.cpp
    src/core/card_use.cpp
    src/core/metrics_collector.cpp
    src/core/node_options.cpp
    src/auth/account_service.cpp
)

# Every target that compiles SHARED_CORE_SOURCES links these: on macOS the
# metrics collector reads GPU use through IOKit. stay_awake.cpp needs them too, and
# on Linux the functions that open a library.
set(SHARED_CORE_PLATFORM_LIBS ${CMAKE_DL_LIBS})
if(APPLE)
    find_library(COREFOUNDATION_LIBRARY CoreFoundation REQUIRED)
    find_library(IOKIT_LIBRARY IOKit REQUIRED)
    set(SHARED_CORE_PLATFORM_LIBS ${COREFOUNDATION_LIBRARY} ${IOKIT_LIBRARY})
endif()

# ========== IPC Sources ==========
# Daemon service (server-side) - only for daemon
set(IPC_SERVER_SOURCES
    src/core/node_devices.cpp
    src/core/own_work.cpp
    src/core/processor.cpp
    src/core/sign_in_presentation.cpp
    src/device_check.cpp
    ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/core/child_process.cpp
    src/core/stay_awake.cpp
    src/ipc/daemon_service.cpp
    src/ipc/job_messages.cpp
    src/machine_account.cpp
)

# Daemon client (client-side) - only for GUI
set(IPC_CLIENT_SOURCES
    src/core/node_jobs.cpp
    src/core/node_questions.cpp
    src/core/node_status.cpp
    src/ipc/daemon_client.cpp
    src/ipc/job_messages.cpp
)

# ========== The commands (cyxwiz-node) ==========
set(NODE_COMMAND_SOURCES
    src/cli/node_commands.cpp
    src/core/config_manager.cpp
    src/core/model_words.cpp
    src/core/node_jobs.cpp
    src/core/node_questions.cpp
    src/core/node_status.cpp
    src/core/node_words.cpp
    src/core/secret_file.cpp
    src/core/start_by_hand.cpp
    src/core/start_with_computer.cpp
    src/ipc/job_messages.cpp
    ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/core/child_process.cpp
)

# ========== Models for the owner's own programs ==========
set(SERVING_SOURCES
    src/deployment_manager.cpp
    src/model_loader.cpp
    src/model_loader_cyxwiz.cpp
    src/model_tensors.cpp
    src/core/lent_devices.cpp
    src/core/lent_memory.cpp
    src/core/node_memory.cpp
)
# The ports through which they are asked
set(MODEL_SERVICE_SOURCES
    src/deployment_handler.cpp
    src/http/openai_api_server.cpp
    src/inference_handler.cpp
    src/model_services.cpp
)

# ========== Daemon-Specific Sources ==========
set(DAEMON_SOURCES
    ${SERVING_SOURCES}
    ${MODEL_SERVICE_SOURCES}
    src/daemon_main.cpp
    src/node_data_dir.cpp
    src/core/closed_in.cpp
    src/core/end_requests.cpp
    src/core/folder_use.cpp
    src/core/node_log.cpp
    src/core/start_with_computer.cpp
    src/core/node_jobs.cpp
    src/core/node_status.cpp
    src/core/node_words.cpp
    src/node_client.cpp
    src/job_execution_service.cpp
    src/job_executor.cpp
    src/job_program.cpp
    src/remote_dataset_fetcher.cpp
    src/cloud_dataset_fetcher.cpp
    src/group_worker.cpp
    src/stage_link.cpp
    src/node_doctor.cpp
    src/device_verification.cpp
    ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/core/route_qualification_service.cpp
    # API layer
    src/api/rate_limiter.cpp
    # P2P Authentication
    src/auth/p2p_jwt_validator.cpp
)
if(WIN32)
    list(APPEND DAEMON_SOURCES src/core/node_icon.cpp src/core/node_questions.cpp src/core/one_window.cpp)
endif()

# ========== GUI Client Sources ==========
set(GUI_CLIENT_SOURCES
    src/gui_main.cpp
)

# ========== GUI Source Files (Conditional) ==========
set(GUI_SOURCES "")
if(CYXWIZ_BUILD_GUI)
    set(GUI_SOURCES
        src/core/model_words.cpp
        src/core/node_window_presentation.cpp
        src/core/node_words.cpp
        src/core/sign_in_presentation.cpp
        src/core/window_settings.cpp
        src/ipc/node_watch.cpp
        src/gui/server_main_window.cpp
        src/gui/overview_page.cpp
        src/gui/sign_in_page.cpp
        src/gui/job_views.cpp
        src/gui/log_lines.cpp
        src/gui/look.cpp
        src/gui/panels/allocation_panel.cpp
        src/gui/panels/hardware_panel.cpp
        src/gui/panels/job_monitor_panel.cpp
        src/gui/panels/logs_panel.cpp
        src/gui/panels/models_panel.cpp
        src/gui/panels/settings_panel.cpp
        src/gui/panels/settings_network.cpp
        src/gui/server_probe.cpp
        src/gui/settings_edit.cpp
        src/gui/server_address_widgets.cpp
    )
    # The Engine's look: its theme, tokens, buttons and dialogs. The theme also colours
    # the node editor, so that one is here too.
    list(APPEND GUI_SOURCES
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/core/appearance_options.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/core/child_process.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/core/executable_directory.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/gui/dock_style.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/gui/theme.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/gui/theme_dock.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/gui/theme_nodes.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/gui/theme_presets.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/gui/ui_buttons.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/gui/ui_platform.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/gui/ui_tokens.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/gui/ui_widgets.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/external/imnodes/imnodes.cpp
    )
    # So far the pages, which test_window_pages draws without a screen
    set(WINDOW_PAGE_SOURCES ${GUI_SOURCES})
    list(APPEND GUI_SOURCES
        src/core/start_by_hand.cpp
        src/core/start_with_computer.cpp
        src/gui/server_application.cpp
        src/gui/texture.cpp
        src/gui/window_frame.cpp
        src/gui/ui_watchdog.cpp
    )
    if(WIN32)
        list(APPEND GUI_SOURCES src/core/one_window.cpp)
    endif()
endif()

# ========== TUI Source Files (Conditional) ==========
set(TUI_SOURCES "")
if(CYXWIZ_BUILD_TUI)
    set(TUI_SOURCES
        src/tui/tui_application.cpp
    )
endif()

# ========================================
# TARGET 1: cyxwiz-server-daemon (Headless Service)
# ========================================
if(CYXWIZ_BUILD_DAEMON)
    add_executable(cyxwiz-server-daemon
        ${DAEMON_SOURCES}
        ${SHARED_CORE_SOURCES}
        ${IPC_SERVER_SOURCES}
    )

    target_include_directories(cyxwiz-server-daemon PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/../cyxwiz-protocol
    )

    # cpp-httplib is header-only: every file that includes it must agree on TLS
    # support, or the program holds two layouts of the same class (TOFIX136).
    target_compile_definitions(cyxwiz-server-daemon PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)
    target_link_libraries(cyxwiz-server-daemon PRIVATE
        cyxwiz-training-core
        fmt::fmt
        spdlog::spdlog
        nlohmann_json::nlohmann_json
        cyxwiz-backend
        cyxwiz-protocol
        gRPC::grpc++
        gRPC::grpc++_reflection
        protobuf::libprotobuf
        Threads::Threads
        httplib::httplib
        yaml-cpp::yaml-cpp
        OpenSSL::SSL
        OpenSSL::Crypto
        jwt-cpp::jwt-cpp
    )

    # Platform-specific libraries for daemon
    if(WIN32)
        cyxwiz_windows_resources(cyxwiz-server-daemon DESCRIPTION "CyxWiz Server Node" ICON)  # also at the clock
        target_link_libraries(cyxwiz-server-daemon PRIVATE ws2_32 pdh iphlpapi)
        target_compile_definitions(cyxwiz-server-daemon PRIVATE
            NOMINMAX
            WIN32_LEAN_AND_MEAN
            NOGDI
            PROTOBUF_USE_DLLS
            GOOGLE_PROTOBUF_NO_THREADLOCAL
        )
    elseif(APPLE)
        target_link_libraries(cyxwiz-server-daemon PRIVATE util pthread ${SHARED_CORE_PLATFORM_LIBS})
    else()
        target_link_libraries(cyxwiz-server-daemon PRIVATE util pthread ${SHARED_CORE_PLATFORM_LIBS})
    endif()

    # ONNX Runtime linkage
    # onnxruntime::onnxruntime target is created by root CMakeLists.txt (via FindONNXRuntime.cmake)
    # Works on Windows (vcpkg onnxruntime-gpu), Linux (vcpkg onnxruntime), macOS (vcpkg/brew)
    if(CYXWIZ_HAS_ONNX)
        target_link_libraries(cyxwiz-server-daemon PRIVATE onnxruntime::onnxruntime)
        target_compile_definitions(cyxwiz-server-daemon PRIVATE CYXWIZ_HAS_ONNX)
        message(STATUS "Server daemon: ONNX Runtime support enabled")
    endif()

    # llama.cpp linkage for GGUF model support
    # 'llama' target is created by vcpkg llama-cpp package or FindLlamaCpp.cmake
    if(CYXWIZ_HAS_GGUF)
        target_link_libraries(cyxwiz-server-daemon PRIVATE llama)
        target_compile_definitions(cyxwiz-server-daemon PRIVATE CYXWIZ_HAS_GGUF)
        message(STATUS "Server daemon: GGUF/llama.cpp support enabled")
    endif()

    # LibTorch linkage for PyTorch/TorchScript model support
    # 'Torch::Torch' target is created by TorchConfig.cmake or FindTorch.cmake
    if(CYXWIZ_HAS_PYTORCH)
        target_link_libraries(cyxwiz-server-daemon PRIVATE ${TORCH_LIBRARIES})
        target_include_directories(cyxwiz-server-daemon PRIVATE ${TORCH_INCLUDE_DIRS})
        target_compile_definitions(cyxwiz-server-daemon PRIVATE CYXWIZ_HAS_PYTORCH)
        message(STATUS "Server daemon: PyTorch/LibTorch support enabled")
    endif()

    # Mark as daemon build (for conditional includes in shared code)

    target_compile_features(cyxwiz-server-daemon PRIVATE cxx_std_20)

    if(MSVC)
        target_compile_options(cyxwiz-server-daemon PRIVATE /W4)
    else()
        target_compile_options(cyxwiz-server-daemon PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    install(TARGETS cyxwiz-server-daemon RUNTIME DESTINATION bin)
    message(STATUS "Building cyxwiz-server-daemon (headless service)")

    # What the daemon starts for each training job: it trains that one, without a window,
    # a console or a port. The Task Manager lists it by its description.
    add_executable(cyxwiz-node-job WIN32 src/node_job_main.cpp)
    target_include_directories(cyxwiz-node-job PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(cyxwiz-node-job PRIVATE cyxwiz-training-core cyxwiz-backend cyxwiz-protocol
        protobuf::libprotobuf nlohmann_json::nlohmann_json spdlog::spdlog fmt::fmt Threads::Threads)
    if(WIN32)
        cyxwiz_windows_resources(cyxwiz-node-job DESCRIPTION "CyxWiz Server Node (training job)" ICON)
        target_compile_definitions(cyxwiz-node-job PRIVATE
            NOMINMAX WIN32_LEAN_AND_MEAN NOGDI PROTOBUF_USE_DLLS GOOGLE_PROTOBUF_NO_THREADLOCAL)
    endif()
    target_compile_features(cyxwiz-node-job PRIVATE cxx_std_20)
    add_dependencies(cyxwiz-server-daemon cyxwiz-node-job)  # without it no job trains
    if(MSVC)
        target_compile_options(cyxwiz-node-job PRIVATE /W4)
        target_link_options(cyxwiz-node-job PRIVATE /ENTRY:mainCRTStartup)
    else()
        target_compile_options(cyxwiz-node-job PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    install(TARGETS cyxwiz-node-job RUNTIME DESTINATION bin)

    # Its commands for a terminal and for scripts: a small program that asks the
    # daemon, without the compute libraries
    add_executable(cyxwiz-node src/cli/node_main.cpp ${NODE_COMMAND_SOURCES}
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/core/executable_directory.cpp)
    target_include_directories(cyxwiz-node PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src)
    target_link_libraries(cyxwiz-node PRIVATE cyxwiz-protocol gRPC::grpc++ protobuf::libprotobuf
        nlohmann_json::nlohmann_json spdlog::spdlog yaml-cpp::yaml-cpp Threads::Threads)
    if(WIN32)
        target_compile_definitions(cyxwiz-node PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN PROTOBUF_USE_DLLS)
    endif()
    target_compile_features(cyxwiz-node PRIVATE cxx_std_20)
    if(MSVC)
        target_compile_options(cyxwiz-node PRIVATE /W4)
    else()
        target_compile_options(cyxwiz-node PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    install(TARGETS cyxwiz-node RUNTIME DESTINATION bin)

    # What Windows starts at the sign-in: the node, without a console window. The
    # Task Manager lists it by its description.
    if(WIN32)
        add_executable(cyxwiz-node-starter WIN32 src/node_starter.cpp src/core/start_with_computer.cpp
            ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/core/child_process.cpp)
        cyxwiz_windows_resources(cyxwiz-node-starter DESCRIPTION "CyxWiz Server Node" ICON)
        target_include_directories(cyxwiz-node-starter PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src)
        target_compile_definitions(cyxwiz-node-starter PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
        target_compile_features(cyxwiz-node-starter PRIVATE cxx_std_20)
        if(MSVC)
            target_compile_options(cyxwiz-node-starter PRIVATE /W4)
        endif()
        install(TARGETS cyxwiz-node-starter RUNTIME DESTINATION bin)
    endif()
endif()

# ========================================
# TARGET 2: cyxwiz-server-gui (GUI/TUI Client)
# ========================================
if(CYXWIZ_BUILD_GUI_CLIENT AND (CYXWIZ_BUILD_GUI OR CYXWIZ_BUILD_TUI))
    add_executable(cyxwiz-server-gui
        ${GUI_CLIENT_SOURCES}
        ${SHARED_CORE_SOURCES}
        ${IPC_CLIENT_SOURCES}
        ${GUI_SOURCES}
        ${TUI_SOURCES}
    )

    target_include_directories(cyxwiz-server-gui PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/../cyxwiz-protocol
        ${CMAKE_CURRENT_SOURCE_DIR}/../cyxwiz-engine/external/imnodes
        ${CMAKE_CURRENT_SOURCE_DIR}/../cyxwiz-engine/src
    )

    if(CYXWIZ_BUILD_GUI)
        target_include_directories(cyxwiz-server-gui PRIVATE ${Stb_INCLUDE_DIR})
    endif()

    # Core libraries
    # cpp-httplib is header-only: every file that includes it must agree on TLS
    # support, or the program holds two layouts of the same class (TOFIX136).
    target_compile_definitions(cyxwiz-server-gui PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)
    # Symbols beside the Release executable, so the UI watchdog names the
    # function a hang sits in (TOFIX139); no effect on code generation.
    if(MSVC)
        target_compile_options(cyxwiz-server-gui PRIVATE /Zi)
        target_link_options(cyxwiz-server-gui PRIVATE /DEBUG)
    endif()
    target_link_libraries(cyxwiz-server-gui PRIVATE
        fmt::fmt
        spdlog::spdlog
        nlohmann_json::nlohmann_json
        cyxwiz-backend
        cyxwiz-protocol
        gRPC::grpc++
        protobuf::libprotobuf
        Threads::Threads
        yaml-cpp::yaml-cpp
        httplib::httplib
    )

    # GUI Libraries (Conditional)
    if(CYXWIZ_BUILD_GUI)
        target_link_libraries(cyxwiz-server-gui PRIVATE
            imgui::imgui
            glfw
            glad::glad
            OpenGL::GL
            nfd::nfd
        )
        target_compile_definitions(cyxwiz-server-gui PRIVATE CYXWIZ_HAS_GUI)
    endif()

    # TUI Libraries (Conditional)
    if(CYXWIZ_BUILD_TUI)
        target_link_libraries(cyxwiz-server-gui PRIVATE
            ftxui::screen
            ftxui::dom
            ftxui::component
        )
        target_compile_definitions(cyxwiz-server-gui PRIVATE CYXWIZ_HAS_TUI)
    endif()

    # Platform-specific libraries for GUI client
    if(WIN32)
        target_link_libraries(cyxwiz-server-gui PRIVATE ws2_32 pdh iphlpapi)
        target_compile_definitions(cyxwiz-server-gui PRIVATE
            NOMINMAX
            WIN32_LEAN_AND_MEAN
            # Note: Don't use NOGDI here - GUI needs GDI types for dwmapi
            GOOGLE_PROTOBUF_NO_THREADLOCAL
        )
    else()
        target_link_libraries(cyxwiz-server-gui PRIVATE pthread ${SHARED_CORE_PLATFORM_LIBS})
    endif()

    # ONNX Runtime linkage
    # onnxruntime::onnxruntime target created by root CMakeLists.txt
    if(CYXWIZ_HAS_ONNX)
        target_link_libraries(cyxwiz-server-gui PRIVATE onnxruntime::onnxruntime)
        target_compile_definitions(cyxwiz-server-gui PRIVATE CYXWIZ_HAS_ONNX)
        message(STATUS "Server GUI: ONNX Runtime support enabled")
    endif()

    # llama.cpp linkage for GGUF model support
    if(CYXWIZ_HAS_GGUF)
        target_link_libraries(cyxwiz-server-gui PRIVATE llama)
        target_compile_definitions(cyxwiz-server-gui PRIVATE CYXWIZ_HAS_GGUF)
        message(STATUS "Server GUI: GGUF/llama.cpp support enabled")
    endif()

    # LibTorch linkage for PyTorch/TorchScript model support
    if(CYXWIZ_HAS_PYTORCH)
        target_link_libraries(cyxwiz-server-gui PRIVATE ${TORCH_LIBRARIES})
        target_include_directories(cyxwiz-server-gui PRIVATE ${TORCH_INCLUDE_DIRS})
        target_compile_definitions(cyxwiz-server-gui PRIVATE CYXWIZ_HAS_PYTORCH)
        message(STATUS "Server GUI: PyTorch/LibTorch support enabled")
    endif()

    target_compile_features(cyxwiz-server-gui PRIVATE cxx_std_20)

    if(MSVC)
        target_compile_options(cyxwiz-server-gui PRIVATE /W4)
    else()
        target_compile_options(cyxwiz-server-gui PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    install(TARGETS cyxwiz-server-gui RUNTIME DESTINATION bin)

    # The GUI's logo and fonts beside it, where FindResourceFile looks first:
    # a node-only build has no Engine resources folder to borrow from. The
    # fonts are the same as the Engine's, so a shared bin folder is fine.
    set(_node_gui_images "${CMAKE_CURRENT_SOURCE_DIR}/resources/node_mark.png")
    set(_node_gui_fonts
        "${CMAKE_CURRENT_SOURCE_DIR}/resources/fonts/Inter-Regular.ttf"
        "${CMAKE_CURRENT_SOURCE_DIR}/resources/fonts/Inter-Medium.ttf"
        "${CMAKE_CURRENT_SOURCE_DIR}/resources/fonts/JetBrainsMono-Regular.ttf"
        "${CMAKE_CURRENT_SOURCE_DIR}/resources/fonts/fa-solid-900.ttf")
    add_custom_command(TARGET cyxwiz-server-gui POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:cyxwiz-server-gui>/resources/fonts"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_node_gui_images}
                "$<TARGET_FILE_DIR:cyxwiz-server-gui>/resources"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_node_gui_fonts}
                "$<TARGET_FILE_DIR:cyxwiz-server-gui>/resources/fonts"
        COMMENT "Staging the server node GUI's logo and fonts"
        VERBATIM)
    install(FILES ${_node_gui_images} DESTINATION bin/resources)
    install(FILES ${_node_gui_fonts} DESTINATION bin/resources/fonts)

    message(STATUS "Building cyxwiz-server-gui (GUI/TUI client)")
endif()

# ========== Tests ==========
if(CYXWIZ_BUILD_TESTS)
    find_package(Catch2 CONFIG REQUIRED)
    enable_testing()

    # P2P Service Tests
    add_executable(test_job_execution_service
        tests/test_job_execution_service.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/network/dataset_file_server.cpp
        src/core/closed_in.cpp
        src/core/folder_use.cpp
        src/core/lent_devices.cpp
        src/core/lent_memory.cpp
        src/core/node_jobs.cpp
        src/core/node_words.cpp
        src/job_execution_service.cpp
        src/job_executor.cpp
        src/job_program.cpp
        src/node_data_dir.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/core/child_process.cpp
        src/remote_dataset_fetcher.cpp
    src/cloud_dataset_fetcher.cpp
        src/core/node_status.cpp
        src/core/node_memory.cpp
        src/node_client.cpp
        src/node_doctor.cpp
        src/auth/p2p_jwt_validator.cpp
        ${SHARED_CORE_SOURCES}
    )

    target_include_directories(test_job_execution_service PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/../cyxwiz-protocol
    )

    # cpp-httplib is header-only: every file that includes it must agree on TLS
    # support, or the program holds two layouts of the same class (TOFIX136).
    target_compile_definitions(test_job_execution_service PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)
    target_link_libraries(test_job_execution_service PRIVATE
        cyxwiz-training-core
        Catch2::Catch2
        Catch2::Catch2WithMain
        fmt::fmt
        spdlog::spdlog
        nlohmann_json::nlohmann_json
        cyxwiz-backend
        cyxwiz-protocol
        gRPC::grpc++
        protobuf::libprotobuf
        Threads::Threads
        yaml-cpp::yaml-cpp
        jwt-cpp::jwt-cpp
        httplib::httplib
        ${SHARED_CORE_PLATFORM_LIBS}
    )

    target_compile_definitions(test_job_execution_service PRIVATE
        CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}"
        CYXWIZ_NODE_JOB="$<TARGET_FILE:cyxwiz-node-job>"
        CYXWIZ_MISBEHAVING_NODE_JOB="$<TARGET_FILE:misbehaving-node-job>"
        CYXWIZ_THIS_TEST="$<TARGET_FILE:test_job_execution_service>"
    )
    add_dependencies(test_job_execution_service cyxwiz-node-job misbehaving-node-job)

    # In the place of cyxwiz-node-job: one that does what no honest one does
    add_executable(misbehaving-node-job tests/misbehaving_node_job.cpp)
    target_include_directories(misbehaving-node-job PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/../cyxwiz-engine/src)
    target_link_libraries(misbehaving-node-job PRIVATE cyxwiz-protocol protobuf::libprotobuf)
    target_compile_features(misbehaving-node-job PRIVATE cxx_std_20)
    if(WIN32)
        target_compile_definitions(misbehaving-node-job PRIVATE
            NOMINMAX WIN32_LEAN_AND_MEAN NOGDI PROTOBUF_USE_DLLS GOOGLE_PROTOBUF_NO_THREADLOCAL)
    endif()

    if(WIN32)
        target_compile_definitions(test_job_execution_service PRIVATE
            NOMINMAX
            WIN32_LEAN_AND_MEAN
            NOGDI
            PROTOBUF_USE_DLLS
            GOOGLE_PROTOBUF_NO_THREADLOCAL
        )
    endif()

    # A node's part in a training group (TOFIX166): a scripted coordinator in-process
    add_executable(test_group_worker
        tests/test_group_worker.cpp
        tests/test_group_worker_pieces.cpp
        tests/test_stage_link.cpp
        src/core/lent_devices.cpp
        src/core/node_jobs.cpp
        src/group_worker.cpp
        src/stage_link.cpp
        src/cloud_dataset_fetcher.cpp
    )
    target_include_directories(test_group_worker PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/../cyxwiz-protocol
    )
    target_link_libraries(test_group_worker PRIVATE
        cyxwiz-training-core
        Catch2::Catch2
        Catch2::Catch2WithMain
        fmt::fmt
        spdlog::spdlog
        nlohmann_json::nlohmann_json
        cyxwiz-backend
        cyxwiz-protocol
        gRPC::grpc++
        protobuf::libprotobuf
        Threads::Threads
    )
    target_compile_definitions(test_group_worker PRIVATE CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
    if(WIN32)
        target_compile_definitions(test_group_worker PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN NOGDI
            PROTOBUF_USE_DLLS GOOGLE_PROTOBUF_NO_THREADLOCAL)
    endif()
    add_test(NAME test_group_worker COMMAND test_group_worker)

    # A group worker without the rest of the daemon, for a whole group on one machine
    add_executable(group_worker_tool
        tests/group_worker_tool.cpp
        src/core/lent_devices.cpp
        src/core/node_jobs.cpp
        src/group_worker.cpp
        src/stage_link.cpp
        src/cloud_dataset_fetcher.cpp
        src/core/secret_file.cpp
    )
    target_include_directories(group_worker_tool PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/../cyxwiz-protocol
    )
    target_link_libraries(group_worker_tool PRIVATE
        cyxwiz-training-core
        fmt::fmt
        spdlog::spdlog
        nlohmann_json::nlohmann_json
        cyxwiz-backend
        cyxwiz-protocol
        gRPC::grpc++
        protobuf::libprotobuf
        Threads::Threads
    )
    if(WIN32)
        target_compile_definitions(group_worker_tool PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN NOGDI
            PROTOBUF_USE_DLLS GOOGLE_PROTOBUF_NO_THREADLOCAL)
    endif()

    # A node pulls a dataset file from CyxCloud (TOFIX164): fake gateway in-process
    add_executable(test_cloud_dataset_fetcher
        tests/test_cloud_dataset_fetcher.cpp
        src/cloud_dataset_fetcher.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/core/sha256_digest.cpp
    )
    target_include_directories(test_cloud_dataset_fetcher PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/../cyxwiz-protocol
        ${CMAKE_CURRENT_SOURCE_DIR}/../cyxwiz-engine/src
    )
    target_link_libraries(test_cloud_dataset_fetcher PRIVATE
        Catch2::Catch2
        Catch2::Catch2WithMain
        spdlog::spdlog
        cyxwiz-protocol
        gRPC::grpc++
        protobuf::libprotobuf
        OpenSSL::Crypto
        Threads::Threads
    )
    target_compile_features(test_cloud_dataset_fetcher PRIVATE cxx_std_17)
    if(WIN32)
        target_compile_definitions(test_cloud_dataset_fetcher PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN NOGDI
            PROTOBUF_USE_DLLS GOOGLE_PROTOBUF_NO_THREADLOCAL)
    endif()
    add_test(NAME test_cloud_dataset_fetcher COMMAND test_cloud_dataset_fetcher)

    # Sign-in screen words and states (TOFIX139): pure presentation model
    add_executable(test_sign_in_presentation
        tests/test_sign_in_presentation.cpp
        src/core/sign_in_presentation.cpp
    )
    target_include_directories(test_sign_in_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_sign_in_presentation PRIVATE cyxwiz-protocol Catch2::Catch2 Catch2::Catch2WithMain)
    target_compile_features(test_sign_in_presentation PRIVATE cxx_std_17)
    add_test(NAME test_sign_in_presentation COMMAND test_sign_in_presentation)

    # What the owner lends decides which path a job trains on, and how much memory it may need
    add_executable(test_lent_devices tests/test_lent_devices.cpp src/core/lent_devices.cpp)
    target_include_directories(test_lent_devices PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_lent_devices PRIVATE cyxwiz-training-core cyxwiz-backend Catch2::Catch2 Catch2::Catch2WithMain)
    add_test(NAME test_lent_devices COMMAND test_lent_devices)

    # The node's list of jobs: where each one is, why it ended, and its file
    add_executable(test_node_jobs tests/test_node_jobs.cpp src/core/node_jobs.cpp src/ipc/job_messages.cpp)
    target_include_directories(test_node_jobs PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_node_jobs PRIVATE cyxwiz-protocol nlohmann_json::nlohmann_json spdlog::spdlog
        Catch2::Catch2 Catch2::Catch2WithMain)
    target_compile_features(test_node_jobs PRIVATE cxx_std_20)
    add_test(NAME test_node_jobs COMMAND test_node_jobs)

    # How the node says it is doing
    add_executable(test_node_status tests/test_node_status.cpp src/core/node_status.cpp)
    target_include_directories(test_node_status PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_node_status PRIVATE Catch2::Catch2 Catch2::Catch2WithMain)
    target_compile_features(test_node_status PRIVATE cxx_std_20)
    add_test(NAME test_node_status COMMAND test_node_status)

    # Whether the owner's own programs keep the lent card busy
    add_executable(test_own_work tests/test_own_work.cpp src/core/card_use.cpp src/core/own_work.cpp)
    target_include_directories(test_own_work PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_own_work PRIVATE Catch2::Catch2 Catch2::Catch2WithMain)
    target_compile_features(test_own_work PRIVATE cxx_std_20)
    if(WIN32)
        target_compile_definitions(test_own_work PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
    add_test(NAME test_own_work COMMAND test_own_work)

    # What the node's window shows, state by state, made of the node's answers
    add_executable(test_node_window_presentation
        tests/test_node_window_presentation.cpp
        src/core/model_words.cpp
        src/core/node_jobs.cpp
        src/core/node_questions.cpp
        src/core/node_status.cpp
        src/core/node_window_presentation.cpp
        src/core/node_words.cpp
        src/ipc/job_messages.cpp
    )
    target_include_directories(test_node_window_presentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_node_window_presentation PRIVATE cyxwiz-protocol nlohmann_json::nlohmann_json
        spdlog::spdlog Catch2::Catch2 Catch2::Catch2WithMain)
    target_compile_features(test_node_window_presentation PRIVATE cxx_std_20)
    add_test(NAME test_node_window_presentation COMMAND test_node_window_presentation)

    # How the window asks its node, against a node that answers what the test says
    add_executable(test_node_watch
        tests/test_node_watch.cpp
        src/core/model_words.cpp
        src/core/node_jobs.cpp
        src/core/node_status.cpp
        src/core/node_window_presentation.cpp
        src/core/node_words.cpp
        src/ipc/job_messages.cpp
        src/ipc/node_watch.cpp
    )
    target_include_directories(test_node_watch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_node_watch PRIVATE cyxwiz-protocol gRPC::grpc++ protobuf::libprotobuf
        nlohmann_json::nlohmann_json spdlog::spdlog Threads::Threads Catch2::Catch2 Catch2::Catch2WithMain)
    if(WIN32)
        target_compile_definitions(test_node_watch PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN PROTOBUF_USE_DLLS)
    endif()
    target_compile_features(test_node_watch PRIVATE cxx_std_20)
    add_test(NAME test_node_watch COMMAND test_node_watch)

    # The window's own pages, drawn without a screen
    if(CYXWIZ_BUILD_GUI AND CYXWIZ_BUILD_GUI_CLIENT)
        add_executable(test_window_pages
            tests/test_window_pages.cpp
            src/core/config_manager.cpp
            src/core/node_jobs.cpp
            src/core/node_options.cpp
            src/core/node_questions.cpp
            src/core/node_status.cpp
            src/core/secret_file.cpp
            src/ipc/job_messages.cpp
            ${WINDOW_PAGE_SOURCES}
        )
        target_include_directories(test_window_pages PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/src
            ${CMAKE_SOURCE_DIR}/cyxwiz-engine/external/imnodes
            ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src
        )
        target_link_libraries(test_window_pages PRIVATE cyxwiz-protocol gRPC::grpc++ protobuf::libprotobuf
            nlohmann_json::nlohmann_json spdlog::spdlog fmt::fmt httplib::httplib imgui::imgui nfd::nfd
            yaml-cpp::yaml-cpp Threads::Threads Catch2::Catch2 Catch2::Catch2WithMain)
        # The test reads the sources for the icons that they use
        list(TRANSFORM WINDOW_PAGE_SOURCES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/" REGEX "^src/")
        list(JOIN WINDOW_PAGE_SOURCES "|" WINDOW_PAGE_SOURCES)
        target_compile_definitions(test_window_pages PRIVATE
            CPPHTTPLIB_OPENSSL_SUPPORT
            CYXWIZ_NODE_RESOURCES="${CMAKE_CURRENT_SOURCE_DIR}/resources"
            CYXWIZ_ENGINE_SOURCES="${CMAKE_SOURCE_DIR}/cyxwiz-engine/src"
            CYXWIZ_WINDOW_SOURCES="${WINDOW_PAGE_SOURCES}")
        if(WIN32)
            target_compile_definitions(test_window_pages PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN PROTOBUF_USE_DLLS)
            target_link_libraries(test_window_pages PRIVATE ws2_32)
        endif()
        target_compile_features(test_window_pages PRIVATE cxx_std_20)
        add_test(NAME test_window_pages COMMAND test_window_pages)
    endif()

    # What the window remembers of its own
    add_executable(test_window_settings tests/test_window_settings.cpp src/core/window_settings.cpp)
    target_include_directories(test_window_settings PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_window_settings PRIVATE nlohmann_json::nlohmann_json Catch2::Catch2 Catch2::Catch2WithMain)
    target_compile_features(test_window_settings PRIVATE cxx_std_20)
    add_test(NAME test_window_settings COMMAND test_window_settings)

    # The commands against a node that answers what the test says
    add_executable(test_node_commands tests/test_node_commands.cpp ${NODE_COMMAND_SOURCES})
    target_include_directories(test_node_commands PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src)
    target_link_libraries(test_node_commands PRIVATE cyxwiz-protocol gRPC::grpc++ protobuf::libprotobuf
        nlohmann_json::nlohmann_json spdlog::spdlog yaml-cpp::yaml-cpp Threads::Threads
        Catch2::Catch2 Catch2::Catch2WithMain)
    if(WIN32)
        target_compile_definitions(test_node_commands PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN PROTOBUF_USE_DLLS)
    endif()
    target_compile_features(test_node_commands PRIVATE cxx_std_20)
    add_test(NAME test_node_commands COMMAND test_node_commands)

    # How the system starts the node by itself, and how the node hears that it has to end
    add_executable(test_start_with_computer tests/test_start_with_computer.cpp
        src/core/end_requests.cpp src/core/start_with_computer.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/core/child_process.cpp)
    target_include_directories(test_start_with_computer PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src)
    target_link_libraries(test_start_with_computer PRIVATE Threads::Threads Catch2::Catch2)
    target_compile_features(test_start_with_computer PRIVATE cxx_std_20)
    if(WIN32)
        target_compile_definitions(test_start_with_computer PRIVATE CYXWIZ_NODE_STARTER="$<TARGET_FILE:cyxwiz-node-starter>")
        add_dependencies(test_start_with_computer cyxwiz-node-starter)
    endif()
    add_test(NAME test_start_with_computer COMMAND test_start_with_computer)

    # Its icon at the clock of the taskbar, on a desktop of the test's own
    if(WIN32)
        add_executable(test_node_icon tests/test_node_icon.cpp
            src/core/end_requests.cpp src/core/node_icon.cpp src/core/node_status.cpp src/core/one_window.cpp)
        cyxwiz_windows_resources(test_node_icon DESCRIPTION "CyxWiz Server Node icon test" ICON)
        target_include_directories(test_node_icon PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
        target_compile_definitions(test_node_icon PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
        target_link_libraries(test_node_icon PRIVATE gRPC::grpc++ spdlog::spdlog Catch2::Catch2)
        target_compile_features(test_node_icon PRIVATE cxx_std_20)
        add_test(NAME test_node_icon COMMAND test_node_icon)
    endif()

    # That the computer does not go to sleep under a job
    add_executable(test_stay_awake tests/test_stay_awake.cpp src/core/stay_awake.cpp)
    target_include_directories(test_stay_awake PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_stay_awake PRIVATE Catch2::Catch2 Catch2::Catch2WithMain ${SHARED_CORE_PLATFORM_LIBS})
    if(WIN32)
        target_link_libraries(test_stay_awake PRIVATE PowrProf)
    endif()
    target_compile_features(test_stay_awake PRIVATE cxx_std_20)
    add_test(NAME test_stay_awake COMMAND test_stay_awake)

    # This machine's devices as their owner sees them, and their check
    add_executable(test_node_devices tests/test_node_devices.cpp
        src/core/node_devices.cpp src/core/processor.cpp src/core/lent_devices.cpp src/device_check.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/core/child_process.cpp)
    target_include_directories(test_node_devices PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_node_devices PRIVATE cyxwiz-training-core cyxwiz-backend spdlog::spdlog
        Catch2::Catch2 Catch2::Catch2WithMain)
    target_compile_features(test_node_devices PRIVATE cxx_std_20)
    add_test(NAME test_node_devices COMMAND test_node_devices)

    # What the daemon answers the window: its state, its jobs, a stop, a restart;
    # and `cyxwiz-node sign-in`, from the command to the accounts service
    add_executable(test_daemon_service
        tests/test_daemon_service.cpp
        tests/test_sign_in_with_code.cpp
        ${IPC_SERVER_SOURCES}
        ${NODE_COMMAND_SOURCES}
        src/ipc/daemon_client.cpp
        ${SERVING_SOURCES}
        src/core/node_log.cpp
        src/node_client.cpp
        ${SHARED_CORE_SOURCES}
    )
    target_include_directories(test_daemon_service PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(test_daemon_service PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)
    target_link_libraries(test_daemon_service PRIVATE cyxwiz-training-core cyxwiz-backend cyxwiz-protocol
        gRPC::grpc++ protobuf::libprotobuf fmt::fmt spdlog::spdlog nlohmann_json::nlohmann_json yaml-cpp::yaml-cpp
        jwt-cpp::jwt-cpp httplib::httplib Threads::Threads
        Catch2::Catch2 Catch2::Catch2WithMain ${SHARED_CORE_PLATFORM_LIBS})
    target_compile_features(test_daemon_service PRIVATE cxx_std_20)
    add_test(NAME test_daemon_service COMMAND test_daemon_service)

    # A daemon's gRPC ports are its own: a second daemon cannot share them
    add_executable(test_grpc_listen tests/test_grpc_listen.cpp)
    target_include_directories(test_grpc_listen PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_grpc_listen PRIVATE cyxwiz-protocol Catch2::Catch2 Catch2::Catch2WithMain)
    target_compile_features(test_grpc_listen PRIVATE cxx_std_17)
    add_test(NAME test_grpc_listen COMMAND test_grpc_listen)

    # Services that check no caller answer this machine only, unless told otherwise
    add_executable(test_node_open_ports tests/test_node_open_ports.cpp src/core/config_manager.cpp src/core/secret_file.cpp)
    target_include_directories(test_node_open_ports PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src)
    target_compile_definitions(test_node_open_ports PRIVATE
        CYXWIZ_NODE_CONFIG_DIR="${CMAKE_CURRENT_SOURCE_DIR}/resources/config")
    target_link_libraries(test_node_open_ports PRIVATE cyxwiz-protocol yaml-cpp::yaml-cpp spdlog::spdlog
        Catch2::Catch2 Catch2::Catch2WithMain)
    target_compile_features(test_node_open_ports PRIVATE cxx_std_20)
    add_test(NAME test_node_open_ports COMMAND test_node_open_ports)

    # Every setting of the node's file does what it says, and so does its log
    add_executable(test_node_settings tests/test_node_settings.cpp src/core/config_manager.cpp src/core/node_log.cpp
        src/core/node_options.cpp src/core/secret_file.cpp)
    target_include_directories(test_node_settings PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src)
    target_compile_definitions(test_node_settings PRIVATE CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
    target_link_libraries(test_node_settings PRIVATE cyxwiz-backend cyxwiz-protocol yaml-cpp::yaml-cpp spdlog::spdlog
        Catch2::Catch2 Catch2::Catch2WithMain)
    target_compile_features(test_node_settings PRIVATE cxx_std_20)
    add_test(NAME test_node_settings COMMAND test_node_settings)

    # Only whoever the central server gave a ticket gets in
    add_executable(test_p2p_tickets tests/test_p2p_tickets.cpp src/auth/p2p_jwt_validator.cpp)
    target_include_directories(test_p2p_tickets PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_p2p_tickets PRIVATE jwt-cpp::jwt-cpp nlohmann_json::nlohmann_json spdlog::spdlog
        OpenSSL::Crypto Catch2::Catch2 Catch2::Catch2WithMain)
    target_compile_features(test_p2p_tickets PRIVATE cxx_std_20)
    add_test(NAME test_p2p_tickets COMMAND test_p2p_tickets)

    # A secret is read from a file kept to its owner
    add_executable(test_secret_file tests/test_secret_file.cpp src/core/secret_file.cpp)
    target_include_directories(test_secret_file PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src)
    target_link_libraries(test_secret_file PRIVATE Catch2::Catch2 Catch2::Catch2WithMain)
    target_compile_features(test_secret_file PRIVATE cxx_std_20)
    add_test(NAME test_secret_file COMMAND test_secret_file)

    # What the node remembers over a restart
    add_executable(test_node_memory tests/test_node_memory.cpp src/core/node_memory.cpp src/core/secret_file.cpp)
    target_include_directories(test_node_memory PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src)
    target_link_libraries(test_node_memory PRIVATE nlohmann_json::nlohmann_json spdlog::spdlog Catch2::Catch2 Catch2::Catch2WithMain)
    target_compile_features(test_node_memory PRIVATE cxx_std_20)
    add_test(NAME test_node_memory COMMAND test_node_memory)

    # The GUI's daemon client reconnects after the daemon restarts
    add_executable(test_daemon_client_reconnect tests/test_daemon_client_reconnect.cpp ${IPC_CLIENT_SOURCES})
    target_include_directories(test_daemon_client_reconnect PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_daemon_client_reconnect PRIVATE cyxwiz-protocol nlohmann_json::nlohmann_json spdlog::spdlog Catch2::Catch2 Catch2::Catch2WithMain)
    target_compile_features(test_daemon_client_reconnect PRIVATE cxx_std_17)
    add_test(NAME test_daemon_client_reconnect COMMAND test_daemon_client_reconnect)

    # A node whose sign-in ran out goes on after its owner signs in again
    add_executable(test_node_sign_in
        tests/test_node_sign_in.cpp
        src/core/lent_devices.cpp
        src/core/node_jobs.cpp
        src/core/node_status.cpp
        src/core/node_memory.cpp
        src/node_client.cpp
        src/node_doctor.cpp
        ${SHARED_CORE_SOURCES}
    )
    target_include_directories(test_node_sign_in PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(test_node_sign_in PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)
    target_link_libraries(test_node_sign_in PRIVATE
        cyxwiz-training-core
        cyxwiz-backend
        cyxwiz-protocol
        Catch2::Catch2
        Catch2::Catch2WithMain
        spdlog::spdlog
        nlohmann_json::nlohmann_json
        gRPC::grpc++
        yaml-cpp::yaml-cpp
        jwt-cpp::jwt-cpp
        httplib::httplib
        ${SHARED_CORE_PLATFORM_LIBS}
    )
    if(WIN32)
        target_compile_definitions(test_node_sign_in PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN NOGDI)
    endif()
    add_test(NAME test_node_sign_in COMMAND test_node_sign_in)

    # The machine in its owner's account: it registers, renews the sign-in with
    # its own key, and is signed out when its owner removes it there
    add_executable(test_machine_account
        tests/test_machine_account.cpp
        src/core/lent_devices.cpp
        src/core/node_devices.cpp
        src/core/node_jobs.cpp
        src/core/node_status.cpp
        src/core/node_memory.cpp
        src/core/processor.cpp
        src/machine_account.cpp
        src/node_client.cpp
        src/node_doctor.cpp
        ${SHARED_CORE_SOURCES}
    )
    target_include_directories(test_machine_account PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(test_machine_account PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)
    target_link_libraries(test_machine_account PRIVATE
        cyxwiz-training-core
        cyxwiz-backend
        cyxwiz-protocol
        Catch2::Catch2
        Catch2::Catch2WithMain
        spdlog::spdlog
        nlohmann_json::nlohmann_json
        gRPC::grpc++
        yaml-cpp::yaml-cpp
        jwt-cpp::jwt-cpp
        httplib::httplib
        ${SHARED_CORE_PLATFORM_LIBS}
    )
    if(WIN32)
        target_compile_definitions(test_machine_account PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN NOGDI)
    endif()
    add_test(NAME test_machine_account COMMAND test_machine_account)

    # Admission and the job thread use the route the process chose, on any thread
    add_executable(test_node_job_route tests/test_node_job_route.cpp src/core/lent_devices.cpp)
    target_include_directories(test_node_job_route PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_node_job_route PRIVATE cyxwiz-training-core cyxwiz-backend Catch2::Catch2 Catch2::Catch2WithMain)
    add_test(NAME test_node_job_route COMMAND test_node_job_route)

    # Security Tests
    add_executable(test_security
        tests/test_security.cpp
        src/api/api_key_manager.cpp
        src/api/rate_limiter.cpp
    )

    # api_key_manager.cpp draws through the header-only cyxwiz/portable_random.h;
    # this test does not link cyxwiz-backend, so it names the headers itself.
    target_include_directories(test_security PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/cyxwiz-backend/include
    )

    # cpp-httplib is header-only: every file that includes it must agree on TLS
    # support, or the program holds two layouts of the same class (TOFIX136).
    target_compile_definitions(test_security PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)
    target_link_libraries(test_security PRIVATE
        Catch2::Catch2
        Catch2::Catch2WithMain
        fmt::fmt
        spdlog::spdlog
        nlohmann_json::nlohmann_json
        OpenSSL::SSL
        OpenSSL::Crypto
        httplib::httplib
        gRPC::grpc++
        Threads::Threads
    )

    if(WIN32)
        target_compile_definitions(test_security PRIVATE
            NOMINMAX
            WIN32_LEAN_AND_MEAN
            NOGDI
        )
    endif()

    # Models for the owner's own programs, from the Engine's file to the answer
    add_executable(test_served_models
        tests/test_served_models.cpp
        ${SERVING_SOURCES}
        ${MODEL_SERVICE_SOURCES}
        src/core/model_words.cpp
        src/core/node_jobs.cpp
        src/core/node_status.cpp
        src/core/processor.cpp
        src/core/node_words.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/core/child_process.cpp
        ${CMAKE_SOURCE_DIR}/cyxwiz-engine/src/core/model_exporter.cpp
        ${SHARED_CORE_SOURCES}
    )
    target_include_directories(test_served_models PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(test_served_models PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT CYXWIZ_SOURCE_ROOT="${CMAKE_SOURCE_DIR}")
    target_link_libraries(test_served_models PRIVATE cyxwiz-training-core cyxwiz-backend cyxwiz-protocol
        gRPC::grpc++ gRPC::grpc++_reflection protobuf::libprotobuf fmt::fmt spdlog::spdlog nlohmann_json::nlohmann_json
        yaml-cpp::yaml-cpp httplib::httplib OpenSSL::SSL OpenSSL::Crypto Threads::Threads
        Catch2::Catch2 Catch2::Catch2WithMain ${SHARED_CORE_PLATFORM_LIBS})
    if(CYXWIZ_HAS_ONNX)
        target_link_libraries(test_served_models PRIVATE onnxruntime::onnxruntime)
        target_compile_definitions(test_served_models PRIVATE CYXWIZ_HAS_ONNX)
    endif()
    if(CYXWIZ_HAS_GGUF)
        target_link_libraries(test_served_models PRIVATE llama)
        target_compile_definitions(test_served_models PRIVATE CYXWIZ_HAS_GGUF)
    endif()
    if(WIN32)
        target_compile_definitions(test_served_models PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN NOGDI PROTOBUF_USE_DLLS)
    endif()
    target_compile_features(test_served_models PRIVATE cxx_std_20)
    add_test(NAME test_served_models COMMAND test_served_models)

    # Register tests with CTest
    add_test(NAME P2PServiceTests COMMAND test_job_execution_service)
    set_tests_properties(P2PServiceTests PROPERTIES TIMEOUT 900)  # a stop that hangs must fail
    add_test(NAME SecurityTests COMMAND test_security)

    message(STATUS "Server Node P2P tests enabled")
    message(STATUS "Server Node Security tests enabled")
endif()

# Test executables of this folder obey the test device switch
# (cmake/CyxWizTestDeviceSwitch.cmake); a node built on its own has none.
if(COMMAND cyxwiz_test_device_switch_for_tests)
    cyxwiz_test_device_switch_for_tests()
endif()
