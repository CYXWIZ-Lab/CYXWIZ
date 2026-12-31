include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/CyxWizLibArchive.cmake")
if(NOT WIN32)
    find_package(httplib CONFIG REQUIRED)
endif()

add_library(cyxwiz-runtime-bootstrap STATIC
    atomic_file_publisher.cpp
    backend_pack_path.cpp
    backend_pack_state_service.cpp
    product_installation_receipt.cpp
    product_registration.cpp
    product_release_version.cpp
    product_removal_authorization.cpp
    product_removal_cleanup.cpp
    product_removal_finalizer.cpp
    product_removal_handoff.cpp
    product_removal_quarantine.cpp
    product_removal_request.cpp
    product_removal_transaction.cpp
    runtime_layout.cpp
    runtime_installation_inspection.cpp
    engine_runtime_ownership.cpp
    runtime_operation_lock.cpp
)
if(WIN32)
    target_sources(cyxwiz-runtime-bootstrap PRIVATE
        product_registration_windows.cpp
        product_removal_cleanup_windows.cpp
        product_removal_handoff_windows.cpp
        windows_dll_search.cpp
    )
else()
    target_sources(cyxwiz-runtime-bootstrap PRIVATE
        product_registration_posix.cpp
        product_removal_cleanup_posix.cpp
        product_removal_handoff_posix.cpp
    )
endif()
target_include_directories(cyxwiz-runtime-bootstrap PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(cyxwiz-runtime-bootstrap PUBLIC
    nlohmann_json::nlohmann_json
)
if(WIN32)
    target_link_libraries(cyxwiz-runtime-bootstrap PUBLIC
        advapi32 ole32 shell32
    )
endif()

add_library(cyxwiz-backend-pack-maintenance STATIC
    backend_pack_maintenance_request.cpp
    backend_pack_removal_target.cpp
    backend_pack_remover.cpp
)
target_include_directories(cyxwiz-backend-pack-maintenance PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(cyxwiz-backend-pack-maintenance PUBLIC
    cyxwiz-runtime-bootstrap
)

add_library(cyxwiz-backend-pack-service STATIC
    backend_pack_update_policy.cpp
    backend_pack_installed_metadata.cpp
    backend_pack_installed_files.cpp
    backend_pack_acquisition.cpp
    backend_pack_archive_extractor.cpp
    backend_pack_compatibility.cpp
    backend_pack_compatibility_names.cpp
    base_stable_tool_publisher.cpp
    base_repair_publication.cpp
    backend_pack_hash.cpp
    backend_pack_https_source.cpp
    github_release_redirect_policy.cpp
    backend_pack_installer.cpp
    backend_pack_lifecycle_service.cpp
    backend_pack_metadata_cache.cpp
    backend_pack_metadata_refresh.cpp
    backend_pack_metadata_verifier.cpp
    installer_bundle_verifier.cpp
    installer_setup_service.cpp
)
target_include_directories(cyxwiz-backend-pack-service PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(cyxwiz-backend-pack-service PRIVATE
    cyxwiz-backend-pack-maintenance
    cyxwiz-runtime-bootstrap
    LibArchive::LibArchive
    OpenSSL::Crypto
)
if(WIN32)
    target_link_libraries(cyxwiz-backend-pack-service PRIVATE winhttp)
else()
    target_link_libraries(cyxwiz-backend-pack-service PRIVATE
        httplib::httplib
        OpenSSL::SSL
    )
    if(APPLE)
        find_library(CYXWIZ_COREFOUNDATION_FRAMEWORK CoreFoundation REQUIRED)
        find_library(CYXWIZ_CFNETWORK_FRAMEWORK CFNetwork REQUIRED)
        target_link_libraries(cyxwiz-backend-pack-service PRIVATE
            "${CYXWIZ_COREFOUNDATION_FRAMEWORK}"
            "${CYXWIZ_CFNETWORK_FRAMEWORK}"
        )
    endif()
endif()

if(WIN32)
    set(_cyxwiz_runtime_bootstrapper_source main.cpp)
else()
    set(_cyxwiz_runtime_bootstrapper_source main_posix.cpp)
endif()
add_executable(cyxwiz-runtime-bootstrapper
    ${_cyxwiz_runtime_bootstrapper_source}
)
# Its icon is the one the Start Menu shortcuts show.
cyxwiz_windows_resources(cyxwiz-runtime-bootstrapper DESCRIPTION "CyxWiz" ICON)
if(MSVC)
    # The stable launcher lives in the install root, which carries no C++
    # runtime DLLs. Compile its closure directly with the static CRT (as the
    # finalizer does) so shortcuts work without the VC++ redistributable.
    get_target_property(_cyxwiz_bootstrap_sources cyxwiz-runtime-bootstrap SOURCES)
    get_target_property(_cyxwiz_maintenance_sources
        cyxwiz-backend-pack-maintenance SOURCES)
    target_sources(cyxwiz-runtime-bootstrapper PRIVATE
        ${_cyxwiz_bootstrap_sources} ${_cyxwiz_maintenance_sources})
    target_include_directories(cyxwiz-runtime-bootstrapper PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cyxwiz-runtime-bootstrapper PRIVATE
        nlohmann_json::nlohmann_json advapi32 ole32 shell32)
    set_property(TARGET cyxwiz-runtime-bootstrapper PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    unset(_cyxwiz_bootstrap_sources)
    unset(_cyxwiz_maintenance_sources)
else()
    target_link_libraries(cyxwiz-runtime-bootstrapper PRIVATE
        cyxwiz-backend-pack-maintenance
        cyxwiz-runtime-bootstrap
    )
endif()
set_target_properties(cyxwiz-runtime-bootstrapper PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
if(MSVC)
    # This stable launcher is user-facing only through the Engine/Installer
    # GUIs. Preserve wmain parsing while preventing a console flash.
    set_target_properties(cyxwiz-runtime-bootstrapper PROPERTIES
        WIN32_EXECUTABLE TRUE
    )
    target_link_options(cyxwiz-runtime-bootstrapper PRIVATE
        /ENTRY:wmainCRTStartup
    )
endif()
if(NOT CYXWIZ_BUILD_INSTALLER_ONLY)
    install(TARGETS cyxwiz-runtime-bootstrapper RUNTIME DESTINATION .)
endif()

# cyxwiz-cli: the launcher's command-line build, beside it in the install
# root on every platform (TOFIX125). A terminal waits for a console program
# and gets its output and exit code; the launcher is a GUI program on
# Windows. `cyxwiz-cli plugin-check <folder>...` checks a C++ plugin.
add_executable(cyxwiz-cli
    ${_cyxwiz_runtime_bootstrapper_source}
)
target_compile_definitions(cyxwiz-cli PRIVATE CYXWIZ_COMMAND_LINE_TOOL)
cyxwiz_windows_resources(cyxwiz-cli DESCRIPTION "CyxWiz command line")
if(MSVC)
    # Static CRT, like the launcher: the install root has no C++ runtime.
    get_target_property(_cyxwiz_bootstrap_sources cyxwiz-runtime-bootstrap SOURCES)
    get_target_property(_cyxwiz_maintenance_sources
        cyxwiz-backend-pack-maintenance SOURCES)
    target_sources(cyxwiz-cli PRIVATE
        ${_cyxwiz_bootstrap_sources} ${_cyxwiz_maintenance_sources})
    target_include_directories(cyxwiz-cli PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(cyxwiz-cli PRIVATE
        nlohmann_json::nlohmann_json advapi32 ole32 shell32)
    set_property(TARGET cyxwiz-cli PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    unset(_cyxwiz_bootstrap_sources)
    unset(_cyxwiz_maintenance_sources)
else()
    target_link_libraries(cyxwiz-cli PRIVATE
        cyxwiz-backend-pack-maintenance
        cyxwiz-runtime-bootstrap
    )
endif()
set_target_properties(cyxwiz-cli PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
if(NOT CYXWIZ_BUILD_INSTALLER_ONLY)
    install(TARGETS cyxwiz-cli RUNTIME DESTINATION .)
endif()
unset(_cyxwiz_runtime_bootstrapper_source)

set(CYXWIZ_SETUP_BUNDLE_URL "" CACHE STRING
    "Default HTTPS URL for the signed CyxWiz installer bundle descriptor")
set(CYXWIZ_SETUP_VERSION "1.0.0" CACHE STRING
    "Semantic version of the CyxWiz first-stage setup program")
set(CYXWIZ_SETUP_TRUST_STORE "" CACHE FILEPATH
    "Installer-role public trust JSON embedded in official setup builds")
set(CYXWIZ_SETUP_EMBEDDED_TRUST_JSON "")
if(CYXWIZ_SETUP_TRUST_STORE)
    get_filename_component(
        _cyxwiz_setup_trust_store "${CYXWIZ_SETUP_TRUST_STORE}" ABSOLUTE)
    if(NOT EXISTS "${_cyxwiz_setup_trust_store}" OR
       IS_DIRECTORY "${_cyxwiz_setup_trust_store}")
        message(FATAL_ERROR
            "CYXWIZ_SETUP_TRUST_STORE is not a regular file: ${_cyxwiz_setup_trust_store}")
    endif()
    file(SIZE "${_cyxwiz_setup_trust_store}" _cyxwiz_setup_trust_size)
    if(_cyxwiz_setup_trust_size EQUAL 0 OR
       _cyxwiz_setup_trust_size GREATER 4194304)
        message(FATAL_ERROR
            "Embedded setup trust must contain 1-4194304 bytes")
    endif()
    file(READ "${_cyxwiz_setup_trust_store}"
        CYXWIZ_SETUP_EMBEDDED_TRUST_JSON)
    string(FIND "${CYXWIZ_SETUP_EMBEDDED_TRUST_JSON}"
        ")CW_TRUST\"" _cyxwiz_setup_trust_delimiter)
    if(NOT _cyxwiz_setup_trust_delimiter EQUAL -1)
        message(FATAL_ERROR "Embedded setup trust contains the raw delimiter")
    endif()
endif()
set(_cyxwiz_setup_generated_dir
    "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${_cyxwiz_setup_generated_dir}")
configure_file(
    installer_setup_embedded_trust.cpp.in
    "${_cyxwiz_setup_generated_dir}/installer_setup_embedded_trust.cpp"
    @ONLY
)
if(WIN32)
    set(_cyxwiz_setup_platform "windows")
    set(_cyxwiz_setup_launcher_source installer_setup_launcher_windows.cpp)
elseif(APPLE)
    set(_cyxwiz_setup_platform "macos")
    set(_cyxwiz_setup_launcher_source installer_setup_launcher_posix.cpp)
else()
    set(_cyxwiz_setup_platform "linux")
    set(_cyxwiz_setup_launcher_source installer_setup_launcher_posix.cpp)
endif()
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _cyxwiz_setup_processor)
if(_cyxwiz_setup_processor MATCHES "^(arm64|aarch64)$")
    set(_cyxwiz_setup_architecture "arm64")
else()
    set(_cyxwiz_setup_architecture "x86_64")
endif()
add_executable(cyxwiz-setup
    installer_setup_main.cpp
    "${_cyxwiz_setup_generated_dir}/installer_setup_embedded_trust.cpp"
    ${_cyxwiz_setup_launcher_source}
)
target_include_directories(cyxwiz-setup PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
cyxwiz_windows_resources(cyxwiz-setup DESCRIPTION "CyxWiz Setup" ICON)
target_link_libraries(cyxwiz-setup PRIVATE cyxwiz-backend-pack-service)
target_compile_definitions(cyxwiz-setup PRIVATE
    CYXWIZ_SETUP_VERSION="${CYXWIZ_SETUP_VERSION}"
    CYXWIZ_SETUP_PLATFORM="${_cyxwiz_setup_platform}"
    CYXWIZ_SETUP_ARCHITECTURE="${_cyxwiz_setup_architecture}"
    CYXWIZ_SETUP_BUNDLE_URL="${CYXWIZ_SETUP_BUNDLE_URL}"
)
set_target_properties(cyxwiz-setup PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
if(MSVC)
    # The download a user runs first: a windowed program, errors in a message
    # box (installer_setup_main.cpp). main() stays the entry point.
    set_target_properties(cyxwiz-setup PROPERTIES WIN32_EXECUTABLE TRUE)
    target_link_options(cyxwiz-setup PRIVATE /ENTRY:mainCRTStartup)
endif()
install(TARGETS cyxwiz-setup
    RUNTIME_DEPENDENCY_SET cyxwiz-setup-runtime-dependencies
    RUNTIME DESTINATION . COMPONENT cyxwiz-setup
)
install(FILES "${CMAKE_SOURCE_DIR}/LICENSE"
    DESTINATION . COMPONENT cyxwiz-setup
)

# This executable is copied outside the installation before destructive
# cleanup. Compile its small validation closure directly so Windows can use a
# static CRT and the finalizer never depends on DLLs inside the product root.
add_executable(cyxwiz-product-removal-finalizer
    product_removal_finalizer_main.cpp
    runtime_operation_lock.cpp
    backend_pack_path.cpp
    product_removal_finalizer.cpp
    product_removal_transaction.cpp
    product_removal_quarantine.cpp
    product_removal_cleanup.cpp
    product_removal_request.cpp
    product_removal_authorization.cpp
    product_registration.cpp
    product_release_version.cpp
    product_installation_receipt.cpp
    atomic_file_publisher.cpp
    runtime_layout.cpp
)
cyxwiz_windows_resources(cyxwiz-product-removal-finalizer DESCRIPTION "CyxWiz removal finalizer")
if(WIN32)
    target_sources(cyxwiz-product-removal-finalizer PRIVATE
        product_registration_windows.cpp
        product_removal_cleanup_windows.cpp
    )
else()
    target_sources(cyxwiz-product-removal-finalizer PRIVATE
        product_registration_posix.cpp
        product_removal_cleanup_posix.cpp
    )
endif()
target_include_directories(cyxwiz-product-removal-finalizer PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(cyxwiz-product-removal-finalizer PRIVATE
    nlohmann_json::nlohmann_json
)
if(WIN32)
    target_link_libraries(cyxwiz-product-removal-finalizer PRIVATE
        advapi32 ole32 shell32
    )
endif()
set_target_properties(cyxwiz-product-removal-finalizer PROPERTIES
    CXX_STANDARD 20
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)
if(MSVC)
    # Removal is reported through the graphical manager and its bounded result
    # file. The detached finalizer must never present a CLI window.
    set_target_properties(cyxwiz-product-removal-finalizer PROPERTIES
        WIN32_EXECUTABLE TRUE
    )
    target_link_options(cyxwiz-product-removal-finalizer PRIVATE
        /ENTRY:wmainCRTStartup
    )
endif()
if(MSVC)
    set_property(TARGET cyxwiz-product-removal-finalizer PROPERTY
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()
if(NOT CYXWIZ_BUILD_INSTALLER_ONLY)
    install(TARGETS cyxwiz-product-removal-finalizer RUNTIME DESTINATION .)
endif()

if(CYXWIZ_BUILD_TESTS)
    enable_testing()
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    # One test signs its bundle with the openssl program. Git for Windows
    # brings it, in folders that are not on the PATH.
    set(_cyxwiz_openssl_folders)
    if(WIN32)
        find_package(Git QUIET)
        if(GIT_EXECUTABLE)
            get_filename_component(_cyxwiz_git_root "${GIT_EXECUTABLE}" DIRECTORY)
            get_filename_component(_cyxwiz_git_root "${_cyxwiz_git_root}" DIRECTORY)
            foreach(folder ucrt64 mingw64 usr)
                list(APPEND _cyxwiz_openssl_folders "${_cyxwiz_git_root}/${folder}/bin")
            endforeach()
        endif()
    endif()
    find_program(CYXWIZ_OPENSSL_EXECUTABLE openssl PATHS ${_cyxwiz_openssl_folders})
    add_executable(generate_installer_metadata_fixture
        generate_installer_metadata_fixture.cpp
    )
    target_link_libraries(generate_installer_metadata_fixture PRIVATE
        nlohmann_json::nlohmann_json
        OpenSSL::Crypto
    )
    set_target_properties(generate_installer_metadata_fixture PROPERTIES
        CXX_STANDARD 20
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    add_executable(test_backend_pack_compatibility
        test_backend_pack_compatibility.cpp
    )
    target_link_libraries(test_backend_pack_compatibility PRIVATE
        cyxwiz-backend-pack-service
    )
    set_target_properties(test_backend_pack_compatibility PROPERTIES
        CXX_STANDARD 20
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    add_test(
        NAME backend_pack_compatibility_contract
        COMMAND test_backend_pack_compatibility
    )

    if(WIN32)
        set(_cyxwiz_runtime_child_source test_runtime_child.cpp)
        set(_cyxwiz_runtime_contract_source test_runtime_layout.cpp)
    else()
        set(_cyxwiz_runtime_child_source test_runtime_child_posix.cpp)
        set(_cyxwiz_runtime_contract_source test_runtime_layout_posix.cpp)
    endif()
    add_executable(test_runtime_bootstrapper_child
        ${_cyxwiz_runtime_child_source}
    )
    target_link_libraries(test_runtime_bootstrapper_child PRIVATE
        cyxwiz-runtime-bootstrap
    )
    set_target_properties(test_runtime_bootstrapper_child PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )

    add_executable(test_runtime_bootstrapper
        ${_cyxwiz_runtime_contract_source}
    )
    target_link_libraries(test_runtime_bootstrapper PRIVATE
        cyxwiz-runtime-bootstrap
    )
    set_target_properties(test_runtime_bootstrapper PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    add_dependencies(test_runtime_bootstrapper
        cyxwiz-runtime-bootstrapper
        cyxwiz-cli
        test_runtime_bootstrapper_child
    )
    add_test(NAME runtime_bootstrapper_contract COMMAND test_runtime_bootstrapper)

    add_executable(test_runtime_installation_inspection test_runtime_installation_inspection.cpp)
    target_link_libraries(test_runtime_installation_inspection PRIVATE cyxwiz-runtime-bootstrap)
    set_target_properties(test_runtime_installation_inspection PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME runtime_installation_inspection_contract COMMAND test_runtime_installation_inspection)
    add_executable(test_runtime_operation_lock test_runtime_operation_lock.cpp)
    target_link_libraries(test_runtime_operation_lock PRIVATE cyxwiz-runtime-bootstrap)
    set_target_properties(test_runtime_operation_lock PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME runtime_operation_lock_contract COMMAND test_runtime_operation_lock)
    add_executable(test_engine_runtime_ownership test_engine_runtime_ownership.cpp)
    target_link_libraries(test_engine_runtime_ownership PRIVATE cyxwiz-runtime-bootstrap)
    set_target_properties(test_engine_runtime_ownership PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME engine_runtime_ownership_contract COMMAND test_engine_runtime_ownership)
    add_executable(test_product_removal_ownership test_product_removal_ownership.cpp)
    target_link_libraries(test_product_removal_ownership PRIVATE cyxwiz-runtime-bootstrap)
    set_target_properties(test_product_removal_ownership PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME product_removal_ownership_contract COMMAND test_product_removal_ownership)
    unset(_cyxwiz_runtime_child_source)
    unset(_cyxwiz_runtime_contract_source)

    add_executable(test_backend_pack_state_service
        test_backend_pack_state_service.cpp
    )
    target_link_libraries(test_backend_pack_state_service PRIVATE
        cyxwiz-runtime-bootstrap
    )
    set_target_properties(test_backend_pack_state_service PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    add_test(
        NAME backend_pack_state_service_contract
        COMMAND test_backend_pack_state_service
    )

    add_executable(test_backend_pack_installer
        test_backend_pack_installer.cpp
    )
    target_link_libraries(test_backend_pack_installer PRIVATE
        cyxwiz-backend-pack-service
    )
    set_target_properties(test_backend_pack_installer PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    add_test(
        NAME backend_pack_installer_contract
        COMMAND test_backend_pack_installer
    )

    add_executable(test_backend_pack_metadata_verifier
        test_backend_pack_metadata_verifier.cpp
    )
    target_link_libraries(test_backend_pack_metadata_verifier PRIVATE
        cyxwiz-backend-pack-service
        OpenSSL::Crypto
    )
    # The fixtures it shares with the Python suite (redist/tests): the plugin
    # display-text cases and a plugin manifest Python packaged and signed.
    target_compile_definitions(test_backend_pack_metadata_verifier PRIVATE
        CYXWIZ_REDIST_TEST_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures"
    )
    set_target_properties(test_backend_pack_metadata_verifier PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    add_test(
        NAME backend_pack_metadata_verifier_contract
        COMMAND test_backend_pack_metadata_verifier
    )

    add_executable(test_backend_pack_delivery
        test_backend_pack_delivery.cpp
    )
    target_link_libraries(test_backend_pack_delivery PRIVATE
        cyxwiz-backend-pack-service
        LibArchive::LibArchive
    )
    set_target_properties(test_backend_pack_delivery PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    add_test(
        NAME backend_pack_delivery_contract
        COMMAND test_backend_pack_delivery
    )

    add_executable(test_github_release_redirect_policy
        test_github_release_redirect_policy.cpp
        github_release_redirect_policy.cpp
    )
    target_include_directories(test_github_release_redirect_policy PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    set_target_properties(test_github_release_redirect_policy PROPERTIES
        CXX_STANDARD 20
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    add_test(
        NAME github_release_redirect_policy_contract
        COMMAND test_github_release_redirect_policy
    )

    add_executable(test_backend_pack_maintenance
        test_backend_pack_maintenance.cpp
    )
    target_link_libraries(test_backend_pack_maintenance PRIVATE
        cyxwiz-backend-pack-service
    )
    set_target_properties(test_backend_pack_maintenance PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    add_test(
        NAME backend_pack_maintenance_contract
        COMMAND test_backend_pack_maintenance
    )

    add_executable(test_backend_pack_maintenance_request
        test_backend_pack_maintenance_request.cpp
    )
    target_link_libraries(test_backend_pack_maintenance_request PRIVATE
        cyxwiz-backend-pack-maintenance
    )
    set_target_properties(test_backend_pack_maintenance_request PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    add_test(
        NAME backend_pack_maintenance_request_contract
        COMMAND test_backend_pack_maintenance_request
    )

    add_executable(test_backend_pack_update_policy test_backend_pack_update_policy.cpp)
    add_executable(test_base_repair test_base_repair.cpp)
    target_link_libraries(test_base_repair PRIVATE cyxwiz-backend-pack-service)
    set_target_properties(test_base_repair PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME base_repair_contract COMMAND test_base_repair)
    add_executable(test_base_stable_tool_publisher test_base_stable_tool_publisher.cpp)
    target_link_libraries(test_base_stable_tool_publisher PRIVATE cyxwiz-backend-pack-service)
    set_target_properties(test_base_stable_tool_publisher PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME base_stable_tool_publisher_contract COMMAND test_base_stable_tool_publisher)
    target_link_libraries(test_backend_pack_update_policy PRIVATE cyxwiz-backend-pack-service)
    set_target_properties(test_backend_pack_update_policy PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    add_test(NAME backend_pack_update_policy_contract COMMAND test_backend_pack_update_policy)

    add_executable(test_backend_pack_lifecycle_service
        test_backend_pack_lifecycle_service.cpp
    )
    target_link_libraries(test_backend_pack_lifecycle_service PRIVATE
        cyxwiz-backend-pack-service
        LibArchive::LibArchive
        OpenSSL::Crypto
    )
    if(WIN32)
        # The unreadable-folder check denies listing a folder (aclapi).
        target_link_libraries(test_backend_pack_lifecycle_service PRIVATE advapi32)
    endif()
    set_target_properties(test_backend_pack_lifecycle_service PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    add_test(
        NAME backend_pack_lifecycle_service_contract
        COMMAND test_backend_pack_lifecycle_service
    )

    add_executable(test_installer_setup_child test_installer_setup_child.cpp)
    set_target_properties(test_installer_setup_child PROPERTIES
        CXX_STANDARD 20
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    if(CYXWIZ_OPENSSL_EXECUTABLE)
        add_test(
            NAME installer_setup_signed_bundle_contract
            COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_SOURCE_DIR}/redist/tests/test_installer_setup.py"
                --setup $<TARGET_FILE:cyxwiz-setup>
                --child $<TARGET_FILE:test_installer_setup_child>
                --platform "${_cyxwiz_setup_platform}"
                --architecture "${_cyxwiz_setup_architecture}"
                --openssl "${CYXWIZ_OPENSSL_EXECUTABLE}"
        )
    else()
        message(WARNING "openssl not found: the test installer_setup_signed_bundle_contract is left out. "
            "The Engine builds without it; install openssl or set CYXWIZ_OPENSSL_EXECUTABLE to run the test.")
    endif()

    set(_cyxwiz_setup_saved_trust_json
        "${CYXWIZ_SETUP_EMBEDDED_TRUST_JSON}")
    file(READ
        "${CMAKE_SOURCE_DIR}/redist/tests/fixtures/setup-trusted-keys.json"
        CYXWIZ_SETUP_EMBEDDED_TRUST_JSON)
    configure_file(
        installer_setup_embedded_trust.cpp.in
        "${_cyxwiz_setup_generated_dir}/test_installer_setup_embedded_trust.cpp"
        @ONLY
    )
    set(CYXWIZ_SETUP_EMBEDDED_TRUST_JSON
        "${_cyxwiz_setup_saved_trust_json}")
    add_executable(test_installer_setup_embedded_trust
        test_installer_setup_embedded_trust.cpp
        "${_cyxwiz_setup_generated_dir}/test_installer_setup_embedded_trust.cpp"
    )
    target_include_directories(test_installer_setup_embedded_trust PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_installer_setup_embedded_trust PRIVATE
        cyxwiz-backend-pack-service)
    set_target_properties(test_installer_setup_embedded_trust PROPERTIES
        CXX_STANDARD 20
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    )
    add_test(
        NAME installer_setup_embedded_trust_contract
        COMMAND test_installer_setup_embedded_trust
    )
endif()

# Test executables of this folder use a scratch user folder (cmake/CyxWizTestScratchUserFolders.cmake)
# and obey the test device switch (cmake/CyxWizTestDeviceSwitch.cmake).
if(COMMAND cyxwiz_scratch_user_folders_for_tests)
    cyxwiz_scratch_user_folders_for_tests()
    cyxwiz_test_device_switch_for_tests()
endif()
