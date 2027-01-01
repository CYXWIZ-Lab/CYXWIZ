cmake_minimum_required(VERSION 3.20)

project(cyxwiz-protocol)

# Find packages
find_package(Protobuf CONFIG REQUIRED)
find_package(gRPC CONFIG REQUIRED)

# Proto files
set(PROTO_FILES
    proto/compute.proto
    proto/job.proto
    proto/node.proto
    proto/common.proto
    proto/deployment.proto
    proto/execution.proto
    proto/daemon.proto
    proto/node_job.proto
    proto/inference.proto
    proto/reservation.proto
    proto/datastream.proto
    proto/cyxcloud_data.proto
    proto/training_group.proto
)

# Generate C++ code from proto files
set(PROTO_SRCS "")
set(PROTO_HDRS "")
set(GRPC_SRCS "")
set(GRPC_HDRS "")

foreach(PROTO_FILE ${PROTO_FILES})
    get_filename_component(PROTO_NAME ${PROTO_FILE} NAME_WE)
    get_filename_component(PROTO_PATH ${PROTO_FILE} DIRECTORY)

    set(PROTO_SRC "${CMAKE_CURRENT_BINARY_DIR}/${PROTO_NAME}.pb.cc")
    set(PROTO_HDR "${CMAKE_CURRENT_BINARY_DIR}/${PROTO_NAME}.pb.h")
    set(GRPC_SRC "${CMAKE_CURRENT_BINARY_DIR}/${PROTO_NAME}.grpc.pb.cc")
    set(GRPC_HDR "${CMAKE_CURRENT_BINARY_DIR}/${PROTO_NAME}.grpc.pb.h")

    list(APPEND PROTO_SRCS ${PROTO_SRC})
    list(APPEND PROTO_HDRS ${PROTO_HDR})
    list(APPEND GRPC_SRCS ${GRPC_SRC})
    list(APPEND GRPC_HDRS ${GRPC_HDR})

    add_custom_command(
        OUTPUT ${PROTO_SRC} ${PROTO_HDR} ${GRPC_SRC} ${GRPC_HDR}
        COMMAND protobuf::protoc
        ARGS --grpc_out=${CMAKE_CURRENT_BINARY_DIR}
             --cpp_out=${CMAKE_CURRENT_BINARY_DIR}
             --plugin=protoc-gen-grpc=$<TARGET_FILE:gRPC::grpc_cpp_plugin>
             -I${CMAKE_CURRENT_SOURCE_DIR}/${PROTO_PATH}
             ${CMAKE_CURRENT_SOURCE_DIR}/${PROTO_FILE}
        DEPENDS ${PROTO_FILE}
        COMMENT "Generating protobuf/gRPC code for ${PROTO_FILE}"
    )
endforeach()

# Create protocol library
add_library(cyxwiz-protocol STATIC
    ${PROTO_SRCS}
    ${PROTO_HDRS}
    ${GRPC_SRCS}
    ${GRPC_HDRS}
    common/version.cpp
    common/utils.cpp
    common/server_address.cpp
    common/server_address_view.cpp
    common/server_address_probe.cpp
    common/server_ca_view.cpp
)

target_include_directories(cyxwiz-protocol
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
)

# Generated protobuf headers depend on third-party headers and should not make
# their implementation warnings part of CyxWiz's warning budget.
target_include_directories(cyxwiz-protocol SYSTEM
    PUBLIC ${CMAKE_CURRENT_BINARY_DIR}
)

target_link_libraries(cyxwiz-protocol PUBLIC
    protobuf::libprotobuf
    gRPC::grpc++
    gRPC::grpc++_reflection
)
# server_ca_view: the CA certificate's SHA-256 fingerprint
target_link_libraries(cyxwiz-protocol PRIVATE OpenSSL::Crypto)

# Protobuf compatibility flags for Windows
if(WIN32)
    target_compile_definitions(cyxwiz-protocol PUBLIC
        # PROTOBUF_USE_DLLS              # Use DLL linkage (disabled - causes arena allocation linker errors)
        GOOGLE_PROTOBUF_NO_THREADLOCAL # Disable thread-local optimization
        GOOGLE_PROTOBUF_ENABLE_ARENA=0 # Disable arena allocation to avoid linker errors with internal arena classes
    )
endif()

# Suppress warnings in generated protobuf code
if(MSVC)
    # Disable warnings for protobuf-generated code (.cc files)
    set_source_files_properties(
        ${PROTO_SRCS} ${GRPC_SRCS}
        PROPERTIES
        COMPILE_FLAGS "/wd4100 /wd4244 /wd4267 /wd4996"  # unreferenced params, size_t conversions, deprecated
    )
    # Also suppress warnings for generated headers when included by this library
    target_compile_options(cyxwiz-protocol PRIVATE /wd4267 /wd4244)
endif()

# Export header location
set(CYXWIZ_PROTOCOL_INCLUDE_DIR ${CMAKE_CURRENT_BINARY_DIR} PARENT_SCOPE)
