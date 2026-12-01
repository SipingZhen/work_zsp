cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(noetix_sdk_release LANGUAGES C CXX)
    set(n2_default_him OFF)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
        set(n2_default_him ON)
    endif()
    option(N2_HIM_X86 "Build the onboard HIM/EtherCAT controller for x86-64" ${n2_default_him})
endif()

if(N2_HIM_X86 AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    message(FATAL_ERROR "The bundled HIM control libraries require x86-64")
endif()

get_filename_component(n2_project_root "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

find_package(Eigen3 REQUIRED)
find_package(Threads REQUIRED)
find_package(realsense2 CONFIG REQUIRED)
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime
          DOC "Directory containing the ONNX Runtime C++ headers")
find_library(ONNXRUNTIME_LIBRARY onnxruntime DOC "ONNX Runtime shared library")
find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp DOC "Directory containing nlohmann/json.hpp")
if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY OR NOT NLOHMANN_JSON_INCLUDE_DIR)
    message(FATAL_ERROR "Set ONNXRUNTIME_INCLUDE_DIR, ONNXRUNTIME_LIBRARY and NLOHMANN_JSON_INCLUDE_DIR")
endif()

add_executable(n2_depth_deploy
    src/controller_example.cpp
    src/controller_check.cpp
    src/usercontroller.cpp
    src/policy_observation.cpp
    src/depth_policy.cpp
    src/lower_body_policy.cpp
    src/realsense_depth.cpp)
set_target_properties(n2_depth_deploy PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_compile_features(n2_depth_deploy PRIVATE cxx_std_17)
target_compile_definitions(n2_depth_deploy PRIVATE
    N2_PROJECT_ROOT="${n2_project_root}"
    N2_DEPLOY_SDK_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(n2_depth_deploy PRIVATE -fno-fast-math -ffp-contract=off)
target_include_directories(n2_depth_deploy PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include/n2_depth")
target_include_directories(n2_depth_deploy SYSTEM PRIVATE ${ONNXRUNTIME_INCLUDE_DIR} ${NLOHMANN_JSON_INCLUDE_DIR})
target_link_libraries(n2_depth_deploy PRIVATE
    "${ONNXRUNTIME_LIBRARY}" realsense2::realsense2 Eigen3::Eigen Threads::Threads)
include("${n2_project_root}/depth_capture_task/capture_server.cmake" OPTIONAL)

if(N2_HIM_X86)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
    find_package(pybind11 CONFIG REQUIRED)
    find_package(spdlog REQUIRED)
    set(him_lib "${CMAKE_CURRENT_SOURCE_DIR}/lib/x86_64")
    target_sources(n2_depth_deploy PRIVATE src/him_backend.cpp)
    target_compile_definitions(n2_depth_deploy PRIVATE N2_HIM_X86)
    target_include_directories(n2_depth_deploy BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(n2_depth_deploy PRIVATE pybind11::headers Python3::Python
        "${him_lib}/librlcontrol.a" "${him_lib}/libhardware.a" "${him_lib}/libsoem.a"
        "${him_lib}/libyaml-cppd.a" spdlog::spdlog)
    return()
endif()

find_package(yaml-cpp CONFIG REQUIRED)
if(TARGET yaml-cpp::yaml-cpp)
    set(yaml_cpp_target yaml-cpp::yaml-cpp)
else()
    set(yaml_cpp_target yaml-cpp)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm.*|aarch64")
    set(n2_dds_arch aarch64)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|^i686")
    set(n2_dds_arch x86_64)
else()
    message(FATAL_ERROR "The bundled DDS SDK requires aarch64 or x86-64")
endif()
set(N2_SDK_LIBRARY "${n2_project_root}/lib/${n2_dds_arch}/libnoetix_n2_sdk.a"
    CACHE FILEPATH "Current N2 SDK archive or object")
set(N2_DDS_ROOT "${n2_project_root}/dds/${n2_dds_arch}"
    CACHE PATH "Cyclone DDS installation for the current N2 SDK")
option(N2_SDK_GLIBC_SINGLE_THREADED_COMPAT "Provide the SDK flag for glibc older than 2.32" OFF)

target_sources(n2_depth_deploy PRIVATE src/dds_backend.cpp)
target_include_directories(n2_depth_deploy BEFORE PRIVATE
    "${N2_DDS_ROOT}/include" "${N2_DDS_ROOT}/include/ddscxx" "${n2_project_root}/include")
target_link_libraries(n2_depth_deploy PRIVATE
    "${N2_SDK_LIBRARY}" "${N2_DDS_ROOT}/lib/libddscxx.so" "${N2_DDS_ROOT}/lib/libddsc.so"
    ${yaml_cpp_target})
if(N2_SDK_GLIBC_SINGLE_THREADED_COMPAT)
    target_sources(n2_depth_deploy PRIVATE src/glibc_compat.c)
endif()
