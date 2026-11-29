find_package(Threads REQUIRED)
find_package(realsense2 CONFIG REQUIRED)
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime
          DOC "Directory containing the ONNX Runtime C++ headers")
find_library(ONNXRUNTIME_LIBRARY onnxruntime DOC "ONNX Runtime shared library")
find_path(NLOHMANN_JSON_INCLUDE_DIR nlohmann/json.hpp DOC "Directory containing nlohmann/json.hpp")
if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY OR NOT NLOHMANN_JSON_INCLUDE_DIR)
    message(FATAL_ERROR "Set ONNXRUNTIME_INCLUDE_DIR, ONNXRUNTIME_LIBRARY and NLOHMANN_JSON_INCLUDE_DIR")
endif()

add_executable(n2_depth_deploy controller_example.cpp depth_policy.cpp lower_body_policy.cpp
               realsense_depth.cpp user_controller.cpp)
set_target_properties(n2_depth_deploy PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
target_compile_definitions(n2_depth_deploy PRIVATE N2_PROJECT_ROOT="${CMAKE_SOURCE_DIR}")
target_compile_options(n2_depth_deploy PRIVATE -fno-fast-math -ffp-contract=off)
target_include_directories(n2_depth_deploy SYSTEM PRIVATE ${ONNXRUNTIME_INCLUDE_DIR} ${NLOHMANN_JSON_INCLUDE_DIR})
target_link_libraries(n2_depth_deploy PRIVATE
    "${ONNXRUNTIME_LIBRARY}" realsense2::realsense2 Eigen3::Eigen Threads::Threads)

if(N2_HIM_X86)
    find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
    find_package(pybind11 CONFIG REQUIRED)
    find_package(spdlog REQUIRED)
    set(him "${CMAKE_SOURCE_DIR}/noetix_sdk_release")
    set(him_lib "${him}/lib/x86_64")
    target_sources(n2_depth_deploy PRIVATE him_backend.cpp)
    target_compile_definitions(n2_depth_deploy PRIVATE N2_HIM_X86)
    target_include_directories(n2_depth_deploy BEFORE PRIVATE "${him}/include")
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

set(N2_SDK_LIBRARY "${DYNAMIC_LIB_DIR}/libnoetix_n2_sdk.a" CACHE FILEPATH "Current N2 SDK archive or object")
get_filename_component(default_dds_root "${DDS_LIB_DIR}" DIRECTORY)
set(N2_DDS_ROOT "${default_dds_root}" CACHE PATH "Cyclone DDS installation for the current N2 SDK")
option(N2_SDK_GLIBC_SINGLE_THREADED_COMPAT "Provide the SDK flag for glibc older than 2.32" OFF)

target_sources(n2_depth_deploy PRIVATE dds_backend.cpp)
target_include_directories(n2_depth_deploy BEFORE PRIVATE ${N2_DDS_ROOT}/include ${N2_DDS_ROOT}/include/ddscxx)
target_link_libraries(n2_depth_deploy PRIVATE
    "${N2_SDK_LIBRARY}" "${N2_DDS_ROOT}/lib/libddscxx.so" "${N2_DDS_ROOT}/lib/libddsc.so"
    ${yaml_cpp_target})
if(N2_SDK_GLIBC_SINGLE_THREADED_COMPAT)
    target_sources(n2_depth_deploy PRIVATE glibc_compat.c)
endif()
