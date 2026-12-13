cmake_minimum_required(VERSION 3.20)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
    message(FATAL_ERROR
        "In-source builds are not allowed. Configure with: cmake -S . -B build")
endif()

project(NNet
    VERSION 2.0.0
    DESCRIPTION "Modular C++20 neural network library"
    LANGUAGES CXX
)

include(GNUInstallDirs)

option(NNET_BUILD_TESTS "Build the GoogleTest unit test suite" ON)
option(NNET_BUILD_EXAMPLES "Build standalone example executables" ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

find_package(Eigen3 3.4 REQUIRED NO_MODULE)
find_package(nlohmann_json 3.11 REQUIRED CONFIG)

if(NNET_BUILD_TESTS)
    enable_testing()
    find_package(GTest REQUIRED CONFIG)
    include(GoogleTest)
endif()

add_subdirectory(source)
add_subdirectory(tests)
